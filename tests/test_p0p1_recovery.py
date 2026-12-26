"""Regression coverage for detached authorization, reconciliation and byte transfers."""

import hashlib
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler
from io import BytesIO
from urllib.parse import parse_qs, urlsplit

import pytest
from test_detached_storage import LOCAL, endpoint
from test_e2e_chaos_stress import job, until
from test_m2_backends_wf_mcp import Commands, assignment

from ml_orch_v2 import mcp
from ml_orch_v2.adapters import storage_gdrive
from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.registry import StorageRegistry
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter, RcloneTransport
from ml_orch_v2.adapters.storage_http import HTTPStorageAdapter
from ml_orch_v2.adapters.storage_local import LocalFSStorage
from ml_orch_v2.agent import node_agent
from ml_orch_v2.agent.node_agent import download, drive_put, request
from ml_orch_v2.master import DEV, TASK, LocalMaster
from ml_orch_v2.storage_server import server
from ml_orch_v2.types import (
    BootstrapFailed,
    Budget,
    Grant,
    HardwareNeeds,
    OrchError,
    PendingVerify,
    TaskSpec,
)


class Device(MockCloudCompute):
    def __init__(self, root):
        super().__init__(root, {"H100": "running"})
        self.messages = []
        self.fail = False
        self.reaped = []

    def send_control(self, did, gen, payload):
        if self.fail:
            raise ConnectionError()
        self.messages.append((did, gen, payload))

    def release(self, did, backend_ref=None):
        self.reaped.append(did)
        return super().release(did, backend_ref)


def cloud(root, device, **kwargs):
    m = LocalMaster(root, {"mock": device}, **kwargs)
    m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
    return closing(m)


def test_oauth_forces_local_renewal_before_half_life(monkeypatch):
    transport = RcloneTransport()
    old = int(time.time()) + 1200
    entry = {
        "client_id": "application",
        "client_secret": "private",
        "token": json.dumps(
            {
                "access_token": "old",
                "refresh_token": "local-only",
                "expiry": datetime.fromtimestamp(old, UTC).isoformat(),
            }
        ),
    }

    def config(*args):
        assert args == ("config", "dump")
        return json.dumps({"lab": entry}).encode()

    monkeypatch.setattr(transport, "call", config)
    calls = []

    def exchange(method, url, token, timeout, body, headers):
        assert method == "POST" and url == "https://oauth2.googleapis.com/token" and token == ""
        assert headers["Content-Type"] == "application/x-www-form-urlencoded"
        calls.append(parse_qs(body.decode()))
        return BytesIO(b'{"access_token":"fresh","expires_in":3600}')

    monkeypatch.setattr(storage_gdrive, "request", exchange)
    assert transport.token("lab", min_ttl_s=600) == ("old", old)
    fresh, expiry = transport.token("lab")
    assert fresh == "fresh" and 3590 < expiry - time.time() <= 3600
    assert calls == [
        {
            "client_id": ["application"],
            "client_secret": ["private"],
            "grant_type": ["refresh_token"],
            "refresh_token": ["local-only"],
        }
    ]


def test_drive_expiry_survives_restart_without_remote(tmp_path):
    device = Device(tmp_path / "slots")
    now = time.time()
    expiry = now + 2000
    times = iter([expiry, expiry, now + 5000])
    calls = []

    class Transport(RcloneTransport):
        def call(self, *args):
            assert args == ("lsjson", "--stat", "--hash", "lab:data/x")
            return b'{"ID":"x","Hashes":{"md5":"123"},"Size":3}'

        def token(self, remote, min_ttl_s=1800):
            calls.append(remote)
            return f"access-{len(calls)}", next(times)

    store = GDriveAdapter(Transport())
    with closing(LocalMaster(tmp_path, {"mock": device}, store)) as master:
        master.create_grant(Grant("g", ("mock",), ("gdrive://lab/data",), budgets={"CU": Budget()}))
        ref = master.seal("gdrive://lab/data/x", "dataset")
        t = master.submit(
            "g", TaskSpec(("train",), inputs=(ref,), duration_s=8000, heartbeat_timeout_s=9000)
        )
    fresh = GDriveAdapter(Transport())
    assert not fresh.remote
    with closing(LocalMaster(tmp_path, {"mock": device}, fresh)) as peer:
        peer.reconcile(expiry - 601)
        assert calls == ["lab"]
        peer.reconcile(expiry - 600)
        assert not device.messages
        assert peer.db.one(TASK, t["run"])["refreshed_at"] is None
        peer.reconcile(expiry - 599)
        peer.reconcile(expiry + 100)
        assert calls == ["lab"] * 3
        assert device.messages == [
            (
                t["device_lease"],
                1,
                {"storage_id": "gdrive", "access_token": "access-3", "expires_at": now + 5000},
            )
        ]
        row = peer.db.one(TASK, t["run"])
        assert json.loads(row["token_expiries_json"])["gdrive"] == now + 5000
        assert "access-3" not in json.dumps(row)
        peer.stop(t["run"])


@pytest.mark.parametrize("remote", [True, False])
def test_large_cli_and_mcp_fetch_verify_before_publication(tmp_path, http_root, remote):
    size = (3 << 20) + 17
    script = f"""import os,pathlib
(pathlib.Path(os.environ['ML_OUTPUT_DIR'])/'weights').write_bytes(b'x'*{size})
"""
    with closing(LocalMaster(tmp_path)) as master:
        master.create_grant(Grant("g", managed_output_prefix=http_root + "/jobs" if remote else "jobs"))
        t = master.wait(
            master.submit("g", TaskSpec.parse(job(script, required_outputs=["weights"])))["run"]
        )
        ref = t["outputs"]["weights"]
        dest = tmp_path / "export"
        result = subprocess.run(
            ["ml-orch-v2", "--root", str(tmp_path), "--json", "run", "fetch", t["run"], ref, str(dest)],
            check=True,
            capture_output=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert json.loads(result.stdout)["data"] == size
        args = {"run": t["run"], "ref": ref, "destination": "model.bin"}
        assert mcp.call(master, "run_fetch", args)["structuredContent"]["data"] == size
        copy = tmp_path / "exports/model.bin"
        assert copy.read_bytes() == dest.read_bytes() == b"x" * size
        assert mcp.call(master, "run_fetch", args)["isError"]
        path = (tmp_path / "bucket" if remote else tmp_path) / "jobs" / t["task_lease"] / "out-weights"
        path.write_bytes(b"different")
        with pytest.raises(OrchError, match="digest mismatch"):
            master.fetch_to(t["run"], ref, dest)
        assert dest.stat().st_size == size
        assert mcp.call(master, "run_fetch", args | {"destination": "bad"})["isError"]
        assert list(copy.parent.iterdir()) == [copy]


def test_http_scope_expiry_read_write_and_delete(tmp_path):
    with server(tmp_path / "objects", token="controller-only") as srv:
        worker = threading.Thread(target=srv.serve_forever, args=(0.02,))
        worker.start()
        try:
            base = f"http://127.0.0.1:{srv.server_port}/volume"
            store = HTTPStorageAdapter(base, bearer_token="controller-only")
            data = base + "/in/sample"
            store.put_small(data, b"abc")
            store.put_small(base + "/in/other", b"private")
            ns = base + "/jobs/t"
            read = [{"uri": data}]

            def issue(namespace, ttl=60):
                plan = store.bind("t", read, namespace, time.time() + ttl, LOCAL)
                assert "controller-only" not in json.dumps(plan)
                return plan["access_token"]

            ro, rw = issue(None), issue(ns)
            with request("GET", data, ro, 3) as response:
                assert response.read() == b"abc"
            for method in ("PUT", "HEAD", "GET", "DELETE"):
                with request(method, ns + "/out", rw, 3, b"x" if method == "PUT" else None):
                    pass
            for method, url, token in [
                ("GET", data, issue(ns, -1)),
                ("GET", data, ro + "x"),
                ("GET", base + "/in/other", ro),
                ("PUT", data, ro),
                ("DELETE", data, rw),
                ("PUT", ns + "/out", ro),
                ("GET", ns + "2/file", rw),
                ("PUT", ns + "2/file", rw),
                ("DELETE", base + "/in/other", rw),
            ]:
                with pytest.raises(OSError) as denied, request(method, url, token, 3):
                    pass
                assert denied.value.errno == 403
            assert store.read_small(data) == b"abc"
        finally:
            srv.shutdown()
            worker.join()


def test_missing_http_env_and_paid_deadline_do_not_contact_storage(tmp_path, monkeypatch):
    (tmp_path / "targets.toml").write_text(
        '[storage.lab]\ntype="http"\nbase_url="http://localhost:1"\ntoken_env="TEST_STORAGE_KEY"'
    )
    device = Device(tmp_path / "slots")
    monkeypatch.setenv("TEST_STORAGE_KEY", "control")
    with closing(LocalMaster(tmp_path, {"mock": device})) as master:
        master.create_grant(
            Grant("g", ("mock",), managed_output_prefix="store://lab/jobs", budgets={"CU": Budget()})
        )
        a, b = [master.submit("g", TaskSpec(("train",), duration_s=60)) for _ in range(2)]
    monkeypatch.delenv("TEST_STORAGE_KEY")
    with closing(LocalMaster(tmp_path, {"mock": device})) as peer:
        monkeypatch.setattr(
            "ml_orch_v2.master.sync", lambda *args: pytest.fail("storage precedes release")
        )
        assert peer.release(a["device_lease"])
        peer.reconcile(time.time() + 61)
        assert not peer.leases()
        assert device.reaped == [a["device_lease"], b["device_lease"]]


def test_slow_remote_clock_progress_then_stall(tmp_path):
    device = Device(tmp_path / "slots")
    with cloud(tmp_path, device) as master:
        t = master.submit("g", TaskSpec(("train",), heartbeat_timeout_s=30))
        ns = tmp_path / "runs" / t["task_lease"]
        ns.mkdir(parents=True)
        before = time.time()
        for ts in (10, 11):
            (ns / "status.json").write_text(
                json.dumps({"fence": f"{t['device_lease']}:1:{t['task_lease']}", "ts": ts})
            )
            master.reconcile()
            row = master.db.one(TASK, t["run"])
            assert row["last_heartbeat_at"] >= before and row["remote_ts"] == ts
            before = row["last_heartbeat_at"]
        master.reconcile(before + 31)
        assert master.status(t["run"])["reason"] == "AGENT_LOST"


def test_lost_controls_replayed_in_full_after_restart(tmp_path):
    device = Device(tmp_path / "slots")
    with cloud(tmp_path, device) as master:
        t = master.submit("g", TaskSpec(("train",), keep_warm_s=60))
        device.fail = True
        master.extend(t["run"], 60)
    with closing(LocalMaster(tmp_path, {"mock": device})) as peer:
        device.fail = False
        peer.reconcile()
        did = t["device_lease"]
        expected = {
            "fence": f"{did}:1:{t['task_lease']}",
            "stop_by": peer.db.one(DEV, did)["stop_by"],
            "stop": False,
        }
        assert device.messages == [(did, 1, expected)]
        device.fail = True
        assert not peer.stop(t["run"], keep_device=True)
        device.fail = False
        peer.reconcile()
        peer.reconcile()
        assert device.messages[1:] == [(did, 1, expected | {"stop": True})] * 2
        peer.release(did)


def test_inventory_cannot_replay_same_tick_finished_lease(tmp_path):
    device = Device(tmp_path / "slots")
    with cloud(tmp_path, device) as master:
        first = master.submit("g", TaskSpec(("train",), duration_s=40))
        t = master.submit("g", TaskSpec(("train",), duration_s=60))
        ns = tmp_path / "runs" / t["task_lease"]
        ns.mkdir(parents=True)
        did = t["device_lease"]
        (ns / "terminal.json").write_text(
            json.dumps({"fence": f"{did}:1:{t['task_lease']}", "ts": time.time(), "exit_code": 0})
        )
        master.reconcile()
        assert device.reaped == [did] and master.db.one(DEV, did)["release_reason"] == "COMPLETE"
        master.stop(first["run"])


def test_longest_local_root_precedes_builtin(tmp_path):
    services = {
        "local": LocalFSStorage(),
        "a": LocalFSStorage("a", str(tmp_path / "data")),
        "b": LocalFSStorage("b", str(tmp_path / "data/b")),
    }
    registry = StorageRegistry(services, tmp_path)
    for path, key in (("data/b/x", "b"), ("data/beta", "a"), ("other", "local")):
        assert registry.locate(str(tmp_path / path))[0] is services[key]


def test_colab_checks_before_stop_and_anonymous_endpoint_blocks_clean(tmp_path):
    calls = []
    reports = iter(
        [
            "[colab] Active sessions (1):\n[colab] [orch-d1] endpoint1\n",
            "[colab] [?] endpoint1\n",
            "[colab] No running sessions found.",
            "[colab] No running sessions found.",
        ]
    )

    def run(argv, *, timeout):
        calls.append(argv)
        out = next(reports) if argv[1] == "sessions" else ""
        return subprocess.CompletedProcess(argv, 0, out, "")

    backend = ColabAdapter(root=tmp_path, runner=run)
    (tmp_path / "d1/1").mkdir(parents=True)
    assert not backend.release("d1").clean
    assert calls[:3] == [
        ["colab", "sessions"],
        ["colab", "stop", "-s", "orch-d1"],
        ["colab", "sessions"],
    ]
    assert backend.release("d1").clean


@pytest.mark.parametrize("state", ["running", "lost", "unreachable"])
def test_colab_lost_bootstrap_ack_checks_remote_before_release(tmp_path, state):
    calls = Commands()

    def runner(argv, *, input=None, timeout):
        if argv[0] == "ssh":
            if "start_new_session=True" in input:
                raise TimeoutError()
            assert "(slot/'alive').open('r+b')" in input
            if state == "unreachable":
                raise OSError()
            return subprocess.CompletedProcess(argv, 0, state, "")
        return calls(argv, input=input, timeout=timeout)

    backend = ColabAdapter(root=tmp_path, runner=runner, startup_timeout_s=0)
    spec = assignment(backend.offers(HardwareNeeds())[0])
    if state == "running":
        assert backend.ensure("d1", spec, time.time() + 30, time.time() + 60).backend_ref == "orch-d1"
    else:
        with pytest.raises(BootstrapFailed if state == "lost" else PendingVerify):
            backend.ensure("d1", spec, time.time() + 30, time.time() + 60)
    assert "orch-d1" in calls.sessions
    assert not calls.done.is_set()
    assert backend.release("d1").clean


def test_drive_folder_lock_across_processes_and_shared_drive(tmp_path):
    created = []
    ready = threading.Barrier(2, timeout=10)

    class Folders(BaseHTTPRequestHandler):
        def reply(self, obj):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(obj).encode())

        def do_GET(self):
            if self.path == "/ready":
                ready.wait()
                self.reply({})
                return
            q = parse_qs(urlsplit(self.path).query)
            assert q["supportsAllDrives"] == q["includeItemsFromAllDrives"] == ["true"]
            rows = created.copy()
            time.sleep(0.15)
            self.reply({"files": rows})

        def do_POST(self):
            assert self.path == "/drive/v3/files?supportsAllDrives=true"
            doc = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert doc["parents"] == ["shared-id"] and doc["name"] == "runs"
            item = {"id": str(len(created) + 1)}
            created.append(item)
            self.reply(item)

    script = """import sys
from pathlib import Path
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter,RcloneTransport
from ml_orch_v2.agent.node_agent import request
class Local(RcloneTransport):
    root_id='shared-id'
    def token(self,remote,min_ttl_s=1800):
        return 'local',9999999999
drive=GDriveAdapter(Local(),api_base=sys.argv[1],state_root=Path(sys.argv[2]))
with request('GET',sys.argv[1]+'/ready','',10) as r: r.read()
print(drive.folder('gdrive://team/runs'))
"""
    with endpoint(Folders) as url, ThreadPoolExecutor(2) as pool:

        def launch(index):
            return subprocess.run(
                [sys.executable, "-c", script, url, str(tmp_path / f"state-{index}")],
                capture_output=True,
                text=True,
                check=True,
                timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).stdout.strip()

        assert list(pool.map(launch, range(2))) == ["1", "1"]
    assert created == [{"id": "1"}]


@pytest.mark.parametrize("error", [401, 404])
def test_drive_session_recovery_reuses_same_named_file(error):
    calls = []
    plan = {"access_token": "first", "write_folder_id": "folder"}

    class Drive(BaseHTTPRequestHandler):
        def do_GET(self):
            q = parse_qs(urlsplit(self.path).query)
            assert q["supportsAllDrives"] == q["includeItemsFromAllDrives"] == ["true"]
            assert "'folder' in parents" in q["q"][0] and "name='terminal.json'" in q["q"][0]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"files":[{"id":"existing"}]}')

        def do_PATCH(self):
            assert (
                self.path
                == "/upload/drive/v3/files/existing?supportsAllDrives=true&uploadType=resumable"
            )
            self.rfile.read(int(self.headers["Content-Length"]))
            calls.append(self.headers["Authorization"])
            self.send_response(200)
            self.send_header("Location", f"/session/{len(calls)}")
            self.end_headers()

        def do_PUT(self):
            assert self.rfile.read(int(self.headers["Content-Length"])) == b"done"
            if self.path == "/session/1":
                self.send_error(error)
                if error == 401:
                    time.sleep(0.15)
                    plan["access_token"] = "new"
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"id":"existing"}')

    with endpoint(Drive) as base:
        plan["api_base"] = base
        assert drive_put(plan, "terminal.json", BytesIO(b"done"), 4, 2) == "existing"
        assert calls == ["Bearer first", "Bearer new" if error == 401 else "Bearer first"]


def test_drive_download_to_streams_shared_file(tmp_path):
    payload = b"A" * (2 << 20)

    class Transport(RcloneTransport):
        def token(self, remote, min_ttl_s=1800):
            return "short", time.time() + 3600

        def call(self, *args):
            return json.dumps({"ID": "file", "Size": len(payload)}).encode()

    class Media(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == "/drive/v3/files/file?supportsAllDrives=true&alt=media"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(payload)

    with endpoint(Media) as base:
        drive = GDriveAdapter(Transport(), api_base=base)
        assert (
            drive.download_to("gdrive://team/large", tmp_path / "download")
            == hashlib.sha256(payload).hexdigest()
        )
        assert (tmp_path / "download").stat().st_size == len(payload)


@pytest.mark.parametrize("partial", [2, 10])
@pytest.mark.parametrize("timeout", [2, 30])
def test_download_resets_bad_range_and_uses_fifth_attempt(tmp_path, partial, timeout, monkeypatch):
    def fake_sleep(delay):
        pauses.append(delay)

    calls = []
    pauses = []
    monkeypatch.setattr(node_agent.time, "sleep", fake_sleep)

    class Resume(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append(self.headers.get("Range"))
            if len(calls) < 5:
                self.send_error(416 if calls[-1] else 503)
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"abc")

    path = tmp_path / "partial"
    path.write_bytes(b"x" * partial)
    with endpoint(Resume) as base:
        item = {"uri": base + "/data", "size_bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
        download({"driver": "http"}, item, path, timeout)
    assert calls == ["bytes=2-" if partial == 2 else None, None, None, None, None]
    if timeout == 30:
        assert pauses == [1, 2, 4, 8]
    else:
        # Sleep is mocked, so each pause has almost the full two seconds left.
        assert len(pauses) == 4 and all(0 < delay <= timeout / 2 for delay in pauses)
    assert path.read_bytes() == b"abc"


def test_zero_grace_nonzero_exit_skips_blocked_checkpoint(tmp_path):
    started = threading.Event()
    release = threading.Event()
    with server(tmp_path / "objects") as srv:
        handler = srv.RequestHandlerClass
        original = handler.do_PUT

        def put(self):
            if self.path.endswith("ckpt-1"):
                started.set()
                release.wait(8)
                return
            original(self)

        handler.do_PUT = put
        worker = threading.Thread(target=srv.serve_forever, args=(0.02,))
        worker.start()
        with closing(LocalMaster(tmp_path)) as m:
            m.create_grant(Grant("g", managed_output_prefix=f"http://127.0.0.1:{srv.server_port}/runs"))
            script = """import os,pathlib,time
(pathlib.Path(os.environ['ML_CKPT_DIR'])/'ready/1').write_bytes(b'state')
time.sleep(.5)
raise SystemExit(7)
"""
            t = m.submit("g", TaskSpec.parse(job(script, duration_s=60, final_ckpt_grace_s=0)))
            try:
                assert started.wait(3)
                terminal = tmp_path / "objects/runs" / t["task_lease"] / "terminal.json"
                until(terminal.exists, timeout=3)
                m.reconcile()
                assert m.status(t["run"])["reason"] == "EXIT_NONZERO"
            finally:
                release.set()
                m.stop(t["run"])
                srv.shutdown()
                worker.join()


def test_cooperative_stop_drains_past_grace_and_heartbeats(tmp_path):
    with server(tmp_path / "objects") as srv:
        handler = srv.RequestHandlerClass
        original = handler.do_PUT
        finalizing = []

        def put(self):
            if self.path.endswith("ckpt-1"):
                time.sleep(1.2)
            original(self)
            if self.path.endswith("status.json"):
                data = json.loads((tmp_path / "objects" / self.path.lstrip("/")).read_bytes())
                if data["phase"] == "finalizing":
                    finalizing.append(data["ts"])

        handler.do_PUT = put
        worker = threading.Thread(target=srv.serve_forever, args=(0.02,))
        worker.start()
        with closing(LocalMaster(tmp_path)) as m:
            m.create_grant(Grant("g", managed_output_prefix=f"http://127.0.0.1:{srv.server_port}/runs"))
            script = """import os,pathlib,time
print("ready",flush=True)
while not pathlib.Path(os.environ["ML_STOP_FILE"]).exists(): time.sleep(.02)
(pathlib.Path(os.environ['ML_CKPT_DIR'])/'ready/1').write_bytes(b'state')
"""
            t = m.submit(
                "g",
                TaskSpec.parse(
                    job(
                        script,
                        duration_s=20,
                        heartbeat_interval_s=0.1,
                        graceful_stop_s=0.3,
                        receipt_grace_s=0.4,
                        keep_warm_s=10,
                    )
                ),
            )
            try:
                until(lambda: "ready" in m.logs(t["run"])["tail"])
                assert not m.stop(t["run"], keep_device=True)
                done = m.wait(t["run"])
                assert done["task_result"] == "stopped" and done["receipt"] and done["checkpoint"]
                assert not done["device_released"] and len(finalizing) >= 3
            finally:
                m.release(t["device_lease"])
                srv.shutdown()
                worker.join()


def test_scoped_http_renewal_after_extension(tmp_path):
    device = Device(tmp_path / "slots")
    with server(tmp_path / "objects", token="private-master") as srv:
        worker = threading.Thread(target=srv.serve_forever, args=(0.02,))
        worker.start()
        try:
            base = f"http://127.0.0.1:{srv.server_port}/volume"
            http = HTTPStorageAdapter(base, bearer_token="private-master")
            with closing(LocalMaster(tmp_path, {"mock": device}, http)) as master:
                master.create_grant(
                    Grant("g", ("mock",), managed_output_prefix=base, budgets={"CU": Budget()})
                )
                t = master.submit("g", TaskSpec(("train",), duration_s=60))
                before = json.loads(master.db.one(TASK, t["run"])["token_expiries_json"])["http"]
                master.extend(t["run"], 30)
                master.reconcile()
                master.reconcile()
                after = json.loads(master.db.one(TASK, t["run"])["token_expiries_json"])["http"]
                assert after == before + 30
                (token,) = [p["access_token"] for _, _, p in device.messages if "access_token" in p]
                assert token != "private-master" and token not in json.dumps(
                    master.db.one(TASK, t["run"])
                )
                with request("PUT", base + "/" + t["task_lease"] + "/object", token, 3, b"ok"):
                    pass
                with pytest.raises(OSError), request("PUT", base + "/other/object", token, 3, b"x"):
                    pass
                master.stop(t["run"])
        finally:
            srv.shutdown()
            worker.join()


def test_provider_and_rclone_commands_keep_windows_silent(monkeypatch):
    from ml_orch_v2.adapters import remote

    flags = []

    def command(argv, **kwargs):
        flags.append(kwargs["creationflags"])
        return subprocess.CompletedProcess(argv, 0, b"{}" if argv[0] == "rclone" else "", "")

    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(subprocess, "run", command)
    remote.run(["colab", "sessions"], timeout=1)
    RcloneTransport().call("about", "test:", "--json")
    assert flags == [0x08000000] * 2


def test_receipt_lookup_during_first_heartbeat_mkdir(tmp_path, http_root, monkeypatch):
    path = tmp_path / "bucket" / "runs" / "task" / "terminal.json"
    cls = type(path)
    resolve = cls.resolve
    seen = []

    def racing(p, *args, **kw):
        if p == path and not seen:
            seen.append(p)
            p.parent.mkdir(parents=True)
            if sys.platform == "win32":
                return cls("\\\\?\\" + str(p))
        return resolve(p, *args, **kw)

    monkeypatch.setattr(cls, "resolve", racing)
    with pytest.raises(FileNotFoundError), request("GET", http_root + "/runs/task/terminal.json", "", 3):
        pytest.fail("missing receipt returned a body")
    assert seen == [path]
