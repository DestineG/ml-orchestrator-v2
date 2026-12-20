"""Loss recovery and storage parity, using real agents and loopback services."""

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler

import pytest
from test_detached_storage import LOCAL, endpoint
from test_e2e_chaos_stress import CKPT, job, until
from test_p0p1_recovery import Device, cloud
from test_parity_m2 import cli, tool

from ml_orch_v2.adapters.compute_local import LocalProcessCompute
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter, RcloneTransport
from ml_orch_v2.adapters.storage_http import HTTPStorageAdapter
from ml_orch_v2.adapters.storage_local import LocalFSStorage
from ml_orch_v2.agent.node_agent import CHUNK, Checkpoints, upload
from ml_orch_v2.master import DEV, TASK, LocalMaster
from ml_orch_v2.storage_server import server
from ml_orch_v2.types import (
    Budget,
    EnsureSpec,
    Grant,
    HardwareNeeds,
    NoCompatibleAccess,
    OrchError,
    TaskSpec,
)


@contextmanager
def serving(srv):
    thread = threading.Thread(target=srv.serve_forever, args=(0.02,))
    thread.start()
    try:
        yield f"http://127.0.0.1:{srv.server_port}"
    finally:
        srv.shutdown()
        thread.join()


def launch(tmp_path, task, stores):
    device = LocalProcessCompute(tmp_path / "slots")
    spec = EnsureSpec(
        device.offers(HardwareNeeds())[0], TaskSpec.parse(task), "d:1:t", {"stores": stores}
    )
    device.ensure("d", spec, time.time() + 5, time.time() + 20)
    return device


@pytest.mark.parametrize("driver", ["posix", "http", "gdrive"])
def test_nonzero_exit_preserves_last_checkpoint_across_drivers(tmp_path, driver):
    received = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"files":[]}')

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Location", "/session/" + data["name"])
            self.end_headers()

        def do_PUT(self):
            name = self.path.split("/")[-1]
            data = self.rfile.read(int(self.headers["Content-Length"]))
            if name == "ckpt-7":
                time.sleep(0.45)
            received[name] = data
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"id": name}).encode())

    with endpoint(Handler) as base:
        out = tmp_path / "results"
        plan = {
            "driver": driver,
            "reads": [],
            "namespace": str(out) if driver == "posix" else base + "/jobs",
            "storage_id": "s",
            "api_base": base,
            "write_folder_id": "fold",
            "access_token": "local",
        }
        device = launch(tmp_path, job(CKPT + ";raise SystemExit(7)"), [plan])
        try:
            until((tmp_path / "slots/d/1/clean").exists)
            if driver == "posix":
                received = {p.name: p.read_bytes() for p in out.iterdir()}
            receipt = json.loads(received["terminal.json"])
            assert receipt["exit_code"] == 7 and receipt["latest_ckpt"]["seq"] == 7
            assert received["ckpt-7"] == b"state" and json.loads(received["latest.json"])["seq"] == 7
        finally:
            assert device.release("d").clean


def test_release_interrupts_checkpoint_grace(tmp_path):
    started, done = threading.Event(), threading.Event()

    def blocked(*args):
        started.set()
        done.wait(5)

    q = Checkpoints(blocked)
    q.offer(1, tmp_path)
    assert started.wait(2)
    marker = tmp_path / "release"
    try:
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(q.finish, time.time() + 4, marker)
            marker.touch()
            future.result(timeout=0.6)
    finally:
        done.set()
        q.finish()


def write_terminal(root, task, invalid=None):
    tid = task["task_lease"]
    ns = root / "runs" / tid
    ns.mkdir(parents=True, exist_ok=True)
    data = b"answer"
    if invalid != "missing":
        (ns / "out-result").write_bytes(b"broken" if invalid == "corrupt" else data)
    doc = {
        "fence": f"{task['device_lease']}:1:{tid}",
        "ts": time.time(),
        "phase": "ended",
        "exit_code": 0,
        "log_gap": False,
        "tail": "done",
        "outputs": [
            {"name": "result", "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
        ],
    }
    if invalid == "fence":
        doc["fence"] = f"{task['device_lease']}:2:{tid}"
    if invalid == "late":
        doc["ts"] += 500
    (ns / "terminal.json").write_text(json.dumps(doc))


def test_all_paid_deadlines_release_before_any_probe_and_import_once(tmp_path):
    device = Device(tmp_path / "slots")
    reads = []

    class Evidence(LocalFSStorage):
        def read_small(self, uri):
            reads.append((len(device.reaped), uri))
            return super().read_small(uri)

    with cloud(tmp_path, device, storage=Evidence()) as m:
        tasks = [
            m.submit("g", TaskSpec(("train",), duration_s=60, required_outputs=("result",)))
            for _ in range(2)
        ]
        for t in tasks:
            write_terminal(tmp_path, t)
        m.reconcile(time.time() + 61)
        m.reconcile()
        assert len(reads) == 4 and all(n == 2 for n, _ in reads)
        assert sum(uri.endswith("terminal.json") for _, uri in reads) == 2
        assert not m.leases()
        for task in tasks:
            status = m.status(task["run"])
            assert status["task_result"] == "succeeded" and status["device_released"]
            assert m.fetch(task["run"], status["outputs"]["result"]) == b"answer"
            assert m.logs(task["run"])["tail"] == "done"
            assert m.db.one(TASK, task["run"])["token_revoked"]
            assert m.db.one(DEV, task["device_lease"])["release_reason"] == "DEADLINE"


@pytest.mark.parametrize("bad", ["fence", "late", "corrupt", "missing", "stop"])
def test_deadline_rejects_invalid_evidence_even_on_restart(tmp_path, bad):
    dev = Device(tmp_path / "slots")
    with cloud(tmp_path, dev) as m:
        t = m.submit("g", TaskSpec(("train",), duration_s=60, required_outputs=("result",)))
        write_terminal(tmp_path, t, bad)
        if bad == "stop":
            m.stop(t["run"])
        else:
            m.reconcile(time.time() + 61)
        assert not m.leases()
    write_terminal(tmp_path, t)
    with closing(LocalMaster(tmp_path, {"mock": dev})) as peer:
        peer.reconcile()
        status = peer.status(t["run"])
        assert status["task_result"] == ("stopped" if bad == "stop" else "lost")
        assert not status["outputs"] and not status["receipt"]


def test_drive_download_waits_for_real_refresh_and_limits_workers(tmp_path):
    first = threading.Event()
    active = peak = 0
    lock = threading.Lock()
    calls = []

    class Drive(BaseHTTPRequestHandler):
        def do_GET(self):
            nonlocal active, peak
            calls.append(self.headers["Authorization"])
            if calls[-1] == "Bearer expired":
                first.set()
                self.send_error(401)
                return
            with lock:
                active += 1
                peak = max(active, peak)
            time.sleep(0.1)
            with lock:
                active -= 1
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

    with endpoint(Drive) as base:
        reads = [
            {
                "uri": "gdrive://lab/data/" + str(n),
                "file_id": str(n),
                "name": str(n),
                "dir": "inputs",
                "sha256": hashlib.sha256(b"ok").hexdigest(),
                "size_bytes": 2,
            }
            for n in range(5)
        ]
        stores = [
            {"driver": "posix", "storage_id": "local", "namespace": str(tmp_path / "out"), "reads": []},
            {
                "driver": "gdrive",
                "storage_id": "drive",
                "namespace": None,
                "api_base": base,
                "access_token": "expired",
                "reads": reads,
            },
        ]
        dev = launch(
            tmp_path, job(download_workers=2, input_cache="off", retry_backoff_s=[0.01]), stores
        )
        try:
            assert first.wait(5)
            until(lambda: len(calls) == 2)
            time.sleep(0.25)
            assert len(calls) == 2
            dev.send_control("d", 1, {"storage_id": "drive", "access_token": "fresh"})
            until((tmp_path / "slots/d/1/clean").exists)
            assert json.loads((tmp_path / "out/terminal.json").read_bytes())["exit_code"] == 0
            assert peak == 2 and calls.count("Bearer fresh") == 5
        finally:
            dev.release("d")


@pytest.mark.parametrize(
    "cfg",
    [
        {"download_workers": 0},
        {"download_workers": 17},
        {"download_workers": True},
        {"final_ckpt_grace_s": -1},
        {"retry_backoff_s": [-1]},
    ],
)
def test_invalid_transfer_settings(cfg):
    with pytest.raises(OrchError):
        TaskSpec.parse(job(**cfg))


def test_resumable_upload_probes_after_lost_ack_and_verifies_digest(tmp_path):
    path = tmp_path / "payload"
    path.write_bytes(b"x" * CHUNK + b"last")
    spans = []
    with server(tmp_path / "objects", token="master") as srv:
        handler = srv.RequestHandlerClass
        original = handler.send_response

        def response(self, status, *args):
            if self.command == "PUT":
                span = self.headers["Content-Range"]
                spans.append(span)
                if span.startswith("bytes 0-") and len(spans) == 2:
                    assert not (tmp_path / "objects/job/out-x").exists()
                    status = 503
            original(self, status, *args)

        handler.send_response = response
        with serving(srv) as base:
            store = HTTPStorageAdapter(base, auth_mode="scoped", bearer_token="master")
            plan = store.bind("t", [], base + "/job", time.time() + 30, LOCAL)
            result = upload(plan, "out-x", path, 10)
            assert store.stat(base + "/job/out-x").sha256 == result["sha256"]
            assert spans == [
                f"bytes */{CHUNK + 4}",
                f"bytes 0-{CHUNK - 1}/{CHUNK + 4}",
                f"bytes */{CHUNK + 4}",
                f"bytes {CHUNK}-{CHUNK + 3}/{CHUNK + 4}",
            ]
            assert not list((tmp_path / "objects/.orch-uploads").iterdir())


def test_large_generic_http_single_put_fallback(tmp_path):
    sizes = []

    class Plain(BaseHTTPRequestHandler):
        def do_PUT(self):
            sizes.append(len(self.rfile.read(int(self.headers["Content-Length"]))))
            assert "Content-Range" not in self.headers
            self.send_response(201)
            self.end_headers()

    with endpoint(Plain) as base:
        path = tmp_path / "binary"
        path.write_bytes(b"a" * (CHUNK + 1))
        upload({"driver": "http", "namespace": base}, "out-x", path, 5)
    assert sizes == [CHUNK + 1]


def test_real_paginated_listing_exceeds_one_mib(tmp_path):
    root = tmp_path / "tree"
    root.mkdir()
    names = {f"{i:04}-" + ("树" * 60) for i in range(2350)}
    for name in names:
        (root / name).write_bytes(b"v")
    with server(tmp_path, token="secret") as srv, serving(srv) as base:
        store = HTTPStorageAdapter(base, auth_mode="bearer", bearer_token="secret")
        headers, body = store.call("GET", base + "/tree", query="?list=1")
        assert len(body) < 1 << 20 and headers["x-next-cursor"]
        rows = store.list_tree(base + "/tree")
        assert len(rows) == len(names)
        from urllib.parse import unquote

        assert {unquote(i.uri.rsplit("/", 1)[1]) for i in rows} == names
        assert all(i.size_bytes == 1 and i.sha256 for i in rows)


def test_http_auth_modes_and_plan_write_guard(tmp_path):
    base = "https://example.invalid"
    uri = base + "/input"
    for mode in ("anonymous", "bearer", "scoped"):
        key = "" if mode == "anonymous" else "secret"
        store = HTTPStorageAdapter(
            base, bearer_token=key, auth_mode=mode, api_timeout_s=2, transfer_timeout_s=7
        )
        plan = store.bind("t", [], base + "/write", time.time() + 10, LOCAL)
        assert plan["api_timeout_s"] == 2 and plan["transfer_timeout_s"] == 7
        if mode == "scoped":
            assert plan["access_token"] and plan["access_token"] != key
        else:
            assert plan["access_token"] == key
    for mode in ("bad", "presigned", "bearer", "scoped"):
        with pytest.raises(ValueError):
            HTTPStorageAdapter(base, auth_mode=mode)
    signed = HTTPStorageAdapter(
        base, auth_mode="presigned", presigned_urls={"GET " + uri: uri + "?s", "PUT " + uri: uri + "?w"}
    )
    assert signed.bind("t", [{"uri": uri}], None, time.time() + 60, LOCAL)["urls"] == {
        "GET " + uri: uri + "?s"
    }
    with pytest.raises(NoCompatibleAccess):
        signed.bind("t", [], base + "/write", time.time() + 60, LOCAL)
    with closing(LocalMaster(tmp_path, storage=signed)) as m:
        m.create_grant(Grant("g", managed_output_prefix=base + "/write"))
        for op in (m.plan, m.submit):
            with pytest.raises(NoCompatibleAccess):
                op("g", TaskSpec.parse(job()))
        assert not m.leases()


class Remotes(RcloneTransport):
    def __init__(self):
        self.calls = []

    def call(self, *args):
        return b'{"ID":"object","Size":3,"Hashes":{"md5":"abc"}}'

    def token(self, remote, min_ttl_s=1800):
        self.calls.append(remote)
        return remote + "-access", time.time() + 3600 + len(self.calls) * 100


def test_mixed_drive_bindings_restart_and_refresh_config(tmp_path):
    (tmp_path / "targets.toml").write_text(
        "[master]\nheartbeat_timeout_s=123\ndrive_refresh_interval_s=10\ndrive_refresh_lead_s=2\npoll_interval_s=3\n"
    )
    dev = Device(tmp_path / "slots")
    dev.fast_poll = False
    transport = Remotes()
    drive = GDriveAdapter(transport, api_timeout_s=3, transfer_timeout_s=7)
    names = ["alpha", "beta"]
    inputs = [f"gdrive://{name}/data/{name}" for name in names]
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(drive.path, inputs)) == [f"{n}:data/{n}" for n in names]
    assert drive.remote == ""
    with closing(LocalMaster(tmp_path, {"mock": dev}, storage=drive)) as m:
        assert m.heartbeat_timeout_s == 123
        m.create_grant(Grant("g", ("mock",), tuple(inputs), budgets={"CU": Budget()}))
        t = m.submit("g", TaskSpec(("train",), inputs=tuple(inputs)))
        assert t["retry_after_s"] == 3
        d = m.db.one(DEV, t["device_lease"])
        assert sorted(transport.calls) == names
        m.refresh(d, d["created_at"] + 9)
        assert not dev.messages
        m.refresh(d, d["created_at"] + 11)
        assert {p["storage_id"]: p["access_token"] for _, _, p in dev.messages} == {
            "gdrive:" + n: n + "-access" for n in names
        }
        assert not drive.remote
        m.stop(t["run"])


@pytest.mark.parametrize("driver", ["gdrive", "http"])
def test_control_plane_retries_rate_limit_and_server_error(tmp_path, driver):
    calls = []

    class Service(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append(self.path)
            if len(calls) < 3:
                self.send_error(429 if len(calls) == 1 else 503)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"abc")

    with endpoint(Service) as base:
        if driver == "http":
            adapter = HTTPStorageAdapter(base, api_timeout_s=1, transfer_timeout_s=2)
            uri = base + "/x"
        else:
            adapter = GDriveAdapter(Remotes(), api_base=base, api_timeout_s=1, transfer_timeout_s=2)
            uri = "gdrive://alpha/x"
            plan = adapter.bind("t", [{"uri": uri}], None, time.time() + 10, LOCAL)
            assert plan["api_timeout_s"] == 1 and plan["transfer_timeout_s"] == 2
        assert adapter.read_small(uri) == b"abc" and len(calls) == 3


def test_cli_interval_events_and_cached_reuse_headroom(tmp_path):
    (tmp_path / "targets.toml").write_text("[compute.local]\ndisk_gb=10\n")
    root = tmp_path / "data"
    root.mkdir()
    (root / "x").write_bytes(b"x")
    cli(tmp_path, "grant", "create", "g", json.dumps({"readonly_roots": [str(root)]}))
    spec = job(inputs=[str(root / "x")], needs={"disk_gb": 8}, duration_s=90, keep_warm_s=25)
    t = cli(tmp_path, "run", "submit", "g", json.dumps(spec), "--interval", "0.03")
    with closing(LocalMaster(tmp_path)) as m:
        next_spec = spec | {"duration_s": 10, "reuse_policy": "require", "keep_warm_s": 0}
        assert not m.plan("g", TaskSpec.parse(next_spec))[0].warnings
        assert (
            "DISK_HEADROOM_BELOW_2X"
            in m.plan("g", TaskSpec.parse(next_spec | {"input_cache": "off"}))[0].warnings
        )
        m.release(t["device_lease"])
        cli(tmp_path, "wf", "create", "flow", "g", json.dumps({"train": job()}))
        assert cli(tmp_path, "wf", "tick", "flow", "--interval", "0.03")["status"] == "succeeded"
        rows = cli(tmp_path, "events", "--run", t["run"], "--limit", "1")
        assert len(rows) == 1 and rows[0]["run_id"] == t["run"]
        assert tool(m, "events", run=t["run"], limit=1) == rows


def test_blocked_probe_is_bounded_and_cannot_commit_later(tmp_path, monkeypatch):
    monkeypatch.setattr("ml_orch_v2.observations.PROBE_SECONDS", 0.25)
    dev = Device(tmp_path / "slots")
    started, unblock, returned = threading.Event(), threading.Event(), threading.Event()

    class Slow(LocalFSStorage):
        def read_small(self, uri):
            started.set()
            unblock.wait(8)
            try:
                return super().read_small(uri)
            finally:
                returned.set()

    with cloud(tmp_path, dev, storage=Slow()) as m, ThreadPoolExecutor(1) as pool:
        t = m.submit("g", TaskSpec(("run",), duration_s=60, required_outputs=("result",)))
        write_terminal(tmp_path, t)
        with m.db.transaction() as c:
            c.execute("DROP TABLE events")
        probe = pool.submit(m.reconcile, time.time() + 61)
        try:
            assert started.wait(2)
            assert dev.reaped == [t["device_lease"]] and not m.leases()
            probe.result(timeout=4)
        finally:
            unblock.set()
        assert returned.wait(2)
        assert m.status(t["run"])["task_result"] == "lost"
        assert not m.db.rows("SELECT * FROM artifacts")
        m.reconcile()
        assert m.status(t["run"])["task_result"] == "succeeded"


def test_drive_configured_refresh_lead_survives_controller_restart(tmp_path):
    (tmp_path / "targets.toml").write_text(
        "[master]\ndrive_refresh_lead_s=12\ndrive_refresh_interval_s=8000\n"
    )
    dev = Device(tmp_path / "slots")
    transport = Remotes()
    with closing(LocalMaster(tmp_path, {"mock": dev}, storage=GDriveAdapter(transport))) as m:
        uri = "gdrive://team/input"
        m.create_grant(Grant("g", ("mock",), (uri,), budgets={"CU": Budget()}))
        t = m.submit("g", TaskSpec(("train",), duration_s=8000, inputs=(uri,)))
        expiry = json.loads(m.db.one(TASK, t["run"])["token_expiries_json"])["gdrive"]
    with closing(LocalMaster(tmp_path, {"mock": dev}, storage=GDriveAdapter(transport))) as m:
        d = m.db.one(DEV, t["device_lease"])
        m.refresh(d, expiry - 13)
        assert transport.calls == ["team"] and not dev.messages
        m.refresh(d, expiry - 12)
        assert transport.calls == ["team", "team"] and len(dev.messages) == 1
        m.stop(t["run"])


def test_parallel_controllers_probe_once(tmp_path):
    dev = Device(tmp_path / "slots")
    reads = []

    class Counting(LocalFSStorage):
        def read_small(self, uri):
            reads.append(uri)
            return super().read_small(uri)

    with cloud(tmp_path, dev, storage=Counting()) as m:
        t = m.submit("g", TaskSpec(("train",), duration_s=60, required_outputs=("result",)))
        write_terminal(tmp_path, t)
        assert m.release(t["device_lease"], "DEADLINE")
        ready = threading.Barrier(4)

        def recover(_):
            with closing(LocalMaster(tmp_path, {"mock": dev}, storage=Counting())) as peer:
                ready.wait(5)
                peer.reconcile(time.time() + 61)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(recover, range(4)))
        assert len(reads) == 2 and sum(uri.endswith("terminal.json") for uri in reads) == 1
        assert m.status(t["run"])["task_result"] == "succeeded"
