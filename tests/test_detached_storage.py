"""Real agent, loopback object endpoints and a subprocess implementing the rclone metadata CLI."""

import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

import pytest
from test_e2e_chaos_stress import job, until

from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter
from ml_orch_v2.adapters.storage_http import HTTPStorageAdapter
from ml_orch_v2.adapters.storage_local import LocalFSStorage
from ml_orch_v2.agent.node_agent import download, drive_put, request
from ml_orch_v2.master import TASK, LocalMaster
from ml_orch_v2.protocols import SMALL, GuardedStorage, TreeCache
from ml_orch_v2.types import (
    Budget,
    ComputeCapabilities,
    Grant,
    NoCompatibleAccess,
    ReadOnlyViolationError,
    TaskSpec,
)
from ml_orch_v2.workflow import WorkflowEngine

LOCAL = ComputeCapabilities(
    network_zones=frozenset({"local", "internet"}), mounted_volumes=frozenset({"local"})
)


@contextmanager
def endpoint(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as srv:
        worker = threading.Thread(target=srv.serve_forever, args=(0.02,))
        worker.start()
        try:
            yield f"http://127.0.0.1:{srv.server_port}"
        finally:
            srv.shutdown()
            worker.join()


@pytest.mark.parametrize("driver", ["http", "posix"])
def test_storage_contract(tmp_path, http_root, driver):
    base = http_root if driver == "http" else str(tmp_path / "data")
    store = HTTPStorageAdapter(base) if driver == "http" else LocalFSStorage(root=base)
    root = base + "/folder"
    guard = GuardedStorage(store, root)
    data = b"123456"
    for i in range(3):
        guard.put_small(root + f"/file{i}", data)
    item = root + "/file0"
    assert store.seal(item).sha256 == hashlib.sha256(data).hexdigest()
    assert store.read_small(item) == data
    cache = TreeCache(store)
    assert cache.list_tree(root) is cache.list_tree(root)
    page = store.list(root, limit=1)
    assert page.cursor and len(store.list(root, cursor=page.cursor).objects) == 2
    assert guard.prune(root, frozenset([item])) == 2
    assert store.read_small(item) == data
    with pytest.raises(ValueError):
        guard.put_small(item, bytes(SMALL))
    with pytest.raises(ReadOnlyViolationError):
        guard.put_small(root + "/../outside", b"bad")
    if driver == "http":
        with request("GET", item, "", 2, headers={"Range": "bytes=2-"}) as r:
            assert r.status == 206 and r.read() == b"3456"


@pytest.mark.parametrize(
    "caps",
    [
        ComputeCapabilities(
            protocols=frozenset({"http"}),
            network_zones=LOCAL.network_zones,
            mounted_volumes=LOCAL.mounted_volumes,
        ),
        ComputeCapabilities(network_zones=frozenset({"lab"}), mounted_volumes=LOCAL.mounted_volumes),
        ComputeCapabilities(network_zones=LOCAL.network_zones),
    ],
)
def test_incompatible_before_billing(tmp_path, caps):
    backend = MockCloudCompute(tmp_path / "devices")
    backend.capabilities = caps
    with closing(LocalMaster(tmp_path, {"mock": backend})) as m:
        m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
        with pytest.raises(NoCompatibleAccess) as exc:
            m.submit("g", TaskSpec(("train",)))
        assert exc.value.code == "NO_COMPATIBLE_ACCESS"
        assert not m.leases() and not m.db.rows("SELECT * FROM task_leases")


def test_named_services_alias_guard_and_read_intersection(tmp_path, http_root):
    (tmp_path / "targets.toml").write_text(f"""
[compute.worker]
type="ssh"
host="node"
gpus=[1]
hardware="L4"
network_zones=["lab"]
mounted_volumes=["lab-volume"]
ram_gb=50
disk_gb=70
[storage.shared]
type="posix"
root="shared"
volume_id="lab-volume"
reachable_from=["lab"]
[storage.data]
type="http"
base_url="{http_root}/data"
[storage.results]
type="http"
base_url="{http_root}/results"
reachable_from=["lab"]
""")
    with closing(LocalMaster(tmp_path)) as m:
        assert {"worker", "local"} <= m.compute.keys()
        assert {"shared", "local", "data", "results"} <= m.storages.keys()
        with pytest.raises(ReadOnlyViolationError):
            m.create_grant(
                Grant(
                    "bad",
                    readonly_roots=(str(tmp_path / "shared"),),
                    managed_output_prefix="store://shared/out",
                )
            )
        m.create_grant(Grant("g", ("worker",), ("store://data/",), "store://results/runs"))
        assert m.plan("g")[0].provider_id == "worker"
        m.storages["data"].put_small(http_root + "/data/x", b"payload")
        spec = TaskSpec.parse(m.prepare(job(inputs=["store://data/x"]), "g"))
        with pytest.raises(NoCompatibleAccess):
            m.submit("g", spec)
        assert not m.leases()
        m.create_grant(Grant("local", ("worker",), managed_output_prefix="store://shared/jobs"))
        assert m.plan("local")[0].hardware == "L4"


def test_detached_status_fence_recovery_and_output(tmp_path, http_root):
    (tmp_path / "targets.toml").write_text(f'[storage.out]\ntype="http"\nbase_url="{http_root}"')
    source = tmp_path / "data"
    source.mkdir()
    (source / "sample").write_bytes(b"abc")
    script = """import os,time
from pathlib import Path
assert (Path(os.environ["ML_INPUT_DIR"])/"sample").read_bytes()==b"abc"
print("password=forbidden",flush=True)
(Path(os.environ["ML_CKPT_DIR"])/'ready/8').write_bytes(b'weights')
time.sleep(1.4)
(Path(os.environ["ML_OUTPUT_DIR"])/"answer").write_bytes(b'42')
"""
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(
            Grant("g", readonly_roots=(str(source),), managed_output_prefix="store://out/jobs")
        )
        spec = m.prepare(
            job(
                script,
                inputs=[str(source / "sample")],
                required_outputs=["answer"],
                heartbeat_interval_s=0.12,
            ),
            "g",
        )
        task = m.submit("g", TaskSpec.parse(spec))
    ns = tmp_path / "bucket/jobs" / task["task_lease"]
    run = task["run"]
    until(lambda: (ns / "latest.json").exists() and (ns / "status.json").exists())
    with closing(LocalMaster(tmp_path)) as peer:
        peer.reconcile()
        assert peer.db.one(TASK, run)["last_heartbeat_at"]
        assert peer.fetch(run, peer.status(run)["checkpoint"]) == b"weights"
        assert (ns / "status.json").stat().st_size < 8192
    until(lambda: (ns / "terminal.json").exists())
    assert b"forbidden" not in (ns / "terminal.json").read_bytes()
    with closing(LocalMaster(tmp_path)) as peer:
        assert not peer.status(run)["receipt"]
        peer.reconcile()
        done = peer.status(run)
        assert done["task_result"] == "succeeded"
        assert peer.fetch(run, done["outputs"]["answer"]) == b"42"
        rows = peer.db.rows("SELECT DISTINCT storage_id FROM artifacts")
        assert {r["storage_id"] for r in rows} == {"local", "out"}


@pytest.mark.parametrize("field", [0, 1, 2])
def test_forged_terminal_and_status_do_not_cross_fence(tmp_path, field):
    backend = MockCloudCompute(tmp_path / "devices", {"H100": "running"})
    with closing(LocalMaster(tmp_path, {"mock": backend})) as m:
        m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
        t = m.submit("g", TaskSpec(("train",)))
        fence = [t["device_lease"], "1", t["task_lease"]]
        fence[field] = "42"
        ns = tmp_path / "runs" / t["task_lease"]
        ns.mkdir(parents=True)
        for name in ("status", "latest", "terminal"):
            (ns / (name + ".json")).write_text(
                json.dumps({"fence": ":".join(fence), "ts": time.time(), "exit_code": 0, "seq": 3})
            )
        m.reconcile()
        row = m.db.one(TASK, t["run"])
        assert not row["receipt_ref"] and not row["last_heartbeat_at"] and not row["latest_ckpt_ref"]
        assert m.stop(t["run"])


def test_release_between_read_and_import(tmp_path):
    barrier = threading.Barrier(2, timeout=5)

    class Slow(LocalFSStorage):
        def read_small(self, uri):
            data = super().read_small(uri)
            barrier.wait()
            barrier.wait()
            return data

    backend = MockCloudCompute(tmp_path / "devices", {"H100": "running"})
    with closing(LocalMaster(tmp_path, {"mock": backend}, Slow())) as m, ThreadPoolExecutor(1) as pool:
        m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
        t = m.submit("g", TaskSpec(("train",)))
        ns = tmp_path / "runs" / t["task_lease"]
        ns.mkdir(parents=True)
        fence = f"{t['device_lease']}:1:{t['task_lease']}"
        (ns / "terminal.json").write_text(
            json.dumps({"fence": fence, "ts": time.time(), "exit_code": 0})
        )
        future = pool.submit(m.reconcile)
        barrier.wait()
        m.revoke("g")
        barrier.wait()
        future.result()
        assert not m.db.rows("SELECT * FROM artifacts")
        assert m.status(t["run"])["reason"] == "GRANT_REVOKED"


@pytest.mark.parametrize("driver", ["http", "gdrive"])
@pytest.mark.parametrize("hash_type", ["md5", "sha256"])
def test_direct_range_truncation_and_digest_retry(tmp_path, driver, hash_type):
    data = b"sealed"
    calls = []

    class Partial(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.headers["Authorization"] == "Bearer short"
            calls.append(self.headers.get("Range"))
            if len(calls) == 2:
                self.send_response(206)
                self.send_header("Content-Range", "bytes 3-5/6")
                self.send_header("Content-Length", "3")
                self.end_headers()
                self.wfile.write(b"bad")
            else:
                self.send_response(200)
                self.send_header("Content-Length", "6")
                self.end_headers()
                self.wfile.write(data[:3] if len(calls) == 1 else data)

    with endpoint(Partial) as url:
        plan = {"driver": driver, "access_token": "short", "api_base": url}
        item = {
            "uri": url + "/data",
            "file_id": "abc",
            "size_bytes": 6,
            hash_type: hashlib.new(hash_type, data).hexdigest(),
        }
        download(plan, item, tmp_path / "target", 2)
    assert calls == [None, "bytes=3-", None] and (tmp_path / "target").read_bytes() == data


def test_drive_resumable_probe_after_interrupted_chunk():
    data = b"a" * (16 << 20) + b"end"
    spans = []

    class Resumable(BaseHTTPRequestHandler):
        def do_GET(self):
            assert "includeItemsFromAllDrives=true" in self.path
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"files":[]}')

        def do_POST(self):
            assert self.path == "/upload/drive/v3/files?supportsAllDrives=true&uploadType=resumable"
            assert json.loads(self.rfile.read(int(self.headers["Content-Length"]))) == {
                "name": "ckpt-3",
                "parents": ["folder"],
            }
            self.send_response(200)
            self.send_header("Location", "/session")
            self.end_headers()

        def do_PUT(self):
            assert self.path == "/session"
            spans.append(self.headers["Content-Range"])
            block = self.rfile.read(int(self.headers["Content-Length"]))
            if len(spans) == 1:
                assert block == data[:-3]
                self.close_connection = True
                return
            if len(spans) == 2:
                self.send_response(308)
                self.send_header("Range", "bytes=0-16777215")
                self.end_headers()
                return
            assert block == b"end"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"id":"sealed"}')

    with endpoint(Resumable) as base:
        plan = {"api_base": base, "write_folder_id": "folder", "access_token": "temporary"}
        assert drive_put(plan, "ckpt-3", BytesIO(data), len(data), 4) == "sealed"
    assert spans == ["bytes 0-16777215/16777219", "bytes */16777219", "bytes 16777216-16777218/16777219"]


RCLONE = r"""
import hashlib,json,sys
from pathlib import Path
root=Path(__file__).parent
_,cmd,*args=sys.argv[1:]
with (root/"calls").open("a") as f:
    print(cmd,*args,file=f)
if cmd=="about":
    assert args==["research:","--json"]
    (root/"renewed").touch()
    print("{}")
elif cmd=="config":
    assert args==["dump"]
    expiry="2099" if (root/"renewed").exists() else "2001"
    token={"access_token":"short-lived","refresh_token":"never-export","expiry":expiry+"-01-01T00:00:00Z"}
    print(json.dumps({"research":{"token":json.dumps(token),"client_secret":"do-not-copy"}}))
elif cmd=="lsjson":
    if "--stat" in args:
        assert "--hash" in args
        name=args[-1].split("/")[-1]
        path=root/"drive"/name
        if not path.is_file(): sys.exit(4)
        print(json.dumps({"Size":path.stat().st_size,"ID":name,"Hashes":{"md5":hashlib.md5(path.read_bytes()).hexdigest()}}))
    else:
        assert args[:3]==["-R","--files-only","--hash"]
        print(json.dumps([{"Path":"dataset","Size":6,"ID":"dataset","Hashes":{"MD5":hashlib.md5(b"sample").hexdigest()}}]))
else:
    sys.exit(9)
"""


@pytest.mark.parametrize("drive_output", [True, False])
def test_real_rclone_metadata_and_detached_drive_rest(tmp_path, http_root, drive_output):
    root = tmp_path / "drive"
    root.mkdir()
    (root / "dataset").write_bytes(b"sample")
    fake = tmp_path / "rclone.py"
    fake.write_text(RCLONE)
    calls = []
    folders = []

    class Drive(BaseHTTPRequestHandler):
        def reply(self, body):
            calls.append((self.command, self.path))
            assert self.headers["Authorization"] == "Bearer short-lived"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

        def do_GET(self):
            if self.path.startswith("/drive/v3/files?"):
                self.reply({"files": []})
            else:
                assert self.path.startswith("/drive/v3/files/") and self.path.endswith(
                    "?supportsAllDrives=true&alt=media"
                )
                self.reply((root / self.path.split("?")[0].split("/")[-1]).read_bytes())

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/drive/v3/files?supportsAllDrives=true":
                folders.append(body["name"])
                self.reply({"id": "dir-" + body["name"]})
            else:
                assert body["parents"] == ["dir-" + folders[-1]]
                self.session(body["name"])

        def session(self, name):
            self.send_response(200)
            self.send_header("Location", "/upload/" + name)
            self.end_headers()

        def do_PATCH(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.session(self.path.split("?")[0].split("/")[-1])

        def do_PUT(self):
            name = self.path.split("/")[-1]
            data = self.rfile.read(int(self.headers["Content-Length"]))
            (root / name).write_bytes(data)
            self.reply({"id": name})

    with endpoint(Drive) as base:
        drive = GDriveAdapter(
            storage_id="data",
            root="gdrive://research/",
            command=(sys.executable, str(fake)),
            api_base=base,
        )
        with closing(LocalMaster(tmp_path, storage=drive)) as master:
            target = "store://data/output" if drive_output else http_root + "/jobs"
            master.create_grant(
                Grant("g", readonly_roots=("store://data/input",), managed_output_prefix=target)
            )
            script = """import os,pathlib
assert not any(('short'+'-lived') in v for v in os.environ.values())
assert (pathlib.Path(os.environ['ML_INPUT_DIR'])/'input/dataset').read_bytes()==b'sample'
(pathlib.Path(os.environ['ML_OUTPUT_DIR'])/'answer').write_bytes(b'42')
(pathlib.Path(os.environ['ML_CKPT_DIR'])/'ready/3').write_bytes(b'checkpoint')
"""
            spec = job(script, required_outputs=["answer"], input_roots=["store://data/input"])
            planned = WorkflowEngine(master).plan("g", {"first": spec, "second": spec})
            task = TaskSpec.parse(master.prepare(planned["first"], "g"))
            assert not calls
            log = (tmp_path / "calls").read_text()
            assert log.count("lsjson") == 1 and "lsjson -R --files-only --hash" in log
            t = master.submit("g", task)
            until(
                lambda: (
                    root / "terminal.json"
                    if drive_output
                    else tmp_path / "bucket/jobs" / t["task_lease"] / "terminal.json"
                ).exists()
            )
            master.reconcile()
            done = master.status(t["run"])
            assert done["task_result"] == "succeeded"
            assert master.fetch(t["run"], done["checkpoint"]) == b"checkpoint"
            assert master.fetch(t["run"], done["outputs"]["answer"]) == b"42"
            assert (tmp_path / "renewed").exists()
            assert folders == (["output", t["task_lease"]] if drive_output else [])
            assert ("GET", "/drive/v3/files/dataset?supportsAllDrives=true&alt=media") in calls
            for path in [*tmp_path.glob("state.db*"), *master.compute["local"].root.rglob("*")]:
                if path.is_file():
                    assert not any(
                        x in path.read_bytes() for x in (b"short-lived", b"never-export", b"do-not-copy")
                    )


def test_http_seal_uses_only_head_and_scopes_signed_urls():
    calls = []

    class Metadata(BaseHTTPRequestHandler):
        def do_HEAD(self):
            calls.append((self.command, self.path))
            self.send_response(200)
            self.send_header("Content-Length", str(2**40))
            self.send_header("X-Checksum-Sha256", "1" * 64)
            self.end_headers()

    with endpoint(Metadata) as base:
        item = base + "/dataset"
        signed = {
            "HEAD " + item: item + "?head",
            "GET " + item: item + "?read",
            "GET " + base + "/private": base + "?secret",
        }
        service = HTTPStorageAdapter(base, presigned_urls=signed)
        meta = service.seal(item)
        assert calls == [("HEAD", "/dataset?head")] and meta.size_bytes == 2**40
        plan = service.bind("task", [{"uri": item}], None, time.time() + 10, LOCAL)
        assert plan["urls"] == {"GET " + item: item + "?read"}


@pytest.mark.parametrize("failures", [2, 20])
def test_real_http_output_and_terminal_retries(tmp_path, failures):
    from ml_orch_v2.storage_server import server

    with server(tmp_path / "objects") as service:
        handler = service.RequestHandlerClass
        handle = handler.do_PUT
        tries = {}

        def put(self):
            name = self.path.split("/")[-1]
            tries[name] = tries.get(name, 0) + 1
            if (name == "out-first" and tries[name] <= failures) or (
                name == "terminal.json" and tries[name] < 3
            ):
                self.send_error(503)
            else:
                handle(self)

        handler.do_PUT = put
        worker = threading.Thread(target=service.serve_forever, args=(0.02,))
        worker.start()
        try:
            with closing(LocalMaster(tmp_path)) as m:
                m.create_grant(
                    Grant("g", managed_output_prefix=f"http://127.0.0.1:{service.server_port}/jobs")
                )
                script = """import os,pathlib
for name in ['first','second']:
    (pathlib.Path(os.environ['ML_OUTPUT_DIR'])/name).write_text(name)
"""
                t = m.submit(
                    "g",
                    TaskSpec.parse(
                        job(
                            script,
                            required_outputs=["first", "second"],
                            retry_backoff_s=[0.01, 0.02, 0.04, 0.08, 0.16],
                        )
                    ),
                )
                done = m.wait(t["run"])
                assert done["reason"] == ("MISSING_OUTPUT" if failures > 5 else None)
                assert "second" in done["outputs"]
                assert tries["terminal.json"] == 3 and tries["out-first"] == min(failures + 1, 6)
        finally:
            service.shutdown()
            worker.join()


def test_token_refresh_cross_process_memory_only(tmp_path):
    import os

    from ml_orch_v2.adapters.compute_local import LocalProcessCompute
    from ml_orch_v2.types import EnsureSpec, HardwareNeeds

    seen = []

    class Auth(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"files":[]}')

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.send_header("Location", "/session")
            self.end_headers()

        def do_PUT(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"id":"object"}')

        do_PATCH = do_POST

    backend = LocalProcessCompute(tmp_path)
    with endpoint(Auth) as base:
        config = {
            "stores": [
                {
                    "driver": "gdrive",
                    "storage_id": "drive",
                    "api_base": base,
                    "reads": [],
                    "namespace": "objects",
                    "write_folder_id": "folder",
                    "access_token": "initial-secret",
                }
            ]
        }
        task = TaskSpec.parse(job("import time;time.sleep(10)", heartbeat_interval_s=0.15))
        spec = EnsureSpec(backend.offers(HardwareNeeds())[0], task, "device:1:task", config)
        backend.ensure("device", spec, time.time() + 10, time.time() + 20)
        try:
            slot = tmp_path / "device/1"
            until(lambda: seen and (slot / ("endpoint" if os.name == "nt" else "refresh")).exists())
            from multiprocessing.connection import Client

            address = (slot / "endpoint").read_text() if os.name == "nt" else str(slot / "refresh")
            with Client(address) as broken:
                broken.send_bytes(b"invalid json")
            backend.send_control(
                "device", 1, {"storage_id": "drive", "access_token": "replacement-secret"}
            )
            until(lambda: "Bearer replacement-secret" in seen)
            assert seen[0] == "Bearer initial-secret"
            for path in slot.rglob("*"):
                if path.is_file() and path.name != "alive":
                    assert b"-secret" not in path.read_bytes()
        finally:
            assert backend.release("device").clean


def test_refresh_cadence_persists_after_master_restart(tmp_path):
    messages = []

    class Device(MockCloudCompute):
        def send_control(self, did, gen, payload):
            messages.append((did, gen, payload))

    class Refreshable(LocalFSStorage):
        def refresh_token(self):
            return "short"

    backend = Device(tmp_path / "slots", {"H100": "running"})
    with closing(LocalMaster(tmp_path, {"mock": backend}, Refreshable())) as master:
        master.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
        t = master.submit("g", TaskSpec(("train",), heartbeat_timeout_s=6000, duration_s=6000))
        start = master.db.one(TASK, t["run"])["created_at"]
        master.reconcile(start + 2099)
        assert not messages
        master.reconcile(start + 2101)
    with closing(LocalMaster(tmp_path, {"mock": backend}, Refreshable())) as peer:
        peer.reconcile(start + 3099)
        assert messages == [(t["device_lease"], 1, {"storage_id": "local", "access_token": "short"})]
        assert peer.stop(t["run"])


def test_slurm_bootstrap_runs_standalone_and_strips_launch_environment(tmp_path):
    import os
    import subprocess

    from ml_orch_v2.adapters.remote import RemoteConfig, batch_script
    from ml_orch_v2.types import EnsureSpec, Offer

    slot = tmp_path / "device/1"
    slot.mkdir(parents=True)
    command = "import os;assert 'ORCH_INIT' not in os.environ; print('ok')"
    plan = {
        "stores": [
            {
                "driver": "posix",
                "namespace": str(tmp_path / "outputs"),
                "reads": [],
                "access_token": "launch-secret",
            }
        ]
    }
    spec = EnsureSpec(Offer("slurm", "cpu", 4, 20), TaskSpec.parse(job(command)), "device:1:task", plan)
    script = batch_script(slot, spec, time.time() + 10, RemoteConfig())
    assert "launch-secret" not in script and "launch-secret" not in repr(spec)
    source = script.split("\n", 2)[2].rsplit("ML_ORCH_AGENT", 1)[0]
    subprocess.run(
        [sys.executable, "-I", "-"],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        input=source,
        text=True,
        env=os.environ | {"ORCH_INIT": script.assignment},
        check=True,
        timeout=10,
    )
    receipt = json.loads((tmp_path / "outputs/terminal.json").read_bytes())
    assert receipt["exit_code"] == 0 and receipt["tail"].strip() == "ok"
    assert (slot / "clean").exists() and not (slot / "sandbox").exists()


def test_remote_control_uses_short_connection_and_generation_directory(tmp_path):
    import subprocess

    from ml_orch_v2.adapters.compute_ssh import SSHAdapter

    def invoke(argv, *, input, timeout):
        assert "-R" not in argv and timeout == 3
        return subprocess.run(
            [sys.executable, "-I", "-"],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            input=input,
            text=True,
            timeout=timeout,
            capture_output=True,
            check=True,
        )

    slot = tmp_path / "remote/device/2"
    slot.mkdir(parents=True)
    ssh = SSHAdapter(
        "host",
        (0,),
        "cpu",
        16,
        40,
        remote_root=str(tmp_path / "remote"),
        runner=invoke,
        control_timeout_s=3,
    )
    ssh.send_control("device", 2, {"stop_by": 1234})
    assert json.loads((slot / "control.json").read_bytes()) == {"stop_by": 1234}
    assert not (slot.parent / "1").exists()
