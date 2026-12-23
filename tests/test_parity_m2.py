"""End-to-end detached handoff, immutable staging and workflow policy tests."""

import hashlib
import json
import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.server import BaseHTTPRequestHandler

import pytest
from test_detached_storage import endpoint
from test_e2e_chaos_stress import CKPT, LOAD, job, until
from test_input_roots import SCRIPT, DriveListing

from ml_orch_v2.adapters.compute_local import LocalProcessCompute
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter
from ml_orch_v2.adapters.storage_http import HTTPStorageAdapter
from ml_orch_v2.adapters.storage_local import LocalFSStorage
from ml_orch_v2.agent import node_agent
from ml_orch_v2.master import DEV, LocalMaster
from ml_orch_v2.mcp import call
from ml_orch_v2.types import (
    Budget,
    Grant,
    IdempotencyConflict,
    OrchError,
    ReadOnlyViolationError,
    TaskSpec,
    WarmDeviceUnavailable,
)
from ml_orch_v2.workflow import WorkflowEngine


def cli(root, *args):
    result = subprocess.run(
        ["ml-orch-v2", "--json", "--root", str(root), *args],
        capture_output=True,
        timeout=25,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    return json.loads(result.stdout)["data"]


def tool(m, name, **args):
    response = call(m, name, args)["structuredContent"]
    assert response["ok"], response
    return response["data"]


def run(m, spec, grant="g", **kw):
    result = m.submit(grant, TaskSpec.parse(spec), **kw)
    status = m.wait(result["run"])
    assert status["task_result"] == "succeeded", (status, m.logs(result["run"]))
    return status


@pytest.fixture
def master(tmp_path):
    (tmp_path / "src").mkdir()
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g", readonly_roots=(str(tmp_path / "src"),), max_concurrent_devices=1))
        try:
            yield m
        finally:
            for device in m.leases():
                m.release(device["device_lease_id"])


def test_workflow_auto_handoff_under_single_device_limit(master):
    engine = WorkflowEngine(master)
    tool(
        master,
        "wf_create",
        workflow_id="w",
        grant_id="g",
        spec={
            "one": job(duration_s=100, keep_warm_s=30),
            "two": job(deps=["one"]),
        },
    )
    tool(master, "wf_patch", workflow_id="w", node_id="two", reuse_policy="prefer")
    a = engine.tick("w", wait=True)["nodes"]["one"]
    assert a["status"] == "succeeded"
    first = master.status(a["run"])
    assert master.plan("g", TaskSpec.parse(job(reuse_policy="require")))
    done = engine.tick("w", wait=True)
    assert done["status"] == "succeeded"
    second = master.status(done["nodes"]["two"]["run"])
    assert second["generation"] == 2 and second["device_lease"] == first["device_lease"]
    assert not master.leases() and len(master.db.rows("SELECT * FROM device_leases")) == 1


def test_require_checks_grant_capacity_hardware_deadline_and_health(master):
    m = master
    spec = TaskSpec.parse(job(reuse_policy="require"))
    for op in (m.plan, m.submit):
        with pytest.raises(WarmDeviceUnavailable):
            op("g", spec)
    assert not m.leases()
    first = run(m, job(duration_s=80, keep_warm_s=30, reuse_policy="prefer"))
    did = first["device_lease"]
    m.create_grant(Grant("other"))
    with pytest.raises(WarmDeviceUnavailable):
        m.submit("other", spec)
    with pytest.raises(WarmDeviceUnavailable):
        m.submit("g", TaskSpec.parse(job(needs={"preferences": ["H100"]})), reuse_policy="require")
    # #12: when allow_extension=False, a warm device with insufficient remaining stop_by is rejected.
    m.create_grant(Grant("noext", allow_extension=False))
    run(m, job(duration_s=80, keep_warm_s=30, reuse_policy="prefer"), "noext")
    with pytest.raises(WarmDeviceUnavailable):
        m.submit("noext", TaskSpec.parse(job(duration_s=100)), reuse_policy="require")
    m.create_grant(Grant("locked", allow_reuse=False))
    with pytest.raises(OrchError, match="forbids reuse"):
        m.submit("locked", spec)
    assert run(m, job(reuse_policy="prefer"), "locked")["generation"] == 1
    (m.compute["local"].root / did / "1/lost").touch()
    with pytest.raises(WarmDeviceUnavailable):
        m.submit("g", spec)
    assert m.db.one(DEV, did)["generation"] == 1
    assert run(m, job(reuse_policy="prefer"))["device_lease"] != did
    assert m.db.one(DEV, did)["device_released"]


def test_concurrent_require_claims_exactly_one_generation(master):
    first = run(master, job(duration_s=90, keep_warm_s=30))
    barrier = threading.Barrier(5, timeout=8)

    def compete(_):
        with closing(LocalMaster(master.root)) as peer:
            barrier.wait()
            try:
                return peer.submit("g", TaskSpec.parse(job(reuse_policy="require")))
            except WarmDeviceUnavailable:
                return None

    with ThreadPoolExecutor(5) as pool:
        (winner,) = [r for r in pool.map(compete, range(5)) if r]
    assert winner["device_lease"] == first["device_lease"] and winner["generation"] == 2
    assert master.wait(winner["run"])["task_result"] == "succeeded"


def test_auto_handoff_uses_reserved_budget_without_new_spend(tmp_path):
    local = LocalProcessCompute(
        tmp_path / "slot", billing_unit="CU", rate_per_hour=36, account_balance=5
    )
    with closing(LocalMaster(tmp_path, {"local": local})) as m:
        m.create_grant(Grant("g", budgets={"CU": Budget(max_total=1, min_balance=4)}))
        first = run(m, job(duration_s=100, keep_warm_s=20))
        did = first["device_lease"]
        before = m.db.one(DEV, did)
        second = run(m, job(reuse_policy="require"))
        after = m.db.one(DEV, did)
        assert second["device_lease"] == did and after["worst_case_cost"] == before["worst_case_cost"]
        assert after["stop_by"] == before["stop_by"]


@pytest.mark.parametrize("digest_header", ["sha256", "md5", "etag"])
def test_real_http_cache_hit_zero_redownload_same_inode_and_release(tmp_path, digest_header):
    data = b"immutable training input"
    sha = hashlib.sha256(data).hexdigest()
    reads = []

    class Origin(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            if digest_header == "sha256":
                self.send_header("X-Checksum-Sha256", sha)
            elif digest_header == "md5":
                import base64

                self.send_header("Content-MD5", base64.b64encode(hashlib.md5(data).digest()).decode())
            else:
                self.send_header("ETag", '"version-one"')
            self.end_headers()

        def do_GET(self):
            reads.append(self.path)
            self.do_HEAD()
            self.wfile.write(data)

    script = f"""import os
from pathlib import Path
p=Path(os.environ['ML_INPUT_DIR'])/'data.bin'
cache=p.parents[3]/'_cache'/'{sha}'
assert p.read_bytes()=={data!r} and not (p.stat().st_mode & 0o222)
assert p.samefile(cache) and p.stat().st_nlink>=2
print(p.stat().st_ino)
"""
    with endpoint(Origin) as base, closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g", readonly_roots=(base + "/dataset",)))
        ref = m.seal(base + "/dataset/data.bin", "dataset")
        first = run(m, job(script, inputs=[ref], duration_s=90, keep_warm_s=30))
        did = first["device_lease"]
        cache = m.compute["local"].root / did / "_cache"
        try:
            assert (cache / sha).read_bytes() == data and not (cache / sha).stat().st_mode & 0o222
            assert not list(cache.glob("*.tmp"))
            second = run(m, job(script, inputs=[ref], reuse_policy="require", keep_warm_s=20))
            assert m.logs(first["run"])["tail"] == m.logs(second["run"])["tail"]
            stats = m.diagnose(second["run"])["transfer"]
            assert stats["cache_hits"] == 1 and stats["cache_hit_bytes"] == len(data)
            assert stats["download_bytes"] == 0 and reads == ["/dataset/data.bin"]
        finally:
            assert m.release(did)
        assert not cache.exists()


def test_cache_eviction_corruption_and_off(master):
    src = master.root / "src"
    for name in ("a", "b", "c"):
        (src / name).write_bytes(name.encode() * 5)

    def task(name, **kw):
        script = f"import os,pathlib; assert (pathlib.Path(os.environ['ML_INPUT_DIR'])/'{name}').read_bytes()=={name.encode() * 5!r}"
        return job(script, inputs=[str(src / name)], keep_warm_s=30, **kw)

    first = run(master, task("a", duration_s=150))
    did = first["device_lease"]
    cache = master.compute["local"].root / did / "_cache"
    a, b, c = [cache / hashlib.sha256(n * 5).hexdigest() for n in (b"a", b"b", b"c")]
    a.chmod(0o600)
    a.write_bytes(b"wrong")
    repaired = run(master, task("a"), reuse_device=did)
    assert (
        a.read_bytes() == b"aaaaa"
        and master.diagnose(repaired["run"])["transfer"]["download_bytes"] == 5
    )
    os.utime(a, (1, 1))
    run(master, task("b", input_cache_max_bytes=5), reuse_device=did)
    assert not a.exists() and b.exists()
    run(master, task("c", input_cache="off"), reuse_device=did)
    assert not c.exists()
    run(master, task("c", input_cache_max_bytes=2), reuse_device=did)
    assert not b.exists() and not c.exists()


def test_tree_cache_concurrent_equal_content_and_crash_cleanup(master):
    src = master.root / "src"
    for name in ("a", "b", "c"):
        (src / name).write_bytes(b"same")
    spec = job("import time;time.sleep(15)", input_roots=[str(src)])
    task = master.submit("g", TaskSpec.parse(spec))
    did = task["device_lease"]
    backend = master.compute["local"]
    slot = backend.root / did / "1"
    path = slot.parent / "_cache" / hashlib.sha256(b"same").hexdigest()
    until(lambda: path.exists() and path.stat().st_nlink == 4)
    child = backend.children[slot]
    child.kill()
    child.wait(timeout=5)
    assert master.release(did)
    assert not path.parent.exists() and not (slot / "sandbox").exists()


def test_cache_copy_fallback(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.write_bytes(b"x")
    item = {
        "dir": "inputs",
        "uri": str(src),
        "sha256": hashlib.sha256(b"x").hexdigest(),
        "size_bytes": 1,
    }
    cache = node_agent.InputCache(tmp_path / "1", {"task": {}, "offer": {"reusable": True}})

    def no_links(*args):
        raise OSError("different volumes")

    monkeypatch.setattr(os, "link", no_links)
    path = tmp_path / "dest"
    cache.stage({"driver": "posix"}, item, path, 5)
    assert path.read_bytes() == b"x" and not path.stat().st_mode & 0o222
    assert not path.samefile(cache.root / item["sha256"])


@pytest.mark.parametrize("driver", ["posix", "http", "gdrive"])
def test_code_tree_task_and_frozen_workflow_all_drivers(tmp_path, http_root, driver, monkeypatch):
    class Drive(BaseHTTPRequestHandler):
        def do_GET(self):
            data = self.path.split("?")[0].split("/")[-1].encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    for name in ("a", "b"):
        directory = tmp_path / "bucket/dataset" / name
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text(name)
    with endpoint(Drive) as base:
        storage = {
            "posix": LocalFSStorage("data", str(tmp_path / "bucket")),
            "http": HTTPStorageAdapter(http_root, "data"),
            "gdrive": GDriveAdapter(
                DriveListing(2), storage_id="data", root="gdrive://research/", api_base=base
            ),
        }[driver]
        calls = []
        listing = storage.list_tree

        def counted(path):
            calls.append(path)
            return listing(path)

        monkeypatch.setattr(storage, "list_tree", counted)
        root = "store://data/dataset"
        with closing(LocalMaster(tmp_path, storage=storage)) as m:
            m.create_grant(Grant("g", readonly_roots=(root,)))
            spec = job(SCRIPT.replace("ML_INPUT_DIR", "ML_CODE_DIR"), code_root=root)
            run(m, spec)
            assert len(calls) == 1
            wf = WorkflowEngine(m)
            wf.create("w", "g", {"a": spec, "b": spec | {"deps": ["a"], "input_roots": [root]}})
            wf.patch("w", "b", {"duration_s": 40})
            assert wf.watch("w", interval=0.05)["status"] == "succeeded"
            assert len(calls) == 2


def test_code_root_conflict_and_authorization(master):
    with pytest.raises(OrchError, match="mutually exclusive"):
        TaskSpec.parse(job(code="a.py", code_root="b"))
    with pytest.raises(ReadOnlyViolationError):
        master.submit("g", TaskSpec.parse(job(code_root=str(master.root))))
    with pytest.raises(ReadOnlyViolationError):
        WorkflowEngine(master).create("w", "g", {"a": job(code_root=str(master.root))})


def test_cli_and_mcp_resume_replay_and_hotfix(master):
    src = master.root / "src"
    (src / "fix.py").write_text("print('new code')")
    first = run(master, job(CKPT, duration_s=150, keep_warm_s=40, code_root=str(src)))
    did = first["device_lease"]
    args = (
        "run",
        "resume",
        first["run"],
        json.dumps(job(LOAD, keep_warm_s=30)),
        "--reuse-device",
        did,
        "--reuse-policy",
        "never",
        "--key",
        "once",
    )
    second = cli(master.root, *args)
    assert second["task_result"] == "succeeded" and second["generation"] == 2
    assert cli(master.root, *args)["run"] == second["run"]
    with pytest.raises(IdempotencyConflict):
        master.resume(first["run"], request_key="once", reuse_device=did, duration_s=10)
    args = {
        "run": first["run"],
        "request_key": "twice",
        "reuse_policy": "require",
        "spec": job(
            LOAD + ";assert (pathlib.Path(os.environ['ML_CODE_DIR'])/'fix.py').exists()", keep_warm_s=0
        ),
        "resume_from": first["checkpoint"],
        "code": str(src / "fix.py"),
        "wait": True,
    }
    third = tool(master, "run_resume", **args)
    assert third["task_result"] == "succeeded" and third["generation"] == 3
    assert tool(master, "run_resume", **args)["run"] == third["run"]
    assert len(master.db.rows("SELECT * FROM task_leases")) == 3


def test_cli_submit_policy_and_mcp_explicit_resume(master):
    first = cli(
        master.root,
        "run",
        "submit",
        "g",
        json.dumps(job(CKPT, duration_s=100, keep_warm_s=30)),
        "--reuse-policy",
        "prefer",
    )
    second = tool(
        master,
        "run_resume",
        run=first["run"],
        key="k",
        reuse_device=first["device_lease"],
        spec=job(LOAD, keep_warm_s=0),
        wait=True,
    )
    assert second["generation"] == 2 and second["task_result"] == "succeeded"


@pytest.mark.parametrize("failed", [False, True])
def test_skip_pending_and_failed_unblocks_dependencies(master, failed):
    wf = WorkflowEngine(master)
    wf.create("w", "g", {"first": job("raise SystemExit(1)"), "next": job(deps=["first"])})
    if failed:
        assert wf.tick("w", wait=True)["status"] == "failed"
        result = tool(master, "wf_patch", workflow_id="w", node_id="first", skip=True)
    else:
        result = cli(master.root, "wf", "patch", "w", "first", "--skip")
    assert result["nodes"]["first"]["status"] == "skipped"
    assert wf.tick("w", wait=True)["status"] == "succeeded"
    with pytest.raises(OrchError):
        wf.patch("w", "next", {}, skip=True)


@pytest.mark.parametrize("refs", [{"inputs": ["@first/x"]}, {"resume_from": "@first/checkpoint"}])
def test_skip_rejects_bound_consumers_before_allocation(master, refs):
    wf = WorkflowEngine(master)
    wf.create("w", "g", {"first": job(required_outputs=["x"]), "next": job(deps=["first"], **refs)})
    wf.patch("w", "first", {}, skip=True)
    with pytest.raises(OrchError, match="skipped node first"):
        wf.tick("w")
    assert not master.leases()
    wf.patch("w", "next", {}, skip=True)
    assert wf.refresh("w")["status"] == "succeeded"


@pytest.mark.parametrize(
    "bad",
    [
        {"reuse_policy": "new"},
        {"input_cache": "on"},
        {"input_cache_max_bytes": -1},
        {"input_cache_max_bytes": True},
    ],
)
def test_invalid_options(bad):
    with pytest.raises(OrchError):
        TaskSpec.parse(job(**bad))


def test_skipped_dependency_does_not_starve_ready_sibling(master):
    wf = WorkflowEngine(master)
    wf.create(
        "w",
        "g",
        {
            "a": job(required_outputs=["x"]),
            "broken": job(deps=["a"], inputs=["@a/x"]),
            "independent": job(deps=["a"]),
        },
    )
    wf.patch("w", "a", {}, skip=True)
    with pytest.raises(OrchError, match="skipped node"):
        wf.tick("w", wait=True)
    nodes = wf.show("w")["nodes"]
    assert nodes["independent"]["status"] == "succeeded"
    assert nodes["broken"]["run"] is None
