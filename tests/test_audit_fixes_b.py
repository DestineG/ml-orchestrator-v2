"""Offline regressions for large assignments, experiment trees and durable cleanup."""

import base64
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace

import pytest
from test_astra_regressions import CapturingCloud
from test_detached_storage import LOCAL
from test_e2e_chaos_stress import checkpoint, job, publish, until
from test_m2_backends_wf_mcp import Commands, assignment
from test_parity_m3 import serving

from ml_orch_v2.adapters.compute_local import LocalProcessCompute
from ml_orch_v2.adapters.compute_slurm import SlurmAdapter
from ml_orch_v2.adapters.storage_http import HTTPStorageAdapter
from ml_orch_v2.agent.node_agent import request
from ml_orch_v2.http_scope import authorized
from ml_orch_v2.master import GRANT, TASK, LocalMaster
from ml_orch_v2.storage_server import server
from ml_orch_v2.types import (
    Budget,
    CapacityUnavailable,
    Grant,
    NoCompatibleAccess,
    ObjectMeta,
    OrchError,
    TaskSpec,
)
from ml_orch_v2.workflow import WorkflowEngine

FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def test_scoped_tree_real_2350_downloads_and_code_root(tmp_path):
    root = tmp_path / "objects"
    tree = root / "samples" / "nested"
    tree.mkdir(parents=True)
    for i in range(2350):
        (tree / f"training-example-{i:04}.bin").write_bytes(str(i).encode())
    (root / "program").mkdir()
    (root / "program" / "main.py").write_bytes(b"print(123)")
    headers = []
    with server(root, token="master") as srv, serving(srv) as base:
        handler = srv.RequestHandlerClass
        original = handler.do_GET

        def capture(self):
            if self.path.startswith("/samples/nested/"):
                headers.append(self.headers["Authorization"])
            original(self)

        handler.do_GET = capture
        adapter = HTTPStorageAdapter(base, "web", auth_mode="scoped", bearer_token="master")
        with closing(LocalMaster(tmp_path, storage=adapter)) as m:
            m.create_grant(Grant("g", readonly_roots=("store://web/samples", base + "/program")))
            script = """import os,pathlib
p=pathlib.Path(os.environ["ML_INPUT_DIR"])/"samples/nested"
assert len(list(p.iterdir()))==2350
assert (p/"training-example-2349.bin").read_bytes()==b"2349"
assert (pathlib.Path(os.environ["ML_CODE_DIR"])/"program/main.py").read_bytes()==b"print(123)"
"""
            spec = TaskSpec.parse(
                job(
                    script,
                    input_roots=["store://web/samples"],
                    code_root=base + "/program",
                    duration_s=180,
                    download_workers=6,
                    input_cache="off",
                )
            )
            assert m.plan("g", spec)
            t = m.submit("g", spec)
            result = m.wait(t["run"], 0.3)
            assert result["task_result"] == "succeeded", m.logs(t["run"])
        assert len(headers) == 2350 and len(set(headers)) == 1
        header = headers[0]
        assert len(header) < 1024 and header != "Bearer master"
        claims = json.loads(base64.urlsafe_b64decode(header[7:].split(".")[0]))
        assert claims["read_prefixes"] == ["/program", "/samples"] and not claims["reads"]
        assert authorized("master", header, "/samples/a", "HEAD")
        for path, method, listing in [
            ("/samples-other/a", "GET", False),
            ("/samples/a", "PUT", False),
            ("/samples", "GET", True),
            ("/samples/sub", "GET", True),
        ]:
            assert not authorized("master", header, path, method, listing)


def test_scoped_individual_objects_exceed_header_before_allocation(tmp_path):
    base = "https://objects.invalid"
    store = HTTPStorageAdapter(base, bearer_token="master")
    uris = [base + "/sets/" + ("x" * 90) + str(i) for i in range(400)]
    with pytest.raises(NoCompatibleAccess, match="Authorization"):
        store.bind("t", [{"uri": u} for u in uris], None, time.time() + 30, LOCAL)
    with closing(LocalMaster(tmp_path, storage=store)) as m:
        m.create_grant(Grant("g", readonly_roots=(base + "/sets",)))
        rows = [m._artifact_row("http", uri, "dataset", ObjectMeta(uri, 3, "a" * 64)) for uri in uris]
        m._insert_artifacts(rows)
        spec = TaskSpec(("train",), inputs=tuple(row[0] for row in rows))
        for op in (m.plan, m.submit):
            with pytest.raises(NoCompatibleAccess, match="Authorization"):
                op("g", spec)
        assert not m.db.rows("SELECT * FROM device_leases")


def test_slurm_large_manifest_real_bootstrap(tmp_path):
    runner = Commands()
    slurm = SlurmAdapter("cpu", 16, 32, root=tmp_path / "slots", runner=runner)
    path = tmp_path / "object"
    path.write_bytes(b"data")
    items = [
        {
            "dir": "inputs",
            "uri": str(path),
            "size_bytes": 4,
            "sha256": hashlib.sha256(b"data").hexdigest(),
            "name": f"blob-{i}",
            "relpath": f"samples/blob-{i}",
            "ref": "ref:" + "a" * 64,
            "storage_id": "local",
        }
        for i in range(420)
    ]
    plan = {
        "driver": "posix",
        "namespace": str(tmp_path / "out"),
        "storage_id": "local",
        "access_token": "short-secret",
        "reads": items,
    }
    task = TaskSpec.parse(
        job(
            "import os,pathlib; assert len(list((pathlib.Path(os.environ['ML_INPUT_DIR'])/'samples').iterdir()))==420",
            inputs=[x["ref"] for x in items],
            env={"EXTRA": "env-private"},
        )
    )
    spec = replace(assignment(slurm.offer), task=task, access_plan={"stores": [plan]})
    now = time.time()
    slurm.ensure("d1", spec, now + 30, now + 80)
    [(argv, script, _)] = runner.calls_for("sbatch")
    manifest = tmp_path / "slots/d1/1/manifest.json"
    assert len(json.dumps(items).encode()) + len(json.dumps(task.inputs)) > 128 * 1024
    assert len(script.assignment.encode()) < 8192 and "short-secret" in script.assignment
    assert len(json.loads(manifest.read_bytes())[0]) == 420
    if os.name != "nt":
        assert manifest.stat().st_mode & 0o777 == 0o600
    for secret in ("short-secret", "env-private"):
        assert secret not in manifest.read_text() and secret not in script and secret not in str(argv)
    source = script.split("\n", 2)[2].rsplit("ML_ORCH_AGENT", 1)[0]
    subprocess.run(
        [sys.executable, "-I", "-"],
        input=source,
        text=True,
        env=os.environ | {"ORCH_INIT": script.assignment},
        timeout=45,
        check=True,
        creationflags=FLAGS,
    )
    assert json.loads((tmp_path / "out/terminal.json").read_bytes())["exit_code"] == 0


def test_slurm_oversized_private_field_never_submitted(tmp_path):
    runner = Commands()
    slurm = SlurmAdapter("cpu", 16, 32, root=tmp_path, runner=runner)
    spec = replace(assignment(slurm.offer), task=TaskSpec(("noop",), env={"BIG": "x" * 131072}))
    with pytest.raises(CapacityUnavailable, match="ORCH_INIT"):
        slurm.ensure("d1", spec, time.time() + 30, time.time() + 60)
    assert not runner.calls_for("sbatch") and not (tmp_path / "d1/1/manifest.json").exists()


@pytest.mark.parametrize("args", [("-M", "lab"), ("--clusters=lab",)])
def test_slurm_cluster_reuse_and_refresh(tmp_path, args):
    runner = Commands()

    def invoke(argv, *, input=None, timeout):
        if argv[0] == "srun":
            runner.calls.append((argv, input, timeout))
            return subprocess.CompletedProcess(argv, 0, "", "")
        result = runner(argv, input=input, timeout=timeout)
        if argv[0] == "sbatch":
            result.stdout = "901\n"
        return result

    slurm = SlurmAdapter("cpu", 16, 32, root=tmp_path, runner=invoke, sbatch_args=args, reusable=True)
    spec = assignment(slurm.offer)
    now = time.time()
    slurm.ensure("d1", spec, now + 30, now + 90)
    runner.jobs["901"] = ("orch-d1", "RUNNING")
    (tmp_path / "d1/1/clean").touch()
    slurm.ensure("d1", replace(spec, fence="d1:2:t2"), now + 30, now + 90, "d1")
    slurm.send_control("d1", 2, {"storage_id": "gdrive", "access_token": "short-secret"})
    assert slurm.release("d1").clean
    assert len(runner.calls_for("srun")) == 2
    for command in ("srun", "scancel", "squeue"):
        assert runner.calls_for(command)
        assert all("--clusters=lab" in argv for argv, _, _ in runner.calls_for(command))


def failed_parent(m, dev):
    task = m.submit("g", TaskSpec(("train",)))
    checkpoint(dev.assignment, 1)
    publish(dev.assignment, "terminal", exit_code=1, outputs=[])
    m.reconcile()
    assert m.status(task["run"])["task_result"] == "failed"
    return task["run"]


def test_atomic_retry_budget_across_sibling_controllers_and_idempotent_replays(tmp_path):
    dev = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    with closing(LocalMaster(tmp_path, {"mock": dev})) as m:
        m.create_grant(
            Grant(
                "g", ("mock",), budgets={"CU": Budget()}, max_retries_per_run=1, max_concurrent_devices=8
            )
        )
        parent = failed_parent(m, dev)
        ready = threading.Barrier(8)

        def resume(i):
            with closing(LocalMaster(tmp_path, {"mock": dev})) as peer:
                ready.wait(10)
                try:
                    return i, peer.resume(parent, request_key=str(i))["run"]
                except OrchError as exc:
                    assert "retry limit" in str(exc)
                    return None

        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(resume, range(8)))
        [(winner, child)] = [r for r in results if r]
        assert m.resume(parent, request_key=str(winner))["run"] == child
        assert m.db.one(TASK, child)["root_run_id"] == parent
        assert len(m.db.rows("SELECT * FROM task_leases")) == 2


def test_backfill_nested_lineage_counts_branches_once_per_run(tmp_path):
    dev = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    with closing(LocalMaster(tmp_path, {"mock": dev})) as m:
        m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}, max_retries_per_run=2))
        root = failed_parent(m, dev)
        child = m.resume(root, request_key="child")["run"]
        checkpoint(dev.assignment, 2)
        publish(dev.assignment, "terminal", exit_code=1, outputs=[])
        m.reconcile()
        grandchild = m.resume(child, request_key="leaf")["run"]
        with m.db.transaction() as c:
            c.execute("DROP INDEX idx_task_root")
            c.execute("ALTER TABLE task_leases DROP COLUMN root_run_id")
    with closing(LocalMaster(tmp_path, {"mock": dev})) as m:
        assert [m.db.one(TASK, r)["root_run_id"] for r in (root, child, grandchild)] == [root] * 3
        with pytest.raises(OrchError, match="retry limit"):
            m.resume(root, request_key="fork")
        assert m.resume(child, request_key="leaf")["run"] == grandchild


@pytest.mark.parametrize("field", ["inputs", "resume_from"])
def test_missing_workflow_checkpoint_fails_consumer_permanently(tmp_path, field):
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g"))
        wf = WorkflowEngine(m)
        value = ["@a/checkpoint"] if field == "inputs" else "@a/checkpoint"
        wf.create("w", "g", {"a": job(), "b": job(deps=["a"], **{field: value})})
        wf.tick("w", wait=True)
        state = wf.tick("w")
        assert state["status"] == "failed"
        assert state["nodes"]["a"]["status"] == "succeeded"
        assert state["nodes"]["b"]["status"] == "failed"
        assert wf.tick("w") == state
        assert len(m.db.rows("SELECT * FROM task_leases")) == 1
        events = m.db.rows(
            "SELECT * FROM events WHERE event_type IN ('dependency_failed','dispatch_deferred')"
        )
        assert len(events) == 1 and "@a/checkpoint" in events[0]["payload_json"]


@pytest.mark.parametrize("field", ["code", "resume_from"])
def test_workflow_plan_rejects_incompatible_artifact_kinds(tmp_path, field):
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g"))
        wf = WorkflowEngine(m)
        nodes = {"a": job(required_outputs=["prog"]), "b": job(deps=["a"], **{field: "@a/prog"})}
        with pytest.raises(OrchError, match=field + " requires"):
            wf.plan("g", nodes)
        path = tmp_path / "artifact"
        path.touch()
        with pytest.raises(OrchError, match=field + " requires"):
            wf.plan("g", {"a": job(**{field: m.seal(path, "dataset")})})
        assert not m.leases()


def test_local_creator_process_dies_before_popen(tmp_path):
    # Exit the creator between durable mkdir/creating and process launch.
    code = """import os,sys
from pathlib import Path
from ml_orch_v2.adapters import compute_local
from ml_orch_v2.master import LocalMaster
from ml_orch_v2.types import Grant,TaskSpec
m=LocalMaster(Path(sys.argv[1]))
m.create_grant(Grant('g'))
compute_local.subprocess.Popen=lambda *a,**kw: os._exit(42)
m.submit('g',TaskSpec(('train',),create_timeout_s=0.25))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], timeout=15, check=False, creationflags=FLAGS
    )
    assert result.returncode == 42
    with closing(LocalMaster(tmp_path)) as m:
        [d] = m.leases()
        backend = m.compute["local"]
        slot = backend.root / d["device_lease_id"] / "1"
        assert (slot / "creating").is_file() and not (slot / "pid").exists()
        until(lambda: backend.inspect()[0].state == "lost")
        m.reconcile()
        assert not m.leases() and (slot.parent / "released").exists()
        assert m.db.one("SELECT task_result FROM task_leases")["task_result"] == "lost"


def test_local_markerless_old_slot_has_finite_lifetime(tmp_path):
    dev = LocalProcessCompute(tmp_path)
    slot = tmp_path / "empty/1"
    slot.mkdir(parents=True)
    assert dev.inspect()[0].state == "running"
    os.utime(slot, (1, 1))
    assert dev.inspect()[0].state == "lost"
    assert dev.release("empty").clean


def test_disconnected_http_retention_sparse_pin_and_restart_after_delete_failure(tmp_path):
    objects = tmp_path / "objects"
    dev = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    attempts = []
    with server(objects, token="master") as srv, serving(srv) as base:
        handler = srv.RequestHandlerClass
        original = handler.do_DELETE

        def intermittent(self):
            attempts.append(self.path)
            if len(attempts) == 1:
                self.send_error(403)
                return
            original(self)

        handler.do_DELETE = intermittent
        store = HTTPStorageAdapter(base, bearer_token="master")
        with closing(LocalMaster(tmp_path, {"mock": dev}, storage=store)) as m:
            m.create_grant(
                Grant("g", ("mock",), managed_output_prefix=base + "/runs", budgets={"CU": Budget()})
            )
            task = m.submit("g", TaskSpec(("train",), checkpoint_keep=2))
            spec = dev.assignment
            checkpoint(spec, 1)
            m.reconcile()
            ref = m.status(task["run"])["checkpoint"]
            with m.db.transaction() as c:
                c.execute("UPDATE artifacts SET pinned=1 WHERE artifact_ref=?", (ref,))
            # The master misses all intermediate uploads, including sequence gaps.
            for seq in (2, 4, 5, 12, 10**12):
                checkpoint(spec, seq)
            path = objects / "runs" / task["task_lease"]
            (path / "ckpt-1000000000001").touch()
            (path / "ckpt-07").touch()
            publish(spec, "terminal", exit_code=0, outputs=[])
            m.reconcile()
            assert not m.leases() and len(attempts) == 3
            assert (path / "ckpt-2").exists() and not (path / "ckpt-5").exists()
            assert m.db.one(TASK, task["run"])["checkpoint_gc_seq"] == 10**12
        with closing(LocalMaster(tmp_path, {"mock": dev}, storage=store)) as peer:
            peer.reconcile()
            assert peer.db.one(TASK, task["run"])["checkpoint_gc_seq"] is None
            assert {f.name for f in path.glob("ckpt-*")} == {
                "ckpt-1",
                "ckpt-12",
                "ckpt-1000000000000",
                "ckpt-1000000000001",
                "ckpt-07",
            }
            assert peer.fetch(task["run"], ref) == b"1"
            assert len(attempts) == 4
            peer.reconcile()
            assert len(attempts) == 4


def test_interrupted_http_part_expires_without_another_upload(tmp_path):
    with server(tmp_path, partial_ttl_s=0.15) as srv, serving(srv) as base:
        sha = hashlib.sha256(b"abcdef").hexdigest()
        headers = {"Content-Range": "bytes 0-2/6", "X-Checksum-Sha256": sha}
        with request("PUT", base + "/large", "", 3, b"abc", headers) as response:
            assert response.status == 308
        [part] = (tmp_path / ".orch-uploads").glob("*.part")
        assert part.read_bytes() == b"abc"
        until(lambda: not part.exists(), timeout=3)
        assert not (tmp_path / "large").exists()


def test_existing_checkpoint_watermark_backfilled_for_offline_files(tmp_path):
    dev = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    with closing(LocalMaster(tmp_path, {"mock": dev})) as m:
        m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
        task = m.submit("g", TaskSpec(("train",), checkpoint_keep=1))
        checkpoint(dev.assignment, 9)
        publish(dev.assignment, "terminal", exit_code=0, outputs=[])
        m.reconcile()
        ns = tmp_path / "runs" / task["task_lease"]
        (ns / "ckpt-4").write_bytes(b"old")
        with m.db.transaction() as c:
            c.execute("DROP INDEX idx_pending_gc")
            c.execute("ALTER TABLE task_leases DROP COLUMN checkpoint_gc_seq")
    with closing(LocalMaster(tmp_path, {"mock": dev})) as peer:
        peer.reconcile()
        assert {p.name for p in ns.glob("ckpt-*")} == {"ckpt-9"}
        assert peer.db.one(TASK, task["run"])["checkpoint_gc_seq"] is None


def test_named_origin_tree_respects_narrower_grant_on_sealed_ref(tmp_path):
    root = "store://web/"
    objects = tmp_path / "objects"
    (objects / "nested").mkdir(parents=True)
    (objects / "nested/sample").write_bytes(b"data")
    with server(objects, token="master") as srv, serving(srv) as base:
        store = HTTPStorageAdapter(base, "web", bearer_token="master")
        with closing(LocalMaster(tmp_path, storage=store)) as m:
            m.create_grant(Grant("tree", readonly_roots=(root,)))
            m.create_grant(Grant("file", readonly_roots=(root + "nested/sample",)))
            refs = m.seal_trees([root], "tree")[root]
            spec = TaskSpec(("noop",), inputs=tuple(refs))
            for grant in ("tree", "file"):
                row = m.db.one(GRANT, grant)
                access = m.access(row, m.files(row, spec), "t", time.time() + 30, LOCAL)
                plan = next(p for p in access["stores"] if p["storage_id"] == "web")
                header = "Bearer " + plan["access_token"]
                assert authorized("master", header, "/nested/sample", "GET")
                assert authorized("master", header, "/sibling", "GET") == (grant == "tree")
