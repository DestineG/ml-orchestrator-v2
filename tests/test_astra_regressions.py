"""Batch 2. Force each ordering at an observed boundary, without timing the scheduler."""

import json
import multiprocessing
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from queue import Queue

import pytest
from test_e2e_chaos_stress import PY, job, request, until
from test_m2_backends_wf_mcp import Commands, Drive, assignment
from test_neon_regressions import subprocess_provider

from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.compute_slurm import SlurmAdapter
from ml_orch_v2.adapters.compute_ssh import SSHAdapter
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter
from ml_orch_v2.adapters.storage_local import LocalFSStorage
from ml_orch_v2.agent import node_agent
from ml_orch_v2.master import DEV, TASK, LocalMaster
from ml_orch_v2.types import (
    Budget,
    BudgetExceeded,
    CapacityUnavailable,
    Grant,
    HardwareNeeds,
    OrchError,
    PendingVerify,
    TaskSpec,
)
from ml_orch_v2.workflow import WorkflowEngine


def remote_backend(kind, root, runner):
    if kind == "colab":
        return ColabAdapter(root=root / "slots", runner=runner)
    return SlurmAdapter("cpu", 16, 50, root=root / "slots", runner=runner)


def paused_create(kind, root, writing, resume, launch, return_handle):
    from ml_orch_v2.adapters import remote

    invoke = subprocess_provider(root)
    original = remote.write_marker

    def block(path, value):
        if path.name == "pending":
            writing.wait()
            resume.wait()
        original(path, value)

    remote.write_marker = block

    def runner(argv, **kw):
        if argv[:2] == ["colab", "new"] or argv[0] == "sbatch":
            launch.wait()
            return_handle.wait()
        return invoke(argv, **kw)

    provider = remote_backend(kind, root, runner)
    offer = provider.offers(HardwareNeeds())[0]
    try:
        provider.ensure("d1", assignment(offer), time.time() + 60, time.time() + 90)
    except PendingVerify:
        return
    raise AssertionError("late assignment returned to caller")


@pytest.mark.parametrize("kind", ["colab", "slurm"])
def test_claim_vs_release_process_barriers(tmp_path, kind, monkeypatch):
    from ml_orch_v2.adapters import remote

    (tmp_path / "balance").write_text("100")
    backend = remote_backend(kind, tmp_path, subprocess_provider(tmp_path))
    ctx = multiprocessing.get_context("spawn")
    writing, resume, launch, return_handle = [ctx.Barrier(2, timeout=12) for _ in range(4)]
    creator = ctx.Process(
        target=paused_create, args=(kind, tmp_path, writing, resume, launch, return_handle)
    )
    creator.start()
    try:
        writing.wait()
        contended = threading.Event()
        acquire = remote.lock_agent

        def observe_lock(fd):
            try:
                acquire(fd)
            except OSError:
                contended.set()
                raise

        monkeypatch.setattr(remote, "lock_agent", observe_lock)
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(backend.release, "d1")
            assert contended.wait(5) and not future.done()
            resume.wait()
            launch.wait()
            assert not future.result(timeout=5).clean
        # A delayed RPC can outlive even the visibility grace and an absence proof.
        marker = tmp_path / "slots/d1/1/pending"
        marker.write_text("0")
        if kind == "slurm":
            assert not backend.release("d1").clean
            os.utime(marker.parent / "absent", (time.time() - 5,) * 2)
        assert backend.release("d1").clean
        assert (tmp_path / "slots/d1/released").exists()
        return_handle.wait()
        creator.join(10)
        assert creator.exitcode == 0
        assert not (tmp_path / ("orch-d1" if kind == "colab" else "job")).exists()
        assert not backend.inspect() and backend.release("d1").clean
    finally:
        if creator.is_alive():
            creator.kill()
        creator.join(5)
        creator.close()


class Scheduler(Commands):
    def __init__(self):
        super().__init__()
        self.empty = 0
        self.reject_cancel = False

    def __call__(self, argv, **kw):
        if argv[0] == "squeue" and self.empty:
            self.empty -= 1
            return subprocess.CompletedProcess(argv, 0, "", "")
        if argv[0] == "scancel" and self.reject_cancel:
            return subprocess.CompletedProcess(argv, 1, "", "denied")
        return super().__call__(argv, **kw)


def test_slurm_exact_identity_reappearing_job_and_failed_scancel(tmp_path):
    cmd = Scheduler()
    provider = SlurmAdapter("cpu", 16, 20, root=tmp_path, runner=cmd)
    provider.ensure("d1", assignment(provider.offer), time.time() + 10, time.time() + 60)
    cmd.jobs["999"] = ("orch-d1", "RUNNING")
    assert provider.inspect("d1")[0].backend_ref == "901"
    cmd.empty = 1
    assert not provider.release("d1", "901").clean
    assert provider.inspect("d1")[0].backend_ref == "901"
    cmd.reject_cancel = True
    assert not provider.release("d1", "901").clean
    cmd.reject_cancel = False
    assert provider.release("d1", "901").clean
    assert list(cmd.jobs) == ["999"]
    assert all(argv[-1] == "901" for argv, _, _ in cmd.calls_for("scancel"))
    assert provider.release("d1").clean and not provider.inspect()
    assert list(cmd.jobs) == ["999"]


def test_slurm_ambiguous_unknown_id_never_cancels(tmp_path):
    cmd = Scheduler()
    cmd.jobs = {"901": ("orch-d1", "PENDING"), "999": ("orch-d1", "RUNNING")}
    provider = SlurmAdapter("cpu", 16, 20, root=tmp_path, runner=cmd)
    assert not provider.release("d1").clean
    assert not cmd.calls_for("scancel") and len(cmd.jobs) == 2


def test_late_ssh_release_cannot_clear_successor_owner(tmp_path):
    overlap = threading.Barrier(2, timeout=6)
    resume = threading.Barrier(2, timeout=6)
    cleaned = []

    def runner(argv, *, input, timeout):
        if "-R" not in argv:
            cleaned.append(input)
            if len(cleaned) == 1:
                overlap.wait()
                resume.wait()
        return subprocess.CompletedProcess(argv, 0, "", "")

    def peer():
        return SSHAdapter("user@host", (0,), "cpu", 32, 100, root=tmp_path, runner=runner)

    a, b = peer(), peer()
    spec = assignment(a.offer)
    a.ensure("d1", spec, time.time() + 10, time.time() + 60)
    with ThreadPoolExecutor(1) as pool:
        slow = pool.submit(a.release, "d1")
        overlap.wait()
        assert b.release("d1").clean
        b.ensure("d2", replace(spec, fence="d2:1:t2"), time.time() + 10, time.time() + 60)
        owner = (tmp_path / "owner").read_text()
        resume.wait()
        assert slow.result(timeout=6).clean
    assert (tmp_path / "owner").read_text() == owner and "d2" in owner
    assert b.release("d2").clean and "'d2'" in cleaned[-1]
    assert not (tmp_path / "owner").exists()


def cloud(root, provider):
    m = LocalMaster(root, {"mock": provider})
    m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget(5)}))
    return closing(m)


def test_stop_during_failed_ensure_blocks_fallback(tmp_path):
    started = threading.Barrier(2, timeout=6)
    resume = threading.Barrier(2, timeout=6)
    calls = []

    class Slow(MockCloudCompute):
        def ensure(self, did, s, *args):
            calls.append(s.offer.hardware)
            if len(calls) == 1:
                started.wait()
                resume.wait()
                raise CapacityUnavailable()
            return super().ensure(did, s, *args)

    provider = Slow(tmp_path / "slots", {"A100": "running"})
    with (
        cloud(tmp_path, provider) as master,
        closing(LocalMaster(tmp_path, master.compute)) as peer,
        ThreadPoolExecutor(1) as pool,
    ):
        future = pool.submit(master.submit, "g", TaskSpec(("train",)))
        started.wait()
        run = peer.db.one("SELECT run_id FROM task_leases")["run_id"]
        assert peer.stop(run)
        resume.wait()
        assert future.result(timeout=6)["task_result"] == "stopped"
        assert calls == ["H100"] and not master.leases()
        assert len(master.db.rows("SELECT * FROM task_leases")) == 1


def test_active_interim_cost_cannot_fund_sibling(tmp_path):
    class Meter(MockCloudCompute):
        def inspect(self, device_lease_id=None):
            return [replace(row, actual_cost=0.25) for row in super().inspect(device_lease_id)]

    provider = Meter(tmp_path / "slots", {"H100": "running"})
    with cloud(tmp_path, provider) as m:
        spec = TaskSpec(("train",), needs=HardwareNeeds(("H100",)))
        first = m.submit("g", spec)
        m.reconcile()
        assert m.leases()[0]["actual_cost"] is None
        with pytest.raises(BudgetExceeded):
            m.submit("g", replace(spec, duration_s=3240))
        provider.actual_cost = 0.25
        assert m.stop(first["run"])
        assert m.db.one(DEV, first["device_lease"])["actual_cost"] == 0.25


def test_revoke_commits_all_fences_before_first_provider_call(tmp_path):
    entered = threading.Barrier(2, timeout=6)
    resume = threading.Barrier(2, timeout=6)

    class Paused(MockCloudCompute):
        paused = False

        def release(self, *args):
            if not self.paused:
                self.paused = True
                entered.wait()
                resume.wait()
            return super().release(*args)

    provider = Paused(tmp_path / "slots", {"H100": "running"})
    with cloud(tmp_path, provider) as m, ThreadPoolExecutor(1) as pool:
        for _ in range(2):
            m.submit("g", TaskSpec(("train",), duration_s=300))
        revocation = pool.submit(m.revoke, "g")
        entered.wait()
        try:
            assert m.db.one("SELECT status FROM grants")["status"] == "revoked"
            assert all(row["release_requested"] for row in m.leases())
            assert not m.db.rows("SELECT * FROM task_leases WHERE NOT token_revoked OR phase!='ended'")
        finally:
            resume.wait()
        revocation.result()
        assert not m.leases()


def test_stale_heartbeat_when_inventory_unreachable(tmp_path):
    class Down(MockCloudCompute):
        def inspect(self, device_lease_id=None):
            raise OSError("provider inventory unavailable")

    with cloud(tmp_path, Down(tmp_path / "slots", {"H100": "running"})) as m:
        t = m.submit("g", TaskSpec(("train",), heartbeat_timeout_s=3))
        start = m.db.one(TASK, t["run"])["started_at"]
        m.reconcile(start + 2)
        assert m.leases()
        m.reconcile(start + 4)
        assert m.status(t["run"])["reason"] == "AGENT_LOST" and not m.leases()


def test_crash_between_workflow_submit_and_bind_freezes_resolved_inputs(tmp_path):
    data = tmp_path / "inputs"
    data.mkdir()
    source = data / "value"
    source.write_text("first")
    child = """from ml_orch_v2.master import LocalMaster
from ml_orch_v2.types import Grant
from ml_orch_v2.workflow import WorkflowEngine
import sys,os
from pathlib import Path
root=Path(sys.argv[1])
class Crash(LocalMaster):
    def submit(self,*a,**kw):
        run=super().submit(*a,**kw)
        assert self.wait(run['run'])['task_result']=='succeeded'
        os._exit(47)
m=Crash(root)
m.create_grant(Grant('g',readonly_roots=(str(root/'inputs'),)))
wf=WorkflowEngine(m)
wf.create('w','g',{'a':{'command':[sys.executable,'-c','pass'],'inputs':[str(root/'inputs/value')]}})
wf.tick('w')
"""
    p = subprocess.run([PY, "-c", child, str(tmp_path)], timeout=12, check=False)
    assert p.returncode == 47
    source.write_text("second")
    with closing(LocalMaster(tmp_path, compute={})) as m:
        wf = WorkflowEngine(m)
        assert wf.show("w")["nodes"]["a"]["task_lease"] is None
        result = wf.tick("w", wait=True)
        assert result["status"] == "succeeded"
        (original,) = m.db.rows("SELECT * FROM task_leases")
        assert result["nodes"]["a"]["run"] == original["run_id"]
        assert (
            m.submit("g", TaskSpec.parse(json.loads(original["spec_json"])), original["request_key"])[
                "run"
            ]
            == original["run_id"]
        )
        assert len(m.db.rows("SELECT * FROM artifacts WHERE kind='dataset'")) == 1
        assert len(m.db.rows("SELECT * FROM device_leases")) == 1


def test_workflow_reserved_checkpoint(tmp_path):
    with closing(LocalMaster(tmp_path)) as master:
        master.create_grant(Grant("g"))
        with pytest.raises(OrchError, match="checkpoint"):
            WorkflowEngine(master).create("w", "g", {"task": job(required_outputs=["checkpoint"])})


@pytest.mark.parametrize("drive", [False, True], ids=["local", "drive"])
def test_revoke_after_storage_ack_before_database_commit(tmp_path, drive):
    staged = threading.Barrier(2, timeout=6)
    resume = threading.Barrier(2, timeout=6)
    transport = Drive()

    class Paused(GDriveAdapter if drive else LocalFSStorage):
        def put(self, *args, **kw):
            result = super().put(*args, **kw)
            if args[1] == "checkpoint":
                staged.wait()
                resume.wait()
            return result

    storage = Paused(transport) if drive else Paused()
    provider = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    ns = "gdrive://test/runs" if drive else "runs"
    with (
        closing(LocalMaster(tmp_path, {"mock": provider}, storage=storage)) as m,
        ThreadPoolExecutor(1) as pool,
    ):
        m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}, managed_output_prefix=ns))
        t = m.submit("g", TaskSpec(("train",)))
        future = pool.submit(request, provider.assignment, "out/checkpoint/7?seq=7", b"weights", "PUT")
        staged.wait()
        assert not list(tmp_path.rglob("checkpoint/7/7"))
        assert not any(uri.endswith("/checkpoint/7/7") for uri in transport.objects)
        m.revoke("g")
        resume.wait()
        assert future.result(timeout=6)[0] == 403
        assert m.db.one(TASK, t["run"])["latest_ckpt_ref"] is None
        assert not m.db.rows("SELECT * FROM artifacts")
        until(lambda: not list(tmp_path.rglob(".part-*")) and not transport.objects)
        assert not list(tmp_path.rglob("latest.json"))
        assert not any(uri.endswith("/latest.json") for uri in transport.objects)


def test_drive_latest_visible_only_after_matching_sql_commit(tmp_path):
    seen = []

    class Observed(Drive):
        def move(self, src, dst):
            if dst.endswith("/latest.json"):
                seen.append(
                    m.db.rows(
                        "SELECT seq FROM artifacts a JOIN task_leases t ON t.latest_ckpt_ref=a.artifact_ref"
                    )
                )
            super().move(src, dst)

    with closing(LocalMaster(tmp_path, storage=GDriveAdapter(Observed()))) as m:
        m.create_grant(Grant("g", managed_output_prefix="gdrive://test/runs"))
        spec = job(
            "import os,pathlib;(pathlib.Path(os.environ['ML_CKPT_DIR'])/'ready/3').write_bytes(b'3')"
        )
        assert m.wait(m.submit("g", TaskSpec.parse(spec))["run"])["checkpoint"]
        assert seen == [[{"seq": 3}]]


def rpc_line(i, method, **params):
    return json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}) + "\n"


def test_mcp_requires_valid_initialize_and_id_before_mutation(tmp_path):
    def create(i):
        return rpc_line(i, "tools/call", name="grant_create", arguments={"grant_id": "g"})

    notify = '{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
    invalid = [False, True, None, {}, [], 1.5]
    lines = [
        rpc_line(None, "initialize"),
        notify,
        create("early"),
        rpc_line("init", "initialize"),
        notify,
        *(create(i) for i in invalid),
        create(0),
    ]
    result = subprocess.run(
        ["ml-orch-v2-mcp", "--root", str(tmp_path)],
        input="".join(lines),
        capture_output=True,
        text=True,
        timeout=8,
        check=True,
    )
    bad, early, init, *errors, ok = map(json.loads, result.stdout.splitlines())
    assert early["error"]["code"] == -32002
    assert init["id"] == "init" and "result" in init
    assert len(errors) == len(invalid)
    for response in [bad, *errors]:
        assert response["id"] is None and response["error"]["code"] == -32600
    assert ok["id"] == 0 and not ok["result"]["isError"]


def test_mcp_stop_and_ping_bypass_blocked_wait(tmp_path):
    started = tmp_path / "trainer.started"
    train = f"from pathlib import Path;import time;Path({str(started)!r}).touch();time.sleep(20)"
    replies = Queue()
    with subprocess.Popen(
        ["ml-orch-v2-mcp", "--root", str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as server:

        def read():
            for line in server.stdout:
                replies.put(json.loads(line))

        reader = threading.Thread(target=read)
        reader.start()

        def send(*lines):
            server.stdin.write("".join(lines))
            server.stdin.flush()

        try:
            send(
                rpc_line(1, "initialize"),
                rpc_line(2, "tools/call", name="grant_create", arguments={"grant_id": "g"}),
                rpc_line(
                    3,
                    "tools/call",
                    name="run_submit",
                    arguments={"grant_id": "g", "spec": job(train), "wait": True},
                ),
            )
            assert "result" in replies.get(timeout=5)
            assert not replies.get(timeout=5)["result"]["isError"]
            until(started.exists)
            with closing(LocalMaster(tmp_path)) as peer:
                run = peer.db.one("SELECT run_id FROM task_leases")["run_id"]
            send(rpc_line(4, "ping"))
            assert replies.get(timeout=3) == {"jsonrpc": "2.0", "id": 4, "result": {}}
            send(rpc_line(5, "tools/call", name="run_stop", arguments={"run": run}))
            results = {
                r["id"]: r["result"]["structuredContent"]["data"]
                for r in (replies.get(timeout=6), replies.get(timeout=6))
            }
            assert set(results) == {3, 5}
            assert all(r["task_result"] == "stopped" for r in results.values())
            server.stdin.close()
            assert server.wait(5) == 0
        finally:
            if server.poll() is None:
                server.kill()
            reader.join(5)


class CapturingCloud(MockCloudCompute):
    def ensure(self, did, spec, *args):
        self.assignment = spec
        return super().ensure(did, spec, *args)


def test_revoked_assignment_never_launches_trainer(tmp_path):
    provider = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    marker = tmp_path / "launched"
    with cloud(tmp_path, provider) as master:
        master.submit(
            "g", TaskSpec.parse(job(f"from pathlib import Path;Path({str(marker)!r}).touch()"))
        )
        master.revoke("g")
        spec = provider.assignment
        assert request(spec, "heartbeat", b"{}")[0] == 403
        slot = tmp_path / "late"
        slot.mkdir()
        subprocess.run(
            [PY, "-I", node_agent.__file__],
            cwd=slot,
            check=True,
            timeout=6,
            input=json.dumps(asdict(spec) | {"stop_by": time.time() + 15}),
            text=True,
        )
        assert (slot / "clean").is_file()
        assert not marker.exists()


def test_checkpoint_retirement_while_trainer_alive(tmp_path):
    script = """import os,time
from pathlib import Path
ready=Path(os.environ['ML_CKPT_DIR'])/'ready'
for seq in range(1,93):
    tmp=ready/'writing'
    tmp.write_text(str(seq))
    tmp.replace(ready/str(seq))
end=time.monotonic()+6
while any(ready.iterdir()) and time.monotonic()<end:
    time.sleep(.03)
assert not list(ready.iterdir())
"""
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g"))
        t = m.wait(m.submit("g", TaskSpec.parse(job(script)))["run"])
        assert t["task_result"] == "succeeded" and m.fetch(t["run"], t["checkpoint"]) == b"92"


def test_cgroup_v2_nested_membership_and_fallback(tmp_path):
    root = tmp_path / "cgroup"
    group = root / "slurm/job-123"
    group.mkdir(parents=True)
    (root / "memory.current").write_text("9999")
    (group / "memory.current").write_text("42")
    (group / "memory.events").write_text("oom_kill 2\n")
    proc = tmp_path / "membership"
    proc.write_text("1:cpu:/other\n0::/slurm/job-123\n")
    assert node_agent.telemetry(root, proc) == {"current": 42, "oom_kill": 2}
    for bad in ("0::/missing", "0::/../", "1:cpu:/other"):
        proc.write_text(bad)
        assert node_agent.telemetry(root, proc) == {"current": 9999}
    proc.unlink()
    assert node_agent.telemetry(root, proc) == {"current": 9999}


@pytest.mark.parametrize(
    ("code", "kills", "reason"),
    [(-9, 1, "OOM"), (137, 2, "OOM"), (137, 0, "EXIT_NONZERO"), (1, 1, "EXIT_NONZERO")],
)
def test_oom_requires_killed_exit_and_cgroup_evidence(tmp_path, code, kills, reason):
    provider = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    with cloud(tmp_path, provider) as m:
        t = m.submit("g", TaskSpec(("train",)))
        body = json.dumps({"exit_code": code, "memory": {"oom_kill": kills}}).encode()
        assert request(provider.assignment, "receipt", body)[0] == 200
        provider.allocations[t["device_lease"]] = "finished"
        m.reconcile()
        assert m.status(t["run"])["reason"] == reason


def test_rejected_submission_does_not_adopt_same_name_job(tmp_path):
    cmd = Scheduler()
    cmd.jobs = {"999": ("orch-d1", "RUNNING")}

    def reject(argv, **kw):
        if argv[0] == "sbatch":
            return subprocess.CompletedProcess(argv, 1, "", "QOSMaxJobsPerUserLimit")
        return cmd(argv, **kw)

    provider = SlurmAdapter("cpu", 16, 20, root=tmp_path, runner=reject)
    with pytest.raises(CapacityUnavailable):
        provider.ensure("d1", assignment(provider.offer), time.time() + 10, time.time() + 60)
    assert not provider.inspect()
    assert provider.release("d1").clean
    assert not cmd.calls_for("scancel") and list(cmd.jobs) == ["999"]
