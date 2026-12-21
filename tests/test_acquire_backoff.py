"""Offline capacity scheduling with real SQLite, worker processes and provider fences."""

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Barrier, Event

import pytest
from test_astra_regressions import CapturingCloud
from test_audit_fixes_b import failed_parent
from test_m2_backends_wf_mcp import Commands

from ml_orch_v2 import acquisition, mcp
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.compute_slurm import SlurmAdapter
from ml_orch_v2.master import LocalMaster, costs
from ml_orch_v2.types import (
    Budget,
    BudgetExceeded,
    CapacityUnavailable,
    Grant,
    HardwareNeeds,
    IdempotencyConflict,
    OrchError,
    ReleaseResult,
    TaskSpec,
    WarmDeviceUnavailable,
)
from ml_orch_v2.workflow import WorkflowEngine


class Clock:
    def __init__(self):
        self.now = time.time()

    def __call__(self):
        return self.now


class Cloud(MockCloudCompute):
    def __init__(self, path, clock):
        super().__init__(path, {"G4": "503", "H100": "503"})
        self.catalog[1] = replace(self.catalog[1], hardware="G4")
        self.clock = clock
        self.latency = 0
        self.calls = []

    def ensure(self, did, assignment, *args):
        self.calls.append((did, assignment.offer.hardware))
        self.clock.now += self.latency
        return super().ensure(did, assignment, *args)


def setup_cloud(tmp_path, **policy):
    clock = Clock()
    cloud = Cloud(tmp_path / "slots", clock)
    m = LocalMaster(tmp_path, {"mock": cloud}, clock=clock, uniform=lambda a, b: b)
    m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}, **policy))
    return m, cloud, clock


SPEC = TaskSpec(("train",), needs=HardwareNeeds(("G4",)), acquire_timeout_s=10000)
PAIR = replace(SPEC, needs=HardwareNeeds(("G4", "H100")))


def test_workflow_keeps_one_run_across_rounds_then_dispatches_successor(tmp_path):
    m, cloud, clock = setup_cloud(tmp_path, max_concurrent_devices=1)
    engine = WorkflowEngine(m)
    task = asdict(replace(PAIR, command=(sys.executable, "-c", "print(42)")))
    engine.create("wf", "g", {"M2": task, "M3": task | {"deps": ["M2"]}})
    first = engine.tick("wf")
    run = first["nodes"]["M2"]["run"]
    assert first["status"] == "active" and first["nodes"]["M3"]["status"] == "pending"
    assert m.status(run)["phase"] == "waiting_capacity"
    assert [gpu for _, gpu in cloud.calls] == ["G4", "H100"]
    cloud.faults.clear()
    clock.now += 10
    result = engine.watch("wf", interval=0.05)
    assert result["status"] == "succeeded" and result["nodes"]["M2"]["run"] == run
    assert [gpu for _, gpu in cloud.calls] == ["G4", "H100", "G4", "G4"]
    assert len({d for d, _ in cloud.calls}) == 4


def test_ten_clean_refusals_are_not_training_retries(tmp_path):
    m, cloud, clock = setup_cloud(tmp_path, max_retries_per_run=0)
    t = m.submit("g", SPEC)
    for n in range(1, 11):
        assert t["round"] == n and t["device_lease"] is None and not m.leases()
        with m.db.transaction() as c:
            assert costs(c, "g", "CU") == (0, 0)
        clock.now = t["next_attempt_at"]
        if n == 10:
            cloud.faults["G4"] = "running"
        t = m.advance_acquisition(t["run"])
    assert t["phase"] == "running" and len(cloud.calls) == 11
    assert m.leases()[0]["stop_by"] == clock.now + SPEC.duration_s
    assert m.db.one("SELECT count(*) n FROM task_leases WHERE root_run_id!=run_id")["n"] == 0


def test_pending_verify_late_instance_has_no_fallback(tmp_path):
    m, cloud, clock = setup_cloud(tmp_path)
    cloud.faults["G4"] = "pending"
    task = m.submit("g", PAIR)
    assert m.db.one(acquisition.RUN, task["run"])["state"] == "pending_verify"
    clock.now += 15
    m.reconcile(dispatch_due=True)
    cloud.late_create(task["device_lease"])
    m.reconcile(dispatch_due=True)
    assert m.advance_acquisition(task["run"])["phase"] == "running"
    assert cloud.calls == [(task["device_lease"], "G4")]
    assert m.stop(task["run"])


def test_two_masters_claim_each_candidate_once(tmp_path):
    m, cloud, clock = setup_cloud(tmp_path)
    t = m.submit("g", PAIR)
    clock.now = t["next_attempt_at"]
    peer = LocalMaster(tmp_path, m.compute, clock=clock)
    barrier = Barrier(2, timeout=6)

    def advance(master):
        barrier.wait()
        return master.advance_acquisition(t["run"])

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(advance, [m, peer]))
    assert {r["run"] for r in results} == {t["run"]}
    assert [gpu for _, gpu in cloud.calls] == ["G4", "H100"] * 2
    assert m.status(t["run"])["round"] == 2


def test_crash_after_clearance_recovers_same_round(tmp_path, monkeypatch):
    m, cloud, clock = setup_cloud(tmp_path)
    original = m.release

    def crash(*args, **kwargs):
        assert original(*args, **kwargs)
        raise SystemExit

    monkeypatch.setattr(m, "release", crash)
    with pytest.raises(SystemExit):
        m.submit("g", PAIR, "key")
    assert not m.leases()
    restarted = LocalMaster(tmp_path, m.compute, clock=clock)
    cloud.faults["H100"] = "running"
    run = restarted.submit("g", PAIR, "key")["run"]
    restarted.reconcile(dispatch_due=True)
    assert restarted.status(run)["phase"] == "running"
    assert [gpu for _, gpu in cloud.calls] == ["G4", "H100"]
    assert restarted.db.one(acquisition.RUN, run)["round_no"] == 1


@pytest.mark.parametrize("action", ["stop", "revoke", "expire"])
def test_cancellation_and_expiry_never_dispatch(tmp_path, action):
    expiry = time.time() + SPEC.duration_s + 5
    m, cloud, clock = setup_cloud(tmp_path, expires_at=expiry)
    t = m.submit("g", SPEC, "same")
    assert t["acquire_by"] == expiry - SPEC.duration_s
    assert m.poll_delay(300) <= 5
    if action == "stop":
        m.stop(t["run"])
    elif action == "revoke":
        m.revoke("g")
    clock.now = expiry
    restarted = LocalMaster(tmp_path, m.compute, clock=clock)
    restarted.reconcile(dispatch_due=True)
    result = restarted.advance_acquisition(t["run"])
    assert result["phase"] == "ended" and len(cloud.calls) == 1
    assert (
        result["reason"]
        == {"stop": "STOP", "revoke": "GRANT_REVOKED", "expire": "ACQUIRE_TIMEOUT"}[action]
    )


@pytest.mark.parametrize("latency", [0.001, 404])
def test_elapsed_time_credit_and_jitter_cap(tmp_path, latency):
    m, cloud, clock = setup_cloud(tmp_path)
    cloud.latency = latency
    start = clock.now
    t = m.submit("g", SPEC)
    for period in [10, 20, 40, 80, 160, 300, 300]:
        assert t["next_attempt_at"] == max(start + period, clock.now + 8)
        assert m.poll_delay(600) == pytest.approx(max(period - latency, 8), abs=1e-6)
        clock.now = start = t["next_attempt_at"]
        t = m.advance_acquisition(t["run"])


def test_blocked_ensure_services_sibling_deadline_and_refresh(tmp_path, monkeypatch):
    m, cloud, clock = setup_cloud(tmp_path)
    cloud.faults["H100"] = "running"
    sibling = m.submit("g", replace(SPEC, needs=HardwareNeeds(("H100",)), duration_s=5))
    did = sibling["device_lease"]
    refreshed, released = Event(), Event()
    original = cloud.ensure

    def blocked(*args):
        assert refreshed.wait(4)
        clock.now += 5
        assert released.wait(4)
        return original(*args)

    release = cloud.release

    def signal(device, ref):
        proof = release(device, ref)
        if device == did:
            released.set()
        return proof

    monkeypatch.setattr(cloud, "release", signal)
    monkeypatch.setattr(cloud, "ensure", blocked)
    monkeypatch.setattr(
        m, "refresh", lambda d, now: refreshed.set() if d["device_lease_id"] == did else None
    )
    assert m.submit("g", SPEC)["phase"] == "waiting_capacity"
    assert m.status(sibling["run"])["reason"] == "DEADLINE" and not m.leases()


def test_replay_ordinary_reconcile_and_status_never_dispatch(tmp_path):
    m, cloud, clock = setup_cloud(tmp_path, default_acquire_timeout_s=90)
    spec = replace(SPEC, acquire_timeout_s=None)
    t = m.submit("g", spec, "k")
    assert t["acquire_by"] == clock.now + 90
    clock.now += 15
    for _ in range(3):
        assert not mcp.call(m, "reconcile", {})["isError"]
        again = mcp.call(m, "run_status", {"run": t["run"]})["structuredContent"]["data"]
        for key in ("run", "acquire_by", "round", "next_attempt_at"):
            assert t[key] == again[key] == m.submit("g", spec, "k")[key]
    with pytest.raises(IdempotencyConflict):
        m.submit("g", SPEC, "k")
    assert len(cloud.calls) == 1
    cloud.faults["G4"] = "running"
    assert not mcp.call(m, "reconcile", {"dispatch_due": True})["isError"]
    assert len(cloud.calls) == 2 and m.status(t["run"])["phase"] == "running"


def test_slurm_native_queue_has_one_job(tmp_path, http_root):
    runner = Commands()
    slurm = SlurmAdapter("G4", 64, 100, root=tmp_path / "slots", runner=runner)
    clock = Clock()
    m = LocalMaster(tmp_path, {"slurm": slurm}, clock=clock)
    m.create_grant(Grant("g", ("slurm",), managed_output_prefix=http_root + "/jobs"))
    t = m.submit("g", replace(SPEC, acquire_timeout_s=10))
    for _ in range(3):
        clock.now += 500
        m.reconcile(dispatch_due=True)
        assert m.advance_acquisition(t["run"])["phase"] == "queued"
    assert list(runner.jobs) == ["901"] and len(runner.calls_for("sbatch")) == 1
    assert m.stop(t["run"])


@pytest.mark.parametrize("kind", ["unclean", "permanent"])
def test_no_fallback_when_uncertain_or_permanent(tmp_path, monkeypatch, kind):
    m, cloud, clock = setup_cloud(tmp_path)
    if kind == "unclean":
        monkeypatch.setattr(cloud, "release", lambda *args: ReleaseResult(False))
    else:

        def fail(did, *args):
            cloud.calls.append((did, "G4"))
            raise CapacityUnavailable("invalid request")

        monkeypatch.setattr(cloud, "ensure", fail)
    t = m.submit("g", PAIR)
    clock.now += 50
    m.reconcile(dispatch_due=True)
    assert m.status(t["run"])["phase"] == "ended" and len(cloud.calls) == 1


def test_budget_and_invalid_reuse_are_not_capacity(tmp_path):
    m, cloud, _ = setup_cloud(tmp_path)
    m.create_grant(Grant("bad", ("mock",), budgets={"CU": Budget(0)}))
    with pytest.raises(BudgetExceeded):
        m.submit("bad", SPEC)
    with pytest.raises(WarmDeviceUnavailable):
        m.submit("g", replace(SPEC, reuse_policy="require"))
    with pytest.raises(OrchError):
        m.submit("g", SPEC, reuse_device="missing")
    assert not cloud.calls and not m.db.rows("SELECT * FROM run_acquisitions WHERE state!='ended'")


def test_capacity_only_resume_does_not_spend_retry_budget(tmp_path):
    cloud = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    m = LocalMaster(tmp_path, {"mock": cloud})
    m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}, max_retries_per_run=1))
    parent = failed_parent(m, cloud)
    cloud.faults["H100"] = "503"
    args = {
        "run": parent,
        "key": "empty",
        "spec": {"needs": {"preferences": ["H100"]}},
        "acquire_timeout_s": 300,
    }
    first = mcp.call(m, "run_resume", args)["structuredContent"]["data"]
    assert first["phase"] == "waiting_capacity" and m.stop(first["run"])
    cloud.faults["H100"] = "running"
    assert m.resume(parent, request_key="real")["phase"] == "running"
    with pytest.raises(OrchError, match="retry limit"):
        m.resume(parent, request_key="another")


def test_cli_wait_and_detach_without_capacity(tmp_path):
    m = LocalMaster(tmp_path)
    m.create_grant(Grant("local", max_concurrent_devices=1))
    sibling = m.submit("local", TaskSpec((sys.executable, "-c", "import time; time.sleep(30)")))

    def cli(*args):
        p = subprocess.run(
            ["ml-orch-v2", "--json", "--root", str(tmp_path), *args],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=10,
            check=True,
            capture_output=True,
        )
        return json.loads(p.stdout)["data"]

    args = (
        "run",
        "submit",
        "local",
        json.dumps({"command": [sys.executable, "-c", "pass"]}),
        "--acquire-timeout-s",
    )
    try:
        queued = cli(*args, "120", "--no-wait")
        assert queued["phase"] == "waiting_capacity" and queued["round"] == 1
        assert cli("run", "status", queued["run"])["task_lease"] is None
        assert cli(*args, "0.4", "--interval", "300")["reason"] == "ACQUIRE_TIMEOUT"
        assert len(m.leases()) == 1
        assert cli("run", "stop", queued["run"])["task_result"] == "stopped"
        assert cli("reconcile", "--dispatch-due")[0]["device_lease_id"] == sibling["device_lease"]
    finally:
        m.stop(sibling["run"])


@pytest.mark.parametrize("action", ["stop", "revoke"])
def test_cancel_during_inflight_create_reaps_late_ack(tmp_path, monkeypatch, action):
    m, cloud, clock = setup_cloud(tmp_path)
    peer = LocalMaster(tmp_path, m.compute, clock=clock)
    original = cloud.ensure
    entered, proceed = Event(), Event()

    def paused(*args):
        entered.set()
        assert proceed.wait(5)
        return original(*args)

    cloud.faults["G4"] = "running"
    monkeypatch.setattr(cloud, "ensure", paused)
    with ThreadPoolExecutor(1) as pool:
        f = pool.submit(m.submit, "g", PAIR)
        assert entered.wait(5)
        run = peer.db.one("SELECT run_id FROM run_acquisitions")["run_id"]
        if action == "stop":
            peer.stop(run)
        else:
            peer.revoke("g")
        clock.now += 1  # Creation and its confirming inventory read occur after release.
        proceed.set()
        assert f.result()["phase"] == "ended"
    peer.reconcile(dispatch_due=True)
    assert not cloud.allocations and not m.leases() and len(cloud.calls) == 1


def test_slurm_confirmed_submission_quota_retries_only_before_acceptance(tmp_path, http_root):
    runner = Commands()
    calls = []

    def quota(argv, **kwargs):
        if argv[0] == "sbatch":
            calls.append(argv)
            if len(calls) == 1:
                return subprocess.CompletedProcess(argv, 1, "", "QOSMaxSubmitJobPerUserLimit")
        return runner(argv, **kwargs)

    slurm = SlurmAdapter("G4", 64, 100, root=tmp_path / "slots", runner=quota)
    clock = Clock()
    m = LocalMaster(tmp_path, {"slurm": slurm}, clock=clock)
    m.create_grant(Grant("g", ("slurm",), managed_output_prefix=http_root + "/jobs"))
    task = m.submit("g", SPEC)
    assert task["phase"] == "waiting_capacity" and not m.leases()
    clock.now = task["next_attempt_at"]
    m.reconcile(dispatch_due=True)
    clock.now += 60
    m.reconcile(dispatch_due=True)
    assert m.status(task["run"])["phase"] == "queued" and len(calls) == 2
    m.stop(task["run"])
