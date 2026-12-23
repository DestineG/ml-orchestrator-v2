"""Acquisition audit regressions: admission fences, provider evidence and liveness."""

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Event

import pytest
from test_acquire_backoff import PAIR, SPEC, setup_cloud
from test_astra_regressions import CapturingCloud
from test_audit_fixes_b import failed_parent
from test_e2e_chaos_stress import until
from test_m2_backends_wf_mcp import assignment

from ml_orch_v2 import acquisition
from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.compute_local import LocalProcessCompute
from ml_orch_v2.adapters.compute_slurm import SlurmAdapter
from ml_orch_v2.master import DEV, LocalMaster, costs
from ml_orch_v2.types import (
    BalanceBelowFloor,
    Budget,
    BudgetExceeded,
    CapacityBusy,
    CapacityUnavailable,
    Grant,
    HardwareNeeds,
    NoCompatibleAccess,
    PendingVerify,
    ReleaseResult,
    StaleLease,
    TaskSpec,
    WarmDeviceUnavailable,
)
from ml_orch_v2.workflow import WorkflowEngine


@pytest.mark.parametrize("clean", [True, False])
def test_late_instance_freezes_run_before_cleanup(tmp_path, monkeypatch, clean):
    m, cloud, clock = setup_cloud(tmp_path)
    t = m.submit("g", SPEC)
    did = cloud.calls[0][0]
    cloud.late_create(did)
    clock.now = t["next_attempt_at"]
    entered, go = Event(), Event()
    original = cloud.release

    def blocked(*args):
        entered.set()
        assert go.wait(6)
        return original(*args) if clean else ReleaseResult(False)

    monkeypatch.setattr(cloud, "release", blocked)
    peer = LocalMaster(tmp_path, m.compute, clock=clock)
    with ThreadPoolExecutor(1) as pool:
        f = pool.submit(m.reconcile, dispatch_due=True)
        try:
            assert entered.wait(5)
            q = peer.db.one(acquisition.RUN, t["run"])
            assert q["cancel_requested"] and q["next_attempt_at"] is None
            peer.advance_acquisition(t["run"])
        finally:
            go.set()
        f.result()
    peer.reconcile(dispatch_due=True)
    assert len(cloud.calls) == 1 and peer.db.one(DEV, did)["creation_state"] == "OBSERVED"
    assert peer.status(t["run"])["reason"] == "LATE_CREATE"


@pytest.mark.parametrize("change", ["device_released=0,phase='releasing'", "creation_state='OBSERVED'"])
def test_reservation_rechecks_history_inside_transaction(tmp_path, change):
    m, cloud, clock = setup_cloud(tmp_path)
    t = m.submit("g", SPEC)
    with m.db.transaction() as c:
        c.execute(f"UPDATE device_leases SET {change}")
    clock.now = t["next_attempt_at"]
    assert m.advance_acquisition(t["run"])["phase"] == "ended"
    assert len(cloud.calls) == 1


@pytest.mark.parametrize(
    "message,expected",
    [
        ("transport reset after 503 ms", PendingVerify),
        ("HTTP 503 Service Unavailable", CapacityBusy),
        ("503 capacity unavailable", CapacityBusy),
    ],
)
def test_colab_requires_explicit_refusal(tmp_path, message, expected):
    def runner(argv, **kwargs):
        if argv[1] == "new":
            return subprocess.CompletedProcess(argv, 1, "", message)
        return subprocess.CompletedProcess(argv, 0, "", "")

    a = ColabAdapter(root=tmp_path, runner=runner)
    spec = assignment(a.offers(HardwareNeeds())[0])
    with pytest.raises(expected):
        a.ensure("d1", spec, time.time() + 60, time.time() + 300)
    assert a.release("d1").never_created is (expected is CapacityBusy)


@pytest.mark.parametrize(
    "out,err,rc",
    [
        ("site notice\n901\n", "QOSMaxJobsPerUserLimit", 1),
        ("", "QOSMaxJobsPerUserLimit\n901;cluster", 1),
        ("site notice", "QOSMaxJobsPerUserLimit", 1),
        ("", "Submitted batch job 901 QOSMaxSubmitJobPerUserLimit", 1),
        ("901", "unrecognized site error", 0),
    ],
)
def test_sbatch_mixed_streams_not_proof(tmp_path, out, err, rc):
    a = SlurmAdapter(
        "G4",
        32,
        100,
        root=tmp_path,
        runner=lambda argv, **kwargs: subprocess.CompletedProcess(argv, rc, out, err),
    )
    with pytest.raises(PendingVerify):
        a.ensure("d1", assignment(a.offer), time.time() + 60, time.time() + 300)
    assert not (tmp_path / "d1" / "1" / "rejected").exists()


@pytest.mark.parametrize(
    "cost,absent,tries", [(None, False, 1), (0.0, False, 2), (None, True, 2), (1.0, True, 1)]
)
def test_cleanup_is_not_a_zero_cost_proof(tmp_path, monkeypatch, cost, absent, tries):
    m, cloud, _ = setup_cloud(tmp_path)
    cloud.faults["H100"] = "running"
    monkeypatch.setattr(
        cloud, "release", lambda *a: ReleaseResult(True, actual_cost=cost, never_created=absent)
    )
    m.submit("g", PAIR)
    assert len(cloud.calls) == tries
    d = m.db.one(DEV, cloud.calls[0][0])
    assert (d["creation_state"] == "NEVER_CREATED") == (absent and not cost)
    if cost is None and not absent:
        with m.db.transaction() as c:
            assert costs(c, "g", "CU")[1] > 0


def test_slow_ensure_fences_all_and_isolates_release_and_renewal(tmp_path, monkeypatch):
    m, cloud, clock = setup_cloud(tmp_path, max_concurrent_devices=8)
    cloud.faults["G4"] = "running"
    slow, fast, old, oauth, fresh = [
        m.submit("g", replace(SPEC, duration_s=duration))["device_lease"]
        for duration in (4, 5, 100, 100, 100)
    ]
    with m.db.transaction() as c:
        c.execute(
            "UPDATE device_leases SET phase='releasing',release_requested=1,release_reason='STOP' WHERE device_lease_id=?",
            (old,),
        )
    clock.now += 6
    first, second, retried, renewing, renewed, go = [Event() for _ in range(6)]
    calls = []
    release = cloud.release
    ensure = cloud.ensure

    def cleanup(did, ref):
        calls.append(did)
        if did == slow:
            first.set()
            assert go.wait(6)
        if did == fast:
            second.set()
        if did == old:
            if calls.count(old) == 1:
                return ReleaseResult(False)
            retried.set()
        return release(did, ref)

    def refresh(d, now):
        if d["device_lease_id"] == oauth:
            renewing.set()
            assert go.wait(6)
        if d["device_lease_id"] == fresh:
            renewed.set()

    def blocked(*args):
        try:
            assert first.wait(4) and renewing.wait(4)
            assert all(m.db.one(DEV, did)["release_requested"] for did in (slow, fast, old))
            assert second.wait(3) and renewed.wait(3) and retried.wait(3)
            assert calls.count(slow) == 1
        finally:
            go.set()
        return ensure(*args)

    original = m._service_deadlines
    failures = []

    def glitch(*args):
        if not failures:
            failures.append(1)
            raise RuntimeError("one maintenance failure")
        return original(*args)

    monkeypatch.setattr(m, "_service_deadlines", glitch)
    monkeypatch.setattr(m, "refresh", refresh)
    monkeypatch.setattr(cloud, "release", cleanup)
    monkeypatch.setattr(cloud, "ensure", blocked)
    m.submit("g", SPEC)
    assert all(m.db.one(DEV, did)["device_released"] for did in (slow, fast, old))


def test_mcp_revoke_bypasses_blocked_submit(tmp_path):
    m = LocalMaster(tmp_path)
    m.create_grant(Grant("g"))
    with (
        subprocess.Popen(
            ["ml-orch-v2-mcp", "--root", str(tmp_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as p,
        ThreadPoolExecutor(1) as pool,
    ):

        def send(i, method, **params):
            p.stdin.write(
                json.dumps({"jsonrpc": "2.0", "method": method, "id": i, "params": params}) + "\n"
            )
            p.stdin.flush()

        send(1, "initialize", protocolVersion="2025-06-18")
        assert json.loads(p.stdout.readline())["id"] == 1
        send(
            2,
            "tools/call",
            name="run_submit",
            arguments={
                "grant_id": "g",
                "wait": True,
                "spec": {"command": [sys.executable, "-c", "import time;time.sleep(30)"]},
            },
        )
        try:
            until(lambda: m.db.rows("SELECT 1 FROM task_leases WHERE phase='running'"))
            send(3, "tools/call", name="grant_revoke", arguments={"grant_id": "g"})
            answers = {
                r["id"]: r["result"]["structuredContent"]
                for r in (json.loads(pool.submit(p.stdout.readline).result(timeout=6)) for _ in range(2))
            }
            assert answers[3]["ok"] and answers[2]["data"]["reason"] == "GRANT_REVOKED"
            assert not m.leases()
        finally:
            p.stdin.close()
            if m.leases():
                m.revoke("g")
            p.wait(timeout=8)


@pytest.mark.parametrize(
    "error",
    [
        KeyError,
        ConnectionResetError,
        NoCompatibleAccess,
        BalanceBelowFloor,
        BudgetExceeded,
        WarmDeviceUnavailable,
    ],
)
def test_pre_dispatch_error_does_not_consume_key(tmp_path, monkeypatch, error):
    m, cloud, _ = setup_cloud(tmp_path)

    def fail(*args):
        raise error()

    with monkeypatch.context() as patch:
        patch.setattr(cloud, "offers", fail)
        # #20: with acquire_timeout_s == 0, transient pre-dispatch errors still fail fast without consuming key.
        spec = replace(SPEC, acquire_timeout_s=0) if error is ConnectionResetError else SPEC
        with pytest.raises(error):
            m.submit("g", spec, "k")
    assert not m.db.rows("SELECT * FROM run_acquisitions")
    cloud.faults["G4"] = "running"
    assert m.submit("g", SPEC, "k")["phase"] == "running"


def test_second_round_permanent_error_closes_queue(tmp_path, monkeypatch):
    m, cloud, clock = setup_cloud(tmp_path)
    task = m.submit("g", SPEC, "k")
    clock.now = task["next_attempt_at"]

    def fail(*args):
        raise KeyError("withdrawn")

    monkeypatch.setattr(cloud, "offers", fail)
    m.reconcile(dispatch_due=True)
    row = m.db.one(acquisition.RUN, task["run"])
    assert row["state"] == "ended" and row["next_attempt_at"] is None
    assert m.submit("g", SPEC, "k")["run"] == task["run"]


@pytest.mark.parametrize("balance", [None, 10, float("nan")])
def test_fallback_refetches_account_floor_after_release(tmp_path, monkeypatch, balance):
    m, cloud, _ = setup_cloud(tmp_path)
    m.create_grant(Grant("paid", ("mock",), budgets={"CU": Budget(min_balance=10)}))
    cloud.faults["H100"] = "running"
    original = cloud.release

    def release(*args):
        proof = original(*args)
        cloud.catalog = [replace(o, account_balance=balance) for o in cloud.catalog]
        return proof

    monkeypatch.setattr(cloud, "release", release)
    with pytest.raises(BalanceBelowFloor):
        m.submit("paid", PAIR, "k")
    assert len(cloud.calls) == 1 and not m.leases()
    assert m.db.one("SELECT state FROM run_acquisitions")["state"] == "ended"


@pytest.mark.parametrize("mode", ["prefer", "require", "explicit"])
def test_only_automatic_prefer_can_replace_rejected_warm_vm(tmp_path, monkeypatch, mode):
    m = LocalMaster(tmp_path)
    m.create_grant(Grant("g", max_concurrent_devices=1))
    task = TaskSpec((sys.executable, "-c", "pass"), duration_s=90, keep_warm_s=45)
    first = m.submit("g", task)
    assert m.wait(first["run"])["task_result"] == "succeeded"
    did = first["device_lease"]
    local = m.compute["local"]
    ensure = local.ensure
    attempts = []

    def reject(device, *args):
        attempts.append(device)
        if device == did:
            raise CapacityUnavailable("lost between inspect and ensure")
        return ensure(device, *args)

    monkeypatch.setattr(local, "ensure", reject)
    second = m.submit(
        "g",
        replace(task, duration_s=20, keep_warm_s=0),
        reuse_policy="prefer" if mode == "explicit" else mode,
        reuse_device=did if mode == "explicit" else None,
    )
    assert m.db.one(DEV, did)["device_released"]
    if mode == "prefer":
        assert attempts == [did, second["device_lease"]] and attempts[1] != did
        assert m.wait(second["run"])["task_result"] == "succeeded"
    else:
        assert attempts == [did] and second["phase"] == "ended"


def test_cancel_reserved_resume_refunds_retry_and_cost(tmp_path, monkeypatch):
    cloud = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    m = LocalMaster(tmp_path, {"mock": cloud})
    m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}, max_retries_per_run=1))
    parent = failed_parent(m, cloud)
    peer = LocalMaster(tmp_path, m.compute)
    with m.db.transaction() as c:
        baseline = costs(c, "g", "CU")
    entered, go = Event(), Event()
    access = m.access

    def bind(*args):
        entered.set()
        assert go.wait(6)
        return access(*args)

    with monkeypatch.context() as patch, ThreadPoolExecutor(1) as pool:
        patch.setattr(m, "access", bind)
        patch.setattr(cloud, "ensure", lambda *args: pytest.fail("cancelled reservation dispatched"))
        f = pool.submit(m.resume, parent, request_key="cancel")
        try:
            assert entered.wait(5)
            q = peer.db.one("SELECT * FROM run_acquisitions WHERE request_key='cancel'")
            did = peer.leases()[0]["device_lease_id"]
            assert not peer.db.one(DEV, did)["ensure_started"]
            assert peer.stop(q["run_id"])
            assert peer.db.one(DEV, did)["creation_state"] == "NEVER_CREATED"
            with peer.db.transaction() as c:
                assert costs(c, "g", "CU") == baseline
        finally:
            go.set()
        assert f.result()["task_result"] == "stopped"
    assert peer.resume(parent, request_key="next")["phase"] == "running"


def test_detached_due_run_cannot_spin_other_wait_or_watch(tmp_path, monkeypatch):
    m, cloud, clock = setup_cloud(tmp_path, max_concurrent_devices=3)
    detached = m.submit("g", SPEC)
    clock.now = detached["next_attempt_at"]
    cloud.faults["H100"] = "running"
    online = m.submit("g", replace(SPEC, needs=HardwareNeeds(("H100",)), duration_s=20))
    assert m.status(online["run"])["retry_after_s"] > 0
    wf = WorkflowEngine(m)
    wf.create("wf", "g", {"a": asdict(SPEC)})
    sleeps = []

    def sleep(delay):
        sleeps.append(delay)
        m.stop(wf.show("wf")["nodes"]["a"]["run"])

    assert wf.watch("wf", interval=300, sleep=sleep)["status"] == "failed"
    assert sleeps == [10]

    def stop_after(delay):
        sleeps.append(delay)
        m.stop(online["run"])

    monkeypatch.setattr("ml_orch_v2.master.time.sleep", stop_after)
    m.wait(online["run"], interval=300)
    assert sleeps == [10, 20]
    assert m.status(detached["run"])["round"] == 1


def test_slot_contention_defers_workflow_and_no_lease_api(tmp_path):
    m = LocalMaster(tmp_path, {"local": LocalProcessCompute(tmp_path / "slots", gpus=(0,))})
    m.create_grant(Grant("g"))
    active = m.submit("g", TaskSpec((sys.executable, "-c", "import time;time.sleep(30)")))
    wf = WorkflowEngine(m)
    task = TaskSpec((sys.executable, "-c", "pass"))
    wf.create("w", "g", {"one": asdict(task)})
    try:
        assert wf.tick("w")["nodes"]["one"]["status"] == "pending"
        assert len(m.db.rows("SELECT * FROM run_acquisitions")) == 1
        run = m.submit("g", replace(task, acquire_timeout_s=30))["run"]
        assert not m.db.rows("SELECT 1 FROM task_leases WHERE run_id=?", run)
        assert m.logs(run)["tail"] == ""
        assert m.diagnose(run)["records"] == []
        with pytest.raises(StaleLease):
            m.extend(run, 10)
        assert m.stop(run) and m.stop(run)
    finally:
        m.stop(active["run"])
    assert wf.tick("w", wait=True)["status"] == "succeeded"
