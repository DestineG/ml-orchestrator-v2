"""Signoff cases for interleaved acquisition, maintenance and cancellation."""

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from threading import Event

import pytest
from test_acquire_backoff import PAIR, SPEC, Clock, setup_cloud
from test_astra_regressions import CapturingCloud
from test_audit_fixes_b import failed_parent
from test_e2e_chaos_stress import publish, until
from test_m2_backends_wf_mcp import assignment
from test_p0p1_recovery import Device
from test_parity_m3 import Remotes

from ml_orch_v2 import acquisition
from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter
from ml_orch_v2.adapters.storage_http import HTTPStorageAdapter
from ml_orch_v2.master import DEV, TASK, LocalMaster
from ml_orch_v2.types import (
    Budget,
    BudgetExceeded,
    Grant,
    HardwareNeeds,
    IdempotencyConflict,
    PendingVerify,
    ReleaseResult,
    TaskSpec,
)
from ml_orch_v2.workflow import WorkflowEngine


def test_late_history_fences_replacement_while_ensure_is_blocked(tmp_path, monkeypatch):
    m, cloud, clock = setup_cloud(tmp_path)
    peer = LocalMaster(tmp_path, m.compute, clock=clock)
    t = m.submit("g", SPEC)
    run = t["run"]
    old = cloud.calls[0][0]
    clock.now = t["next_attempt_at"]
    entered, ack = Event(), Event()
    ensure, release = cloud.ensure, cloud.release
    cloud.faults["G4"] = "running"

    def paused(*args):
        entered.set()
        assert ack.wait(8)
        return ensure(*args)

    def delayed(did, ref):
        if did == old:
            return ReleaseResult(False)
        return release(did, ref)

    monkeypatch.setattr(cloud, "ensure", paused)
    monkeypatch.setattr(cloud, "release", delayed)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(m.advance_acquisition, run)
        try:
            assert entered.wait(5)
            new = peer.status(run)["device_lease"]
            cloud.late_create(old)
            peer.reconcile()
            assert peer.db.one(DEV, new)["release_requested"]
            q = peer.db.one(acquisition.RUN, run)
            assert q["state"] == "ended" and q["cancel_requested"]
            assert peer.db.one(TASK, run)["token_revoked"]
        finally:
            clock.now += 1
            ack.set()
        assert future.result()["phase"] == "ended"
    assert new not in cloud.allocations and peer.db.one(DEV, new)["device_released"]
    assert m.db.one(acquisition.RUN, run)["state"] == "ended"
    assert not m.status(run)["device_released"] and not m.diagnose(run)["device_released"]
    monkeypatch.setattr(cloud, "release", release)
    m.reconcile(dispatch_due=True)
    assert m.status(run)["device_released"] and m.diagnose(run)["device_released"]
    assert len(cloud.calls) == 2 and not cloud.allocations


def test_late_history_without_active_task_and_trigger_fence(tmp_path, monkeypatch):
    m, cloud, clock = setup_cloud(tmp_path)
    run = m.submit("g", SPEC)["run"]
    clock.now += 1
    cloud.late_create(cloud.calls[0][0])
    monkeypatch.setattr(cloud, "release", lambda *a: ReleaseResult(False))
    m.reconcile()
    assert not m.status(run)["device_released"]
    assert not m.diagnose(run)["device_released"]
    with m.db.transaction() as c:
        c.execute(
            """UPDATE run_acquisitions SET active_task_lease_id=(SELECT task_lease_id FROM task_leases)"""
        )
        c.execute("UPDATE task_leases SET phase='running',task_result=NULL")
        assert c.execute(acquisition.RUN, (run,)).fetchone()["state"] == "ended"


@pytest.mark.parametrize(
    "out,err",
    [
        ("Created session orch-d1", "HTTP 503"),
        ("assigned endpoint\n503 capacity unavailable", ""),
        ("", "HTTP 503 Service Unavailable while polling"),
        ("polling failed", "capacity unavailable"),
        ("HTTP 503", "Created session"),
        ("site notice", "capacity unavailable"),
        ("HTTP 503\nendpoint allocated", ""),
    ],
)
def test_colab_ambiguous_refusal_never_proves_absence(tmp_path, out, err):
    def runner(argv, **kwargs):
        if argv[1] == "new":
            return subprocess.CompletedProcess(argv, 1, out, err)
        return subprocess.CompletedProcess(argv, 0, "", "")

    a = ColabAdapter(root=tmp_path, runner=runner)
    with pytest.raises(PendingVerify):
        a.ensure("d1", assignment(a.offers(HardwareNeeds())[0]), time.time() + 60, time.time() + 90)
    assert not (tmp_path / "d1" / "1" / "rejected").exists()
    assert not a.release("d1").never_created


def test_same_device_release_overtakes_blocked_oauth(tmp_path, monkeypatch):
    clock = Clock()
    started, released, finish = Event(), Event(), Event()

    class Transport(Remotes):
        def token(self, remote, min_ttl_s=1800):
            if self.calls:
                started.set()
                assert finish.wait(7)
            return super().token(remote)

    transport = Transport()
    dev = Device(tmp_path / "slots")
    m = LocalMaster(tmp_path, {"mock": dev}, storage=GDriveAdapter(transport), clock=clock)
    inputs = ("gdrive://alpha/data/x",)
    m.create_grant(Grant("g", ("mock",), inputs, budgets={"CU": Budget()}))
    a = m.submit("g", TaskSpec(("train",), duration_s=3000, inputs=inputs))
    before = m.db.one(TASK, a["run"])
    clock.now += 2200
    ensure, release = dev.ensure, dev.release

    def reap(did, ref):
        proof = release(did, ref)
        if did == a["device_lease"]:
            released.set()
        return proof

    def blocked(*args):
        try:
            assert started.wait(4)
            clock.now += 801
            assert released.wait(4), "deadline waited for token refresh"
        finally:
            finish.set()
        return ensure(*args)

    monkeypatch.setattr(dev, "ensure", blocked)
    monkeypatch.setattr(dev, "release", reap)
    m.submit("g", TaskSpec(("train",), duration_s=5000, create_timeout_s=2000))
    after = m.db.one(TASK, a["run"])
    assert after["reason_code"] == "DEADLINE" and m.status(a["run"])["device_released"]
    assert before["token_expiries_json"] == after["token_expiries_json"]
    assert after["refreshed_at"] == before["refreshed_at"] and not dev.messages


def test_one_reconcile_reaps_late_device_and_running_replacement(tmp_path):
    m, cloud, clock = setup_cloud(tmp_path)
    cloud.faults["H100"] = "running"
    task = m.submit("g", PAIR)
    (old, first), (live, second) = cloud.calls
    assert (first, second) == ("G4", "H100")
    assert task["device_lease"] == live and task["phase"] == "running"
    clock.now += 1
    cloud.late_create(old)
    assert set(cloud.allocations) == {old, live}
    m.reconcile()
    assert not cloud.allocations and not m.leases()
    assert m.status(task["run"])["device_released"]
    assert m.db.one(acquisition.RUN, task["run"])["last_reason"] == "LATE_CREATE"


def test_deadline_guard_stays_live_during_renewal_drain(tmp_path, monkeypatch):
    m, cloud, clock = setup_cloud(tmp_path)
    cloud.faults["G4"] = "running"
    task = m.submit("g", SPEC)
    did = task["device_lease"]
    started, draining, resume = Event(), Event(), Event()

    def stalled_refresh(*args):
        started.set()
        assert resume.wait(8)

    def finish_round():
        with m._maintenance():
            assert started.wait(3)
            draining.set()

    monkeypatch.setattr(m, "refresh", stalled_refresh)
    with ThreadPoolExecutor(1) as pool:
        worker = pool.submit(finish_round)
        try:
            assert draining.wait(4)
            # Cross the deadline only after the normal 250 ms scan has wound down.
            time.sleep(0.4)
            clock.now = m.db.one(DEV, did)["stop_by"] + 1
            until(lambda: m.db.one(DEV, did)["device_released"], timeout=3)
            assert not cloud.allocations and m.db.one(DEV, did)["release_reason"] == "DEADLINE"
        finally:
            resume.set()
        worker.result(timeout=3)


@contextmanager
def blocked_mcp(tmp_path):
    # Exercise the actual stdio dispatcher, controlling only the provider's cleanup latency.
    script = """
import sys,time
from pathlib import Path
from ml_orch_v2 import mcp
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
class Slow(MockCloudCompute):
    def release(self,*args):
        (root/('blocked-'+args[0])).touch()
        limit=time.monotonic()+10
        while not (root/'go').exists() and time.monotonic()<limit:
            time.sleep(.02)
        return super().release(*args)
root=Path(sys.argv[2])
class Master(mcp.LocalMaster):
    def __init__(self,path):
        super().__init__(path,{'mock':Slow(root/'slots')})
mcp.LocalMaster=Master
mcp.main()
"""
    with (
        subprocess.Popen(
            [sys.executable, "-c", script, "--root", str(tmp_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as proc,
        ThreadPoolExecutor(1) as pool,
    ):

        def send(i, method, **params):
            proc.stdin.write(
                json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}) + "\n"
            )
            proc.stdin.flush()

        def read():
            return json.loads(pool.submit(proc.stdout.readline).result(timeout=5))

        try:
            send(1, "initialize", protocolVersion="2025-06-18")
            assert read()["id"] == 1
            yield send, read
        finally:
            (tmp_path / "go").touch()
            proc.stdin.close()
            proc.wait(timeout=8)


def test_mcp_revoke_overtakes_blocked_lease_release(tmp_path):
    m, cloud, _ = setup_cloud(tmp_path)
    queued = m.submit("g", SPEC)
    cloud.faults["G4"] = "running"
    active = m.submit("g", SPEC)
    with blocked_mcp(tmp_path) as (send, read):
        send(2, "tools/call", name="lease_release", arguments={"device": active["device_lease"]})
        until(lambda: any(tmp_path.glob("blocked-*")))
        send(3, "tools/call", name="grant_revoke", arguments={"grant_id": "g"})
        reply = read()
        assert reply["id"] == 3 and not reply["result"]["isError"]
        assert m.db.one(acquisition.RUN, queued["run"])["cancel_requested"]
        assert m.status(queued["run"])["reason"] == "GRANT_REVOKED"
        (tmp_path / "go").touch()
        assert read()["id"] == 2


def test_mcp_control_intents_precede_ping_with_all_cleanup_workers_blocked(tmp_path):
    m, cloud, clock = setup_cloud(tmp_path, max_concurrent_devices=8)
    queued = m.submit("g", SPEC)
    cloud.faults["G4"] = "running"
    for grant in ("a", "b", "busy"):
        m.create_grant(Grant(grant, ("mock",), budgets={"CU": Budget()}, max_concurrent_devices=8))
    m.submit("a", SPEC)
    m.submit("b", SPEC)
    leases = [m.submit("busy", SPEC) for _ in range(6)]
    target = m.submit("g", SPEC)
    with blocked_mcp(tmp_path) as (send, read):
        for i, grant in enumerate(("a", "b"), 2):
            send(i, "tools/call", name="grant_revoke", arguments={"grant_id": grant})
        for i, t in enumerate(leases[:4], 4):
            send(i, "tools/call", name="lease_release", arguments={"device": t["device_lease"]})
        until(lambda: len(list(tmp_path.glob("blocked-*"))) >= 4)
        send(8, "tools/call", name="grant_revoke", arguments={"grant_id": "g"})
        send(9, "tools/call", name="run_stop", arguments={"run": leases[4]["run"]})
        send(10, "tools/call", name="lease_release", arguments={"device": leases[5]["device_lease"]})
        send(11, "ping")
        assert read()["id"] == 11
        assert m.db.one("SELECT status FROM grants WHERE grant_id='g'")["status"] == "revoked"
        assert m.db.one(acquisition.RUN, queued["run"])["cancel_requested"]
        assert all(m.db.one(DEV, t["device_lease"])["release_requested"] for t in [target, *leases])
        calls = len(cloud.calls)
        clock.now = queued["next_attempt_at"]
        assert m.advance_acquisition(queued["run"])["reason"] == "GRANT_REVOKED"
        assert len(cloud.calls) == calls
        (tmp_path / "go").touch()
        replies = [read() for _ in range(9)]
        assert {r["id"] for r in replies} == set(range(2, 11))
        assert all(not r["result"]["isError"] for r in replies)
    assert not m.leases()


def test_workflow_missing_token_is_permanent_until_explicit_retry(tmp_path, http_root, monkeypatch):
    name = "ML_ORCH_MISSING_TEST_TOKEN"
    monkeypatch.delenv(name, raising=False)
    device = Device(tmp_path / "slots")
    m = LocalMaster(tmp_path, {"mock": device}, storage=HTTPStorageAdapter(http_root, token_env=name))
    m.create_grant(
        Grant("g", ("mock",), budgets={"CU": Budget()}, managed_output_prefix=http_root + "/runs")
    )
    wf = WorkflowEngine(m)
    wf.create("w", "g", {"a": {"command": ["train"]}})
    assert wf.tick("w")["nodes"]["a"]["status"] == "failed"
    monkeypatch.setenv(name, "configured")
    assert wf.tick("w")["status"] == "failed" and not m.leases()
    assert not m.db.rows("SELECT 1 FROM run_acquisitions")
    wf.patch("w", "a", {}, retry=True)
    assert wf.tick("w")["nodes"]["a"]["status"] == "running"
    m.revoke("g")


def test_cancel_generation_two_before_ensure_restores_retry(tmp_path, monkeypatch):
    device = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    m = LocalMaster(tmp_path, {"mock": device})
    peer = LocalMaster(tmp_path, m.compute)
    m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}, max_retries_per_run=1))
    parent = failed_parent(m, device)
    warm = m.submit("g", TaskSpec(("train",), duration_s=500, keep_warm_s=60))
    did = warm["device_lease"]
    publish(device.assignment, "terminal", exit_code=0, outputs=[])
    device.allocations[did] = "finished"
    m.reconcile()
    entered, go = Event(), Event()
    access = m.access

    def pause(*args):
        entered.set()
        assert go.wait(6)
        return access(*args)

    with monkeypatch.context() as patch, ThreadPoolExecutor(1) as pool:
        patch.setattr(m, "access", pause)
        patch.setattr(device, "ensure", lambda *args: pytest.fail("cancelled handoff launched"))
        f = pool.submit(m.resume, parent, request_key="cancel", reuse_policy="require", duration_s=30)
        try:
            assert entered.wait(5)
            q = peer.db.one("SELECT run_id FROM run_acquisitions WHERE request_key='cancel'")
            cancelled = peer.db.one(TASK, q["run_id"])
            assert cancelled["generation"] == 2 and cancelled["device_lease_id"] == did
            assert not cancelled["ensure_started"] and peer.db.one(TASK, warm["run"])["ensure_started"]
            assert peer.stop(q["run_id"])
        finally:
            go.set()
        assert f.result()["task_result"] == "stopped"
    assert peer.db.one(DEV, did)["creation_state"] == "OBSERVED"
    assert peer.resume(parent, request_key="real")["phase"] == "running"


@pytest.mark.parametrize("stage", ["offers", "bind"])
def test_later_control_drop_preserves_key_deadline_and_backoff(tmp_path, monkeypatch, stage):
    m, cloud, clock = setup_cloud(tmp_path)
    t = m.submit("g", SPEC, "repeat")
    clock.now = t["next_attempt_at"]

    def drop(*args):
        raise ConnectionResetError("network drop")

    with monkeypatch.context() as patch:
        patch.setattr(
            cloud if stage == "offers" else m, "offers" if stage == "offers" else "access", drop
        )
        retry = m.advance_acquisition(t["run"])
    assert retry["phase"] == "waiting_capacity" and retry["round"] == 2
    assert retry["next_attempt_at"] == clock.now + 20 and not m.leases()
    assert retry["acquire_by"] == t["acquire_by"] and len(cloud.calls) == 1
    assert m.submit("g", SPEC, "repeat")["run"] == t["run"]
    clock.now = retry["next_attempt_at"]
    cloud.faults["G4"] = "running"
    assert m.advance_acquisition(t["run"])["phase"] == "running"
    assert len(cloud.calls) == 2


def test_replay_survives_first_failure_between_lookup_and_status(tmp_path, monkeypatch):
    m, cloud, clock = setup_cloud(tmp_path)
    peer = LocalMaster(tmp_path, m.compute, clock=clock)
    entered, fail, observed, read = Event(), Event(), Event(), Event()
    status = peer.status

    def reject(*args):
        entered.set()
        assert fail.wait(6)
        raise BudgetExceeded()

    def pause(run):
        observed.set()
        assert read.wait(6)
        return status(run)

    monkeypatch.setattr(cloud, "offers", reject)
    monkeypatch.setattr(peer, "status", pause)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(m.submit, "g", SPEC, "same")
        assert entered.wait(5)
        second = pool.submit(peer.submit, "g", SPEC, "same")
        try:
            assert observed.wait(5)
            fail.set()
            with pytest.raises(BudgetExceeded):
                first.result(timeout=4)
        finally:
            fail.set()
            read.set()
        result = second.result()
    assert result["phase"] == "ended" and result["reason"] == "BUDGET_EXCEEDED"
    assert m.submit("g", SPEC, "same")["run"] == result["run"]
    with pytest.raises(IdempotencyConflict):
        m.submit("g", replace(SPEC, command=("other",)), "same")
    assert not cloud.calls


def test_permanent_bind_error_fails_node_in_first_tick(tmp_path, monkeypatch):
    m, cloud, _ = setup_cloud(tmp_path)
    wf = WorkflowEngine(m)
    wf.create("w", "g", {"a": {"command": ["train"]}})

    def missing(*args):
        raise KeyError("missing token")

    with monkeypatch.context() as patch:
        patch.setattr(m, "access", missing)
        assert wf.tick("w")["status"] == "failed"
    assert wf.tick("w")["nodes"]["a"]["status"] == "failed"
    assert not cloud.calls and not m.leases()


def test_stale_absence_proof_cannot_clear_new_handle(tmp_path, monkeypatch):
    m, cloud, _ = setup_cloud(tmp_path)
    cloud.faults["G4"] = "pending"
    t = m.submit("g", SPEC)
    did = t["device_lease"]
    entered, go = Event(), Event()

    def release(device, ref):
        if ref is None:
            entered.set()
            assert go.wait(5)
            return ReleaseResult(True, never_created=True)
        return ReleaseResult(False)

    monkeypatch.setattr(cloud, "release", release)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(m.stop, t["run"])
        try:
            assert entered.wait(4)
            assert not m.activate(did, 1, "late", {})
        finally:
            go.set()
        assert not pending.result()
    assert not m.status(t["run"])["device_released"]
    assert m.db.one(DEV, did)["creation_state"] == "OBSERVED"
