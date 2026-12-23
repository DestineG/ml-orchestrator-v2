"""Release ordering, partial outages and warm-device evidence."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest
from test_e2e_chaos_stress import publish
from test_milestone_c import SPEC, end, setup
from test_redteam_rework import COLD

from ml_orch_v2.adapters.compute_local import LocalProcessCompute
from ml_orch_v2.master import DEV, TASK, LocalMaster, costs
from ml_orch_v2.types import HealthResult, PendingVerify, ReleaseResult, WarmDeviceUnavailable


def test_same_timestamp_inventory_reaps_real_late_parent_and_child(tmp_path):
    m, c = setup(tmp_path)
    parent = m.submit("g", COLD)
    did = parent["device_lease"]
    end(m, c, seq=1)
    child = m.evaluate_auto_resume(parent["run"])
    released = m.db.one(DEV, did)
    c.late_create(did)
    assert len(c.allocations) == 2
    m.reconcile()
    assert m.clock() == released["released_at"]
    assert m.db.one(DEV, did)["release_rev"] > released["release_rev"]
    assert m.status(child["run"])["reason"] == "LATE_CREATE"
    assert not c.allocations and not m.leases()


@pytest.mark.parametrize("late", [True, False])
def test_ack_probe_failure_retains_budget_across_restart(tmp_path, monkeypatch, late):
    m, c = setup(tmp_path)
    ensure, inspect = c.ensure, c.inspect
    entered, resume = Event(), Event()

    def delayed(*args):
        if not late:
            result = ensure(*args)
        entered.set()
        assert resume.wait(8)
        return ensure(*args) if late else result

    def down(*args):
        raise TimeoutError

    c.actual_cost = 0.0
    with monkeypatch.context() as patch, ThreadPoolExecutor(1) as pool:
        patch.setattr(c, "ensure", delayed)
        patch.setattr(c, "inspect", down)
        reply = pool.submit(m.submit, "g", COLD)
        try:
            assert entered.wait(5)
            task = m.db.one("SELECT * FROM task_leases")
            run, did = task["run_id"], task["device_lease_id"]
            assert m.stop(run)
            assert m.status(run)["device_released"]
        finally:
            resume.set()
        assert not reply.result()["device_released"]
        # Inventory and backend release are independent sources of cleanup proof.
        patch.setattr(c, "release", lambda *args: ReleaseResult(False))
        peer = LocalMaster(tmp_path, m.compute, clock=m.clock)
        peer.reconcile()
        d = peer.db.one(DEV, did)
        assert d["cleanup_pending"] and d["release_requested"] and not d["device_released"]
        with peer.db.transaction() as conn:
            actual, upper = costs(conn, "g", "CU", now=m.clock())
        assert actual == 0 and upper >= d["worst_case_cost"] > 0
        assert (did in c.allocations) == late
        patch.setattr(c, "inspect", inspect)
        peer.reconcile()
        assert not peer.status(run)["device_released"]
    peer.reconcile()
    d = peer.db.one(DEV, did)
    assert not d["cleanup_pending"] and d["device_released"]
    assert (d["release_reason"] == "LATE_CREATE") == late
    assert not c.allocations and not peer.leases()


@pytest.mark.parametrize("inventory", ["unknown", "raises", "running", "finished"])
def test_storage_outage_keeps_cached_deadline_and_inspects(tmp_path, monkeypatch, inventory):
    m, c = setup(tmp_path)
    task = m.submit("g", replace(COLD, heartbeat_timeout_s=10))
    did = task["device_lease"]
    m.clock.now += 5
    publish(c.assignment, "status", phase="running", ts=m.clock())
    m.reconcile()
    last = m.db.one(TASK, task["run"])["last_heartbeat_at"]
    assert last == m.clock()
    probes = []
    original = c.inspect

    def inspect(device=None):
        probes.append(device)
        if inventory == "raises":
            raise TimeoutError
        c.allocations[did] = inventory
        return original(device)

    def outage(*args):
        raise OSError("storage down")

    monkeypatch.setattr(c, "inspect", inspect)
    store, _ = m.storage.locate(
        m.db.one("SELECT managed_output_prefix FROM grants")["managed_output_prefix"]
    )
    monkeypatch.setattr(store, "read_small", outage)
    m.clock.now = last + 9
    m.reconcile()
    assert probes == [None] and m.status(task["run"])["phase"] == "running"
    assert m.poll_delay(300) == 1
    m.clock.now += 2
    if inventory in ("unknown", "raises"):
        # P1-1: active local outage must not pin poll_delay() to a 0.25s spin loop.
        assert m.poll_delay(300) > 1
    else:
        assert 0 < m.poll_delay(300) <= 1
    m.reconcile(dispatch_due=True)
    assert len(probes) == 2
    assert m.db.one(TASK, task["run"])["last_heartbeat_at"] == last
    status = m.status(task["run"])
    if inventory in ("unknown", "raises"):
        # #19: total local control-plane blindness does not kill a running task before stop_by.
        assert status["phase"] == "running" and did in c.allocations
        # stop_by remains an unconditional financial backstop.
        m.clock.now = m.db.one(DEV, did)["stop_by"] + 1
        m.reconcile(dispatch_due=True)
        assert m.status(task["run"])["reason"] == "DEADLINE"
        assert not m.leases()
    else:
        # MockCompute has agent_alive=False (scheduler-only): expires on stale heartbeat,
        # and #15 allows auto_resume once old device release is confirmed.
        assert status["reason"] == "AGENT_LOST" and did not in c.allocations
        if inventory == "running":
            assert status["auto_resumed_to"]
    assert m.poll_delay() >= 0


@pytest.mark.parametrize("evidence", ["fresh", "stale", "wrong_gen", "wrong_task"])
@pytest.mark.parametrize("inventory", ["unknown", "missing", "raises"])
def test_uncertain_warm_launch_adopts_only_fresh_fenced_heartbeat(
    tmp_path, monkeypatch, evidence, inventory
):
    m, c = setup(tmp_path)
    first = m.submit("g", replace(SPEC, duration_s=1200))
    did = first["device_lease"]
    end(m, c, code=0)
    ensure = c.ensure

    def ack_lost(*args):
        ensure(*args)
        raise PendingVerify()

    monkeypatch.setattr(c, "ensure", ack_lost)
    task = m.submit("g", replace(SPEC, duration_s=800, heartbeat_timeout_s=10))
    assert task["generation"] == 2 and task["acquisition_state"] == "pending_verify"
    d = m.db.one(DEV, did)
    m.clock.now = d["create_by"] + d["visibility_grace_s"] + 1

    def inspect(*args):
        if inventory == "raises":
            raise TimeoutError
        return []

    if inventory == "unknown":
        c.allocations[did] = "unknown"
    else:
        monkeypatch.setattr(c, "inspect", inspect)
    fence = c.assignment.fence
    if evidence == "wrong_gen":
        fence = fence.replace(":2:", ":1:")
    if evidence == "wrong_task":
        fence = f"{did}:2:{first['task_lease']}"
    publish(
        c.assignment,
        "status",
        phase="running",
        ts=m.clock() - (11 if evidence == "stale" else 1),
        fence=fence,
    )
    m.reconcile(dispatch_due=True)
    status = m.status(task["run"])
    assert not status["auto_resumed_to"]
    if evidence != "fresh":
        assert status["reason"] == "CREATE_EXPIRED" and not c.allocations
        return
    assert status["phase"] == status["acquisition_state"] == "running"
    assert m.db.one(DEV, did)["phase"] == "active" and did in c.allocations
    m.clock.now += 11
    m.reconcile()
    assert not c.allocations


@pytest.mark.parametrize("reason", ["GPU_UNHEALTHY", "DISK_LOW", "PROBE_UNCERTAIN", "UNREACHABLE"])
def test_require_retires_only_confirmed_unhealthy_warm_devices(tmp_path, monkeypatch, reason):
    m, c = setup(tmp_path, max_concurrent_devices=1)
    did = m.submit("g", SPEC)["device_lease"]
    end(m, c, code=0)
    monkeypatch.setattr(c, "health_check", lambda *a, **kw: HealthResult(False, reason))
    with pytest.raises(WarmDeviceUnavailable):
        m.submit("g", replace(SPEC, duration_s=20, reuse_policy="require"))
    d = m.db.one(DEV, did)
    if reason in ("PROBE_UNCERTAIN", "UNREACHABLE"):
        assert not d["release_requested"] and did in c.allocations
    else:
        assert d["device_released"] and not c.allocations
        assert d["release_reason"] == ("DISK_LOW" if reason == "DISK_LOW" else "DEVICE_UNHEALTHY")
    m.revoke("g")


@pytest.mark.parametrize("visible", ["", "-1"])
def test_hidden_gpu_fails_closed_without_affecting_cpu_tpu(tmp_path, monkeypatch, visible):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    (tmp_path / "d").mkdir()
    adapter = LocalProcessCompute(tmp_path, hardware="L4")
    result = adapter.health_check("d", deep=True)
    assert not result.healthy and result.reason == "GPU_UNHEALTHY" and result.gpu_ok is False
    for hw in ("cpu", "v5e1", "TPU"):
        result = adapter.health_check("d", hardware=hw, deep=True)
        assert result.healthy and result.gpu_ok is None
