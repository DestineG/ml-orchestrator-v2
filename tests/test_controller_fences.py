"""Admission and cleanup races at the SQLite/provider boundary."""

import threading
import time
from dataclasses import replace

import pytest
from test_unified_ssh_lifecycle import Host, adapter
from test_wave1_lifecycle import record_success

from ml_orch_v2 import teardown
from ml_orch_v2.adapters.compute_local import LocalProcessCompute
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.compute_slurm import SlurmAdapter
from ml_orch_v2.master import DEV, TASK, LocalMaster, ProbeExpired
from ml_orch_v2.types import (
    BalanceBelowFloor,
    Budget,
    BudgetExceeded,
    Grant,
    HardwareNeeds,
    InspectResult,
    ReleaseResult,
    TaskSpec,
)


def _cloud(tmp_path):
    cloud = MockCloudCompute(tmp_path / "cloud", {"A100": "running"})
    cloud.catalog = [replace(cloud.catalog[1], account_balance=10, billing_account_id="shared")]
    cloud.actual_cost = 3
    return cloud


@pytest.mark.parametrize("action", ["race", "restart", "extend"])
def test_static_ssh_balance_debits_settled_sibling(tmp_path, monkeypatch, action):
    runner = Host()
    ssh = adapter(
        tmp_path / "ssh",
        runner,
        billing_unit="CU",
        rate_per_hour=3,
        account_balance=10,
        billing_account_id="shared",
        release_mode="cleanup",
        network_zones=("local",),
        mounted_volumes=("local",),
    )
    assert not ssh.offer.balance_refreshable
    providers = {"mock": _cloud(tmp_path), "ssh": ssh}
    peer = LocalMaster(tmp_path, providers)
    peer.create_grant(Grant("B", ("mock",), budgets={"CU": Budget()}))
    peer.create_grant(Grant("A", ("ssh",), budgets={"CU": Budget(min_balance=6)}))
    full = TaskSpec(("train",), duration_s=3600)
    other = peer.submit("B", full)
    if action == "extend":
        active = peer.submit("A", replace(full, duration_s=1200))
    if action == "race":
        offers = ssh.offers

        def settle_during_read(needs):
            quote = offers(needs)
            assert quote[0].account_balance == 10
            peer.stop(other["run"])
            return quote

        monkeypatch.setattr(ssh, "offers", settle_during_read)
    else:
        peer.stop(other["run"])

    controller = LocalMaster(tmp_path, providers)
    if action == "extend":
        before = controller.db.one(DEV, active["device_lease"])
        with pytest.raises(BalanceBelowFloor):
            controller.extend(active["run"], 2400)
        assert controller.db.one(DEV, active["device_lease"])["stop_by"] == before["stop_by"]
        controller.stop(active["run"])
    else:
        with pytest.raises(BalanceBelowFloor):
            controller.submit("A", full)
        monkeypatch.undo()
        with pytest.raises(BalanceBelowFloor):
            controller.plan("A", full)
        assert not runner.calls and not controller.leases("A")
    settled = peer.db.one(DEV, other["device_lease"])
    assert settled["release_rev"] > 0 and settled["actual_cost"] == 3
    # A smaller request still fits the floor after the debit.
    assert controller.plan("A", replace(full, duration_s=600))


def test_mixed_live_and_opening_balances_debit_exactly_once(tmp_path):
    cloud = _cloud(tmp_path)
    ssh = adapter(
        tmp_path / "ssh",
        Host(),
        billing_unit="CU",
        rate_per_hour=3,
        account_balance=10,
        billing_account_id="shared",
        release_mode="cleanup",
        network_zones=("local",),
        mounted_volumes=("local",),
    )
    controller = LocalMaster(tmp_path, {"mock": cloud, "ssh": ssh})
    controller.create_grant(Grant("B", ("mock",), budgets={"CU": Budget()}))
    controller.create_grant(Grant("A", ("ssh", "mock"), budgets={"CU": Budget(min_balance=6)}))
    controller.stop(controller.submit("B", TaskSpec(("train",)))["run"])
    cloud.catalog = [replace(cloud.catalog[0], account_balance=7)]
    task = TaskSpec(("train",), needs=HardwareNeeds(("L4",)), duration_s=1200)
    assert controller.plan("A", task)[0].account_balance == 7
    with pytest.raises(BalanceBelowFloor):
        controller.submit("A", replace(task, duration_s=1201))
    result = controller.submit("A", task)
    assert result["phase"] == "running"
    controller.stop(result["run"])


def test_static_slot_offers_are_marked_as_estimates(tmp_path):
    local = LocalProcessCompute(tmp_path, account_balance=10)
    slurm = SlurmAdapter("L4", 24, 100, root=tmp_path, account_balance=10)
    for compute in (local, slurm):
        assert not compute.offers(HardwareNeeds())[0].balance_refreshable


def test_unbilled_positive_rate_cannot_bypass_admission(tmp_path):
    cloud = _cloud(tmp_path)
    cloud.catalog = [replace(cloud.catalog[0], billing_unit="NONE")]
    controller = LocalMaster(tmp_path, {"mock": cloud})
    controller.create_grant(Grant("g", ("mock",)))
    with pytest.raises(BudgetExceeded):
        controller.submit("g", TaskSpec(("train",)))
    assert not controller.leases() and not cloud.allocations


def test_lazy_bind_uses_capability_and_fences_late_expiry(tmp_path, monkeypatch):
    cloud = _cloud(tmp_path)
    cloud.capabilities = replace(cloud.capabilities, lazy_storage_bind=True)
    controller = LocalMaster(tmp_path, {"mock": cloud})
    controller.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
    events = []
    ensure = cloud.ensure

    def bind(grant, files, tid, stop, caps):
        events.append("bind")
        row = controller.db.one("SELECT run_id FROM task_leases WHERE task_lease_id=?", tid)
        controller.request_stop(row["run_id"])
        return {"stores": [{"storage_id": "local", "token_expires_at": stop}]}

    def launch(did, spec, *args):
        events.append("ensure")
        spec.bind_access()
        return ensure(did, spec, *args)

    monkeypatch.setattr(controller, "access", bind)
    monkeypatch.setattr(cloud, "ensure", launch)
    result = controller.submit("g", TaskSpec(("train",)))
    assert events == ["ensure", "bind"]
    task = controller.db.one(TASK, result["run"])
    assert task["token_revoked"] and task["phase"] == "ended"
    assert not task["token_expiries_json"]
    assert not cloud.allocations


def test_reconcile_discards_evidence_after_concurrent_handoff(tmp_path, monkeypatch):
    cloud = _cloud(tmp_path)
    controller, peer = (LocalMaster(tmp_path, {"mock": cloud}) for _ in range(2))
    controller.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
    task = TaskSpec(("train",), keep_warm_s=60)
    first = controller.submit("g", task)
    did = first["device_lease"]
    successors = []

    def handoff(d, now, **kwargs):
        record_success(peer, first)
        cloud.allocations[did] = "finished"
        peer.finish(d, "finished", now)
        successors.append(peer.submit("g", task, reuse_device=did))
        monkeypatch.setattr(cloud, "inspect", lambda _: [InspectResult(did, did, "lost")])

    monkeypatch.setattr(controller, "_check_deadline_warning", handoff)
    controller.reconcile()
    assert len(successors) == 1 and successors[0]["generation"] == 2
    assert controller.status(successors[0]["run"])["phase"] == "running"
    assert controller.release(did)


def test_abandoned_inventory_is_single_flight_across_controllers(tmp_path, monkeypatch):
    cloud = _cloud(tmp_path)
    a, b = (LocalMaster(tmp_path, {"mock": cloud}) for _ in range(2))
    entered, resume, finished = threading.Event(), threading.Event(), threading.Event()
    calls = []

    def wedged(did):
        calls.append(did)
        entered.set()
        resume.wait(5)
        finished.set()
        return []

    monkeypatch.setattr(cloud, "inspect", wedged)
    try:
        with pytest.raises(ProbeExpired):
            a._inventory("mock", timeout=0.05)
        assert entered.wait(1)
        for _ in range(5):
            with pytest.raises(ProbeExpired):
                b._inventory("mock", timeout=0.05)
        assert calls == [None]
    finally:
        resume.set()
        assert finished.wait(1)
    for _ in range(100):
        try:
            assert a._inventory("mock", timeout=1) == ({}, set())
            break
        except ProbeExpired:
            time.sleep(0.01)
    assert calls == [None, None]


def test_maintenance_shutdown_leaves_unconfirmed_release_durable(tmp_path, monkeypatch):
    cloud = _cloud(tmp_path)
    controller = LocalMaster(tmp_path, {"mock": cloud})
    controller.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
    did = controller.submit("g", TaskSpec(("train",)))["device_lease"]
    controller.request_release(did, "STOP")
    started, resume = threading.Event(), threading.Event()

    def blocked(*args):
        started.set()
        resume.wait(5)
        return ReleaseResult(False)

    with monkeypatch.context() as patch:
        patch.setattr(cloud, "release", blocked)
        patch.setattr(teardown, "_DRAIN_SECONDS", 0.15)
        try:
            with controller._maintenance():
                assert started.wait(2)
                start = time.monotonic()
            assert time.monotonic() - start < 1.5
            row = controller.db.one(DEV, did)
            assert row["release_requested"] and not row["device_released"]
        finally:
            resume.set()
        for _ in range(100):
            if not controller._servicing:
                break
            time.sleep(0.01)
        assert not controller._servicing
    restarted = LocalMaster(tmp_path, {"mock": cloud})
    restarted.reconcile()
    assert restarted.db.one(DEV, did)["device_released"] and not cloud.allocations
