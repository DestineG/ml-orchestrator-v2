"""Wallet evidence across paid extensions, restarts and warm candidate rejection."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest
from test_controller_fences import _cloud
from test_milestone_c import end
from test_r2_admission import _legacy_reservation, _slot
from test_unified_ssh_lifecycle import Host
from test_wallet_recovery import _warm_wallet

from ml_orch_v2.adapters.compute_local import LocalProcessCompute
from ml_orch_v2.master import DEV, LocalMaster
from ml_orch_v2.types import (
    BalanceBelowFloor,
    Budget,
    CapacityUnavailable,
    Grant,
    HardwareNeeds,
    StaleLease,
    TaskSpec,
)


def _active_ssh(tmp_path):
    ssh = _slot(tmp_path, Host(), account_balance=20)
    master = LocalMaster(tmp_path, {"ssh": ssh})
    master.create_grant(Grant("g", ("ssh",), budgets={"CU": Budget(min_balance=6)}))
    task = TaskSpec(("train",), needs=HardwareNeeds(("L4",)), duration_s=1200)
    return master, ssh, master.submit("g", task)


def test_paid_extension_discovers_and_commits_new_live_contributor(tmp_path, monkeypatch):
    first, ssh, active = _active_ssh(tmp_path)
    did, run = active["device_lease"], active["run"]
    before = first.db.one(DEV, did)
    assert json.loads(before["spec_requested_json"])["wallet_live_providers"] == []
    cloud = _cloud(tmp_path)
    balances = iter((7, 9))

    def read(needs):
        # This A100 cannot run the task and is outside the grant. It shares the wallet.
        with first.db.transaction(timeout=0):
            return [replace(cloud.catalog[0], account_balance=next(balances))]

    monkeypatch.setattr(cloud, "offers", read)
    peer = LocalMaster(tmp_path, {"ssh": ssh, "mock": cloud})
    with pytest.raises(BalanceBelowFloor):
        peer.extend(run, 1200)
    denied = peer.db.one(DEV, did)
    assert denied["stop_by"] == before["stop_by"] and denied["worst_case_cost"] == 1
    assert denied["spec_requested_json"] == before["spec_requested_json"]
    peer.extend(run, 1200)
    extended = peer.db.one(DEV, did)
    assert extended["stop_by"] == before["stop_by"] + 1200 and extended["worst_case_cost"] == 2
    assert json.loads(extended["spec_requested_json"])["wallet_live_providers"] == ["mock"]
    with pytest.raises(CapacityUnavailable, match="wallet provider unavailable"):
        first.extend(run, 1)
    assert first.stop(run)


def test_paid_extension_retains_lowest_opening_and_committed_rate(tmp_path):
    first, _, active = _active_ssh(tmp_path)
    did, run = active["device_lease"], active["run"]
    lower = _slot(tmp_path, Host(), account_balance=8)
    lower.offer = replace(lower.offer, rate_per_hour=1)
    peer = LocalMaster(tmp_path, {"ssh": lower})
    peer.extend(run, 1200)
    row = first.db.one(DEV, did)
    assert json.loads(row["spec_requested_json"])["wallet_opening_balance"] == 8
    assert row["worst_case_cost"] == 2 and row["rate_per_hour"] == 3
    with pytest.raises(BalanceBelowFloor):
        first.extend(run, 1)
    assert first.db.one(DEV, did)["stop_by"] == row["stop_by"]
    assert first.stop(run)


def test_older_quote_cannot_overwrite_a_concurrent_extension(tmp_path, monkeypatch):
    first, ssh, active = _active_ssh(tmp_path)
    did, run = active["device_lease"], active["run"]
    peer = LocalMaster(tmp_path, {"ssh": _slot(tmp_path, Host(), account_balance=8)})
    fresh = ssh.fresh_offers

    def interleave(needs):
        quote = fresh(needs)
        peer.extend(run, 1200)
        return quote

    monkeypatch.setattr(ssh, "fresh_offers", interleave)
    with pytest.raises(StaleLease):
        first.extend(run, 1200)
    row = first.db.one(DEV, did)
    assert row["stop_by"] == active["stop_by"] + 1200 and row["worst_case_cost"] == 2
    assert json.loads(row["spec_requested_json"])["wallet_opening_balance"] == 8
    assert first.stop(run)


def test_legacy_static_ssh_recovers_persisted_opening(tmp_path):
    master, ssh, active, _ = _legacy_reservation(tmp_path)
    did, run = active["device_lease"], active["run"]
    # Both stored offers use exactly the 5b0278b fields, including the old estimate.
    with master.db.transaction() as conn:
        conn.execute(
            """UPDATE device_leases SET balance_before=8,
            spec_requested_json=json_set(spec_requested_json,'$.account_balance',8),
            spec_actual_json=json_set(spec_actual_json,'$.account_balance',8)
            WHERE device_lease_id=?""",
            (did,),
        )
    peer = LocalMaster(tmp_path, {"ssh": ssh})
    with pytest.raises(BalanceBelowFloor):
        peer.extend(run, 2400)
    assert peer.db.one(DEV, did)["stop_by"] == active["stop_by"]
    peer.extend(run, 1200)
    requested = json.loads(peer.db.one(DEV, did)["spec_requested_json"])
    assert requested["wallet_opening_balance"] == 8 and not requested["balance_refreshable"]
    assert peer.stop(run)


def test_legacy_live_balance_is_not_an_opening(tmp_path):
    cloud = _cloud(tmp_path)
    cloud.catalog = [replace(cloud.catalog[0], account_balance=8)]
    first = LocalMaster(tmp_path, {"mock": cloud})
    first.create_grant(Grant("g", ("mock",), budgets={"CU": Budget(min_balance=6)}))
    active = first.submit("g", TaskSpec(("train",), duration_s=1200))
    did, run = active["device_lease"], active["run"]
    with first.db.transaction() as conn:
        conn.execute(
            """UPDATE device_leases SET spec_requested_json=json_remove(spec_requested_json,
            '$.wallet_opening_balance','$.wallet_live_providers','$.balance_refreshable'),
            spec_actual_json=json_remove(spec_actual_json,
            '$.wallet_opening_balance','$.wallet_live_providers','$.balance_refreshable')
            WHERE device_lease_id=?""",
            (did,),
        )
    cloud.catalog = [replace(cloud.catalog[0], account_balance=20)]
    peer = LocalMaster(tmp_path, {"mock": cloud})
    peer.extend(run, 2400)
    requested = json.loads(peer.db.one(DEV, did)["spec_requested_json"])
    assert requested["wallet_opening_balance"] is None and requested["balance_refreshable"]
    assert peer.stop(run)


@pytest.mark.parametrize(("unit", "account"), [("USD", "shared"), ("CU", "other"), ("CU", None)])
def test_legacy_extension_skips_unrelated_local_disk_probe(tmp_path, monkeypatch, unit, account):
    _, ssh, active, _ = _legacy_reservation(tmp_path)
    local = LocalProcessCompute(tmp_path / "local", billing_unit=unit, billing_account_id=account)
    probe = Mock(side_effect=AssertionError("unrelated local disk probed"))
    monkeypatch.setattr(local, "offers", probe)
    peer = LocalMaster(tmp_path, {"local": local, "ssh": ssh})
    peer.extend(active["run"], 1200)
    probe.assert_not_called()
    assert peer.stop(active["run"])


@pytest.mark.parametrize("reuse", ["prefer", "require"])
def test_unavailable_warm_wallet_allows_independent_fallback(tmp_path, reuse):
    static, live, clock, did, task = _warm_wallet(tmp_path)
    static.catalog.append(replace(static.catalog[0], hardware="H100", billing_account_id="other"))
    static.faults["H100"] = "running"
    if reuse == "require":
        first = LocalMaster(tmp_path, {"mock": static, "live": live}, clock=clock)
        other = replace(task, needs=HardwareNeeds(("H100",)), reuse_policy="never")
        first.submit("g", other)
        end(first, static, code=0)
    peer = LocalMaster(tmp_path, {"mock": static}, clock=clock)
    both = replace(task, needs=HardwareNeeds(("A100", "H100")), reuse_policy=reuse)
    with pytest.raises(CapacityUnavailable, match="wallet provider unavailable"):
        peer.submit("g", both, reuse_device=did)
    (fallback,) = peer.plan("g", both)
    assert fallback.billing_account_id == "other"
    result = peer.submit("g", both)
    assert result["device_lease"] != did and static.assignment.offer.billing_account_id == "other"
    assert result["generation"] == (2 if reuse == "require" else 1)
    assert peer.db.one(DEV, did)["generation"] == 1
    peer.revoke("g")


def test_missing_contributor_blocks_same_wallet_cold_fallback(tmp_path):
    static, _, clock, did, task = _warm_wallet(tmp_path)
    peer = LocalMaster(tmp_path, {"mock": static}, clock=clock)
    for operation in peer.plan, peer.submit:
        with pytest.raises(CapacityUnavailable, match="wallet provider unavailable"):
            operation("g", replace(task, reuse_policy="prefer"))
    assert peer.db.one(DEV, did)["generation"] == 1 and len(peer.leases()) == 1
    peer.revoke("g")
