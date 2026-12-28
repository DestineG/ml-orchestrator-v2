"""Shared wallet admission across candidate ordering, restarts and grant boundaries."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest
from test_acquire_backoff import Clock
from test_astra_regressions import CapturingCloud
from test_controller_fences import _cloud
from test_milestone_c import end
from test_r2_admission import _legacy_reservation
from test_r6_wallet import _active_ssh
from test_wallet_recovery import _warm_wallet

from ml_orch_v2 import planning, recovery
from ml_orch_v2.adapters.compute_local import LocalProcessCompute
from ml_orch_v2.master import DEV, LocalMaster
from ml_orch_v2.types import (
    BalanceBelowFloor,
    Budget,
    CapacityUnavailable,
    Grant,
    HardwareNeeds,
    TaskSpec,
)


@pytest.mark.parametrize("later", ["A100", "H100"])
def test_older_warm_lease_cannot_bypass_missing_wallet_source(tmp_path, later):
    clock = Clock()
    slots = CapturingCloud(tmp_path / "slots", {"H100": "running", "A100": "running"})
    slots.catalog = [
        replace(o, billing_account_id="shared", account_balance=20, balance_refreshable=False)
        for o in slots.catalog[:2]
    ]
    first = LocalMaster(tmp_path, {"mock": slots}, clock=clock)
    first.create_grant(Grant("g", ("mock",), budgets={"CU": Budget(min_balance=6)}))
    task = TaskSpec(("train",), duration_s=1200, keep_warm_s=60, needs=HardwareNeeds(("H100",)))
    older = first.submit("g", task)["device_lease"]
    end(first, slots, code=0)

    clock.now += 1
    live = _cloud(tmp_path)
    live.catalog = [replace(live.catalog[0], provider_id="live")]
    second = LocalMaster(tmp_path, {"mock": slots, "live": live}, clock=clock)
    newer = second.submit("g", replace(task, needs=HardwareNeeds((later,)), reuse_policy="never"))[
        "device_lease"
    ]
    end(second, slots, code=0)
    assert json.loads(first.db.one(DEV, older)["spec_requested_json"])["wallet_live_providers"] == []
    assert json.loads(first.db.one(DEV, newer)["spec_requested_json"])["wallet_live_providers"] == [
        "live"
    ]

    both = replace(task, needs=HardwareNeeds(("H100", "A100")), reuse_policy="require")
    for operation in first.plan, first.submit:
        with pytest.raises(CapacityUnavailable, match="wallet provider unavailable"):
            operation("g", both)
    with pytest.raises(CapacityUnavailable, match="wallet provider unavailable"):
        first.submit("g", both, reuse_device=older)
    assert [first.db.one(DEV, did)["generation"] for did in (older, newer)] == [1, 1]
    first.revoke("g")


def test_explicit_warm_lease_ignores_unrelated_wallet_failure(tmp_path):
    slots, _, clock, did, task = _warm_wallet(tmp_path)
    slots.catalog.append(replace(slots.catalog[0], hardware="H100", billing_account_id="other"))
    slots.faults["H100"] = "running"
    peer = LocalMaster(tmp_path, {"mock": slots}, clock=clock)
    other = replace(task, needs=HardwareNeeds(("H100",)), reuse_policy="never")
    selected = peer.submit("g", other)["device_lease"]
    end(peer, slots, code=0)
    both = replace(task, needs=HardwareNeeds(("H100", "A100")))
    active = peer.submit("g", both, reuse_device=selected)
    assert active["device_lease"] == selected and active["generation"] == 2
    assert peer.db.one(DEV, did)["generation"] == 1
    peer.revoke("g")


@pytest.mark.parametrize("concurrent", [False, True])
def test_demoted_warm_wallet_blocks_higher_ranked_cold_candidate(tmp_path, monkeypatch, concurrent):
    slots, _, clock, did, task = _warm_wallet(tmp_path)
    slots.catalog.append(replace(slots.catalog[0], hardware="H100"))
    slots.faults["H100"] = "running"
    peer = LocalMaster(tmp_path, {"mock": slots}, clock=clock)
    monkeypatch.setattr(recovery, "demoted", lambda *_: {("mock", "A100")})
    both = replace(task, needs=HardwareNeeds(("A100", "H100")), reuse_policy="prefer")
    if concurrent:
        original = peer.db.one(DEV, did)["spec_requested_json"]
        with peer.db.transaction() as c:
            c.execute(
                "UPDATE device_leases SET spec_requested_json=? WHERE device_lease_id=?",
                (json.dumps(json.loads(original) | {"wallet_live_providers": []}), did),
            )
        order = peer._order_round

        def interleave(q, grant, candidates):
            order(q, grant, candidates)
            assert candidates[0][0].hardware == "H100" and candidates[0][1] is None
            with peer.db.transaction() as c:
                c.execute(
                    "UPDATE device_leases SET spec_requested_json=? WHERE device_lease_id=?",
                    (original, did),
                )

        monkeypatch.setattr(peer, "_order_round", interleave)
    with pytest.raises(CapacityUnavailable, match="wallet provider unavailable"):
        peer.submit("g", both)
    assert peer.db.one(DEV, did)["generation"] == 1 and len(peer.leases()) == 1
    peer.revoke("g")


def test_legacy_ssh_uses_unmerged_actual_estimate_after_settlement(tmp_path):
    master, ssh, active, _ = _legacy_reservation(tmp_path)
    did = active["device_lease"]
    with master.db.transaction() as c:
        c.execute(
            """UPDATE device_leases SET balance_before=8,
            spec_requested_json=json_set(spec_requested_json,'$.account_balance',8)
            WHERE device_lease_id=?""",
            (did,),
        )
    live = _cloud(tmp_path)
    live.catalog = [replace(live.catalog[0], account_balance=8)]
    peer = LocalMaster(tmp_path, {"ssh": ssh, "mock": live})
    peer.create_grant(Grant("other", ("mock",), budgets={"CU": Budget()}))
    other = peer.submit("other", TaskSpec(("train",)))
    assert peer.stop(other["run"])
    assert peer.db.one(DEV, other["device_lease"])["actual_cost"] == 3
    # The live 8 already reflects the settled 3. At a floor of 6 exactly two units fit.
    peer.extend(active["run"], 1200)
    row = peer.db.one(DEV, did)
    requested = json.loads(row["spec_requested_json"])
    assert requested["wallet_opening_balance"] == 20 and requested["wallet_live_providers"] == ["mock"]
    assert row["worst_case_cost"] == 2
    with pytest.raises(BalanceBelowFloor):
        peer.extend(active["run"], 1)
    assert peer.stop(active["run"])


@pytest.mark.parametrize("kind", ["static", "local"])
def test_extension_skips_out_of_grant_static_siblings(tmp_path, monkeypatch, kind):
    _, ssh, active = _active_ssh(tmp_path)
    if kind == "local":
        name = "local"
        sibling = LocalProcessCompute(tmp_path / "local", billing_unit="CU", billing_account_id="shared")
    else:
        name = "mock"
        sibling = _cloud(tmp_path)
        sibling.catalog = [replace(sibling.catalog[0], balance_refreshable=False, account_balance=1)]
    read = Mock(side_effect=AssertionError("unneeded sibling probe"))
    monkeypatch.setattr(sibling, "offers", read)
    peer = LocalMaster(tmp_path, {"ssh": ssh, name: sibling})
    peer.extend(active["run"], 1200)
    row = peer.db.one(DEV, active["device_lease"])
    assert json.loads(row["spec_requested_json"])["wallet_opening_balance"] == 20
    assert row["worst_case_cost"] == 2
    read.assert_not_called()
    assert peer.stop(active["run"])


@pytest.mark.parametrize(("name", "opening"), [("mock", 8), ("outside", 20)])
def test_extension_filters_static_rows_in_a_mixed_catalog(tmp_path, name, opening):
    # This grant allows ssh and mock. Both catalogs must still supply their live quote.
    _, ssh, active, _ = _legacy_reservation(tmp_path)
    sibling = _cloud(tmp_path)
    live = replace(sibling.catalog[0], provider_id=name)
    sibling.catalog = [live, replace(live, hardware="T4", balance_refreshable=False, account_balance=8)]
    peer = LocalMaster(tmp_path, {"ssh": ssh, name: sibling})
    peer.extend(active["run"], 1200)
    requested = json.loads(peer.db.one(DEV, active["device_lease"])["spec_requested_json"])
    assert requested["wallet_live_providers"] == [name]
    assert requested["wallet_opening_balance"] == opening
    assert peer.stop(active["run"])


def test_wallet_retry_accounts_for_settlements_between_quotes(tmp_path, monkeypatch):
    cloud = _cloud(tmp_path)
    peer = LocalMaster(tmp_path, {"mock": cloud})
    peer.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}, max_concurrent_devices=3))
    task = TaskSpec(("train",), duration_s=60)
    running = [peer.submit("g", task)["run"] for _ in range(2)]
    master = LocalMaster(tmp_path, {"mock": cloud})
    balances = []

    def quote(needs):
        balance = 4 + len(running) * 3
        balances.append(balance)
        if len(balances) == 1:
            assert peer.stop(running.pop())
        return [replace(cloud.catalog[0], account_balance=balance)]

    def settle_between_quotes(delay):
        assert delay > 0 and peer.stop(running.pop())

    monkeypatch.setattr(cloud, "offers", quote)
    monkeypatch.setattr(planning, "sleep", settle_between_quotes)
    job = master.submit("g", task)
    assert balances == [10, 4]
    assert master.db.one(DEV, job["device_lease"])["balance_before"] == 4
    assert master.stop(job["run"])
