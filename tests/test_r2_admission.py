"""Wallet settlement, warm-contract and release evidence across controller calls."""

import json
import sqlite3
import subprocess
from contextlib import closing, suppress
from dataclasses import replace

import pytest
from test_controller_fences import _cloud
from test_milestone_c import end, setup
from test_unified_ssh_lifecycle import MANAGED, Host, adapter

from ml_orch_v2.master import DEV, LocalMaster, costs
from ml_orch_v2.types import (
    BalanceBelowFloor,
    Budget,
    BudgetExceeded,
    CapacityUnavailable,
    Grant,
    HardwareNeeds,
    TaskSpec,
)


def _slot(root, runner, **kwargs):
    return adapter(
        root / "ssh",
        runner,
        billing_unit="CU",
        billing_account_id="shared",
        rate_per_hour=3,
        release_mode="cleanup",
        network_zones=("local",),
        mounted_volumes=("local",),
        **kwargs,
    )


@pytest.mark.parametrize("action", ["submit", "plan", "extend"])
def test_mixed_wallet_refreshes_filtered_live_contributor(tmp_path, monkeypatch, action):
    cloud = _cloud(tmp_path)
    ssh = _slot(tmp_path, Host(), account_balance=20)
    providers = {"ssh": ssh, "mock": cloud}
    peer = LocalMaster(tmp_path, providers)
    peer.create_grant(Grant("B", ("mock",), budgets={"CU": Budget()}))
    peer.create_grant(Grant("A", ("ssh", "mock"), budgets={"CU": Budget(min_balance=6)}))
    other = peer.submit("B", TaskSpec(("other",)))
    spec = TaskSpec(("train",), needs=HardwareNeeds(("L4",)), duration_s=3600)
    observed = []

    def read_balance(needs):
        with closing(peer.db.connect()) as c:
            settled, _ = costs(c, None, "CU", "shared")
        observed.append(10 - settled)
        if len(observed) == 1 and action != "extend":
            assert peer.stop(other["run"])
        return [replace(cloud.catalog[0], account_balance=observed[-1])]

    monkeypatch.setattr(cloud, "offers", read_balance)
    master = LocalMaster(tmp_path, providers)
    if action == "extend":
        active = master.submit("A", replace(spec, duration_s=1200))
        assert peer.stop(other["run"])
        restarted = LocalMaster(tmp_path, providers)
        with pytest.raises(BalanceBelowFloor):
            restarted.extend(active["run"], 2400)
        assert restarted.db.one(DEV, active["device_lease"])["worst_case_cost"] == 1
        assert restarted.stop(active["run"])
    else:
        with pytest.raises(BalanceBelowFloor):
            getattr(master, action)("A", spec)
        assert not master.leases("A")
    assert observed == [10, 7]
    assert peer.db.one(DEV, other["device_lease"])["actual_cost"] == 3
    # A new 1 CU reservation fits unless the SSH run still has unattributed cost.
    # Subtracting the settled 3 from the live 7 again would reject even 0.5 CU.
    duration = 600 if action == "extend" else 1200
    assert master.plan("A", replace(spec, duration_s=duration))[0].account_balance == 7


def _legacy_reservation(tmp_path):
    ssh = _slot(tmp_path, Host(), account_balance=20)
    master = LocalMaster(tmp_path, {"ssh": ssh})
    master.create_grant(Grant("g", ("ssh", "mock"), budgets={"CU": Budget(min_balance=6)}))
    task = TaskSpec(("train",), needs=HardwareNeeds(("L4",)), duration_s=1200)
    active = master.submit("g", task)
    did = active["device_lease"]
    # Complete 5b0278b Offer schema, as stored for a static SSH reservation.
    legacy = json.dumps(
        {
            "provider_id": "ssh",
            "hardware": "L4",
            "ram_gb": 32,
            "disk_gb": 128,
            "billing_unit": "CU",
            "rate_per_hour": 3,
            "account_balance": 20,
            "ownership": "attached",
            "reusable": True,
            "isolation": "process_group",
            "warnings": [],
            "billing_account_id": "shared",
            "speed_rank": 30032,
        }
    )
    with master.db.transaction() as c:
        c.execute(
            "UPDATE device_leases SET spec_requested_json=?, spec_actual_json=? WHERE device_lease_id=?",
            (legacy, legacy, did),
        )
    return master, ssh, active, task


@pytest.mark.parametrize("balance", [7, None, float("nan"), 9])
def test_legacy_extension_rediscovers_live_wallet_outside_writer(tmp_path, monkeypatch, balance):
    master, ssh, active, task = _legacy_reservation(tmp_path)
    did = active["device_lease"]
    live = _cloud(tmp_path)
    reads = []

    def offers(needs):
        # Another connection must be able to take the writer lock during discovery.
        with master.db.transaction(timeout=0):
            reads.append(needs)
        return [
            replace(live.catalog[0], account_balance=balance),
            replace(live.catalog[0], billing_unit="USD", account_balance=None),
            replace(live.catalog[0], billing_account_id="other", account_balance=None),
        ]

    monkeypatch.setattr(live, "offers", offers)
    peer = LocalMaster(tmp_path, {"mock": live, "ssh": ssh})
    if balance == 9:
        peer.extend(active["run"], 2400)
        row = peer.db.one(DEV, did)
        assert row["worst_case_cost"] == 3
        upgraded = json.loads(row["spec_requested_json"])
        assert upgraded["wallet_live_providers"] == ["mock"]
        assert upgraded["wallet_opening_balance"] == 20 and not upgraded["balance_refreshable"]
        with pytest.raises(CapacityUnavailable, match="wallet provider unavailable"):
            master.extend(active["run"], 1)
    else:
        with pytest.raises(BalanceBelowFloor):
            peer.extend(active["run"], 2400)
        row = peer.db.one(DEV, did)
        assert row["stop_by"] == active["stop_by"] and row["worst_case_cost"] == 1
    assert reads == [task.needs]
    assert peer.stop(active["run"])


@pytest.mark.parametrize("withdrawn", [True, False])
def test_legacy_extension_rebuilds_wallet_after_settlement(tmp_path, monkeypatch, withdrawn):
    master, ssh, active, _ = _legacy_reservation(tmp_path)
    live = _cloud(tmp_path)
    peer = LocalMaster(tmp_path, {"mock": live, "ssh": ssh})
    peer.create_grant(Grant("other", ("mock",), budgets={"CU": Budget()}))
    sibling = peer.submit("other", TaskSpec(("other",)))
    reads = []

    def settle(needs):
        reads.append(needs)
        if len(reads) == 1:
            assert peer.stop(sibling["run"])
        elif withdrawn:
            return []
        else:
            return [
                live.catalog[0],
                replace(live.catalog[0], balance_refreshable=False, account_balance=None),
            ]
        return live.catalog

    monkeypatch.setattr(live, "offers", settle)
    with pytest.raises(CapacityUnavailable if withdrawn else BalanceBelowFloor):
        peer.extend(active["run"], 2400)
    assert len(reads) == 2
    row = master.db.one(DEV, active["device_lease"])
    assert (
        row["stop_by"] == active["stop_by"] and "wallet_live_providers" not in row["spec_requested_json"]
    )
    assert master.stop(active["run"])


def test_requote_replaces_all_live_bounds_after_settlement(tmp_path, monkeypatch):
    cloud, sibling = _cloud(tmp_path), _cloud(tmp_path / "sibling")
    ssh = _slot(tmp_path, Host(), account_balance=20)
    master = LocalMaster(tmp_path, {"mock": cloud, "sibling": sibling, "ssh": ssh})
    master.create_grant(Grant("B", ("mock",), budgets={"CU": Budget()}))
    master.create_grant(Grant("A", ("mock", "sibling", "ssh"), budgets={"CU": Budget(min_balance=6)}))
    other = master.submit("B", TaskSpec(("other",)))
    balances = iter([5, 10])  # The first read predates a top-up.
    monkeypatch.setattr(
        cloud, "offers", lambda needs: [replace(cloud.catalog[0], account_balance=next(balances))]
    )
    quotes = []

    def observe(needs):
        if not quotes:
            assert master.stop(other["run"])
            quotes.append(10)
        else:
            quotes.append(7)
        return [replace(sibling.catalog[0], provider_id="sibling", account_balance=quotes[-1])]

    monkeypatch.setattr(sibling, "offers", observe)
    task = TaskSpec(("train",), needs=HardwareNeeds(("L4",)), duration_s=1200)
    active = master.submit("A", task)
    assert quotes == [10, 7]
    lease = master.db.one(DEV, active["device_lease"])
    assert lease["balance_before"] == 7 and lease["worst_case_cost"] == 1
    assert master.stop(active["run"])


@pytest.mark.parametrize("settle_during_read", [False, True])
def test_plan_refreshes_live_cache_outside_snapshot(tmp_path, monkeypatch, settle_during_read):
    peer = LocalMaster(tmp_path, {"mock": _cloud(tmp_path)})
    peer.create_grant(Grant("B", ("mock",), budgets={"CU": Budget()}))
    other = peer.submit("B", TaskSpec(("other",)))
    observations = []
    connections = []

    def quote(argv, *, timeout):
        assert argv == ["balance"]
        for opened in connections:
            with suppress(sqlite3.ProgrammingError):  # Closed connections cannot hold a snapshot.
                assert not opened.in_transaction
        with closing(peer.db.connect()) as c:
            settled, _ = costs(c, None, "CU", "shared")
        observations.append(10 - settled)
        if len(observations) == 1 and settle_during_read:
            assert peer.stop(other["run"])
        return subprocess.CompletedProcess(argv, 0, str(observations[-1]))

    ssh = _slot(tmp_path, quote, balance_command=("balance",), usage_cache_ttl_s=600)
    master = LocalMaster(tmp_path, {"ssh": ssh})
    master.create_grant(Grant("A", ("ssh",), budgets={"CU": Budget(min_balance=6)}))
    connect = master.db.connect

    def track(**kwargs):
        c = connect(**kwargs)
        connections.append(c)
        return c

    monkeypatch.setattr(master.db, "connect", track)
    if not settle_during_read:
        assert ssh.offers(HardwareNeeds())[0].account_balance == 10
        assert peer.stop(other["run"])
    task = TaskSpec(("train",), duration_s=3600)
    with pytest.raises(BalanceBelowFloor):
        master.plan("A", task)
    assert observations == [10, 7]
    assert master.plan("A")[0].account_balance == 7
    with pytest.raises(BalanceBelowFloor):
        master.submit("A", task)
    assert not master.leases("A")


@pytest.mark.parametrize("ceiling", [65, 120])
def test_warm_extension_uses_committed_rate(tmp_path, ceiling):
    master, cloud = setup(tmp_path, Budget(max_total=ceiling))
    cloud.catalog = [replace(cloud.catalog[1], rate_per_hour=3600)]
    task = TaskSpec(("train",), duration_s=60, keep_warm_s=60)
    first = master.submit("g", task)
    did = first["device_lease"]
    end(master, cloud, code=0)
    before = master.db.one(DEV, did)
    assert before["worst_case_cost"] == 60 and before["keep_warm_until"]
    cloud.catalog = [replace(cloud.catalog[0], rate_per_hour=0)]
    longer = replace(task, duration_s=120, reuse_policy="require")
    if ceiling == 65:
        for operation in (master.plan, master.submit):
            with pytest.raises(BudgetExceeded):
                operation("g", longer)
        row = master.db.one(DEV, did)
        assert row["generation"] == 1 and row["stop_by"] == before["stop_by"]
        assert row["worst_case_cost"] == 60
    else:
        assert master.plan("g", longer)[0].rate_per_hour == 3600
        assert master.submit("g", longer)["generation"] == 2
        row = master.db.one(DEV, did)
        assert row["stop_by"] == row["created_at"] + 120
        assert row["worst_case_cost"] == 120 and row["rate_per_hour"] == 3600
        assert json.loads(row["spec_actual_json"])["rate_per_hour"] == 3600
    master.revoke("g")


def test_remote_cleanup_warning_can_accompany_confirmed_shutdown(tmp_path):
    host = Host()
    ssh = adapter(
        tmp_path / "ssh", host, network_zones=("local",), mounted_volumes=("local",), **MANAGED
    )
    master = LocalMaster(tmp_path, {"ssh": ssh})
    master.create_grant(Grant("g", ("ssh",), budgets={"CU": Budget()}))
    task = master.submit("g", TaskSpec(("train",)))
    host.fail.add("cleanup")
    assert master.stop(task["run"]) and host.state == "stopped"
    assert master.status(task["run"])["device_released"]
    warning = master.db.one(
        "SELECT payload_json FROM events WHERE event_type='release_unconfirmed' AND device_lease_id=?",
        task["device_lease"],
    )
    assert "remote cleanup failed" in json.loads(warning["payload_json"])["warning"]
