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
