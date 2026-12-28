"""Shared wallet evidence survives target filtering and warm handoffs."""

import json
import subprocess
from dataclasses import replace
from unittest.mock import Mock

import pytest
from test_acquire_backoff import Clock
from test_astra_regressions import CapturingCloud
from test_controller_fences import _cloud
from test_milestone_c import end
from test_r2_admission import _legacy_reservation
from test_unified_ssh_lifecycle import Host, adapter

from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.master import DEV, LocalMaster
from ml_orch_v2.types import (
    BalanceBelowFloor,
    Budget,
    CapacityUnavailable,
    Grant,
    HardwareNeeds,
    TaskSpec,
)


@pytest.mark.parametrize("allowed", [("ssh", "live"), ("ssh",)])
def test_incompatible_ssh_contributes_only_to_its_wallet(tmp_path, allowed):
    host = Host()
    local = {"network_zones": ("local",), "mounted_volumes": ("local",)}
    config = {"rate_per_hour": 3, "release_mode": "cleanup", "billing_unit": "CU"}
    static = adapter(
        tmp_path / "ssh", host, billing_account_id="shared", account_balance=20, **local, **config
    )
    read = Mock(return_value=subprocess.CompletedProcess(["balance"], 0, "7"))
    live = adapter(
        tmp_path / "live",
        read,
        provider_id="live",
        billing_account_id="shared",
        balance_command=("balance",),
        **config,
    )
    offline = Mock(side_effect=AssertionError("unrelated wallet contacted"))
    other = adapter(
        tmp_path / "other",
        offline,
        provider_id="other",
        billing_account_id="other",
        balance_command=("balance",),
        **config,
    )
    colab = ColabAdapter(root=tmp_path / "colab", runner=offline, shapes={"A100": (40, 100, 3)}, **local)
    master = LocalMaster(tmp_path, {"ssh": static, "live": live, "other": other, "colab": colab})
    master.create_grant(Grant("g", (*allowed, "other", "colab"), budgets={"CU": Budget(min_balance=6)}))
    task = TaskSpec(("train",), duration_s=3600, needs=HardwareNeeds(("L4",)))
    for operation in (master.plan, master.submit):
        with pytest.raises(BalanceBelowFloor):
            operation("g", task)
    assert not master.leases("g") and not host.calls
    (offer,) = master.plan("g", replace(task, duration_s=1200))
    assert offer.provider_id == "ssh" and offer.account_balance == 7
    assert offer.wallet_live_providers == ("live",) and offer.wallet_opening_balance == 20
    read.assert_called_once()
    offline.assert_not_called()


def test_sibling_discovery_skips_unrelated_and_static_catalogs(tmp_path, monkeypatch):
    cloud = _cloud(tmp_path)
    providers = {"mock": cloud}
    offline = Mock(side_effect=AssertionError("unrelated provider contacted"))
    for name, changes in (
        ("static", {"balance_refreshable": False, "account_balance": None}),
        ("other", {"billing_account_id": "other"}),
        ("usd", {"billing_unit": "USD"}),
    ):
        sibling = _cloud(tmp_path / name)
        sibling.catalog = [replace(sibling.catalog[0], provider_id=name, **changes)]
        monkeypatch.setattr(sibling, "offers", offline)
        providers[name] = sibling
    controller = LocalMaster(tmp_path, providers)
    controller.create_grant(Grant("g", ("mock",), budgets={"CU": Budget(min_balance=6)}))
    (offer,) = controller.plan("g", TaskSpec(("train",), duration_s=3600))
    assert offer.wallet_live_providers == ("mock",) and offer.account_balance == 10
    offline.assert_not_called()


def _warm_wallet(tmp_path, opening=20, balance=10):
    static = CapturingCloud(tmp_path / "slots", {"A100": "running"})
    static.catalog = [
        replace(
            static.catalog[1],
            billing_account_id="shared",
            account_balance=opening,
            balance_refreshable=False,
        )
    ]
    live = _cloud(tmp_path)
    live.catalog = [replace(live.catalog[0], provider_id="live", hardware="L4", account_balance=balance)]
    clock = Clock()
    master = LocalMaster(tmp_path, {"mock": static, "live": live}, clock=clock)
    master.create_grant(Grant("g", ("mock", "live"), budgets={"CU": Budget(min_balance=6)}))
    task = TaskSpec(("train",), duration_s=3600, keep_warm_s=60, needs=HardwareNeeds(("A100",)))
    did = master.submit("g", task)["device_lease"]
    end(master, static, code=0)
    return static, live, clock, did, replace(task, reuse_policy="require")


@pytest.mark.parametrize("withdrawn", [False, True])
def test_warm_handoff_requires_committed_live_contributors(tmp_path, withdrawn):
    static, live, clock, did, task = _warm_wallet(tmp_path)
    providers = {"mock": static}
    if withdrawn:
        live.catalog = [replace(live.catalog[0], balance_refreshable=False)]
        providers["live"] = live
    restarted = LocalMaster(tmp_path, providers, clock=clock)
    before = restarted.db.one(DEV, did)
    assert json.loads(before["spec_requested_json"])["wallet_live_providers"] == ["live"]
    for operation in (restarted.plan, restarted.submit):
        with pytest.raises(CapacityUnavailable, match="wallet"):
            operation("g", task)
    after = restarted.db.one(DEV, did)
    assert after["generation"] == 1 and after["spec_requested_json"] == before["spec_requested_json"]
    live.catalog = [replace(live.catalog[0], balance_refreshable=True)]
    restored = LocalMaster(tmp_path, {"mock": static, "live": live}, clock=clock)
    active = restored.submit("g", task)
    assert active["generation"] == 2 and active["device_lease"] == did
    with pytest.raises(BalanceBelowFloor):
        restored.extend(active["run"], 3600)
    assert restored.db.one(DEV, did)["worst_case_cost"] == 3
    restored.revoke("g")


def test_warm_handoff_preserves_lower_opening_bound(tmp_path):
    static, live, clock, did, task = _warm_wallet(tmp_path, opening=10, balance=20)
    static.catalog = [replace(static.catalog[0], account_balance=20)]
    restarted = LocalMaster(tmp_path, {"mock": static, "live": live}, clock=clock)
    for operation in (restarted.plan, restarted.submit):
        with pytest.raises(BalanceBelowFloor):
            operation("g", replace(task, duration_s=7200))
    (offer,) = restarted.plan("g", task)
    assert offer.wallet_opening_balance == offer.account_balance == 10
    active = restarted.submit("g", task)
    lease = restarted.db.one(DEV, did)
    assert lease["generation"] == 2
    assert json.loads(lease["spec_requested_json"])["wallet_opening_balance"] == 10
    with pytest.raises(BalanceBelowFloor):
        restarted.extend(active["run"], 3600)
    restarted.revoke("g")


def test_legacy_quote_upgrade_keeps_an_existing_opening_bound(tmp_path):
    master, _, active, _ = _legacy_reservation(tmp_path)
    did = active["device_lease"]
    with master.db.transaction() as conn:
        conn.execute(
            """UPDATE device_leases SET spec_requested_json =
            json_set(spec_requested_json, '$.wallet_opening_balance', 8) WHERE device_lease_id=?""",
            (did,),
        )
    with pytest.raises(BalanceBelowFloor):
        master.extend(active["run"], 2400)
    master.extend(active["run"], 1200)
    row = master.db.one(DEV, did)
    assert row["worst_case_cost"] == 2
    assert json.loads(row["spec_requested_json"])["wallet_opening_balance"] == 8
    assert master.stop(active["run"])
