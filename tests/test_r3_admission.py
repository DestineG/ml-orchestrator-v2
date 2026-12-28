"""Wallet identity, pricing and contributor persistence across controller restarts."""

import json
from contextlib import closing
from dataclasses import asdict, replace
from unittest.mock import Mock

import pytest
from test_acquire_backoff import Clock
from test_astra_regressions import CapturingCloud
from test_controller_fences import _cloud
from test_milestone_c import end
from test_unified_ssh_lifecycle import Host, adapter

from ml_orch_v2 import planning
from ml_orch_v2.adapters.compute_autodl import AutoDLAdapter
from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.compute_local import LocalProcessCompute
from ml_orch_v2.adapters.compute_slurm import SlurmAdapter
from ml_orch_v2.adapters.remote import control_source
from ml_orch_v2.master import DEV, LocalMaster
from ml_orch_v2.types import (
    BalanceBelowFloor,
    Budget,
    BudgetExceeded,
    Grant,
    HardwareNeeds,
    Offer,
    TaskSpec,
)


@pytest.mark.parametrize("bind_fails", [False, True])
def test_warm_handoff_replaces_wallet_contributors(tmp_path, monkeypatch, bind_fails):
    static = CapturingCloud(tmp_path / "slots", {"A100": "running"})
    static.catalog = [
        replace(
            static.catalog[1], billing_account_id="shared", account_balance=20, balance_refreshable=False
        )
    ]
    clock = Clock()
    first = LocalMaster(tmp_path, {"mock": static}, clock=clock)
    first.create_grant(Grant("g", ("mock", "sibling"), budgets={"CU": Budget(min_balance=6)}))
    task = TaskSpec(("train",), duration_s=3600, keep_warm_s=60, needs=HardwareNeeds(("A100",)))
    did = first.submit("g", task)["device_lease"]
    end(first, static, code=0)
    original = first.db.one(DEV, did)["spec_requested_json"]
    assert json.loads(original)["wallet_live_providers"] == []

    sibling = _cloud(tmp_path)
    sibling.catalog = [replace(sibling.catalog[0], provider_id="sibling", hardware="L4")]
    providers = {"mock": static, "sibling": sibling}
    second = LocalMaster(tmp_path, providers, clock=clock)
    handoff = replace(task, reuse_policy="require")
    if bind_fails:

        def fail_bind(*args):
            reserved = second.db.one(DEV, did)
            assert reserved["generation"] == 2
            assert json.loads(reserved["spec_requested_json"])["wallet_live_providers"] == ["sibling"]
            raise ValueError("bind failed")

        monkeypatch.setattr(second, "access", fail_bind)
        with pytest.raises(ValueError, match="bind failed"):
            second.submit("g", handoff)
        restored = second.db.one(DEV, did)
        assert restored["generation"] == 1 and restored["spec_requested_json"] == original
    else:
        active = second.submit("g", handoff)
        assert active["generation"] == 2 and active["device_lease"] == did
        restarted = LocalMaster(tmp_path, providers, clock=clock)
        # The live sibling quotes 10. The existing 3 plus another 3 would leave only 4.
        with pytest.raises(BalanceBelowFloor):
            restarted.extend(active["run"], 3600)
        assert restarted.db.one(DEV, did)["worst_case_cost"] == 3
    second.revoke("g")


@pytest.mark.parametrize("order", [("ssh", "autodl"), ("autodl", "ssh")])
def test_filtered_autodl_wallet_bounds_static_ssh(tmp_path, monkeypatch, order):
    settled = _cloud(tmp_path)
    settled.catalog = [replace(settled.catalog[0], billing_unit="CNY")]
    host = Host()
    ssh = adapter(
        tmp_path / "ssh",
        host,
        billing_unit="CNY",
        billing_account_id="shared",
        rate_per_hour=3,
        account_balance=20,
        release_mode="cleanup",
        network_zones=("local",),
        mounted_volumes=("local",),
    )
    options = {
        "shapes": {"A100": ("gpu", 1, 40, 100, 3)},
        "network_zones": ("local",),
        "mounted_volumes": ("local",),
    }
    live = AutoDLAdapter(root=tmp_path / "live", billing_account_id="shared", **options)
    other = AutoDLAdapter(
        root=tmp_path / "other", provider_id="other", billing_account_id="other", **options
    )
    quote = Mock(side_effect=[10, 7])
    offline = Mock(side_effect=AssertionError("unrelated wallet contacted"))
    monkeypatch.setattr(live, "balance", quote)
    monkeypatch.setattr(other, "balance", offline)
    # Reserve before the AutoDL wallet is registered, then seed its pre-settlement cache.
    original = LocalMaster(tmp_path, {"mock": settled})
    original.create_grant(Grant("old", ("mock",), budgets={"CNY": Budget()}))
    previous = original.submit("old", TaskSpec(("train",)))
    master = LocalMaster(tmp_path, {"ssh": ssh, "autodl": live, "other": other})
    master.create_grant(Grant("g", (*order, "other"), budgets={"CNY": Budget(min_balance=6)}))
    assert live.snapshot() == 10
    assert original.stop(previous["run"])
    assert master.db.one(DEV, previous["device_lease"])["actual_cost"] == 3
    task = TaskSpec(("train",), needs=HardwareNeeds(("L4",)), duration_s=3600)
    for operation in (master.plan, master.submit):
        with pytest.raises(BalanceBelowFloor):
            operation("g", task)
    assert not master.leases("g") and not host.calls
    # Exactly one unit still fits. The settled debit is already in the live balance.
    (offer,) = master.plan("g", replace(task, duration_s=1200))
    assert offer.provider_id == "ssh" and offer.account_balance == 7
    assert offer.wallet_live_providers == ("autodl",)
    assert quote.call_count == 2
    offline.assert_not_called()


@pytest.mark.parametrize("bad", [False, True, 0, 42, "", " \t ", " ", "\u3000", "\u00a0"])
def test_billing_account_id_rejected_at_construction(tmp_path, bad):
    for construct in (
        lambda: adapter(tmp_path, Host(), billing_account_id=bad),
        lambda: SlurmAdapter("L4", 24, 100, root=tmp_path, billing_account_id=bad),
        lambda: AutoDLAdapter(root=tmp_path, billing_account_id=bad),
        lambda: ColabAdapter(root=tmp_path, billing_account_id=bad),
        lambda: LocalProcessCompute(tmp_path, billing_account_id=bad),
    ):
        with pytest.raises(ValueError, match="billing_account_id"):
            construct()


def test_sqlite_wallet_whitespace_matches_python():
    assert planning._WHITESPACE == "".join(chr(c) for c in range(0x110000) if chr(c).isspace())


@pytest.mark.parametrize("legacy", [False, True, 0, 42, "", " \t ", " ", "\u3000", "\u00a0", None, "0"])
def test_legacy_wallet_key_matches_costs_and_revisions(tmp_path, legacy):
    cloud = _cloud(tmp_path)
    master = LocalMaster(tmp_path, {"mock": cloud})
    master.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
    active = master.submit("g", TaskSpec(("train",), duration_s=3600))
    offer = replace(cloud.catalog[0], billing_account_id=legacy)
    key = ("CU", "0" if legacy == "0" else "mock")
    assert planning.wallet(offer) == key
    with master.db.transaction() as conn:
        conn.execute(
            "UPDATE device_leases SET spec_requested_json=? WHERE device_lease_id=?",
            (json.dumps(asdict(offer)), active["device_lease"]),
        )
        assert planning.costs(conn, None, *key) == (0, 3)
        grant = {"grant_id": "g", "budgets_json": '{"CU":{"min_balance":6}}'}
        with pytest.raises(BalanceBelowFloor):
            planning.admit(conn, grant, offer, 3600)
    assert master.stop(active["run"])
    revisions = master._wallets.snapshot()
    assert revisions[key] > 0
    with closing(master.db.connect()) as conn:
        assert planning.costs(conn, None, *key) == (3, 0)
        assert master._wallets.current(conn, [offer], revisions)
        assert not master._wallets.current(conn, [offer], {})


def test_colab_send_control_public_keywords(tmp_path, monkeypatch):
    colab = ColabAdapter(root=tmp_path)
    execute = Mock()
    monkeypatch.setattr(colab, "execute", execute)
    payload = {"stop": True}
    colab.send_control(device_lease_id="d", generation=2, payload=payload)
    execute.assert_called_once_with("d", control_source(f"{colab.remote.remote_root}/d/2", payload))


@pytest.mark.parametrize("bad", [True, False, -1, float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize(
    "field",
    [
        "rate_per_hour",
        "ram_gb",
        "disk_gb",
        "account_balance",
        "gpu_count",
        "connect_timeout_s",
        "keepalive_interval_s",
        "keepalive_count",
        "control_timeout_s",
    ],
)
def test_slurm_rejects_invalid_numbers(tmp_path, field, bad):
    options = {"ram_gb": 24, "disk_gb": 100, field: bad}
    with pytest.raises(ValueError, match=field):
        SlurmAdapter("L4", root=tmp_path, **options)


@pytest.mark.parametrize("bad", [True, False, -1, float("nan"), float("inf"), -float("inf")])
def test_admit_rejects_invalid_provider_rate(tmp_path, bad):
    grant = {"grant_id": "g", "budgets_json": '{"CU":{}}'}
    offer = Offer("custom", "L4", 24, 100, "CU", bad)
    with (
        closing(LocalMaster(tmp_path, {}).db.connect()) as conn,
        pytest.raises(BudgetExceeded, match="rate_per_hour"),
    ):
        planning.admit(conn, grant, offer, 3600)
