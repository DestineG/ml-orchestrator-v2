"""A cached warm observation must not raise another target's wallet balance."""

import pytest
from test_wave1_lifecycle import record_success, setup_cloud

from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.master import DEV
from ml_orch_v2.types import (
    BalanceBelowFloor,
    Budget,
    Grant,
    HardwareNeeds,
    HealthResult,
    InspectResult,
    TaskSpec,
)


@pytest.mark.parametrize("order", [("colab", "second"), ("second", "colab")])
def test_warm_cached_balance_cannot_raise_fresh_sibling_offer(tmp_path, http_root, monkeypatch, order):
    cloud, master = setup_cloud(tmp_path, http_root, monkeypatch, "colab")
    a = master.compute["colab"]
    a.billing_account_id = "shared"
    b = ColabAdapter(
        root=tmp_path / "slots/second",
        provider_id="second",
        billing_account_id="shared",
        runner=cloud.runner,
        shapes={"L4": (24, 100, 2.0)},
    )
    master.compute["second"] = b
    master.create_grant(
        Grant(
            "floor",
            order,
            managed_output_prefix=http_root + "/floor",
            budgets={"CU": Budget(min_balance=5)},
        )
    )
    monkeypatch.setattr(a, "usage", lambda: 20)
    monkeypatch.setattr(a, "health_check", lambda *args, **kwargs: HealthResult(True))
    monkeypatch.setattr(b, "usage", lambda: 20)
    first = master.submit(
        "floor",
        TaskSpec(("train",), needs=HardwareNeeds(("T4",)), duration_s=300, keep_warm_s=90),
    )
    record_success(master, first)
    did = first["device_lease"]
    master.finish(master.db.one(DEV, did), "finished", master.clock())
    warm = master.db.one(DEV, did)
    assert warm["keep_warm_until"] and a._balance_cache[0] == 20
    b._balance_cache = None
    monkeypatch.setattr(b, "usage", lambda: 4)
    inspected = []

    def inspect(device):
        inspected.append(device)
        return [InspectResult(device, warm["backend_ref"], "unknown", balance=20, generation=1)]

    monkeypatch.setattr(a, "inspect", inspect)
    second = TaskSpec(("train",), duration_s=200, reuse_policy="prefer")
    with pytest.raises(BalanceBelowFloor):
        master.plan("floor", second)
    assert b._balance_cache[0] == 4 and inspected == [did]
    with pytest.raises(BalanceBelowFloor):
        master.submit("floor", second)
    assert cloud.sessions == {"orch-" + did}
    assert master.db.one(DEV, did)["generation"] == 1
