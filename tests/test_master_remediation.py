"""Release and admission regressions with offline providers and a real ledger."""

import json

import pytest
from test_acquire_backoff import SPEC
from test_acquire_backoff import setup_cloud as setup_queue
from test_wave1_lifecycle import record_success, setup_cloud

from ml_orch_v2 import diagnostics
from ml_orch_v2.adapters.compute_autodl import AutoDLAdapter
from ml_orch_v2.master import DEV, LocalMaster
from ml_orch_v2.types import (
    BalanceBelowFloor,
    Budget,
    Grant,
    HealthResult,
    InspectResult,
    TaskSpec,
)


def test_direct_master_excludes_pin_from_late_inventory(tmp_path, http_root, monkeypatch):
    cloud, original = setup_cloud(tmp_path, http_root, monkeypatch, "autodl")
    cloud.reject = True
    ephemeral = original.compute["autodl"]
    ephemeral.provider_id = "ephemeral"
    pinned = AutoDLAdapter(
        root=tmp_path / "slots" / "pinned",
        provider_id="pinned",
        pinned_instance_uuid="pro-keep",
        api_client=cloud.request,
        runner=cloud.runner,
    )
    master = LocalMaster(
        tmp_path, compute={"ephemeral": ephemeral, "pinned": pinned}, clock=original.clock
    )
    master.create_grant(
        Grant(
            "direct",
            ("ephemeral",),
            managed_output_prefix=http_root + "/direct",
            budgets={"CNY": Budget()},
        )
    )
    task = master.submit("direct", TaskSpec(("train",), acquire_timeout_s=900))
    lease = master.db.one("SELECT * FROM device_leases")
    assert lease["device_released"] and lease["creation_state"] == "NEVER_CREATED"
    did = lease["device_lease_id"]
    cloud.api.instances["pro-keep"] = {
        "instance_uuid": "pro-keep",
        "name": "orch-" + did,
        "status": "running",
    }
    assert ephemeral.inspect() == []
    master.reconcile()
    assert master.status(task["run"])["reason"] != "LATE_CREATE"
    assert master.db.one(DEV, did)["backend_ref"] is None
    assert cloud.api.instances["pro-keep"]["status"] == "running"
    assert not any(path.endswith(("/power_off", "/release")) for _, path, _ in cloud.api.calls)


def test_delayed_autodl_ack_cannot_replace_observed_uuid(tmp_path, http_root, monkeypatch):
    _, master = setup_cloud(tmp_path, http_root, monkeypatch, "autodl")
    task = master.submit("g", TaskSpec(("train",)))
    did = task["device_lease"]
    uuid = master.db.one(DEV, did)["backend_ref"]
    assert master.stop(task["run"])
    assert not master.activate(did, 1, "pro-other", {})
    lease = master.db.one(DEV, did)
    assert lease["backend_ref"] == uuid and lease["device_released"] and not lease["cleanup_pending"]


@pytest.mark.parametrize("error", [TimeoutError, ConnectionResetError])
def test_lost_image_post_ack_reconciles_before_destroy(tmp_path, http_root, monkeypatch, error):
    cloud, master = setup_cloud(tmp_path, http_root, monkeypatch, "autodl")
    task = master.submit("g", TaskSpec(("train",), save_image_name="checkpoint"))
    record_success(master, task)
    did = task["device_lease"]
    adapter = master.compute["autodl"]
    marker = adapter.root / did / "saving_image.json"
    cloud.api.images.append({"image_uuid": "old", "name": "checkpoint", "status": "finished"})
    posted = []

    def lose_ack(method, path, body, timeout):
        if path.endswith("/image/save"):
            posted.append(body)
            raise error("lost reply")
        return cloud.request(method, path, body, timeout)

    monkeypatch.setattr(adapter, "_api_client", lose_ack)
    master.finish(master.db.one(DEV, did), "finished", master.clock())
    intent = json.loads(marker.read_text())
    assert intent["ambiguous"] and intent["before_uuids"] == ["old"]
    assert intent["deadline"] == master.clock() + adapter.save_image_timeout_s
    peer = cloud.controller()
    monkeypatch.setattr(peer.compute["autodl"], "_api_client", lose_ack)
    waits = []

    def delayed_image(delay):
        current = peer.db.one(DEV, did)
        assert current["save_image_pending"] and current["save_image_started"]
        assert not current["device_released"] and marker.exists()
        assert not any(path.endswith("/release") for _, path, _ in cloud.api.calls)
        waits.append(delay)
        if len(waits) == 1:
            cloud.api.images.append({"image_uuid": "late", "name": "checkpoint", "status": "saving"})
        else:
            assert len(waits) == 2
            cloud.api.images[-1]["status"] = "finished"

    monkeypatch.setattr(cloud.clock, "sleep", delayed_image)
    peer.reconcile(now=master.clock())
    assert len(posted) == 1 and len(waits) == 2
    assert not marker.exists() and not cloud.api.instances
    lease = master.db.one(DEV, did)
    assert lease["device_released"] and not lease["save_image_pending"]
    event = master.db.one("SELECT payload_json FROM events WHERE event_type='image_saved'")
    assert json.loads(event["payload_json"])["image_uuid"] == "late"


@pytest.mark.parametrize("reuse", ["require", "prefer"])
@pytest.mark.parametrize("inspected", [4, None], ids=["below-floor", "expired"])
def test_inspected_balance_blocks_warm_extension_and_fallback(
    tmp_path, http_root, monkeypatch, reuse, inspected
):
    cloud, master = setup_cloud(tmp_path, http_root, monkeypatch, "colab")
    master.create_grant(
        Grant(
            "floor",
            ("colab",),
            managed_output_prefix=http_root + "/floor",
            budgets={"CU": Budget(min_balance=5)},
        )
    )
    adapter = master.compute["colab"]
    monkeypatch.setattr(adapter, "usage", lambda: 20)
    monkeypatch.setattr(adapter, "health_check", lambda *a, **kw: HealthResult(True))
    first = master.submit("floor", TaskSpec(("train",), duration_s=300, keep_warm_s=90))
    did = first["device_lease"]
    record_success(master, first)
    master.finish(master.db.one(DEV, did), "finished", master.clock())
    before = master.db.one(DEV, did)
    assert before["keep_warm_until"] and adapter._balance_cache[0] == 20

    def inspect(device):
        assert device == did and adapter._balance_cache[0] == 20
        if inspected is None:
            adapter._balance_cache = (20, cloud.clock.monotonic() - adapter.usage_cache_ttl_s)
        return [InspectResult(did, before["backend_ref"], "finished", generation=1, balance=inspected)]

    monkeypatch.setattr(adapter, "inspect", inspect)
    second = TaskSpec(("train",), duration_s=600, reuse_policy=reuse)
    with pytest.raises(BalanceBelowFloor):
        master.plan("floor", second)
    with pytest.raises(BalanceBelowFloor):
        master.submit("floor", second)
    after = master.db.one(DEV, did)
    assert after["generation"] == 1 and after["stop_by"] == before["stop_by"]
    assert cloud.sessions == {"orch-" + did}


def test_poll_delay_respects_retry_floor_even_if_attempt_is_due(tmp_path):
    master, _, clock = setup_queue(tmp_path)
    task = master.submit("g", SPEC)
    with master.db.transaction() as c:
        c.execute(
            "UPDATE run_acquisitions SET next_attempt_at=?,retry_not_before=?",
            (clock.now, clock.now + 65),
        )
    assert master.poll_delay(300, runs=(task["run"],)) == 65


def test_poll_delay_wakes_at_ambiguous_create_deadline(tmp_path, http_root, monkeypatch):
    cloud, master = setup_cloud(tmp_path, http_root, monkeypatch, "colab")

    def timeout():
        raise TimeoutError

    cloud.on_create = timeout
    task = master.submit("g", TaskSpec(("train",), create_timeout_s=480, acquire_timeout_s=900))
    assert task["acquisition_state"] == "pending_verify"
    cloud.clock.time.return_value += master.compute["colab"].pending_verify_timeout_s - 3
    assert master.poll_delay(300, runs=(task["run"],)) == pytest.approx(3)


def test_bootstrap_failure_survives_diagnostic_filter():
    assert diagnostics.clean({"error_code": "BOOTSTRAP_FAILED"}) == {"error_code": "BOOTSTRAP_FAILED"}
