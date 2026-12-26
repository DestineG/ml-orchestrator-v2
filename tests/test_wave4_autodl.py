"""AutoDL identity and image recovery interleavings with offline transports."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from test_autodl_ownership import API, ensure, record
from test_wave1_lifecycle import record_success, setup_cloud

from ml_orch_v2.adapters.compute_autodl import AutoDLAdapter
from ml_orch_v2.adapters.registry import targets
from ml_orch_v2.adapters.remote import slot_lock
from ml_orch_v2.master import DEV, costs
from ml_orch_v2.types import OrchError, PendingVerify, TaskSpec


def timeout():
    raise TimeoutError


@pytest.mark.parametrize("status", ["booting", "unknown"])
def test_create_timeout_binds_first_uuid_before_activation(tmp_path, http_root, monkeypatch, status):
    cloud, master = setup_cloud(tmp_path, http_root, monkeypatch, "autodl")
    cloud.on_create = timeout
    task = master.submit("g", TaskSpec(("train",), acquire_timeout_s=1000))
    assert task["acquisition_state"] == "pending_verify"
    did = task["device_lease"]
    adapter = master.compute["autodl"]
    marker = adapter.root / did / "1" / "instance_uuid"
    assert not marker.exists() and master.db.one(DEV, did)["backend_ref"] is None
    name = "orch-" + did
    cloud.api.instances["A"] = {"instance_uuid": "A", "name": name, "status": status}
    inventory, _ = master._inventory("autodl")
    assert inventory[did].state == "unknown"
    row = master.db.one(DEV, did)
    assert row["phase"] == "acquiring" and row["creation_state"] == "OBSERVED"
    assert marker.read_text() == row["backend_ref"] == "A"

    cloud.api.instances.clear()
    cloud.api.instances["B"] = {"instance_uuid": "B", "name": name, "status": "running"}
    assert not adapter.release(did).clean
    assert marker.read_text() == "A"
    marker.unlink()
    assert not cloud.controller().release(did)
    assert marker.read_text() == "A"
    assert cloud.api.instances["B"]["status"] == "running"
    assert not any(path.endswith(("/power_off", "/release")) for _, path, _ in cloud.api.calls)
    cloud.api.instances.clear()
    assert master.release(did)
    with master.db.transaction() as c:
        assert costs(c, "g", "CNY")[1] == row["worst_case_cost"] > 0


def test_inspect_binds_uuid_even_during_startup_or_without_slot(tmp_path):
    api = API()
    api.add("A", "orch-d", "booting")
    api.add("B", "orch-other", "booting")
    slot = record(tmp_path)
    (slot / "starting").write_text(str(time.time() + 60))
    adapter = AutoDLAdapter(root=tmp_path, api_client=api)
    assert [r.backend_ref for r in adapter.inspect()] == ["B"]
    assert (slot / "instance_uuid").read_text() == "A"
    assert (tmp_path / "other/1/instance_uuid").read_text() == "B"


@pytest.mark.parametrize("placeholder", ["", "orch-d"])
def test_inspect_repairs_placeholder_uuid_from_inventory(tmp_path, placeholder):
    api = API()
    api.add("A", "orch-d", "booting")
    marker = record(tmp_path) / "instance_uuid"
    marker.write_text(placeholder)
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    assert ad.inspect("d")[0].backend_ref == marker.read_text() == "A"
    api.instances.clear()
    api.add("B", "orch-d")
    assert not ad.release("d").clean and not api.events


def test_inspect_cannot_bind_by_name_from_incomplete_inventory(tmp_path):
    api = API()
    api.add("A", "orch-d", "booting")
    api.add("B", "", "running")
    slot = record(tmp_path)
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    assert not ad.inspect("d") and not (slot / "instance_uuid").exists()
    assert not ad.release("d").clean and not api.events


@pytest.mark.parametrize("inspect_first", [True, False])
def test_ignored_nameless_pin_cannot_block_ephemeral_recovery(tmp_path, inspect_first):
    api = API()
    api.overrides["create"] = TimeoutError()
    ad = AutoDLAdapter(root=tmp_path, api_client=api, ignore_instance_uuids=["pin"])
    with pytest.raises(PendingVerify):
        ensure(ad)
    api.instances["pin"] = {"instance_uuid": "pin", "status": "running"}
    api.add("A", "orch-d")
    if inspect_first:
        assert [r.backend_ref for r in ad.inspect()] == ["A"]
    assert ad.release("d").clean
    assert list(api.instances) == ["pin"] and api.instances["pin"]["status"] == "running"
    assert api.events == ["create", "power_off", "release"]


@pytest.mark.parametrize("resuming", [False, True])
def test_image_source_must_match_database_after_local_identity_loss(
    tmp_path, http_root, monkeypatch, resuming
):
    cloud, master = setup_cloud(tmp_path, http_root, monkeypatch, "autodl")
    task = master.submit("g", TaskSpec(("train",), save_image_name="checkpoint"))
    record_success(master, task)
    did = task["device_lease"]
    original = master.db.one(DEV, did)
    uid = original["backend_ref"]
    d = master.compute["autodl"].root / did
    for filename in ("instance_uuid", "active", "endpoint"):
        (d / "1" / filename).unlink()
    cloud.api.instances.clear()
    cloud.api.instances["B"] = {"instance_uuid": "B", "name": "orch-" + did, "status": "running"}
    if resuming:
        with master.db.transaction() as c:
            c.execute("UPDATE device_leases SET save_image_started=1 WHERE device_lease_id=?", (did,))
        (d / "saving_image.json").write_text(
            json.dumps(
                {
                    "instance_uuid": "B",
                    "image_uuid": "foreign",
                    "image_name": "checkpoint",
                    "deadline": master.clock() + 600,
                    "before_uuids": [],
                }
            )
        )
        cloud.api.images.append({"image_uuid": "foreign", "name": "checkpoint", "status": "finished"})
    master.finish(original, "finished", master.clock())
    assert (d / "1/instance_uuid").read_text() == uid
    assert not master.db.one(DEV, did)["device_released"]
    assert not master.db.rows("SELECT * FROM events WHERE event_type='image_saved'")
    assert not any(
        path.endswith(("/power_off", "/image/save", "/release")) for _, path, _ in cloud.api.calls
    )
    assert cloud.api.instances["B"]["status"] == "running"
    if resuming:
        assert master.db.one(DEV, did)["save_image_pending"]
    else:
        assert master.db.rows("SELECT * FROM events WHERE event_type='image_save_failed'")


@pytest.mark.parametrize("interruption", [OSError, TimeoutError, KeyboardInterrupt])
def test_interrupted_poll_preserves_original_barrier_until_peer_confirms_image(
    tmp_path, http_root, monkeypatch, interruption
):
    cloud, master = setup_cloud(tmp_path, http_root, monkeypatch, "autodl")
    task = master.submit("g", TaskSpec(("train",), save_image_name="checkpoint"))
    record_success(master, task)
    did = task["device_lease"]
    ad = master.compute["autodl"]
    marker = ad.root / did / "saving_image.json"

    def lost_ack(method, path, body, timeout):
        if path.endswith("/image/save"):
            raise TimeoutError
        return cloud.request(method, path, body, timeout)

    monkeypatch.setattr(ad, "_api_client", lost_ack)
    master.finish(master.db.one(DEV, did), "finished", master.clock())
    original = marker.read_bytes()
    peer = cloud.controller()

    def interrupt(_):
        raise interruption

    monkeypatch.setattr(cloud.clock, "sleep", interrupt)
    if interruption is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            peer.release(did)
    else:
        assert not peer.release(did)
    assert marker.read_bytes() == original
    assert peer.db.one(DEV, did)["save_image_pending"] and not ad.release(did).clean
    assert not any(path.endswith("/release") for _, path, _ in cloud.api.calls)

    cloud.api.images.append({"image_uuid": "saved", "name": "checkpoint", "status": "finished"})
    assert cloud.controller().release(did)
    assert not marker.exists() and not cloud.api.instances
    assert master.db.rows("SELECT * FROM events WHERE event_type='image_saved'")
    assert not any(path.endswith("/image/save") for _, path, _ in cloud.api.calls)


@pytest.mark.parametrize("separate_targets", [False, True])
def test_overlapping_same_name_posts_cannot_steal_another_leases_image(
    tmp_path, monkeypatch, separate_targets
):
    api = API()
    api.add("A", "orch-a", "shutdown")
    api.add("B", "orch-b", "shutdown")
    posting, unblock, competing = Event(), Event(), Event()

    def first_api(method, path, body, timeout):
        if path.endswith("/image/save"):
            posting.set()
            assert unblock.wait(5)
            raise TimeoutError("request never reached provider")
        return api(method, path, body, timeout)

    def second_api(method, path, body, timeout):
        if path.endswith("/list") and not path.endswith("/image/private/list"):
            competing.set()
        if path.endswith(("/image/private/list", "/image/save")):
            assert unblock.is_set()
        return api(method, path, body, timeout)

    def controllers():
        if separate_targets:
            adapters = targets(
                tmp_path,
                {
                    "compute": {
                        "first": {"type": "autodl", "api_client": first_api},
                        "second": {"type": "autodl", "api_client": second_api},
                    }
                },
            )
            return adapters["first"], adapters["second"]
        return AutoDLAdapter(root=tmp_path, api_client=first_api), AutoDLAdapter(
            root=tmp_path, api_client=second_api
        )

    a, b = controllers()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(a.save_image, "a", " env ", "A")
        try:
            assert posting.wait(5)
            with pytest.raises(TimeoutError), slot_lock(b._image_name_lock("env"), timeout=0):
                pytest.fail("the POST must own the shared name lock")
            second = pool.submit(b.save_image, "b", "env", "B")
            assert competing.wait(5)
            assert not second.done()
        finally:
            unblock.set()
        with pytest.raises(TimeoutError, match="never reached"):
            first.result()
        other_uid = second.result()
    assert b.release("b").clean
    assert [i["image_uuid"] for i in api.images] == [other_uid]
    recovered, _ = controllers()

    def pause(_):
        assert not recovered.release("a", "A").clean
        raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", pause)
    with pytest.raises(KeyboardInterrupt):
        recovered.resume_image_save("a", "env", backend_ref="A")
    assert recovered.image_save_pending("a") and "A" in api.instances
    assert api.events == ["image/save", "release"]
    api.images.append({"image_uuid": "own", "name": "env", "status": "finished"})
    assert recovered.resume_image_save("a", "env", backend_ref="A") == "own"
    assert recovered.release("a").clean


def test_confirmed_failed_save_clears_marker(tmp_path):
    api = API()
    api.add("A", "orch-d", "shutdown")
    api.overrides["image/save"] = TimeoutError()
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    with pytest.raises(TimeoutError):
        ad.save_image("d", "env", backend_ref="A")
    api.images.append({"image_uuid": "failed", "name": "env", "status": "failed"})
    with pytest.raises(OrchError, match="save_image failed"):
        ad.resume_image_save("d", "env", backend_ref="A")
    assert not ad.image_save_pending("d") and ad.release("d").clean
