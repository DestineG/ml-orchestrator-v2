"""Offline AutoDL regressions for identity, late power-on and image recovery."""

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest
from test_autodl_ownership import API, PIN, ensure, record, runner

from ml_orch_v2 import acquisition
from ml_orch_v2.adapters.compute_autodl import DEFAULT_IMAGE_UUID, SHAPES, AutoDLAdapter
from ml_orch_v2.db import SCHEMA
from ml_orch_v2.types import CapacityBusy, OrchError, PendingVerify


@pytest.mark.parametrize("initially_present", [True, False])
def test_recovered_uuid_survives_release_and_namesake(tmp_path: Path, initially_present: bool) -> None:
    api = API()
    if initially_present:
        api.add("A", "orch-d")
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    result = ad.release("d", "A")
    assert result.clean and not result.never_created and not api.instances
    assert (tmp_path / "d" / "1" / "instance_uuid").read_text() == "A"

    api.events.clear()
    api.add("B", "orch-d")
    recovered = AutoDLAdapter(root=tmp_path, api_client=api)
    assert recovered.inspect() == []
    assert not recovered.release("d", "B").clean
    assert not recovered.release("d").clean
    assert not api.events and api.instances["B"]["status"] == "running"


@pytest.mark.parametrize("in_inventory", [True, False])
def test_tombstone_uuid_survives_release_without_database_handle(tmp_path, in_inventory):
    api = API()
    api.add("A", "orch-d", "deleted" if in_inventory else "")
    if not in_inventory:
        api.overrides["snapshot"] = {"code": "Success", "data": {"status": "released"}}
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    assert ad.release("d").clean
    assert (tmp_path / "d" / "1" / "instance_uuid").read_text() == "A"
    api.instances.clear()
    api.overrides.clear()
    api.add("B", "orch-d")
    assert ad.inspect() == []
    assert not ad.release("d").clean and not api.events


@pytest.mark.parametrize("cleanup", [True, False])
@pytest.mark.parametrize("original", ["A", None])
def test_freeze_late_respects_existing_uuid_and_revision(cleanup: bool, original: str | None) -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(SCHEMA)
        conn.execute("""INSERT INTO grants(grant_id,name,budgets_json,allowed_compute_json,
            readonly_roots_json,managed_output_prefix,created_at) VALUES('g','g','{}','[]','[]','out',0)""")
        conn.execute(
            """INSERT INTO device_leases(device_lease_id,grant_id,provider_id,ownership,
            phase,spec_requested_json,create_by,stop_by,created_at,generation,backend_ref,
            release_requested,device_released,cleanup_pending,release_rev)
            VALUES('d','g','autodl','ephemeral','released','{}',0,1,0,1,?,1,?,?,4)""",
            (original, not cleanup, cleanup),
        )
        assert not acquisition.freeze_late(conn, "d", "A", 2, observed_rev=3)
        if original:
            assert not acquisition.freeze_late(conn, "d", "B", 2, observed_rev=4)
            assert conn.execute("SELECT backend_ref,phase FROM device_leases").fetchone() == (
                "A",
                "released",
            )
        assert acquisition.freeze_late(conn, "d", "A", 2, observed_rev=4) == {("d", 1)}
        assert conn.execute("SELECT backend_ref,phase FROM device_leases").fetchone() == (
            "A",
            "releasing",
        )


def test_stale_stopped_snapshot_after_acked_boot_is_not_a_shutdown(tmp_path):
    api = API()
    api.add(PIN, "manual", "shutdown")
    ad = AutoDLAdapter(root=tmp_path, pinned_instance_uuid=PIN, api_client=api, runner=runner)
    ensure(ad)
    api.overrides["snapshot"] = {"code": "Success", "data": {"status": "stopped"}}
    assert not ad.release("d", PIN).clean
    assert (tmp_path / "owner").exists() and ad.inspect("d")[0].state == "unknown"
    api.overrides.clear()
    ad.power_off_for_image("d", PIN)
    assert ad.release("d", PIN).clean and api.events == ["power_on", "power_off"]


@pytest.mark.parametrize("late_running", [True, False])
def test_power_on_visibility_outlives_claim(tmp_path: Path, late_running: bool) -> None:
    api = API()
    api.add(PIN, "manual", "stopped")
    api.overrides["power_on"] = TimeoutError()
    ad = AutoDLAdapter(root=tmp_path, api_client=api, pinned_instance_uuid=PIN, runner=runner)
    with pytest.raises(PendingVerify):
        ensure(ad)
    slot = tmp_path / "d" / "1"
    marker = slot / "powering_on"
    assert float(marker.read_text()) > time.time()
    (slot / "pending").write_text("0")
    assert [(row.backend_ref, row.state) for row in ad.inspect()] == [(PIN, "unknown")]
    assert not ad.release("d", PIN).clean
    assert (tmp_path / "owner").read_text() == "d:1:t1"
    assert ad.inspect("d")[0].backend_ref == PIN
    with pytest.raises(CapacityBusy):
        ensure(ad, "other")
    if late_running:
        api.instances[PIN]["status"] = "booting"
        assert not ad.release("d").clean
        api.instances[PIN]["status"] = "running"
    else:
        marker.write_text("0")
    assert ad.release("d", PIN).clean
    assert api.events == (["power_on", "power_off"] if late_running else ["power_on"])
    assert not marker.exists() and not (tmp_path / "owner").exists()


@pytest.mark.parametrize("external,early", [(True, True), (True, False), (False, False)])
def test_pinned_cpu_boot_only_stops_our_own_power_on(
    tmp_path: Path, external: bool, early: bool
) -> None:
    api = API()
    api.add(PIN, "manual", "booting" if external else "shutdown")
    if early or not external:
        api.instances[PIN]["payload"] = "cpu"

    def transport(method, path, body, timeout):
        result = api(method, path, body, timeout)
        if external and "/snapshot?" in path:
            api.instances[PIN].update(status="running", payload="cpu")
        return result

    ad = AutoDLAdapter(root=tmp_path, api_client=transport, pinned_instance_uuid=PIN, runner=runner)
    with pytest.raises(CapacityBusy, match="no GPU"):
        ensure(ad)
    assert (tmp_path / "owner").exists() is not external
    proof = ad.release("d")
    assert proof.clean and proof.never_created is external
    assert api.events == ([] if external else ["power_on", "power_off"])
    assert api.instances[PIN]["status"] == ("running" if external else "shutdown")
    if early:
        assert sum("/snapshot?" in path for _, path, _ in api.calls) == 1


@pytest.mark.parametrize("outcome", ["timeout", "release", "gpu"])
def test_external_boot_requires_confirmed_adoption(tmp_path, outcome):
    api = API()
    api.add(PIN, "manual", "booting")
    peer = AutoDLAdapter(root=tmp_path, api_client=api, pinned_instance_uuid=PIN, runner=runner)
    probes = 0

    def transport(method, path, body, timeout):
        nonlocal probes
        if "/snapshot?" in path:
            probes += 1
            if probes == 2:
                if outcome == "timeout":
                    raise TimeoutError()
                if outcome == "release":
                    assert peer.release("d").never_created
                api.instances[PIN].update(status="running", gpu_count=1)
        return api(method, path, body, timeout)

    ad = AutoDLAdapter(root=tmp_path, api_client=transport, pinned_instance_uuid=PIN, runner=runner)
    if outcome == "gpu":
        assert ensure(ad).backend_ref == PIN
        assert peer.release("d").clean and api.events == ["power_off"]
    else:
        with pytest.raises(CapacityBusy):
            ensure(ad)
        assert peer.release("d").never_created and not api.events
        assert not (tmp_path / "d" / "1" / "endpoint").exists()
    assert not (tmp_path / "owner").exists()


@pytest.mark.parametrize("name", [None, "", "  "])
def test_ambiguous_create_unnamed_live_row_blocks_absence(tmp_path: Path, name: str | None) -> None:
    api = API()
    api.overrides["create"] = TimeoutError()
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    with pytest.raises(PendingVerify):
        ensure(ad)
    (tmp_path / "d" / "1" / "pending").write_text("0")
    api.instances["A"] = {"instance_uuid": "A", "status": "running"}
    if name is not None:
        api.instances["A"]["name"] = name
    assert not ad.release("d").clean
    assert not (tmp_path / "d" / "released").exists()
    api.instances["A"]["status"] = "deleted"
    assert ad.release("d").never_created
    assert api.events == ["create"]


@pytest.mark.parametrize("inventory", ["mismatch", "omission", "namesake"])
def test_mismatched_name_retains_unknown_observation(tmp_path: Path, inventory: str) -> None:
    api = API()
    if inventory == "namesake":
        api.add("B", "orch-d")
    else:
        api.add("A", "personal")
    if inventory == "omission":
        api.overrides["list"] = {"code": "Success", "data": {"list": []}}
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    (record(tmp_path, "A") / "active").write_text("A")
    assert [(r.backend_ref, r.generation, r.state) for r in ad.inspect()] == [("A", 1, "unknown")]
    assert not ad.release("d").clean and not api.events


@pytest.mark.parametrize("failure", [TimeoutError(), OSError("lost reply"), OSError(503, "server")])
def test_ambiguous_image_save_keeps_disk_and_resumes_once(tmp_path, monkeypatch, failure):
    api = API()
    api.add("A", "orch-d", "shutdown")
    api.images.append({"image_uuid": "old", "name": "env", "status": "finished"})
    api.overrides["image/save"] = failure
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    marker = record(tmp_path, "A").parent / "saving_image.json"
    with pytest.raises(type(failure)):
        ad.save_image("d", "env")
    intent = json.loads(marker.read_text())
    assert intent["ambiguous"] and intent["before_uuids"] == ["old"]
    assert intent["deadline"] > time.time() and ad.image_save_pending("d")
    assert not ad.release("d", "A").clean
    with pytest.raises(OrchError, match="in progress"):
        ad.save_image("d", "env")
    recovered = AutoDLAdapter(root=tmp_path, api_client=api)
    api.overrides["image/private/list"] = TimeoutError()
    waits = []

    def advance(delay):
        waits.append(delay)
        assert len(waits) <= 2 and json.loads(marker.read_text()) == intent
        assert not recovered.release("d").clean
        if len(waits) == 1:
            api.overrides.clear()
            api.images.append({"image_uuid": "new", "name": "env", "status": "creating"})
        else:
            api.images[-1]["status"] = "finished"

    monkeypatch.setattr(time, "sleep", advance)
    assert recovered.resume_image_save("d", "env") == "new"
    assert len(waits) == 2 and not marker.exists()
    assert recovered.release("d").clean and api.events == ["image/save", "release"]


def test_ambiguous_image_save_expires_at_original_deadline(tmp_path: Path) -> None:
    api = API()
    api.add("A", "orch-d", "shutdown")
    api.overrides["image/save"] = TimeoutError()
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    marker = record(tmp_path, "A").parent / "saving_image.json"
    with pytest.raises(TimeoutError):
        ad.save_image("d", "env")
    marker.write_text(json.dumps(json.loads(marker.read_text()) | {"deadline": 0}))
    with pytest.raises(TimeoutError, match="timed out waiting"):
        ad.resume_image_save("d", "env")
    assert not marker.exists() and ad.release("d").clean
    assert api.events == ["image/save", "release"]


@pytest.mark.parametrize("rejection", [{"code": "InvalidParameter"}, OSError(400, "bad request")])
def test_image_save_rejection_clears_barrier(tmp_path, rejection):
    api = API()
    api.add("A", "orch-d", "shutdown")
    api.overrides["image/save"] = rejection
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    marker = record(tmp_path, "A").parent / "saving_image.json"
    with pytest.raises((OrchError, OSError)):
        ad.save_image("d", "env")
    assert not marker.exists() and ad.release("d").clean
    assert api.events == ["image/save", "release"]


@pytest.mark.parametrize("installed", [DEFAULT_IMAGE_UUID, "image-old", "image-current"])
def test_blackwell_checks_and_records_actual_pinned_image(tmp_path: Path, installed: str) -> None:
    api = API()
    api.add(PIN, "manual", "shutdown")
    api.instances[PIN]["image_uuid"] = installed
    ad = AutoDLAdapter(
        root=tmp_path,
        api_client=api,
        runner=runner,
        pinned_instance_uuid=PIN,
        shapes={"Pro6000": SHAPES["Pro6000"]},
        image_uuid="configured-modern",
        cuda_v_from=128,
        image_profiles={
            "old": {"image_uuid": "image-old", "cuda_v_from": 118},
            "current": {"image_uuid": "image-current", "cuda_v_from": 129, "python": "/env/python"},
        },
    )
    if installed != "image-current":
        with pytest.raises(OrchError, match="Blackwell"):
            ensure(ad)
        assert not api.events and not (tmp_path / "owner").exists()
        assert ad.release("d").never_created
    else:
        ensure(ad)
        endpoint = json.loads((tmp_path / "d" / "1" / "endpoint").read_text())
        assert endpoint["image_uuid"] == installed and endpoint["python"] == "/env/python"
        assert api.events == ["power_on"] and ad.release("d").clean
