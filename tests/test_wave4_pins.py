"""Offline regressions for pinned AutoDL ownership and installed-image evidence."""

import json
import time
from pathlib import Path

import pytest
from test_autodl_ownership import API, PIN, ensure, runner

from ml_orch_v2.adapters import compute_autodl
from ml_orch_v2.adapters.compute_autodl import DEFAULT_IMAGE_UUID, SHAPES, AutoDLAdapter
from ml_orch_v2.types import BootstrapFailed, CapacityUnavailable, OrchError


def no_ssh(*args, **kwargs):
    pytest.fail("unadopted or incompatible instance must never receive an SSH command")


@pytest.mark.parametrize("cpu", [{"payload": "cpu"}, {"gpu_amount": 0}])
@pytest.mark.parametrize("backend_ref", [None, PIN])
def test_crash_after_owner_write_leaves_external_cpu_running(tmp_path, monkeypatch, cpu, backend_ref):
    api = API()
    api.add(PIN, "manual")
    api.instances[PIN].update(cpu)
    owner = tmp_path / "owner"
    write_marker = compute_autodl.write_marker

    def crash_after_reservation(path, value):
        write_marker(path, value)
        if path == owner:
            raise SystemExit

    ad = AutoDLAdapter(root=tmp_path, pinned_instance_uuid=PIN, api_client=api, runner=no_ssh)
    with monkeypatch.context() as patch:
        patch.setattr(compute_autodl, "write_marker", crash_after_reservation)
        with pytest.raises(SystemExit):
            ensure(ad)
    slot = tmp_path / "d" / "1"
    assert owner.read_text() == "d:1:t1"
    assert not any((slot / m).exists() for m in ("external_boot", "instance_uuid", "powering_on"))
    (slot / "pending").write_text("0")

    recovered = AutoDLAdapter(root=tmp_path, pinned_instance_uuid=PIN, api_client=api, runner=no_ssh)
    assert recovered._probe_uuid(PIN, "d").no_gpu
    assert recovered.inspect("d") == []
    with pytest.raises(OrchError, match="not yet adopted"):
        recovered.power_off_for_image("d", PIN)
    result = recovered.release("d", backend_ref)
    assert result.clean and result.never_created
    assert not owner.exists() and not (slot / "pending").exists()
    assert (slot.parent / "released").exists()
    assert not api.events and api.instances[PIN]["status"] == "running"


@pytest.mark.parametrize(
    "initial,failed_shutdown", [("shutdown", False), ("shutdown", True), ("booting", False)]
)
def test_running_snapshot_reveals_legacy_blackwell_image_before_ssh(
    tmp_path, monkeypatch, initial, failed_shutdown
):
    api = API()
    api.add(PIN, "manual", initial)
    external = initial == "booting"
    if failed_shutdown:
        api.overrides["power_off"] = TimeoutError()

    def transport(method, path, body, timeout):
        result = api(method, path, body, timeout)
        if path.endswith("/power_on") or (
            external and api.instances[PIN]["status"] == "booting" and "/snapshot?" in path
        ):
            api.instances[PIN].update(status="running", image_uuid=DEFAULT_IMAGE_UUID)
            del api.instances[PIN]["ssh_port"]
        return result

    monkeypatch.setattr(time, "sleep", lambda _: pytest.fail("must reject before waiting for SSH"))
    ad = AutoDLAdapter(
        root=tmp_path,
        pinned_instance_uuid=PIN,
        api_client=transport,
        runner=no_ssh,
        shapes={"Pro6000": SHAPES["Pro6000"]},
        image_uuid="configured-modern",
        cuda_v_from=128,
    )
    with pytest.raises(BootstrapFailed if failed_shutdown else OrchError, match="Blackwell"):
        ensure(ad)
    slot = tmp_path / "d" / "1"
    assert not (slot / "endpoint").exists() and not (slot / "active").exists()
    assert api.events == ([] if external else ["power_on", "power_off"])
    assert (tmp_path / "owner").exists() is failed_shutdown
    assert (slot / "powering_on").exists() is failed_shutdown
    api.overrides.clear()
    result = ad.release("d")
    assert result.clean and result.never_created is external
    assert api.instances[PIN]["status"] == ("running" if external else "shutdown")


@pytest.mark.parametrize("reported", ["stopped", "running", "neither"])
def test_pinned_endpoint_records_only_observed_image(tmp_path: Path, reported: str) -> None:
    api = API()
    api.add(PIN, "manual", "shutdown")
    if reported == "stopped":
        api.instances[PIN]["image_uuid"] = "actual"

    def transport(method, path, body, timeout):
        result = api(method, path, body, timeout)
        if path.endswith("/power_on"):
            api.instances[PIN]["image_uuid"] = "actual" if reported == "running" else ""
        return result

    ad = AutoDLAdapter(
        root=tmp_path,
        pinned_instance_uuid=PIN,
        api_client=transport,
        runner=runner,
        image_uuid="configured",
        image_profiles={"installed": {"image_uuid": "actual", "python": "/env/python"}},
    )
    ensure(ad)
    endpoint = json.loads((tmp_path / "d" / "1" / "endpoint").read_text())
    if reported == "neither":
        assert endpoint["image_uuid"] == ""
        with pytest.raises(CapacityUnavailable, match="image_uuid unknown"):
            ensure(ad, gen=2)
    else:
        assert endpoint["image_uuid"] == "actual" and endpoint["python"] == "/env/python"
    assert ad.release("d", PIN).clean
