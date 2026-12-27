"""Offline identity, ownership, and release-proof tests using only injected transports."""

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from test_compute_autodl import _FakeAutoDLAPI, _FakeProc

from ml_orch_v2.adapters.compute_autodl import DEFAULT_IMAGE_UUID, AutoDLAdapter
from ml_orch_v2.adapters.registry import targets
from ml_orch_v2.types import CapacityBusy, EnsureSpec, HardwareNeeds, OrchError, PendingVerify, TaskSpec

PRO = "/api/v1/dev/instance/pro/"
PIN = "pro-pinned"


class API(_FakeAutoDLAPI):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[str] = []
        self.overrides: dict[str, Any] = {}

    def add(self, uid: str, name: str, status: str = "running") -> None:
        self.instances[uid] = {
            "instance_uuid": uid,
            "name": name,
            "status": status,
            "proxy_host": "example.test",
            "ssh_port": 2022,
        }

    def __call__(self, method, path, body, timeout):
        action = path.removeprefix(PRO).partition("?")[0]
        if action in ("create", "power_on", "power_off", "release", "image/save"):
            self.events.append(action)
        if action in self.overrides:
            response = self.overrides[action]
            if isinstance(response, BaseException):
                raise response
            return response
        if action == "power_on":
            assert method == "POST" and body == {"instance_uuid": PIN, "payload": "gpu"}
            self.instances[PIN]["status"] = "running"
            return {"code": "Success"}
        return super().__call__(method, path, body, timeout)


def ensure(ad: AutoDLAdapter, did: str = "d", gen: int = 1, *, tunnel: bool = False):
    offer = ad.offers(HardwareNeeds())[0]
    stores = [{"driver": "http", "namespace": "http://127.0.0.1:17777/jobs"}] if tunnel else []
    task = TaskSpec(("train",), duration_s=120)
    spec = EnsureSpec(offer, task, f"{did}:{gen}:t{gen}", {"stores": stores})
    return ad.ensure(did, spec, time.time() + 30, time.time() + 120, did if gen > 1 else None)


def runner(cmd, *, input=None, timeout=None):
    return subprocess.CompletedProcess(cmd, 0, "running", "")


def record(root: Path, uid: str = "") -> Path:
    slot = root / "d" / "1"
    slot.mkdir(parents=True)
    if uid:
        (slot / "instance_uuid").write_text(uid)
    return slot


def test_registry_protects_all_pins_across_targets(tmp_path: Path) -> None:
    api = API()
    api.add(PIN, "orch-d")
    api.add("keep", "orch-second")
    api.add("manual", "manual")
    api.add("ours", "orch-third")
    config = {
        "autodl": {"ignore_instance_uuids": ["keep"], "api_client": api},
        "compute": {"retained": {"type": "autodl", "pinned_instance_uuid": PIN, "api_client": api}},
    }
    adapters = targets(tmp_path, config)
    cold, pinned = adapters["autodl"], adapters["retained"]
    assert isinstance(cold, AutoDLAdapter) and isinstance(pinned, AutoDLAdapter)
    assert pinned.release_mode == "stop" and cold.release_mode == "release"
    assert pinned.inspect() == []
    assert [r.backend_ref for r in cold.inspect()] == ["ours"]
    record(cold.root, PIN)
    assert cold.inspect("d") == []
    assert not cold.release("d", PIN).clean
    with pytest.raises(OrchError):
        cold.save_image("d", "unsafe")
    assert not api.events
    with pytest.raises(ValueError, match="release_mode"):
        AutoDLAdapter(pinned_instance_uuid=PIN, release_mode="release")
    with pytest.raises(ValueError, match="duplicate"):
        targets(tmp_path, {"autodl": {"pinned_instance_uuid": PIN}, "compute": config["compute"]})


def test_pin_power_on_reuse_isolation_and_ssh_cleanup(tmp_path: Path) -> None:
    api = API()
    api.add(PIN, "manual", "shutdown")
    api.instances[PIN]["image_uuid"] = DEFAULT_IMAGE_UUID
    api.add("other", "orch-foreign")
    state = "running"

    def ssh(cmd, *, input=None, timeout=None):
        assert "root@example.test" in cmd and input
        if "shutil.rmtree(slot)" in input:
            assert "'d'" in input and "child_pgid" in input and "/proc/" in input
            assert "birth" in input and "sandbox" in input and "os.killpg" in input
            compile(input, "remote-cleanup", "exec")
            api.events.append("cleanup")
        elif "start_new_session=True" in input:
            api.events.append("bootstrap")
        return subprocess.CompletedProcess(cmd, 0, state, "")

    def tunnel(cmd):
        assert "127.0.0.1:17777:127.0.0.1:17777" in cmd
        api.events.append("tunnel")
        return _FakeProc()

    ad = AutoDLAdapter(
        root=tmp_path,
        pinned_instance_uuid=PIN,
        api_client=api,
        runner=ssh,
        tunnel_launcher=tunnel,
        process_birth=lambda pid: None if "close" in api.events else 42,
        terminate_pid=lambda pid, birth: api.events.append("close"),
    )
    result = ensure(ad, tunnel=True)
    assert result.backend_ref == PIN and result.offer.ownership == "attached"
    assert api.events == ["power_on", "tunnel", "bootstrap"]
    assert ensure(ad).backend_ref == PIN
    assert [(r.device_lease_id, r.backend_ref, r.state) for r in ad.inspect()] == [("d", PIN, "running")]
    assert ad.inspect("foreign") == []
    second = AutoDLAdapter(root=tmp_path, pinned_instance_uuid=PIN, api_client=api, runner=runner)
    with pytest.raises(CapacityBusy):
        ensure(second, "other")
    assert second.release("other").never_created
    assert not second.release("other", PIN).clean
    assert api.instances[PIN]["status"] == "running"
    with pytest.raises(OrchError):
        second.power_off_for_image("other", PIN)
    state = "finished"
    assert ensure(ad, gen=2).backend_ref == PIN
    assert (tmp_path / "owner").read_text() == "d:2:t2"
    assert ad.release("d", PIN).clean
    assert api.events == [
        "power_on",
        "tunnel",
        "bootstrap",
        "bootstrap",
        "close",
        "cleanup",
        "power_off",
    ]
    assert api.instances[PIN]["status"] == "shutdown"
    assert not (tmp_path / "owner").exists() and not ad.inspect()
    assert ensure(second, "next").backend_ref == PIN
    assert ad.release("d", PIN).clean
    assert api.instances[PIN]["status"] == "running"
    assert second.release("next").clean and "release" not in api.events


@pytest.mark.parametrize("code", ["OutOfStock", "NoGPU", "NoGPUAvailable", "NoAvailableGPU"])
def test_pin_capacity_rejection_does_not_hold_owner(tmp_path: Path, code: str) -> None:
    api = API()
    api.add(PIN, "manual", "stopped")
    api.overrides["power_on"] = {"code": code}
    ad = AutoDLAdapter(root=tmp_path, api_client=api, pinned_instance_uuid=PIN, runner=runner)
    with pytest.raises(CapacityBusy):
        ensure(ad)
    assert not (tmp_path / "owner").exists()
    assert ad.release("d").never_created
    assert api.events == ["power_on"]


def test_running_pin_no_gpu_is_busy_without_mutating_it(tmp_path: Path) -> None:
    api = API()
    api.add(PIN, "manual")
    api.instances[PIN]["gpu_amount"] = 0
    ad = AutoDLAdapter(root=tmp_path, api_client=api, pinned_instance_uuid=PIN, runner=runner)
    with pytest.raises(CapacityBusy):
        ensure(ad)
    assert ad.release("d").never_created and not api.events


def test_pin_requires_confirmed_stop_even_when_ssh_breaks(tmp_path: Path) -> None:
    api = API()
    api.add(PIN, "orch-past")

    def ssh(cmd, *, input=None, timeout=None):
        if "shutil.rmtree(slot)" in input:
            raise TimeoutError
        return runner(cmd)

    ad = AutoDLAdapter(root=tmp_path, api_client=api, pinned_instance_uuid=PIN, runner=ssh)
    ensure(ad)
    assert not api.events
    assert not ad.release("d", "another").clean and not api.events
    api.overrides["power_off"] = {"code": "InstanceNotFound"}
    assert not ad.release("d", PIN).clean
    assert (tmp_path / "owner").exists()
    with pytest.raises(CapacityBusy):
        ensure(ad, "other")
    api.overrides.clear()
    proof = ad.release("d", PIN)
    assert proof.clean and proof.warning and "cleanup" in proof.warning
    assert api.events == ["power_off", "power_off"]
    assert not (tmp_path / "owner").exists()


@pytest.mark.parametrize(
    ("known", "instances"),
    [
        ("a", [("b", "orch-d")]),
        ("a", [("a", "personal"), ("b", "orch-d")]),
        ("", [("a", "orch-d"), ("b", "orch-d")]),
    ],
)
def test_ambiguous_or_stale_registry_cannot_mutate_instances(tmp_path, known, instances) -> None:
    api = API()
    for uid, name in instances:
        api.add(uid, name)
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    slot = record(tmp_path, known)
    with pytest.raises(OrchError):
        ad.save_image("d", "unsafe")
    with pytest.raises(OrchError):
        ad.power_off_for_image("d")
    assert not ad.release("d").clean
    assert not (slot.parent / "released").exists()
    assert not api.events


def test_known_uuid_disambiguates_duplicate_managed_names(tmp_path: Path) -> None:
    api = API()
    api.add("b", "orch-d")
    api.add("a", "orch-d")
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    record(tmp_path, "a")
    assert ad._find_instances_for_did("d") == [{"instance_uuid": "a", "status": "running"}]
    assert ad.release("d").clean
    assert set(api.instances) == {"b"}
    assert ad.inspect("d") == []


def test_stale_endpoint_alone_blocks_name_based_adoption(tmp_path: Path) -> None:
    api = API()
    api.add("b", "orch-d")
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    (record(tmp_path) / "endpoint").write_text(json.dumps({"instance_uuid": "a"}))
    assert not ad.release("d").clean
    assert not api.events


@pytest.mark.parametrize("status", ["", "unknown", "unexpected", "429"])
def test_unsafe_status_blocks_mutation(tmp_path: Path, status: str) -> None:
    api = API()
    api.add("a", "orch-d", status)
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    record(tmp_path, "a")
    assert not ad.release("d").clean
    assert not api.events


def test_starting_marker_outlives_visibility_window(tmp_path: Path) -> None:
    api = API()
    second = AutoDLAdapter(root=tmp_path, api_client=api, runner=runner)
    slot = tmp_path / "d" / "1"

    def ssh(cmd, *, input=None, timeout=None):
        assert (slot / "starting").exists()
        (slot / "pending").write_text("0")
        (slot / "uncertain").touch()
        assert second.inspect("d") == []
        assert not (slot / "active").exists()
        return runner(cmd)

    ensure(AutoDLAdapter(root=tmp_path, api_client=api, runner=ssh))
    assert not (slot / "starting").exists()
    assert second.inspect("d")[0].state == "running"
    assert second.release("d").clean


def test_pin_image_conflict_before_power_on(tmp_path: Path) -> None:
    api = API()
    api.add(PIN, "manual", "shutdown")
    api.instances[PIN]["image_uuid"] = "actual"
    ad = AutoDLAdapter(root=tmp_path, api_client=api, pinned_instance_uuid=PIN, runner=runner)
    task = TaskSpec(("train",), duration_s=120, image_uuid="override")
    spec = EnsureSpec(ad.offers(HardwareNeeds())[0], task, "d:1:t")
    with pytest.raises(OrchError, match="image_uuid"):
        ad.ensure("d", spec, time.time() + 30, time.time() + 120)
    assert not api.events and not (tmp_path / "owner").exists()


@pytest.mark.parametrize("save", [True, False])
def test_pinned_image_cleanup_preserves_owner(tmp_path: Path, save: bool) -> None:
    api = API()
    api.add(PIN, "manual")

    def ssh(cmd, *, input=None, timeout=None):
        if "shutil.rmtree(slot)" in input:
            api.events.append("cleanup")
        return runner(cmd)

    ad = AutoDLAdapter(root=tmp_path, api_client=api, pinned_instance_uuid=PIN, runner=ssh)
    ensure(ad)
    if save:
        assert ad.save_image("d", "test-image")
    else:
        ad.power_off_for_image("d", PIN)
    assert api.events == ["cleanup", "power_off"] + (["image/save"] if save else [])
    assert (tmp_path / "owner").exists() and not (tmp_path / "d" / "released").exists()
    assert ad.release("d", PIN).clean and "release" not in api.events
    assert not (tmp_path / "owner").exists()


@pytest.mark.parametrize(
    ("message", "absent"),
    [
        ("InstanceNotFound", True),
        ("实例不存在", True),
        ("实例已释放", True),
        ("已释放", True),
        ("404 endpoint not found", False),
        ("镜像不存在", False),
        ("连接超时", False),
    ],
)
def test_only_instance_specific_errors_prove_absence(tmp_path, message, absent) -> None:
    api = API()
    api.overrides["snapshot"] = OSError(message)
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    slot = record(tmp_path, "a")
    result = ad.release("d")
    assert result.clean is absent
    assert (slot.parent / "released").exists() is absent
    assert not result.never_created and not api.events


@pytest.mark.parametrize("after_release", [False, True])
@pytest.mark.parametrize("reply", [OSError("status unavailable"), {"code": "Success", "data": ""}])
def test_unknown_snapshot_or_status_never_proves_release(tmp_path, reply, after_release) -> None:
    api = API()
    if after_release:
        api.add("a", "orch-d", "shutdown")
    api.overrides.update(snapshot={"code": "Success", "data": {}}, status=reply)
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    record(tmp_path, "a")
    assert not ad.release("d").clean
    assert not (tmp_path / "d" / "released").exists()
    assert api.events == (["release"] if after_release else [])
    api.overrides.clear()
    assert ad.release("d").clean


@pytest.mark.parametrize(
    "data",
    [
        None,
        {},
        {"list": [], "result_total": 1},
        {"list": [], "max_page": 2},
        {"list": [], "max_page": 51},
        {"list": [], "page_index": 2},
        {"list": [{"name": "orch-d"}]},
    ],
)
def test_truncated_inventory_cannot_prove_absence(tmp_path, data) -> None:
    api = API()
    api.overrides["list"] = {"code": "Success", "data": data}
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    record(tmp_path)
    assert not ad.release("d").clean
    assert not (tmp_path / "d" / "released").exists()


@pytest.mark.parametrize("backend_ref", ["a", None])
def test_late_arrival_invalidates_stale_rejection(tmp_path, backend_ref) -> None:
    api = API()
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    rejected = record(tmp_path) / "rejected"
    rejected.touch()
    assert ad.release("d").never_created
    api.add("a", "orch-d")
    assert [r.backend_ref for r in ad.inspect()] == ["a"]
    if backend_ref:
        api.overrides["list"] = {"code": "Success", "data": {"list": []}}
    result = ad.release("d", backend_ref)
    assert result.clean and not result.never_created
    assert not rejected.exists()
    assert api.events == ["power_off", "release"] and not api.instances


def test_pending_create_requires_expiry_and_confirmed_absence(tmp_path: Path) -> None:
    api = API()
    api.overrides["create"] = TimeoutError()
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    with pytest.raises(PendingVerify):
        ensure(ad)
    assert not ad.release("d").clean
    (tmp_path / "d" / "1" / "pending").write_text("0")
    api.overrides["list"] = TimeoutError()
    assert not ad.release("d").clean
    del api.overrides["list"]
    assert ad.release("d").never_created


def test_late_ack_after_other_controller_release_returns_handle_without_start(tmp_path: Path) -> None:
    api = API()
    second = AutoDLAdapter(root=tmp_path, api_client=api)
    d = tmp_path / "d"

    def first_api(method, path, body, timeout):
        if path.endswith("/create"):
            (d / "1" / "pending").write_text("0")
            assert second.release("d").never_created and (d / "released").exists()
        return api(method, path, body, timeout)

    def no_ssh(cmd, *, input=None, timeout=None):
        pytest.fail("late create must skip bootstrap")

    res = ensure(AutoDLAdapter(root=tmp_path, api_client=first_api, runner=no_ssh))
    assert res.backend_ref in api.instances
    assert not (d / "released").exists()
    assert not (d / "1" / "active").exists()
    assert second.inspect("d")[0].backend_ref == res.backend_ref
    assert second.release("d", res.backend_ref).clean
    assert api.events == ["create", "power_off", "release"]


def test_pin_ambiguous_power_on_blocks_handoff_until_confirmed(tmp_path: Path) -> None:
    api = API()
    api.add(PIN, "manual", "shutdown")
    api.overrides["power_on"] = TimeoutError()
    ad = AutoDLAdapter(root=tmp_path, api_client=api, runner=runner, pinned_instance_uuid=PIN)
    with pytest.raises(PendingVerify):
        ensure(ad)
    assert not ad.release("d").clean
    with pytest.raises(CapacityBusy):
        ensure(ad, "other")
    api.instances[PIN]["status"] = "running"
    assert ad.release("d").clean
    assert api.events == ["power_on", "power_off"]
    assert not (tmp_path / "owner").exists()


def test_power_off_for_image_keeps_lease_and_respects_save_marker(tmp_path: Path) -> None:
    api = API()
    api.add("a", "orch-d")
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    d = record(tmp_path, "a").parent
    marker = d / "saving_image.json"
    marker.write_text(json.dumps({"deadline": time.time() + 30}))
    ad.power_off_for_image("d", "a")
    assert marker.exists() and not api.events
    marker.unlink()
    ad.power_off_for_image("d", "a")
    ad.power_off_for_image("d", "a")
    assert api.events == ["power_off"] and "a" in api.instances
    assert not (d / "release").exists() and not (d / "released").exists()
