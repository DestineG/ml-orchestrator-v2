"""Comprehensive offline unit tests for AutoDLAdapter (Container Instance Pro API + SSH tunnel)."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from ml_orch_v2.adapters.compute_autodl import (
    AutoDLAdapter,
    _extract_loopback_ports,
    _parse_ssh_endpoint,
)
from ml_orch_v2.adapters.registry import targets
from ml_orch_v2.types import (
    BalanceBelowFloor,
    CapacityBusy,
    EnsureSpec,
    HardwareNeeds,
    ProviderAuthError,
    TaskSpec,
)


class _FakeAutoDLAPI:
    def __init__(self) -> None:
        self.assets_li = 50000  # 50.00 CNY
        self.instances: dict[str, dict[str, Any]] = {}
        self.images: list[dict[str, Any]] = []
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []
        self.create_error: dict[str, Any] | None = None
        self._seq = 0

    def __call__(
        self, method: str, path: str, body: dict[str, Any] | None, timeout: float
    ) -> dict[str, Any]:
        self.calls.append((method, path, body))
        if path == "/api/v1/dev/wallet/balance":
            return {
                "code": "Success",
                "data": {"assets": self.assets_li, "voucher_balance": 0},
                "msg": "",
            }
        if path == "/api/v1/dev/instance/pro/create":
            if self.create_error is not None:
                err = self.create_error
                self.create_error = None
                return err
            self._seq += 1
            uid = f"pro-test{self._seq:08d}"
            self.instances[uid] = {
                "instance_uuid": uid,
                "name": (body or {}).get("instance_name", ""),
                "status": "running",
                "proxy_host": "connect.west.autodl.com",
                "ssh_port": 31000 + self._seq,
                "image_uuid": (body or {}).get("image_uuid"),
                "req_gpu_amount": (body or {}).get("req_gpu_amount"),
                "gpu_spec_uuid": (body or {}).get("gpu_spec_uuid"),
            }
            return {"code": "Success", "data": uid, "msg": ""}
        if path == "/api/v1/dev/instance/pro/list":
            return {
                "code": "Success",
                "data": {"list": list(self.instances.values()), "page_index": 1, "max_page": 1},
                "msg": "",
            }
        if path == "/api/v1/dev/instance/pro/snapshot":
            uid = str((body or {}).get("instance_uuid") or "")
            inst = self.instances.get(uid)
            if inst is None:
                return {"code": "Success", "data": {"status": "released"}, "msg": ""}
            return {"code": "Success", "data": dict(inst), "msg": ""}
        if path == "/api/v1/dev/instance/pro/power_off":
            uid = str((body or {}).get("instance_uuid") or "")
            if uid in self.instances:
                self.instances[uid]["status"] = "shutdown"
            return {"code": "Success", "data": None, "msg": ""}
        if path == "/api/v1/dev/instance/pro/release":
            uid = str((body or {}).get("instance_uuid") or "")
            inst = self.instances.get(uid)
            if inst and inst["status"] not in ("shutdown", "stopped"):
                return {"code": "InvalidState", "data": None, "msg": "must power_off before release"}
            self.instances.pop(uid, None)
            return {"code": "Success", "data": None, "msg": ""}
        if path == "/api/v1/dev/instance/pro/image/save":
            uid = str((body or {}).get("instance_uuid") or "")
            inst = self.instances.get(uid)
            if not inst or inst["status"] not in ("shutdown", "stopped"):
                return {"code": "InvalidState", "data": None, "msg": "must power_off before save_image"}
            img_uuid = f"image-saved{len(self.images) + 1:04d}"
            self.images.append(
                {"image_uuid": img_uuid, "name": (body or {}).get("image_name"), "status": "finished"}
            )
            return {"code": "Success", "data": {"image_uuid": img_uuid}, "msg": ""}
        if path == "/api/v1/dev/image/private/list":
            return {
                "code": "Success",
                "data": {"list": list(self.images), "page_index": 1, "max_page": 1},
                "msg": "",
            }
        raise AssertionError(f"unexpected endpoint: {method} {path}")


class _FakeProc:
    def __init__(self, pid: int = 999999) -> None:
        self.pid = pid
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode


def test_helpers_loopback_ports_and_ssh_parsing() -> None:
    plan = {
        "stores": [
            {
                "driver": "http",
                "namespace": "http://127.0.0.1:18766/jobs/t1",
                "reads": [{"uri": "http://localhost:18767/in/a.bin"}],
            },
            {"driver": "http", "namespace": "https://public.example.com/jobs/t1", "reads": []},
            {"driver": "gdrive", "namespace": "gdrive://r/jobs/t1", "reads": []},
        ]
    }
    assert _extract_loopback_ports(plan) == (18766, 18767)
    assert _parse_ssh_endpoint({"proxy_host": "c.autodl.com", "ssh_port": 34222}) == (
        "c.autodl.com",
        34222,
    )
    assert _parse_ssh_endpoint({"ssh_command": "ssh -p 25123 root@region-3.autodl.com"}) == (
        "region-3.autodl.com",
        25123,
    )


def test_registry_loads_autodl_target(tmp_path: Path) -> None:
    tok = tmp_path / "tok.txt"
    tok.write_text("secret-token\n", encoding="utf-8")
    loaded = targets(
        tmp_path,
        {
            "compute": {
                "autodl": {
                    "type": "autodl",
                    "token_file": str(tok),
                    "release_mode": "stop",
                    "shapes": {"4090D-x2": ["4090D", 2, 120, 100, 4.4]},
                }
            }
        },
    )
    assert "autodl" in loaded
    ad = loaded["autodl"]
    assert isinstance(ad, AutoDLAdapter)
    assert ad.release_mode == "stop"
    assert ad.shapes["4090D-x2"] == ("4090D", 2, 120.0, 100.0, 4.4)


def test_autodl_balance_offers_and_error_classification(tmp_path: Path) -> None:
    api = _FakeAutoDLAPI()
    ad = AutoDLAdapter(
        root=tmp_path, api_client=api, shapes={"3090-48G": ("v-48g-350w", 1, 60, 50, 1.5)}
    )
    offers = ad.offers(HardwareNeeds())
    assert len(offers) == 1
    assert offers[0].billing_unit == "CNY"
    assert offers[0].account_balance == 50.0

    spec = EnsureSpec(
        offer=offers[0],
        task=TaskSpec(command=("python", "-c", "pass"), duration_s=300),
        fence="d1:1:t1",
        access_plan={"stores": []},
    )
    api.create_error = {"code": "OutOfStock", "data": None, "msg": "所选地区GPU库存不足"}
    with pytest.raises(CapacityBusy):
        ad.ensure("d1", spec, time.time() + 60, time.time() + 300)
    assert ad.release("d1").never_created is True

    api.create_error = {"code": "InsufficientBalance", "data": None, "msg": "账户余额不足"}
    with pytest.raises(BalanceBelowFloor):
        ad.ensure(
            "d2",
            EnsureSpec(offers[0], spec.task, "d2:1:t2", {"stores": []}),
            time.time() + 60,
            time.time() + 300,
        )

    api.create_error = {"code": "AuthorizeFailed", "data": None, "msg": "invalid token"}
    with pytest.raises(ProviderAuthError):
        ad.ensure(
            "d3",
            EnsureSpec(offers[0], spec.task, "d3:1:t3", {"stores": []}),
            time.time() + 60,
            time.time() + 300,
        )


def test_autodl_create_tunnel_multigpu_image_override_and_two_stage_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = _FakeAutoDLAPI()
    tunnel_cmds: list[list[str]] = []
    terminated: list[int] = []
    monkeypatch.setattr(
        "ml_orch_v2.adapters.compute_autodl._terminate_pid", lambda pid: terminated.append(pid)
    )

    def fake_runner(argv, *, input=None, timeout=None):
        return subprocess.CompletedProcess(argv, 0, "STARTED\n", "")

    def fake_tunnel(cmd: list[str]) -> Any:
        tunnel_cmds.append(cmd)
        return _FakeProc(pid=42424)

    ad = AutoDLAdapter(
        root=tmp_path,
        runner=fake_runner,
        api_client=api,
        tunnel_launcher=fake_tunnel,
        shapes={"4090D-x4": ("4090D", 4, 240, 200, 8.8)},
        data_center_list=("westDC3",),
        release_mode="release",
    )
    offer = ad.offers(HardwareNeeds())[0]
    task = TaskSpec(
        command=("python", "-c", "pass"),
        duration_s=300,
        image_uuid="image-custom-999",
    )
    access_plan = {
        "stores": [{"driver": "http", "namespace": "http://127.0.0.1:18766/jobs/t1", "reads": []}]
    }
    res = ad.ensure(
        "d1",
        EnsureSpec(offer, task, "d1:1:t1", access_plan),
        time.time() + 60,
        time.time() + 300,
    )
    assert res.backend_ref.startswith("pro-test")
    # Verify multi-GPU + custom image_uuid + data_center_list passed to create API.
    create_body = next(b for _, p, b in api.calls if p == "/api/v1/dev/instance/pro/create")
    assert create_body is not None
    assert create_body["req_gpu_amount"] == 4
    assert create_body["image_uuid"] == "image-custom-999"
    assert create_body["data_center_list"] == ["westDC3"]
    assert create_body["instance_name"] == "orch-d1"

    # Verify SSH reverse tunnel was launched for loopback port 18766.
    assert len(tunnel_cmds) == 1
    assert "-R" in tunnel_cmds[0]
    assert "127.0.0.1:18766:127.0.0.1:18766" in tunnel_cmds[0]

    # Verify two-stage release: stop tunnel -> power_off -> release -> instance gone.
    rel = ad.release("d1")
    assert rel.clean is True
    assert terminated == [42424]
    assert not api.instances
    paths = [p for _, p, _ in api.calls]
    assert paths.index("/api/v1/dev/instance/pro/power_off") < paths.index(
        "/api/v1/dev/instance/pro/release"
    )


def test_autodl_save_image_sequence_and_non_orch_isolation(tmp_path: Path) -> None:
    api = _FakeAutoDLAPI()
    # Add a manually created non-orch instance on the account: inspect() MUST ignore it.
    api.instances["pro-manual001"] = {
        "instance_uuid": "pro-manual001",
        "name": "my-manual-notebook",
        "status": "running",
    }
    ad = AutoDLAdapter(
        root=tmp_path,
        runner=lambda argv, *, input=None, timeout=None: subprocess.CompletedProcess(
            argv, 0, "STARTED\n", ""
        ),
        api_client=api,
        release_mode="release",
    )
    offer = ad.offers(HardwareNeeds())[0]
    ad.ensure(
        "d9",
        EnsureSpec(offer, TaskSpec(command=("echo", "ok"), duration_s=300), "d9:1:t9", {"stores": []}),
        time.time() + 60,
        time.time() + 300,
    )
    # Inspect never returns pro-manual001.
    inspected = ad.inspect()
    assert all(r.backend_ref != "pro-manual001" for r in inspected)

    # save_image powers off -> saves -> polls until finished -> returns image_uuid.
    img_uuid = ad.save_image("d9", "my-env-v1")
    assert img_uuid == "image-saved0001"
    assert ad.list_private_images()[0]["image_uuid"] == "image-saved0001"

    # Releasing d9 destroys ONLY orch-d9 and leaves pro-manual001 untouched!
    assert ad.release("d9").clean is True
    assert "pro-manual001" in api.instances
    assert len(api.instances) == 1


def test_autodl_stop_release_mode_keeps_instance_stopped(tmp_path: Path) -> None:
    api = _FakeAutoDLAPI()
    ad = AutoDLAdapter(
        root=tmp_path,
        runner=lambda argv, *, input=None, timeout=None: subprocess.CompletedProcess(
            argv, 0, "STARTED\n", ""
        ),
        api_client=api,
        release_mode="stop",
    )
    offer = ad.offers(HardwareNeeds())[0]
    res = ad.ensure(
        "dstop",
        EnsureSpec(
            offer, TaskSpec(command=("echo", "ok"), duration_s=300), "dstop:1:t1", {"stores": []}
        ),
        time.time() + 60,
        time.time() + 300,
    )
    assert ad.release("dstop").clean is True
    # Instance still exists in shutdown state; release endpoint was NOT called.
    assert api.instances[res.backend_ref]["status"] == "shutdown"
    assert "/api/v1/dev/instance/pro/release" not in [p for _, p, _ in api.calls]
