"""Offline AutoDL planning, image selection and warm handoff invariants."""

import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from ml_orch_v2.adapters.compute_autodl import (
    DEFAULT_IMAGE_UUID,
    KNOWN_DATA_CENTERS,
    AutoDLAdapter,
)
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.registry import targets
from ml_orch_v2.master import DEV, LocalMaster, ranked
from ml_orch_v2.types import (
    Budget,
    EnsureSpec,
    Grant,
    HardwareNeeds,
    HealthResult,
    IdempotencyConflict,
    InspectResult,
    Json,
    Offer,
    OrchError,
    TaskSpec,
    WarmDeviceUnavailable,
)


class Backend:
    def __init__(self) -> None:
        self.creates: list[Json] = []
        self.commands: list[list[str]] = []
        self.calls: list[str] = []

    def api(self, method: str, path: str, body: Json | None, timeout: float) -> Json:
        self.calls.append(path)
        if path.endswith("/wallet/balance"):
            return {"code": "Success", "data": {"assets": 50000}}
        if path.endswith("/pro/create"):
            assert body and method == "POST"
            self.creates.append(body)
            return {"code": "Success", "data": "pro-test"}
        if path.endswith("/pro/snapshot?instance_uuid=pro-test"):
            return {
                "code": "Success",
                "data": {"status": "running", "proxy_host": "host.example", "ssh_port": 32001},
            }
        raise AssertionError(f"unexpected API call {method} {path}")

    def run(
        self, argv: list[str], *, input: str | None = None, timeout: float | None
    ) -> subprocess.CompletedProcess[str]:
        self.commands.append(argv)
        return subprocess.CompletedProcess(argv, 0, "finished", "")

    def adapter(self, root: Path, **options: Any) -> AutoDLAdapter:
        return AutoDLAdapter(
            root=root / "slots",
            runner=self.run,
            api_client=self.api,
            network_zones=("local",),
            mounted_volumes=("local",),
            **options,
        )


def master_with_target(root: Path, adapter: AutoDLAdapter) -> LocalMaster:
    master = LocalMaster(root, {"autodl": adapter})
    master.create_grant(Grant("g", ("autodl",), budgets={"CNY": Budget()}))
    return master


def test_speed_tiers_use_the_same_scale_as_colab(tmp_path: Path) -> None:
    ad = Backend().adapter(tmp_path, image_uuid="image-private", cuda_v_from=128)
    needs = HardwareNeeds()
    expected = {
        "H800": 7,
        "Pro6000": 6,
        "5090-32G": 5,
        "4090-48G": 4,
        "4090D": 3,
        "4080S-32G": 3,
        "3090-48G": 2,
    }
    assert {o.hardware: o.speed_rank // 10000 for o in ad.offers(needs)} == expected
    colab = MockCloudCompute(tmp_path / "fake")
    colab.catalog = [Offer("colab", "T4", 12.7, 170)]
    master = LocalMaster(tmp_path, {"colab": colab, "autodl": ad})
    master.create_grant(Grant("g", ("colab", "autodl")))
    ordered = master.plan("g")
    assert [o.hardware for o in ordered[:4]] == list(expected)[:4]
    assert [o.hardware for o in ordered[-2:]] == ["3090-48G", "T4"]
    assert master.plan("g", HardwareNeeds(("T4", "H800")))[0].hardware == "T4"
    assert ranked(Offer("x", "H800", 50, 50, speed_rank=10), needs).speed_rank == 10


@pytest.mark.parametrize("bad", ["beijingDC2", ["bj-B1"], ["unknown"], ["westDC2", 2], None])
def test_registry_validates_data_centers(tmp_path: Path, bad: Any) -> None:
    with pytest.raises(ValueError, match="data_center_list") as exc:
        targets(tmp_path, {"autodl": {"data_center_list": bad}})
    assert all(dc in str(exc.value) for dc in KNOWN_DATA_CENTERS)
    if bad == ["bj-B1"]:
        assert "beijingDC2 for bj-B1" in str(exc.value)
    valid = sorted(KNOWN_DATA_CENTERS)
    adapter = targets(tmp_path, {"autodl": {"data_center_list": valid}})["autodl"]
    assert isinstance(adapter, AutoDLAdapter) and adapter.data_center_list == tuple(valid)


@pytest.mark.parametrize("value", [0, -1, True, 128.0, "128"])
def test_task_requires_integer_cuda(value: Any) -> None:
    with pytest.raises(OrchError, match="cuda_v_from"):
        TaskSpec.parse({"command": ["train"], "cuda_v_from": value})
    with pytest.raises(OrchError, match="cuda_v_from"):
        TaskSpec(("train",), cuda_v_from=value)


@pytest.mark.parametrize("model", ["Pro6000", "5090-32G"])
@pytest.mark.parametrize(
    "image, cuda", [(None, None), (DEFAULT_IMAGE_UUID, 128), ("image-private", 127)]
)
def test_blackwell_rejected_before_reservation(
    tmp_path: Path, model: str, image: str | None, cuda: int | None
) -> None:
    backend = Backend()
    adapter = backend.adapter(tmp_path)
    master = master_with_target(tmp_path, adapter)
    needs = HardwareNeeds((model,))
    task = TaskSpec(("train",), needs=needs, image_uuid=image, cuda_v_from=cuda)
    message = r"Blackwell.*CUDA 12\.8\+.*image_uuid.*cuda_v_from=128"
    with pytest.raises(OrchError, match=message):
        master.plan("g", needs)
    with pytest.raises(OrchError, match=message):
        master.plan("g", task)
    with pytest.raises(OrchError, match=message):
        master.submit("g", task)
    with pytest.raises(OrchError, match=message):
        spec = EnsureSpec(Offer("autodl", model, 100, 50), task, "device:1:t1")
        adapter.ensure("device", spec, time.time() + 30, time.time() + 300)
    assert not master.db.rows("SELECT * FROM device_leases")
    assert not (adapter.root / "device").exists()
    assert not backend.calls
    mixed = replace(task, needs=HardwareNeeds((model, "4090D")))
    assert [o.hardware for o in master.plan("g", mixed)] == ["4090D"]


def test_custom_multigpu_shape_inherits_blackwell_checks_and_rank(tmp_path: Path) -> None:
    backend = Backend()
    ad = backend.adapter(
        tmp_path,
        shapes={"pair": ("5090-p", 2, 180, 100, 7.2)},
        image_uuid="image-private",
    )
    master = master_with_target(tmp_path, ad)
    with pytest.raises(OrchError, match="Blackwell"):
        master.plan("g")
    assert not backend.calls
    task = TaskSpec(("train",), cuda_v_from=128)
    assert master.plan("g", task)[0].speed_rank // 10000 == 5
    master.submit("g", task)
    assert backend.creates[0]["image_uuid"] == "image-private"
    assert backend.creates[0]["cuda_v_from"] == 128
    assert backend.creates[0]["req_gpu_amount"] == 2


def test_profiles_registry_alias_literal_and_minimum(tmp_path: Path) -> None:
    options = {
        "type": "autodl",
        "image_uuid": "modern",
        "image_profiles": {
            "modern": {
                "image_uuid": "image-private",
                "cuda_v_from": 129,
                "python": "/opt/env/python",
                "min_cuda": 128,
            }
        },
    }
    ad = targets(tmp_path, {"compute": {"cloud": options}})["cloud"]
    assert isinstance(ad, AutoDLAdapter)
    profile = ad.resolve_image("Pro6000")
    assert profile.image_uuid == "image-private" and profile.cuda_v_from == 129
    assert profile == ad.resolve_image("Pro6000", TaskSpec(("train",), image_uuid="image-private"))
    with pytest.raises(OrchError, match="min_cuda"):
        ad.resolve_image("4090D", TaskSpec(("train",), cuda_v_from=127))
    with pytest.raises(ValueError, match="image_profiles"):
        targets(tmp_path, {"autodl": {"image_profiles": {"invalid": {"cuda_v_from": 128}}}})


def test_profile_and_task_override_reach_create_and_python(tmp_path: Path) -> None:
    backend = Backend()
    adapter = backend.adapter(
        tmp_path,
        image_profiles={
            "modern": {
                "image_uuid": "image-private",
                "cuda_v_from": 128,
                "python": "/opt/env/python",
                "min_cuda": 128,
            }
        },
        data_center_list=["beijingDC2"],
    )
    master = master_with_target(tmp_path, adapter)
    task = TaskSpec.parse(
        {
            "command": ["train"],
            "needs": {"preferences": ["Pro6000"]},
            "image_uuid": "modern",
            "cuda_v_from": 129,
        }
    )
    assert master.plan("g", task)[0].hardware == "Pro6000"
    run = master.submit("g", task, request_key="req")
    assert backend.creates[0]["cuda_v_from"] == 129
    assert backend.creates[0]["image_uuid"] == "image-private"
    assert backend.creates[0]["data_center_list"] == ["beijingDC2"]
    assert "/opt/env/python" in backend.commands[0]
    assert adapter.remote.python != "/opt/env/python"
    assert master.submit("g", task, request_key="req")["run"] == run["run"]
    with pytest.raises(IdempotencyConflict):
        master.submit("g", replace(task, cuda_v_from=128), request_key="req")
    assert len(backend.creates) == 1


def test_explicit_image_mismatch_preserves_warm_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = Backend()
    adapter = backend.adapter(tmp_path, image_uuid="image-original")
    master = master_with_target(tmp_path, adapter)
    task = TaskSpec(("train",), needs=HardwareNeeds(("4090D",)), keep_warm_s=120)
    did = master.submit("g", task)["device_lease"]
    with master.db.transaction() as c:
        c.execute(
            "UPDATE task_leases SET phase='ended',task_result='succeeded',token_revoked=1 "
            "WHERE device_lease_id=?",
            (did,),
        )
        c.execute(
            "UPDATE device_leases SET keep_warm_until=? WHERE device_lease_id=?",
            (time.time() + 120, did),
        )
    before = master.db.one(DEV, did)
    mismatch = replace(task, image_uuid="image-other")
    with pytest.raises(OrchError, match="image_uuid mismatch"):
        master.submit("g", mismatch, reuse_device=did)
    with pytest.raises(WarmDeviceUnavailable):
        master.plan("g", replace(mismatch, reuse_policy="require"))
    assert master.plan("g", replace(mismatch, reuse_policy="prefer"))
    adapter.image_uuid = "image-changed-after-creation"
    with pytest.raises(OrchError, match="image_uuid mismatch"):
        master.submit("g", task, reuse_device=did)
    offer = Offer(**json.loads(before["spec_actual_json"]))
    with pytest.raises(OrchError, match="image_uuid mismatch"):
        adapter.ensure(
            did, EnsureSpec(offer, mismatch, f"{did}:2:t2"), time.time() + 30, time.time() + 300, did
        )
    assert master.db.one(DEV, did) == before
    assert not (adapter.root / did / "2").exists()
    assert len(master.db.rows("SELECT * FROM task_leases WHERE device_lease_id=?", did)) == 1
    monkeypatch.setattr(
        adapter, "inspect", lambda d: [InspectResult(d, "pro-test", "finished", generation=1)]
    )
    monkeypatch.setattr(adapter, "health_check", lambda *a, **kw: HealthResult(True))
    reused = master.submit("g", replace(task, image_uuid="image-original"), reuse_device=did)
    assert reused["device_lease"] == did and master.db.one(DEV, did)["generation"] == 2
    assert len(backend.creates) == 1
