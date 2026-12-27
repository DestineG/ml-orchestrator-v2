"""Regression tests closing all seven Role R Round 3 counterexamples."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from ml_orch_v2.adapters.compute_autodl import AutoDLAdapter
from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.compute_ssh import SSHAdapter
from ml_orch_v2.adapters.storage_http import HTTPStorageAdapter
from ml_orch_v2.master import LocalMaster
from ml_orch_v2.types import Budget, EnsureSpec, Grant, HardwareNeeds, Offer, TaskSpec


def _spec(did: str, offer: Offer, *, image_uuid: str | None = None) -> EnsureSpec:
    return EnsureSpec(
        f"{did}:1:t1",
        offer,
        TaskSpec(("echo", "ok"), duration_s=120, image_uuid=image_uuid),
        {"stores": []},
    )


def test_p0_1a_release_persists_uuid_on_unknown_status_and_inspect_persists_gone(
    tmp_path: Path,
) -> None:
    # Part 1: direct release sees UUID A with status="unknown", then A disappears and namesake B appears.
    phase = {"step": 0}
    calls: list[tuple[str, str, dict[str, object] | None]] = []

    def api(method: str, path: str, body: dict[str, object] | None, timeout: float) -> dict[str, object]:
        calls.append((method, path, body))
        if path == "/api/v1/dev/wallet/balance":
            return {"code": "Success", "data": {"assets": 100000}}
        if path == "/api/v1/dev/instance/pro/list":
            if phase["step"] == 0:
                rows = [{"instance_uuid": "pro-a", "name": "orch-d1", "status": "weird_state"}]
            else:
                rows = [{"instance_uuid": "pro-b", "name": "orch-d1", "status": "running"}]
            return {"code": "Success", "data": {"list": rows, "result_total": len(rows), "max_page": 1}}
        if path.startswith("/api/v1/dev/instance/pro/snapshot?instance_uuid=pro-a"):
            return {"code": "InstanceNotFound", "msg": "实例不存在"}
        return {"code": "Success", "data": {}}

    ad = AutoDLAdapter(root=tmp_path / "slots", api_client=api)
    (tmp_path / "slots" / "d1" / "1").mkdir(parents=True)
    res1 = ad.release("d1")
    assert not res1.clean
    assert (tmp_path / "slots" / "d1" / "1" / "instance_uuid").read_text().strip() == "pro-a"

    phase["step"] = 1
    res2 = ad.release("d1")
    # Refuses to substitute namesake B when durable UUID is pro-a!
    assert not res2.clean
    assert "conflicting" in (res2.warning or "")
    assert not any(p.endswith(("/power_off", "/release")) for _, p, _ in calls)

    # Part 2: inspect sees already-gone A and persists A so later namesake B cannot be adopted.
    def api_gone(
        method: str, path: str, body: dict[str, object] | None, timeout: float
    ) -> dict[str, object]:
        if path == "/api/v1/dev/wallet/balance":
            return {"code": "Success", "data": {"assets": 100000}}
        if path == "/api/v1/dev/instance/pro/list":
            rows = [{"instance_uuid": "pro-gone-a", "name": "orch-d2", "status": "released"}]
            return {"code": "Success", "data": {"list": rows, "result_total": 1, "max_page": 1}}
        return {"code": "Success", "data": {}}

    ad2 = AutoDLAdapter(root=tmp_path / "slots2", api_client=api_gone)
    ad2.inspect()
    assert (tmp_path / "slots2" / "d2" / "1" / "instance_uuid").read_text().strip() == "pro-gone-a"


def test_p0_2_pinned_shutdown_powering_on_written_before_instance_uuid(tmp_path: Path) -> None:
    calls: list[tuple[str, str, dict[str, object] | None]] = []
    snap_state = {"status": "shutdown", "payload": "gpu"}

    def api(method: str, path: str, body: dict[str, object] | None, timeout: float) -> dict[str, object]:
        calls.append((method, path, body))
        if path == "/api/v1/dev/wallet/balance":
            return {"code": "Success", "data": {"assets": 100000}}
        if path.startswith("/api/v1/dev/instance/pro/snapshot"):
            return {"code": "Success", "data": {"instance_uuid": "pro-pin", **snap_state}}
        if path.startswith("/api/v1/dev/instance/pro/status"):
            return {"code": "Success", "data": snap_state["status"]}
        return {"code": "Success", "data": {}}

    ad = AutoDLAdapter(
        root=tmp_path / "slots",
        api_client=api,
        pinned_instance_uuid="pro-pin",
        release_mode="stop",
    )
    # Simulate crash after writing owner, BEFORE powering_on (and therefore before instance_uuid).
    (tmp_path / "slots" / "d1" / "1").mkdir(parents=True)
    (tmp_path / "slots" / "owner").write_text("d1:1:t1")
    snap_state.update({"status": "running", "payload": "cpu", "gpu_amount": 0})
    res = ad.release("d1")
    assert res.clean and res.never_created
    assert not any(p.endswith("/power_off") for _, p, _ in calls)


def test_p1_1_colab_release_attempts_named_stop_when_pre_stop_sessions_fails(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def runner(
        argv: list[str], *, input: str | None = None, timeout: float | None = None
    ) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        if "sessions" in argv:
            return subprocess.CompletedProcess(argv, 1, "", "network error")
        if "stop" in argv:
            return subprocess.CompletedProcess(argv, 0, "stopped", "")
        return subprocess.CompletedProcess(argv, 0, "10.0 CU", "")

    ad = ColabAdapter(root=tmp_path / "slots", runner=runner)
    slot = tmp_path / "slots" / "d1" / "1"
    slot.mkdir(parents=True)
    (slot / "active").write_text("orch-d1")
    res = ad.release("d1", "orch-d1")
    assert not res.clean
    assert any("stop" in c and "orch-d1" in c for c in calls)


def test_p1_2_colab_release_records_observed_on_new_anonymous_before_stop(tmp_path: Path) -> None:
    state = {"sessions_calls": 0}

    def runner(
        argv: list[str], *, input: str | None = None, timeout: float | None = None
    ) -> subprocess.CompletedProcess[str]:
        if "sessions" in argv:
            state["sessions_calls"] += 1
            if state["sessions_calls"] == 1:
                return subprocess.CompletedProcess(argv, 0, "[?] m-s-old\n[?] m-s-new\n", "")
            return subprocess.CompletedProcess(argv, 0, "[?] m-s-old\n", "")
        if "stop" in argv:
            return subprocess.CompletedProcess(argv, 1, "", "lost ack")
        return subprocess.CompletedProcess(argv, 0, "10.0 CU", "")

    ad = ColabAdapter(root=tmp_path / "slots", runner=runner)
    slot = tmp_path / "slots" / "d1" / "1"
    slot.mkdir(parents=True)
    (slot / "baseline_unknowns").write_text("m-s-old\n")
    (slot / "pending").write_text("0")
    res = ad.release("d1")
    assert res.clean
    assert not res.never_created


def test_p1_5_autodl_unresolved_claim_blocks_second_lease_name_steal(tmp_path: Path) -> None:
    def api(method: str, path: str, body: dict[str, object] | None, timeout: float) -> dict[str, object]:
        if path == "/api/v1/dev/instance/pro/image/private/list":
            return {
                "code": "Success",
                "data": {
                    "list": [{"image_uuid": "image-from-a", "name": "shared-img", "status": "finished"}],
                    "result_total": 1,
                    "max_page": 1,
                },
            }
        return {"code": "Success", "data": {}}

    ad = AutoDLAdapter(root=tmp_path / "slots", api_client=api)
    lock_dir = ad._image_name_lock("shared-img")
    lock_dir.mkdir(parents=True, exist_ok=True)
    # Lease A had an unresolved ambiguous POST whose deadline has already elapsed.
    (lock_dir / "claims.json").write_text(json.dumps({"dA": {"deadline": time.time() - 60}}))
    matched_uid, status = ad._find_saved_image_status("dB", "", "shared-img", set())
    assert matched_uid is None and status is None


def test_p1_6_shared_wallet_filtered_sibling_bounds_cold_offer(tmp_path: Path) -> None:
    def make_runner(cu: str):
        def runner(
            argv: list[str], *, input: str | None = None, timeout: float | None = None
        ) -> subprocess.CompletedProcess[str]:
            if "usage" in argv:
                return subprocess.CompletedProcess(argv, 0, f"Balance: {cu} CU\n", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        return runner

    # Target A (T4) cached 20 CU; Target B (L4) fresh 4 CU on same billing account.
    a = ColabAdapter(
        provider_id="ca",
        root=tmp_path / "s_a",
        runner=make_runner("20.0"),
        shapes={"T4": (12.0, 50.0, 1.0)},
        billing_account_id="acct-1",
    )
    b = ColabAdapter(
        provider_id="cb",
        root=tmp_path / "s_b",
        runner=make_runner("4.0"),
        shapes={"L4": (24.0, 50.0, 2.0)},
        billing_account_id="acct-1",
    )
    m = LocalMaster(
        tmp_path / "state",
        compute={"ca": a, "cb": b},
        storage={"net": HTTPStorageAdapter("http://127.0.0.1:18765")},
    )
    try:
        m.create_grant(
            Grant(
                "g",
                ("ca", "cb"),
                managed_output_prefix="store://net/jobs",
                budgets={"CU": Budget(50.0, min_balance=5.0)},
            )
        )
        # Request ONLY T4: L4 sibling is filtered out, yet its 4 CU wallet balance must bound T4!
        offers = m.plan("g", HardwareNeeds(preferences=("T4",)))
        assert len(offers) == 1
        assert offers[0].hardware == "T4"
        assert offers[0].account_balance == 4.0
    finally:
        m.close()


def test_p1_7_ssh_inspect_skips_mid_probe_cancelled_slot_without_aborting_sibling(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def runner(
        argv: list[str], *, input: str | None = None, timeout: float | None = None
    ) -> subprocess.CompletedProcess[str]:
        assert input is not None
        if "d_abandoned" in input:
            calls.append("d_abandoned")
            # Simulate concurrent release racing mid-probe.
            (tmp_path / "slots" / "d_abandoned" / "release").touch()
            return subprocess.CompletedProcess(argv, 255, "", "cancelled")
        calls.append("d_healthy")
        return subprocess.CompletedProcess(argv, 0, "running\n", "")

    ad = SSHAdapter(
        "lab",
        (0,),
        "L4",
        24.0,
        50.0,
        root=tmp_path / "slots",
        runner=runner,
    )
    abandoned = tmp_path / "slots" / "d_abandoned" / "1"
    abandoned.mkdir(parents=True)
    (abandoned.parent / "policy.json").write_text(ad._policy)
    (abandoned / "active").write_text("d_abandoned")

    healthy = tmp_path / "slots" / "d_healthy" / "1"
    healthy.mkdir(parents=True)
    (healthy.parent / "policy.json").write_text(ad._policy)
    (healthy / "uncertain").touch()
    (ad.root / "owner").write_text("d_healthy:1:t")

    found = ad.inspect()
    assert sorted(calls) == ["d_abandoned", "d_healthy"]
    assert [r.device_lease_id for r in found] == ["d_healthy"]
    assert found[0].state == "running"
    assert (healthy / "active").exists()
