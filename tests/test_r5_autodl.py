"""Offline races during AutoDL token loading and bootstrap acknowledgement recovery."""

import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from ml_orch_v2.adapters import autodl_client, remote
from ml_orch_v2.adapters.compute_autodl import AutoDLAdapter
from ml_orch_v2.types import (
    BootstrapFailed,
    CapacityUnavailable,
    EnsureSpec,
    Offer,
    PendingVerify,
    TaskSpec,
)

SPEC = EnsureSpec(Offer("autodl", "4090D", 60, 50), TaskSpec(("train",)), "d:1:t")


@pytest.fixture(params=["create", "power_on"])
def paid_adapter(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AutoDLAdapter:
    adapter = AutoDLAdapter(
        root=tmp_path,
        pinned_instance_uuid="vm" if request.param == "power_on" else None,
        runner=Mock(side_effect=AssertionError("unexpected SSH")),
        control_timeout_s=10.0,
    )
    # Skip the read-only GET, so token preparation belongs to the paid POST.
    monkeypatch.setattr(adapter._client, "instance_snapshot", Mock(return_value={"status": "shutdown"}))
    return adapter


@pytest.mark.parametrize(
    "reason", ["cancelled", "release", "released", "aborted", "task", "newer", "create_by", "stop_by"]
)
def test_token_read_invalidates_paid_request(
    paid_adapter: AutoDLAdapter, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    slot = paid_adapter.root / "d/1"
    create_by, stop_by = (1090.0, 1060.0) if reason == "stop_by" else (1060.0, 1090.0)
    now, cancelled = 1000.0, False
    monkeypatch.setattr(time, "time", lambda: now)

    def read_token() -> str:
        nonlocal now, cancelled
        assert (slot / "pending").exists()
        match reason:
            case "create_by" | "stop_by":
                now = min(create_by, stop_by)
            case "cancelled":
                cancelled = True
            case "release" | "released":
                (slot.parent / reason).touch()
            case "aborted":
                (slot / "aborted").touch()
            case "task":
                (slot / "task").write_text("d:1:other")
            case "newer":
                (slot.parent / "2").mkdir()
        return "token"

    post = Mock(side_effect=AssertionError("unexpected paid POST"))
    monkeypatch.setattr(autodl_client, "request", post)
    monkeypatch.setattr(paid_adapter._client, "token", read_token)
    with remote.transport_guard(lambda: cancelled), pytest.raises(CapacityUnavailable):
        paid_adapter.ensure("d", SPEC, create_by, stop_by)
    post.assert_not_called()
    assert (slot / "rejected").exists() and not (paid_adapter.root / "owner").exists()
    for marker in ("starting", "pending", "powering_on", "instance_uuid", "active", "uncertain"):
        assert not (slot / marker).exists()


@pytest.mark.parametrize(("after_read", "timeout"), [(1020.0, 10.0), (1058.75, 1.25)])
def test_paid_request_timeout_after_token_read(
    paid_adapter: AutoDLAdapter, monkeypatch: pytest.MonkeyPatch, after_read: float, timeout: float
) -> None:
    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)

    def read_token() -> str:
        nonlocal now
        now = after_read
        return "token"

    post = Mock(side_effect=TimeoutError("lost POST acknowledgement"))
    monkeypatch.setattr(autodl_client, "request", post)
    monkeypatch.setattr(paid_adapter._client, "token", read_token)
    with pytest.raises(PendingVerify):
        paid_adapter.ensure("d", SPEC, 1060.0, 1090.0)
    post.assert_called_once()
    method, url, _, actual_timeout = post.call_args.args[:4]
    assert method == "POST" and url.endswith(
        "/power_on" if paid_adapter.pinned_instance_uuid else "/create"
    )
    assert actual_timeout == timeout
    assert (paid_adapter.root / "d/1/uncertain").exists()


@pytest.mark.parametrize("observed", ["running", "finished"])
def test_lost_ack_recovery_past_create_by_cannot_activate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, observed: str
) -> None:
    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    create_by, stop_by = 1060.0, 1090.0
    slot, _ = remote.claim(tmp_path, "d", SPEC, create_by, stop_by)
    adapter = AutoDLAdapter(root=tmp_path, runner=Mock(), api_client=Mock())

    def recover(*args: object, **kwargs: object) -> str:
        nonlocal now
        now = 1061.0
        return observed

    monkeypatch.setattr(adapter, "start", Mock(side_effect=TimeoutError("lost ACK")))
    monkeypatch.setattr(adapter, "state", recover)
    with pytest.raises(BootstrapFailed):
        adapter._bootstrap(slot, SPEC, "vm", "host.invalid", 22, create_by, stop_by)
    assert now == 1061.0 and (slot / "uncertain").exists()
    assert (slot / "pending").exists() and not (slot / "active").exists()
