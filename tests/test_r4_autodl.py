"""Offline AutoDL races at paid requests and lost bootstrap acknowledgements."""

import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_autodl_ownership import API, PIN

from ml_orch_v2.adapters import compute_autodl, remote
from ml_orch_v2.adapters.autodl_client import Shape
from ml_orch_v2.adapters.compute_autodl import AutoDLAdapter
from ml_orch_v2.types import BootstrapFailed, CapacityUnavailable, EnsureSpec, Json, Offer, TaskSpec

SPEC = EnsureSpec(Offer("autodl", "4090D", 60, 50), TaskSpec(("train",)), "d:1:t")


@pytest.mark.parametrize("stage", ["pinned_snapshot", "pinned_intent", "ephemeral_request"])
@pytest.mark.parametrize("reason", ["cancelled", "release", "create_by", "stop_by"])
def test_ensure_rechecks_before_billable_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, reason: str
) -> None:
    api = API()
    pinned = stage != "ephemeral_request"
    if pinned:
        api.add(PIN, "manual", "shutdown")
    ssh = Mock()
    adapter = AutoDLAdapter(
        root=tmp_path, api_client=api, runner=ssh, pinned_instance_uuid=PIN if pinned else None
    )
    slot = tmp_path / "d" / "1"
    now, cancelled = 1000.0, False
    monkeypatch.setattr(time, "time", lambda: now)
    create_by, stop_by = (1090.0, 1060.0) if reason == "stop_by" else (1060.0, 1090.0)

    def invalidate() -> None:
        nonlocal now, cancelled
        assert (slot / "pending").exists()
        if reason == "cancelled":
            cancelled = True
        elif reason == "release":
            (slot.parent / "release").touch()
        else:
            now = min(create_by, stop_by)

    def snapshot(uid: str) -> Json:
        assert not api.events
        assert uid == PIN and (tmp_path / "owner").read_text() == SPEC.fence
        invalidate()
        return {"status": "shutdown"}

    def write_marker(path: Path, value: str) -> None:
        remote.write_marker(path, value)
        if path.name == "instance_uuid":
            invalidate()

    class DelayedShapes(dict[str, Shape]):
        def __getitem__(self, key: str) -> Shape:
            invalidate()
            return super().__getitem__(key)

    if stage == "pinned_snapshot":
        monkeypatch.setattr(adapter._client, "instance_snapshot", snapshot)
    elif stage == "pinned_intent":
        monkeypatch.setattr(compute_autodl, "write_marker", write_marker)
    else:
        monkeypatch.setattr(adapter, "shapes", DelayedShapes(adapter.shapes))
    with remote.transport_guard(lambda: cancelled), pytest.raises(CapacityUnavailable):
        adapter.ensure("d", SPEC, create_by, stop_by)
    assert not api.events and not (tmp_path / "owner").exists()
    for marker in ("starting", "pending", "powering_on", "instance_uuid", "active", "uncertain"):
        assert not (slot / marker).exists()
    assert adapter.release("d").never_created
    assert not api.events
    ssh.assert_not_called()


@pytest.mark.parametrize(
    "reason", ["stop_by", "create_by", "aborted", "newer", "task", "release", "cancelled"]
)
def test_lost_ack_skips_state_when_lease_invalidated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    now, cancelled = 1000.0, False
    monkeypatch.setattr(time, "time", lambda: now)
    create_by, stop_by = (1090.0, 1060.0) if reason == "stop_by" else (1060.0, 1090.0)
    slot, _ = remote.claim(tmp_path, "d", SPEC, create_by, stop_by)
    adapter = AutoDLAdapter(root=tmp_path, runner=Mock(), api_client=Mock())

    def lost_ack(*args: object, **kwargs: object) -> None:
        nonlocal now, cancelled
        match reason:
            case "create_by" | "stop_by":
                now = min(create_by, stop_by)
            case "aborted":
                (slot / "aborted").touch()
            case "newer":
                (slot.parent / "2").mkdir()
            case "task":
                (slot / "task").write_text("d:1:other")
            case "release":
                (slot.parent / "release").touch()
            case "cancelled":
                cancelled = True
        raise TimeoutError("lost ACK")

    start, state = Mock(side_effect=lost_ack), Mock(return_value="running")
    monkeypatch.setattr(adapter, "start", start)
    monkeypatch.setattr(adapter, "state", state)
    with remote.transport_guard(lambda: cancelled), pytest.raises(BootstrapFailed):
        adapter._bootstrap(slot, SPEC, "vm", "host.invalid", 22, create_by, stop_by)
    start.assert_called_once()
    state.assert_not_called()
    assert (slot / "uncertain").exists() and not (slot / "active").exists()


@pytest.mark.parametrize(("create_by", "stop_by"), [(1090.0, 1060.0), (1060.0, 1090.0)])
def test_lost_ack_state_uses_launch_deadline_and_live_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, create_by: float, stop_by: float
) -> None:
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    slot, _ = remote.claim(tmp_path, "d", SPEC, create_by, stop_by)
    adapter = AutoDLAdapter(root=tmp_path, runner=Mock(), api_client=Mock())
    start, state = Mock(side_effect=TimeoutError), Mock(return_value="running")
    monkeypatch.setattr(adapter, "start", start)
    monkeypatch.setattr(adapter, "state", state)
    adapter._bootstrap(slot, SPEC, "vm", "host.invalid", 22, create_by, stop_by)
    cancelled = start.call_args.kwargs["cancelled"]
    state.assert_called_once_with(slot, deadline=min(create_by, stop_by), cancelled=cancelled)
    assert (slot / "active").read_text() == "vm" and not cancelled()
    (slot / "aborted").touch()
    assert cancelled()
