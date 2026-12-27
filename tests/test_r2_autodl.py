"""Offline AutoDL bootstrap checks around storage binding and SSH startup."""

import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from ml_orch_v2.adapters import remote
from ml_orch_v2.adapters.compute_autodl import AutoDLAdapter
from ml_orch_v2.types import BootstrapFailed, EnsureSpec, Json, Offer, TaskSpec

SPEC = EnsureSpec(Offer("autodl", "4090D", 60, 50), TaskSpec(("train",)), "d:1:t")
LOOPBACK = {"stores": [{"driver": "http", "namespace": "http://127.0.0.1:9000/jobs"}]}


@pytest.fixture
def bootstrap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[AutoDLAdapter, Path, Mock]:
    now = time.time()
    slot, _ = remote.claim(tmp_path, "d", SPEC, now + 60, now + 90)
    calls = Mock()
    adapter = AutoDLAdapter(root=tmp_path, runner=calls.runner, api_client=calls.api)
    monkeypatch.setattr(adapter, "_ensure_tunnel", calls.tunnel)
    monkeypatch.setattr(adapter, "start", calls.start)
    monkeypatch.setattr(adapter, "state", calls.state)
    return adapter, slot, calls


@pytest.mark.parametrize("reason", ["aborted", "task", "missing", "newer", "release", "released"])
def test_no_tunnel_still_checks_lease(bootstrap: tuple[AutoDLAdapter, Path, Mock], reason: str) -> None:
    adapter, slot, calls = bootstrap
    if reason == "task":
        (slot / "task").write_text("d:1:other")
    elif reason == "missing":
        (slot / "task").unlink()
    elif reason == "newer":
        (slot.parent / "2").mkdir()
    elif reason == "aborted":
        (slot / "aborted").touch()
    else:
        (slot.parent / reason).touch()
    now = time.time()
    with pytest.raises(BootstrapFailed):
        adapter._bootstrap(slot, SPEC, "vm", "host.invalid", 22, now + 60, now + 90)
    assert not calls.mock_calls
    assert (slot / "uncertain").exists() and not (slot / "active").exists()


@pytest.mark.parametrize("reason", ["create_by", "stop_by", "cancelled"])
def test_closed_lease_does_not_bind_storage(
    bootstrap: tuple[AutoDLAdapter, Path, Mock], reason: str
) -> None:
    adapter, slot, calls = bootstrap
    spec = replace(SPEC, bind_access=calls.bind)
    now = time.time()
    create_by = now if reason == "create_by" else now + 60
    stop_by = now if reason == "stop_by" else now + 90
    with remote.transport_guard(lambda: reason == "cancelled"), pytest.raises(BootstrapFailed):
        adapter._bootstrap(slot, spec, "vm", "host.invalid", 22, create_by, stop_by)
    assert not calls.mock_calls
    assert not (slot / "active").exists()


@pytest.mark.parametrize("stage", ["bind", "bind_no_tunnel", "tunnel"])
def test_recheck_after_each_preparation_step(
    bootstrap: tuple[AutoDLAdapter, Path, Mock], stage: str
) -> None:
    adapter, slot, calls = bootstrap

    def bind() -> Json:
        if stage != "tunnel":
            (slot / "aborted").touch()
        return {} if stage == "bind_no_tunnel" else LOOPBACK

    calls.tunnel.side_effect = lambda *args, **kwargs: (slot.parent / "2").mkdir()
    spec = replace(SPEC, bind_access=bind)
    now = time.time()
    with pytest.raises(BootstrapFailed):
        adapter._bootstrap(slot, spec, "vm", "host.invalid", 22, now + 60, now + 90)
    assert calls.tunnel.call_count == int(stage == "tunnel")
    calls.start.assert_not_called()
    calls.state.assert_not_called()
    assert not (slot / "active").exists()


def test_superseded_during_bootstrap_does_not_activate(
    bootstrap: tuple[AutoDLAdapter, Path, Mock],
) -> None:
    adapter, slot, calls = bootstrap
    calls.start.side_effect = lambda *args, **kwargs: (slot.parent / "2").mkdir()
    now = time.time()
    with pytest.raises(BootstrapFailed):
        adapter._bootstrap(slot, SPEC, "vm", "host.invalid", 22, now + 60, now + 90)
    calls.start.assert_called_once()
    assert not (slot / "active").exists()


@pytest.mark.parametrize("reason", ["invalid_url", "external_url", "bind_error"])
def test_storage_preparation_failure_is_sanitized(
    bootstrap: tuple[AutoDLAdapter, Path, Mock], reason: str
) -> None:
    adapter, slot, calls = bootstrap
    host = "storage.invalid" if reason == "external_url" else "127.0.0.1"
    url = f"https://{host}:65536/path?signature=private-value"
    plan = {"stores": [{"driver": "http", "urls": {"PUT store://output": url}}]}
    bind = Mock(return_value=plan)
    if reason == "bind_error":
        bind.side_effect = RuntimeError("private-value")
    spec = replace(SPEC, bind_access=bind)
    now = time.time()
    with pytest.raises(BootstrapFailed) as error:
        adapter._bootstrap(slot, spec, "vm", "host.invalid", 22, now + 60, now + 90)
    bind.assert_called_once_with()
    assert "private-value" not in str(error.value) and error.value.__cause__ is None
    assert not calls.mock_calls
    assert (slot / "uncertain").exists() and not (slot / "active").exists()
