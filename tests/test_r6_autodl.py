"""Offline races at the AutoDL connection and paid POST boundaries."""

import http.client
import time
from io import BufferedReader, BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest

from ml_orch_v2.adapters import compute_autodl, remote
from ml_orch_v2.adapters.compute_autodl import AutoDLAdapter
from ml_orch_v2.types import CapacityUnavailable, EnsureSpec, Json, Offer, PendingVerify, TaskSpec

SPEC = EnsureSpec(Offer("autodl", "4090D", 60, 50), TaskSpec(("train",)), "d:1:t")


@pytest.fixture(params=["create", "power_on"])
def adapter(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AutoDLAdapter:
    ad = AutoDLAdapter(
        root=tmp_path,
        pinned_instance_uuid="vm" if request.param == "power_on" else None,
        api_base="http://127.0.0.1",
        runner=Mock(side_effect=AssertionError("unexpected SSH")),
        control_timeout_s=10.0,
    )
    monkeypatch.setattr(ad._client, "token", lambda: "test-token")
    monkeypatch.setattr(ad._client, "instance_snapshot", lambda uid: {"status": "shutdown"})
    return ad


@pytest.fixture
def conn(monkeypatch: pytest.MonkeyPatch) -> Mock:
    connection = Mock(host="127.0.0.1")
    connection.request.side_effect = AssertionError("unexpected paid POST")
    monkeypatch.setattr(http.client, "HTTPConnection", Mock(return_value=connection))
    return connection


@pytest.mark.parametrize("reason", ["release", "cancelled", "create_by", "stop_by", "marker"])
def test_connection_invalidates_paid_post(
    adapter: AutoDLAdapter, conn: Mock, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    slot = adapter.root / "d/1"
    now, cancelled = 1000.0, False
    monkeypatch.setattr(time, "time", lambda: now)
    create_by, stop_by = (1090.0, 1060.0) if reason == "stop_by" else (1060.0, 1090.0)

    def connect() -> None:
        nonlocal now, cancelled
        if reason == "release":
            (slot.parent / "release").touch()
        elif reason == "cancelled":
            cancelled = True
        elif reason in {"create_by", "stop_by"}:
            now = min(create_by, stop_by)

    def write_marker(path: Path, value: str) -> None:
        remote.write_marker(path, value)
        if reason == "marker" and conn.connect.called and path.name in {"pending", "powering_on"}:
            (slot.parent / "release").touch()

    conn.connect.side_effect = connect
    monkeypatch.setattr(compute_autodl, "write_marker", write_marker)
    with remote.transport_guard(lambda: cancelled), pytest.raises(CapacityUnavailable):
        adapter.ensure("d", SPEC, create_by, stop_by)
    conn.connect.assert_called_once()
    conn.request.assert_not_called()
    conn.close.assert_called_once()
    assert (slot / "rejected").exists() and not (adapter.root / "owner").exists()
    for marker in ("starting", "pending", "powering_on", "instance_uuid", "active", "uncertain"):
        assert not (slot / marker).exists()


def test_visibility_restarts_after_slow_token_and_connect(
    adapter: AutoDLAdapter, conn: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    slot = adapter.root / "d/1"
    pin = adapter.pinned_instance_uuid
    marker = slot / ("powering_on" if pin else "pending")
    original = now + adapter.pending_verify_timeout_s
    dispatch = original + 5.0
    expiry = dispatch + adapter.pending_verify_timeout_s
    # stop_by ends admission, not the verification of a POST that just went out.
    stop_by = dispatch + 1.25

    def slow_token() -> str:
        nonlocal now
        assert float(marker.read_text()) == original
        now = original + 1.0
        return "test-token"

    def connect() -> None:
        nonlocal now
        now = dispatch

    def lost_ack(method: str, path: str, body: bytes, headers: dict[str, str]) -> None:
        assert method == "POST" and path.endswith("/power_on" if pin else "/create")
        assert headers["Authorization"] == "test-token" and body
        assert float(marker.read_text()) == expiry
        assert 0 < conn.sock.settimeout.call_args.args[0] <= stop_by - now
        raise TimeoutError("POST response lost")

    monkeypatch.setattr(adapter._client, "token", slow_token)
    conn.connect.side_effect = connect
    conn.request.side_effect = lost_ack
    with pytest.raises(PendingVerify):
        adapter.ensure("d", SPEC, expiry + 100.0, stop_by)
    conn.request.assert_called_once()
    conn.close.assert_called_once()

    def observe(method: str, path: str, body: Json | None, timeout: float) -> Json:
        nonlocal now
        # The second stale reply only reaches the caller at the end of the window.
        if now == expiry - 1:
            now = expiry
        if path.endswith("/balance"):
            return {"code": "Success", "data": {"assets": 100}}
        if pin and "/snapshot?" in path:
            return {"code": "Success", "data": {"status": "shutdown"}}
        if not pin and path.endswith("/list"):
            return {"code": "Success", "data": {"list": []}}
        pytest.fail(f"unexpected provider operation {method} {path}")

    peer = AutoDLAdapter(root=adapter.root, pinned_instance_uuid=pin, api_client=observe)
    for now in (dispatch, expiry - 1):
        result = peer.release("d")
        assert not result.clean and not result.never_created
        assert not (slot.parent / "released").exists()
        assert (adapter.root / "owner").exists() is bool(pin)
    assert now == expiry
    result = peer.release("d")
    assert result.clean and result.never_created is (pin is None)
    assert not (adapter.root / "owner").exists()


def test_https_proxy_dispatch_preserves_headers_and_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sock = Mock()
    payload = b'{"code":"Success","data":"vm"}'
    reply = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(payload) + payload
    sock.makefile.return_value = BufferedReader(BytesIO(reply))
    tunnel = Mock()

    def connect(connection: http.client.HTTPSConnection) -> None:
        assert connection.host == "proxy.test" and connection.port == 3128
        tunnel.assert_called_once_with("provider.test", 443)
        connection.sock = sock

    monkeypatch.setenv("NO_PROXY", "unrelated.test")
    monkeypatch.setenv("https_proxy", "http://proxy.test:3128")
    monkeypatch.setattr(http.client.HTTPSConnection, "connect", connect)
    monkeypatch.setattr(http.client.HTTPSConnection, "set_tunnel", tunnel)
    ad = AutoDLAdapter(root=tmp_path, api_base="https://provider.test", proxy="auto")
    monkeypatch.setattr(ad._client, "token", lambda: "test-token")
    assert ad._client.create_instance({}, timeout=lambda: 5.0) == "vm"
    wire = b"".join(call.args[0] for call in sock.sendall.call_args_list)
    assert wire.startswith(b"POST /api/v1/dev/instance/pro/create HTTP/1.1\r\n")
    assert b"Authorization: test-token\r\n" in wire and wire.endswith(b"\r\n\r\n{}")
    sock.close.assert_called_once()
