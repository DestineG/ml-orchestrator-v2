"""Regression tests for P0 fixes: BACKLOG #23, #24, and #25."""

from __future__ import annotations

import io
import ssl
from pathlib import Path
from unittest.mock import patch

import pytest

from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter, RcloneTransport
from ml_orch_v2.adapters.storage_http import HTTPStorageAdapter
from ml_orch_v2.agent import node_agent
from ml_orch_v2.cli import failure
from ml_orch_v2.protocols import stream_to
from ml_orch_v2.types import ObjectMeta


def test_24_no_proxy_and_private_ip_bypass_windows_registry_proxy(monkeypatch) -> None:
    """#24: NO_PROXY, RFC1918 private IPs (without explicit env proxy), and proxy_mode='direct' bypass system proxy."""
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("https_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setattr(node_agent, "getproxies", lambda: {"http": "http://127.0.0.1:7890"})
    monkeypatch.setattr(node_agent, "proxy_bypass", lambda h: False)

    # RFC1918 private IP ignores Windows registry proxy when env proxy is unset.
    assert node_agent._resolve_proxy("http", "172.27.87.34") is None
    assert node_agent._resolve_proxy("http", "10.0.0.5") is None
    assert node_agent._resolve_proxy("http", "192.168.1.20") is None
    # Public host still uses system proxy.
    assert node_agent._resolve_proxy("http", "example.com") == "http://127.0.0.1:7890"

    # Explicit NO_PROXY bypasses even when HTTP_PROXY is explicitly set (including IPv6).
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("NO_PROXY", "172.27.87.34,*.internal.lan,[fe80::1]:8080,2001:db8::1")
    assert node_agent._resolve_proxy("http", "172.27.87.34") is None
    assert node_agent._resolve_proxy("http", "store.internal.lan") is None
    assert node_agent._resolve_proxy("http", "fe80::1") is None
    assert node_agent._resolve_proxy("http", "2001:db8::1") is None
    assert node_agent._resolve_proxy("http", "2001") == "http://127.0.0.1:7890"
    assert node_agent._resolve_proxy("http", "example.com") == "http://127.0.0.1:7890"

    # Explicit proxy_mode='direct' always bypasses even for public host with HTTP_PROXY set.
    assert node_agent._resolve_proxy("http", "example.com", proxy_mode="direct") is None

    # HTTPStorageAdapter validates and propagates proxy='direct'.
    http_store = HTTPStorageAdapter("http://172.27.87.34:18765", proxy="direct")
    assert http_store.proxy == "direct"
    with pytest.raises(ValueError, match="proxy"):
        HTTPStorageAdapter("http://172.27.87.34:18765", proxy="invalid")


def test_25_cli_failure_classifies_ssl_eof_as_retryable_transient_io() -> None:
    """#25: Transient SSLEOFError / ConnectionResetError / TimeoutError are retryable TRANSIENT_IO."""
    for exc in (
        ssl.SSLEOFError("EOF occurred in violation of protocol"),
        ConnectionResetError("reset by peer"),
        TimeoutError("timed out"),
    ):
        env = failure(exc)
        assert env["ok"] is False
        assert env["error"]["code"] == "TRANSIENT_IO"
        assert env["error"]["retryable"] is True

    # Permanent errors remain non-retryable INVALID_REQUEST.
    env_bad = failure(ValueError("bad spec"))
    assert env_bad["error"]["code"] == "INVALID_REQUEST"
    assert env_bad["error"]["retryable"] is False


def test_23_stream_to_and_gdrive_download_enforce_bounded_chunk_timeout(
    tmp_path: Path, monkeypatch
) -> None:
    """#23: GDriveAdapter.download_to caps per-chunk timeout to <=60s and retries once on stall."""
    transport = RcloneTransport()
    gd = GDriveAdapter(transport, storage_id="gd", root="gdrive://lab/root", transfer_timeout_s=300.0)
    monkeypatch.setattr(gd, "stat", lambda uri: ObjectMeta(uri, 1024, "a" * 64, file_id="fid1"))
    monkeypatch.setattr(gd, "token", lambda remote="": "tok")

    seen_timeouts: list[float] = []
    calls = 0

    class DummyResp:
        def __enter__(self):
            return io.BytesIO(b"hello-world")

        def __exit__(self, *args):
            return False

    def fake_request(method, url, token, timeout, body=None, headers=None, *, proxy_mode="auto"):
        nonlocal calls
        calls += 1
        seen_timeouts.append(timeout)
        if calls == 1:
            raise TimeoutError("proxy stalled")
        return DummyResp()

    monkeypatch.setattr("ml_orch_v2.adapters.storage_gdrive.request", fake_request)
    monkeypatch.setattr("ml_orch_v2.adapters.storage_gdrive.time.sleep", lambda _: None)
    dest = tmp_path / "out.bin"
    digest = gd.download_to("gdrive://lab/root/a.bin", dest)
    assert dest.read_bytes() == b"hello-world"
    assert len(digest) == 64
    assert seen_timeouts == [60.0, 60.0]

    # stream_to raises TimeoutError on total_timeout_s exceeded.
    with (
        patch("ml_orch_v2.protocols.time.monotonic", side_effect=[0.0, 5.0]),
        pytest.raises(TimeoutError, match="total_timeout_s"),
    ):
        stream_to(io.BytesIO(b"abc"), tmp_path / "x.bin", total_timeout_s=1.0)
