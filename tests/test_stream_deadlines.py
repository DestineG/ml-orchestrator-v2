"""Loopback trickles that never reach a socket's idle timeout."""

import http.client
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler
from threading import Event

import pytest
from test_detached_storage import endpoint

from ml_orch_v2.adapters.storage_http import HTTPStorageAdapter
from ml_orch_v2.agent import node_agent


@pytest.mark.parametrize("client", ["controller", "agent"])
@pytest.mark.parametrize(
    ("start", "piece"),
    [
        (b"HTTP/1.1 200 OK\r\n", b"X-Trickle: x\r\n"),
        (b"HTTP/1.1 200 OK\r\nX-Unfinished: ", b"x"),
        (b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n", b"x"),
        (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1\r\nx\r\n0\r\n", b"X-Slow: x\r\n"),
    ],
    ids=["headers", "partial-line", "body", "trailers"],
)
def test_entire_response_uses_one_deadline(tmp_path, client, start, piece):
    done = Event()
    requests = []

    class Trickle(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            with suppress(OSError):
                self.wfile.write(start)
                for _ in range(10):
                    if done.wait(0.2):
                        return
                    self.wfile.write(piece)

    with endpoint(Trickle) as base:
        target = tmp_path / "partial"
        url = base + "/object"
        started = time.monotonic()
        try:
            with pytest.raises(TimeoutError):
                if client == "controller":
                    HTTPStorageAdapter(base, transfer_timeout_s=0.5).download_to(url, target)
                else:
                    node_agent.download(
                        {"driver": "http", "transfer_timeout_s": 0.5},
                        {"uri": url, "size_bytes": 10},
                        target,
                        10,
                    )
            assert 0.4 <= time.monotonic() - started < 1.2
            assert requests == ["/object"]
        finally:
            done.set()


def test_expired_connection_cannot_send_a_late_request(monkeypatch):
    resume, closed = Event(), Event()

    def slow_connect(conn):
        assert resume.wait(3)
        conn.connected_late = True

    def close(conn):
        if getattr(conn, "connected_late", False):
            closed.set()

    monkeypatch.setattr(http.client.HTTPConnection, "connect", slow_connect)
    monkeypatch.setattr(http.client.HTTPConnection, "close", close)
    monkeypatch.setattr(http.client.HTTPConnection, "request", lambda *args: pytest.fail("late send"))
    try:
        with (
            pytest.raises(TimeoutError),
            node_agent.request("GET", "http://example.invalid/item", "", 0.2, proxy_mode="direct"),
        ):
            pytest.fail("connection outlived deadline")
    finally:
        resume.set()
    assert closed.wait(2)
