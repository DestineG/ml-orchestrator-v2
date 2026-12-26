"""Loopback HTTP input progress and controller transfer deadlines."""

import hashlib
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

import pytest

from ml_orch_v2 import protocols
from ml_orch_v2.agent import node_agent

DATA = b"0123456789"
HEADER = b"HTTP/1.1 200 OK\r\nX-Trace: "
BODY = b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n"
TRAILER = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\na\r\n" + DATA + b"\r\n0\r\nX-Trace: "


@contextmanager
def trickle(start: bytes, end: bytes | None, slow: bytes = DATA) -> Iterator[str]:
    """A missing end leaves the response open and silent after the last byte."""
    done = Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            with suppress(OSError):
                self.wfile.write(start)
                for byte in slow:
                    if done.wait(0.15):
                        return
                    self.wfile.write(bytes([byte]))
                if end is None:
                    done.wait(4)
                else:
                    self.wfile.write(end)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, args=(0.02,))
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/object"
        finally:
            done.set()
            server.shutdown()
            worker.join()


@pytest.mark.parametrize(
    ("start", "end"),
    [(HEADER, b"\r\nContent-Length: 10\r\n\r\n" + DATA), (BODY, b""), (TRAILER, b"\r\n\r\n")],
    ids=["headers", "body", "trailers"],
)
def test_agent_resets_idle_timeout_on_each_byte(tmp_path: Path, start: bytes, end: bytes) -> None:
    target = tmp_path / "input"
    with trickle(start, end) as url:
        started = time.monotonic()
        sha, _ = node_agent.download({"driver": "http"}, {"uri": url, "size_bytes": 10}, target, 0.6)
        assert time.monotonic() - started >= 1.4
    assert target.read_bytes() == DATA
    assert sha == hashlib.sha256(DATA).hexdigest()


@pytest.mark.parametrize("start", [HEADER, BODY, TRAILER], ids=["headers", "body", "trailers"])
def test_agent_times_out_after_last_progress(tmp_path: Path, start: bytes) -> None:
    with trickle(start, None, slow=b"012") as url:
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            node_agent.download(
                {"driver": "http", "transfer_timeout_s": 5},
                {"uri": url, "size_bytes": 10},
                tmp_path / "input",
                0.6,
            )
        # Three bytes arrive over 0.45s before the 0.6s silence begins.
        assert 0.95 <= time.monotonic() - started < 1.8


def test_controller_header_trickle_uses_total_timeout(tmp_path: Path) -> None:
    with trickle(HEADER, b"\r\nContent-Length: 10\r\n\r\n" + DATA) as url:
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            protocols.download_stream(
                lambda timeout: node_agent.request("GET", url, "", timeout),
                tmp_path / "artifact",
                timeout=0.5,
            )
        assert 0.4 <= time.monotonic() - started < 1.2


def test_controller_counts_trailer_bytes_as_read_progress(tmp_path: Path) -> None:
    with trickle(TRAILER, b"\r\n\r\n", slow=b"0123") as url, node_agent.request("GET", url, "", 3) as r:
        digest = protocols.stream_to(r, tmp_path / "artifact", stall_timeout_s=0.4, total_timeout_s=2)
    assert digest == hashlib.sha256(DATA).hexdigest()
