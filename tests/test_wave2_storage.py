"""Storage transport budgets, receipt ingestion and snapshot consistency."""

import hashlib
import http.client
import json
import os
import socket
import subprocess
import time
from contextlib import closing
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from ml_orch_v2 import protocols, storage_server
from ml_orch_v2.adapters import storage_gdrive, storage_http
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter, RcloneTransport, RemoteObjectNotFoundError
from ml_orch_v2.adapters.storage_http import HTTPStorageAdapter
from ml_orch_v2.agent.node_agent import request
from ml_orch_v2.master import TASK, LocalMaster
from ml_orch_v2.types import Budget, Grant, Json, ObjectMeta, TaskSpec

HTTP = "https://store.invalid"
DRIVE = "gdrive://team/runs"


@pytest.mark.parametrize("method", ["GET", "HEAD", "PUT", "DELETE"])
@pytest.mark.parametrize("error", [http.client.HTTPException, TimeoutError, ConnectionError])
def test_only_replay_reads_after_ambiguous_failure(
    method: str, error: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    cause = error("connection interrupted")
    send = Mock(side_effect=cause)
    monkeypatch.setattr(storage_http, "request", send)
    monkeypatch.setattr(protocols, "time", Clock())
    store = HTTPStorageAdapter(HTTP)
    with pytest.raises(error) as caught:
        store.call(method, HTTP + "/item")
    assert caught.value is cause
    assert send.call_count == (3 if method in ("GET", "HEAD") else 1)


def test_retry_cause_and_permanent_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(protocols, "time", Clock())
    wrapped = OSError("interrupted")
    wrapped.__cause__ = http.client.IncompleteRead(b"partial")
    fetch = Mock(side_effect=[wrapped, b"ok"])
    assert protocols.retry_api(fetch)() == b"ok"
    fetch = Mock(side_effect=http.client.InvalidURL("invalid"))
    with pytest.raises(http.client.InvalidURL):
        protocols.retry_api(fetch)()
    assert fetch.call_count == 1


class Clock:
    now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        self.now += delay


class SlowBody(BytesIO):
    def __init__(self, clock: Clock, delay: float, body: bytes):
        super().__init__(body)
        self.clock = clock
        self.delay = delay
        self.timeouts: list[float] = []
        sock = SimpleNamespace(settimeout=self.timeouts.append)
        self.fp = SimpleNamespace(raw=SimpleNamespace(_sock=sock))

    def read1(self, size: int | None = -1, /) -> bytes:
        self.clock.sleep(self.delay)
        return super().read1(1)


@pytest.mark.parametrize("drive", [False, True])
def test_trickle_and_retry_share_one_deadline(
    drive: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    monkeypatch.setattr(protocols, "time", clock)
    body = SlowBody(clock, 0.25, b"abcdef")
    send = Mock(side_effect=[http.client.HTTPException("reset"), body])
    store: HTTPStorageAdapter | GDriveAdapter
    if drive:
        store = GDriveAdapter(state_root=tmp_path, transfer_timeout_s=1)
        uri = DRIVE + "/item"
        monkeypatch.setattr(store, "stat", lambda _: ObjectMeta(uri, 6, file_id="id"))
        monkeypatch.setattr(store, "token", lambda _: "test")
        monkeypatch.setattr(storage_gdrive, "request", send)
    else:
        store = HTTPStorageAdapter(HTTP, transfer_timeout_s=1)
        uri = HTTP + "/item"
        monkeypatch.setattr(storage_http, "request", send)
    with pytest.raises(TimeoutError, match="total_timeout_s after 3 bytes"):
        store.download_to(uri, tmp_path / "partial")
    assert [call.args[3] for call in send.call_args_list] == pytest.approx([1, 0.8])
    assert body.timeouts == pytest.approx([0.8, 0.55, 0.30, 0.05])
    assert (tmp_path / "partial").read_bytes() == b"abc"


@pytest.mark.parametrize("payload", [b"", b"x"])
def test_stall_including_final_eof(
    payload: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    monkeypatch.setattr(protocols, "time", clock)
    body = SlowBody(clock, 3, payload)
    with pytest.raises(TimeoutError, match="stalled after 0 bytes"):
        protocols.stream_to(body, tmp_path / "partial", stall_timeout_s=2, total_timeout_s=10)
    assert body.timeouts == [2]


def test_http_response_stall_keeps_available_bytes_and_bounds_socket(tmp_path: Path) -> None:
    target = tmp_path / "partial"
    reader, writer = socket.socketpair()
    with reader, writer:
        reader.settimeout(2)
        writer.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nx")
        with http.client.HTTPResponse(reader) as response:
            response.begin()
            with pytest.raises(TimeoutError):
                protocols.stream_to(response, target, stall_timeout_s=0.1, total_timeout_s=1)
        assert (reader.gettimeout() or 2) <= 0.101
    assert target.read_bytes() == b"x"


def test_truncated_download_retries_from_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(protocols, "time", Clock())
    partial = BytesIO(b"partial")
    monkeypatch.setattr(partial, "length", 12, raising=False)
    send = Mock(side_effect=[partial, BytesIO(b"new")])
    monkeypatch.setattr(storage_http, "request", send)
    target = tmp_path / "object"
    digest = HTTPStorageAdapter(HTTP).download_to(HTTP + "/item", target)
    assert digest == hashlib.sha256(b"new").hexdigest()
    assert target.read_bytes() == b"new"


def test_drive_direct_oauth_and_private_folder_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport = RcloneTransport()
    entry = {
        "client_id": "test",
        "client_secret": "test",
        "token": {"expiry": "2000-01-01T00:00:00Z", "refresh_token": "test"},
    }
    monkeypatch.setattr(transport, "call", lambda *_: json.dumps({"team": entry}).encode())
    send = Mock(
        side_effect=lambda *args, **kwargs: BytesIO(b'{"access_token":"test","expires_in":3600}')
    )
    monkeypatch.setattr(storage_gdrive, "request", send)
    monkeypatch.setattr(storage_gdrive, "drive_find", lambda *a, **kw: "folder")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    drive = GDriveAdapter(transport, state_root=tmp_path / "first", proxy="direct")
    assert drive.folder(DRIVE) == "folder"
    peer = GDriveAdapter(transport, state_root=tmp_path / "second", proxy="direct")
    assert peer.folder(DRIVE) == "folder"
    assert send.call_args.kwargs["proxy_mode"] == "direct"
    assert transport.proxy == "auto"
    lock = storage_gdrive._folder_lock_dir("team")
    assert list((tmp_path / ".ml-orch-v2/drive-locks").glob("*/.lock")) == [lock / ".lock"]
    assert storage_gdrive._folder_lock_dir("other") != lock
    if os.name == "nt":
        monkeypatch.setattr(storage_gdrive.getpass, "getuser", lambda: "another-controller-user")
    else:
        monkeypatch.setattr(storage_gdrive.os, "getuid", lambda: -1)
    assert storage_gdrive._folder_lock_dir("team") != lock


@pytest.mark.parametrize("rc", [3, 4])
def test_missing_remote_is_distinct_from_missing_rclone(
    rc: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = Mock(return_value=subprocess.CompletedProcess(["fake"], rc, b"", b""))
    monkeypatch.setattr(subprocess, "run", run)
    store = GDriveAdapter(state_root=tmp_path)
    assert not store.exists(DRIVE)
    with pytest.raises(RemoteObjectNotFoundError):
        store.stat(DRIVE)
    run.side_effect = FileNotFoundError("missing rclone")
    with pytest.raises(FileNotFoundError, match="missing rclone") as caught:
        store.exists(DRIVE)
    assert not isinstance(caught.value, RemoteObjectNotFoundError)


def _master(tmp_path: Path) -> LocalMaster:
    master = LocalMaster(tmp_path, {"mock": MockCloudCompute(tmp_path / "slots", {"H100": "running"})})
    master.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
    return master


@pytest.mark.parametrize("missing_object", [False, True])
def test_drive_probe_only_concludes_missing_for_remote_absence(
    missing_object: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with closing(_master(tmp_path)) as master:
        task = master.submit("g", TaskSpec(("train",), duration_s=60))
        drive = GDriveAdapter(state_root=tmp_path)
        error = RemoteObjectNotFoundError if missing_object else FileNotFoundError
        monkeypatch.setattr(drive.transport, "call", Mock(side_effect=error))
        monkeypatch.setattr(master.storage, "locate", lambda _: (drive, DRIVE))
        master.reconcile(time.time() + 61)
        state = json.loads(master.db.one(TASK, task["run"])["status_json"])
        assert state["probe_state"] == ("missing" if missing_object else "pending")


@pytest.mark.parametrize("deadline", [False, True])
@pytest.mark.parametrize(
    "phase,started,code,reason",
    [
        ("download", False, None, "DOWNLOAD_FAILED"),
        ("launch", False, None, "LAUNCH_FAILED"),
        ("run", True, None, "RUN_FAILED"),
        (None, True, 7, "EXIT_NONZERO"),
    ],
)
def test_terminal_exit_evidence(
    tmp_path: Path, deadline: bool, phase: str | None, started: bool, code: int | None, reason: str
) -> None:
    with closing(_master(tmp_path)) as master:
        task = master.submit("g", TaskSpec(("train",), duration_s=60))
        _receipt(tmp_path, task, {"trainer_started": started, "failure_phase": phase, "exit_code": code})
        master.reconcile(time.time() + 61 if deadline else None)
        result = master.status(task["run"])
        assert (result["task_result"], result["reason"], result["exit_code"]) == ("failed", reason, code)
        assert (result["trainer_started"], result["failure_phase"]) == (started, phase)


def _receipt(tmp_path: Path, task: Json, fields: Json) -> None:
    tid = task["task_lease"]
    root = tmp_path / "runs" / tid
    root.mkdir(parents=True, exist_ok=True)
    doc = {"fence": f"{task['device_lease']}:1:{tid}", "ts": time.time(), "phase": "ended"}
    (root / "terminal.json").write_text(json.dumps(doc | fields))


@pytest.mark.parametrize(
    "fields",
    [
        {"exit_code": None},
        {"exit_code": 0, "trainer_started": False, "failure_phase": "launch"},
        {"exit_code": None, "trainer_started": True, "failure_phase": "download"},
        {"exit_code": None, "trainer_started": True, "failure_phase": None},
    ],
)
def test_invalid_terminal_never_recovers_as_success(tmp_path: Path, fields: Json) -> None:
    with closing(_master(tmp_path)) as master:
        task = master.submit("g", TaskSpec(("train",), duration_s=60))
        _receipt(tmp_path, task, fields)
        master.reconcile(time.time() + 61)
        result = master.status(task["run"])
        assert result["task_result"] == "lost" and not result["receipt"]


def test_range_get_hashes_and_serves_one_descriptor(
    tmp_path: Path, http_root: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "bucket" / "item"
    path.write_bytes(b"first")
    other = tmp_path / "replacement"
    other.write_bytes(b"later")
    fstat = Mock(wraps=os.fstat)
    monkeypatch.setattr(storage_server, "os", SimpleNamespace(fstat=fstat))
    with path.open("rb") as first, other.open("rb") as second:
        fd = first.fileno()
        # Simulate a replacement without relying on Windows rename semantics.
        with (
            patch.object(Path, "open", side_effect=[first, second]) as opened,
            request("GET", http_root + "/item", "", 2, headers={"Range": "bytes=1-"}) as response,
        ):
            assert response.status == 206 and response.read() == b"irst"
            assert response.getheader("Content-Range") == "bytes 1-4/5"
            assert response.getheader("Content-Length") == "4"
            assert response.getheader("X-Checksum-Sha256") == hashlib.sha256(b"first").hexdigest()
            opened.assert_called_once()
            fstat.assert_called_once_with(fd)
