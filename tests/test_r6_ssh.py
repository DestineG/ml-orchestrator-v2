"""Offline crashes and ownership transfers during SSH and reverse tunnel startup."""

import json
import subprocess
import threading
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_unified_ssh_lifecycle import Host, adapter, launch

from ml_orch_v2.adapters import compute_ssh, remote
from ml_orch_v2.adapters._process import ControlNotStarted
from ml_orch_v2.adapters._transport import ReverseTunnelManager
from ml_orch_v2.adapters.remote import RemoteConfig
from ml_orch_v2.types import BootstrapFailed

STOP_ONLY = {"billing_unit": "CU", "stop_command": ("stop",), "startup_timeout_s": 0}


@pytest.mark.parametrize("owner", [None, "next:1:t"])
def test_dispatched_bootstrap_survives_crash_and_owner_loss(tmp_path: Path, owner: str | None) -> None:
    slot = tmp_path / "d/1"
    dispatch = slot / "bootstrap_dispatched"

    def crash(argv: list[str], *, input: str, timeout: float) -> None:
        assert "start_new_session=True" in input and dispatch.exists()
        raise SystemExit

    with pytest.raises(SystemExit):
        launch(adapter(tmp_path, crash, **STOP_ONLY))
    assert dispatch.exists() and not (slot / "uncertain").exists()
    host = Host()
    peer = adapter(tmp_path, host, **STOP_ONLY)
    assert peer.inspect("d")[0].state == "unknown"
    if owner is None:
        (tmp_path / "owner").unlink()
    else:
        (tmp_path / "owner").write_text(owner)
    assert peer.inspect("d")[0].state == "unknown"
    (slot / "pending").write_text("0")
    (seen,) = peer.inspect()
    assert seen.state == "unknown" and not seen.agent_alive
    result = peer.release("d")
    assert not result.clean and "owner" in result.warning
    assert not (slot.parent / "released").exists() and not host.calls


@pytest.mark.parametrize("failure", ["preflight", "marker", "spawn", "control"])
def test_definite_nonexecution_leaves_no_dispatch_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    def write(path: Path, value: str) -> None:
        if path.name == "bootstrap_dispatched":
            raise OSError("failed to persist dispatch")
        remote.write_marker(path, value)

    runner = Mock(side_effect=FileNotFoundError)
    ssh = adapter(tmp_path, runner, **STOP_ONLY)
    if failure == "marker":
        monkeypatch.setattr(compute_ssh, "write_marker", write)
    if failure == "control":
        monkeypatch.setattr(remote.DetachedLease, "start", Mock(side_effect=ControlNotStarted))
    bind = Mock(side_effect=RuntimeError) if failure == "preflight" else None
    with pytest.raises(ControlNotStarted if failure == "control" else BootstrapFailed):
        launch(ssh, bind_access=bind)
    slot = tmp_path / "d/1"
    assert not (slot / "bootstrap_dispatched").exists()
    (tmp_path / "owner").unlink()
    (slot / "pending").write_text("0")
    assert not ssh.inspect() and ssh.release("d").clean
    assert runner.call_count == int(failure == "spawn")


@pytest.mark.parametrize("lost_ack", [False, True])
def test_confirmed_bootstrap_clears_dispatch(tmp_path: Path, lost_ack: bool) -> None:
    host = Host()
    ssh = adapter(tmp_path, host, **STOP_ONLY)
    dispatch = tmp_path / "d/1/bootstrap_dispatched"
    if lost_ack:
        host.fail.add("launch")
        with pytest.raises(TimeoutError):
            launch(ssh)
        assert dispatch.exists()
        assert ssh.inspect("d")[0].state == "running"
    else:
        launch(ssh)
    assert (tmp_path / "d/1/active").exists() and not dispatch.exists()


@pytest.mark.parametrize("delivered", [False, True])
@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_interrupted_result_wait_retains_launch_until_late_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delivered: bool, error: type[BaseException]
) -> None:
    entered, unblock = threading.Event(), threading.Event()
    reaping, finish = threading.Event(), threading.Event()
    workers: list[threading.Thread] = []
    proc = Mock(pid=55, stdout=None, stderr=None)
    proc.poll.return_value = None
    wait = Future.exception
    start = threading.Thread.start

    def start_once(worker: threading.Thread) -> None:
        if workers:
            raise RuntimeError("cannot start a replacement worker")
        start(worker)

    def spawn(argv: list[str]) -> subprocess.Popen[bytes]:
        workers.append(threading.current_thread())
        entered.set()
        assert unblock.wait(6)
        return proc

    def interrupt(
        result: Future[subprocess.Popen[bytes]], timeout: float | None = None
    ) -> BaseException | None:
        if timeout is None:
            return wait(result)
        assert entered.wait(2)
        if delivered:
            unblock.set()
            # The launch has returned, but its worker still owns the handle
            # until the caller acknowledges receipt.
            assert wait(result, 2) is None and result.result() is proc
        raise error

    def terminate() -> None:
        workers.append(threading.current_thread())
        reaping.set()
        finish.wait(6)

    proc.terminate.side_effect = terminate
    signal = Mock()
    manager = ReverseTunnelManager(
        RemoteConfig(), lambda *_: ["ssh"], launcher=spawn, process_birth=Mock(), terminate_pid=signal
    )
    peer = ReverseTunnelManager(RemoteConfig(), lambda *_: ["ssh"], terminate_pid=signal)
    pending = tmp_path / "tunnel_pending.json"
    try:
        with monkeypatch.context() as patch, pytest.raises(error):
            patch.setattr(threading.Thread, "start", start_once)
            patch.setattr(Future, "exception", interrupt)
            manager.ensure(tmp_path, "lab", 22, (7100,))
        assert pending.exists()
        unblock.set()
        assert reaping.wait(2)
        assert json.loads(pending.read_text())["pid"] == proc.pid
        with pytest.raises(TimeoutError, match="pending"):
            peer.stop_locked(tmp_path)
    finally:
        unblock.set()
        finish.set()
        for worker in workers:
            worker.join(2)
    proc.terminate.assert_called_once()
    proc.wait.assert_called_once()
    assert workers[0] is workers[1] and not workers[0].is_alive()
    assert not pending.exists() and not (tmp_path / "tunnel.json").exists()
    peer.stop_locked(tmp_path)
    signal.assert_not_called()


@pytest.mark.parametrize("outcome", ["reaped", "survivor", "unverified"])
def test_late_birth_failure_reaps_owned_handle(tmp_path: Path, outcome: str) -> None:
    unblock = threading.Event()
    workers: list[threading.Thread] = []
    reapers: list[threading.Thread] = []
    proc = Mock(pid=55, stdout=None, stderr=None)
    proc.poll.return_value = None
    proc.terminate.side_effect = lambda: reapers.append(threading.current_thread())
    if outcome != "reaped":
        proc.wait.side_effect = subprocess.TimeoutExpired("ssh", 1)

    def birth(pid: int) -> int:
        if workers and outcome == "survivor":
            return 80
        if not workers:
            workers.append(threading.current_thread())
            assert unblock.wait(6)
        raise OSError("birth unavailable")

    signal = Mock()
    manager = ReverseTunnelManager(
        RemoteConfig(),
        lambda *_: ["ssh"],
        launcher=lambda _: proc,
        process_birth=birth,
        terminate_pid=signal,
    )
    pending = tmp_path / "tunnel_pending.json"
    try:
        with pytest.raises(TimeoutError, match="timed out"):
            manager.ensure(tmp_path, "lab", 22, (7100,))
        assert json.loads(pending.read_text())["pid"] == proc.pid
        proc.terminate.assert_not_called()
    finally:
        unblock.set()
        for worker in workers:
            worker.join(2)
    assert len(workers) == 1 and reapers == workers and not workers[0].is_alive()
    signal.assert_not_called()
    assert not (tmp_path / "tunnel.json").exists()
    if outcome == "reaped":
        assert not pending.exists()
        return
    proc.kill.assert_called_once()
    record = json.loads(pending.read_text())
    assert record["pid"] == proc.pid
    lookup = Mock(return_value=80)
    peer = ReverseTunnelManager(
        RemoteConfig(), lambda *_: ["ssh"], process_birth=lookup, terminate_pid=signal
    )
    if outcome == "unverified":
        assert "birth" not in record
        with pytest.raises(OSError, match="unconfirmed"):
            peer.stop_locked(tmp_path)
        signal.assert_not_called()
        assert pending.exists()
    else:
        assert record["birth"] == 80
        lookup.side_effect = [80, None]
        peer.stop_locked(tmp_path)
        signal.assert_called_once_with(proc.pid, 80)
        assert not pending.exists()
