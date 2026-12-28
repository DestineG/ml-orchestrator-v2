"""Offline races at the paid SSH launch, ownership and tunnel boundaries."""

import io
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_unified_ssh_lifecycle import MANAGED, Host, adapter, launch

from ml_orch_v2.adapters import compute_ssh, remote
from ml_orch_v2.adapters._transport import ReverseTunnelManager
from ml_orch_v2.types import BootstrapFailed

PLAN = {"stores": [{"driver": "http", "namespace": "http://localhost:7100"}]}


@pytest.mark.parametrize("fence", ["guard", "release", "deadline"])
def test_power_command_rechecks_after_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fence: str
) -> None:
    host = Host()
    ssh = adapter(tmp_path, host, **MANAGED)
    cancelled = threading.Event()
    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)

    def write(path: Path, value: str) -> None:
        nonlocal now
        remote.write_marker(path, value)
        if path.name != "powering_on":
            return
        if fence == "guard":
            cancelled.set()
        elif fence == "release":
            (path.parent.parent / "release").touch()
        else:
            now += 10

    monkeypatch.setattr(compute_ssh, "write_marker", write)
    with remote.transport_guard(cancelled.is_set), pytest.raises(BootstrapFailed, match="preflight"):
        launch(ssh)
    assert not (tmp_path / "d/1/powering_on").exists()
    proof = ssh.release("d")
    assert proof.clean and proof.never_created and not host.calls


@pytest.mark.parametrize("evidence", ["uncertain", "tunnel.json", "tunnel_pending.json"])
def test_stop_only_missing_owner_retains_unresolved_lease(tmp_path: Path, evidence: str) -> None:
    host = Host()
    options = {"billing_unit": "CU", "stop_command": ("stop",), "startup_timeout_s": 0}
    ssh = adapter(tmp_path, host, **options)
    d = tmp_path / "d"
    if evidence == "uncertain":
        host.fail.add("launch")
        with pytest.raises(OSError):
            launch(ssh)
        assert (d / "1/uncertain").exists()
    else:
        # Simulate a crash after spawning a forward and before starting the agent.
        launch(ssh)
        (d / "1/active").unlink()
        (d / "1/pending").write_text(str(time.time() + 60))
        (d / evidence).write_text(json.dumps({"pid": 55, "birth": 80}))
    (tmp_path / "owner").unlink()
    peer = adapter(tmp_path, host, **options)
    (seen,) = peer.inspect("d")
    assert seen.state == "unknown" and not seen.agent_alive
    result = peer.release("d")
    assert not result.clean and "owner" in result.warning
    assert not (d / "released").exists() and host.calls == ["launch"]


def test_timed_out_birth_survives_adapter_recreation(tmp_path: Path) -> None:
    host = Host()
    entered, unblock = threading.Event(), threading.Event()
    workers: list[threading.Thread] = []
    proc = Mock(pid=55, stdout=None, stderr=None)
    proc.poll.return_value = None
    live = {proc.pid: 80}
    pending = tmp_path / "d/tunnel_pending.json"

    def birth(pid: int) -> int | None:
        workers.append(threading.current_thread())
        entered.set()
        if not unblock.wait(6):
            raise TimeoutError
        return live.get(pid)

    def terminate(pid: int, timestamp: int) -> None:
        assert live.pop(pid) == timestamp
        proc.poll.return_value = 0

    options = dict(MANAGED, reverse_tunnel=True, tunnel_launcher=lambda _: proc, terminate_pid=terminate)
    ssh = adapter(tmp_path, host, process_birth=birth, **options)
    try:
        with pytest.raises(BootstrapFailed, match="tunnel"):
            launch(ssh, access_plan=PLAN)
        assert entered.is_set() and json.loads(pending.read_text())["pid"] == proc.pid
        assert not (tmp_path / "d/tunnel.json").exists()
        peer = adapter(tmp_path, host, process_birth=live.get, **options)
        assert not peer.release("d").clean
        assert live and pending.exists() and host.state == "stopped"
    finally:
        unblock.set()
        for worker in workers:
            worker.join(2)
    assert json.loads(pending.read_text())["birth"] == 80
    assert peer.release("d").clean
    assert not live and not pending.exists() and host.calls.count("stop") == 1


def test_pending_pid_never_authorizes_unverified_signal(tmp_path: Path) -> None:
    marker = tmp_path / "tunnel_pending.json"
    marker.write_text(json.dumps({"pending": True, "pid": 55}))
    lookup, terminate = Mock(return_value=80), Mock()
    manager = ReverseTunnelManager(
        remote.RemoteConfig(), lambda *_: ["ssh"], process_birth=lookup, terminate_pid=terminate
    )
    with pytest.raises(OSError, match="unconfirmed"):
        manager.stop_locked(tmp_path)
    assert marker.exists()
    lookup.return_value = None
    manager.stop_locked(tmp_path)
    terminate.assert_not_called()
    assert not marker.exists()


def test_stale_handle_cannot_retire_another_startup_with_the_same_pid(tmp_path: Path) -> None:
    old = Mock(pid=55, stdout=None, stderr=None)
    old.poll.return_value = None
    live = {55: 80}
    manager = ReverseTunnelManager(
        remote.RemoteConfig(),
        lambda *_: ["ssh"],
        launcher=lambda _: old,
        process_birth=live.get,
        terminate_pid=Mock(),
    )
    manager.ensure(tmp_path, "lab", 22, (7100,))
    peer = ReverseTunnelManager(
        remote.RemoteConfig(),
        lambda *_: ["ssh"],
        process_birth=live.get,
        terminate_pid=lambda pid, birth: live.pop(pid),
    )
    peer.stop_locked(tmp_path)
    old.poll.return_value = 0
    # A new launcher got the recycled PID but has not verified its birth.
    live[55] = 81
    marker = tmp_path / "tunnel_pending.json"
    marker.write_text(json.dumps({"pending": True, "id": "next", "pid": 55}))
    with pytest.raises(OSError, match="unconfirmed"):
        manager.stop_locked(tmp_path)
    assert marker.exists() and live == {55: 81}
    live.clear()
    manager.stop_locked(tmp_path)
    assert not marker.exists()


def test_late_argument_preparation_cannot_start_a_tunnel(tmp_path: Path) -> None:
    unblock = threading.Event()
    workers: list[threading.Thread] = []
    launcher = Mock()

    def args(d: Path, host: str, port: int) -> list[str]:
        workers.append(threading.current_thread())
        unblock.wait(6)
        return ["ssh"]

    manager = ReverseTunnelManager(
        remote.RemoteConfig(), args, launcher=launcher, process_birth=Mock(), terminate_pid=Mock()
    )
    marker = tmp_path / "tunnel_pending.json"
    try:
        with pytest.raises(TimeoutError):
            manager.ensure(tmp_path, "lab", 22, (7100,))
        assert marker.exists()
    finally:
        unblock.set()
        for worker in workers:
            worker.join(2)
    launcher.assert_not_called()
    assert not marker.exists()


@pytest.mark.parametrize("outcome", ["process", "exception"])
def test_blocked_launcher_allows_paid_shutdown_and_reaps_late_handle(
    tmp_path: Path, outcome: str
) -> None:
    host = Host()
    entered, unblock = threading.Event(), threading.Event()
    workers: list[threading.Thread] = []
    proc = Mock(pid=55, stdout=io.BytesIO(), stderr=io.BytesIO())
    proc.poll.return_value = None
    proc.wait.return_value = 0

    def spawn(argv: list[str]) -> subprocess.Popen[bytes]:
        workers.append(threading.current_thread())
        entered.set()
        if not unblock.wait(6) or outcome == "exception":
            raise OSError("launcher failed")
        return proc

    options = dict(
        MANAGED, reverse_tunnel=True, tunnel_launcher=spawn, process_birth=Mock(), terminate_pid=Mock()
    )
    ssh = adapter(tmp_path, host, **options)
    peer = adapter(tmp_path, host, **options)
    pending = tmp_path / "d/tunnel_pending.json"
    with ThreadPoolExecutor(2) as pool:
        startup = pool.submit(launch, ssh, access_plan=PLAN)
        try:
            assert entered.wait(2) and json.loads(pending.read_text())["pending"]
            result = pool.submit(peer.release, "d").result(timeout=1.5)
            assert not result.clean and "tunnel" in result.warning
            assert host.state == "stopped" and "launch" not in host.calls
            assert pending.exists() and (tmp_path / "owner").exists()
            assert not peer.release("d").clean
            with pytest.raises(BootstrapFailed, match="tunnel"):
                startup.result(timeout=1)
            (worker,) = workers
            assert worker.is_alive() and worker.daemon
        finally:
            unblock.set()
            for thread in workers:
                thread.join(2)
    assert not worker.is_alive()
    if outcome == "process":
        proc.terminate.assert_called_once()
        proc.wait.assert_called_once()
        assert proc.stdout.closed and proc.stderr.closed
    assert peer.release("d").clean
    assert not pending.exists() and not (tmp_path / "owner").exists()
    assert host.calls.count("stop") == 1
