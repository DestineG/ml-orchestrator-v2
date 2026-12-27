"""Offline checks for reverse forward ownership and bounded process cleanup."""

import io
import json
import subprocess
import threading
import time
from concurrent.futures import thread
from pathlib import Path
from unittest.mock import Mock

import pytest

from ml_orch_v2.adapters._transport import ReverseTunnelManager, extract_loopback_endpoints
from ml_orch_v2.adapters.compute_ssh import SSHAdapter
from ml_orch_v2.adapters.remote import RemoteConfig
from ml_orch_v2.types import EnsureSpec, TaskSpec


def _manager(launch: Mock, *args: str) -> ReverseTunnelManager:
    return ReverseTunnelManager(
        RemoteConfig(),
        lambda *_: ["ssh", *args],
        launcher=launch,
        process_birth=lambda _: 80,
        terminate_pid=Mock(),
    )


def test_expanded_ipv6_loopback_forwards_and_persists_canonical_address(tmp_path: Path) -> None:
    store = {
        "driver": "http",
        "namespace": "http://[0:0:0:0:0:0:0:1]:7755/",
        "reads": [
            {"uri": "https://[::2]:7756/"},
            {"uri": "https://127.1.2.3:7757/"},
            {"uri": "https://192.0.2.1:7758/"},
        ],
    }
    endpoints = extract_loopback_endpoints({"stores": [store]})
    assert endpoints == (("::1", 7755), ("127.1.2.3", 7757))
    proc = Mock(pid=55, stdout=None, stderr=None)
    proc.poll.return_value = None
    launch = Mock(return_value=proc)
    _manager(launch).ensure(tmp_path, "lab", 22, endpoints)
    argv = launch.call_args.args[0]
    assert [argv[i + 1] for i, option in enumerate(argv) if option == "-R"] == [
        "[::1]:7755:[::1]:7755",
        "127.1.2.3:7757:127.1.2.3:7757",
    ]
    for filename in ("tunnel.json", "tunnel_desired.json"):
        saved = json.loads((tmp_path / filename).read_text())
        assert saved["endpoints"] == [["::1", 7755], ["127.1.2.3", 7757]]


@pytest.mark.parametrize("flag", ["-f", "-nf", "-qfv"])
def test_tunnel_rejects_background_switch_before_launch(tmp_path: Path, flag: str) -> None:
    launch = Mock()
    with pytest.raises(ValueError, match="-f"):
        _manager(launch, flag).ensure(tmp_path, "lab", 22, (8001,))
    launch.assert_not_called()
    assert not (tmp_path / "tunnel.json").exists()


def test_tunnel_forces_foreground_before_user_options_and_accepts_flag_values(tmp_path: Path) -> None:
    proc = Mock(pid=55, stdout=None, stderr=None)
    proc.poll.return_value = None
    launch = Mock(return_value=proc)
    options = ("-i", "-f", "-F", "-nf", "-o", "ForkAfterAuthentication=yes")
    _manager(launch, *options).ensure(tmp_path, "lab", 22, (8001,))
    argv = launch.call_args.args[0]
    setting = argv.index("ForkAfterAuthentication=no")
    first = argv.index("-i")
    assert argv[setting - 1] == "-o" and setting < first
    assert tuple(argv[first : first + len(options)]) == options


@pytest.mark.parametrize("blocked", ["process_birth", "confirm_birth", "terminate", "kill"])
def test_blocked_tunnel_cleanup_allows_paid_shutdown_and_retry(tmp_path: Path, blocked: str) -> None:
    runner = Mock(return_value=subprocess.CompletedProcess([], 0, "3.11"))
    proc = Mock(pid=55, stdout=None, stderr=None)
    proc.poll.return_value = None
    live = {proc.pid: 80}
    birth = Mock(side_effect=live.get)
    terminate = Mock(side_effect=lambda pid, stamp: live.pop(pid))
    ssh = SSHAdapter(
        "lab",
        (0,),
        "L4",
        32,
        120,
        root=tmp_path,
        runner=runner,
        billing_unit="CU",
        rate_per_hour=1,
        power_on_command=("on",),
        stop_command=("off",),
        reverse_tunnel=True,
        tunnel_launcher=Mock(return_value=proc),
        process_birth=birth,
        terminate_pid=terminate,
    )
    plan = {"stores": [{"driver": "http", "namespace": "http://localhost:8001/"}]}
    spec = EnsureSpec(ssh.offer, TaskSpec(("train",)), "d:1:t", plan)
    ssh.ensure("d", spec, time.time() + 10, time.time() + 60)
    marker = tmp_path / "d/tunnel.json"
    raw = marker.read_text()
    entered, unblock = threading.Event(), threading.Event()
    workers: list[threading.Thread] = []

    def block() -> None:
        workers.append(threading.current_thread())
        entered.set()
        if not unblock.wait(8):
            raise TimeoutError

    def lookup(pid: int) -> int | None:
        if blocked == ("process_birth" if live else "confirm_birth") and not unblock.is_set():
            block()
        return live.get(pid)

    birth.side_effect = lookup
    if blocked == "terminate":
        proc.terminate.side_effect = block
    if blocked == "kill":
        proc.wait.side_effect = [subprocess.TimeoutExpired("ssh", 1), 0]
        proc.kill.side_effect = block
    try:
        started = time.monotonic()
        result = ssh.release("d")
        assert time.monotonic() - started < 1.5 and entered.wait(1)
        assert not result.clean and result.warning and "tunnel" in result.warning
        assert [call.args[0][0] for call in runner.call_args_list[-2:]] == ["ssh", "off"]
        assert marker.read_text() == raw and (tmp_path / "owner").exists()
        assert not (tmp_path / "d/released").exists()
        assert not ssh.release("d").clean
        (worker,) = workers
        assert worker.is_alive() and worker.daemon and worker not in vars(thread)["_threads_queues"]
        proc.terminate.assert_called_once()
    finally:
        unblock.set()
        for worker in workers:
            worker.join(timeout=2)
    assert not worker.is_alive() and marker.read_text() == raw
    if blocked == "process_birth":
        terminate.assert_not_called()
    proc.poll.return_value = 0
    assert ssh.release("d").clean
    assert not marker.exists() and not (tmp_path / "owner").exists()
    assert [call.args[0][0] for call in runner.call_args_list].count("off") == 1
    terminate.assert_called_once_with(proc.pid, 80)


def test_cleanup_worker_start_failure_retains_tunnel_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "tunnel.json"
    raw = json.dumps({"pid": 55, "birth": 80})
    marker.write_text(raw)
    lookup = Mock(return_value=None)
    manager = ReverseTunnelManager(RemoteConfig(), lambda *_: ["ssh"], process_birth=lookup)
    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="start failed"):
        patch.setattr(threading.Thread, "start", Mock(side_effect=RuntimeError("start failed")))
        manager.stop_locked(tmp_path)
    lookup.assert_not_called()
    assert marker.read_text() == raw
    manager.stop_locked(tmp_path)
    assert not marker.exists()


@pytest.mark.parametrize("phase", ["cleanup", "bind"])
def test_tunnel_worker_deduplicates_by_resolved_lease_across_managers(
    tmp_path: Path, phase: str
) -> None:
    lease = tmp_path / "d"
    lease.mkdir()
    (tmp_path / "alias").mkdir()
    alias = tmp_path / "alias/../d"
    other = tmp_path / "other/d"
    other.mkdir(parents=True)
    marker = lease / "tunnel.json"
    raw = json.dumps({"pid": 55, "birth": 80})
    (other / "tunnel.json").write_text(raw)
    entered, unblock = threading.Event(), threading.Event()
    workers: list[threading.Thread] = []

    def birth(pid: int) -> int:
        workers.append(threading.current_thread())
        entered.set()
        if not unblock.wait(8):
            raise TimeoutError
        return 80

    proc = Mock(pid=55, stdout=None, stderr=None)
    proc.poll.return_value = None
    terminate = Mock()
    manager = ReverseTunnelManager(
        RemoteConfig(),
        lambda *_: ["ssh"],
        launcher=Mock(return_value=proc),
        process_birth=birth,
        terminate_pid=terminate,
    )
    lookup, launch = Mock(return_value=None), Mock()
    peer = ReverseTunnelManager(
        RemoteConfig(), lambda *_: ["ssh"], launcher=launch, process_birth=lookup, terminate_pid=Mock()
    )
    try:
        with pytest.raises(TimeoutError, match="timed out"):
            if phase == "cleanup":
                marker.write_text(raw)
                manager.stop_locked(lease)
            else:
                manager.ensure(lease, "lab", 22, (8001,))
        assert entered.wait(1)
        with pytest.raises(TimeoutError, match="pending"):
            peer.stop_locked(alias)
        with pytest.raises(TimeoutError, match="pending"):
            peer.ensure(alias, "lab", 22, (8002,))
        lookup.assert_not_called()
        launch.assert_not_called()
        peer.stop_locked(other)
        assert not (other / "tunnel.json").exists()
    finally:
        unblock.set()
        for worker in workers:
            worker.join(timeout=2)
    assert len(workers) == 1 and not workers[0].is_alive()
    terminate.assert_not_called()
    assert marker.exists() == (phase == "cleanup")
    peer.stop_locked(alias)
    manager.stop_locked(lease)
    assert not marker.exists()


def test_late_failed_bind_cleanup_cannot_replace_tunnel_marker(tmp_path: Path) -> None:
    proc = Mock(pid=55, stdout=io.BytesIO(b"not ready\n"), stderr=None)
    proc.poll.return_value = None
    proc.wait.side_effect = subprocess.TimeoutExpired("ssh", 1)
    entered, unblock = threading.Event(), threading.Event()
    workers: list[threading.Thread] = []

    def block() -> None:
        workers.append(threading.current_thread())
        entered.set()
        if not unblock.wait(8):
            raise TimeoutError

    proc.terminate.side_effect = block
    launch = Mock(return_value=proc)
    manager = _manager(launch)
    marker = tmp_path / "tunnel.json"
    replacement = json.dumps({"pid": 56, "birth": 81})
    try:
        with pytest.raises(OSError, match="failed to bind"):
            manager.ensure(tmp_path, "lab", 22, (8001,))
        assert entered.wait(1) and not marker.exists()
        with pytest.raises(TimeoutError, match="pending"):
            manager.ensure(tmp_path, "lab", 22, (8002,))
        launch.assert_called_once()
        marker.write_text(replacement)
    finally:
        unblock.set()
        for worker in workers:
            worker.join(timeout=2)
    assert len(workers) == 1 and not workers[0].is_alive()
    assert marker.read_text() == replacement
