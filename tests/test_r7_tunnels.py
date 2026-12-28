"""Offline launch ownership and storage routing through SSH reverse forwards."""

import json
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_unified_ssh_lifecycle import adapter, launch

from ml_orch_v2.adapters._transport import ReverseTunnelManager, extract_loopback_endpoints
from ml_orch_v2.adapters.remote import RemoteConfig
from ml_orch_v2.agent import node_agent


def test_unpublished_worker_cannot_launch_after_interrupted_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queued: list[threading.Thread] = []
    spawn = Mock()

    def interrupt(worker: threading.Thread) -> None:
        queued.append(worker)
        raise KeyboardInterrupt

    manager = ReverseTunnelManager(
        RemoteConfig(), lambda *_: ["ssh"], launcher=spawn, process_birth=Mock(), terminate_pid=Mock()
    )
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(threading.Thread, "start", interrupt)
        manager.ensure(tmp_path, "lab", 22, (7100,))
    manager.stop_locked(tmp_path)
    (worker,) = queued
    worker.start()
    worker.join(2)
    assert not worker.is_alive() and not (tmp_path / "tunnel_pending.json").exists()
    spawn.assert_not_called()


def test_interrupt_after_thread_start_leaves_cleanup_to_the_original_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, finish = threading.Event(), threading.Event()
    workers: list[threading.Thread] = []
    start = threading.Thread.start
    proc = Mock(pid=55, stdout=None, stderr=None)
    proc.poll.return_value = None
    proc.terminate.side_effect = lambda: workers.append(threading.current_thread())

    def spawn(argv: list[str]) -> subprocess.Popen[bytes]:
        workers.append(threading.current_thread())
        entered.set()
        assert finish.wait(6)
        return proc

    def interrupt(worker: threading.Thread) -> None:
        if workers:
            raise RuntimeError("cannot start a replacement worker")
        start(worker)
        assert entered.wait(2)
        raise KeyboardInterrupt

    manager = ReverseTunnelManager(
        RemoteConfig(), lambda *_: ["ssh"], launcher=spawn, process_birth=Mock(), terminate_pid=Mock()
    )
    peer = ReverseTunnelManager(RemoteConfig(), lambda *_: ["ssh"])
    pending = tmp_path / "tunnel_pending.json"
    try:
        with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
            patch.setattr(threading.Thread, "start", interrupt)
            manager.ensure(tmp_path, "lab", 22, (7100,))
        assert json.loads(pending.read_text())["pending"]
        with pytest.raises(TimeoutError, match="pending"):
            peer.stop_locked(tmp_path)
    finally:
        finish.set()
        for worker in workers:
            worker.join(2)
    assert workers[0] is workers[1] and not workers[0].is_alive()
    proc.terminate.assert_called_once()
    proc.wait.assert_called_once()
    assert not pending.exists() and not (tmp_path / "tunnel.json").exists()
    peer.stop_locked(tmp_path)


def test_late_unknown_birth_retries_retirement_with_original_handle(tmp_path: Path) -> None:
    finish = threading.Event()
    workers: list[threading.Thread] = []
    proc = Mock(pid=55, stdout=None, stderr=None)
    proc.poll.return_value = None
    proc.wait.side_effect = [subprocess.TimeoutExpired("ssh", 1)] * 2 + [0]
    birth = Mock(side_effect=[OSError("transient lookup failure"), 80])
    signal = Mock()

    def spawn(argv: list[str]) -> subprocess.Popen[bytes]:
        workers.append(threading.current_thread())
        assert finish.wait(6)
        return proc

    manager = ReverseTunnelManager(
        RemoteConfig(), lambda *_: ["ssh"], launcher=spawn, process_birth=birth, terminate_pid=signal
    )
    pending = tmp_path / "tunnel_pending.json"
    try:
        with pytest.raises(TimeoutError, match="timed out"):
            manager.ensure(tmp_path, "lab", 22, (7100,))
    finally:
        finish.set()
        for worker in workers:
            worker.join(2)
    record = json.loads(pending.read_text())
    assert record["pid"] == proc.pid and "birth" not in record
    assert manager._procs[tmp_path.resolve()] == (record["id"], proc)
    peer = ReverseTunnelManager(
        RemoteConfig(), lambda *_: ["ssh"], process_birth=birth, terminate_pid=signal
    )
    with pytest.raises(OSError, match="unconfirmed"):
        peer.stop_locked(tmp_path)
    assert pending.exists()
    manager.stop_locked(tmp_path)
    assert proc.terminate.call_count == 2 and proc.wait.call_count == 3
    signal.assert_not_called()
    assert not pending.exists() and not manager._procs


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ("https://public.test:7101/input?sig=private", ()),
        ("https://[::1]:7102/input?sig=private", (("::1", 7102),)),
    ],
)
def test_forward_only_effective_read_endpoint(
    override: str, expected: tuple[tuple[str, int], ...]
) -> None:
    uri = "http://127.1.2.3:7100/input"
    store = {
        "driver": "http",
        "reads": [{"uri": uri}],
        "urls": {uri: "http://localhost:7199/shadowed", "GET " + uri: override},
    }
    assert extract_loopback_endpoints({"stores": [store]}) == expected


@pytest.mark.parametrize("enabled", [True, False])
def test_bootstrap_proxy_bypass_uses_forwarded_url_spellings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    proxy = "http://proxy.test:3128"
    env = {"HTTP_PROXY": proxy, "NO_PROXY": "upper.test", "no_proxy": "lower.test"}
    target = SimpleNamespace(environ=env)
    monkeypatch.setattr(node_agent, "os", target)
    uri = "http://127.9.9.9:7100/input"
    plan = {
        "stores": [
            {
                "driver": "http",
                "namespace": "http://127.1.2.3:7101/out",
                "reads": [{"uri": uri}],
                "urls": {"GET " + uri: "http://[0:0:0:0:0:0:0:1]:7102/in?sig=private"},
            }
        ]
    }
    proc = Mock(pid=55, stdout=None, stderr=None)
    proc.poll.return_value = None
    spawn = Mock(return_value=proc)

    def run(argv: list[str], *, input: str, timeout: float) -> subprocess.CompletedProcess[str]:
        # Run the exact pre-spawn environment setup without needing a POSIX SSH host.
        setup = input[input.index("forwarded=") : input.index("try: boot=")]
        assert "private" not in setup
        exec(setup, {"os": target})  # noqa: S102 - exercise our own bootstrap with a fake environment
        return subprocess.CompletedProcess(argv, 0, "")

    ssh = adapter(
        tmp_path,
        run,
        reverse_tunnel=enabled,
        tunnel_launcher=spawn,
        process_birth=lambda _: 80,
        terminate_pid=Mock(),
    )
    launch(ssh, access_plan=plan)
    assert spawn.call_count == int(enabled)
    for host in ("127.1.2.3", "0:0:0:0:0:0:0:1"):
        assert node_agent._resolve_proxy("http", host) == (None if enabled else proxy)
    for host in ("127.9.9.9", "public.test"):
        assert node_agent._resolve_proxy("http", host) == proxy
    if enabled:
        assert env["NO_PROXY"] == env["no_proxy"]
        for host in ("upper.test", "lower.test"):
            assert node_agent._resolve_proxy("http", host) is None
    else:
        assert env["NO_PROXY"] == "upper.test" and env["no_proxy"] == "lower.test"
