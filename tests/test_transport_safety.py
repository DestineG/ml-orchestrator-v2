"""Local-only tests for durable SSH forwards and host lifecycle commands."""

import io
import json
import subprocess
import sys
import threading
import time
import traceback
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_compute_autodl import _FakeProc

from ml_orch_v2.adapters import _process, compute_autodl, remote
from ml_orch_v2.adapters._transport import ReverseTunnelManager, extract_loopback_endpoints
from ml_orch_v2.adapters.remote import RemoteConfig
from ml_orch_v2.diagnostics import Diagnostics


def test_forward_signed_urls_by_family_and_restore_without_credentials(tmp_path):
    read = "https://example.test/in"
    plan = {
        "stores": [
            {
                "driver": "http",
                "namespace": "http://localhost:7001/jobs",
                "reads": [{"uri": read}, {"uri": "http://[::1]:7001/file"}],
                "urls": {
                    read: "http://127.0.0.1:9999/shadowed",
                    "GET " + read: "https://[::1]:7002/read?token=secret",
                    "https://example.test/other": "http://localhost:7003/item?sig=secret",
                    "PUT http://localhost:7001/jobs/out": "http://localhost:7004/out?sig=secret",
                    "GET https://example.test/remote": "https://public.test:7005/?sig=secret",
                },
            },
            {"driver": "other", "urls": {"file": "http://127.0.0.1:7006/?sig=secret"}},
        ]
    }
    endpoints = extract_loopback_endpoints(plan)
    assert compute_autodl._extract_loopback_ports(access_plan=plan) == (7001, 7002, 7003, 7004)
    calls, live = [], {}

    def spawn(cmd):
        proc = _FakeProc(50 + len(calls))
        calls.append(cmd)
        live[proc.pid] = 77
        return proc

    def manager():
        return ReverseTunnelManager(
            RemoteConfig(),
            lambda *_: ["ssh", "-o", "ControlMaster=auto", "-o", "ControlPath=shared"],
            launcher=spawn,
            process_birth=live.get,
            terminate_pid=lambda pid, birth: live.pop(pid),
        )

    manager().ensure(tmp_path, "lab", 22, endpoints)
    live.clear()
    peer = manager()
    peer.maybe_heal(tmp_path)
    first, healed = calls
    assert first == healed
    assert healed.index("ControlMaster=no") < healed.index("ControlMaster=auto")
    assert healed.index("ControlPath=none") < healed.index("ControlPath=shared")
    assert "ControlPersist=no" in healed
    assert [healed[i + 1] for i, arg in enumerate(healed) if arg == "-R"] == [
        "127.0.0.1:7001:127.0.0.1:7001",
        "[::1]:7001:[::1]:7001",
        "[::1]:7002:[::1]:7002",
        "127.0.0.1:7003:127.0.0.1:7003",
        "127.0.0.1:7004:127.0.0.1:7004",
    ]
    for name in ("tunnel_desired.json", "tunnel.json"):
        raw = (tmp_path / name).read_text()
        assert "secret" not in raw and "http" not in raw and "secret" not in repr(healed)
        assert json.loads(raw)["endpoints"] == [list(pair) for pair in endpoints]
    peer.stop_locked(tmp_path)
    assert not live


def test_legacy_ports_are_ipv4_when_extending_tunnel(tmp_path):
    old = {"host": "lab", "port": 22, "ports": [8080]}
    (tmp_path / "tunnel_desired.json").write_text(json.dumps(old))
    spawn = Mock(return_value=_FakeProc())
    manager = ReverseTunnelManager(
        RemoteConfig(),
        lambda *_: ["ssh"],
        launcher=spawn,
        process_birth=lambda pid: 77,
        terminate_pid=Mock(),
    )
    manager.ensure(tmp_path, "lab", 22, (("::1", 8080),))
    cmd = spawn.call_args.args[0]
    assert "127.0.0.1:8080:127.0.0.1:8080" in cmd and "[::1]:8080:[::1]:8080" in cmd


def test_tunnel_still_live_preserves_marker_until_verified(tmp_path):
    pid, birth = 51515, 33
    marker = tmp_path / "tunnel.json"
    raw = json.dumps({"pid": pid, "birth": birth})
    marker.write_text(raw)
    query, terminate = Mock(return_value=birth), Mock()
    manager = ReverseTunnelManager(
        RemoteConfig(), lambda *_: ["ssh"], process_birth=query, terminate_pid=terminate
    )
    with pytest.raises(OSError, match="not confirmed"):
        manager.stop_locked(tmp_path)
    assert marker.read_text() == raw
    terminate.assert_called_once_with(pid, birth)
    query.side_effect = PermissionError()
    with pytest.raises(OSError):
        manager.stop_locked(tmp_path)
    assert marker.read_text() == raw
    query.side_effect = [birth, birth, birth + 1]
    manager.stop_locked(tmp_path)
    assert terminate.call_count == 2 and not marker.exists()


def test_persisted_identity_lookup_failure_is_not_disappearance(tmp_path, monkeypatch):
    marker = tmp_path / "tunnel.json"
    marker.write_text(json.dumps({"pid": 50, "birth": 33}))
    manager = ReverseTunnelManager(RemoteConfig(), lambda *_: ["ssh"], terminate_pid=Mock())
    monkeypatch.setattr(_process, "sys", SimpleNamespace(platform="win32"))
    query = Mock(side_effect=[33, PermissionError(), ProcessLookupError()])
    monkeypatch.setattr(_process, "windows_identity", query)
    with pytest.raises(PermissionError):
        manager.stop_locked(tmp_path)
    assert marker.exists()
    manager.stop_locked(tmp_path)
    assert not marker.exists()


def test_second_reap_timeout_preserves_bind_failure_and_allows_pid_cleanup(tmp_path, monkeypatch):
    proc = Mock(pid=51515)
    proc.poll.return_value = None
    proc.wait.side_effect = subprocess.TimeoutExpired(["ssh"], 2)
    proc.stdout.close.side_effect = OSError("pipe closed")
    proc.stderr.close.side_effect = OSError("pipe closed")
    live = {proc.pid: 66}
    manager = ReverseTunnelManager(
        RemoteConfig(),
        lambda *_: ["ssh"],
        launcher=lambda _: proc,
        process_birth=live.get,
        terminate_pid=lambda pid, birth: live.pop(pid),
    )
    start = threading.Thread.start

    def fail_reader(worker):
        if worker.name == "autodl-tunnel-ready":
            raise RuntimeError("reader failed")
        start(worker)

    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="reader failed"):
        patch.setattr(threading.Thread, "start", fail_reader)
        manager.ensure(tmp_path, "lab", 22, (8001,))
    assert proc.wait.call_count == 2
    proc.stdout.close.assert_called_once()
    proc.stderr.close.assert_called_once()
    marker = tmp_path / "tunnel.json"
    assert json.loads(marker.read_text()) == {"pid": proc.pid, "birth": live[proc.pid]}
    manager.stop_locked(tmp_path)
    assert proc.wait.call_count == 4 and not live and not marker.exists()


@pytest.mark.parametrize("fence", ["deadline", "release", "guard", "cancelled"])
def test_silent_tunnel_startup_is_interruptible(tmp_path, fence):
    blocked, cancelled = threading.Event(), threading.Event()

    class SilentPipe(io.BytesIO):
        def readline(self, size=-1):
            if fence == "release":
                (tmp_path / "release").touch()
            if fence in ("guard", "cancelled"):
                cancelled.set()
            blocked.wait(timeout=5)
            return b""

    proc = Mock(pid=51515, stdout=SilentPipe(), stderr=io.BytesIO())
    proc.poll.return_value = None
    proc.terminate.side_effect = blocked.set
    manager = ReverseTunnelManager(
        RemoteConfig(connect_timeout_s=15),
        lambda *_: ["ssh"],
        launcher=lambda cmd: proc,
        process_birth=lambda pid: 33,
        terminate_pid=Mock(),
    )
    started = time.monotonic()
    deadline = time.time() + (0.15 if fence == "deadline" else 10)
    guard = cancelled.is_set if fence == "guard" else lambda: False
    callback = cancelled.is_set if fence == "cancelled" else None
    error = TimeoutError if fence == "deadline" else OSError
    with remote.transport_guard(guard), pytest.raises(error, match="deadline|cancelled|timed out"):
        manager.ensure(tmp_path, "lab", 22, (8001,), deadline=deadline, cancelled=callback)
    assert time.monotonic() - started < 2
    assert proc.stdout.closed and proc.stderr.closed and blocked.is_set()
    assert not (tmp_path / "tunnel.json").exists()


@pytest.mark.parametrize("name", ["control_timeout_s", "startup_timeout_s"])
@pytest.mark.parametrize("bad", [True, False, "1", None, -1, float("nan"), float("inf"), -float("inf")])
def test_remote_numbers_must_be_finite_and_not_boolean(name, bad):
    with pytest.raises(ValueError):
        RemoteConfig(**{name: bad})


def test_remote_timeouts_distinguish_zero_retry_window_from_zero_timeout():
    assert RemoteConfig(startup_timeout_s=0).startup_timeout_s == 0
    with pytest.raises(ValueError):
        RemoteConfig(control_timeout_s=0)


@pytest.mark.parametrize(
    ("mode", "rc", "code"),
    [("success", 0, None), ("nonzero", 7, "EXIT"), ("timeout", -1, "TIMEOUT"), ("error", -1, "IO")],
)
def test_lifecycle_diagnostics_and_exceptions_are_sanitized(tmp_path, mode, rc, code):
    secret = "hidden-cli-credential"
    argv = ["provider", secret]

    def runner(cmd, *, timeout):
        if mode == "timeout":
            raise subprocess.TimeoutExpired(cmd, timeout)
        if mode == "error":
            raise subprocess.CalledProcessError(7, cmd, stderr=secret)
        return subprocess.CompletedProcess(cmd, rc, secret, secret)

    diag = Diagnostics(tmp_path, {})
    with diag.scope():
        if rc == -1:
            with pytest.raises(OSError) as exc:
                remote.invoke("ssh_control", runner, argv, timeout=2)
            assert secret not in "".join(traceback.format_exception(exc.value))
            assert exc.value.__suppress_context__
        else:
            assert remote.invoke("ssh_control", runner, argv, timeout=2).returncode == rc
    (event,) = diag.records()
    assert event["op"] == "ssh_control" and event["rc"] == rc
    assert event.get("error_code") == code and event["duration_ms"] >= 0
    assert secret not in diag.file(0).read_text()


def test_posix_timeout_kills_isolated_group_and_closes_stdout(monkeypatch):
    proc = Mock(pid=2026, stdout=io.BytesIO())
    proc.communicate.side_effect = subprocess.TimeoutExpired(["sensitive"], 3)
    launch = Mock(return_value=proc)
    killpg = Mock()
    monkeypatch.setattr(_process.subprocess, "Popen", launch)
    monkeypatch.setattr(_process, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(_process, "os", SimpleNamespace(killpg=killpg))
    monkeypatch.setattr(_process, "signal", SimpleNamespace(SIGKILL=9))
    with pytest.raises(TimeoutError):
        remote.invoke("ssh_control", remote.run, ["sensitive"], timeout=3)
    assert launch.call_args.kwargs["start_new_session"] is True
    killpg.assert_called_once_with(proc.pid, 9)
    assert proc.stdout.closed and proc.wait.call_args.kwargs["timeout"] > 0


@pytest.mark.parametrize("leader_exits", [False, True])
def test_lifecycle_timeout_reaps_real_descendant_holding_stdout(tmp_path, monkeypatch, leader_exits):
    marker = tmp_path / "child"
    code = """import os,sys,subprocess,time
from pathlib import Path
p = subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(30)'])
Path(sys.argv[1]).write_text(str(p.pid))
if sys.argv[2] == 'False':
    time.sleep(30)
"""
    argv = [sys.executable, "-I", "-c", code, str(marker), str(leader_exits), "hidden-cli-credential"]
    popen, launched = subprocess.Popen, []

    def track(*args, **kwargs):
        proc = popen(*args, **kwargs)
        launched.append(proc)
        return proc

    monkeypatch.setattr(_process.subprocess, "Popen", track)
    start = time.monotonic()
    with pytest.raises(TimeoutError) as exc:
        remote.invoke("ssh_control", remote.run, argv, timeout=1.5)
    assert time.monotonic() - start < 5
    assert "hidden-cli-credential" not in "".join(traceback.format_exception(exc.value))
    (proc,) = launched
    assert proc.stdout.closed and proc.poll() is not None
    pid = int(marker.read_text())
    end = time.monotonic() + 2
    while _process.process_birth(pid) is not None and time.monotonic() < end:
        time.sleep(0.02)
    assert _process.process_birth(pid) is None
