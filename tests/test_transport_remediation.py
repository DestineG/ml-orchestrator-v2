"""Offline regressions for SSH tunnel ownership and the local power-command boundary."""

import ctypes
import io
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import thread
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ml_orch_v2.adapters import _process
from ml_orch_v2.adapters._transport import ReverseTunnelManager
from ml_orch_v2.adapters.compute_ssh import SSHAdapter
from ml_orch_v2.adapters.remote import RemoteConfig
from ml_orch_v2.types import BootstrapFailed, EnsureSpec, PendingVerify, TaskSpec


@pytest.mark.parametrize(
    "args",
    [("-S", "shared"), ("-Sshared",), ("-M",), ("-MN",), ("-qvM",), ("-vSshared",)],
)
def test_tunnel_rejects_multiplexing_switches(tmp_path: Path, args: tuple[str, ...]) -> None:
    launch = Mock()
    manager = ReverseTunnelManager(
        RemoteConfig(),
        lambda *_: ["ssh", "-T", *args],
        launcher=launch,
        process_birth=Mock(),
        terminate_pid=Mock(),
    )
    with pytest.raises(ValueError, match="-S or -M"):
        manager.ensure(tmp_path, "lab", 22, (8001,))
    launch.assert_not_called()
    assert not (tmp_path / "tunnel.json").exists()


def test_tunnel_prepends_forwarding_options_and_preserves_flag_like_values(tmp_path: Path) -> None:
    base = ["ssh", "-i", "-M", "-i-Skey", "-o", "ClearAllForwardings=yes", "-oControlMaster=auto"]
    proc = Mock(pid=55, stdout=None, stderr=None)
    proc.poll.return_value = None
    launch = Mock(return_value=proc)
    manager = ReverseTunnelManager(
        RemoteConfig(),
        lambda *_: base,
        launcher=launch,
        process_birth=lambda _: 80,
        terminate_pid=Mock(),
    )
    manager.ensure(tmp_path, "lab", 22, (8001,))
    argv = launch.call_args.args[0]
    assert argv[1:13:2] == ["-o"] * 6
    assert set(argv[2:13:2]) == {
        "ControlMaster=no",
        "ControlPath=none",
        "ControlPersist=no",
        "ExitOnForwardFailure=yes",
        "ClearAllForwardings=no",
        "ForkAfterAuthentication=no",
    }
    assert argv[13 : 12 + len(base)] == base[1:]
    assert argv[argv.index("-R") + 1] == "127.0.0.1:8001:127.0.0.1:8001"


def _launch(ssh: SSHAdapter) -> None:
    spec = EnsureSpec(ssh.offer, TaskSpec(("train",)), "d:1:t")
    ssh.ensure("d", spec, time.time() + 10, time.time() + 60)


@pytest.mark.parametrize("failure", ["create", "configure", "assign", "resolve", "resume", "status"])
def test_windows_power_failure_preserves_resume_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    proc = Mock(_handle=42, stdout=io.BytesIO())
    proc.communicate.side_effect = lambda **_: proc.stdout.close()
    launch = Mock(return_value=proc)
    kernel, ntdll = Mock(), Mock()
    kernel.CreateJobObjectW.return_value = 0 if failure == "create" else 10
    kernel.SetInformationJobObject.return_value = failure != "configure"
    kernel.AssignProcessToJobObject.return_value = failure != "assign"
    dlls = {"kernel32": kernel, "ntdll": ntdll}
    if failure == "resolve":
        del ntdll.NtResumeProcess
    elif failure == "resume":
        ntdll.NtResumeProcess.side_effect = OSError("private-argument")
    else:
        ntdll.NtResumeProcess.return_value = 1
    monkeypatch.setattr(_process, "sys", SimpleNamespace(platform="win32", maxsize=sys.maxsize))
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0, raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(ctypes, "WinDLL", dlls.__getitem__, raising=False)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel), raising=False)
    ssh = SSHAdapter(
        "lab",
        (0,),
        "L4",
        32,
        120,
        root=tmp_path,
        billing_unit="CU",
        rate_per_hour=1,
        power_on_command=("on", "private-argument"),
        stop_command=("off",),
    )
    slot = tmp_path / "d/1"
    if failure in ("resume", "status"):
        with pytest.raises(PendingVerify) as error:
            _launch(ssh)
        assert "private-argument" not in error.value.detail
        assert (slot / "powering_on").exists() and (slot / "uncertain").exists()
        ntdll.NtResumeProcess.assert_called_once()
        kernel.TerminateJobObject.assert_called_once()
    else:
        with pytest.raises(BootstrapFailed, match="could not start"):
            _launch(ssh)
        assert not (slot / "powering_on").exists() and not (slot / "uncertain").exists()
        proof = ssh.release("d")
        assert proof.clean and proof.never_created
        if failure != "resolve":
            ntdll.NtResumeProcess.assert_not_called()
    launch.assert_called_once()
    assert launch.call_args.kwargs["creationflags"] & 0x4
    proc.kill.assert_called_once()
    proc.wait.assert_called_once()
    assert proc.stdout.closed
    assert kernel.CloseHandle.call_count == int(failure != "create")


def test_blocked_terminate_pid_allows_paid_shutdown_and_retry(tmp_path: Path) -> None:
    runner = Mock(return_value=subprocess.CompletedProcess([], 0, "3.11"))
    live = {55: 80}
    entered, unblock = threading.Event(), threading.Event()
    workers: list[threading.Thread] = []

    def terminate(pid: int, birth: int) -> None:
        assert (pid, birth) == (55, 80)
        workers.append(threading.current_thread())
        entered.set()
        if not unblock.wait(8):
            raise TimeoutError
        live.pop(pid)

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
        process_birth=live.get,
        terminate_pid=terminate,
    )
    _launch(ssh)
    marker = tmp_path / "d/tunnel.json"
    raw = json.dumps({"pid": 55, "birth": 80})
    marker.write_text(raw)
    try:
        started = time.monotonic()
        result = ssh.release("d")
        assert time.monotonic() - started < 1.5 and entered.wait(1)
        assert not result.clean and result.warning and "tunnel" in result.warning
        assert marker.read_text() == raw and (tmp_path / "owner").exists()
        assert (tmp_path / "d/1/stop_sent").exists() and not (tmp_path / "d/released").exists()
        assert [call.args[0][0] for call in runner.call_args_list[-2:]] == ["ssh", "off"]
        assert not ssh.release("d").clean
        (worker,) = workers
        assert worker.is_alive() and worker.daemon and worker not in vars(thread)["_threads_queues"]
    finally:
        unblock.set()
        for worker in workers:
            worker.join(timeout=2)
    assert not live and marker.read_text() == raw
    assert ssh.release("d").clean
    assert not marker.exists() and not (tmp_path / "owner").exists()
    assert [call.args[0][0] for call in runner.call_args_list].count("off") == 1
