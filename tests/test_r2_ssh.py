"""Offline regressions for SSH host ownership, startup and process cleanup."""

import errno
import io
import json
import subprocess
import time
import traceback
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from ml_orch_v2.adapters import _process, _transport, registry, remote
from ml_orch_v2.adapters.compute_ssh import SSHAdapter
from ml_orch_v2.master import LocalMaster
from ml_orch_v2.types import BootstrapFailed, Budget, EnsureSpec, Grant, PendingVerify, TaskSpec


def _managed(root: Path, runner: remote.Runner, startup_timeout_s: float = 10) -> SSHAdapter:
    return SSHAdapter(
        "alice@LAB.",
        (0,),
        "L4",
        32,
        120,
        root=root,
        port=2203,
        runner=runner,
        billing_unit="CU",
        rate_per_hour=2,
        power_on_command=("on", "private-argument"),
        stop_command=("off",),
        startup_timeout_s=startup_timeout_s,
        network_zones=("local",),
        mounted_volumes=("local",),
    )


def _launch(ssh: SSHAdapter) -> None:
    spec = EnsureSpec(ssh.offer, TaskSpec(("train",)), "d:1:t")
    ssh.ensure("d", spec, time.time() + 30, time.time() + 60)


@pytest.mark.parametrize(
    ("host", "args"),
    [
        ("bob@lab", ("-oPort=2203",)),
        ("lab", ("-p", "2203", "-o", "PORT 2222")),
        ("lab", ("-p2203", "-p", "2222")),
        ("lab", ("-vp2203", "-p", "2222")),
        ("lab", ("-i", "-p9999", "-o", "Port=2203")),
        ("alias", ("-o", "HostName=lab", "-oHostName=other", "-o", "Port=2203")),
        ("alias", ("-oHOSTNAME LAB.", "-o", 'Port="2203"', "-p2222")),
    ],
)
def test_first_ssh_option_protects_managed_endpoint(
    tmp_path: Path, host: str, args: tuple[str, ...]
) -> None:
    runner = Mock()
    managed = _managed(tmp_path / "managed", runner)
    other = SSHAdapter(host, (1,), "L4", 32, 120, runner=runner, port=22, ssh_args=args)
    with pytest.raises(ValueError, match="physical host"):
        registry.protect_pinned_instances({"managed": managed, "other": other})
    runner.assert_not_called()


@pytest.mark.parametrize(
    ("probe_rc", "version", "creation_error"),
    [
        (0, "3.7", None),
        (127, "", None),
        (0, "3.11", FileNotFoundError),
        (0, "3.11", PermissionError),
    ],
)
def test_failed_bootstrap_stops_reached_host_without_status(
    tmp_path: Path, probe_rc: int, version: str, creation_error: type[OSError] | None
) -> None:
    calls = []

    def runner(
        argv: list[str], *, input: str | None = None, timeout: float | None
    ) -> subprocess.CompletedProcess[str]:
        operation = argv[0]
        if input is not None:
            if "start_new_session=True" in input:
                calls.append("launch")
                assert creation_error
                raise creation_error(repr(argv))
            if "sys.version_info" in input:
                calls.append("probe")
                return subprocess.CompletedProcess(argv, probe_rc, version)
            assert "killpg" in input
            operation = "cleanup"
        calls.append(operation)
        return subprocess.CompletedProcess(argv, 0, "")

    ssh = _managed(tmp_path / "ssh", runner)
    with closing(LocalMaster(tmp_path, {"ssh": ssh})) as master:
        master.create_grant(Grant("g", ("ssh",), budgets={"CU": Budget()}))
        with pytest.raises(BootstrapFailed):
            master.submit("g", TaskSpec(("train",), duration_s=120))
        assert not master.leases()
    assert calls == ["on", "probe", *(["launch"] if creation_error else []), "cleanup", "off"]
    (first,) = ssh.root.glob("*/1")
    assert (first.parent / "released").exists() and (first / "stop_sent").exists()
    assert not (first / "uncertain").exists() and not (ssh.root / "owner").exists()


def test_probe_process_failure_is_not_a_host_reply(tmp_path: Path) -> None:
    ok = subprocess.CompletedProcess([], 0, "")
    runner = Mock(side_effect=[ok, FileNotFoundError(), ok, ok])
    ssh = _managed(tmp_path, runner)
    with pytest.raises(BootstrapFailed):
        _launch(ssh)
    assert not ssh.release("d").clean
    assert (tmp_path / "owner").exists() and (tmp_path / "d/1/powering_on").exists()


@pytest.mark.parametrize("error", [errno.EMFILE, errno.ENOEXEC, errno.EAGAIN])
def test_first_ssh_spawn_oserror_is_definite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: int
) -> None:
    ssh = _managed(tmp_path, remote.run)
    monkeypatch.setattr(ssh, "_command", Mock(return_value=""))
    monkeypatch.setattr(ssh, "_await_ready", Mock())
    spawn = Mock(side_effect=OSError(error, "private-argument"))
    monkeypatch.setattr(subprocess, "Popen", spawn)
    with pytest.raises(BootstrapFailed, match="could not start") as caught:
        _launch(ssh)
    assert "private-argument" not in str(caught.value)
    assert spawn.call_count == 1 and not (tmp_path / "d/1/uncertain").exists()


@pytest.mark.parametrize("retry", [False, True])
def test_ssh_errors_after_spawn_remain_uncertain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retry: bool
) -> None:
    ssh = _managed(tmp_path, remote.run)
    monkeypatch.setattr(ssh, "_command", Mock(return_value=""))
    monkeypatch.setattr(ssh, "_await_ready", Mock())
    monkeypatch.setattr(time, "sleep", lambda _: None)
    proc = MagicMock(returncode=255)
    if retry:
        proc.communicate.return_value = ("", "")
    else:
        proc.communicate.side_effect = PermissionError()
    spawn = Mock(side_effect=[proc, OSError(errno.EAGAIN, "retry")])
    monkeypatch.setattr(subprocess, "Popen", spawn)
    with pytest.raises(PendingVerify):
        _launch(ssh)
    assert spawn.call_count == 1 + int(retry) and (tmp_path / "d/1/uncertain").exists()


@pytest.mark.parametrize("window", [0, 10])
def test_local_retry_failure_cannot_clear_lost_ack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, window: float
) -> None:
    monkeypatch.setattr(time, "sleep", lambda _: None)
    runner = Mock(
        side_effect=[
            subprocess.CompletedProcess([], 0, ""),
            subprocess.CompletedProcess([], 0, "3.10"),
            TimeoutError() if window else subprocess.CompletedProcess([], 255, ""),
            FileNotFoundError(),
        ]
    )
    with pytest.raises(PendingVerify):
        _launch(_managed(tmp_path, runner, window))
    assert runner.call_count == 4 and (tmp_path / "d/1/uncertain").exists()


@pytest.mark.parametrize("meta", [{"pid": 100}, {"birth": 97}, {"pid": True, "birth": 97}, {}])
def test_malformed_identity_retained_without_signalling(tmp_path: Path, meta: dict[str, int]) -> None:
    marker = tmp_path / "tunnel.json"
    raw = json.dumps(meta)
    marker.write_text(raw)
    birth, terminate = Mock(), Mock()
    manager = _transport.ReverseTunnelManager(
        remote.RemoteConfig(), lambda *_: ["ssh"], process_birth=birth, terminate_pid=terminate
    )
    with pytest.raises(OSError, match="identity"):
        manager.stop_locked(tmp_path)
    birth.assert_not_called()
    terminate.assert_not_called()
    assert marker.read_text() == raw


def test_failed_bind_survives_cleanup_callback_errors(tmp_path: Path) -> None:
    proc = Mock(pid=100, stdout=io.BytesIO(b"not ready\n"))
    proc.poll.return_value = None
    proc.terminate.side_effect = RuntimeError("terminate failed")
    proc.wait.side_effect = subprocess.TimeoutExpired(["ssh"], 1)
    proc.stderr.close.side_effect = RuntimeError("close failed")
    birth = Mock(side_effect=RuntimeError("identity lookup failed"))
    terminate = Mock()
    manager = _transport.ReverseTunnelManager(
        remote.RemoteConfig(),
        lambda *_: ["ssh"],
        launcher=lambda _: proc,
        process_birth=birth,
        terminate_pid=terminate,
    )
    with pytest.raises(OSError, match="failed to bind"):
        manager.ensure(tmp_path, "lab", 22, (8001,))
    birth.assert_called_once_with(proc.pid)
    proc.kill.assert_called_once()
    assert not (tmp_path / "tunnel.json").exists()
    proc.poll.return_value = 0
    manager.stop_locked(tmp_path)
    terminate.assert_not_called()


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (RuntimeError, OSError),
        (TimeoutError, TimeoutError),
        (_process.ControlNotStarted, _process.ControlNotStarted),
    ],
)
def test_lifecycle_errors_hide_runner_argv(raised: type[Exception], expected: type[OSError]) -> None:
    argv = ["control", "private-argument"]
    with pytest.raises(expected) as error:
        remote.invoke("ssh_control", Mock(side_effect=raised(repr(argv))), argv, timeout=2)
    assert error.value.__suppress_context__
    assert argv[1] not in "".join(traceback.format_exception(error.value))


def test_runtime_error_during_power_on_is_uncertain(tmp_path: Path) -> None:
    def runner(
        argv: list[str], *, input: str | None = None, timeout: float | None
    ) -> subprocess.CompletedProcess[str]:
        raise RuntimeError(repr(argv))

    with pytest.raises(PendingVerify) as error:
        _launch(_managed(tmp_path, runner))
    assert "private-argument" not in error.value.detail
    assert (tmp_path / "d/1/uncertain").exists() and (tmp_path / "d/1/powering_on").exists()


@pytest.mark.parametrize(
    ("rc", "kill_error"),
    [(0, None), (7, None), (7, ProcessLookupError), (7, PermissionError)],
)
def test_failed_posix_lifecycle_retires_residual_group(
    monkeypatch: pytest.MonkeyPatch, rc: int, kill_error: type[OSError] | None
) -> None:
    proc = Mock(pid=2323, stdout=io.BytesIO(), returncode=rc)
    proc.communicate.return_value = (b"result", None)
    launch, killpg = Mock(return_value=proc), Mock(side_effect=kill_error)
    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(_process, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(_process, "os", SimpleNamespace(killpg=killpg))
    monkeypatch.setattr(_process, "signal", SimpleNamespace(SIGKILL=9))
    result = _process.run_control(["control"], timeout=2)
    assert result.returncode == rc and result.stdout == "result"
    assert launch.call_args.kwargs["start_new_session"] and proc.stdout.closed
    if rc:
        killpg.assert_called_once_with(proc.pid, 9)
    else:
        killpg.assert_not_called()
