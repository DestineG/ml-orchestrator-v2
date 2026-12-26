import ast
import ctypes
import json
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from ml_orch_v2.adapters.remote import write_marker
from ml_orch_v2.agent import node_agent
from ml_orch_v2.db import SCHEMA, Database
from ml_orch_v2.diagnostics import Diagnostics, clean


def test_schema_and_repeatable_upgrade(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(SCHEMA)
        for table, expected in (
            ("device_leases", "health_json health_checked_at handoff_until release_rev cleanup_pending"),
            (
                "task_leases",
                "verify_until status_json refreshed_at remote_ts token_expiries_json deadline_changed",
            ),
            ("run_acquisitions", "retry_not_before"),
        ):
            # Exercise initialization from the previous schema too.
            for name in expected.split():
                conn.execute(f"ALTER TABLE {table} DROP COLUMN {name}")
        conn.execute("""INSERT INTO grants(grant_id,name,budgets_json,allowed_compute_json,
            readonly_roots_json,managed_output_prefix,created_at) VALUES('g','g','{}','[]','[]','out',0)""")
        conn.execute("""INSERT INTO run_acquisitions(run_id,grant_id,request_hash,spec_json,root_run_id,
            state,started_at,acquire_by) VALUES('r','g','h','{}','r','waiting_capacity',0,1)""")
        conn.execute("""INSERT INTO device_leases(device_lease_id,grant_id,provider_id,ownership,
            phase,spec_requested_json,create_by,stop_by,created_at)
            VALUES('d','g','p','ephemeral','active','{}',0,1,0)""")
    db = Database(path)
    assert db.one("SELECT retry_not_before FROM run_acquisitions")["retry_not_before"] == 0
    with db.transaction() as conn:
        conn.execute("UPDATE device_leases SET release_requested=1,device_released=1")
        conn.execute("UPDATE run_acquisitions SET retry_not_before=8")
    db = Database(path)
    assert db.one("SELECT retry_not_before FROM run_acquisitions")["retry_not_before"] == 8
    with db.transaction() as conn:
        assert conn.execute("SELECT release_rev FROM device_leases").fetchone()[0] == 1
        conn.execute("UPDATE device_leases SET cleanup_pending=1")
        assert conn.execute("SELECT release_rev FROM device_leases").fetchone()[0] == 2
    db.event("bad_payload", {}, data=object())
    assert Diagnostics(tmp_path, {}).diagnose(db, "r")["dropped_audit_events"] == 1


def test_failed_connection_setup_closes_handle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    conn = MagicMock()
    conn.executescript.side_effect = sqlite3.OperationalError("pragma failure")
    monkeypatch.setattr(sqlite3, "connect", MagicMock(return_value=conn))
    with pytest.raises(sqlite3.OperationalError, match="pragma failure"):
        Database(tmp_path / "state.db")
    conn.close.assert_called_once_with()


def test_locked_audit_drops_quickly_without_touching_writer(tmp_path: Path) -> None:
    db = Database(tmp_path / "state.db")
    with db.transaction() as writer:
        assert writer.execute("PRAGMA busy_timeout").fetchone()[0] == 10000
        start = time.monotonic()
        db.event("contended", {})
        assert time.monotonic() - start < 1.0
        assert writer.in_transaction
    db.event("available", {})
    assert db.dropped_events == 1
    assert [row["event_type"] for row in db.events()] == ["available"]


def test_marker_temp_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker = tmp_path / "active"
    write_marker(marker, "old")
    with pytest.raises(UnicodeEncodeError):
        write_marker(marker, "\ud800")
    monkeypatch.setattr(Path, "replace", MagicMock(side_effect=PermissionError))
    with pytest.raises(PermissionError):
        write_marker(marker, "new")
    assert list(tmp_path.iterdir()) == [marker]
    assert marker.read_text() == "old"


def test_provider_diagnostics_allowlist() -> None:
    for code in (
        "PROVIDER_RATE_LIMITED",
        "HARDWARE_INELIGIBLE",
        "PROVIDER_AUTH_ERROR",
        "WARM_DEVICE_UNAVAILABLE",
        "NO_COMPATIBLE_ACCESS",
        "TRANSIENT_IO",
    ):
        assert clean({"op": "autodl", "error_code": code, "detail": "private"}) == {
            "op": "autodl",
            "error_code": code,
        }
    assert clean({"op": "unknown", "error_code": "unknown"}) == {}


def test_standalone_python_38_syntax() -> None:
    tree = ast.parse(Path(node_agent.__file__).read_text(encoding="utf8"), feature_version=(3, 8))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not node.level and not (node.module or "").startswith("ml_orch_v2")
        elif isinstance(node, ast.Import):
            assert not any(alias.name.startswith("ml_orch_v2") for alias in node.names)


def test_oversized_checkpoint_cannot_supersede_valid_sequence(tmp_path: Path) -> None:
    sent: list[int] = []
    queue = node_agent.Checkpoints(lambda seq, _: sent.append(seq))
    try:
        for seq in (0, 2**63, 10**100, 2**63 - 1):
            queue.offer(seq, tmp_path)
    finally:
        queue.finish()
    assert sent == [2**63 - 1]
    assert queue.high == 2**63 - 1 and queue.superseded == 0


@pytest.fixture
def supervisor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> node_agent.Agent:
    agent = node_agent.Agent(
        {
            "task": {
                "command": [sys.executable, "-IS", "-c", "raise SystemExit(7)"],
                "required_outputs": [],
            },
            "stop_by": time.time() + 60,
            "fence": "d:1:t",
            "access_plan": {
                "stores": [{"driver": "posix", "namespace": str(tmp_path / "out"), "reads": []}]
            },
        },
        tmp_path / "1",
    )
    monkeypatch.setattr(node_agent._local, "agent", agent, raising=False)
    monkeypatch.setattr(agent, "guard", lambda: None)
    monkeypatch.setattr(agent, "monitor", lambda: None)
    return agent


@pytest.mark.parametrize("phase", ["download", "launch", "run", None])
def test_terminal_distinguishes_startup_failure_from_exit(
    supervisor: node_agent.Agent, tmp_path: Path, phase: str | None
) -> None:
    if phase == "download":
        supervisor.target["reads"] = [
            {"dir": "inputs", "name": "missing", "uri": str(tmp_path / "missing"), "size_bytes": 1}
        ]
    elif phase == "launch":
        supervisor.spec["command"] = [str(tmp_path / "missing-program")]
    elif phase == "run":
        supervisor.spec["command"] = [sys.executable, "-IS", "-c", "import time; time.sleep(5)"]
        (supervisor.root / "ckpt/ready").rmdir()
    supervisor.run()
    receipt = json.loads((tmp_path / "out/terminal.json").read_bytes())
    assert receipt["trainer_started"] is (phase in ("run", None))
    assert receipt["failure_phase"] == phase
    assert receipt["exit_code"] == (7 if phase is None else None)
    last = receipt["diag"]["black_box"][-1]
    if phase:
        assert last == {"op": phase, "error_code": "FAILED"}
        assert "missing" not in receipt["tail"]
    else:
        assert last == {"op": "run", "error_code": "EXIT", "rc": 7}


def test_proxy_and_serialization_gaps(
    supervisor: node_agent.Agent, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(node_agent, "proxy_bypass", MagicMock(side_effect=OSError("private")))
    monkeypatch.setattr(node_agent, "getproxies", lambda: {"https": "http://proxy.invalid"})
    assert node_agent._resolve_proxy("https", "example.invalid") == "http://proxy.invalid"
    with monkeypatch.context() as patch:
        patch.setattr(supervisor, "summary", lambda *_: {"bad": object()})
        supervisor.publish("status")
        assert "diag" not in json.loads((tmp_path / "out/status.json").read_bytes())
    supervisor.publish("terminal", exit_code=0)
    raw = (tmp_path / "out/terminal.json").read_bytes()
    assert b"private" not in raw
    assert clean(json.loads(raw)["diag"])["transfer"]["diagnostic_gaps"] == 2


@pytest.mark.parametrize("legacy", [True, False])
def test_linux_exec_failure_channel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy: bool
) -> None:
    leader = MagicMock(pid=12)
    leader.stdout.read.return_value = b"1"
    wrapper = MagicMock()
    command = ["missing-program", "--arg"]
    libc = MagicMock()
    libc.prctl.return_value = 0
    execvpe = MagicMock(side_effect=FileNotFoundError)
    setpgid = MagicMock()

    def popen(argv: list[str], **kwargs: Any) -> MagicMock:
        if "pass_fds" not in kwargs:
            return leader
        assert kwargs["pass_fds"] == (int(argv[4]),)
        if not legacy:
            assert kwargs["process_group"] == leader.pid
        with monkeypatch.context() as patch:
            patch.setattr(ctypes, "CDLL", lambda _: libc)
            patch.setattr(os, "getppid", os.getpid)
            patch.setattr(os, "execvpe", execvpe)
            patch.setattr(os, "setpgid", setpgid, raising=False)
            patch.setattr(sys, "argv", argv[2:3] + argv[4:])
            with pytest.raises(FileNotFoundError):
                exec(argv[3], {})  # noqa: S102 - exercise our wrapper with mocked process calls
        return wrapper

    monkeypatch.setattr(sys, "platform", "linux")
    if legacy:
        monkeypatch.setattr(sys, "version_info", (3, 8))
    monkeypatch.setattr(node_agent, "Popen", popen)
    with pytest.raises(OSError, match="exec failed"):
        node_agent.launch(command, tmp_path / "sandbox", {})
    libc.prctl.assert_called_once_with(1, 9, 0, 0, 0)
    if legacy:
        setpgid.assert_called_once_with(0, leader.pid)
    execvpe.assert_called_once_with(command[0], command, os.environ)
    leader.stdin.close.assert_called_once()
    leader.wait.assert_called_once()
    wrapper.kill.assert_called_once()


@pytest.mark.parametrize("failure", ["assign", "terminate", None])
def test_job_handle_closed_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None
) -> None:
    kernel = MagicMock()
    kernel.CreateJobObjectW.return_value = 7
    kernel.AssignProcessToJobObject.return_value = failure != "assign"
    proc = MagicMock(_handle=2, pid=123)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", lambda _: kernel, raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 512, raising=False)
    monkeypatch.setattr(node_agent, "Popen", MagicMock(return_value=proc))
    if failure == "assign":
        with pytest.raises(OSError, match="assignment"):
            node_agent.launch(["train"], tmp_path / "sandbox", {})
        proc.kill.assert_called_once_with()
    else:
        _, kill = node_agent.launch(["train"], tmp_path / "sandbox", {})
        if failure == "terminate":
            kernel.TerminateJobObject.side_effect = OSError("terminate")
            with pytest.raises(OSError, match="terminate"):
                kill()
        kill()
        kill()
    kernel.CloseHandle.assert_called_once()
