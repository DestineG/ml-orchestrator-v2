"""Offline evidence and ordering tests for Colab and attached SSH slots."""

import subprocess
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from test_m2_backends_wf_mcp import Commands, assignment

from ml_orch_v2.adapters import compute_colab, remote
from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.compute_ssh import SSHAdapter
from ml_orch_v2.types import (
    AccountConcurrencyBusy,
    BootstrapFailed,
    CapacityBusy,
    CapacityUnavailable,
    HardwareNeeds,
    PendingVerify,
    ProviderRateLimited,
)


@pytest.mark.parametrize("ttl,limit", [(0, 120), (20, 120), (60, 180)])
def test_failed_usage_refresh_has_bounded_staleness(tmp_path, monkeypatch, ttl, limit):
    now = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    adapter = ColabAdapter(root=tmp_path, runner=Commands(), usage_cache_ttl_s=ttl)
    assert adapter.snapshot() == 1234.5

    def unavailable():
        raise OSError("offline")

    monkeypatch.setattr(adapter, "usage", unavailable)
    now += limit - 1
    assert adapter.snapshot() == 1234.5
    now += 1
    assert adapter.snapshot() is None
    assert adapter.offers(HardwareNeeds())[0].account_balance is None
    assert adapter._cached_balance() is None


@pytest.mark.parametrize("evidence", ["backend_ref", "endpoint", "bare_name", "observed"])
def test_rejected_marker_cannot_hide_late_vm(tmp_path, evidence):
    commands = Commands()
    commands.reject = "H100"

    def runner(argv, **kwargs):
        result = commands(argv, **kwargs)
        if evidence in {"bare_name", "observed"} and argv[1] == "sessions":
            result.stdout = "orch-d1" if "orch-d1" in commands.sessions else ""
        return result

    adapter = ColabAdapter(root=tmp_path, runner=runner)
    spec = assignment(adapter.offers(HardwareNeeds())[0])
    with pytest.raises(CapacityBusy):
        adapter.ensure("d1", spec, time.time() + 60, time.time() + 300)
    rejected = tmp_path / "d1/1/rejected"
    assert rejected.exists()
    if evidence != "backend_ref":
        commands.sessions.add("orch-d1")
    if evidence == "observed":
        assert "d1" in adapter.sessions()
        commands.sessions.remove("orch-d1")
    proof = adapter.release("d1", "orch-d1" if evidence == "backend_ref" else None)
    assert proof.clean and not proof.never_created
    assert not rejected.exists() and "orch-d1" not in commands.sessions
    assert [c[1] for c, _, _ in commands.calls_for("colab")].count("stop") == 1


@pytest.mark.parametrize(
    "report",
    [
        "[ERROR] unavailable",
        "[?] late",
        "Update available: 503",
        "Active sessions (1):",
        "No running sessions found.\n[orch-d1] endpoint",
        "[orch-d1] one\n[orch-d1] two",
    ],
)
def test_ambiguous_release_inventory_vetoes_refusal(tmp_path, report):
    commands = Commands()
    commands.reject = "H100"
    adapter = ColabAdapter(root=tmp_path, runner=commands)
    with pytest.raises(CapacityBusy):
        adapter.ensure(
            "d1", assignment(adapter.offers(HardwareNeeds())[0]), time.time() + 60, time.time() + 300
        )

    def runner(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, report if argv[1] == "sessions" else "", "")

    adapter.runner = runner
    proof = adapter.release("d1")
    assert not proof.clean and not proof.never_created
    assert not (tmp_path / "d1/released").exists()


@pytest.mark.parametrize("timeout,stop,expected", [(120, 300, 120), (30, 300, 30), (120, 45, 45)])
def test_pending_visibility_and_verified_absence(tmp_path, monkeypatch, timeout, stop, expected):
    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    commands = Commands()
    commands.uncertain = True
    adapter = ColabAdapter(root=tmp_path, runner=commands)
    adapter.pending_verify_timeout_s = timeout
    spec = assignment(adapter.offers(HardwareNeeds())[0])
    with pytest.raises(PendingVerify):
        adapter.ensure("d1", spec, now + 250, now + stop)
    assert float((tmp_path / "d1/1/pending").read_text()) == now + expected
    assert not adapter.release("d1").clean
    now += expected + 1
    commands.sessions.add("?")
    assert not adapter.release("d1").clean
    commands.sessions.remove("?")
    proof = adapter.release("d1")
    assert proof.clean and proof.never_created


@pytest.mark.parametrize("phase", ["create", "start"])
def test_inventory_does_not_lose_bootstrap_at_121_seconds(tmp_path, monkeypatch, phase):
    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    commands = Commands()

    def runner(argv, **kwargs):
        result = commands(argv, **kwargs)
        if phase == "create" and argv[1] == "new":
            slow_start()
        return result

    adapter = ColabAdapter(root=tmp_path, runner=runner)
    spec = assignment(adapter.offers(HardwareNeeds())[0])

    def slow_start(*args, **kwargs):
        nonlocal now
        now += 121
        assert adapter.inspect("d1") == []
        assert not (tmp_path / "d1/1/lost").exists()

    if phase == "start":
        monkeypatch.setattr(adapter, "start", slow_start)
    adapter.ensure("d1", spec, now + 480, now + 600)
    assert adapter.inspect("d1")[0].state == "running"


@pytest.mark.parametrize("failure", ["bind", "unstarted", "lost"])
def test_bootstrap_failure_defers_cleanup_to_master(tmp_path, monkeypatch, failure):
    commands = Commands()
    adapter = ColabAdapter(root=tmp_path, runner=commands)
    spec = assignment(adapter.offers(HardwareNeeds())[0])
    attempts = []

    def fail(*args, **kwargs):
        attempts.append(1)
        raise OSError("token=sensitive")

    if failure == "bind":
        spec = replace(spec, bind_access=fail)
    else:
        monkeypatch.setattr(adapter, "start", fail)
        monkeypatch.setattr(adapter, "state", lambda slot: failure)
    with pytest.raises(BootstrapFailed) as exc:
        adapter.ensure("d1", spec, time.time() + 60, time.time() + 300)
    assert "sensitive" not in str(exc.value)
    assert len(attempts) == (2 if failure == "unstarted" else 1)
    assert "orch-d1" in commands.sessions
    assert not (tmp_path / "d1/release").exists()
    assert not (tmp_path / "d1/1/active").exists()
    proof = adapter.release("d1")
    assert proof.clean and not proof.never_created


def test_flight_lock_shared_across_targets_and_bounded(tmp_path):
    account = "..\\acct/name:1"
    a = ColabAdapter(root=tmp_path / "a", billing_account_id=account)
    commands = Commands()
    b = ColabAdapter(
        root=tmp_path / "b", runner=commands, billing_account_id=account, control_timeout_s=0.02
    )
    c = ColabAdapter(root=tmp_path / "b", billing_account_id="acct-name-1")
    assert a._flight_lock == b._flight_lock != c._flight_lock
    assert a._flight_lock.parent == tmp_path / ".account_flight"
    assert "acct" not in a._flight_lock.name
    spec = assignment(b.offers(HardwareNeeds())[0])
    with remote.slot_lock(a._flight_lock), pytest.raises(AccountConcurrencyBusy, match="lock timed out"):
        b.ensure("d1", spec, time.time() + 10, time.time() + 30)
    assert not any(c[1] == "new" for c, _, _ in commands.calls)
    assert b.release("d1").never_created


@pytest.mark.parametrize("change", ["cancel", "release", "create_by", "stop_by", "breaker"])
def test_flight_rechecks_after_lock(tmp_path: Path, monkeypatch, change):
    now = 1000.0
    cancelled = False
    monkeypatch.setattr(time, "time", lambda: now)
    commands = Commands()
    adapter = ColabAdapter(root=tmp_path, runner=commands)
    spec = assignment(adapter.offers(HardwareNeeds())[0])

    @contextmanager
    def acquire(path, *, timeout=None):
        nonlocal now, cancelled
        assert path == adapter._flight_lock and 0 < timeout <= 10
        if change == "cancel":
            cancelled = True
        elif change == "release":
            (tmp_path / "d1/release").touch()
        elif change == "breaker":
            adapter._breaker_until = now + 3600
        else:
            now += 11
        yield

    monkeypatch.setattr(compute_colab, "slot_lock", acquire)
    create_by = now + (30 if change == "stop_by" else 10)
    stop_by = now + (10 if change == "stop_by" else 30)
    expected = ProviderRateLimited if change == "breaker" else CapacityUnavailable
    with remote.transport_guard(lambda: cancelled), pytest.raises(expected):
        adapter.ensure("d1", spec, create_by, stop_by)
    assert [c[1] for c, _, _ in commands.calls] == ["usage"]
    assert not (tmp_path / "d1/1/pending").exists()


def test_preflight_cancellation_stops_assignment(tmp_path):
    calls = Commands()
    cancelled = False

    def runner(argv, **kwargs):
        nonlocal cancelled
        if argv[1] == "sessions":
            cancelled = True
        return calls(argv, **kwargs)

    adapter = ColabAdapter(root=tmp_path, runner=runner)
    spec = assignment(adapter.offers(HardwareNeeds())[0])
    with remote.transport_guard(lambda: cancelled), pytest.raises(CapacityUnavailable):
        adapter.ensure("d1", spec, time.time() + 10, time.time() + 30)
    assert [c[1] for c, _, _ in calls.calls] == ["usage", "sessions"]


def test_failed_attached_ssh_start_never_marks_active_but_cleanup_remains(tmp_path, monkeypatch):
    commands = Commands()
    adapter = SSHAdapter("lab", (0,), "G4", 48, 235, root=tmp_path, runner=commands)

    def fail(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(adapter, "start", fail)
    with pytest.raises(OSError):
        adapter.ensure("d1", assignment(adapter.offer), time.time() + 10, time.time() + 30)
    assert not (tmp_path / "d1/1/active").exists()
    assert adapter.inspect() == []
    assert adapter.release("d1").clean
    _, source, _ = commands.calls_for("ssh")[-1]
    assert "/proc/" in source and "birth" in source and "killpg" in source
