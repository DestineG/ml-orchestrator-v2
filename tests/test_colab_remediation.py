"""Offline Colab regression tests with shared lease files and simulated CLI calls."""

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import pytest
from test_m2_backends_wf_mcp import Commands, assignment

from ml_orch_v2.adapters import remote
from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.master import DEV, LocalMaster
from ml_orch_v2.types import Budget, Grant, HardwareNeeds, PendingVerify, TaskSpec


def test_inspect_locks_out_release_from_fresh_preflight_through_ssh(tmp_path, monkeypatch):
    commands = Commands()
    commands.sessions.add("orch-d1")
    slot = tmp_path / "d1/1"
    slot.mkdir(parents=True)
    (slot / "active").write_text("orch-d1")
    preflight, ssh = Event(), Event()
    allow_ssh, finish_ssh = Event(), Event()
    blocked_at_preflight, blocked_at_ssh = Event(), Event()
    original_lock = remote.lock_agent

    def observe_contention(fd):
        try:
            original_lock(fd)
        except OSError:
            (blocked_at_ssh if ssh.is_set() else blocked_at_preflight).set()
            raise

    monkeypatch.setattr(remote, "lock_agent", observe_contention)

    def inspect_runner(argv, **kwargs):
        result = commands(argv, **kwargs)
        if argv[1] == "sessions" and len(commands.calls_for("colab")) == 2:
            # The first report is inventory. Only the second authorizes the proxy.
            preflight.set()
            assert allow_ssh.wait(5)
        if argv[0] == "ssh":
            ssh.set()
            assert finish_ssh.wait(5)
            assert "orch-d1" in commands.sessions
        return result

    reader = ColabAdapter(root=tmp_path, runner=inspect_runner)
    releaser = ColabAdapter(root=tmp_path, runner=commands)
    with ThreadPoolExecutor(2) as pool:
        reading = pool.submit(reader.inspect, "d1")
        try:
            assert preflight.wait(3)
            releasing = pool.submit(releaser.release, "d1")
            assert blocked_at_preflight.wait(3)
            allow_ssh.set()
            assert ssh.wait(3) and blocked_at_ssh.wait(3)
            assert not commands.done.is_set() and not (slot.parent / "release").exists()
        finally:
            allow_ssh.set()
            finish_ssh.set()
        assert reading.result()[0].state == "running"
        assert releasing.result().clean
    assert "orch-d1" not in commands.sessions
    with pytest.raises(OSError, match="lease cancelled"):
        reader.state(slot)
    assert len(commands.calls_for("ssh")) == 1


def test_release_during_slow_new_cannot_settle_on_empty_inventory(tmp_path, monkeypatch):
    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    commands = Commands()
    commands.sessions.clear()
    creating, resume = Event(), Event()

    def runner(argv, **kwargs):
        if argv[1] == "new":
            creating.set()
            assert resume.wait(5)
        if argv[1] == "sessions" and not commands.sessions:
            return subprocess.CompletedProcess(argv, 0, "No active sessions.", "")
        return commands(argv, **kwargs)

    creator = ColabAdapter(root=tmp_path, runner=runner)
    releaser = ColabAdapter(root=tmp_path, runner=runner)
    spec = assignment(creator.offers(HardwareNeeds())[0])
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(creator.ensure, "d1", spec, now + 480, now + 600)
        try:
            assert creating.wait(3)
            now += 121
            assert not remote.pending(tmp_path / "d1/1")
            assert remote.pending(tmp_path / "d1/1", "starting")
            assert not releaser.release("d1").clean
            assert not (tmp_path / "d1/released").exists()
        finally:
            resume.set()
        assert result.result().backend_ref == "orch-d1"
    assert not commands.calls_for("ssh")
    proof = releaser.release("d1")
    assert proof.clean and not proof.never_created and not commands.sessions


def test_timeout_settles_after_create_expired_with_only_baseline_anonymous(
    tmp_path, http_root, monkeypatch
):
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    root = tmp_path / "slots"
    commands = Commands()
    commands.uncertain = True
    commands.sessions.add("?")

    def runner(argv, **kwargs):
        if argv[1] == "new":
            baseline = root / argv[3].removeprefix("orch-") / "1/baseline"
            assert baseline.read_text() == "endpoint"
        return commands(argv, **kwargs)

    def controller():
        adapter = ColabAdapter(root=root, runner=runner)
        return LocalMaster(tmp_path, {"colab": adapter}, clock=lambda: now)

    with closing(controller()) as first:
        first.create_grant(
            Grant("g", ("colab",), budgets={"CU": Budget(50)}, managed_output_prefix=http_root + "/jobs")
        )
        task = first.submit("g", TaskSpec(("train",), acquire_timeout_s=1000))
        assert task["acquisition_state"] == "pending_verify"
        did = task["device_lease"]

    # Recover in a new process-equivalent controller with an empty memory cache.
    with closing(controller()) as second:
        now += 121
        second.reconcile(now=now)
        lease = second.db.one(DEV, did)
        assert lease["release_reason"] == "CREATE_EXPIRED"
        assert lease["creation_state"] == "NEVER_CREATED" and lease["device_released"]
        assert second.status(task["run"])["phase"] == "waiting_capacity"
        assert "?" in commands.sessions


@pytest.mark.parametrize("extra", ["[?] additional", "[orch-d1] late"])
def test_expired_baseline_cannot_hide_new_endpoints_or_named_lease(tmp_path, monkeypatch, extra):
    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    report = "[?] old"

    def runner(argv, **kwargs):
        if argv[1] == "new":
            raise TimeoutError
        return subprocess.CompletedProcess(argv, 0, report if argv[1] == "sessions" else "", "")

    adapter = ColabAdapter(root=tmp_path, runner=runner)
    with pytest.raises(PendingVerify):
        adapter.ensure("d1", assignment(adapter.offers(HardwareNeeds())[0]), now + 480, now + 600)
    now += 121
    report += "\n" + extra
    proof = adapter.release("d1")
    assert not proof.clean and not proof.never_created
    assert not (tmp_path / "d1/released").exists()


def test_inspect_uses_only_fresh_cache_even_during_blocked_usage(tmp_path, monkeypatch):
    now = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    commands = Commands()
    commands.sessions.add("orch-d1")
    blocked, resume = Event(), Event()
    adapter = ColabAdapter(root=tmp_path, runner=commands, usage_cache_ttl_s=20)
    assert adapter.snapshot() == 1234.5

    def slow_usage():
        assert not blocked.is_set(), "inspect issued another usage query"
        blocked.set()
        assert resume.wait(5)
        return 42

    monkeypatch.setattr(adapter, "usage", slow_usage)
    with ThreadPoolExecutor(2) as pool:
        refresh = pool.submit(adapter.snapshot)
        try:
            assert blocked.wait(3)
            assert pool.submit(adapter.inspect).result(timeout=2)[0].balance == 1234.5
            now += 20
            assert pool.submit(adapter.inspect).result(timeout=2)[0].balance is None
        finally:
            resume.set()
        assert refresh.result() == 42


def test_failed_refresh_never_supplies_stale_balance_to_offers(tmp_path, monkeypatch):
    now = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    adapter = ColabAdapter(root=tmp_path, runner=Commands(), usage_cache_ttl_s=20)
    assert adapter.offers(HardwareNeeds())[0].account_balance == 1234.5

    def offline():
        raise OSError("usage unavailable")

    monkeypatch.setattr(adapter, "usage", offline)
    now += 21
    assert adapter.snapshot() == 1234.5  # Reporting still has a bounded fallback.
    assert adapter.offers(HardwareNeeds())[0].account_balance is None


@pytest.mark.parametrize("reverse", [False, True])
def test_named_creation_ack_and_http_503_remain_ambiguous(tmp_path, reverse):
    out, err = "[colab] Session orch-d1 created", "HTTP 503 Service Unavailable"
    if reverse:
        out, err = err, out

    def runner(argv, **kwargs):
        if argv[1] == "new":
            return subprocess.CompletedProcess(argv, 1, out, err)
        return subprocess.CompletedProcess(argv, 0, "", "")

    adapter = ColabAdapter(root=tmp_path, runner=runner)
    spec = assignment(adapter.offers(HardwareNeeds())[0])
    with pytest.raises(PendingVerify):
        adapter.ensure("d1", spec, time.time() + 60, time.time() + 300)
    assert (tmp_path / "d1/1/uncertain").exists() and not (tmp_path / "d1/1/rejected").exists()
    assert not adapter.release("d1").clean
