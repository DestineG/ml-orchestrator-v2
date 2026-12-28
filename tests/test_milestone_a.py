"""Device health, lost launch ACKs and generation fences."""

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest
from remote_runtime import interpreter, native_windows, remote_script
from test_acquire_backoff import Clock
from test_astra_regressions import CapturingCloud
from test_e2e_chaos_stress import publish, until
from test_m2_backends_wf_mcp import assignment
from test_parity_m1 import Sessions

from ml_orch_v2.adapters import health, remote
from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.compute_local import LocalProcessCompute
from ml_orch_v2.adapters.compute_slurm import SlurmAdapter
from ml_orch_v2.adapters.compute_ssh import SSHAdapter
from ml_orch_v2.master import DEV, TASK, LocalMaster
from ml_orch_v2.types import Budget, Grant, HealthResult, PendingVerify, TaskSpec, WarmHandoffUnstarted


def setup(tmp_path, cap=3):
    cloud = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    clock = Clock()
    m = LocalMaster(tmp_path, {"mock": cloud}, clock=clock)
    m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}, max_retries_per_run=cap))
    t = m.submit("g", TaskSpec(("train",), keep_warm_s=90))
    return m, cloud, clock, t


@pytest.mark.parametrize("code,healthy,deep", [(0, True, False), (1, True, True), (2, False, True)])
def test_health_separate_from_exit(tmp_path, monkeypatch, code, healthy, deep):
    m, c, _, t = setup(tmp_path)
    did = t["device_lease"]
    publish(c.assignment, "terminal", exit_code=code)
    c.allocations[did] = "finished"
    calls = []

    def check(device, **kw):
        calls.append(kw["deep"])
        return HealthResult(healthy)

    monkeypatch.setattr(c, "health_check", check)
    m.reconcile()
    assert calls == [deep]
    assert json.loads(m.db.one(DEV, did)["health_json"])["healthy"] is healthy
    assert m.status(t["run"])["device_released"] is not healthy
    if healthy:
        new = m.submit("g", TaskSpec(("next",), duration_s=30, reuse_policy="require"))
        assert new["generation"] == 2 and new["device_lease"] == did
        m.revoke("g")
    else:
        assert m.status(t["run"])["reason"] == "DEVICE_UNHEALTHY"


def test_revoke_during_health(tmp_path, monkeypatch):
    m, c, _, t = setup(tmp_path)
    started, go = Event(), Event()

    def check(*a, **kw):
        started.set()
        assert go.wait(5)
        return HealthResult(True)

    monkeypatch.setattr(c, "health_check", check)
    c.allocations[t["device_lease"]] = "finished"
    publish(c.assignment, "terminal", exit_code=1)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(m.reconcile)
        try:
            assert started.wait(3)
            assert m.db.one(TASK, t["run"])["phase"] == "finalizing"
            m.revoke("g")
        finally:
            go.set()
        future.result()
    assert not m.leases() and m.status(t["run"])["reason"] == "GRANT_REVOKED"


@pytest.mark.parametrize("pending,cap", [(False, 1), (True, 1), (True, 0)])
def test_aborted_handoff_recovery(tmp_path, monkeypatch, pending, cap):
    m, c, clock, t = setup(tmp_path, cap)
    did = t["device_lease"]
    c.allocations[did] = "finished"
    publish(c.assignment, "terminal", exit_code=0)
    m.reconcile()
    real = c.ensure
    calls = []

    def attempt(d, s, *args):
        calls.append(s.fence)
        if len(calls) == 1:
            c.allocations[d] = "unstarted"
            if pending:
                raise PendingVerify()
            assert c.abort_unstarted(d, 2)
            raise WarmHandoffUnstarted()
        return real(d, s, *args)

    monkeypatch.setattr(c, "ensure", attempt)
    run = m.submit("g", TaskSpec(("train",), duration_s=10, reuse_policy="require"))["run"]
    m.reconcile()
    q = m.status(run)
    if cap:
        assert q["reason"] == "HANDOFF_RETRY" and q["next_attempt_at"] == clock.now + 2
        clock.now += 2
        m.reconcile()
        assert len(calls) == 1
        m.reconcile(dispatch_due=True)
        assert m.status(run)["generation"] == 3 and len(calls) == 2
    else:
        assert q["phase"] == "ended"
    m.revoke("g")


def test_probe_visibility_fail_closed(tmp_path, monkeypatch):
    calls = []

    def run(cmd, **opts):
        calls.append(cmd)
        assert opts["timeout"] == 8 and "creationflags" in opts
        assert opts["env"]["CUDA_VISIBLE_DEVICES"] == "3"
        return subprocess.CompletedProcess(cmd, 0, "3, NVIDIA L4" if len(calls) == 1 else "")

    monkeypatch.setattr(subprocess, "run", run)
    (tmp_path / "d").mkdir()
    local = LocalProcessCompute(tmp_path, gpus=(3,), hardware="L4")
    for h in ("cpu", "v6e1"):
        assert local.health_check("d", hardware=h, deep=True).gpu_ok is None
    assert LocalProcessCompute(tmp_path, hardware="L4", gpus=()).health_check("d").gpu_ok is False
    assert local.health_check("d", deep=True).healthy
    assert calls[0][-2:] == ["-i", "3"] and "cuCtxDestroy_v2" in calls[1][-1]
    assert not local.health_check("d").healthy
    for output in ("ERR!", "No devices were found"):
        monkeypatch.setattr(
            subprocess, "run", lambda *a, output=output, **kw: subprocess.CompletedProcess([], 0, output)
        )
        assert not local.health_check("d").healthy

    def timeout(*a, **kw):
        raise subprocess.TimeoutExpired("probe", 8)

    monkeypatch.setattr(subprocess, "run", timeout)
    assert not local.health_check("d").healthy


def test_remote_health_and_missing_active_marker(tmp_path):
    commands = Sessions()
    commands.sessions.add("orch-d")
    backend = ColabAdapter(root=tmp_path, runner=commands)
    slot = tmp_path / "d" / "2"
    slot.mkdir(parents=True)
    assert backend.inspect("d")[0].state == "running"
    assert backend.health_check("d", hardware="T4").healthy
    commands.sessions.clear()
    assert not backend.health_check("d", hardware="T4").healthy
    slurm = SlurmAdapter("cpu", 8, 10, root=tmp_path, gpu_count=0, runner=commands, reusable=True)
    base = tmp_path / "d" / "1"
    base.mkdir()
    (base / "active").write_text("123")
    assert slurm.health_check("d").healthy
    assert "--overlap" in commands.calls_for("srun")[0][0]
    assert not SlurmAdapter("cpu", 8, 10, root=tmp_path).health_check("d").healthy
    assert not health.result("[0,null]", 1).healthy


def test_ssh_retry_gate(tmp_path, monkeypatch):
    delays = []
    monkeypatch.setattr(remote.time, "sleep", delays.append)
    slot = tmp_path / "d1" / "2"
    slot.mkdir(parents=True)
    replies = iter([255, 255, 0, 1])

    def runner(argv, **kw):
        return subprocess.CompletedProcess(argv, next(replies), "finished")

    ssh = SSHAdapter("host", (), "cpu", 8, 9, root=tmp_path, runner=runner)
    assert ssh.state(slot) == "finished"
    with pytest.raises(OSError):
        ssh.state(slot)
    assert delays == [2, 4]
    (slot.parent / "release").touch()
    with pytest.raises(OSError):
        ssh.execute("d1", "", retry=True, deadline=time.time() + 10)


def test_linux_bootstrap_replay_and_dead_fence(tmp_path, monkeypatch):
    python = interpreter(tmp_path)

    def linux(source):
        return subprocess.run(
            [*python, "-I", "-"],
            cwd=tmp_path,
            check=False,
            errors="replace",
            input=remote_script(python, source),
            text=True,
            capture_output=True,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    root = linux("from pathlib import Path;print(Path.cwd().as_posix())").stdout.strip()
    if native_windows(python):
        assert root == tmp_path.as_posix()
    else:
        assert root.startswith("/")
    calls = []

    def runner(argv, *, input, timeout):
        calls.append(input)
        if len(calls) == 1:
            return subprocess.CompletedProcess(argv, 255)
        reply = linux(input)
        assert reply.returncode == 0, reply.stderr
        if len(calls) == 2:
            return subprocess.CompletedProcess(argv, 255)
        assert reply.stdout.strip() == "ALREADY_STARTED"
        return reply

    ssh = SSHAdapter(
        "host", (), "cpu", 8, 10, root=tmp_path / "local", remote_root=root + "/slots", runner=runner
    )
    slot = ssh.root / "d1" / "2"
    slot.mkdir(parents=True)
    spec = replace(
        assignment(ssh.offer),
        fence="d1:2:t",
        task=TaskSpec(
            (
                sys.executable if native_windows(python) else "python3",
                "-c",
                f"from pathlib import Path; p=Path('{root}/calls'); p.write_text(p.read_text()+'x' if p.exists() else 'x')",
            )
        ),
    )
    plan = spec.access_plan["stores"][0]
    plan.pop("access_token")
    plan["namespace"] = root + "/outputs"
    # Exercise replay after the local claim, as in SSHAdapter.ensure().
    (slot / "task").write_text(spec.fence)
    (ssh.root / "owner").write_text(spec.fence)
    monkeypatch.setattr(remote.time, "sleep", lambda _: None)
    ssh.start(slot, spec, time.time() + 60)
    monkeypatch.undo()
    actual = tmp_path / "slots" / "d1" / "2"
    until(lambda: (actual / "clean").exists())
    assert len(calls) == 3 and (tmp_path / "calls").read_text() == "x"
    assert linux(calls[0]).stdout.strip() == "ALREADY_STARTED"
    (actual / "clean").unlink()
    assert linux(calls[0]).returncode == 3
    assert (tmp_path / "calls").read_text() == "x"
