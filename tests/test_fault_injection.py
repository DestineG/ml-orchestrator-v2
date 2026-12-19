import json
import subprocess
import sys
import threading
import time
from contextlib import closing
from dataclasses import replace

import pytest

from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.storage_local import LocalFSStorage
from ml_orch_v2.master import DEV, LocalMaster, costs
from ml_orch_v2.types import Budget, Grant, HardwareNeeds, ReleaseResult, TaskSpec

SPEC = TaskSpec(("fake",))


@pytest.fixture
def cloud(tmp_path):
    backend = MockCloudCompute(tmp_path / "provider")
    with closing(LocalMaster(tmp_path, {"mock": backend})) as m:
        m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget(20)}))
        yield m, backend


def test_mlo01_fast_fail_64kib_exit(tmp_path):
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g"))
        cmd = (sys.executable, "-c", "import sys;sys.stderr.write('X'*100000+'ERROR');sys.exit(17)")
        task = m.wait(m.submit("g", TaskSpec(cmd, duration_s=10))["run"])
        receipt = json.loads(m.fetch(task["run"], task["receipt"]))
        assert receipt["tail"] == "X" * (65536 - 5) + "ERROR"
        assert receipt["exit_code"] == 17 and not task["log_gap"]
        assert "memory" in receipt and task["device_released"]


@pytest.mark.parametrize("fault", ["lost", "poweroff", "oom"])
def test_mlo01_loss_explicit_gap(cloud, fault):
    m, backend = cloud
    backend.faults["H100"] = fault
    task = m.wait(m.submit("g", SPEC)["run"])
    assert task["task_result"] == "lost" and task["log_gap"] and not task["receipt"]
    assert task["reason"] == ("OOM" if fault == "oom" else "AGENT_LOST")
    assert task["device_released"]


def test_mlo02_09_release_first_no_audit_or_ack_dependency(cloud, monkeypatch):
    m, backend = cloud
    backend.faults["H100"] = "running"
    t = m.submit("g", SPEC)
    t["device_lease"]
    calls = []

    def release(device, ref):
        calls.append(m.db.one(DEV, device)["release_requested"])
        if len(calls) == 1:
            raise OSError("backend down")
        return ReleaseResult(True)

    monkeypatch.setattr(backend, "release", release)

    def inspect_after_release(did=None):
        assert did is None and calls == [1, 1], "stop must precede inventory"
        return []

    monkeypatch.setattr(backend, "inspect", inspect_after_release)
    with m.db.transaction() as c:
        c.execute("DROP TABLE events")
    assert not m.stop(t["run"])
    assert m.status(t["run"])["task_result"] == "stopped"
    assert not m.status(t["run"])["device_released"]
    m.reconcile()
    assert calls == [1, 1] and m.status(t["run"])["device_released"]


def test_mlo08_503_fallback_fixed_l4_rate(cloud):
    m, backend = cloud
    backend.faults.update(H100="503", A100="503", L4="running")
    t = m.submit("g", replace(SPEC, needs=HardwareNeeds(("H100", "A100", "L4"))))
    assert t["phase"] == "running"
    assert len(m.leases()) == 1
    d = m.leases()[0]
    assert d["rate_per_hour"] == 1 and json.loads(d["spec_actual_json"])["ram_gb"] == 24
    assert (
        len(m.db.rows("SELECT * FROM device_leases WHERE device_released AND backend_ref IS NULL")) == 2
    )
    with m.db.transaction() as c:
        assert costs(c, "g", "CU") == (0, 1)


def test_mlo08_pending_visibility_expiry_returns_budget(cloud):
    m, backend = cloud
    backend.faults["H100"] = "pending"
    t = m.submit("g", replace(SPEC, create_timeout_s=0.05))
    assert t["phase"] == "acquiring"
    d = m.leases()[0]
    limit = d["create_by"] + d["visibility_grace_s"]
    m.reconcile(limit - 1)
    assert len(m.leases()) == 1
    time.sleep(0.06)
    m.reconcile(limit + 1)
    assert not m.leases()
    assert m.status(t["run"])["reason"] == "CREATE_EXPIRED"
    with m.db.transaction() as c:
        assert costs(c, "g", "CU") == (0, 0)


def test_mlo08_late_create_after_stop_gets_reaped(cloud):
    m, backend = cloud
    backend.faults["H100"] = "pending"
    t = m.submit("g", SPEC)
    assert not m.stop(t["run"])
    backend.late_create(t["device_lease"])
    m.reconcile()
    assert m.status(t["run"])["device_released"] and not backend.inspect()


def test_mlo08_stop_racing_ensure_return(cloud, monkeypatch):
    m, backend = cloud
    backend.faults["H100"] = "running"
    ensure = backend.ensure

    def delayed(d, s, *args):
        assert m.release(d)
        return ensure(d, s, *args)

    monkeypatch.setattr(backend, "ensure", delayed)
    t = m.submit("g", SPEC)
    assert t["device_released"] and t["task_result"] == "stopped"
    assert not backend.inspect() and not m.leases()


def test_mlo08_pending_becomes_visible_without_second_ensure(cloud):
    m, backend = cloud
    backend.faults["H100"] = "pending"
    t = m.submit("g", SPEC)
    backend.late_create(t["device_lease"])
    m.reconcile()
    assert m.status(t["run"])["phase"] == "running"
    assert len(m.leases()) == 1


class Blocked(LocalFSStorage):
    def __init__(self):
        self.started = threading.Event()
        self.unblock = threading.Event()
        self.tries = 0

    def put(self, namespace, kind, seq, name, stream, size_bytes=None, on_ack=None):
        if kind == "checkpoint":
            self.tries += 1
            if self.tries == 1:
                self.started.set()
                self.unblock.wait(5)
        return super().put(namespace, kind, seq, name, stream, size_bytes, on_ack)


@pytest.mark.parametrize("stop", [False, True])
def test_mlo11_stall_retry_no_stop_and_release_priority(tmp_path, stop):
    storage = Blocked()
    script = """
import os,time,pathlib
f=pathlib.Path(os.environ['ML_CKPT_DIR'])/'ready/1'
f.write_bytes(b'checkpoint')
time.sleep(1.2)
assert not pathlib.Path(os.environ['ML_STOP_FILE']).exists()
"""
    with closing(LocalMaster(tmp_path, storage=storage)) as m:
        m.create_grant(Grant("g"))
        t = m.submit("g", TaskSpec((sys.executable, "-c", script), stall_timeout_s=0.2, duration_s=10))
        try:
            assert storage.started.wait(3)
            if stop:
                m.stop(t["run"])
                deadline = time.monotonic() + 3
                while m.leases() and time.monotonic() < deadline:
                    time.sleep(0.05)
                    m.reconcile()
                assert not m.leases() and m.status(t["run"])["task_result"] == "stopped"
            else:
                result = m.wait(t["run"])
                assert result["task_result"] == "succeeded"
                assert result["checkpoint"] and storage.tries == 2
        finally:
            storage.unblock.set()


def test_mlo01_receipt_bypasses_blocked_checkpoint(tmp_path):
    storage = Blocked()
    cmd = (
        sys.executable,
        "-c",
        "import os,pathlib,time; (pathlib.Path(os.environ['ML_CKPT_DIR'])/'ready/1').write_bytes(b'x');time.sleep(.4);raise SystemExit(3)",
    )
    with closing(LocalMaster(tmp_path, storage=storage)) as m:
        m.create_grant(Grant("g"))
        t = m.submit("g", TaskSpec(cmd, duration_s=10))
        try:
            assert storage.started.wait(3)
            deadline = time.monotonic() + 1.5
            while not m.status(t["run"])["receipt"] and time.monotonic() < deadline:
                time.sleep(0.02)
            assert m.status(t["run"])["exit_code"] == 3
            assert not m.status(t["run"])["checkpoint"]
        finally:
            storage.unblock.set()
        assert m.wait(t["run"])["task_result"] == "failed"


def test_independent_agent_deadline_without_proxy(tmp_path):
    m = LocalMaster(tmp_path)
    m.create_grant(Grant("g"))
    t = m.submit(
        "g",
        TaskSpec(
            (sys.executable, "-c", "import time; time.sleep(30)"), duration_s=1, receipt_grace_s=0.5
        ),
    )
    proc = next(iter(m.compute["local"].children.values()))
    m.close()
    proc.wait(timeout=5)
    m.reconcile()
    assert m.status(t["run"])["device_released"]


@pytest.mark.parametrize("master_timeout,override", [(180, None), (3, None), (5, 2)])
def test_missing_heartbeats_override_running_backend(tmp_path, master_timeout, override):
    backend = MockCloudCompute(tmp_path / "mock", {"H100": "running"})
    with closing(LocalMaster(tmp_path, {"mock": backend}, heartbeat_timeout_s=master_timeout)) as m:
        m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
        t = m.submit("g", replace(SPEC, heartbeat_timeout_s=override))
        started = m.db.one("SELECT started_at FROM task_leases")["started_at"]
        timeout = override or master_timeout
        m.reconcile(started + timeout)
        assert m.status(t["run"])["phase"] == "running"
        with m.db.transaction() as c:
            c.execute("UPDATE task_leases SET last_heartbeat_at=?", (started + 1,))
        m.reconcile(started + timeout + 1)
        assert backend.inspect()[0].state == "running"
        assert m.status(t["run"])["phase"] == "running"
        m.reconcile(started + timeout + 1.1)
        end = m.status(t["run"])
        assert (end["task_result"], end["reason"], end["device_released"]) == (
            "lost",
            "AGENT_LOST",
            True,
        )
        assert not backend.inspect()


def test_final_checkpoint_drains_past_two_seconds(tmp_path):
    storage = Blocked()
    cmd = (
        sys.executable,
        "-c",
        "import os,pathlib; (pathlib.Path(os.environ['ML_CKPT_DIR'])/'ready/1').write_bytes(b'final')",
    )
    with closing(LocalMaster(tmp_path, storage=storage)) as m:
        m.create_grant(Grant("g"))
        run = m.submit("g", TaskSpec(cmd, duration_s=10))["run"]
        try:
            assert storage.started.wait(3)
            time.sleep(2.3)
            m.reconcile()
            assert m.status(run)["phase"] == "finalizing"
        finally:
            storage.unblock.set()
        result = m.wait(run)
        assert m.fetch(run, result["checkpoint"]) == b"final"


def test_graceful_stop_file_precedes_deadline(tmp_path):
    script = """
import os,time,pathlib
f=pathlib.Path(os.environ["ML_STOP_FILE"])
assert f.name=="STOP" and f.parent.name=="control" and f.parent!=pathlib.Path.cwd()
while not f.exists(): time.sleep(.02)
print(time.time())
"""
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g"))
        run = m.submit("g", TaskSpec((sys.executable, "-c", script), duration_s=3, graceful_stop_s=1.5))
        deadline = m.db.one(DEV, run["device_lease"])["stop_by"]
        result = m.wait(run["run"])
        assert result["task_result"] == "succeeded"
        assert 0.4 < deadline - float(m.logs(run["run"])["tail"]) <= 1.6


def test_deadline_kill_and_receipt_retry(tmp_path, monkeypatch):
    storage = LocalFSStorage()
    put = storage.put
    attempts = []

    def flaky(ns, kind, *args):
        if kind == "receipt":
            attempts.append(time.time())
            if len(attempts) < 3:
                raise OSError("retry")
        return put(ns, kind, *args)

    monkeypatch.setattr(storage, "put", flaky)
    with closing(LocalMaster(tmp_path, storage=storage)) as m:
        m.create_grant(Grant("g"))
        run = m.submit(
            "g",
            TaskSpec(
                (sys.executable, "-c", "import time;time.sleep(30)"), duration_s=1.5, receipt_grace_s=3
            ),
        )
        result = m.wait(run["run"])
        assert len(attempts) == 3 and attempts[0] >= m.db.one(DEV, run["device_lease"])["stop_by"]
        assert result["receipt"] and result["exit_code"] != 0 and result["device_released"]


def test_release_terminates_wedged_local_supervisor(tmp_path):
    from ml_orch_v2.adapters.compute_local import LocalProcessCompute

    provider = LocalProcessCompute(tmp_path)
    slot = tmp_path / "d" / "1"
    slot.mkdir(parents=True)
    with subprocess.Popen([sys.executable, "-c", "import time;time.sleep(20)"]) as child:
        provider.children[slot] = child
        try:
            assert provider.release("d").clean
            assert child.poll() is not None
        finally:
            if child.poll() is None:
                child.kill()


def test_heartbeat_arriving_during_reconciliation_prevents_false_loss(cloud, monkeypatch):
    master, backend = cloud
    backend.faults["H100"] = "running"
    task = master.submit("g", replace(SPEC, heartbeat_timeout_s=1))
    now = time.time() + 5
    finish = master.finish

    def beat_before_finish(d, state, when, **kwargs):
        assert state == "lost"
        with master.db.transaction() as c:
            c.execute("UPDATE task_leases SET last_heartbeat_at=?", (now,))
        finish(d, state, when, **kwargs)

    monkeypatch.setattr(master, "finish", beat_before_finish)
    master.reconcile(now)
    assert master.status(task["run"])["phase"] == "running"
    assert not master.db.rows("SELECT * FROM events WHERE event_type='reconcile_error'")
    master.stop(task["run"])
