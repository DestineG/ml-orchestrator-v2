"""Round two regression gates for ownership, observation time and verification."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Event

import pytest
from test_e2e_chaos_stress import publish, until
from test_milestone_b import cache, item_for
from test_milestone_c import SPEC, end, setup
from test_parity_m1 import Sessions
from test_redteam_rework import COLD

from ml_orch_v2 import acquisition
from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.compute_local import LocalProcessCompute
from ml_orch_v2.agent import node_agent as agent
from ml_orch_v2.master import DEV, LocalMaster, costs
from ml_orch_v2.types import CapacityUnavailable, HealthResult, PendingVerify, WarmHandoffUnstarted
from ml_orch_v2.workflow import WorkflowEngine


@pytest.mark.parametrize("reason", ["PROBE_UNCERTAIN", "UNREACHABLE", "GPU"])
def test_prefer_loses_warm_claim_during_health(tmp_path, monkeypatch, reason):
    m, c = setup(tmp_path, max_concurrent_devices=2)
    peer = LocalMaster(tmp_path, m.compute, clock=m.clock)
    did = m.submit("g", SPEC)["device_lease"]
    end(m, c, code=0)
    entered, claimed = Event(), Event()

    def stale_health(row):
        assert row["device_lease_id"] == did
        entered.set()
        assert claimed.wait(8)
        assert m._cancelled(did, 1)
        return HealthResult(False, reason)

    monkeypatch.setattr(m, "_health", stale_health)
    releases = []
    release = m.release

    def track(*args, **kwargs):
        releases.append(args)
        return release(*args, **kwargs)

    monkeypatch.setattr(m, "release", track)
    task = replace(SPEC, duration_s=20)
    with ThreadPoolExecutor(1) as pool:
        other = pool.submit(m.submit, "g", task)
        try:
            assert entered.wait(5)
            winner = peer.submit("g", replace(task, reuse_policy="require"))
        finally:
            claimed.set()
        assert other.result()["device_lease"] != did
    assert winner["generation"] == 2 and winner["device_lease"] == did
    assert m.status(winner["run"])["phase"] == "running"
    assert bool(releases) == (reason == "GPU")
    m.revoke("g")


def test_stop_fences_both_warm_ancestor_and_cold_child_before_io(tmp_path):
    m, c = setup(tmp_path, max_concurrent_devices=2)
    first = m.submit("g", replace(SPEC, reuse_policy="never"))
    end(m, c, seq=1)
    child = m.evaluate_auto_resume(first["run"])
    assert first["device_lease"] != child["device_lease"]
    cleanup = m.request_stop(first["run"])
    assert len(c.allocations) == 2
    assert all(m.db.one(DEV, d)["release_requested"] for d in c.allocations)
    assert cleanup() and not c.allocations


def test_stop_owns_unbound_handoff_retry(tmp_path, monkeypatch):
    m, c = setup(tmp_path)
    did = m.submit("g", SPEC)["device_lease"]
    end(m, c, code=0)

    def abort(*args):
        c.allocations[did] = "unstarted"
        raise WarmHandoffUnstarted()

    monkeypatch.setattr(c, "ensure", abort)
    run = m.submit("g", replace(SPEC, duration_s=20))["run"]
    q = m.db.one(acquisition.RUN, run)
    assert q["last_reason"] == "HANDOFF_RETRY" and not q["active_task_lease_id"]
    assert m.stop(run) and not c.allocations


@pytest.mark.parametrize("source", ["ensure", "inspect"])
def test_stale_observation_cannot_cancel_successor(tmp_path, monkeypatch, source):
    m, c = setup(tmp_path)
    peer = LocalMaster(tmp_path, m.compute, clock=m.clock)
    entered, resume = Event(), Event()
    original = getattr(c, source)

    def pause(*args, **kwargs):
        result = original(*args, **kwargs)
        if not entered.is_set():
            entered.set()
            assert resume.wait(10)
        return result

    if source == "inspect":
        m.submit("g", COLD)
    monkeypatch.setattr(c, source, pause)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(m.reconcile) if source == "inspect" else pool.submit(m.submit, "g", COLD)
        try:
            assert entered.wait(5)
            parent = m.db.one("SELECT * FROM task_leases")
            before = m.db.one(DEV, parent["device_lease_id"])["release_rev"]
            m.clock.now += 1
            end(peer, c, seq=1)
            child = peer.evaluate_auto_resume(parent["run_id"])
            assert child and child["phase"] == "running"
            with peer.db.transaction() as conn:
                assert not acquisition.freeze_late(
                    conn, parent["device_lease_id"], "stale", m.clock(), observed_rev=before
                )
            m.clock.now += 1
        finally:
            resume.set()
        pending.result()
    assert m.status(child["run"])["phase"] == "running"
    assert list(c.allocations) == [child["device_lease"]]
    assert m.db.one(DEV, parent["device_lease_id"])["release_reason"] != "LATE_CREATE"
    m.revoke("g")


@pytest.mark.parametrize("raises", [True, False])
@pytest.mark.parametrize("pending", [True, False])
def test_unverifiable_inventory_expires_without_replacement(tmp_path, monkeypatch, raises, pending):
    m, c = setup(tmp_path)
    task = replace(SPEC, duration_s=1200, heartbeat_timeout_s=15)
    first = m.submit("g", task)
    did = first["device_lease"]
    if pending:
        end(m, c, code=0)

        def uncertain(*args):
            raise PendingVerify()

        monkeypatch.setattr(c, "ensure", uncertain)
        current = m.submit("g", replace(task, duration_s=800))
        assert current["generation"] == 2 and current["acquisition_state"] == "pending_verify"
        d = m.db.one(DEV, did)
        expiry = d["create_by"] + d["visibility_grace_s"]
    else:
        current = first
        expiry = m.clock() + 15
    c.allocations[did] = "unknown"
    if raises:

        def down(*args):
            raise TimeoutError

        monkeypatch.setattr(c, "inspect", down)
    m.clock.now = expiry - 1
    m.reconcile()
    assert m.poll_delay(300) == pytest.approx(1)
    assert did in c.allocations
    m.clock.now += 2
    m.reconcile(dispatch_due=True)
    status = m.status(current["run"])
    assert status["reason"] == ("CREATE_EXPIRED" if pending else "AGENT_LOST")
    if pending:
        assert not status["auto_resumed_to"] and not c.allocations
    else:
        # #15: confirmed release after AGENT_LOST keeps stop_requested=0 so auto_resume can proceed.
        assert status["auto_resumed_to"] and did not in c.allocations


def test_colab_warm_session_absence_is_not_a_running_ack(tmp_path):
    commands = Sessions()
    backend = ColabAdapter(root=tmp_path, runner=commands, absence_grace_s=60)
    slot = tmp_path / "d1" / "2"
    slot.mkdir(parents=True)
    (slot / "active").write_text("orch-d1")
    assert backend.inspect("d1")[0].state == "unknown"
    commands.sessions.add("orch-d1")
    assert backend.inspect("d1")[0].state == "running"


def test_overdue_exposure_until_confirmation_and_actual_cost(tmp_path):
    m, _c = setup(tmp_path)
    t = m.submit("g", COLD)
    d = m.db.one(DEV, t["device_lease"])
    m.clock.now = d["stop_by"] + 900

    def exposure():
        with m.db.transaction() as conn:
            return costs(conn, "g", "CU", now=m.clock())

    expected = (m.clock() - d["created_at"]) * d["rate_per_hour"] / 3600
    assert exposure() == pytest.approx((0, expected))
    m.release(t["device_lease"])
    m.clock.now += 600
    assert exposure() == pytest.approx((0, expected))
    with m.db.transaction() as conn:
        conn.execute("UPDATE device_leases SET actual_cost=1.25")
    assert exposure() == (1.25, 0)


@pytest.mark.parametrize("mode", ["tamper", "unavailable", "legacy"])
def test_cross_generation_change_time_seal(tmp_path, monkeypatch, mode):
    if sys.platform != "win32" and mode != "tamper":
        pytest.skip("NT ChangeTime")
    src, target = tmp_path / "source", tmp_path / "stage"
    src.write_bytes(b"original")
    item = item_for(src, b"original")
    first = cache(tmp_path)
    first.stage({"driver": "posix"}, item, target, 3)
    first.before_cleanup()
    agent.discard(target)
    first.prune(final=True)
    stored = first.root / item["sha256"]
    st = stored.stat()
    records = json.loads(first.sidecar.read_text())
    record = records[stored.name]
    assert record["change_ns"] is not None and record["change_ns"] == agent.change_time(stored, st)
    if mode == "tamper":
        time.sleep(0.02)
        stored.chmod(0o600)
        stored.write_bytes(b"tampered")
        os.utime(stored, ns=(st.st_atime_ns, st.st_mtime_ns))
        stored.chmod(0o444)
        assert agent.change_time(stored, stored.stat()) != record["change_ns"]
    elif mode == "legacy":
        del record["change_ns"]
        first.sidecar.write_text(json.dumps(records))
    else:
        monkeypatch.setattr(agent, "change_time", lambda *args: None)
    hashed = []
    original = agent.hash_file

    def rehash(path):
        hashed.append(path)
        return original(path)

    monkeypatch.setattr(agent, "hash_file", rehash)
    cache(tmp_path).stage({"driver": "posix"}, item, target, 3)
    assert stored in hashed and target.read_bytes() == b"original"


def test_restart_after_retry_uses_current_dispatch_key(tmp_path, monkeypatch):
    m, c = setup(tmp_path, max_retries_per_run=4)
    wf = WorkflowEngine(m)
    wf.create("flow", "g", {"a": asdict(COLD)})
    wf.tick("flow")
    end(m, c, seq=1)
    child = wf.tick("flow")["nodes"]["a"]["run"]
    end(m, c)
    assert wf.tick("flow")["status"] == "failed"
    wf.patch("flow", "a", {}, retry=True)
    submit = m.submit
    accepted = []

    def crash(*args, **kwargs):
        accepted.append(submit(*args, **kwargs))
        raise SystemExit

    monkeypatch.setattr(m, "submit", crash)
    with pytest.raises(SystemExit):
        wf.tick("flow")
    stale = wf.show("flow")["nodes"]["a"]
    assert stale["run"] == child and not stale["task_lease"]
    peer = WorkflowEngine(LocalMaster(tmp_path, m.compute, clock=m.clock))
    assert not peer._bound("flow", "a", child)
    node = peer.refresh("flow")["nodes"]["a"]
    assert (node["run"], node["task_lease"]) == (accepted[0]["run"], accepted[0]["task_lease"])
    end(m, c, code=0)
    assert peer.tick("flow")["status"] == "succeeded"
    assert len(m.db.rows("SELECT * FROM task_leases")) == 3


@pytest.mark.parametrize(
    "tail", ["TypeError: unexpected keyword", "CUDA error: an illegal memory access was encountered"]
)
def test_disk_low_is_not_gpu_failure(tmp_path, monkeypatch, tail):
    m, c = setup(tmp_path, hardware_demote_threshold=1)
    t = m.submit("g", replace(SPEC, auto_resume="infra"))
    monkeypatch.setattr(c, "health_check", lambda *a, **kw: HealthResult(False, "DISK", 0))
    end(m, c, tail=tail)
    m.reconcile(dispatch_due=True)
    s = m.status(t["run"])
    assert s["reason"] == "EXIT_NONZERO" and not s["demoted_hardware"]
    assert not s["auto_resumed_to"] and not m.leases()
    assert m.db.one(DEV, t["device_lease"])["release_reason"] == "DISK_LOW"


@pytest.mark.parametrize(
    ("hardware", "model", "ok"),
    [
        ("L4", "NVIDIA L4", True),
        ("L4", "NVIDIA A100", False),
        ("L4", "NVIDIA L40", False),
        ("G4", "NVIDIA RTX PRO 6000 Blackwell Server Edition", True),
        ("A100", "NVIDIA A100-SXM4-80GB", True),
        ("V100", "Tesla V100-PCIE-16GB", True),
    ],
)
def test_model_match_with_implicit_local_gpus(tmp_path, monkeypatch, hardware, model, ok):
    (tmp_path / "d").mkdir()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def query(cmd, **kw):
        assert cmd[0] == "nvidia-smi" and "-i" not in cmd and "creationflags" in kw
        return subprocess.CompletedProcess(cmd, 0, "0, " + model)

    monkeypatch.setattr(subprocess, "run", query)
    result = LocalProcessCompute(tmp_path, hardware=hardware).health_check("d")
    assert result.healthy is ok and result.gpu_ok is ok


@pytest.mark.parametrize("during_discovery", [False, True])
def test_deferred_admission_expires_before_or_during_discovery(tmp_path, monkeypatch, during_discovery):
    m, c = setup(tmp_path)
    parent = m.submit("g", COLD)
    end(m, c, seq=1)
    with m.db.transaction() as conn:
        conn.execute("UPDATE grants SET expires_at=?", (m.clock() + 400,))
    calls = []

    def unavailable(*args):
        calls.append(1)
        if during_discovery and len(calls) == 2:
            m.clock.now += 401
        raise CapacityUnavailable()

    monkeypatch.setattr(m, "_offers", unavailable)
    assert m.evaluate_auto_resume(parent["run"]) == {"deferred": True}
    child = m.status(parent["run"])["auto_resumed_to"]
    assert m.status(child)["reason"] == "ADMISSION_DEFERRED"
    m.clock.now += 3 if during_discovery else 401
    assert m.advance_acquisition(child)["reason"] == "ACQUIRE_TIMEOUT"
    m.reconcile(dispatch_due=True)
    assert len(calls) == (2 if during_discovery else 1)
    assert m.status(child)["phase"] == "ended" and not m.leases()


def test_new_warm_deadline_armed_during_sibling_probe(tmp_path, monkeypatch):
    m, c = setup(tmp_path, max_concurrent_devices=2)

    def completed(seconds):
        t = m.submit("g", replace(SPEC, duration_s=seconds, keep_warm_s=1))
        publish(c.assignment, "terminal", exit_code=0)
        c.allocations[t["device_lease"]] = "finished"
        return t["device_lease"]

    first = completed(90)
    second = completed(300)
    original = c.health_check
    observed = []

    def slow(did, **kw):
        if did == second:
            m.clock.now += 2
            until(lambda: m.db.one(DEV, first)["device_released"], timeout=3)
            observed.append(did)
        return original(did, **kw)

    monkeypatch.setattr(c, "health_check", slow)
    m.reconcile()
    assert observed == [second] and first not in c.allocations
    m.revoke("g")
