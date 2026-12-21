"""Boundaries between release, scheduler inventory and storage observations."""

import json
import os
import time
from dataclasses import replace

import pytest
from test_acquire_backoff import Clock
from test_e2e_chaos_stress import publish
from test_m2_backends_wf_mcp import Commands
from test_milestone_c import SPEC, end, setup
from test_redteam_rework import COLD

from ml_orch_v2.adapters.compute_slurm import SlurmAdapter
from ml_orch_v2.master import DEV, TASK, LocalMaster, costs
from ml_orch_v2.types import Grant, PendingVerify, ReleaseResult, StaleLease, TaskSpec


def unavailable(*args):
    raise TimeoutError("provider unavailable")


@pytest.mark.parametrize("action", ["release", "stop", "revoke", "deadline", "reconcile"])
def test_cleanup_pending_never_blocks_backend_release(tmp_path, monkeypatch, action):
    m, c = setup(tmp_path)
    task = m.submit("g", COLD)
    run, did = task["run"], task["device_lease"]
    c.actual_cost = 0
    assert m.stop(run)
    c.late_create(did)
    c.actual_cost = None
    monkeypatch.setattr(c, "inspect", unavailable)
    assert not m.activate(did, 1, "late-handle", {})
    m = LocalMaster(tmp_path, m.compute, clock=m.clock)
    d = m.db.one(DEV, did)
    assert d["cleanup_pending"] and not d["device_released"]
    release = c.release
    calls = []

    def blocked(device, ref):
        calls.append((device, ref))
        if len(calls) == 1:
            return ReleaseResult(False)
        return release(device, ref)

    monkeypatch.setattr(c, "release", blocked)
    with pytest.raises(StaleLease):
        m.release(did, generation=2)
    assert calls == []
    if action == "deadline":
        m.clock.now = d["stop_by"] + 1

    def attempt():
        if action == "release":
            m.release(did, generation=1)
        elif action == "stop":
            m.stop(run)
        elif action == "revoke":
            m.revoke("g")
        elif action == "deadline":
            m.release(did, "DEADLINE", 1, deadline_at=m.clock())
        else:
            m.reconcile()

    attempt()
    assert calls == [(did, "late-handle")] and did in c.allocations
    with m.db.transaction() as conn:
        assert costs(conn, "g", "CU", now=m.clock())[1] >= d["worst_case_cost"] > 0
    assert m.db.one(DEV, did)["cleanup_pending"] and not m.status(run)["device_released"]
    m.clock.now += 10
    attempt()
    assert calls == [(did, "late-handle")] * 2 and not c.allocations
    final = m.db.one(DEV, did)
    assert final["device_released"] and not final["cleanup_pending"]
    assert final["released_at"] == m.clock()
    with m.db.transaction() as conn:
        assert costs(conn, "g", "CU", now=m.clock())[1] == pytest.approx(
            (m.clock() - d["created_at"]) * d["rate_per_hour"] / 3600
        )


def test_slurm_transitions_before_heartbeat_reap_during_outage(tmp_path, http_root, monkeypatch):
    commands = Commands()
    slurm = SlurmAdapter("G4", 64, 100, root=tmp_path / "slots", runner=commands)
    clock = Clock()
    m = LocalMaster(tmp_path, {"slurm": slurm}, clock=clock)
    prefix = http_root + "/jobs"
    m.create_grant(Grant("g", ("slurm",), managed_output_prefix=prefix))
    run = m.submit("g", TaskSpec(("train",), duration_s=900, heartbeat_timeout_s=10))["run"]
    store, _ = m.storage.locate(prefix)
    monkeypatch.setattr(store, "read_small", unavailable)
    for _ in range(2):
        clock.now += 100
        m.reconcile()
        assert m.status(run)["phase"] == "queued"
        assert not commands.calls_for("scancel")
    name, _ = commands.jobs["901"]
    commands.jobs["901"] = (name, "RUNNING")
    clock.now += 100
    m.reconcile()
    assert m.status(run)["phase"] == "running"
    assert m.db.one(TASK, run)["started_at"] == clock()
    assert not commands.calls_for("scancel")
    clock.now += 11
    m.reconcile()
    assert m.status(run)["reason"] == "AGENT_LOST"
    assert len(commands.calls_for("scancel")) == len(commands.calls_for("sbatch")) == 1


@pytest.mark.parametrize("initial", ["PENDING", "RUNNING"])
@pytest.mark.parametrize("recover", [False, True], ids=["outage", "late_receipt"])
def test_slurm_finished_during_storage_outage(tmp_path, http_root, monkeypatch, initial, recover):
    commands = Commands()
    slots = tmp_path / "slots"
    slurm = SlurmAdapter("G4", 64, 100, root=slots, runner=commands)
    clock = Clock()
    m = LocalMaster(tmp_path, {"slurm": slurm}, clock=clock)
    prefix = http_root + "/jobs"
    m.create_grant(Grant("g", ("slurm",), managed_output_prefix=prefix, max_concurrent_devices=1))
    spec = TaskSpec(("train",), duration_s=900, heartbeat_timeout_s=60, receipt_grace_s=5)
    task = m.submit("g", spec)
    run, did, tid = task["run"], task["device_lease"], task["task_lease"]
    commands.jobs["901"] = ("orch-" + did, initial)
    store, _ = m.storage.locate(prefix)
    monkeypatch.setattr(store, "read_small", unavailable)
    m.reconcile()
    assert m.status(run)["phase"] == ("queued" if initial == "PENDING" else "running")

    # One missing squeue row is provisional. Age the real adapter marker
    # through the visibility interval before the second observation.
    commands.jobs.clear()
    m.reconcile()
    assert m.status(run)["phase"] == "queued"
    assert m.db.one(TASK, run)["verify_until"] is None
    os.utime(slots / did / "1" / "absent", (time.time() - 4,) * 2)
    clock.now += 4
    m.reconcile()
    assert m.status(run)["phase"] == "finalizing"
    assert m.poll_delay(300) == pytest.approx(5)
    assert not m.status(run)["device_released"]

    # Restarting the controller cannot reset the receipt grace period.
    peer = LocalMaster(tmp_path, m.compute, clock=clock)
    store, _ = peer.storage.locate(prefix)
    read = store.read_small
    monkeypatch.setattr(store, "read_small", unavailable)
    clock.now += 4
    peer.reconcile()
    assert peer.poll_delay(300) == pytest.approx(1)
    if recover:
        receipt = {"fence": f"{did}:1:{tid}", "ts": clock(), "exit_code": 0}
        store.put_small(f"{prefix}/{tid}/terminal.json", json.dumps(receipt).encode())
        monkeypatch.setattr(store, "read_small", read)
    else:
        clock.now += 1
    peer.reconcile()
    result = peer.status(run)
    assert result["task_result"] == ("succeeded" if recover else "lost")
    assert bool(result["receipt"]) == recover
    assert result["device_released"] and not peer.leases()
    assert not commands.calls_for("scancel")
    replacement = peer.submit("g", spec)
    assert replacement["device_lease"] != did and len(commands.calls_for("sbatch")) == 2
    assert peer.stop(replacement["run"])


def warm_task(m, c, monkeypatch, *, uncertain):
    m.submit("g", replace(SPEC, duration_s=1200))
    end(m, c, code=0)
    if uncertain:
        ensure = c.ensure

        def ack_lost(*args):
            ensure(*args)
            raise PendingVerify()

        monkeypatch.setattr(c, "ensure", ack_lost)
    task = m.submit("g", replace(SPEC, duration_s=800, heartbeat_timeout_s=10))
    assert task["generation"] == 2
    d = m.db.one(DEV, task["device_lease"])
    if uncertain:
        assert task["acquisition_state"] == "pending_verify"
        m.clock.now = d["create_by"] + d["visibility_grace_s"] + 1
    return task


@pytest.mark.parametrize("uncertain", [True, False])
def test_warm_heartbeat_survives_repeated_missing_inventory(tmp_path, monkeypatch, uncertain):
    m, c = setup(tmp_path)
    t = warm_task(m, c, monkeypatch, uncertain=uncertain)
    monkeypatch.setattr(c, "inspect", lambda *_: [])
    for _ in range(4):
        m.clock.now += 7
        publish(c.assignment, "status", phase="running", ts=m.clock())
        m.reconcile()
        assert m.status(t["run"])["phase"] == "running"
        assert m.db.one(TASK, t["run"])["last_heartbeat_at"] == m.clock()
        assert t["device_lease"] in c.allocations
    # The same stored heartbeat cannot refresh its own deadline.
    m.clock.now += 11
    m.reconcile()
    assert m.status(t["run"])["reason"] == "AGENT_LOST" and not c.allocations


@pytest.mark.parametrize("warm", [True, False])
def test_slow_storage_timestamps_fresh_status_on_arrival(tmp_path, monkeypatch, warm):
    m, c = setup(tmp_path)
    if warm:
        t = warm_task(m, c, monkeypatch, uncertain=True)
        c.allocations[t["device_lease"]] = "unknown"
    else:
        t = m.submit("g", replace(COLD, heartbeat_timeout_s=10))
    store, _ = m.storage.locate(
        m.db.one("SELECT managed_output_prefix FROM grants")["managed_output_prefix"]
    )
    read = store.read_small
    start = m.clock()

    def slow(uri):
        if uri.endswith("status.json"):
            m.clock.now += 12
            publish(c.assignment, "status", phase="running", ts=m.clock())
        return read(uri)

    monkeypatch.setattr(store, "read_small", slow)
    m.reconcile()
    assert m.clock() == start + 12
    assert m.status(t["run"])["phase"] == "running"
    assert m.db.one(TASK, t["run"])["last_heartbeat_at"] == m.clock()
    assert m.poll_delay(300) == pytest.approx(10)
    m.revoke("g")
