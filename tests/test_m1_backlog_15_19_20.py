"""Regression tests for Milestone M1: BACKLOG #15, #19, and #20."""

from __future__ import annotations

import json
import ssl
import subprocess
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from test_milestone_c import SPEC, setup

from ml_orch_v2.adapters.storage_gdrive import RcloneTransport
from ml_orch_v2.master import DEV, TASK
from ml_orch_v2.types import InspectResult, ReleaseResult
from ml_orch_v2.workflow import WorkflowEngine


def test_15_agent_lost_with_release_unconfirmed_auto_resumes(tmp_path: Path, monkeypatch) -> None:
    """#15: _expire_unknown -> AGENT_LOST must not set stop_requested=1; auto_resume fires after release confirms."""
    m, c = setup(tmp_path)
    wf = WorkflowEngine(m)
    spec = replace(SPEC, duration_s=600, heartbeat_timeout_s=15, auto_resume="progress")
    wf.create("wf1", "g", {"M2": asdict(spec)})
    wf.tick("wf1")
    node = wf.show("wf1")["nodes"]["M2"]
    assert node["status"] == "running"
    run_id = node["run"]
    did = m.status(run_id)["device_lease"]
    tid = m.status(run_id)["task_lease"]

    # Record a committed checkpoint for M2 (with SHA-256) in the grant's managed storage.
    prefix = m.db.one("SELECT managed_output_prefix FROM grants")["managed_output_prefix"]
    store, store_id = m.storage.locate(prefix)
    ckpt_uri = prefix.rstrip("/") + "/ckpt1"
    store.put_small(ckpt_uri, b"checkpoint-bytes")
    meta = store.stat(ckpt_uri)
    ckpt_ref = "ref:" + meta.sha256
    with m.db.transaction() as conn:
        conn.execute(
            """INSERT INTO artifacts(artifact_ref,storage_id,uri,kind,sha256,size_bytes,format,producer_task_lease_id,seq,pinned,created_at)
            VALUES(?,?,?,'checkpoint',?,?,?, ?,1,1,?)""",
            (ckpt_ref, store_id, ckpt_uri, meta.sha256, meta.size_bytes, "tar", tid, m.clock()),
        )
        conn.execute("UPDATE task_leases SET latest_ckpt_ref=? WHERE task_lease_id=?", (ckpt_ref, tid))

    # Simulate release_unconfirmed on first 2 release attempts, then clean release.
    release_calls = 0
    orig_release = c.release

    def flaky_release(device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        nonlocal release_calls
        release_calls += 1
        if release_calls <= 2:
            return ReleaseResult(False, warning="Colab stop not confirmed")
        return orig_release(device_lease_id, backend_ref)

    monkeypatch.setattr(c, "release", flaky_release)
    # Trigger _expire_unknown via item.state == "unknown" past heartbeat_timeout_s.
    c.allocations[did] = "unknown"
    m.clock.now += 20
    wf.tick("wf1")
    trow = m.db.one(TASK, run_id)
    assert trow["reason_code"] == "AGENT_LOST"
    assert trow["stop_requested"] == 0
    assert wf.show("wf1")["nodes"]["M2"]["status"] == "running"

    # Second unconfirmed tick: still deferred, never marked failed.
    m.clock.now += 5
    wf.tick("wf1")
    assert wf.show("wf1")["nodes"]["M2"]["status"] == "running"

    # Third tick confirms release and auto-resumes M2 from ckpt_ref.
    m.clock.now += 5
    wf.tick("wf1")
    st = m.status(run_id)
    assert st["auto_resumed_to"] is not None
    child_id = st["auto_resumed_to"]
    child_spec = json.loads(m.db.one(TASK, child_id)["spec_json"])
    assert child_spec["resume_from"] == ckpt_ref
    assert wf.show("wf1")["nodes"]["M2"]["status"] == "running"
    assert wf.show("wf1")["nodes"]["M2"]["run"] == child_id


def test_19_rclone_control_timeout_vs_list_tree() -> None:
    """#19: Single-object control calls use short control_timeout_s (30s); recursive list_tree keeps 300s."""
    transport = RcloneTransport(metadata_timeout_s=300, api_timeout_s=15)
    assert transport.control_timeout_s == 30.0
    seen: list[tuple[tuple[str, ...], float]] = []

    def fake_run(cmd, **kwargs):
        seen.append((tuple(cmd), kwargs["timeout"]))
        return subprocess.CompletedProcess(cmd, 0, b"{}", b"")

    with patch("ml_orch_v2.adapters.storage_gdrive.subprocess.run", side_effect=fake_run):
        transport.call("lsjson", "--stat", "--hash", "gdrive:foo")
        transport.call("config", "dump")
        transport.call("lsjson", "-R", "--files-only", "--hash", "gdrive:dir")

    assert seen[0][1] == 30.0
    assert seen[1][1] == 30.0
    assert seen[2][1] == 300.0


def test_19_storage_outage_does_not_kill_agent_alive_vm(tmp_path: Path, monkeypatch) -> None:
    """#19: Transient local storage timeout must not kill a running VM when inspect() proves agent_alive=True."""
    m, c = setup(tmp_path)
    orig_inspect = c.inspect

    def alive_inspect(device_lease_id: str | None = None) -> list[InspectResult]:
        return [
            replace(r, agent_alive=(r.state == "running")) for r in orig_inspect(device_lease_id)
        ]

    monkeypatch.setattr(c, "inspect", alive_inspect)
    spec = replace(SPEC, duration_s=600, heartbeat_timeout_s=15)
    res = m.submit("g", spec)
    did = res["device_lease"]
    store, _ = m.storage.locate(
        m.db.one("SELECT managed_output_prefix FROM grants")["managed_output_prefix"]
    )

    def timed_out(*args, **kwargs):
        raise TimeoutError("Drive metadata timed out")

    monkeypatch.setattr(store, "read_small", timed_out)
    # Advance well past heartbeat_timeout_s (15s), still before stop_by (600s).
    m.clock.now += 100
    m.reconcile()
    assert m.status(res["run"])["phase"] == "running"
    assert did in c.allocations
    assert m.db.rows("SELECT 1 FROM events WHERE event_type='storage_outage'")

    # stop_by still unconditionally releases the VM.
    m.clock.now = m.db.one(DEV, did)["stop_by"] + 1
    m.reconcile()
    assert m.status(res["run"])["reason"] == "DEADLINE"
    assert not c.allocations


def test_20_round1_access_ssl_eof_queues_within_acquire_timeout(tmp_path: Path, monkeypatch) -> None:
    """#20: Round-1 transient SSLEOFError in access() queues into waiting_capacity instead of failing workflow."""
    m, c = setup(tmp_path)
    wf = WorkflowEngine(m)
    spec = replace(SPEC, duration_s=600, acquire_timeout_s=3600)
    wf.create("wf20", "g", {"M3": asdict(spec)})

    orig_access = m.access
    calls = 0

    def flaky_access(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ssl.SSLEOFError("EOF occurred in violation of protocol")
        return orig_access(*args, **kwargs)

    monkeypatch.setattr(m, "access", flaky_access)
    wf.tick("wf20")
    node = wf.show("wf20")["nodes"]["M3"]
    assert node["status"] == "running"
    st = m.status(node["run"])
    assert st["acquisition_state"] == "waiting_capacity"
    assert not m.leases()

    # Next attempt succeeds cleanly.
    m.clock.now = st["next_attempt_at"] + 1
    wf.tick("wf20")
    st2 = m.status(node["run"])
    assert st2["phase"] == "running"
    assert st2["device_lease"] in c.allocations
