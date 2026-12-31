"""Regression tests for Milestone M3: BACKLOG #11, #13, #14, #16, and #18."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from test_milestone_c import SPEC, setup

from ml_orch_v2.master import DEV
from ml_orch_v2.types import (
    HardwareNeeds,
    HardwareStage,
    OrchError,
    TaskSpec,
)
from ml_orch_v2.workflow import WorkflowEngine


def test_11_staged_hardware_fallback_unlocks_at_after_s(tmp_path: Path) -> None:
    """#11: Native fallback_stages stays on stage 0 until after_s, then wakes and unlocks stage 1."""
    m, c = setup(tmp_path)
    c.faults["H100"] = "503"
    c.faults["G4"] = "running"
    spec = replace(
        SPEC,
        needs=HardwareNeeds(
            preferences=("H100",),
            fallback_stages=(HardwareStage(after_s=7200, preferences=("G4",)),),
        ),
        acquire_timeout_s=14400,
    )
    started = m.clock()
    res = m.submit("g", spec)
    assert res["acquisition_state"] == "waiting_capacity"
    # Before 7200s, G4 is still locked.
    m.clock.now = started + 100
    m.reconcile(dispatch_due=True)
    assert m.status(res["run"])["acquisition_state"] == "waiting_capacity"

    # At 7200s, stage 1 unlocks G4 and immediately acquires it.
    m.clock.now = started + 7200.0
    m.reconcile(dispatch_due=True)
    st = m.status(res["run"])
    assert st["phase"] == "running"
    assert m.db.rows(
        "SELECT 1 FROM events WHERE event_type='hardware_stage_unlocked' AND run_id=?", res["run"]
    )


def test_11_fallback_stages_rejects_unauthorized_hardware_at_plan(tmp_path: Path) -> None:
    """#11: Unauthorized hardware in fallback_stages fails fast at submit/wf plan."""
    m, _c = setup(tmp_path, allowed_hardware=("G4", "H100"))
    wf = WorkflowEngine(m)
    spec = replace(
        SPEC,
        needs=HardwareNeeds(
            preferences=("G4",),
            fallback_stages=(HardwareStage(after_s=7200, preferences=("L4",)),),
        ),
    )
    with pytest.raises(OrchError, match="not permitted"):
        wf.plan("g", {"N1": asdict(spec)})


def test_13_14_wf_create_prechecks_static_inputs_and_dispatch_failed_has_detail(tmp_path: Path) -> None:
    """#13 & #14: wf create fails fast on missing static input; dispatch_failed includes URI detail."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    m, _c = setup(tmp_path, readonly_roots=(str(data_dir),))
    wf = WorkflowEngine(m)
    missing_file = data_dir / "does_not_exist.json"
    spec = replace(SPEC, inputs=(str(missing_file),))
    with pytest.raises(FileNotFoundError, match="does_not_exist.json"):
        wf.create("wf13", "g", {"E1": asdict(spec)})

    # Create valid file, create workflow, then remove file before dispatch to verify #14 detail.
    missing_file.write_text("{}", encoding="utf-8")
    wf.create("wf14", "g", {"E1": asdict(spec)})
    missing_file.unlink()
    wf.tick("wf14")
    assert wf.show("wf14")["nodes"]["E1"]["status"] == "failed"
    ev = m.db.rows("SELECT payload_json FROM events WHERE event_type='dispatch_failed'")
    assert ev
    payload = json.loads(ev[-1]["payload_json"])
    assert payload["reason"] == "FileNotFoundError"
    assert "does_not_exist.json" in payload["detail"]


def test_18_deadline_approaching_warning_and_opt_in_auto_extend(tmp_path: Path) -> None:
    """#18: Approaching stop_by emits deadline_approaching; opt-in bounded auto_extend extends cleanly."""
    m, _c = setup(tmp_path)
    # 1. Default (auto_extend_s=0): emits deadline_approaching without auto-extending.
    r1 = m.submit("g", replace(SPEC, duration_s=1000))
    d1 = m.db.one(DEV, r1["device_lease"])
    orig_stop = d1["stop_by"]
    m.clock.now = orig_stop - 100
    with m.db.transaction() as conn:
        conn.execute("UPDATE task_leases SET last_heartbeat_at=? WHERE run_id=?", (m.clock(), r1["run"]))
    m.reconcile(dispatch_due=True)
    assert m.db.one(DEV, r1["device_lease"])["stop_by"] == orig_stop
    assert m.db.rows(
        "SELECT 1 FROM events WHERE event_type='deadline_approaching' AND run_id=?", r1["run"]
    )
    st1 = m.status(r1["run"])
    assert st1["stop_by"] == orig_stop
    m.stop(r1["run"])

    # 2. Opt-in bounded auto_extend_s=300, auto_extend_max_s=400.
    m.clock.now += 10
    r2 = m.submit(
        "g",
        replace(SPEC, duration_s=1000, auto_extend_s=300, auto_extend_max_s=400, auto_extend_lead_s=200),
    )
    d2 = m.db.one(DEV, r2["device_lease"])
    stop2 = d2["stop_by"]
    m.clock.now = stop2 - 150
    with m.db.transaction() as conn:
        conn.execute("UPDATE task_leases SET last_heartbeat_at=? WHERE run_id=?", (m.clock(), r2["run"]))
    # Read-only reconcile() must NOT auto-extend; only dispatch_due=True does.
    m.reconcile(dispatch_due=False)
    assert m.db.one(DEV, r2["device_lease"])["stop_by"] == stop2
    m.reconcile(dispatch_due=True)
    assert m.db.one(DEV, r2["device_lease"])["stop_by"] == pytest.approx(stop2 + 300)

    # Second auto-extend is capped at remaining 100s (total 400s == auto_extend_max_s).
    m.clock.now = stop2 + 300 - 150
    with m.db.transaction() as conn:
        conn.execute("UPDATE task_leases SET last_heartbeat_at=? WHERE run_id=?", (m.clock(), r2["run"]))
    m.reconcile(dispatch_due=True)
    assert m.db.one(DEV, r2["device_lease"])["stop_by"] == pytest.approx(stop2 + 400)

    # Validation: auto_extend_s > 0 without positive auto_extend_max_s is rejected.
    with pytest.raises(OrchError, match="auto_extend_max_s"):
        TaskSpec(command=("python", "x.py"), auto_extend_s=300, auto_extend_max_s=0)


def test_16_skill_md_includes_runtime_issue_md_alignment() -> None:
    """#16: skills/ml-orch-v2/SKILL.md pre-flight alignment prompts for runtime issue .md logging."""
    skill_text = (
        Path(__file__).resolve().parents[1] / "skills" / "ml-orch-v2" / "SKILL.md"
    ).read_text(encoding="utf-8")
    assert "fallback_stages" in skill_text
    assert "auto_extend_s" in skill_text
    assert ".md" in skill_text
