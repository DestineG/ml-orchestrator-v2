"""Red-team hardening regression tests for M1–M3 (P0-1..P0-4, P1-1..P1-5)."""

from __future__ import annotations

import hashlib
import json
import ssl
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from test_milestone_c import SPEC, end, setup

from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter, RcloneTransport
from ml_orch_v2.master import DEV
from ml_orch_v2.types import (
    HardwareNeeds,
    HardwareStage,
    InspectResult,
    Offer,
    OrchError,
    ReadOnlyViolationError,
    TaskSpec,
)
from ml_orch_v2.workflow import WorkflowEngine


@pytest.mark.parametrize("create_timeout_s", [30, 480])
def test_p0_1_gen2_warm_bind_failed_rolls_back_and_retries_cleanly(
    tmp_path: Path, monkeypatch, create_timeout_s
) -> None:
    """P0-1: gen>=2 access() SSLEOFError rolls back generation/stop_by/cost and re-queues cleanly."""
    m, c = setup(tmp_path)
    first = m.submit("g", replace(SPEC, duration_s=600, keep_warm_s=300))
    did = first["device_lease"]
    m.clock.now += 400
    end(m, c, code=0)
    before = m.db.one(DEV, did)

    orig_access = m.access
    calls = 0

    def flaky_access(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ssl.SSLEOFError("EOF during bind")
        return orig_access(*args, **kwargs)

    monkeypatch.setattr(m, "access", flaky_access)
    # Needs 600s > remaining 200s -> triggers #12 warm extension + #20 gen>=2 BIND_FAILED rollback.
    second = m.submit(
        "g",
        replace(
            SPEC,
            duration_s=600,
            create_timeout_s=create_timeout_s,
            keep_warm_s=0,
            reuse_policy="prefer",
            acquire_timeout_s=3600,
        ),
    )
    assert second["acquisition_state"] == "waiting_capacity"
    rolled = m.db.one(DEV, did)
    assert rolled["generation"] == 1
    assert rolled["create_by"] == before["create_by"]
    assert rolled["stop_by"] == before["stop_by"]
    assert rolled["worst_case_cost"] == before["worst_case_cost"]
    assert rolled["keep_warm_until"] == before["keep_warm_until"]

    # Next tick reuses the intact warm device cleanly!
    m.clock.now = second["next_attempt_at"] + 1
    m.reconcile(dispatch_due=True)
    st = m.status(second["run"])
    assert st["phase"] == "running"
    assert st["device_lease"] == did
    assert st["generation"] == 2


def test_p0_2_request_hash_backward_compatible_with_pre_m3_payload(tmp_path: Path) -> None:
    """P0-2: Default auto_extend_* and empty fallback_stages do not change request_hash."""
    m, _c = setup(tmp_path)
    spec = TaskSpec(command=("train",), duration_s=600)
    res = m.submit("g", spec, request_key="legacy-key")
    # Compute literal pre-M3 identity hash (without auto_extend_* or fallback_stages).
    legacy_fields = {
        "command": ["train"],
        "code": None,
        "inputs": [],
        "resume_from": None,
        "required_outputs": [],
        "needs": {"preferences": [], "ram_gb": 0, "disk_gb": 0},
        "duration_s": 600,
        "create_timeout_s": 30,
        "keep_warm_s": 0,
        "stall_timeout_s": 120,
        "heartbeat_timeout_s": None,
        "graceful_stop_s": None,
        "receipt_grace_s": 15,
        "env": {},
    }
    expected = hashlib.sha256(
        json.dumps([json.dumps(legacy_fields, sort_keys=True), None, None]).encode()
    ).hexdigest()
    stored = m.db.one("SELECT request_hash FROM run_acquisitions WHERE run_id=?", res["run"])[
        "request_hash"
    ]
    assert stored == expected


def test_p0_3_round1_offers_transient_error_queues_when_acquire_timeout_positive(
    tmp_path: Path, monkeypatch
) -> None:
    """P0-3: Round-1 transient SSLEOFError in offers() enters waiting_capacity when acquire_timeout_s > 0."""
    m, c = setup(tmp_path)
    orig_offers = c.offers
    calls = 0

    def flaky_offers(needs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ssl.SSLEOFError("proxy blip")
        return orig_offers(needs)

    monkeypatch.setattr(c, "offers", flaky_offers)
    res = m.submit("g", replace(SPEC, acquire_timeout_s=3600))
    assert res["acquisition_state"] == "waiting_capacity"
    m.clock.now = res["next_attempt_at"] + 1
    m.reconcile(dispatch_due=True)
    assert m.status(res["run"])["phase"] == "running"


def test_p0_4_auto_extend_clamps_to_max_duration_and_runs_in_wf_refresh(tmp_path: Path) -> None:
    """P0-4: auto_extend clamps to max_duration_s/expires_at and executes during wf.refresh(dispatch_due=True)."""
    m, _c = setup(tmp_path, max_duration_s=1200)
    wf = WorkflowEngine(m)
    spec = replace(
        SPEC, duration_s=1000, auto_extend_s=500, auto_extend_max_s=600, auto_extend_lead_s=200
    )
    wf.create("wf18", "g", {"N1": asdict(spec)})
    wf.tick("wf18")
    run_id = wf.show("wf18")["nodes"]["N1"]["run"]
    did = m.status(run_id)["device_lease"]
    stop0 = m.db.one(DEV, did)["stop_by"]
    m.clock.now = stop0 - 100
    with m.db.transaction() as conn:
        conn.execute("UPDATE task_leases SET last_heartbeat_at=? WHERE run_id=?", (m.clock(), run_id))
    wf.refresh("wf18", dispatch_due=True)
    # Clamped by max_duration_s=1200 -> only +200s instead of failing on +500s!
    assert m.db.one(DEV, did)["stop_by"] == pytest.approx(stop0 + 200)


def test_p1_1_outage_does_not_spin_poll_delay_or_spam_events(tmp_path: Path, monkeypatch) -> None:
    """P1-1: Active local outage does not pin poll_delay() to 0.25s or emit duplicate outage events."""
    m, c = setup(tmp_path)
    orig_inspect = c.inspect

    def alive_inspect(device_lease_id: str | None = None) -> list[InspectResult]:
        return [replace(r, agent_alive=(r.state == "running")) for r in orig_inspect(device_lease_id)]

    monkeypatch.setattr(c, "inspect", alive_inspect)
    m.submit("g", replace(SPEC, duration_s=600, heartbeat_timeout_s=15))
    store, _ = m.storage.locate(
        m.db.one("SELECT managed_output_prefix FROM grants")["managed_output_prefix"]
    )
    monkeypatch.setattr(store, "read_small", lambda *a, **kw: (_ for _ in ()).throw(TimeoutError()))
    m.clock.now += 100
    m.reconcile()
    m.reconcile()
    assert len(m.db.rows("SELECT 1 FROM events WHERE event_type='storage_outage'")) == 1
    assert m.poll_delay(30.0) == pytest.approx(30.0)


def test_p1_2_empty_readonly_roots_blocks_wf_static_inputs_and_gdrive_dir_is_not_file(
    tmp_path: Path, monkeypatch
) -> None:
    """P1-2: Empty readonly_roots rejects static inputs in wf.plan; GDriveAdapter.exists rejects directories."""
    m, _c = setup(tmp_path, readonly_roots=())
    wf = WorkflowEngine(m)
    f = tmp_path / "secret.json"
    f.write_text("{}", encoding="utf-8")
    with pytest.raises(ReadOnlyViolationError):
        wf.plan("g", {"N1": asdict(replace(SPEC, inputs=(str(f),)))})

    transport = RcloneTransport()
    monkeypatch.setattr(
        transport, "call", lambda *args: json.dumps({"Name": "dir", "IsDir": True}).encode()
    )
    gd = GDriveAdapter(transport, storage_id="gd", root="gdrive://lab/root")
    assert gd.exists("gdrive://lab/root/dir") is False


def test_p1_3_cold_start_retries_timeout_error(tmp_path: Path, monkeypatch) -> None:
    """P1-3: Cold-start SSH loop retries TimeoutError (raised by run() on TimeoutExpired)."""
    now = [1000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    calls = 0

    def runner(cmd: list[str], *, input: str | None = None, timeout: float | None = None):
        nonlocal calls
        if cmd[:2] == ["colab", "sessions"]:
            return subprocess.CompletedProcess(cmd, 0, "orch-d1", "")
        calls += 1
        if calls == 1:
            now[0] += 10.0
            raise TimeoutError("ssh")
        return subprocess.CompletedProcess(cmd, 0, "OK\n", "")

    adapter = ColabAdapter(root=tmp_path, runner=runner, startup_timeout_s=180.0)
    assert adapter.create_timeout_s == adapter.timeout + 180.0
    slot = tmp_path / "d1" / "1"
    slot.mkdir(parents=True)
    offer = Offer("colab", "L4", 53, 170, "CU", 4.82, 100.0, "ephemeral", True)
    from ml_orch_v2.types import EnsureSpec

    spec = EnsureSpec(offer, SPEC, "d1:1:t1", {"stores": [], "write_uri": "store://runs/t1"})
    adapter.start(slot, spec, stop_by=now[0] + 3600, create_by=now[0] + 480)
    assert calls == 2


def test_p1_4_plan_supports_warm_extend_and_validates_fallback_stages(tmp_path: Path) -> None:
    """P1-4: LocalMaster.plan() supports #12 warm extension and rejects invalid fallback_stages."""
    m, c = setup(tmp_path)
    m.submit("g", replace(SPEC, duration_s=600, keep_warm_s=300))
    m.clock.now += 400
    end(m, c, code=0)
    offers = m.plan("g", replace(SPEC, duration_s=600, reuse_policy="require"))
    assert offers

    m.create_grant(
        replace(
            m.db.one("SELECT 1")
            and __import__("ml_orch_v2.types", fromlist=["Grant"]).Grant(
                "restricted", ("mock",), allowed_hardware=("G4",)
            )
        )
    )
    with pytest.raises(OrchError, match="not permitted"):
        m.plan(
            "restricted",
            HardwareNeeds(
                preferences=("G4",), fallback_stages=(HardwareStage(after_s=60, preferences=("L4",)),)
            ),
        )
    with pytest.raises(OrchError):
        TaskSpec.parse(
            {"command": ["train"], "needs": {"preferences": ["G4"], "fallback_stages": ["bad"]}}
        )


def test_p1_new_concurrent_stop_during_gen2_access_error_preserves_stop_and_release(
    tmp_path: Path, monkeypatch
) -> None:
    """Concurrent stop during gen>=2 access() SSLEOFError must not clobber STOP or detach device_lease_id."""
    m, c = setup(tmp_path)
    first = m.submit("g", replace(SPEC, duration_s=600, keep_warm_s=300))
    did = first["device_lease"]
    m.clock.now += 400
    end(m, c, code=0)

    from ml_orch_v2.types import ReleaseResult

    monkeypatch.setattr(c, "release", lambda *a, **kw: ReleaseResult(False, warning="unconfirmed"))

    def racing_access(*args, **kwargs):
        # Simulate concurrent run stop committing release_requested=1 before access() fails.
        running_runs = m.db.rows(
            "SELECT run_id FROM task_leases WHERE device_lease_id=? AND generation=2", did
        )
        assert running_runs
        m.stop(running_runs[0]["run_id"])
        raise ssl.SSLEOFError("EOF after concurrent stop")

    monkeypatch.setattr(m, "access", racing_access)
    res = m.submit(
        "g",
        replace(SPEC, duration_s=600, keep_warm_s=0, reuse_policy="prefer", acquire_timeout_s=3600),
    )
    assert res["reason"] == "STOP"
    assert res["device_lease"] == did
    assert res["device_released"] is False
