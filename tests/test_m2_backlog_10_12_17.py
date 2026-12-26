"""Regression tests for Milestone M2: BACKLOG #10, #12, and #17."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import pytest
from test_milestone_c import SPEC, end, setup

from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.remote import RemoteConfig
from ml_orch_v2.master import DEV
from ml_orch_v2.types import EnsureSpec, HardwareNeeds, Offer, PendingVerify


def test_10_cold_start_ssh_retries_past_47s_within_startup_timeout(tmp_path: Path, monkeypatch) -> None:
    """#10: gen=1 cold-start retries SSH rc=255 across startup_timeout_s instead of giving up after 3 tries."""
    now = [1000.0]

    def fake_time() -> float:
        return now[0]

    def fake_sleep(s: float) -> None:
        now[0] += s

    monkeypatch.setattr(time, "time", fake_time)
    monkeypatch.setattr(time, "sleep", fake_sleep)

    ssh_calls = 0

    def runner(cmd: list[str], *, input: str | None = None, timeout: float | None = None):
        nonlocal ssh_calls
        if cmd[0] == "ssh":
            ssh_calls += 1
            if ssh_calls <= 6:
                now[0] += 10.0
                return subprocess.CompletedProcess(cmd, 255, "", "Connection refused")
            return subprocess.CompletedProcess(cmd, 0, "OK\n", "")
        assert cmd[:2] == ["colab", "sessions"]
        return subprocess.CompletedProcess(cmd, 0, "orch-d1", "")

    adapter = ColabAdapter(
        root=tmp_path,
        runner=runner,
    )
    adapter.remote = RemoteConfig(startup_timeout_s=180.0)
    slot = tmp_path / "d1" / "1"
    slot.mkdir(parents=True)
    offer = Offer("colab", "L4", 53, 170, "CU", 4.82, 100.0, "ephemeral", True)
    spec = EnsureSpec(offer, SPEC, "d1:1:t1", {"stores": [], "write_uri": "store://runs/t1"})
    adapter.start(slot, spec, stop_by=now[0] + 3600, create_by=now[0] + 300)
    assert ssh_calls == 7


def test_12_warm_handoff_extends_stop_by_when_allow_extension(tmp_path: Path) -> None:
    """#12: Healthy warm device with stop_by < now + duration_s is auto-extended and reused."""
    m, c = setup(tmp_path)
    first = m.submit("g", replace(SPEC, duration_s=600, keep_warm_s=300))
    did = first["device_lease"]
    m.clock.now += 400
    end(m, c, code=0)
    # Only 200s left on stop_by, but next task needs 600s!
    second = m.submit("g", replace(SPEC, duration_s=600, keep_warm_s=0))
    assert second["device_lease"] == did
    assert second["generation"] == 2
    d = m.db.one(DEV, did)
    assert d["stop_by"] >= m.clock() + 600
    ev = m.db.rows(
        "SELECT payload_json FROM events WHERE event_type='lease_extended' AND device_lease_id=?", did
    )
    assert ev and json.loads(ev[-1]["payload_json"])["reason"] == "warm_handoff"


def test_12_warm_handoff_respects_allow_extension_false(tmp_path: Path) -> None:
    """#12: When GrantPolicy.allow_extension=False, short warm device is NOT extended."""
    m, c = setup(tmp_path, allow_extension=False)
    first = m.submit("g", replace(SPEC, duration_s=600, keep_warm_s=300))
    did = first["device_lease"]
    m.clock.now += 400
    end(m, c, code=0)
    second = m.submit("g", replace(SPEC, duration_s=600, keep_warm_s=0))
    assert second["device_lease"] != did


def test_17_pending_verify_records_redacted_stderr_detail(tmp_path: Path, monkeypatch) -> None:
    """#17: colab new non-503 rc=1 -> PendingVerify persists redacted stderr detail in events."""

    def runner(cmd: list[str], *, input: str | None = None, timeout: float | None = None):
        return subprocess.CompletedProcess(
            cmd,
            1,
            "",
            "HTTP 502 Bad Gateway Authorization: Bearer ya29.SECRET_TOKEN_XYZ",
        )

    adapter = ColabAdapter(root=tmp_path, runner=runner)
    offer = Offer("colab", "G4", 48, 200, "CU", 11.9, 100.0, "ephemeral", True)
    spec = EnsureSpec(offer, replace(SPEC, needs=HardwareNeeds(("G4",))), "d1:1:t1", {"stores": []})
    with pytest.raises(PendingVerify) as exc_info:
        adapter.ensure("d1", spec, create_by=time.time() + 300, stop_by=time.time() + 3600)
    assert "rc=1" in exc_info.value.detail
    assert "502 Bad Gateway" in exc_info.value.detail
    assert "SECRET_TOKEN_XYZ" not in exc_info.value.detail

    # Verify master records detail in pending_verify event.
    m, c = setup(tmp_path)

    def fail_pv(*args, **kwargs):
        raise PendingVerify("orch-d1", detail="colab new rc=1: HTTP 502 Bad Gateway")

    monkeypatch.setattr(c, "ensure", fail_pv)
    res = m.submit("g", replace(SPEC, duration_s=600))
    ev = m.db.rows(
        "SELECT payload_json FROM events WHERE event_type='pending_verify' AND run_id=?", res["run"]
    )
    assert ev
    payload = json.loads(ev[-1]["payload_json"])
    assert "502 Bad Gateway" in payload["detail"]
