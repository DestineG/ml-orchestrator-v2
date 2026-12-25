"""Tests for Colab acquisition redesign P0 & P1 (BACKLOG #27-#31)."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ml_orch_v2 import acquisition
from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.storage_local import LocalFSStorage
from ml_orch_v2.master import LocalMaster
from ml_orch_v2.types import (
    AccountConcurrencyBusy,
    Budget,
    CapacityBusy,
    EnsureSpec,
    Grant,
    HardwareIneligible,
    HardwareNeeds,
    Offer,
    ProviderAuthError,
    ProviderRateLimited,
    TaskSpec,
)


def _spec_for(offer: Offer, did: str = "d1") -> EnsureSpec:
    return EnsureSpec(
        offer=offer,
        task=TaskSpec(command=("python", "-c", "pass"), duration_s=300),
        fence=f"{did}:1:t1",
        access_plan={"stores": []},
    )


def test_p0_1_env_injection_and_long_poll_jitter(tmp_path: Path) -> None:
    seen_env: list[dict[str, str] | None] = []

    def runner(argv, *, input=None, timeout=None, env=None):
        if argv[1] == "new":
            seen_env.append(env)
            return subprocess.CompletedProcess(argv, 1, "", "HTTP 503 Service Unavailable")
        return subprocess.CompletedProcess(argv, 0, "", "")

    adapter = ColabAdapter(root=tmp_path, runner=runner, breaker_cooldown_s=0)
    offer = adapter.offers(HardwareNeeds())[0]
    with pytest.raises(CapacityBusy):
        adapter.ensure("d1", _spec_for(offer), time.time() + 60, time.time() + 300)

    assert len(seen_env) == 1
    assert seen_env[0] == {
        "COLAB_CLI_ASSIGN_RETRIES": "0",
        "COLAB_CLI_REQUEST_TIMEOUT": "45",
    }

    # Long-poll profile uses steady 4-10s jitter (no exponential backoff even at round 10).
    q = {"round_no": 10, "round_start": 1000.0, "started_at": 1000.0, "spec_json": "{}"}
    now_normal = 1500.0  # 1500 % 1800 = 1500 (not near :00/:30 tide)
    due_lp = acquisition.next_attempt(
        q, now_normal, lambda a, b: (a + b) / 2.0, probe_profile="long_poll"
    )
    assert now_normal + 4.0 <= due_lp <= now_normal + 10.0

    # Near :00/:30 tidal boundary (1800 % 1800 == 0): 3-6s jitter.
    now_tide = 1805.0
    due_tide = acquisition.next_attempt(
        q, now_tide, lambda a, b: (a + b) / 2.0, probe_profile="long_poll"
    )
    assert now_tide + 3.0 <= due_tide <= now_tide + 6.0

    # Exponential profile still backs off to ~300s at round 10.
    due_exp = acquisition.next_attempt(q, 1005.0, lambda a, b: b, probe_profile="exponential")
    assert due_exp >= 1300.0


@pytest.mark.parametrize(
    "stderr,exc_type",
    [
        ("HTTP 412 Precondition Failed: too many sessions", AccountConcurrencyBusy),
        ("HTTP 400 Bad Request: hardware not eligible", HardwareIneligible),
        ("HTTP 502 Bad Gateway", CapacityBusy),
        ("SSLEOFError: EOF occurred in violation of protocol", CapacityBusy),
        ("HTTP 401 Unauthorized: invalid_grant", ProviderAuthError),
        ("HTTP 429 Too Many Requests", ProviderRateLimited),
    ],
)
def test_p0_2_fast_fail_classifier(tmp_path: Path, stderr: str, exc_type: type[Exception]) -> None:
    def runner(argv, *, input=None, timeout=None, env=None):
        if argv[1] == "new":
            return subprocess.CompletedProcess(argv, 1, "", stderr)
        return subprocess.CompletedProcess(argv, 0, "", "")

    adapter = ColabAdapter(root=tmp_path, runner=runner, breaker_cooldown_s=600.0)
    offer = adapter.offers(HardwareNeeds())[0]
    with pytest.raises(exc_type):
        adapter.ensure("d1", _spec_for(offer), time.time() + 60, time.time() + 300)
    assert adapter.release("d1").never_created is True


def test_p0_2_circuit_breaker_on_429_and_fast_503_burst(tmp_path: Path) -> None:
    new_calls = 0

    def runner(argv, *, input=None, timeout=None, env=None):
        nonlocal new_calls
        if argv[1] == "new":
            new_calls += 1
            return subprocess.CompletedProcess(argv, 1, "", "HTTP 503 Service Unavailable")
        return subprocess.CompletedProcess(argv, 0, "", "")

    adapter = ColabAdapter(root=tmp_path, runner=runner, breaker_cooldown_s=300.0)
    offer = adapter.offers(HardwareNeeds())[0]

    # 3 consecutive fast (<5s) 503s trip the circuit breaker on the 3rd.
    with pytest.raises(CapacityBusy):
        adapter.ensure("d1", _spec_for(offer, "d1"), time.time() + 60, time.time() + 300)
    with pytest.raises(CapacityBusy):
        adapter.ensure("d2", _spec_for(offer, "d2"), time.time() + 60, time.time() + 300)
    with pytest.raises(ProviderRateLimited):
        adapter.ensure("d3", _spec_for(offer, "d3"), time.time() + 60, time.time() + 300)
    assert new_calls == 3

    # 4th attempt is short-circuited without invoking `colab new`.
    with pytest.raises(ProviderRateLimited):
        adapter.ensure("d4", _spec_for(offer, "d4"), time.time() + 60, time.time() + 300)
    assert new_calls == 3


def test_p0_3_anon_baseline_diff_clean_503_fast_path_and_proxy_guard(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def runner(argv, *, input=None, timeout=None, env=None):
        calls.append(argv)
        if argv[1] == "usage":
            return subprocess.CompletedProcess(argv, 0, "Balance: 120.5 CU remaining\n", "")
        if argv[1] == "sessions":
            # User has a pre-existing unrelated CPU session `[?] m-s-usercpu`.
            return subprocess.CompletedProcess(argv, 0, "[?] m-s-usercpu\n", "")
        if argv[1] == "new":
            return subprocess.CompletedProcess(argv, 1, "", "HTTP 503 Service Unavailable")
        return subprocess.CompletedProcess(argv, 0, "", "")

    adapter = ColabAdapter(root=tmp_path, runner=runner, usage_cache_ttl_s=60.0, breaker_cooldown_s=0)
    # First offers() populates usage cache.
    offer = adapter.offers(HardwareNeeds())[0]
    assert offer.account_balance == 120.5
    # Second offers() uses cache (no extra `usage` call).
    usage_before = sum(1 for c in calls if c[1] == "usage")
    assert adapter.offers(HardwareNeeds())[0].account_balance == 120.5
    assert sum(1 for c in calls if c[1] == "usage") == usage_before

    # Even with pre-existing `[?] m-s-usercpu`, baseline diff proves absence cleanly!
    with pytest.raises(CapacityBusy):
        adapter.ensure("d1", _spec_for(offer), time.time() + 60, time.time() + 300)

    # Clean 503 fast path: release() issues 0 subprocess calls (skips stop/sessions/usage)!
    calls_before_release = len(calls)
    rel = adapter.release("d1")
    assert rel.clean is True
    assert rel.never_created is True
    assert rel.balance == 120.5
    assert len(calls) == calls_before_release

    # ProxyCommand guard: send_control refuses SSH when session was recently seen absent.
    with pytest.raises(OSError, match="refusing SSH proxy-mode"):
        adapter.send_control("d1", 1, {"stop": True})


def test_p1_1_tiered_soft_cooldown_and_wake_waiting(tmp_path: Path) -> None:
    store = LocalFSStorage(storage_id="local", root=str(tmp_path / "store"))
    (tmp_path / "store" / "in").mkdir(parents=True)
    master = LocalMaster(tmp_path / "state", compute={}, storage={"local": store})
    master.create_grant(
        Grant(
            grant_id="g1",
            allowed_compute=("colab",),
            budgets={"CU": Budget(max_total=100)},
            readonly_roots=(str(tmp_path / "store" / "in"),),
            managed_output_prefix=str(tmp_path / "store" / "out"),
        )
    )
    now = 1000.0
    with master.db.transaction() as c:
        # 1st & 2nd failures: no cooldown yet.
        assert acquisition.record_capacity_failure(c, "colab", "acct1", "H100", now) == 0.0
        assert acquisition.record_capacity_failure(c, "colab", "acct1", "H100", now + 10) == 0.0
        # 3rd failure: 180s soft cooldown.
        cd3 = acquisition.record_capacity_failure(c, "colab", "acct1", "H100", now + 20)
        assert cd3 == pytest.approx(now + 200.0)
        # 6th failure: 600s soft cooldown.
        for i in range(3):
            cd6 = acquisition.record_capacity_failure(c, "colab", "acct1", "H100", now + 30 + i)
        assert cd6 == pytest.approx(now + 632.0)
        assert acquisition.capacity_cooldowns(c, "colab", "acct1", now + 40) == {
            "H100": pytest.approx(now + 632.0)
        }
        # Success resets streak and cooldown.
        acquisition.record_capacity_success(c, "colab", "acct1", "H100", now + 50)
        assert acquisition.capacity_cooldowns(c, "colab", "acct1", now + 50) == {}

        # wake_waiting wakes waiting_capacity runs in the same grant immediately.
        c.execute(
            """INSERT INTO run_acquisitions(
                run_id,grant_id,request_hash,spec_json,root_run_id,
                state,started_at,acquire_by,next_attempt_at
            ) VALUES('r1','g1','h1','{}','r1','waiting_capacity',?,?,?)""",
            (now, now + 3600, now + 300),
        )
        woken = acquisition.wake_waiting(c, "g1", now + 60)
        assert woken == 1
        row = c.execute("SELECT next_attempt_at FROM run_acquisitions WHERE run_id='r1'").fetchone()
        assert row["next_attempt_at"] == pytest.approx(now + 60)


def test_p1_2_lazy_storage_bind_and_diagnose_during_waiting(tmp_path: Path, http_root: str) -> None:
    def runner(argv, *, input=None, timeout=None, env=None):
        if argv[1] == "usage":
            return subprocess.CompletedProcess(argv, 0, "Balance: 100 CU remaining\n", "")
        if argv[1] == "new":
            return subprocess.CompletedProcess(argv, 1, "", "HTTP 503 Service Unavailable")
        return subprocess.CompletedProcess(argv, 0, "", "")

    colab = ColabAdapter(
        root=tmp_path / "slots",
        runner=runner,
        shapes={"G4": (48.0, 235, 3.60)},
        breaker_cooldown_s=0,
    )
    master = LocalMaster(
        tmp_path / "state",
        compute={"colab": colab},
        diag_level="DEBUG",
    )
    http_store = master.storage.locate(http_root + "/jobs")[0]
    bind_spy = MagicMock(wraps=http_store.bind)
    http_store.bind = bind_spy  # type: ignore[method-assign]
    master.create_grant(
        Grant(
            grant_id="g1",
            allowed_compute=("colab",),
            budgets={"CU": Budget(max_total=100)},
            managed_output_prefix=http_root + "/jobs",
        )
    )
    st = master.submit(
        "g1",
        TaskSpec(
            command=("python", "-c", "pass"),
            needs=HardwareNeeds(preferences=("G4",)),
            duration_s=600,
            acquire_timeout_s=3600,
        ),
    )
    assert st["phase"] == "waiting_capacity"
    # Lazy Storage Bind: 0 bind() calls on 503!
    assert bind_spy.call_count == 0
    # Diagnose works during waiting_capacity and returns recorded ops!
    diag = master.diagnose(st["run"], min_level="DEBUG")
    assert diag["run"] == st["run"]
    assert len(diag["records"]) > 0
    assert any(r.get("op") in ("admit", "colab", "dispatch", "release") for r in diag["records"])
