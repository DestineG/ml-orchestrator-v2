"""One-shot credential delivery and retryable deadline maintenance."""

import json
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, wait
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ml_orch_v2 import cli, teardown
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.master import DEV, TASK, LocalMaster
from ml_orch_v2.types import Budget, Grant, Json, ReleaseResult, TaskSpec


def running(root: Path) -> tuple[LocalMaster, MockCloudCompute, Json]:
    now = time.time()
    cloud = MockCloudCompute(root / "cloud", {"H100": "running"})
    master = LocalMaster(root, {"mock": cloud}, clock=lambda: now)
    master.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
    job = master.submit("g", TaskSpec(("train",), duration_s=6000, heartbeat_timeout_s=6000))
    now += master.drive_refresh_interval_s
    return master, cloud, job


def test_one_shot_reconcile_delivers_two_second_renewal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    master, cloud, job = running(tmp_path)
    expiry = master.clock() + 3600

    def renew(remote: str) -> str:
        time.sleep(2)
        return "renewed"

    store = SimpleNamespace(driver="gdrive", refresh_token=renew, token_expires_at=expiry)
    monkeypatch.setattr(master.storage, "bindings", lambda *_: [("drive", store, "gdrive://test/")])
    send = Mock()
    monkeypatch.setattr(cloud, "send_control", send)
    monkeypatch.setattr(cli, "LocalMaster", lambda *args, **kwargs: master)
    monkeypatch.setattr(sys, "argv", ["ml-orch-v2", "--json", "reconcile"])
    assert cli.main() == 0
    assert "renewal_pending" not in json.loads(capsys.readouterr().out)["data"][0]
    send.assert_called_once_with(
        job["device_lease"], 1, {"storage_id": "drive", "access_token": "renewed", "expires_at": expiry}
    )
    task = master.db.one(TASK, job["run"])
    assert task["refreshed_at"] == master.clock()
    assert json.loads(task["token_expiries_json"]) == {"drive": expiry}
    assert master.stop(job["run"])


@pytest.mark.parametrize(
    "field, timeout, cap",
    [("api_timeout_s", 0.1, 20.0), ("store_timeout", 0.1, 20.0), ("api_timeout_s", 600, 0.1)],
)
def test_cli_reports_pending_renewal_without_waiting_for_hung_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    field: str,
    timeout: float,
    cap: float,
) -> None:
    master, _, job = running(tmp_path)
    resume = threading.Event()
    workers: list[threading.Thread] = []

    def blocked() -> str:
        workers.append(threading.current_thread())
        if not resume.wait(5):
            raise TimeoutError
        return "renewed"

    store = SimpleNamespace(driver="local", refresh_token=blocked, **{field: timeout})
    monkeypatch.setattr(master.storage, "bindings", lambda *_: [("store", store, "")])
    monkeypatch.setattr(teardown, "_RENEWAL_WAIT_SECONDS", cap)
    monkeypatch.setattr(cli, "LocalMaster", lambda *args, **kwargs: master)

    def invoke(*args: str) -> Json:
        monkeypatch.setattr(sys, "argv", ["ml-orch-v2", "--json", *args])
        assert cli.main() == 0
        result: Json = json.loads(capsys.readouterr().out)
        return result

    try:
        started = time.monotonic()
        assert invoke("run", "status", job["run"])["data"]["renewal_pending"] is True
        assert invoke("reconcile")["data"][0]["renewal_pending"] is True
        assert time.monotonic() - started < 2
        assert len(workers) == 1 and workers[0].daemon
        assert master.db.one(TASK, job["run"])["refreshed_at"] is None
        events = master.db.events(run=job["run"])
        assert any(e["event_type"] == "refresh_pending" for e in events)
        records = master.diagnose(job["run"], op="oauth")["records"]
        assert any(r["level"] == "WARN" and r["error_code"] == "TIMEOUT" for r in records)
    finally:
        resume.set()
        for worker in workers:
            worker.join(timeout=2)
    assert "renewal_pending" not in master.status(job["run"])
    assert master.db.one(TASK, job["run"])["refreshed_at"] == master.clock()
    assert master.stop(job["run"])


def test_renewal_wait_cap_is_shared_by_devices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    master, _, first = running(tmp_path)
    second = master.submit("g", TaskSpec(("train",), duration_s=6000, heartbeat_timeout_s=6000))
    now = master.clock() + master.drive_refresh_interval_s
    monkeypatch.setattr(master, "clock", lambda: now)
    resume = threading.Event()
    workers: list[threading.Thread] = []

    def renew() -> str:
        workers.append(threading.current_thread())
        if not resume.wait(5):
            raise TimeoutError
        return "renewed"

    monkeypatch.setattr(master.storages["local"], "refresh_token", renew, raising=False)
    monkeypatch.setattr(teardown, "_RENEWAL_WAIT_SECONDS", 0.1)
    waiting = Mock(wraps=wait)
    monkeypatch.setattr(teardown, "wait", waiting)
    try:
        master.reconcile(now)
        # Inventory probes have a separate, larger timeout.
        limits = [call.kwargs["timeout"] for call in waiting.call_args_list]
        assert [limit for limit in limits if limit <= 0.1] == [0.1, pytest.approx(0, abs=0.01)]
        for job in (first, second):
            assert master.status(job["run"])["renewal_pending"]
    finally:
        resume.set()
        for worker in workers:
            worker.join(timeout=2)
    assert master.stop(first["run"]) and master.stop(second["run"])


def test_store_start_oserror_allows_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    master, _, job = running(tmp_path)
    row = master.db.one(DEV, job["device_lease"])
    monkeypatch.setattr(master.storages["local"], "refresh_token", lambda: "renewed", raising=False)
    with monkeypatch.context() as patch:
        patch.setattr(teardown, "_start_io", Mock(side_effect=OSError("worker unavailable")))
        with pytest.raises(OSError):
            master.refresh(row, master.clock())
    assert not teardown.renewal_pending(master.root, row)
    master.refresh(row, master.clock())
    assert master.db.one(TASK, job["run"])["refreshed_at"] == master.clock()
    assert master.stop(job["run"])


@pytest.mark.parametrize("failure", ["submit", "cancel", "_start_io", "_supervise_io"])
def test_next_scan_releases_paid_lease_after_worker_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    master, cloud, job = running(tmp_path)
    did = job["device_lease"]
    expired = master.db.one(DEV, did)["stop_by"] + 1
    monkeypatch.setattr(master, "clock", lambda: expired)
    retry_at: dict[tuple[str, bool], float] = {}
    pending: set[Future[None]] = set()
    abandon = threading.Event()

    def scan() -> None:
        master._service_deadlines(pool, None, retry_at, pending, True, abandon)
        pending.pop().result(timeout=3)

    with ThreadPoolExecutor(1) as pool:
        with monkeypatch.context() as patch:
            fail = Mock(side_effect=RuntimeError("worker unavailable"))
            if failure == "submit":
                patch.setattr(pool, "submit", fail)
                with pytest.raises(RuntimeError, match="worker unavailable"):
                    scan()
            elif failure == "cancel":
                cancelled: Future[None] = Future()
                cancelled.cancel()
                patch.setattr(pool, "submit", Mock(return_value=cancelled))
                with pytest.raises(CancelledError):
                    scan()
            else:
                patch.setattr(teardown, failure, fail)
                scan()
                assert any(e["event_type"] == "maintenance_error" for e in master.db.events())
        assert master.db.one(DEV, did)["release_requested"] and did in cloud.allocations
        assert not master._servicing
        scan()
    assert not master._servicing and did not in cloud.allocations
    assert master.db.one(DEV, did)["device_released"]


def test_late_supervisor_failure_keeps_running_workers_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    master, cloud, job = running(tmp_path)
    did = job["device_lease"]
    master.request_release(did, "STOP")
    started, resume = threading.Event(), threading.Event()
    workers: list[threading.Thread] = []
    release = cloud.release

    def blocked(device: str, backend_ref: str | None = None) -> ReleaseResult:
        started.set()
        assert resume.wait(5)
        return release(device, backend_ref)

    def supervise(abandon: threading.Event, work: Callable[[], None]) -> None:
        workers.append(teardown._start_io(work))
        assert started.wait(3)
        raise RuntimeError("lost supervisor")

    monkeypatch.setattr(cloud, "release", blocked)
    monkeypatch.setattr(teardown, "_supervise_io", supervise)
    pending: set[Future[None]] = set()
    try:
        with ThreadPoolExecutor(1) as pool:
            master._service_deadlines(pool, None, {}, pending, False, threading.Event())
            pending.pop().result(timeout=4)
        assert started.is_set() and (did, True) in master._servicing
    finally:
        resume.set()
        for worker in workers:
            worker.join(timeout=2)
    assert not master._servicing and master.db.one(DEV, did)["device_released"]
