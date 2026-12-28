"""Ownership of credential and inventory work across controller races."""

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_maintenance import running
from test_wave1_lifecycle import record_success

from ml_orch_v2 import teardown
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter, RcloneTransport
from ml_orch_v2.master import DEV, TASK, LocalMaster
from ml_orch_v2.types import Budget, Grant, TaskSpec


@pytest.mark.parametrize("change", ["warm", "stop", "revoked", "finalizing", "token_revoked"])
def test_late_renewal_rechecks_task_before_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    now = time.time()
    cloud = MockCloudCompute(tmp_path / "cloud", {"H100": "running"})
    master = LocalMaster(tmp_path, {"mock": cloud}, clock=lambda: now)
    master.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
    job = master.submit("g", TaskSpec(("train",), duration_s=6000, keep_warm_s=60))
    did = job["device_lease"]
    row = master.db.one(DEV, did)
    now += master.drive_refresh_interval_s
    entered, resume = threading.Event(), threading.Event()
    workers: list[threading.Thread] = []

    def refresh() -> str:
        workers.append(threading.current_thread())
        entered.set()
        assert resume.wait(5)
        return "late credential"

    send = Mock()
    monkeypatch.setattr(cloud, "send_control", send)
    monkeypatch.setattr(master.storages["local"], "refresh_token", refresh, raising=False)
    monkeypatch.setattr(teardown, "_RENEWAL_WAIT_SECONDS", 0.05)
    try:
        master.refresh(row, now)
        assert entered.wait(1)
        if change == "warm":
            record_success(master, job)
            master.finish(row, "finished", now)
            assert master.db.one(DEV, did)["keep_warm_until"] == now + 60
        elif change == "stop":
            master.request_stop(job["run"], keep_device=True)
        else:
            with master.db.transaction() as c:
                c.execute(
                    {
                        "revoked": "UPDATE grants SET status='revoked'",
                        "finalizing": "UPDATE task_leases SET phase='finalizing'",
                        "token_revoked": "UPDATE task_leases SET token_revoked=1",
                    }[change]
                )
        live = master.db.one(DEV, did)
        assert live["phase"] == "active" and not live["release_requested"] and live["generation"] == 1
    finally:
        resume.set()
        for worker in workers:
            worker.join(timeout=2)
    assert not teardown.renewal_pending(master.root, row)
    send.assert_not_called()
    assert master.db.one(TASK, job["run"])["refreshed_at"] is None
    assert master.release(did)


def test_drive_observation_does_not_repeat_pending_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = time.time()
    cloud = MockCloudCompute(tmp_path / "cloud", {"H100": "running"})
    resume = threading.Event()
    entered = threading.Event()
    workers: list[threading.Thread] = []
    metadata: list[tuple[str, ...]] = []

    class Drive(RcloneTransport):
        def token(self, remote: str, min_ttl_s: float = 1800) -> tuple[str, float]:
            workers.append(threading.current_thread())
            entered.set()
            if not resume.wait(4):
                raise TimeoutError
            return "renewed", now + 3600

        def call(self, *args: str) -> bytes:
            metadata.append(args)
            assert args[0] == "lsjson"
            return b'{"ID":"terminal","Size":100}'

    initial = GDriveAdapter(Drive(), remote="lab")
    monkeypatch.setattr(initial, "folder", lambda uri: "folder")
    initial._tokens["lab"] = ("initial", now + 2000)
    first = LocalMaster(tmp_path, {"mock": cloud}, initial, clock=lambda: now)
    first.create_grant(
        Grant("g", ("mock",), managed_output_prefix="gdrive://lab/runs", budgets={"CU": Budget()})
    )
    job = first.submit("g", TaskSpec(("train",), duration_s=6000, heartbeat_timeout_s=6000))
    now += first.drive_refresh_interval_s
    # Two restarted controllers have empty token caches but share the binding reservation.
    peers = [
        LocalMaster(tmp_path, {"mock": cloud}, GDriveAdapter(Drive(), remote="lab"), clock=lambda: now)
        for _ in range(2)
    ]
    monkeypatch.setattr(teardown, "_RENEWAL_WAIT_SECONDS", 0.05)
    try:
        started = time.monotonic()
        peers[0].reconcile(now)
        assert entered.wait(1)
        peers[1].reconcile(now)
        assert time.monotonic() - started < 2
        assert len(workers) == 1 and workers[0].daemon
        assert not metadata
        assert first.db.one(TASK, job["run"])["phase"] == "running"
        errors = [e for e in first.db.events() if e["event_type"] == "storage_error"]
        assert len(errors) == 2
    finally:
        resume.set()
        for worker in workers:
            if worker is not threading.current_thread():
                worker.join(timeout=2)
    assert first.db.one(TASK, job["run"])["refreshed_at"] == now
    assert first.stop(job["run"])


def test_partial_renewal_start_retains_device_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    master, _, job = running(tmp_path)
    did = job["device_lease"]
    row = master.db.one(DEV, did)
    entered, resume, failed = threading.Event(), threading.Event(), threading.Event()
    started: list[threading.Thread] = []
    start = teardown._start_io

    def blocked() -> str:
        entered.set()
        assert resume.wait(5)
        return "renewed"

    def start_one(work):
        if teardown._supervised_renewal.get() and started:
            assert entered.wait(2)
            failed.set()
            raise OSError("second binding cannot start")
        worker = start(work)
        if teardown._supervised_renewal.get():
            started.append(worker)
        return worker

    store = SimpleNamespace(driver="local", refresh_token=blocked)
    monkeypatch.setattr(master.storage, "bindings", lambda *_: [("a", store, ""), ("b", store, "")])
    monkeypatch.setattr(teardown, "_start_io", start_one)
    pending: set[Future[None]] = set()
    abandon = threading.Event()
    try:
        with ThreadPoolExecutor(1) as pool:
            master._service_deadlines(pool, pool, {}, pending, False, abandon)
            assert failed.wait(2)
            abandon.set()
            pending.pop().result(timeout=2)
        assert len(teardown.pending_bindings(master.root, row)) == 1
        assert (did, False) in master._servicing
    finally:
        resume.set()
        for worker in started:
            worker.join(timeout=2)
        deadline = time.monotonic() + 2
        while master._servicing and time.monotonic() < deadline:
            time.sleep(0.01)
    assert not master._servicing and not teardown.renewal_pending(master.root, row)
    assert any(e["event_type"] == "maintenance_error" for e in master.db.events())
    assert master.stop(job["run"])


@pytest.mark.parametrize("started", [False, True])
def test_inventory_start_failure_preserves_only_started_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, started: bool
) -> None:
    key = teardown.InventoryProbe(tmp_path, "mock", False)
    launch = threading.Thread.start
    entered, resume = threading.Event(), threading.Event()
    workers: list[threading.Thread] = []

    def blocked() -> None:
        entered.set()
        assert resume.wait(5)

    def fail(worker: threading.Thread) -> None:
        if started:
            launch(worker)
            workers.append(worker)
            assert entered.wait(2)
        raise OSError("cannot start probe")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(threading.Thread, "start", fail)
            with pytest.raises(OSError, match="cannot start probe"):
                teardown.bounded_probe(blocked, 1, key=key)
        if started:
            with pytest.raises(teardown.ProbeExpired):
                teardown.bounded_probe(lambda: "duplicate", 0.05, key=key)
    finally:
        resume.set()
        for worker in workers:
            worker.join(timeout=2)
    assert teardown.bounded_probe(lambda: "fresh", 1, key=key) == "fresh"
