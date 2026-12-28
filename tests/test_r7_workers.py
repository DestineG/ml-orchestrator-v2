"""Drive renewal and inventory probes under concurrent controller activity."""

import threading
import time
from contextlib import closing, nullcontext
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest

from ml_orch_v2 import teardown
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter, RcloneTransport, drive_observation
from ml_orch_v2.master import DEV, TASK, LocalMaster
from ml_orch_v2.types import Budget, Grant, TaskSpec


@pytest.mark.parametrize("stage", ["metadata", "terminal", "deadline"])
def test_drive_checks_renewal_at_each_receipt_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    monkeypatch.setattr(teardown, "_RENEWAL_WAIT_SECONDS", 0.05)
    cloud = MockCloudCompute(tmp_path / "cloud", {"H100": "running"})
    entered, resume = threading.Event(), threading.Event()
    workers: list[threading.Thread] = []
    reads: list[str] = []

    class Drive(RcloneTransport):
        def token(self, remote: str, min_ttl_s: float = 1800) -> tuple[str, float]:
            workers.append(threading.current_thread())
            entered.set()
            if threading.current_thread() is not threading.main_thread():
                assert resume.wait(5)
            return "renewed", now + 7200

        def call(self, *args: str) -> bytes:
            assert args[0] == "lsjson"
            reads.append(args[-1].rsplit("/", 1)[1])
            if stage == "metadata" and len(reads) == 1:
                start_renewal()
            return b'{"ID":"object","Size":2}'

    source = GDriveAdapter(Drive(), remote="lab")
    source._tokens["lab"] = ("initial", now + 3600)
    monkeypatch.setattr(source, "folder", lambda uri: "folder")
    observer = GDriveAdapter(Drive(), remote="lab")
    monkeypatch.setattr(observer, "_object_request", lambda *args: nullcontext(BytesIO(b"{}")))
    with (
        closing(LocalMaster(tmp_path, {"mock": cloud}, source, clock=lambda: now)) as peer,
        closing(LocalMaster(tmp_path, {"mock": cloud}, observer, clock=lambda: now)) as master,
    ):
        peer.create_grant(
            Grant("g", ("mock",), managed_output_prefix="gdrive://lab/runs", budgets={"CU": Budget()})
        )
        job = peer.submit("g", TaskSpec(("train",), duration_s=6000, heartbeat_timeout_s=6000))
        row = master.db.one(DEV, job["device_lease"])

        def start_renewal() -> None:
            peer.refresh(row, now + peer.drive_refresh_interval_s)
            assert entered.wait(1) and teardown.renewal_pending(master.root, row)

        inspect = cloud.inspect

        def terminal(did: str | None = None):
            nonlocal now
            assert reads == ["terminal.json", "status.json", "latest.json"]
            now += 2
            cloud.allocations[job["device_lease"]] = "finished"
            return inspect(did)

        try:
            if stage == "terminal":
                observer._tokens["lab"] = ("expiring", now + 61)
                start_renewal()
                monkeypatch.setattr(cloud, "inspect", terminal)
            if stage == "deadline":
                start_renewal()
                master.reconcile(now=row["stop_by"])
            else:
                master.reconcile()
            assert len(workers) == 1 and workers[0].daemon
            assert len(reads) == {"deadline": 0, "metadata": 1, "terminal": 3}[stage]
            error = "deadline_probe_error" if stage == "deadline" else "storage_error"
            assert any(e["event_type"] == error for e in master.db.events())
            phase = master.db.one(TASK, job["run"])["phase"]
            assert phase == ("ended" if stage == "deadline" else "running")
        finally:
            resume.set()
            for worker in workers:
                if worker is not threading.current_thread():
                    worker.join(2)
        assert not teardown.renewal_pending(master.root, row)
        if stage != "deadline":
            assert peer.stop(job["run"])


@pytest.mark.parametrize("operation", ["stat", "list_tree", "exists"])
def test_drive_metadata_retries_honor_new_binding_reservations(
    monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    drive = GDriveAdapter(remote="lab")
    call = Mock(side_effect=ConnectionError("retry"))
    monkeypatch.setattr(drive.transport, "call", call)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    with (
        drive_observation(lambda: frozenset({"gdrive:lab"}) if call.called else frozenset()),
        pytest.raises(TimeoutError, match="renewal pending"),
    ):
        getattr(drive, operation)("gdrive://lab/input")
    call.assert_called_once()


@pytest.mark.parametrize("stage", ["copy_context", "Thread", "start"])
@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_probe_interrupted_before_launch_releases_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, error: type[BaseException]
) -> None:
    key = teardown.InventoryProbe(tmp_path, "provider", False)
    probe = Mock()
    with monkeypatch.context() as patch, pytest.raises(error):
        target = {"copy_context": teardown, "Thread": threading, "start": threading.Thread}[stage]
        patch.setattr(target, stage, Mock(side_effect=error))
        teardown.bounded_probe(probe, 1, key=key)
    probe.assert_not_called()
    assert teardown.bounded_probe(lambda: "fresh", 1, key=key) == "fresh"


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_probe_relays_worker_base_exception(tmp_path: Path, error: type[BaseException]) -> None:
    key = teardown.InventoryProbe(tmp_path, "provider", False)
    with pytest.raises(error, match="worker"):
        teardown.bounded_probe(Mock(side_effect=error("worker")), 1, key=key)
    assert teardown.bounded_probe(lambda: "fresh", 1, key=key) == "fresh"


def test_late_probe_thread_is_disarmed_before_relinquishing_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = teardown.InventoryProbe(tmp_path, "provider", False)
    queued: list[threading.Thread] = []
    probe = Mock()

    def interrupt(worker: threading.Thread) -> None:
        queued.append(worker)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(threading.Thread, "start", interrupt)
        teardown.bounded_probe(probe, 1, key=key)

    def successor() -> str:
        (late,) = queued
        late.start()
        late.join(1)
        assert not late.is_alive()
        return "fresh"

    assert teardown.bounded_probe(successor, 2, key=key) == "fresh"
    probe.assert_not_called()


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt, SystemExit])
def test_abandoned_launch_excludes_targeted_peer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
) -> None:
    full = teardown.InventoryProbe(tmp_path, "provider", False)
    targeted = teardown.InventoryProbe(tmp_path, "provider", True)
    entered, resume = threading.Event(), threading.Event()
    start = threading.Thread.start
    workers: list[threading.Thread] = []

    def probe() -> None:
        entered.set()
        assert resume.wait(5)

    def interrupted(worker: threading.Thread) -> None:
        start(worker)
        workers.append(worker)
        assert entered.wait(1)
        raise error

    other = Mock(return_value="fresh")
    try:
        with monkeypatch.context() as patch, pytest.raises(error):
            patch.setattr(threading.Thread, "start", interrupted)
            teardown.bounded_probe(probe, 1, key=full)
        with pytest.raises(teardown.ProbeExpired):
            teardown.bounded_probe(other, 1, key=targeted)
        other.assert_not_called()
    finally:
        resume.set()
        for worker in workers:
            worker.join(2)
    assert teardown.bounded_probe(other, 1, key=targeted) == "fresh"
