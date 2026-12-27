"""Blocked provider calls must leave both controller and interpreter shutdown bounded."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, thread
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ml_orch_v2 import teardown
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.remote import transport_cancelled
from ml_orch_v2.master import DEV, TASK, LocalMaster, ProbeExpired
from ml_orch_v2.types import Budget, Grant, InspectResult, TaskSpec


def test_blocked_store_workers_do_not_join_at_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = time.time()
    cloud = MockCloudCompute(tmp_path / "cloud", dict.fromkeys(("H100", "A100", "L4"), "running"))
    controller = LocalMaster(tmp_path, {"mock": cloud}, clock=lambda: now)
    controller.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
    job = controller.submit("g", TaskSpec(("train",)))
    now += controller.drive_refresh_interval_s

    saturated, resume = threading.Event(), threading.Event()
    lock = threading.Lock()
    workers: list[threading.Thread] = []

    def blocked() -> str:
        with lock:
            workers.append(threading.current_thread())
            if len(workers) == 16:
                saturated.set()
        if not resume.wait(10):
            raise TimeoutError
        return "renewed"

    store = SimpleNamespace(driver="local", refresh_token=blocked)
    bindings = [(f"store-{index}", store, "") for index in range(20)]
    monkeypatch.setattr(controller.storage, "bindings", lambda *_: bindings)
    monkeypatch.setattr(teardown, "_DRAIN_SECONDS", 0.15)
    monkeypatch.setattr(teardown, "_RENEWAL_WAIT_SECONDS", 0.05)
    # CPython joins every registered executor worker at exit, including daemons.
    queues = thread._threads_queues
    baseline = set(queues)
    try:
        with controller._maintenance():
            assert saturated.wait(3)
            started = time.monotonic()
        assert time.monotonic() - started < 1.5
        assert (job["device_lease"], False) in controller._servicing
        assert len(workers) == 16 and all(worker.daemon for worker in workers)
        assert not [worker for worker in set(queues) - baseline if worker.is_alive()]
    finally:
        resume.set()
        deadline = time.monotonic() + 4
        while controller._servicing and time.monotonic() < deadline:
            time.sleep(0.01)
    assert not controller._servicing
    assert len(workers) == 20 and len(set(workers)) == 16
    assert controller.db.one(TASK, job["run"])["refreshed_at"] == now
    controller.stop(job["run"])


@pytest.mark.parametrize("bindings", [1, 2])
def test_foreground_renewal_is_bounded_and_deduplicated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bindings: int
) -> None:
    now = time.time()
    cloud = MockCloudCompute(tmp_path / "cloud", {"H100": "running"})
    a, b = (LocalMaster(tmp_path, {"mock": cloud}, clock=lambda: now) for _ in range(2))
    a.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
    job = a.submit("g", TaskSpec(("train",), duration_s=6000, heartbeat_timeout_s=6000))
    now += a.drive_refresh_interval_s
    device = a.db.one(DEV, job["device_lease"])
    task = a.db.one(TASK, job["run"])
    workers: list[threading.Thread] = []
    entered, resume = threading.Event(), threading.Event()

    def blocked() -> str:
        workers.append(threading.current_thread())
        if len(workers) == bindings:
            entered.set()
        if not resume.wait(5):
            raise TimeoutError
        return "renewed"

    store = SimpleNamespace(driver="local", refresh_token=blocked)
    locations = [(f"store-{i}", store, "") for i in range(bindings)]
    for controller in (a, b):
        monkeypatch.setattr(controller.storage, "bindings", lambda *_: locations)
    send = Mock()
    monkeypatch.setattr(cloud, "send_control", send)
    monkeypatch.setattr(teardown, "_RENEWAL_WAIT_SECONDS", 0.1)
    try:
        started = time.monotonic()
        a.reconcile(now)
        assert time.monotonic() - started < 1.5 and entered.wait(1)
        b.refresh(device, now)
        a.refresh(device, now)
        assert len(workers) == bindings
        assert all(w.daemon and w.is_alive() and w not in thread._threads_queues for w in workers)
        assert b.stop(job["run"])
    finally:
        resume.set()
        for worker in workers:
            worker.join(timeout=2)
    assert all(not w.is_alive() for w in workers)
    send.assert_not_called()
    assert a.db.one(TASK, job["run"])["refreshed_at"] == task["refreshed_at"]


def test_late_renewal_persists_without_rolling_back_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = time.time()
    cloud = MockCloudCompute(tmp_path / "cloud", {"H100": "running"})
    master = LocalMaster(tmp_path, {"mock": cloud}, clock=lambda: now)
    master.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
    job = master.submit("g", TaskSpec(("train",), duration_s=6000))
    device = master.db.one(DEV, job["device_lease"])
    tid = master.db.one(TASK, job["run"])["task_lease_id"]
    started, resume = threading.Event(), threading.Event()
    workers: list[threading.Thread] = []

    def delayed(key: str) -> tuple[str, float]:
        workers.append(threading.current_thread())
        started.set()
        if not resume.wait(5):
            raise TimeoutError
        return key, now + 5000

    monkeypatch.setattr(teardown, "_RENEWAL_WAIT_SECONDS", 0.1)
    try:
        master._renew_stores(device, tid, now, {}, ["slow"], delayed)
        assert started.wait(1) and workers[0].is_alive()
        master._renew_stores(device, tid, now + 1, {}, ["fast"], lambda key: (key, now + 6000))
    finally:
        resume.set()
        for worker in workers:
            worker.join(timeout=2)
    row = master.db.one(TASK, job["run"])
    assert row["refreshed_at"] == now + 1
    assert json.loads(row["token_expiries_json"]) == {"fast": now + 6000, "slow": now + 5000}
    assert master.stop(job["run"])


@pytest.mark.parametrize(
    "queries",
    [(None, None, "d1", "d1", "d2", "d3"), ("d1", "d2", None, "d3")],
)
def test_abandoned_inventory_blocks_all_queries_for_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, queries: tuple[str | None, ...]
) -> None:
    cloud = MockCloudCompute(tmp_path / "cloud")
    other = MockCloudCompute(tmp_path / "other")
    a, b = (LocalMaster(tmp_path, {"mock": cloud, "other": other}) for _ in range(2))
    entered, resume = threading.Event(), threading.Event()
    workers: list[threading.Thread] = []
    calls: list[str | None] = []

    def inspect(did: str | None) -> list[InspectResult]:
        calls.append(did)
        workers.append(threading.current_thread())
        entered.set()
        if not resume.wait(10):
            raise TimeoutError
        return [InspectResult("d1", f"backend-{len(calls)}", "running")]

    monkeypatch.setattr(cloud, "inspect", inspect)
    try:
        for index, did in enumerate(queries):
            with pytest.raises(ProbeExpired):
                (b if index else a)._inventory("mock", did, timeout=0.05)
            assert entered.wait(1)
        assert calls == [queries[0]]
        assert b._inventory("other", timeout=1) == ({}, set())
    finally:
        resume.set()
        for worker in workers:
            worker.join(timeout=2)
    # The abandoned reply is discarded. Both callers get their own fresh observation.
    assert a._inventory("mock", "d1", timeout=1)[0]["d1"].backend_ref == "backend-2"
    assert b._inventory("mock", timeout=1)[0]["d1"].backend_ref == "backend-3"
    assert calls == [queries[0], "d1", None]


def test_abandoned_full_scan_blocks_warm_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud = MockCloudCompute(tmp_path / "cloud")
    a, b = (LocalMaster(tmp_path, {"mock": cloud}) for _ in range(2))
    entered, resume = threading.Event(), threading.Event()
    calls: list[tuple[str | None, bool]] = []
    workers: list[threading.Thread] = []
    row = {"device_lease_id": "d1", "generation": 3, "previous_image_uuid": ""}
    offer, spec = cloud.catalog[0], TaskSpec(("train",))
    fresh = InspectResult("d1", "fresh", "finished", generation=3)

    def inspect(did: str | None) -> list[InspectResult]:
        workers.append(threading.current_thread())
        calls.append((did, transport_cancelled()))
        if did is None:
            entered.set()
            assert resume.wait(5)
            return [InspectResult("d1", "stale", "finished")]
        return [fresh]

    monkeypatch.setattr(cloud, "inspect", inspect)
    monkeypatch.setattr(b, "_cancelled", lambda did, gen: (did, gen) == ("d1", 3))
    try:
        with pytest.raises(ProbeExpired):
            a._inventory("mock", timeout=0.05)
        assert entered.wait(1)
        assert b._warm_inventory(row, offer, spec, None) == []
        assert b._warm_inventory(row, offer, spec, "d1") == []
        assert calls == [(None, False)]
    finally:
        resume.set()
        if workers:
            workers[0].join(timeout=2)

    assert b._warm_inventory(row, offer, spec, None) == [fresh]
    assert calls == [(None, False), ("d1", True)]
    assert workers[-1].daemon and workers[-1] is not threading.current_thread()
    assert not transport_cancelled()


@pytest.mark.parametrize("warm", [False, True], ids=("reconcile", "warm"))
def test_targeted_reads_share_one_slot_beside_full_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, warm: bool
) -> None:
    cloud = MockCloudCompute(tmp_path / "cloud")
    a, b = (LocalMaster(tmp_path, {"mock": cloud}) for _ in range(2))
    entered, resume = threading.Event(), threading.Event()
    calls: list[str | None] = []

    def inspect(did: str | None) -> list[InspectResult]:
        calls.append(did)
        if did == "d1":
            entered.set()
            assert resume.wait(5)
        return []

    def targeted_read() -> None:
        if warm:
            row = {"device_lease_id": "d1", "generation": 3, "previous_image_uuid": ""}
            assert a._warm_inventory(row, cloud.catalog[0], TaskSpec(("train",)), None) == []
        else:
            assert a._inventory("mock", "d1") == ({}, set())

    monkeypatch.setattr(cloud, "inspect", inspect)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(targeted_read)
        try:
            assert entered.wait(2)
            # Timing out in the queue must not mark an active provider call as abandoned.
            with pytest.raises(ProbeExpired):
                b._inventory("mock", "d2", timeout=0.05)
            assert b._inventory("mock", timeout=1) == ({}, set())
            assert calls == ["d1", None]
        finally:
            resume.set()
        first.result(timeout=2)
    assert b._inventory("mock", "d2", timeout=1) == ({}, set())
    assert calls == ["d1", None, "d2"]
