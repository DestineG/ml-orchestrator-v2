"""Blocked provider calls must leave both controller and interpreter shutdown bounded."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor, thread
from pathlib import Path
from types import SimpleNamespace

import pytest

from ml_orch_v2 import teardown
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.master import TASK, LocalMaster, ProbeExpired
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


def test_targeted_reads_share_one_slot_beside_full_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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

    monkeypatch.setattr(cloud, "inspect", inspect)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(a._inventory, "mock", "d1")
        try:
            assert entered.wait(2)
            # Timing out in the queue must not mark an active provider call as abandoned.
            with pytest.raises(ProbeExpired):
                b._inventory("mock", "d2", timeout=0.05)
            assert b._inventory("mock", timeout=1) == ({}, set())
            assert calls == ["d1", None]
        finally:
            resume.set()
        assert first.result(timeout=2) == ({}, set())
    assert b._inventory("mock", "d2", timeout=1) == ({}, set())
    assert calls == ["d1", None, "d2"]
