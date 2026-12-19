import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from threading import Barrier

import pytest

from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.master import DEV, LocalMaster, costs
from ml_orch_v2.types import Budget, BudgetExceeded, Grant, OrchError, TaskSpec

TASK = TaskSpec(("test",))


@pytest.fixture
def cloud(tmp_path):
    adapter = MockCloudCompute(tmp_path / "cloud", {"H100": "running"})
    with closing(LocalMaster(tmp_path, {"mock": adapter})) as m:
        m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget(10, 90)}))
        yield m


def test_shared_wal_and_rollback(cloud):
    with closing(cloud.db.connect()) as c:
        for name, expected in [
            ("foreign_keys", 1),
            ("busy_timeout", 10000),
            ("synchronous", 1),
            ("journal_mode", "wal"),
        ]:
            assert c.execute(f"pragma {name}").fetchone()[0] == expected
    with pytest.raises(sqlite3.IntegrityError), cloud.db.transaction() as c:
        c.execute("UPDATE grants SET name='bad'")
        c.execute("UPDATE grants SET max_concurrent_devices=0")
    assert cloud.db.one("SELECT name FROM grants")["name"] == "g"


@pytest.mark.parametrize(
    "assignment",
    ["device_released=1", "generation=-1", "phase='idle'", "stop_by=create_by-1", "actual_cost=-1"],
)
def test_device_checks(cloud, assignment):
    cloud.submit("g", TASK)
    with pytest.raises(sqlite3.IntegrityError), cloud.db.transaction() as c:
        c.execute("UPDATE device_leases SET " + assignment)


def test_generation_and_task_result_constraints(cloud):
    task = cloud.submit("g", TASK)
    with pytest.raises(sqlite3.IntegrityError), cloud.db.transaction() as c:
        c.execute(
            """INSERT INTO task_leases(task_lease_id,run_id,grant_id,device_lease_id,generation,
                  phase,spec_json,created_at) VALUES('x','y','g',?,1,'running','{}',0)""",
            (task["device_lease"],),
        )
    for assignment in ("generation=NULL", "phase='ended'", "task_result='failed'"):
        with pytest.raises(sqlite3.IntegrityError), cloud.db.transaction() as c:
            c.execute("UPDATE task_leases SET " + assignment)


def test_charged_once_settlement_and_incremental_extension(cloud):
    run = cloud.submit("g", TASK)["run"]
    with cloud.db.transaction() as c:
        assert costs(c, "g", "CU") == (0, 5)
        assert costs(c, "g", "USD") == (0, 0)
    cloud.extend(run, 3600)
    with pytest.raises(BudgetExceeded):
        cloud.extend(run, 1)
    cloud.compute["mock"].actual_cost = 2.5
    cloud.stop(run)
    with cloud.db.transaction() as c:
        assert costs(c, "g", "CU") == (2.5, 0)
    with pytest.raises(BudgetExceeded):
        cloud.submit("g", replace(TASK, duration_s=7200))


@pytest.mark.parametrize("budget", [Budget(None, 96), Budget(4), None])
def test_balance_total_and_unapproved_unit(cloud, budget):
    cloud.create_grant(Grant("b", ("mock",), budgets={"CU": budget} if budget else {}))
    with pytest.raises(BudgetExceeded):
        cloud.submit("b", TASK)
    assert not cloud.leases()


def test_released_estimate_capped_at_stop(cloud):
    did = cloud.submit("g", TASK)["device_lease"]
    cloud.release(did)
    with cloud.db.transaction() as c:
        for delta, expected in [(1800, 2.5), (9999, 5)]:
            c.execute("UPDATE device_leases SET last_seen_at=created_at+?", (delta,))
            assert costs(c, "g", "CU") == (0, expected)


def test_request_hash_and_generation_unique(cloud):
    first = cloud.submit("g", TASK, "key")
    assert cloud.submit("g", TASK, "key") == first
    with pytest.raises(OrchError, match="conflict"):
        cloud.submit("g", replace(TASK, command=("other",)), "key")


def test_mlo08_concurrent_siblings_and_atomic_admission(cloud):
    barrier = Barrier(2)

    def submit(master):
        barrier.wait()
        return master.submit("g", TASK)

    with closing(LocalMaster(cloud.root, cloud.compute)) as sibling, ThreadPoolExecutor(2) as pool:
        tasks = list(pool.map(submit, [cloud, sibling]))
        assert len({s["device_lease"] for s in tasks}) == 2
        sibling.reconcile()
        assert len(cloud.leases()) == len(sibling.leases()) == 2
        with pytest.raises(BudgetExceeded, match="concurrency"):
            sibling.submit("g", TASK)
        for task in tasks:
            assert not sibling.db.one(DEV, task["device_lease"])["release_requested"]
        assert all(e["event_type"] == "dispatch" for e in sibling.db.events())


def test_concurrent_identical_requests_only_dispatch_once(cloud):
    barrier = Barrier(2)

    def submit(m):
        barrier.wait()
        return m.submit("g", TASK, "same")["run"]

    with closing(LocalMaster(cloud.root, cloud.compute)) as peer, ThreadPoolExecutor(2) as pool:
        assert len(set(pool.map(submit, [cloud, peer]))) == 1
    assert len(cloud.leases()) == 1
    assert len(cloud.db.events()) == 1


def test_repeated_release_preserves_proof(cloud, monkeypatch):
    did = cloud.submit("g", TASK)["device_lease"]
    assert cloud.release(did)
    before = cloud.db.one(DEV, did)
    monkeypatch.setattr(cloud.compute["mock"], "release", lambda *args: pytest.fail("duplicate release"))
    assert cloud.release(did)
    assert cloud.db.one(DEV, did) == before


def test_event_cursor_and_revocation(cloud):
    task = cloud.submit("g", TASK)
    first = cloud.db.events(run=task["run"])[0]
    cloud.revoke("g")
    assert cloud.db.events(after=first["event_id"])[0]["event_type"] == "released"
    with pytest.raises(OrchError):
        cloud.submit("g", TASK)
