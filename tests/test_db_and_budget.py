import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from threading import Barrier

import pytest

from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.master import DEV, LocalMaster, costs
from ml_orch_v2.types import Budget, BudgetExceeded, Grant, HardwareNeeds, OrchError, TaskSpec

TASK = TaskSpec(("test",), needs=HardwareNeeds(("H100",)))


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


def test_released_estimate_through_confirmation(cloud):
    did = cloud.submit("g", TASK)["device_lease"]
    cloud.release(did)
    with cloud.db.transaction() as c:
        for delta, expected in [(1800, 2.5), (7200, 10)]:
            c.execute("UPDATE device_leases SET released_at=created_at+?", (delta,))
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


@pytest.mark.parametrize("balance,floor", [(None, 1000), (0, None), (None, None)])
def test_optional_balance_check(cloud, balance, floor):
    backend = cloud.compute["mock"]
    backend.catalog = [replace(backend.catalog[0], account_balance=balance)]
    cloud.create_grant(Grant("optional", ("mock",), budgets={"CU": Budget(5, floor)}))
    if floor is not None and balance is None:
        with pytest.raises(BudgetExceeded):
            cloud.submit("optional", TASK)
        return
    t = cloud.submit("optional", TASK)
    assert cloud.db.one(DEV, t["device_lease"])["balance_before"] == balance


@pytest.mark.parametrize("budget", [Budget(2), Budget(None, 98)])
def test_unaffordable_offers_do_not_consume_retry_or_attempt(cloud, budget):
    backend = cloud.compute["mock"]
    backend.faults["L4"] = "running"
    cloud.create_grant(Grant("cheap", ("mock",), budgets={"CU": budget}, max_retries_per_run=0))
    spec = replace(TASK, needs=HardwareNeeds(("H100", "A100", "L4")))
    result = cloud.submit("cheap", spec, "key")
    assert cloud.submit("cheap", spec, "key") == result
    assert cloud.db.one("SELECT attempt_no FROM task_leases")["attempt_no"] == 1
    assert [d["rate_per_hour"] for d in cloud.db.rows("SELECT * FROM device_leases")] == [1]


def test_plan_order_and_disk_headroom(cloud):
    cloud.create_grant(Grant("speed", ("mock",), budgets={"CU": Budget()}))
    assert cloud.plan("speed")[0].hardware == "H100"
    assert cloud.plan("speed", prefer="cost")[0].hardware == "L4"
    assert cloud.plan("speed", HardwareNeeds(disk_gb=51), prefer="speed")[0].warnings == (
        "DISK_HEADROOM_BELOW_2X",
    )
    assert not cloud.plan("speed", HardwareNeeds(disk_gb=50))[0].warnings
    with pytest.raises(OrchError):
        cloud.plan("g", prefer="unknown")


@pytest.mark.parametrize("denied", [False, True])
def test_posix_state_permissions_are_best_effort(tmp_path, monkeypatch, denied):
    import os
    from types import SimpleNamespace

    from ml_orch_v2 import db

    root = tmp_path / "state"
    root.mkdir()
    path = root / "state.db"
    path.touch()
    native = os.name != "nt"
    supports_modes = False
    if native:
        # Some POSIX mounts (including WSL DrvFS) ignore mode bits.
        root.chmod(0o755)
        path.chmod(0o644)
        supports_modes = root.stat().st_mode & 0o777 == 0o755 and path.stat().st_mode & 0o777 == 0o644
    else:
        # Exercise the POSIX branch on Windows without changing the platform for pathlib.
        monkeypatch.setattr(db, "os", SimpleNamespace(name="posix"))

    calls = []
    chmod = type(path).chmod

    def record(target, mode):
        calls.append((target, mode))
        if denied:
            raise PermissionError()
        if native:
            chmod(target, mode)

    monkeypatch.setattr(type(path), "chmod", record)
    database = db.Database(path)
    assert calls == [(root, 0o700), (path, 0o600)]
    assert database.one("PRAGMA integrity_check")["integrity_check"] == "ok"
    if supports_modes and not denied:
        assert root.stat().st_mode & 0o777 == 0o700
        assert path.stat().st_mode & 0o777 == 0o600
