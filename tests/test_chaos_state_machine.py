"""Offline state-machine scenarios and compatibility checks for generated worker code."""

import ast
import inspect
import json
import random
import subprocess
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from ml_orch_v2.acquisition import RUN
from ml_orch_v2.adapters import _transport, health, remote
from ml_orch_v2.adapters.compute_slurm import SlurmAdapter
from ml_orch_v2.agent import node_agent
from ml_orch_v2.master import TASK, ProbeExpired, costs
from ml_orch_v2.types import (
    BalanceBelowFloor,
    EnsureSpec,
    InspectResult,
    Json,
    LifecycleMode,
    Offer,
    StaleLease,
    TaskSpec,
)

if TYPE_CHECKING:
    from tests.chaos_harness import ChaosCluster, ChaosComputeAdapter, ControllerCrash
else:
    from chaos_harness import ChaosCluster, ChaosComputeAdapter, ControllerCrash


@pytest.fixture
def cluster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[ChaosCluster]:
    mode: LifecycleMode = getattr(request, "param", "paid_ephemeral")
    with closing(ChaosCluster(tmp_path, monkeypatch, mode, peers=3)) as group:
        yield group
        group.drain()


JOB = TaskSpec(("train",), duration_s=300)


@pytest.mark.parametrize("operation", ["duplicate", "duplicate_pending", "reuse", "control", "release"])
def test_swallowed_boundary_failure_survives_step_and_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    with closing(ChaosCluster(tmp_path, monkeypatch)) as group:
        ledger = group.ledger
        if operation == "duplicate_pending":
            ledger.faults.add("late")
        job = group.step(group.peers[0].submit, "g", JOB)
        did = job["device_lease"]
        index = ledger.pending if operation == "duplicate_pending" else ledger.instances
        original = index[did]
        provider = ChaosComputeAdapter(ledger)
        spec = EnsureSpec(Offer("gpu", "L4", 24, 100), JOB, f"{did}:1:t")

        def swallowed() -> None:
            try:
                if operation == "control":
                    provider.send_control(did, 9, {})
                elif operation == "release":
                    provider.release(did, "wrong-ref")
                else:
                    provider.ensure(did, spec, 1, 2, did if operation == "reuse" else None)
            except Exception:  # noqa: BLE001 - model the controller's best-effort boundary
                return

        with pytest.raises(AssertionError):
            group.step(swallowed)
        assert len(ledger.violations) == 1
        assert index[did] is original and ledger.allocations[original.ref] is original
        if operation.startswith("duplicate"):
            assert len(ledger.allocations) == 2
            assert "duplicate cold allocation" in ledger.violations[0]
        with pytest.raises(AssertionError):
            group.drain()


def test_c1_release_revision_aba(cluster: ChaosCluster) -> None:
    a, b, _ = cluster.peers
    prior = cluster.step(b.submit, "g", JOB)
    assert cluster.step(a.stop, prior["run"])
    baseline = cluster.device(prior["device_lease"])["release_rev"]
    assert baseline > 0
    old = cluster.step(a.submit, "g", JOB)
    did = old["device_lease"]
    with ThreadPoolExecutor(1) as pool:
        with cluster.cloud.gates.hold("inventory") as captured:
            delayed = pool.submit(a._inventory, "gpu")
            captured()
            assert cluster.step(b.stop, old["run"])
            released = cluster.device(did)
            assert released["release_rev"] == baseline + 1
            # A delayed ACK reopens cleanup. A fresh empty probe closes it at the same wall time.
            assert not cluster.step(b.activate, did, 1, released["backend_ref"], {})
            settled = cluster.device(did)
            assert settled["release_rev"] == released["release_rev"] + 2
            assert settled["released_at"] == released["released_at"] == cluster.clock.time()
            successor = cluster.step(b.submit, "g", JOB)
        inventory, frozen = delayed.result(timeout=10)
    assert inventory[did].state == "running" and not frozen
    assert cluster.device(did) == settled and settled["release_reason"] == "STOP"
    assert len(cluster.events("released")) == cluster.cloud.calls["release"] == 2
    assert sum(e["device_lease_id"] == did for e in cluster.events("released")) == 1
    assert set(cluster.cloud.instances) == {successor["device_lease"]}
    cluster.assert_invariants()


def test_c2_late_create_freezes_replacement(cluster: ChaosCluster) -> None:
    a, b, _ = cluster.peers
    cloud = cluster.cloud
    cloud.faults.add("late")
    spec = TaskSpec(("train",), duration_s=300, acquire_timeout_s=900)
    first = cluster.step(a.submit, "g", spec)
    run, did = first["run"], first["device_lease"]
    assert first["acquisition_state"] == "pending_verify" and did in cloud.pending
    cloud.faults.clear()
    cluster.step(
        cluster.clock.advance, spec.create_timeout_s + cluster.device(did)["visibility_grace_s"]
    )
    cluster.reconcile(1)
    assert cluster.device(did)["creation_state"] == "NEVER_CREATED"
    assert costs(cluster.reader, "g", "CU") == (0, 0)
    assert b.status(run)["phase"] == "waiting_capacity"
    second = cluster.step(a.advance_acquisition, run)
    assert second["phase"] == "running" and second["device_lease"] != did
    cluster.reconcile(1)
    cluster.step(cloud.complete_create, did)
    cloud.faults.update(("stale", "release"))
    cluster.reconcile(1)
    assert b.status(run)["phase"] == "running"
    cloud.faults.remove("stale")
    cluster.reconcile(1)
    q = a.db.one(RUN, run)
    assert q["cancel_requested"] and q["last_reason"] == "LATE_CREATE" and q["next_attempt_at"] is None
    assert a.db.one(TASK, run)["token_revoked"]
    assert len(cloud.instances) == 2
    for key in cloud.instances:
        row = cluster.device(key)
        assert row["release_requested"] and row["release_reason"] == "LATE_CREATE"
    assert costs(cluster.reader, None, "CU", "shared") == (0, 2 * spec.duration_s)
    cluster.step(cluster.clock.advance, 5)
    cloud.faults.clear()
    cluster.reconcile()
    assert a.status(run)["device_released"] and not cloud.instances
    assert cloud.calls["create"] == cloud.calls["settle"] == 2
    assert costs(cluster.reader, "g", "CU") == (10, 0)


def test_c3_contended_warm_handoff_rollback(
    cluster: ChaosCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b, other = cluster.peers
    cloud = cluster.cloud
    initial = cluster.step(a.submit, "g", TaskSpec(("first",), duration_s=300, keep_warm_s=90))
    did = initial["device_lease"]
    cluster.step(cluster.finish, initial)
    cluster.reconcile(1)
    warm = cluster.device(did)
    assert warm["keep_warm_until"] == cluster.clock.time() + 90
    cloud.faults.add("handoff")
    job = TaskSpec(("next",), duration_s=300, reuse_policy="require", acquire_timeout_s=60)
    pending = cluster.step(a.submit, "g", job)
    run = pending["run"]
    assert pending["generation"] == 2 and pending["acquisition_state"] == "pending_verify"
    with ThreadPoolExecutor(2) as pool:
        with cloud.gates.hold("abort", 2) as arrived:
            scans = [pool.submit(peer.reconcile, now=cluster.clock.time()) for peer in (b, other)]
            arrived()
            cluster.assert_invariants()
        for scan in scans:
            scan.result(timeout=10)
    aborted = b.db.one(TASK, run)
    assert aborted["reason_code"] == "HANDOFF_UNSTARTED" and aborted["token_revoked"]
    assert cluster.device(did)["keep_warm_until"] == warm["keep_warm_until"]
    assert b.status(run)["reason"] == "HANDOFF_RETRY"
    cloud.faults = {"bind"}
    cluster.step(cluster.clock.advance, 2)
    retry = cluster.step(other.advance_acquisition, run)
    assert retry["reason"] == "CONTROL_UNAVAILABLE"
    restored = cluster.device(did)
    assert restored["handoff_until"] == warm["keep_warm_until"]
    for key in ("generation", "keep_warm_until", "stop_by", "worst_case_cost"):
        assert restored[key] == (2 if key == "generation" else warm[key])
    assert not cluster.events("lease_extended")
    cloud.faults.clear()
    cluster.step(cluster.clock.advance, retry["next_attempt_at"] - cluster.clock.time())
    # Hold the stale snapshot after the provider's targeted probe slot is free for the retry.
    read_inventory = other._warm_inventory

    def hold_snapshot(
        row: Json, offer: Offer, spec: TaskSpec, explicit: str | None
    ) -> list[InspectResult]:
        snapshot = read_inventory(row, offer, spec, explicit)
        assert any(item.device_lease_id == did and item.generation == 2 for item in snapshot)
        cloud.gates.hit("warm_snapshot")
        return snapshot

    monkeypatch.setattr(other, "_warm_inventory", hold_snapshot)
    with ThreadPoolExecutor(1) as pool:
        with cloud.gates.hold("warm_snapshot") as inspected:
            contender = pool.submit(other.submit, "g", JOB, reuse_device=did)
            inspected()
            winner = cluster.step(b.advance_acquisition, run)
        with pytest.raises(StaleLease):
            contender.result(timeout=10)
    assert winner["phase"] == "running" and winner["generation"] == 3
    assert len(cluster.events("lease_extended")) == 1
    with pytest.raises(StaleLease):
        cluster.step(a.release, did, generation=2)
    assert cluster.step(other.stop, run)
    assert cloud.calls["create"] == cloud.calls["settle"] == 1
    assert cloud.settled[did] == cluster.clock.monotonic()
    assert len(cluster.events("released")) == 1


def test_c4_dual_partition_through_deadline(cluster: ChaosCluster) -> None:
    a, b, _ = cluster.peers
    cloud = cluster.cloud
    job = cluster.step(a.submit, "g", JOB)
    run, did = job["run"], job["device_lease"]
    cloud.faults.update(("storage", "control"))
    cluster.step(b.extend, run, 10)
    assert a.db.one(TASK, run)["deadline_changed"]
    # The provider cannot finish until after the caller has abandoned its read.
    with cloud.gates.hold("inventory") as entered:
        with pytest.raises(ProbeExpired):
            a._inventory("gpu", timeout=0.01)
        entered()
    cloud.faults.update(("inventory", "release"))
    cluster.step(cluster.clock.advance, 200)
    cluster.reconcile()
    cluster.reconcile()
    assert len(cluster.events("controller_outage")) == 1
    assert b.status(run)["phase"] == "running"
    cluster.step(cluster.clock.advance, 110)
    cluster.reconcile(1)
    lease = cluster.device(did)
    assert lease["release_reason"] == "DEADLINE" and not lease["device_released"]
    assert a.db.one(TASK, run)["token_revoked"] and did in cloud.instances
    cloud.faults.remove("release")
    cluster.reconcile()
    assert not cloud.instances and a.status(run)["recovery_pending"]
    assert len(cluster.events("deadline_probe")) == 1
    cloud.faults.clear()
    cluster.step(cluster.clock.advance, 1)
    cluster.reconcile(1)
    assert not b.status(run)["recovery_pending"]
    assert len(cluster.events("deadline_probe")) == 2
    assert len(cluster.events("released")) == 1


@pytest.mark.parametrize("cluster", ["free_attached", "paid_attached", "paid_ephemeral"], indirect=True)
@pytest.mark.parametrize("outcome", ["failure", "deadline", "revoke"])
def test_c5_crash_after_launch(cluster: ChaosCluster, outcome: str) -> None:
    a, b, other = cluster.peers
    cloud = cluster.cloud
    cloud.faults.add("crash_launch")
    with pytest.raises(ControllerCrash):
        cluster.step(a.submit, "g", JOB)
    (did,) = cloud.instances
    assert cluster.device(did)["phase"] == "acquiring"
    cloud.faults.clear()
    # Allow an unacknowledged SSH bootstrap's visibility marker to expire.
    cluster.step(cluster.clock.advance, 150)
    cluster.reconcile(1)
    run = b.db.one("SELECT run_id FROM task_leases")["run_id"]
    job = b.status(run)
    assert job["phase"] == "running"
    if outcome == "failure":
        cluster.step(cluster.finish, job, 7)
        cluster.reconcile(2)
        assert b.status(run)["reason"] == "EXIT_NONZERO"
    elif outcome == "revoke":
        cluster.step(other.revoke, "g")
        assert b.status(run)["reason"] == "GRANT_REVOKED"
    else:
        cluster.step(cluster.clock.advance, job["stop_by"] - cluster.clock.time())
        cluster.reconcile(2)
        if cloud.mode == "free_attached":
            assert did in cloud.instances and not cloud.calls["cleanup"]
            cluster.step(cluster.clock.advance, JOB.receipt_grace_s)
            cluster.reconcile(1)
        assert b.status(run)["reason"] == "DEADLINE"
    assert not cloud.instances and b.status(run)["device_released"]
    assert cloud.calls["stop"] == int(cloud.mode == "paid_attached")
    assert cloud.calls["cleanup"] == int(cloud.mode != "paid_ephemeral")


@pytest.mark.parametrize("cluster", ["paid_attached"], indirect=True)
def test_c5_power_on_and_stop_failures(cluster: ChaosCluster) -> None:
    a, b, _ = cluster.peers
    cloud = cluster.cloud
    cloud.faults.add("power_on")
    job = cluster.step(a.submit, "g", JOB)
    assert job["acquisition_state"] == "pending_verify" and not cloud.powered
    assert not cluster.step(b.stop, job["run"])
    cloud.faults.clear()
    cluster.step(cluster.clock.advance, 11)
    cluster.reconcile(1)
    assert b.status(job["run"])["device_released"]
    job = cluster.step(b.submit, "g", JOB)
    cloud.faults.add("stop")
    assert not cluster.step(a.stop, job["run"]) and cloud.powered
    assert cluster.device(job["device_lease"])["release_requested"]
    cloud.faults.clear()
    cluster.reconcile(1)
    assert not cloud.powered and b.status(job["run"])["device_released"]


def test_c6_image_post_crash_and_takeover(cluster: ChaosCluster) -> None:
    a, b, other = cluster.peers
    cloud = cluster.cloud
    job = cluster.step(a.submit, "g", TaskSpec(("train",), save_image_name="snapshot"))
    did = job["device_lease"]
    cluster.step(cluster.finish, job)
    cloud.faults.add("crash_save_ack")
    with ThreadPoolExecutor(1) as pool:
        with cloud.gates.hold("saving") as posted:
            writer = pool.submit(a.reconcile, now=cluster.clock.time())
            posted()
            assert not cluster.step(b.release, did)
            assert not cloud.calls["release"] and did in cloud.saving
        with pytest.raises(ControllerCrash):
            writer.result(timeout=10)
    row = cluster.device(did)
    assert row["release_requested"] and row["save_image_pending"] and row["save_image_started"]
    cloud.faults = {"saving_image"}
    cluster.reconcile(2)
    assert cloud.calls["image_locked"] == 1 and did in cloud.instances
    assert not cluster.device(did)["save_image_pending"]
    cloud.faults = {"release"}
    assert not cluster.step(other.release, did)
    cloud.faults.clear()
    cluster.reconcile(1)
    (saved,) = cluster.events("image_saved")
    (released,) = cluster.events("released")
    assert saved["event_id"] < released["event_id"]
    assert json.loads(saved["payload_json"])["image_uuid"] == f"image-{row['backend_ref']}"
    assert cloud.calls["save"] == cloud.calls["resume"] == cloud.calls["settle"] == 1
    assert not cloud.instances and not cluster.events("image_save_failed")


def test_c7_wallet_quote_stale_across_release(cluster: ChaosCluster) -> None:
    a, b, other = cluster.peers
    cloud = cluster.cloud
    cloud.balance = 100
    cluster.grant("sibling")
    prior = cluster.step(b.submit, "sibling", TaskSpec(("first",), duration_s=30))
    cluster.step(cluster.clock.advance, 25)
    spec = TaskSpec(("race",), duration_s=40)
    with ThreadPoolExecutor(1) as pool:
        with cloud.gates.hold("quote") as quoted:
            loser = pool.submit(a.submit, "g", spec)
            quoted()
            assert cluster.step(b.stop, prior["run"])
            assert cloud.balance == 75 and cluster.device(prior["device_lease"])["release_rev"] > 0
            winner = cluster.step(other.submit, "sibling", spec)
            requotes = cloud.calls["requote"]
        with pytest.raises(BalanceBelowFloor):
            loser.result(timeout=10)
    assert cloud.calls["requote"] == requotes + 1
    assert set(cloud.instances) == {winner["device_lease"]}
    assert not a.leases("g") and not a.db.rows("SELECT 1 FROM task_leases WHERE grant_id='g'")
    cluster.assert_invariants()


def test_c8_release_saturation_does_not_starve_renewal(cluster: ChaosCluster) -> None:
    a, b, _ = cluster.peers
    cloud = cluster.cloud
    short = TaskSpec(("short",), duration_s=10)
    due = [cluster.step(a.submit, "g", short)["device_lease"] for _ in range(5)]
    live = cluster.step(b.submit, "g", JOB)
    cluster.step(b.extend, live["run"], 60)
    cluster.step(cluster.clock.advance, 10)
    with (
        cloud.gates.hold("release", 4) as full,
        cloud.gates.hold("renew") as renewal,
        a._maintenance(),
    ):
        try:
            full()
            assert all(cluster.device(did)["release_requested"] for did in due)
            renewal()
            renewal.resume.set()
            assert cloud.renewed.wait(10)
            assert all(did in cloud.instances for did in due)
            cluster.assert_invariants()
        finally:
            renewal.resume.set()
            full.resume.set()
    task = b.db.one(TASK, live["run"])
    expiry = live["stop_by"] + 60 + JOB.receipt_grace_s
    assert cloud.instances[live["device_lease"]].stop_by == live["stop_by"] + 60
    assert (
        cloud.controls[-1][0] == live["device_lease"] and cloud.controls[-1][1]["expires_at"] == expiry
    )
    assert json.loads(task["token_expiries_json"])["http"] == expiry
    assert task["refreshed_at"] == cluster.clock.time()
    assert not cluster.events("maintenance_error")
    cluster.reconcile(1)
    assert set(cloud.instances) == {live["device_lease"]}


def test_c8_concurrent_teardown_reentry(cluster: ChaosCluster) -> None:
    a, b, other = cluster.peers
    cloud = cluster.cloud
    job = cluster.step(a.submit, "g", JOB)
    did = job["device_lease"]
    cluster.step(cluster.clock.advance, 12)
    with ThreadPoolExecutor(3) as pool:
        with cloud.gates.hold("release", 3) as arrived:
            stop = pool.submit(a.stop, job["run"])
            revoke = pool.submit(b.revoke, "g")
            release = pool.submit(other.release, did)
            arrived()
            assert cluster.device(did)["release_requested"] and did in cloud.instances
            cluster.assert_invariants()
        assert stop.result(timeout=10) and release.result(timeout=10)
        revoke.result(timeout=10)
    assert cloud.calls["release"] == 3 and cloud.calls["settle"] == 1
    assert cloud.settled[did] == cluster.device(did)["actual_cost"] == 12
    assert len(cluster.events("released")) == cluster.device(did)["release_rev"] == 1
    assert not cloud.instances


_FAULTS = ("control", "storage", "inventory", "drop", "stale", "late", "release", "launch")


def _walk_step(cluster: ChaosCluster, rng: random.Random, index: int) -> None:
    cloud, sql = cluster.cloud, cluster.reader
    peer = rng.choice(cluster.peers)
    now = cluster.clock.time()
    # Never draw from UUIDs or a set: the same seed must pick the same logical lease.
    rows = sql.execute("""SELECT d.*,t.run_id,t.phase AS task_phase,t.task_lease_id AS task_lease,
        d.device_lease_id AS device_lease FROM device_leases d
        JOIN task_leases t USING(device_lease_id,generation)
        WHERE NOT d.device_released ORDER BY d.rowid""").fetchall()
    live = [r for r in rows if not r["release_requested"]]
    running = [
        r
        for r in live
        if r["task_phase"] == "running"
        and r["stop_by"] > now
        and cloud.instances[r["device_lease"]].state == "running"
    ]
    choices = ["advance_clock", "advance_clock", "reconcile"]
    if len(rows) < 6:
        choices += ["submit"] * (1 if live else 2)
    if rows:
        choices.append("release")
    if live:
        choices += ["stop", "revoke"]
    if running:
        choices += ["extend", "extend", "refresh", "finish"]
    if cloud.pending:
        choices.append("complete_create")
    if cloud.faults:
        choices += ["clear_fault"] * len(cloud.faults)
    if len(cloud.faults) < 3:
        choices += ["inject_fault", "inject_fault"]

    operation = rng.choice(choices)
    try:
        match operation:
            case "submit":
                grants = sql.execute(
                    "SELECT grant_id FROM grants WHERE status='active' ORDER BY rowid"
                ).fetchall()
                if not grants:
                    cluster.grant(f"g{index}")
                grant = rng.choice(grants)[0] if grants else f"g{index}"
                peer.submit(grant, TaskSpec(("train",), duration_s=rng.choice((15, 60, 120))))
            case "reconcile":
                peer.reconcile(now=now, dispatch_due=True)
            case "refresh":
                peer.refresh(dict(rng.choice(running)), now)
            case "extend":
                peer.extend(rng.choice(running)["run_id"], rng.choice((5, 20)))
            case "finish":
                cluster.finish(dict(rng.choice(running)), rng.choice((0, 1)))
            case "complete_create":
                cloud.complete_create(rng.choice(list(cloud.pending)))
            case "stop":
                peer.stop(rng.choice(live)["run_id"])
            case "revoke":
                peer.revoke(rng.choice(live)["grant_id"])
            case "release":
                peer.release(rng.choice(rows)["device_lease_id"])
            case "advance_clock":
                cluster.clock.advance(rng.choice((1, 5, 15, 45, 121)))
            case "inject_fault":
                cloud.faults.add(rng.choice([f for f in _FAULTS if f not in cloud.faults]))
            case "clear_fault":
                cloud.faults.remove(rng.choice(sorted(cloud.faults)))
            case _:
                raise AssertionError(operation)
        cluster.assert_invariants()
    except Exception as exc:
        exc.add_note(
            f"step={index}, peer={cluster.peers.index(peer)}, op={operation}, t={now}, faults={cloud.faults}"
        )
        raise
    finally:
        assert not cluster.ledger.violations, cluster.ledger.violations


@pytest.mark.parametrize("seed", range(20))
def test_multi_controller_random_walk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    rng = random.Random(seed)
    with closing(ChaosCluster(tmp_path, monkeypatch, peers=2 + seed % 2)) as cluster:
        cluster.grant("sibling")
        for index in range(60):
            _walk_step(cluster, rng, index)
        cluster.drain()


_PEP585 = set(
    """list dict tuple set frozenset type deque defaultdict OrderedDict Counter ChainMap
    Awaitable Coroutine AsyncIterable AsyncIterator AsyncGenerator Iterable Iterator Generator
    Reversible Container Collection Callable Set MutableSet Mapping MutableMapping MappingView
    KeysView ItemsView ValuesView Sequence MutableSequence ByteString Pattern Match
    AbstractContextManager AbstractAsyncContextManager Popen Future ContextVar""".split()  # noqa: SIM905
)


def _qualified(node: ast.AST, imports: dict[str, str]) -> str:
    root, dot, rest = ast.unparse(node).partition(".")
    return imports.get(root, root) + dot + rest


def _import_roots(node: ast.AST, imports: dict[str, str]) -> set[str]:
    if isinstance(node, ast.Import):
        return {alias.name.partition(".")[0] for alias in node.names}
    if isinstance(node, ast.ImportFrom):
        return {"" if node.level else (node.module or "").partition(".")[0]}
    if isinstance(node, ast.Call) and _qualified(node.func, imports) in {
        "__import__",
        "builtins.__import__",
        "importlib.import_module",
        "import_module",
    }:
        name = (
            node.args[0]
            if node.args
            else next((kw.value for kw in node.keywords if kw.arg == "name"), None)
        )
        if isinstance(name, ast.Constant) and isinstance(name.value, str):
            return {name.value.partition(".")[0]}
    return set()


def _function_scope(args: ast.arguments, scope: dict[str, str]) -> dict[str, str]:
    local = scope.copy()
    for arg in ast.iter_child_nodes(args):
        if isinstance(arg, ast.arg):
            # A bare TYPE_CHECKING otherwise still looks like a type-only guard.
            local[arg.arg] = "<local>"
    return local


def _positional_values(values: list[ast.expr]) -> Iterator[ast.expr]:
    for value in values:
        if isinstance(value, ast.Starred):
            assert isinstance(value.value, (ast.Tuple, ast.List)), (
                f"unresolved lambda unpacking at line {value.lineno}: {ast.unparse(value)}"
            )
            yield from _positional_values(value.value.elts)
        else:
            yield value


def _keyword_values(mapping: ast.expr) -> Iterator[tuple[str, ast.expr]]:
    assert isinstance(mapping, ast.Dict), f"unresolved lambda unpacking at line {mapping.lineno}"
    for key, value in zip(mapping.keys, mapping.values, strict=True):
        if key is None:
            yield from _keyword_values(value)
        else:
            assert isinstance(key, ast.Constant) and isinstance(key.value, str), (
                f"unresolved lambda keyword at line {key.lineno}"
            )
            yield key.value, value


def _lambda_bindings(args: ast.arguments, call: ast.Call) -> Iterator[tuple[str | None, ast.expr]]:
    """Yield expressions in evaluation order, including those captured by *args or **kwargs."""
    positional = [*args.posonlyargs, *args.args]
    defaults = positional[len(positional) - len(args.defaults) :]
    for arg, value in zip(defaults, args.defaults, strict=True):
        yield arg.arg, value
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        if default is not None:
            yield arg.arg, default
    names = (arg.arg for arg in positional)
    for value in _positional_values(call.args):
        yield next(names, None), value
    keyword_names = {arg.arg for arg in (*args.args, *args.kwonlyargs)}
    for kw in call.keywords:
        pairs = _keyword_values(kw.value) if kw.arg is None else [(kw.arg, kw.value)]
        for name, value in pairs:
            yield name if name in keyword_names else None, value


def _alias(value: ast.expr, imports: dict[str, str]) -> str:
    while isinstance(value, ast.NamedExpr):
        value = value.value
    return _qualified(value, imports) if isinstance(value, (ast.Name, ast.Attribute)) else "<local>"


def _scoped_nodes(
    body: Iterable[ast.AST], postponed: bool, scope: dict[str, str], runtime: bool = True
) -> Iterator[tuple[ast.AST, dict[str, str], bool]]:
    """Visit definitions in order, then resolve function bodies against the completed scope."""
    functions: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, bool]] = []

    def visit(
        node: ast.AST, imports: dict[str, str], active: bool
    ) -> Iterator[tuple[ast.AST, dict[str, str], bool]]:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.partition(".")[0]
                imports[alias.asname or root] = alias.name if alias.asname else root
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imports[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            imports[node.id] = "<local>"
        yield node, imports, active
        if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            bound = _alias(node.value, imports)
            yield from visit(node.value, imports, active)
            imports[node.target.id] = bound
            return
        if active and isinstance(node, ast.Call) and isinstance(node.func, ast.Lambda):
            # Capture each binding before a later walrus can rebind its source.
            # Free variables still see the enclosing scope after argument evaluation.
            function = node.func
            bindings = {}
            for name, argument in _lambda_bindings(function.args, node):
                if name is not None:
                    bindings[name] = _alias(argument, imports)
                yield from visit(argument, imports, active)
            local = _function_scope(function.args, scope) | bindings
            yield from _scoped_nodes([function.body], postponed, local, active)
            return
        if isinstance(node, ast.If) and _qualified(node.test, imports) in {
            "TYPE_CHECKING",
            "typing.TYPE_CHECKING",
        }:
            yield from _scoped_nodes(node.body, postponed, imports.copy(), False)
            for statement in node.orelse:
                yield from visit(statement, imports, active)
            return
        if isinstance(node, ast.ExceptHandler) and node.name:
            # The exception type is evaluated before the handler binds its temporary name.
            if node.type is not None:
                yield from visit(node.type, imports, active)
            previous = imports.get(node.name)
            imports[node.name] = "<local>"
            for statement in node.body:
                yield from visit(statement, imports, active)
            # Keep imports made in the handler, but don't shadow names in sibling handlers.
            if previous is None:
                imports.pop(node.name, None)
            else:
                imports[node.name] = previous
            return

        # Assignment values and loop iterables are evaluated before their targets are bound.
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            imports = imports.copy()
        rhs = node.value if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) else None
        if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            rhs = node.iter
        if rhs is not None:
            yield from visit(rhs, imports, active)
        # Decorators, defaults, bases and eager annotations see the names at definition time.
        definition = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for child in ast.iter_child_nodes(node):
            if child is rhs or (definition and isinstance(child, ast.stmt)):
                continue
            if isinstance(node, ast.Lambda) and child is node.body:
                continue
            deferred = postponed and child in (
                getattr(node, "annotation", None),
                getattr(node, "returns", None),
            )
            yield from visit(child, imports, active and not deferred)
        if isinstance(node, ast.ClassDef):
            # Class bodies run immediately. Their methods close over the enclosing lexical scope.
            namespace = scope.copy()
            for statement in node.body:
                yield from visit(statement, namespace, active)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            functions.append((node, active))
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            imports[node.name] = "<local>"

    for statement in body:
        yield from visit(statement, scope, runtime)
    for function, active in functions:
        local = _function_scope(function.args, scope)
        statements = [function.body] if isinstance(function, ast.Lambda) else function.body
        yield from _scoped_nodes(statements, postponed, local, active)


def _legacy_or_operand(node: ast.expr) -> bool:
    # Accept evident bit masks and sets. Ambiguous a | b could merge two dicts.
    match node:
        case ast.Constant(int()) | ast.Set() | ast.SetComp() | ast.BinOp(_, ast.BitOr(), _):
            return True
        case ast.Call(ast.Name("set" | "frozenset")):
            return True
        case ast.Attribute(ast.Name("os" | "fcntl" | "subprocess"), flag):
            return flag.isupper()
        case ast.Call(ast.Name("getattr"), [_, ast.Constant(str(flag)), ast.Constant(0)]):
            return flag.isupper()
    return False


def _incompatible(node: ast.AST, imports: dict[str, str]) -> bool:
    match node:
        case ast.BinOp(left, ast.BitOr(), right):
            return not (_legacy_or_operand(left) and _legacy_or_operand(right))
        case ast.AugAssign(_, ast.BitOr(), value):
            return not _legacy_or_operand(value)
        case ast.Subscript(value):
            name = _qualified(value, imports)
            return not name.startswith("typing.") and name.rpartition(".")[-1] in _PEP585
        case ast.Attribute(_, "removeprefix" | "removesuffix" | "is_relative_to"):
            return True
        case ast.ImportFrom(module="typing", names=items):
            return any(item.name == "Self" for item in items)
        case ast.Attribute(_, "Self"):
            return _qualified(node, imports) == "typing.Self"
        case ast.Call(func, _, keywords) if keywords:
            invalid = {"zip": "strict", "NamedTemporaryFile": "delete_on_close"}
            bad_arg = invalid.get(_qualified(func, imports).rpartition(".")[-1])
            return bad_arg is not None and any(k.arg == bad_arg for k in keywords)
    return False


def _check_python38(name: str, source: str) -> None:
    tree = ast.parse(source, filename=name, feature_version=(3, 8))
    postponed = any(
        isinstance(stmt, ast.ImportFrom)
        and stmt.module == "__future__"
        and any(alias.name == "annotations" for alias in stmt.names)
        for stmt in tree.body
    )
    errors = []
    for node, imports, runtime in _scoped_nodes(tree.body, postponed, {}):
        if not isinstance(node, (ast.stmt, ast.expr)):
            continue
        roots = _import_roots(node, imports)
        # Every remote program ships alone, including its type-only code.
        assert not roots & {"", "ml_orch_v2"}, f"{name}:{node.lineno} {ast.unparse(node)}"
        if runtime and (
            roots & {"graphlib", "zoneinfo", "tomllib", "annotationlib", "compression"}
            or _incompatible(node, imports)
        ):
            errors.append(f"{name}:{node.lineno} {ast.unparse(node)}")
    assert not errors, "\n".join(errors)


def test_remote_python38() -> None:
    spec = EnsureSpec(Offer("p", "gpu", 1, 1), TaskSpec(("true",)), "d:1:t")
    _check_python38("node_agent.py", Path(node_agent.__file__).read_text(encoding="utf8"))
    _check_python38("health.source", health.source(".", "gpu", (0,), True))
    _check_python38("health.CUDA", health.CUDA)
    _check_python38("remote.bootstrap", remote.bootstrap(Path("d/1"), spec, 100, (0,)))
    _check_python38("remote.control_source", remote.control_source("d/1", {"stop": True}))


def _check_launch_python38(source: str) -> None:
    """Reconstruct every POSIX -c program without spawning a process or requiring POSIX."""
    watches: list[str] = []
    setups: list[str] = []
    wrappers: list[tuple[str, str]] = []
    for node in ast.walk(ast.parse(source)):
        match node:
            case ast.Assign([ast.Name("watch")], ast.Constant(str(code))):
                watches.append(code)
            case ast.Assign([ast.Name("setup")], ast.Constant(str(code))) if code:
                setups.append(code)
            case ast.Assign([ast.Name("wrapper")], ast.JoinedStr(parts)):
                match parts:
                    case [
                        ast.Constant(str(prefix)),
                        ast.FormattedValue(ast.Name("setup")),
                        ast.Constant(str(suffix)),
                    ]:
                        wrappers.append((prefix, suffix))

    # Fail if a refactor stops exposing either watchdog or any wrapper variant to the guard.
    assert len(watches) == 2 and len(setups) == 3 and len(wrappers) == 1
    prefix, suffix = wrappers[0]
    for i, watch in enumerate(watches):
        _check_python38(f"node_agent.launch.watch[{i}]", watch)
    for i, setup in enumerate(setups):
        _check_python38(f"node_agent.launch.wrapper[{i}]", prefix + setup + suffix)


def test_node_agent_launch_python38() -> None:
    _check_launch_python38(inspect.getsource(node_agent.launch))


def test_python38_rejects_incompatible_watchdog() -> None:
    source = inspect.getsource(node_agent.launch)
    broken = source.replace('watch = "', 'watch = "import zoneinfo; ', 1)
    with pytest.raises(AssertionError, match=r"launch\.watch.*import zoneinfo"):
        _check_launch_python38(broken)


@pytest.mark.parametrize(
    ("program", "prefix"),
    [("watch", 'watch = "'), ("wrapper", 'f"try:\\n    ')],
    ids=("watchdog", "wrapper"),
)
def test_python38_rejects_nested_agent_import(program: str, prefix: str) -> None:
    source = inspect.getsource(node_agent.launch)
    broken = source.replace(prefix, prefix + "import ml_orch_v2; ", 1)
    with pytest.raises(AssertionError, match=rf"launch\.{program}.*import ml_orch_v2"):
        _check_launch_python38(broken)


def test_inline_remote_python38(tmp_path: Path) -> None:
    class Lease(remote.DetachedLease):
        def connection(self, did: str) -> tuple[list[str], str]:
            return ["ssh"], "host.invalid"

    sources: list[str] = []
    replies = iter(["", "3.8", "running", "aborted"])

    def capture(
        argv: list[str], *, input: str | None = None, timeout: float | None
    ) -> subprocess.CompletedProcess[str]:
        assert input and argv[-1] == "-"
        sources.append(input)
        return subprocess.CompletedProcess(argv, 0, next(replies))

    agent = Lease()
    agent.root, agent.remote, agent.runner = tmp_path, remote.RemoteConfig(), capture
    ssh, host = agent.connection("d")
    _transport.cleanup_lease(capture, ssh, host, agent.remote, "d")
    assert _transport.probe_python(capture, ssh, host, agent.remote) == (3, 8)
    assert agent.state(tmp_path / "d/1") == "running"
    assert agent.abort_unstarted("d", 2)
    names = (
        "_transport.cleanup_lease",
        "_transport.probe_python",
        "DetachedLease.state",
        "DetachedLease.abort_unstarted",
    )
    for name, source in zip(names, sources, strict=True):
        _check_python38(name, source)


def test_slurm_python38(tmp_path: Path) -> None:
    sources: dict[str, str] = {}

    def capture(
        argv: list[str], *, input: str | None = None, timeout: float | None
    ) -> subprocess.CompletedProcess[str]:
        if argv[0] == "squeue":
            return subprocess.CompletedProcess(argv, 0, "42|orch-d|RUNNING\n", "")
        assert input and argv[0] in {"sbatch", "srun"}
        sources[argv[0]] = input
        return subprocess.CompletedProcess(argv, 0, "42\n" if argv[0] == "sbatch" else "", "")

    slurm = SlurmAdapter("gpu", 16, 32, root=tmp_path, runner=capture, reusable=True)
    now = time.time()
    slurm.ensure("d", EnsureSpec(slurm.offer, JOB, "d:1:t"), now + 30, now + 300)
    (tmp_path / "d/1/clean").touch()
    slurm.ensure("d", EnsureSpec(slurm.offer, JOB, "d:2:t"), now + 30, now + 300, reuse_device="d")
    python = sources["sbatch"].split("<<'ML_ORCH_AGENT'\n", 1)[1].rsplit("\nML_ORCH_AGENT", 1)[0]
    _check_python38("remote.batch_script", python)
    _check_python38("SlurmAdapter._reuse", sources["srun"])


@pytest.mark.parametrize(
    "source",
    [
        "def f(x: str | None): pass",
        "def f() -> list[int]: pass",
        "from __future__ import annotations\nAlias = int | str",
        "from __future__ import annotations\ndef f(x: int = dict[str, int]()): pass",
        "from collections import deque as Queue\nAlias = Queue[int]",
        "from collections import deque as Q\nif TYPE_CHECKING:\n    from typing import Deque as Q\nQ[int]",
        "from collections import deque as Q\nQ[int]\nfrom typing import Deque as Q",
        "from collections import deque as Q\nQ = Q[int]",
        "from collections import deque as Q\nfor Q in (Q[int],): pass",
        "from collections import deque as Q\n[Q for Q in ()]\nQ[int]",
        "def f(): return Q[int]\nfrom collections import deque as Q",
        "f = lambda: Q[int]\nfrom collections import deque as Q\nf()",
        "from collections import deque as Q\nf = lambda Q=Q[int]: Q\nfrom typing import Deque as Q",
        "def f(): load('zoneinfo')\nfrom importlib import import_module as load",
        "from collections import deque as Q\ndef f(Q=Q[int]): pass\nfrom typing import Deque as Q",
        "def f(TYPE_CHECKING):\n    if TYPE_CHECKING:\n        import zoneinfo",
        pytest.param(
            "from typing import TYPE_CHECKING\ntry:\n    raise ValueError()\n"
            "except ValueError as TYPE_CHECKING:\n    if TYPE_CHECKING:\n        import zoneinfo",
            id="exception-shadows-type-checking",
        ),
        (
            "try:\n    raise ValueError()\n"
            "except ValueError as exc:\n    from collections import deque as Q\nQ[int]"
        ),
        (
            "from typing import TYPE_CHECKING\ndef f():\n    TYPE_CHECKING = True\n"
            "    if TYPE_CHECKING:\n        import zoneinfo"
        ),
        "from collections import deque as Q\ndef f():\n    from typing import Deque as Q\nQ[int]",
        "from collections import deque as Q\nclass C:\n    from typing import Deque as Q\nQ[int]",
        (
            "from collections import deque as Q\nclass C:\n    from typing import Deque as Q\n"
            "    def f(self): return Q[int]"
        ),
        "if TYPE_CHECKING:\n    pass\nelse:\n    Alias = tuple[str]",
        "x.removeprefix('a')",
        "x.removesuffix('b')",
        "{} | {}",
        "mapping |= {}",
        "def merge(a, b): return a | b",
        "import os, zoneinfo as z",
        "from graphlib import TopologicalSorter",
        "import tomllib",
        "zip(a, b, strict=True)",
        "tempfile.NamedTemporaryFile(delete_on_close=False)",
        "from pathlib import Path as P\nP('x').is_relative_to('.')",
        "import pathlib as p\np.Path.is_relative_to(x, y)",
        "from typing import Self",
        "from typing import Self as S",
        "import typing as t\nAlias = t.Self",
        "from tempfile import NamedTemporaryFile as Temp\nTemp(delete_on_close=False)",
        "import tempfile as t\nt.NamedTemporaryFile(delete_on_close=False)",
        "import importlib as lib\nlib.import_module('zoneinfo')",
        "from importlib import import_module as load\nload('zoneinfo', package=None)",
        "import importlib as lib\nlib.import_module(name='zoneinfo', package=None)",
        "import builtins as b\nb.__import__(name='tomllib')",
        "from builtins import __import__ as imp\nimp('ml_orch_v2')",
        "from builtins import __import__ as imp\nimp(name='ml_orch_v2.types')",
        "if TYPE_CHECKING:\n    from builtins import __import__ as imp\n    imp('ml_orch_v2')",
        "from importlib import import_module as load\nload('ml_orch_v2')",
        "import ml_orch_v2.types as types",
        "if TYPE_CHECKING:\n    from ml_orch_v2 import types",
        "from . import types",
    ],
)
def test_python38_rejects_runtime_regressions(source: str) -> None:
    with pytest.raises(AssertionError):
        _check_python38("node_agent.py", source)


@pytest.mark.parametrize(
    "source",
    [
        "from collections import deque as Q\n(lambda: Q[int])()\nfrom typing import Deque as Q",
        "from importlib import import_module as load\n(lambda: load('zoneinfo'))()\nload = None",
        "from importlib import import_module as load\n(lambda: load('ml_orch_v2'))()\nload = None",
    ],
    ids=("generic-alias", "dynamic-import", "controller-import"),
)
def test_python38_rejects_immediate_lambda_before_rebinding(source: str) -> None:
    with pytest.raises(AssertionError, match="remote.bootstrap:2"):
        _check_python38("remote.bootstrap", source)


@pytest.mark.parametrize(
    "source",
    [
        "from collections import deque as Q\n(lambda T: T[int])(Q)",
        "from collections import deque as Q\n(lambda T: T[int])(T=Q)",
        "from importlib import import_module as load\n(lambda load=load: load('ml_orch_v2'))()",
        "import importlib as lib\n(lambda *, load=lib.import_module: load('zoneinfo'))()",
        "from collections import deque as Q\n(lambda **kw: Q[int])(Q=int)",
        "from collections import deque as Q\n(lambda T: T[int])(*(Q,))",
        "from collections import deque as Q\n(lambda T: T[int])(*[Q])",
        'from collections import deque as Q\n(lambda T: T[int])(**{"T": Q})',
        "from collections import deque as Q\n(lambda T=Q, x=None: T[int])(x=(Q := int))",
        "from collections import deque as Q\n(lambda T, x: T[int])(Q, (Q := int))",
        'from collections import deque as Q\n(lambda T, x: T[int])(**{"T": Q, "x": (Q := int)})',
        "from collections import deque as Q\n(lambda x, T: T[int])((y := Q), y)",
    ],
    ids=(
        "positional",
        "keyword",
        "default",
        "keyword-only-default",
        "free-variable",
        "star-tuple",
        "star-list",
        "double-star",
        "captured-default",
        "earlier-positional",
        "earlier-keyword",
        "later-positional",
    ),
)
def test_python38_rejects_immediate_lambda_aliases(source: str) -> None:
    with pytest.raises(AssertionError, match="remote.bootstrap:2"):
        _check_python38("remote.bootstrap", source)


@pytest.mark.parametrize("args", ["*values", "**mapping", "**{name: value}"])
def test_python38_rejects_unresolved_lambda_unpacking(args: str) -> None:
    with pytest.raises(AssertionError, match="unresolved lambda"):
        _check_python38("probe", f"(lambda T: T[int])({args})")


@pytest.mark.parametrize("source", ["import ml_orch_v2.types", "from . import types"])
def test_python38_rejects_controller_dependencies_in_remote_scripts(source: str) -> None:
    with pytest.raises(AssertionError, match="health.source:1"):
        _check_python38("health.source", source)


def test_python38_definition_time_and_late_globals() -> None:
    _check_python38(
        "probe",
        """from typing import Deque as Q
from collections import deque as Late
(lambda: Q[int])()
(lambda Late: Late[int])(Q)
(lambda T=Late: T[int])(T=Q)
(lambda T=Late: T[int])(*[Q])
(lambda T=Late: T[int])(**{"T": Q})
(lambda T=Q, x=None: T[int])(x=(Q := Late))
from typing import Deque as Q
g = lambda Q=Q: (Q[int], Late[int])
@wrap(Q[int])
def f(Q: Q[int] = Q[int]) -> Q[int]:
    return Q[int], Late[int]
from collections import deque as Q
from typing import Deque as Late
""",
    )


def test_python38_syntax_and_deferred_types() -> None:
    with pytest.raises(SyntaxError):
        _check_python38("probe", "match x:\n    case _: pass")
    _check_python38(
        "probe",
        """from __future__ import annotations
from typing import TYPE_CHECKING, Mapping, Deque as Q
OldAlias = Mapping[str, int]
if TYPE_CHECKING:
    from collections import deque as Q
    import zoneinfo
    Alias = dict[str, int]
Queue = Q[str]
def local():
    from collections import deque as Q
    return Q()
Queue2 = Q[str]
from collections import deque as QueueType
def takes_queue(QueueType):
    return QueueType[str]
def f(x: str | None) -> list[str]:
    flags: int = 1 | 2
    return list({x} | {'a'})
""",
    )
