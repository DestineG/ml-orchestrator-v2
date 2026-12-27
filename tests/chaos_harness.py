"""Deterministic provider boundaries for real controllers sharing one WAL."""

import json
import math
import sqlite3
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock, RLock

import pytest

from ml_orch_v2 import db, master, observations, planning, reconciler, scheduler, staging, teardown
from ml_orch_v2.adapters import _transport, compute_ssh, remote
from ml_orch_v2.adapters.storage_http import HTTPStorageAdapter
from ml_orch_v2.master import DEV, LocalMaster
from ml_orch_v2.protocols import ComputeAdapter
from ml_orch_v2.types import (
    Budget,
    ComputeCapabilities,
    EnsureResult,
    EnsureSpec,
    Grant,
    HardwareNeeds,
    HealthResult,
    InspectResult,
    Json,
    LifecycleMode,
    Offer,
    PendingVerify,
    ReleaseResult,
)


class FakeClock:
    """Patch module bindings only. Thread synchronization keeps its real watchdogs."""

    epoch = 1_800_000_000.0

    def __init__(self, patch: pytest.MonkeyPatch) -> None:
        self._elapsed = 0.0
        self._lock = Lock()
        for module in (db, observations, planning, staging, compute_ssh, _transport, remote):
            patch.setattr(module, "time", self)
        for module in (master, scheduler, reconciler, teardown):
            patch.setattr(module, "monotonic", self.monotonic)

    def time(self) -> float:
        return self.epoch + self.monotonic()

    def monotonic(self) -> float:
        with self._lock:
            return self._elapsed

    def advance(self, seconds: float) -> None:
        assert 0 <= seconds < math.inf
        with self._lock:
            self._elapsed += seconds


class ControllerCrash(BaseException):
    """Simulate process loss through ordinary Exception recovery boundaries."""


@dataclass
class Gate:
    operation: str
    remaining: int
    ready: Event = field(default_factory=Event)
    resume: Event = field(default_factory=Event)

    def __call__(self) -> None:
        assert self.ready.wait(10), f"Missing {self.operation} arrivals: {self.remaining}"


class GateScheduler:
    """Block exactly the next N arrivals. Peers can pass the same hook meanwhile."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._hooks: dict[str, Gate] = {}
        self.timeouts: list[str] = []

    @contextmanager
    def hold(self, operation: str, count: int = 1) -> Iterator[Gate]:
        gate = Gate(operation, count)
        with self._lock:
            assert operation not in self._hooks
            self._hooks[operation] = gate
        try:
            yield gate
        finally:
            with self._lock:
                del self._hooks[operation]
            gate.resume.set()

    def hit(self, operation: str) -> None:
        with self._lock:
            gate = self._hooks.get(operation)
            if not gate or not gate.remaining:
                return
            gate.remaining -= 1
            if not gate.remaining:
                gate.ready.set()
        if not gate.resume.wait(15):
            self.timeouts.append(operation)
            raise TimeoutError(operation)


@dataclass
class Instance:
    did: str
    ref: str
    generation: int
    started: float
    stop_by: float
    state: str = "running"


class CloudLedger:
    """Authoritative provider state, independent of DB rows and cached inventories."""

    def __init__(self, clock: FakeClock, mode: LifecycleMode) -> None:
        self.clock, self.mode = clock, mode
        self.lock = RLock()
        self.gates = GateScheduler()
        self.faults: set[str] = set()
        self.calls: Counter[str] = Counter()
        self.violations: list[str] = []
        # Physical allocations survive even when a controller loses an acknowledgement.
        # The DID indexes below must never hide an extra provider handle.
        self.allocations: dict[str, Instance] = {}
        self.instances: dict[str, Instance] = {}
        self.pending: dict[str, Instance] = {}
        self.settled: dict[str, float] = {}
        self.balance = 50_000.0
        self.powered = mode == "free_attached"
        self.saving: set[str] = set()
        self.controls: list[tuple[str, Json]] = []
        self.renewed = Event()

    def require(self, condition: bool, detail: str) -> None:
        if not condition:
            with self.lock:
                self.violations.append(detail)
            raise AssertionError(detail)

    def allocate(self, did: str, gen: int, stop_by: float, *, late: bool = False) -> Instance:
        with self.lock:
            self.calls["create"] += 1
            ref = f"vm-{self.calls['create']}" if self.mode == "paid_ephemeral" else "host"
            self.require(ref not in self.allocations, f"duplicate provider ref {ref}")
            vm = Instance(did, ref, gen, self.clock.time(), stop_by)
            self.allocations[ref] = vm
            self.require(
                did not in self.instances and did not in self.pending and did not in self.settled,
                f"duplicate cold allocation for {did} ({ref})",
            )
            self.require(gen == 1, f"cold generation {gen} for {did}")
            index = self.pending if late else self.instances
            index[did] = vm
            return vm

    def instance(self, did: str) -> Instance:
        self.require(did in self.instances, f"no live allocation for {did}")
        return self.instances[did]

    def check(self, operation: str) -> None:
        with self.lock:
            self.calls[operation] += 1
            if operation in self.faults:
                raise TimeoutError(operation)
            if "crash_" + operation in self.faults:
                raise ControllerCrash(operation)

    def complete_create(self, did: str) -> None:
        with self.lock:
            self.require(did in self.pending and did not in self.instances, f"invalid completion {did}")
            vm = self.pending.pop(did)
            vm.started = self.clock.time()
            self.instances[did] = vm

    def settle(self, did: str) -> None:
        with self.lock:
            vm = self.instance(did)
            self.require(self.allocations.get(vm.ref) is vm, f"unknown provider ref {vm.ref}")
            self.require(did not in self.settled, f"duplicate settlement for {did}")
            del self.instances[did], self.allocations[vm.ref]
            cost = 0.0 if self.mode == "free_attached" else self.clock.time() - vm.started
            self.settled[did] = cost
            self.balance -= cost
            self.calls["settle"] += 1


class EvidenceStore(HTTPStorageAdapter):
    """Use real scoped binding and token renewal with in-memory agent receipts."""

    def __init__(self, cloud: CloudLedger) -> None:
        super().__init__("https://chaos.invalid/bucket", bearer_token="offline")
        self.cloud = cloud
        self.receipts: dict[str, bytes] = {}

    def bind(
        self,
        task_lease_id: str,
        read_items: list[Json],
        write_namespace: str | None,
        expires_at: float,
        compute_caps: ComputeCapabilities,
    ) -> Json:
        self.cloud.check("bind")
        return super().bind(task_lease_id, read_items, write_namespace, expires_at, compute_caps)

    def call(
        self, method: str, uri: str, data: bytes | None = None, query: str = ""
    ) -> tuple[Json, bytes]:
        self.cloud.require(method == "GET" and not query, "unexpected storage request")
        self.cloud.check("storage")
        if uri not in self.receipts:
            raise FileNotFoundError(uri)
        return {}, self.receipts[uri]


class ChaosComputeAdapter:
    capabilities = ComputeCapabilities()
    billing_account_id = "shared"

    def __init__(self, cloud: CloudLedger) -> None:
        self.cloud = cloud
        self.previous: list[InspectResult] = []

    def offers(self, needs: HardwareNeeds) -> list[Offer]:
        c = self.cloud
        with c.lock:
            balance = c.balance
        c.gates.hit("quote")
        return [
            Offer("gpu", "L4", 24, 100, "CU", 3600, balance, "ephemeral", billing_account_id="shared")
        ]

    def fresh_offers(self, needs: HardwareNeeds) -> list[Offer]:
        self.cloud.check("requote")
        return self.offers(needs)

    def ensure(
        self,
        device_lease_id: str,
        spec: EnsureSpec,
        create_by: float,
        stop_by: float,
        reuse_device: str | None = None,
    ) -> EnsureResult:
        c, did = self.cloud, device_lease_id
        parts = spec.fence.split(":")
        c.require(
            len(parts) == 3 and parts[0] == did and parts[1].isdecimal() and bool(parts[2]),
            f"invalid create fence for {did}",
        )
        gen = int(parts[1])
        with c.lock:
            if reuse_device is not None:
                vm = c.instance(did)
                c.require(
                    reuse_device == did
                    and vm.state in ("finished", "unstarted")
                    and gen == vm.generation + 1,
                    f"invalid warm handoff for {did} generation {gen}",
                )
                vm.generation, vm.stop_by = gen, stop_by
                if "handoff" in c.faults:
                    vm.state = "unstarted"
                    raise PendingVerify(did)
                vm.state = "running"
            else:
                vm = c.allocate(did, gen, stop_by, late="late" in c.faults)
                if "late" in c.faults:
                    raise TimeoutError("create ACK lost")
        c.check("launch")
        return EnsureResult(vm.ref, spec.offer)

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        c = self.cloud
        c.check("inventory")
        with c.lock:
            rows = [
                InspectResult(did, vm.ref, vm.state, balance=c.balance, generation=vm.generation)
                for did, vm in c.instances.items()
            ]
            if "stale" in c.faults:
                rows = self.previous
            else:
                self.previous = rows
            if "drop" in c.faults:
                rows = []
        c.gates.hit("inventory")
        return [r for r in rows if device_lease_id in (None, r.device_lease_id)]

    def abort_unstarted(self, device_lease_id: str, generation: int) -> bool:
        self.cloud.gates.hit("abort")
        with self.cloud.lock:
            vm = self.cloud.instance(device_lease_id)
            return vm.generation == generation and vm.state == "unstarted"

    def health_check(
        self,
        device_lease_id: str,
        *,
        hardware: str = "",
        min_free_disk_gb: float = 1.0,
        deadline: float | None = None,
        deep: bool = False,
    ) -> HealthResult:
        self.cloud.check("health")
        return HealthResult(device_lease_id in self.cloud.instances, checked_at=self.cloud.clock.time())

    def send_control(self, did: str, gen: int, payload: Json) -> None:
        c = self.cloud
        c.check("control")
        if "expires_at" in payload:
            c.gates.hit("renew")
        with c.lock:
            vm = c.instance(did)
            c.require(vm.generation == gen, f"wrong control generation {gen} for {did}")
            c.controls.append((did, payload))
            if "stop_by" in payload:
                vm.stop_by = payload["stop_by"]
            if "expires_at" in payload:
                c.renewed.set()

    def save_image(self, did: str, name: str, *, backend_ref: str) -> str:
        c = self.cloud
        c.check("save")
        with c.lock:
            c.require(c.instance(did).ref == backend_ref, f"wrong save ref for {did}")
            c.require(did not in c.saving, f"duplicate image save for {did}")
            c.saving.add(did)
        c.gates.hit("saving")
        c.check("save_ack")
        return self.resume_image_save(did, name, backend_ref=backend_ref)

    def resume_image_save(self, did: str, name: str, *, backend_ref: str) -> str:
        self.cloud.check("resume")
        with self.cloud.lock:
            self.cloud.require(
                self.cloud.instance(did).ref == backend_ref, f"wrong resume ref for {did}"
            )
            self.cloud.require(did in self.cloud.saving, f"no image save for {did}")
            self.cloud.saving.remove(did)
        return f"image-{backend_ref}"

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        c, did = self.cloud, device_lease_id
        c.gates.hit("release")
        c.check("release")
        with c.lock:
            if did in c.saving or "saving_image" in c.faults:
                c.calls["image_locked"] += 1
                return ReleaseResult(False, warning="saving_image")
            if did in c.instances:
                c.require(backend_ref in (None, c.instances[did].ref), f"wrong release ref for {did}")
                c.settle(did)
            return ReleaseResult(
                True, c.settled.get(did, 0), c.balance, never_created=did not in c.settled
            )


def attached_host(root: Path, cloud: CloudLedger) -> compute_ssh.SSHAdapter:
    """Only the command boundary is simulated. SSH claims, probes and stop proofs are real."""
    paid = cloud.mode == "paid_attached"

    def run(
        argv: list[str], *, input: str | None = None, timeout: float | None
    ) -> subprocess.CompletedProcess[str]:
        cloud.require(timeout is not None and 0 < timeout < math.inf, "invalid command timeout")
        output = ""
        action = argv[0]
        if action == "ssh":
            cloud.require(bool(input), "missing SSH input")
            input = input or ""
            if "start_new_session=True" in input:
                action = "boot"
            elif "sys.version_info" in input:
                action = "version"
            elif "killpg" in input:
                action = "cleanup"
            else:
                cloud.require("print('running')" in input, "unexpected SSH input")
                action = "inspect"
        cloud.check(action)
        if action == "version":
            return subprocess.CompletedProcess(argv, 0, "3.8")
        if action == "status":
            return subprocess.CompletedProcess(argv, 0, "running" if cloud.powered else "stopped")
        did, gen, _ = (root / "owner").read_text().split(":")
        match action:
            case "power_on":
                cloud.require(paid, "power_on on free host")
                cloud.powered = True
            case "boot":
                cloud.require(cloud.powered, "boot on unpowered host")
                cloud.allocate(did, int(gen), math.inf)
                cloud.check("launch")
            case "inspect":
                output = cloud.instance(did).state
            case "stop":
                cloud.require(paid, "stop on free host")
                cloud.powered = False
                if did in cloud.instances:
                    cloud.settle(did)
            case "cleanup":
                if not paid:
                    cloud.settle(did)
            case _:
                cloud.require(False, f"unexpected command {action}")
        return subprocess.CompletedProcess(argv, 0, output)

    return compute_ssh.SSHAdapter(
        "host.invalid",
        (0,),
        "L4",
        24,
        100,
        provider_id="gpu",
        root=root,
        runner=run,
        ready_timeout_s=10,
        startup_timeout_s=20,
        billing_unit="CU" if paid else "NONE",
        rate_per_hour=3600 if paid else 0,
        account_balance=cloud.balance,
        billing_account_id="shared",
        power_on_command=("power_on",) if paid else (),
        stop_command=("stop",) if paid else (),
        status_command=("status",) if paid else (),
    )


class ChaosCluster:
    def __init__(
        self,
        root: Path,
        patch: pytest.MonkeyPatch,
        mode: LifecycleMode = "paid_ephemeral",
        peers: int = 2,
    ) -> None:
        assert peers in (2, 3)
        self.clock = FakeClock(patch)
        self.cloud = CloudLedger(self.clock, mode)
        self.ledger = self.cloud
        self.storage = EvidenceStore(self.cloud)
        self.peers: list[LocalMaster] = []
        for _ in range(peers):
            adapter: ComputeAdapter = (
                ChaosComputeAdapter(self.cloud)
                if mode == "paid_ephemeral"
                else attached_host(root / "ssh", self.cloud)
            )
            self.peers.append(
                LocalMaster(
                    root,
                    {"gpu": adapter},
                    self.storage,
                    clock=self.clock.time,
                    uniform=lambda low, high: (low + high) / 2,
                    diag_level="OFF",
                )
            )
        # Pin the WAL between short-lived controller connections. Never write via this reader.
        self.reader = self.peers[0].db.connect()
        self.reader.execute("PRAGMA query_only=ON")
        self._revisions: dict[str, int] = {}
        self.grant("g")

    def close(self) -> None:
        self.reader.close()
        for peer in self.peers:
            peer.close()

    def grant(self, name: str, budget: float = 10_000) -> None:
        self.peers[0].create_grant(
            Grant(
                name,
                ("gpu",),
                budgets={"CU": Budget(budget, min_balance=0)},
                managed_output_prefix=self.storage.root + "/jobs",
                max_concurrent_devices=8,
            )
        )

    def device(self, did: str) -> Json:
        return dict(self.reader.execute(DEV, (did,)).fetchone())

    def events(self, name: str) -> list[sqlite3.Row]:
        return self.reader.execute("SELECT * FROM events WHERE event_type=?", (name,)).fetchall()

    def finish(self, status: Json, exit_code: int = 0) -> None:
        did, gen, tid = status["device_lease"], status["generation"], status["task_lease"]
        self.cloud.require(
            self.cloud.instance(did).generation == gen, f"wrong finish generation for {did}"
        )
        self.cloud.instances[did].state = "finished"
        self.storage.receipts[f"{self.storage.root}/jobs/{tid}/terminal.json"] = json.dumps(
            {"fence": f"{did}:{gen}:{tid}", "ts": self.clock.time(), "exit_code": exit_code}
        ).encode()

    def step[T, **P](self, action: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        try:
            return action(*args, **kwargs)
        finally:
            self.assert_invariants()

    def reconcile(self, peer: int = 0) -> None:
        self.step(self.peers[peer].reconcile, now=self.clock.time())

    def _check_budget(self, devices: dict[str, sqlite3.Row]) -> None:
        c = self.cloud
        reserved = 0.0
        spend: dict[str, float] = defaultdict(float)
        for did, d in devices.items():
            assert all(d[key] is None or d[key] >= 0 for key in ("balance_before", "balance_after"))
            if d["billing_unit"] == "NONE":
                assert d["worst_case_cost"] == 0
                continue
            grant = d["grant_id"]
            assert d["worst_case_cost"] == (d["stop_by"] - d["created_at"]) * d["rate_per_hour"] / 3600
            if d["device_released"] and did not in c.instances:
                charged = c.settled.get(did, 0.0)
                if d["actual_cost"] is not None:
                    assert d["actual_cost"] == charged
                spend[grant] += charged
            else:
                elapsed = self.clock.time() - d["created_at"]
                exposure = max(d["worst_case_cost"], elapsed * d["rate_per_hour"] / 3600)
                reserved += exposure
                spend[grant] += exposure
        assert 0 <= reserved <= c.balance < math.inf
        for g in self.reader.execute("SELECT grant_id, budgets_json FROM grants"):
            budget = json.loads(g["budgets_json"])["CU"]
            assert 0 <= spend[g["grant_id"]] <= budget["max_total"]
            assert c.balance - reserved >= budget["min_balance"]

    def assert_invariants(self, *, drained: bool = False) -> None:
        c, sql = self.cloud, self.reader
        assert not c.gates.timeouts
        with c.lock, sql:
            assert not self.ledger.violations, self.ledger.violations
            indexed = [*c.instances.values(), *c.pending.values()]
            assert len(indexed) == len(c.allocations)
            assert all(c.allocations[vm.ref] is vm for vm in indexed)
            assert all(
                c.instances.get(vm.did) is vm or c.pending.get(vm.did) is vm
                for vm in c.allocations.values()
            )
            sql.execute("BEGIN")
            assert sql.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert [r[0] for r in sql.execute("PRAGMA integrity_check")] == ["ok"]
            assert not sql.execute("PRAGMA foreign_key_check").fetchall()
            devices = {r["device_lease_id"]: r for r in sql.execute("SELECT * FROM device_leases")}
            assert c.instances.keys() | c.pending.keys() | c.settled.keys() <= devices.keys()
            assert c.instances.keys().isdisjoint(c.settled)
            assert c.saving <= c.instances.keys()
            assert c.calls["settle"] == len(c.settled)
            assert not sql.execute(
                "SELECT 1 FROM task_leases WHERE phase='ended' AND NOT token_revoked"
            ).fetchone()
            assert not sql.execute(
                "SELECT 1 FROM events WHERE ts < ? OR ts > ?", (self.clock.epoch, self.clock.time())
            ).fetchone()
            if c.mode == "free_attached":
                assert c.powered and not c.calls["stop"] and not c.calls["power_on"]
            self._check_budget(devices)
            revisions = {did: d["release_rev"] for did, d in devices.items()}
            previous = max(self._revisions.values(), default=0)
            assert self._revisions.keys() <= revisions.keys()
            for did, rev in revisions.items():
                assert rev == self._revisions.get(did, 0) or rev > previous
                device = devices[did]
                assert bool(device["device_released"]) == (device["phase"] == "released")
                if device["device_released"]:
                    assert rev > 0 and device["release_requested"] and not device["cleanup_pending"]
            positive = [r for r in revisions.values() if r]
            assert len(positive) == len(set(positive))
            self._revisions = revisions
            owners: set[str] = set()
            active = sql.execute("""SELECT t.*,q.active_task_lease_id FROM task_leases t
                LEFT JOIN run_acquisitions q USING(run_id) WHERE t.phase!='ended'""")
            for t in active:
                did = t["device_lease_id"]
                d = devices[did]
                assert not (d["release_requested"] or d["device_released"] or t["token_revoked"])
                assert t["active_task_lease_id"] == t["task_lease_id"]
                assert t["generation"] == d["generation"]
                vm = c.instances.get(did)
                if t["phase"] == "running":
                    assert vm and vm.generation == t["generation"]
                    assert d["backend_ref"] == (vm.ref if c.mode == "paid_ephemeral" else did)
                ref = vm.ref if vm else d["backend_ref"] or did
                assert ref not in owners, (ref, did)
                owners.add(ref)
            if drained:
                assert (
                    not owners
                    and not c.allocations
                    and not c.instances
                    and not c.pending
                    and not c.saving
                )
                assert c.powered == (c.mode == "free_attached")
                assert all(
                    d["device_released"] and not d["save_image_pending"] for d in devices.values()
                )
                assert not sql.execute("SELECT 1 FROM run_acquisitions WHERE state!='ended'").fetchall()

    def drain(self) -> None:
        """Resolve ambiguous creates in the cloud. Only the controllers may release them."""
        assert not self.ledger.violations, self.ledger.violations
        self.cloud.faults.clear()
        for did in list(self.cloud.pending):
            self.step(self.cloud.complete_create, did)
        self.reconcile(1)
        for (run,) in self.reader.execute(
            "SELECT run_id FROM run_acquisitions WHERE state!='ended'"
        ).fetchall():
            self.step(self.peers[0].stop, run)
        for d in self.peers[1].leases():
            self.step(self.peers[1].release, d["device_lease_id"])
        self.reconcile()
        self.assert_invariants(drained=True)
