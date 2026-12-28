"""Durable cancellation, release proofs and deadline maintenance."""

import json
import math
import sqlite3
import threading
from collections import deque
from collections.abc import Callable, Hashable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from time import monotonic

from . import acquisition
from ._master_context import MasterContext
from .adapters.compute_autodl import AutoDLAdapter
from .adapters.compute_local import LocalProcessCompute
from .adapters.remote import transport_guard
from .agent.node_agent import lock_agent, redact
from .diagnostics import scoped
from .observations import arm_recovery
from .planning import policy
from .types import (
    STRICT_DEADLINE_SQL,
    HealthResult,
    Json,
    OrchError,
    ReleaseResult,
    StaleLease,
)

DEV = "SELECT * FROM device_leases WHERE device_lease_id=?"
TASK = "SELECT * FROM task_leases WHERE run_id=? ORDER BY attempt_no DESC LIMIT 1"
GRANT = "SELECT * FROM grants WHERE grant_id=?"


class ProbeExpired(TimeoutError):
    """The controller's total verification budget elapsed."""


@dataclass(frozen=True, slots=True)
class InventoryProbe:
    # A delayed ACK needs a fresh targeted read even during an active full scan.
    # Neither kind may launch once either call has been abandoned.
    root: Path
    provider_id: str
    targeted: bool


_probes = threading.Condition()
_in_flight: dict[Hashable, bool] = {}
_DRAIN_SECONDS = 1.0


def bounded_probe[T](probe: Callable[[], T], timeout: float, *, key: Hashable | None = None) -> T:
    """Abandon a wedged read-only provider call. Only the caller may publish the result."""
    if timeout <= 0:
        raise TimeoutError
    deadline = monotonic() + timeout
    identity = key if key is not None else id(probe)
    reply: Future[T] = Future()
    # A concurrent observer needs its own fresh result after the revision read.
    # Never share an older reply or start another thread behind a wedged call.
    peer = replace(key, targeted=not key.targeted) if isinstance(key, InventoryProbe) else identity
    with _probes:
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0 or _in_flight.get(identity) or _in_flight.get(peer):
                raise ProbeExpired
            if identity not in _in_flight:
                break
            _probes.wait(remaining)
        _in_flight[identity] = False

    disarmed = False

    def worker() -> None:
        # A late bootstrap after start() was interrupted before ident was
        # published must not run the probe or clear a successor's reservation.
        with _probes:
            if disarmed:
                return
        try:
            reply.set_result(probe())
        except BaseException as exc:  # noqa: BLE001 - propagate to the controller thread
            reply.set_exception(exc)
        finally:
            with _probes:
                del _in_flight[identity]
                _probes.notify_all()

    thread = None
    try:
        thread = threading.Thread(target=copy_context().run, args=(worker,), daemon=True)
        thread.start()
        if not wait([reply], timeout=max(0, deadline - monotonic())).done:
            raise ProbeExpired
    except BaseException:
        with _probes:
            if thread is None or thread.ident is None:
                disarmed = True
                del _in_flight[identity]
            elif not reply.done():
                # Block both kinds of inventory until the abandoned worker exits.
                _in_flight[identity] = True
            _probes.notify_all()
        raise
    return reply.result()


def _start_io(work: Callable[[], None]) -> threading.Thread:
    # Executor threads are joined at interpreter exit, even with shutdown(wait=False).
    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    return worker


_renewal_lock = threading.Lock()
# A device and generation identify exactly one task within a database.
_renewing: set[tuple[Path, str, int, str]] = set()
_RENEWAL_WAIT_SECONDS = 20.0
_renewal_budget = ContextVar[float | None]("renewal_budget", default=None)
_supervised_renewal = ContextVar("supervised_renewal", default=False)


@contextmanager
def renewal_budget() -> Iterator[None]:
    """Share the foreground wait cap across all devices in this pass."""
    token = _renewal_budget.set(_RENEWAL_WAIT_SECONDS)
    try:
        yield
    finally:
        _renewal_budget.reset(token)


def renewal_pending(root: Path, row: Json) -> bool:
    return bool(pending_bindings(root, row))


def pending_bindings(root: Path, row: Json | None = None) -> frozenset[str]:
    with _renewal_lock:
        if row is None:
            return frozenset(binding[3] for binding in _renewing if binding[0] == root)
        task = (root, row["device_lease_id"], row["generation"])
        return frozenset(binding[3] for binding in _renewing if binding[:3] == task)


def map_store_io(
    root: Path, row: Json, renew: Callable[[str], None], keys: list[str], store_timeout: float
) -> bool:
    """Bound one batch, retaining each binding's slot until its actual I/O exits."""
    task = (root, row["device_lease_id"], row["generation"])
    with _renewal_lock:
        keys = [key for key in dict.fromkeys(keys) if (*task, key) not in _renewing]
        if not keys:
            return True
        _renewing.update((*task, key) for key in keys)
    results: list[Future[None]] = [Future() for _ in keys]
    jobs = deque(zip(keys, results, strict=True))

    def drain() -> None:
        while True:
            with _renewal_lock:
                if not jobs:
                    return
                key, result = jobs.popleft()
            error = None
            try:
                renew(key)
            except BaseException as exc:  # noqa: BLE001 - re-raised on the calling thread by result()
                error = exc
            with _renewal_lock:
                _renewing.remove((*task, key))
            if error is None:
                result.set_result(None)
            else:
                result.set_exception(error)

    # A single binding can wedge just as easily as one of several. Never run
    # provider callbacks on the controller or wait serially for each binding.
    try:
        for _ in range(min(16, len(keys))):
            _start_io(partial(copy_context().run, drain))
    except BaseException:
        with _renewal_lock:
            unstarted = {result for _, result in jobs}
            _renewing.difference_update((*task, key) for key, _ in jobs)
            jobs.clear()
        # The maintenance daemon owns the device slot until all claimed jobs
        # finish. Foreground callers still detach on a startup failure.
        if _supervised_renewal.get():
            wait(set(results) - unstarted)
        raise
    # Maintenance already runs inside _supervise_io. Its daemon retains one of
    # four slots until the batch exits, even after the supervisor detaches.
    remaining = _renewal_budget.get()
    cap = _RENEWAL_WAIT_SECONDS if remaining is None else remaining
    timeout = None if _supervised_renewal.get() else min(store_timeout, cap)
    started = monotonic()
    done, pending = wait(results, timeout=timeout)
    if remaining is not None:
        _renewal_budget.set(max(0.0, remaining - (monotonic() - started)))
    for result in done:
        result.result()
    return not pending


def _supervise_io(abandon: threading.Event, work: Callable[[], None]) -> None:
    # Retain the servicing slot until all provider I/O actually exits.
    worker = _start_io(work)
    while worker.is_alive() and not abandon.is_set():
        worker.join(timeout=0.05)


def retirement(health: HealthResult) -> str:
    if health.reason in ("DISK", "DISK_LOW"):
        return "DISK_LOW"
    if health.reason in ("PROBE_UNCERTAIN", "UNREACHABLE"):
        return health.reason
    return "DEVICE_UNHEALTHY"


def settle_expired_create(c: sqlite3.Connection, now: float, did: str) -> None:
    # Release and the retry decision share a writer transaction. An observed
    # allocation or an exhausted acquisition window always ends the run.
    c.execute(
        """UPDATE run_acquisitions SET state='waiting_capacity',active_task_lease_id=NULL,
        next_attempt_at=?1,last_reason='CREATE_EXPIRED'
        WHERE last_reason='CLEARING' AND NOT cancel_requested AND acquire_by>?1
        AND active_task_lease_id IN (
            SELECT t.task_lease_id FROM task_leases t JOIN device_leases d USING(device_lease_id)
            WHERE d.device_lease_id=?2 AND t.generation=1 AND t.reason_code='CREATE_EXPIRED'
            AND d.device_released AND d.creation_state='NEVER_CREATED')""",
        (now, did),
    )
    c.execute(
        """UPDATE run_acquisitions SET state='ended',next_attempt_at=NULL,last_reason='CREATE_EXPIRED'
        WHERE last_reason='CLEARING' AND NOT cancel_requested AND active_task_lease_id IN (
            SELECT task_lease_id FROM task_leases WHERE device_lease_id=? AND reason_code='CREATE_EXPIRED')""",
        (did,),
    )


def retire_unstarted(c: sqlite3.Connection, now: float) -> None:
    # A committed release intent makes the pre-ensure CAS impossible. There
    # is no backend to contact, and both cost and retry quota return together.
    retired = c.execute(
        """UPDATE device_leases SET creation_state='NEVER_CREATED',phase='released',
        device_released=1,released_at=? WHERE release_requested AND NOT device_released
        AND NOT ensure_started AND creation_state='UNKNOWN' AND backend_ref IS NULL
        RETURNING device_lease_id, release_reason""",
        (now,),
    ).fetchall()
    for did, reason in retired:
        if reason == "CREATE_EXPIRED":
            settle_expired_create(c, now, did)


class TeardownMixin(MasterContext):
    def revoke(self, grant_id: str) -> None:
        cleanup = self.request_revoke(grant_id)
        cleanup()

    def request_revoke(self, grant_id: str) -> Callable[[], None]:
        """Commit the grant fence now and return the backend work separately."""
        with self.db.transaction() as c:
            c.execute("UPDATE grants SET status='revoked' WHERE grant_id=?", (grant_id,))
            c.execute(
                """UPDATE run_acquisitions SET cancel_requested=1,state='ended',
                next_attempt_at=NULL,last_reason='GRANT_REVOKED' WHERE grant_id=? AND state!='ended'""",
                (grant_id,),
            )
            c.execute(
                """UPDATE device_leases SET release_requested=1, phase='releasing',
                keep_warm_until=NULL,release_reason=coalesce(release_reason,'GRANT_REVOKED')
                WHERE grant_id=? AND NOT device_released""",
                (grant_id,),
            )
            c.execute(
                """UPDATE task_leases SET stop_requested=1,token_revoked=1,phase='ended',
                task_result='lost',reason_code='GRANT_REVOKED',ended_at=?,log_gap=(receipt_ref IS NULL OR log_gap)
                WHERE grant_id=? AND phase!='ended'""",
                (self.clock(), grant_id),
            )
            retire_unstarted(c, self.clock())
        return lambda: self._release_grant(grant_id)

    def _release_grant(self, grant_id: str) -> None:
        for d in self.leases(grant_id):
            with self._maintenance_lock:
                if d["device_lease_id"] in self._releasing:
                    continue
            self.release(d["device_lease_id"], "GRANT_REVOKED")

    @contextmanager
    def _maintenance(self, *, initial_deadline: float | None = None) -> Iterator[None]:
        done = threading.Event()
        abandon = threading.Event()
        start = monotonic()

        def service() -> None:
            # Give foreground reconciliation first pass. The initial deadline
            # controls only this wakeup, never which leases may become due.
            if initial_deadline is not None:
                delay = initial_deadline - self.clock()
                if done.wait(min(0.25, delay) if delay > 0 else 0.25):
                    return
            # Separate bounded pools keep slow OAuth calls out of the stop path.
            with ThreadPoolExecutor(4) as releases, ThreadPoolExecutor(4) as renewals:
                retry_at: dict[tuple[str, bool], float] = {}
                pending: set[Future[None]] = set()
                while not abandon.is_set():
                    last = done.is_set()
                    delay = 0.25
                    pending = {f for f in pending if not f.done()}
                    try:
                        delay = self._service_deadlines(
                            releases,
                            None if last or initial_deadline is not None else renewals,
                            retry_at,
                            pending,
                            initial_deadline is not None,
                            abandon,
                        )
                    except Exception as exc:  # noqa: BLE001 - never lose the maintenance loop
                        self.db.event("maintenance_error", {}, error=type(exc).__name__)
                    # Stop admitting renewals, but keep scanning until outstanding I/O drains.
                    if last:
                        if not pending:
                            return
                        wait(pending, timeout=delay)
                    elif done.wait(delay) and not pending and monotonic() - start < 0.25:
                        return

        worker = threading.Thread(target=service, daemon=True)
        worker.start()
        try:
            yield
        finally:
            done.set()
            worker.join(timeout=_DRAIN_SECONDS)
            if worker.is_alive():
                # All due intents were committed before scheduling their I/O.
                # The next controller can resume any unconfirmed release.
                abandon.set()
                worker.join(timeout=0.3)

    def _service_deadlines(
        self,
        releases: ThreadPoolExecutor,
        renewals: ThreadPoolExecutor | None,
        retry_at: dict[tuple[str, bool], float],
        pending: set[Future[None]],
        reconciling: bool,
        abandon: threading.Event,
    ) -> float:
        # Fence *all* newly due leases in one write transaction before any I/O.
        now = self.clock()
        due = f"""NOT release_requested AND NOT device_released AND
            {STRICT_DEADLINE_SQL} AND
            min(stop_by,coalesce(keep_warm_until,stop_by)) <=?"""
        args = (now,)
        if self.db.rows(f"SELECT 1 FROM device_leases WHERE {due} LIMIT 1", *args):
            with self.db.transaction() as c:
                for d in c.execute(f"SELECT * FROM device_leases WHERE {due}", args).fetchall():
                    self._release_intent(c, d, "DEADLINE")
                    if reconciling:
                        retry_at[d["device_lease_id"], True] = 0
                retire_unstarted(c, now)

        def work(row: Json, release: bool) -> None:
            key = row["device_lease_id"]
            try:
                if release:
                    self.release(key, row["release_reason"] or "RELEASE", row["generation"])
                else:
                    # This daemon services exactly one lease and exits after work().
                    _supervised_renewal.set(True)
                    self.refresh(row, self.clock())
            except Exception as exc:  # noqa: BLE001 - isolate each provider
                self.db.event("maintenance_error", row, error=type(exc).__name__)
            finally:
                with self._maintenance_lock:
                    # A failed drain attempt stays durable for reconcile. Do not
                    # keep shutdown alive by resubmitting the same failed release.
                    retry_at[key, release] = math.inf if renewals is None else monotonic() + 0.25
                    self._servicing.discard((key, release))

        delay = 0.25
        for row in sorted(self.leases(), key=lambda d: (not d["release_requested"], d["stop_by"])):
            did = row["device_lease_id"]
            release = bool(row["release_requested"])
            if reconciling and release and (did, True) not in retry_at:
                continue
            if not release:
                remaining = min(row["stop_by"], row["keep_warm_until"] or row["stop_by"]) - now
                if remaining > 0:
                    delay = min(delay, remaining)
                if remaining <= 0 or row["phase"] != "active" or row["keep_warm_until"]:
                    continue
            executor = releases if release else renewals
            if executor is None:
                continue
            with self._maintenance_lock:
                if (
                    (did, release) in self._servicing
                    or retry_at.get((did, release), 0) > monotonic()
                    or sum(op == release for _, op in self._servicing) >= 4
                ):
                    continue
                if did in self._releasing:
                    continue
                self._servicing.add((did, release))
            pending.add(
                self._submit_service(executor, abandon, row, release, partial(work, row, release))
            )
        return delay

    def _submit_service(
        self,
        executor: ThreadPoolExecutor,
        abandon: threading.Event,
        row: Json,
        release: bool,
        work: Callable[[], None],
    ) -> Future[None]:
        # Exactly one of rollback and the daemon can take this reservation.
        # A late supervisor failure must not discard a newer scan's slot.
        reserved = True

        def rollback() -> None:
            nonlocal reserved
            with self._maintenance_lock:
                if reserved:
                    reserved = False
                    self._servicing.discard((row["device_lease_id"], release))

        def run() -> None:
            nonlocal reserved
            with self._maintenance_lock:
                if not reserved:
                    return
                reserved = False
            work()  # Owns the slot through actual I/O, even after supervisor detach.

        def supervise() -> None:
            try:
                _supervise_io(abandon, run)
            except Exception as exc:  # noqa: BLE001 - failed futures are otherwise silently dropped
                rollback()
                self.db.event("maintenance_error", row, error=type(exc).__name__)

        def finished(job: Future[None]) -> None:
            if job.cancelled() or job.exception() is not None:
                rollback()

        try:
            future = executor.submit(supervise)
        except BaseException:
            rollback()
            raise
        future.add_done_callback(finished)
        return future

    def _cancelled(self, did: str, gen: int, tid: str | None = None) -> bool:
        return not self.db.rows(
            """SELECT 1 FROM device_leases d JOIN grants g USING(grant_id)
            JOIN task_leases t USING(device_lease_id,generation)
            LEFT JOIN run_acquisitions q ON q.run_id=t.run_id
            WHERE d.device_lease_id=?1 AND d.generation=?2 AND (?3 IS NULL OR t.task_lease_id=?3)
            AND g.status='active' AND (g.expires_at IS NULL OR g.expires_at>?4) AND NOT d.release_requested AND NOT d.device_released
            AND (?3 IS NULL OR (NOT q.cancel_requested AND q.active_task_lease_id=?3
              AND t.phase!='ended' AND NOT t.token_revoked AND NOT t.stop_requested))""",
            did,
            gen,
            tid,
            self.clock(),
        )

    def _release_frozen(self, affected: set[tuple[str, int]]) -> None:
        # A replacement may already have passed its turn in the inventory scan.
        for did, gen in affected:
            try:
                self.release(did, "LATE_CREATE", gen)
            except Exception as exc:  # noqa: BLE001 - each release has its own durable intent
                self.db.event("reconcile_error", {"device_lease_id": did}, error=type(exc).__name__)

    def stop(self, run: str, keep_device: bool = False) -> bool:
        cleanup = self.request_stop(run, keep_device)
        return cleanup()

    def request_stop(self, run: str, keep_device: bool = False) -> Callable[[], bool]:
        with self.db.transaction() as c:
            chain = acquisition.chain(c, run)
            lineage = json.dumps(chain)
            c.execute(
                """UPDATE run_acquisitions SET cancel_requested=1,next_attempt_at=NULL,
                last_reason=CASE WHEN state='ended' THEN last_reason ELSE 'STOP' END,
                state='ended' WHERE run_id IN (SELECT value FROM json_each(?))""",
                (lineage,),
            )
            leaf = chain[-1]
            q = c.execute(acquisition.RUN, (leaf,)).fetchone()
            t = c.execute(TASK, (leaf,)).fetchone()
            if not q and not t:
                raise OrchError("Unknown run")
            active = q["active_task_lease_id"] if q else t["task_lease_id"]
            if active:
                c.execute(
                    """UPDATE task_leases SET stop_requested=1,task_result='stopped',reason_code='STOP'
                    WHERE task_lease_id=? AND reason_code='CAPACITY_UNAVAILABLE'""",
                    (active,),
                )
            # An unbound HANDOFF_RETRY still owns its aborted generation. Conversely
            # an old task pointer confers no rights over a newer occupant of that D.
            owned = c.execute(
                """SELECT d.*,t.task_lease_id,t.phase AS task_phase,t.spec_json
                FROM device_leases d JOIN task_leases t USING(device_lease_id,generation)
                WHERE t.run_id IN (SELECT value FROM json_each(?)) AND NOT d.device_released
                ORDER BY t.task_lease_id IS ? DESC""",
                (lineage, active),
            ).fetchall()
            if (
                not owned
                and len(chain) == 1
                and active
                and t
                and t["generation"] != c.execute(DEV, (t["device_lease_id"],)).fetchone()["generation"]
            ):
                raise StaleLease()
            releases = []
            graceful = None
            for d in owned:
                fence = (d["device_lease_id"], d["generation"])
                if (
                    keep_device
                    and d["task_lease_id"] == active
                    and d["reusable"]
                    and d["phase"] == "active"
                    and d["stop_by"] > self.clock()
                    and (
                        (d["keep_warm_until"] or 0) > self.clock()
                        or (d["task_phase"] != "ended" and json.loads(d["spec_json"])["keep_warm_s"] > 0)
                    )
                ):
                    graceful = fence
                    c.execute(
                        "UPDATE task_leases SET stop_requested=1 WHERE task_lease_id=? AND phase!='ended'",
                        (active,),
                    )
                else:
                    self._release_intent(c, d, "STOP")
                    releases.append(fence)
            retire_unstarted(c, self.clock())

        def cleanup() -> bool:
            if graceful:
                self._control(*graceful)
            clean = graceful is None
            for did, gen in releases:
                clean = self.release(did, "STOP", gen) and clean
            return clean

        return cleanup

    def _release_intent(
        self, c: sqlite3.Connection, d: sqlite3.Row, reason: str, busy: bool = False
    ) -> None:
        did, generation = d["device_lease_id"], d["generation"]
        c.execute(
            """UPDATE device_leases SET release_requested=1,device_released=0,phase='releasing',
            last_seen_at=CASE WHEN backend_ref IS NOT NULL AND coalesce(release_reason,?)!='AGENT_LOST'
              THEN max(coalesce(last_seen_at,0),?) ELSE last_seen_at END,
            release_reason=coalesce(release_reason,?),keep_warm_until=NULL WHERE device_lease_id=?""",
            (reason, self.clock(), reason, did),
        )
        if busy and not d["release_requested"]:
            c.execute(
                """UPDATE run_acquisitions SET last_reason='CLEARING'
                WHERE state='acquiring' AND active_task_lease_id IN
                (SELECT task_lease_id FROM task_leases WHERE device_lease_id=? AND generation=?)""",
                (did, generation),
            )
        result = {"STOP": "stopped", "RELEASE": "stopped", "CAPACITY_UNAVAILABLE": "failed"}.get(
            reason, "lost"
        )
        c.execute(
            """UPDATE task_leases SET phase='ended',task_result=?,reason_code=?,token_revoked=1,
            stop_requested=(stop_requested OR ? IN ('STOP','RELEASE','GRANT_REVOKED','LATE_CREATE')),ended_at=?,log_gap=(receipt_ref IS NULL OR log_gap)
            WHERE device_lease_id=? AND phase!='ended'""",
            (result, reason, reason, self.clock(), did),
        )

    @scoped
    def release(
        self,
        did: str,
        reason: str = "RELEASE",
        generation: int | None = None,
        *,
        deadline_at: float | None = None,
        busy: bool = False,
    ) -> bool:
        cleanup = self.request_release(
            did,
            reason,
            generation,
            deadline_at=deadline_at,
            busy=busy,
        )
        return cleanup()

    def request_release(
        self,
        did: str,
        reason: str = "RELEASE",
        generation: int | None = None,
        *,
        deadline_at: float | None = None,
        busy: bool = False,
    ) -> Callable[[], bool]:
        with self.db.transaction() as c:
            d = c.execute(DEV, (did,)).fetchone()
            if not d or (generation is not None and generation != d["generation"]):
                raise StaleLease()
            # Serialize automatic expiry with extend() before committing release intent.
            if deadline_at is not None and (
                d["stop_by"] > deadline_at or (d["release_requested"] and not d["cleanup_pending"])
            ):
                return lambda: False
            if d["device_released"]:
                return lambda: True
            self._release_intent(c, d, reason, busy)
            if d["cleanup_pending"]:
                # A delayed ACK invalidates the earlier absence/cost proof. Once
                # cleanup starts only a fenced backend confirmation can settle it.
                c.execute(
                    """UPDATE device_leases SET released_at=NULL,actual_cost=NULL,
                    creation_state='OBSERVED' WHERE device_lease_id=?""",
                    (did,),
                )
            elif not d["ensure_started"] and d["creation_state"] == "UNKNOWN":
                retire_unstarted(c, self.clock())
                if busy and reason == "BIND_FAILED":
                    acquisition.retry_binding(c, did, d["generation"], self.clock(), self.uniform)
                return lambda: True

        return lambda: self._release_backend(d, busy)

    def _release_backend(self, d: sqlite3.Row, busy: bool) -> bool:
        did = d["device_lease_id"]
        # Suppress background retries during a foreground release. Independent
        # stop/revoke calls still have priority and may race to confirm cleanup.
        with self._maintenance_lock:
            self._releasing[did] = self._releasing.get(did, 0) + 1
        try:
            return self._confirm_release(d, busy)
        finally:
            with self._maintenance_lock:
                self._releasing[did] -= 1
                if not self._releasing[did]:
                    del self._releasing[did]

    def _settle_image(self, d: sqlite3.Row) -> bool:
        """Keep destruction fenced while one controller saves or recovers the image."""
        did, gen = d["device_lease_id"], d["generation"]
        provider = self.compute[d["provider_id"]]
        locks = self.root / "image_locks"
        locks.mkdir(exist_ok=True)
        with (locks / did).open("a+b") as lock:
            lock.seek(0)
            try:
                lock_agent(lock.fileno())
            except OSError:
                # Do not wait on the image worker. Another controller may
                # stop GPU billing, but must leave the disk and lease intact.
                power_off = getattr(provider, "power_off_for_image", None)
                if callable(power_off):
                    power_off(did, d["backend_ref"])
                return False
            with self.db.transaction() as c:
                live = c.execute(DEV, (did,)).fetchone()
                if live["generation"] != gen or live["device_released"]:
                    return False
                if not live["save_image_pending"]:
                    return True
                name = live["save_image_name"]
                # An abandoned worker may have sent the save request. Never
                # repeat a non-idempotent POST on recovery.
                operation = "resume_image_save" if live["save_image_started"] else "save_image"
                saver = getattr(provider, operation, None)
                if not callable(saver):
                    raise OrchError(f"Provider cannot {operation}")
                c.execute(
                    "UPDATE device_leases SET save_image_started=1 WHERE device_lease_id=?", (did,)
                )
            try:
                uid = saver(did, name, backend_ref=live["backend_ref"])
                if not uid:
                    raise OrchError("Image save returned no image UUID")
                event, payload = "image_saved", {"image_name": name, "image_uuid": str(uid)}
            except Exception as exc:  # noqa: BLE001 - record a definitive adapter failure before teardown
                if isinstance(provider, AutoDLAdapter) and provider.image_save_pending(did):
                    # Lost POST acknowledgement. Leave both barriers in place
                    # so the next controller only polls the original request.
                    return False
                event, payload = (
                    "image_save_failed",
                    {"image_name": name, "error": redact(f"{type(exc).__name__}: {exc}")[:240]},
                )
            with self.db.transaction() as c:
                c.execute(
                    """INSERT INTO events(ts,grant_id,run_id,device_lease_id,task_lease_id,
                    generation,event_type,payload_json)
                    SELECT ?,grant_id,run_id,device_lease_id,task_lease_id,generation,?,?
                    FROM task_leases WHERE device_lease_id=? AND generation=?""",
                    (self.clock(), event, json.dumps(payload), did, gen),
                )
                c.execute(
                    """UPDATE device_leases SET save_image_pending=0
                    WHERE device_lease_id=? AND generation=?""",
                    (did, gen),
                )
            return True

    def _confirm_release(self, d: sqlite3.Row, busy: bool) -> bool:
        did = d["device_lease_id"]
        started = monotonic()
        ids = {"device": did, "generation": d["generation"]}
        try:
            with self.diag.scope(**ids):
                if d["save_image_pending"] and not self._settle_image(d):
                    return False
                proof = self.compute[d["provider_id"]].release(did, d["backend_ref"])
        except Exception:  # noqa: BLE001 - adapter failures leave release intent for retry
            self.diag.emit("release", "ERROR", error_code="IO", **ids)
            proof = ReleaseResult(False)
        if proof.warning:
            self.db.event("release_unconfirmed", dict(d), warning=redact(proof.warning))
        if not proof.clean and busy:
            with self.db.transaction() as c:
                c.execute(
                    """UPDATE run_acquisitions SET state='ended',last_reason='CAPACITY_UNAVAILABLE'
                    WHERE last_reason='CLEARING' AND active_task_lease_id IN
                    (SELECT task_lease_id FROM task_leases WHERE device_lease_id=?)""",
                    (did,),
                )
        if proof.clean:
            with self.db.transaction() as c:
                # An absence check begun before a late acknowledgement cannot
                # confirm cleanup of the newly discovered backend handle.
                changed = c.execute(
                    """UPDATE device_leases SET device_released=1,cleanup_pending=0,phase='released',
                    creation_state=CASE WHEN creation_state='UNKNOWN' AND backend_ref IS NULL AND ?
                      THEN 'NEVER_CREATED' ELSE creation_state END,
                    released_at=coalesce(released_at,?),actual_cost=coalesce(?,actual_cost),
                    balance_after=coalesce(?,balance_after) WHERE device_lease_id=? AND NOT device_released
                    AND backend_ref IS ? AND release_rev=? AND generation=? RETURNING release_reason,creation_state""",
                    (
                        proof.never_created and proof.actual_cost in (None, 0.0),
                        self.clock(),
                        proof.actual_cost,
                        proof.balance,
                        did,
                        d["backend_ref"],
                        d["release_rev"],
                        d["generation"],
                    ),
                ).fetchone()
                if not changed and not c.execute(DEV, (did,)).fetchone()["device_released"]:
                    return False
                if changed:
                    self._settle_released_run(c, d, changed, proof)
            if changed:
                # Account movement can include siblings. Keep it separate from provider-attributed cost.
                delta = (
                    d["balance_before"] - proof.balance
                    if proof.balance is not None and d["balance_before"] is not None
                    else None
                )
                self.db.event(
                    "released",
                    dict(d),
                    reason=changed[0],
                    actual_cost=proof.actual_cost,
                    balance_delta=delta,
                )
        elapsed = round((monotonic() - started) * 1000)
        if proof.clean:
            self.diag.emit("release", release_confirm_ms=elapsed, duration_ms=elapsed, **ids)
        else:
            self.diag.emit("release", "WARN", error_code="PENDING_VERIFY", duration_ms=elapsed, **ids)
        return proof.clean

    def _settle_released_run(
        self, c: sqlite3.Connection, d: sqlite3.Row, changed: sqlite3.Row, proof: ReleaseResult
    ) -> None:
        # Commit clearance and the durable cursor together. A successor
        # can resume this round without repeating its rejected offers.
        did, gen = d["device_lease_id"], d["generation"]
        reason = changed["release_reason"]
        if reason != "LATE_CREATE":
            c.execute(
                """UPDATE run_acquisitions SET state='waiting_capacity',active_task_lease_id=NULL,
                next_attempt_at=?,last_reason='HANDOFF_RETRY' WHERE state='acquiring'
                AND last_reason='CLEARING' AND NOT cancel_requested AND active_task_lease_id IN
                (SELECT task_lease_id FROM task_leases WHERE device_lease_id=? AND generation=?
                AND reason_code='HANDOFF_UNSTARTED')""",
                (self.clock() + 2, did, gen),
            )
            acquisition.expire(c, self.clock())
        if reason == "BIND_FAILED":
            acquisition.retry_binding(c, did, gen, self.clock(), self.uniform)
        elif reason == "CREATE_EXPIRED":
            settle_expired_create(c, self.clock(), did)
        elif reason == "CAPACITY_UNAVAILABLE":
            retry = gen > 1 or (
                changed["creation_state"] != "OBSERVED"
                and (proof.actual_cost == 0.0 or changed["creation_state"] == "NEVER_CREATED")
            )
            c.execute(
                """UPDATE run_acquisitions SET last_reason='CAPACITY_UNAVAILABLE',
                state=CASE WHEN ? THEN 'acquiring' ELSE 'ended' END,
                active_task_lease_id=CASE WHEN ? THEN NULL ELSE active_task_lease_id END,
                next_attempt_at=CASE WHEN ? THEN retry_not_before END
                WHERE last_reason='CLEARING' AND NOT cancel_requested AND active_task_lease_id IN
                (SELECT task_lease_id FROM task_leases WHERE device_lease_id=? AND generation=?)""",
                (retry, retry, retry, did, gen),
            )
        elif reason == "DEADLINE":
            arm_recovery(c, did, gen)
        acquisition.wake_waiting(c, d["grant_id"], self.clock())

    def _health(self, d: Json, deep: bool = False) -> HealthResult:
        did = d["device_lease_id"]
        start = monotonic()
        provider = self.compute[d["provider_id"]]
        hardware = json.loads(d["spec_actual_json"] or d["spec_requested_json"])["hardware"]
        local = (
            isinstance(provider, LocalProcessCompute)
            and not getattr(provider, "gpus", None)
            and hardware.lower() == "cpu"
        )
        floor = self.disk_floor or (0.1 if local else 1.0)
        deadline = min(self.clock() + 20, d["stop_by"])
        budget = deadline - self.clock()
        try:
            with transport_guard(
                lambda: self._cancelled(did, d["generation"]) or self.clock() >= deadline
            ):
                h = bounded_probe(
                    lambda: provider.health_check(
                        did, hardware=hardware, deep=deep, min_free_disk_gb=floor, deadline=deadline
                    ),
                    budget,
                    key=(self.root, d["provider_id"], "health", did),
                )
            if self.clock() >= deadline or not isinstance(h, HealthResult):
                raise TimeoutError
            json.dumps(asdict(h), allow_nan=False)
            if h.free_disk_gb is not None and h.free_disk_gb < floor:
                h = replace(h, healthy=False, reason="DISK_LOW")
        except Exception:  # noqa: BLE001 - transport uncertainty does not diagnose GPU failure
            h = HealthResult(False, "PROBE_UNCERTAIN")
        self.diag.emit(
            "health_check",
            "INFO" if h.healthy else "WARN",
            device=did,
            generation=d["generation"],
            duration_ms=round((monotonic() - start) * 1000),
            error_code=None if h.healthy else "UNHEALTHY",
        )
        return replace(h, checked_at=self.clock())

    @staticmethod
    def _record_health(c: sqlite3.Connection, did: str, h: HealthResult) -> None:
        c.execute(
            "UPDATE device_leases SET health_json=?,health_checked_at=? WHERE device_lease_id=?",
            (json.dumps(asdict(h)), h.checked_at, did),
        )

    def _unstarted(self, did: str, gen: int) -> bool:
        d = self.db.one(DEV, did)
        if gen < 2 or d["generation"] != gen or d["phase"] != "acquiring" or d["release_requested"]:
            return False

        return self._abort_unstarted(did, gen, d)

    def _abort_unstarted(self, did: str, gen: int, d: Json) -> bool:
        if not self.compute[d["provider_id"]].abort_unstarted(did, gen):
            return False
        health = self._health(d)
        with self.db.transaction() as c:
            now = self.clock()
            d = dict(c.execute(DEV, (did,)).fetchone())
            t = c.execute(
                "SELECT * FROM task_leases WHERE device_lease_id=? AND generation=?", (did, gen)
            ).fetchone()
            if (
                d["generation"] != gen
                or d["release_requested"]
                or d["phase"] != "acquiring"
                or t["phase"] != "acquiring"
                or t["receipt_ref"]
                or t["latest_ckpt_ref"]
                or t["last_heartbeat_at"]
            ):
                return False
            q = c.execute(acquisition.RUN, (t["run_id"],)).fetchone()
            g = c.execute(GRANT, (d["grant_id"],)).fetchone()
            if (
                not q
                or q["cancel_requested"]
                or q["active_task_lease_id"] != t["task_lease_id"]
                or g["status"] != "active"
            ):
                return False
            self._record_health(c, did, health)
            until = min(d["handoff_until"] or 0, d["stop_by"], g["expires_at"] or math.inf)
            warm = health.healthy and until > now and policy(g).allow_reuse
            used = self._retry_usage(c, q["root_run_id"])
            retry = used < g["max_retries_per_run"] and (warm or not q["reuse_device"])
            timeout = q["acquire_by"] > q["started_at"] and q["acquire_by"] <= now + 2
            if timeout:
                retry = False
            c.execute(
                """UPDATE task_leases SET phase='ended',task_result='failed',reason_code='HANDOFF_UNSTARTED',
                ended_at=?,token_revoked=1 WHERE task_lease_id=?""",
                (now, t["task_lease_id"]),
            )
            if retry and not warm:
                c.execute(
                    """UPDATE run_acquisitions SET state='acquiring',last_reason='CLEARING',
                    next_attempt_at=NULL WHERE run_id=?""",
                    (q["run_id"],),
                )
            elif retry:
                c.execute(
                    """UPDATE run_acquisitions SET state='waiting_capacity',active_task_lease_id=NULL,
                    next_attempt_at=?,last_reason='HANDOFF_RETRY' WHERE run_id=?""",
                    (now + 2, q["run_id"]),
                )
            else:
                c.execute(
                    "UPDATE run_acquisitions SET state='ended',last_reason=? WHERE run_id=?",
                    ("ACQUIRE_TIMEOUT" if timeout else "HANDOFF_UNSTARTED", q["run_id"]),
                )
            if warm:
                c.execute(
                    "UPDATE device_leases SET phase='active',keep_warm_until=? WHERE device_lease_id=?",
                    (until, did),
                )
            else:
                self._release_intent(
                    c,
                    c.execute(DEV, (did,)).fetchone(),
                    retirement(health) if not health.healthy else "DEADLINE",
                )
        if retry:
            self.diag.emit("dispatch", "WARN", device=did, generation=gen, error_code="HANDOFF_RETRY")
        if not warm:
            self.release(did, "HANDOFF_UNSTARTED", gen)
        return True
