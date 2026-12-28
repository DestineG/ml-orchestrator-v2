"""Offer selection, atomic reservations, dispatch and run continuation."""

import hashlib
import json
import math
import secrets
import sqlite3
import subprocess
from contextlib import closing
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from http.client import HTTPException
from time import monotonic
from typing import Literal

from . import acquisition, planning, recovery
from ._master_context import MasterContext
from .adapters.compute_autodl import AutoDLAdapter
from .adapters.compute_colab import ColabAdapter
from .adapters.remote import transport_guard
from .agent.node_agent import redact, training_env
from .diagnostics import scoped, span, trace_id
from .observations import recovery_pending
from .planning import WARM, Candidate, admit, policy
from .protocols import StorageService, component, join_uri
from .teardown import DEV, GRANT, TASK, InventoryProbe, bounded_probe, retirement
from .types import (
    BalanceBelowFloor,
    BudgetExceeded,
    CapacityBusy,
    CapacityUnavailable,
    ComputeCapabilities,
    ConcurrencyLimit,
    EnsureSpec,
    HardwareIneligible,
    HardwareNeeds,
    IdempotencyConflict,
    InspectResult,
    Json,
    Offer,
    OrchError,
    PendingVerify,
    StaleLease,
    TaskSpec,
    WarmDeviceUnavailable,
    WarmHandoffUnstarted,
)

_balance_bound = planning.balance_bound


def retry_usage(c: sqlite3.Connection, root: str, current: str | None = None) -> int:
    return int(
        c.execute(
            """SELECT count(DISTINCT CASE WHEN t.run_id!=root_run_id AND t.run_id IS NOT ? THEN t.run_id END)
        + count(CASE WHEN reason_code='HANDOFF_UNSTARTED' THEN 1 END)
        FROM task_leases t JOIN device_leases d USING(device_lease_id)
        WHERE root_run_id=? AND d.creation_state!='NEVER_CREATED' AND (t.ensure_started OR t.phase!='ended')""",
            (current, root),
        ).fetchone()[0]
    )


def retry_root(
    c: sqlite3.Connection, grant: sqlite3.Row | Json, parent: str, current: str | None = None
) -> str:
    row = c.execute(TASK, (parent,)).fetchone()
    if row is None:
        row = c.execute(acquisition.RUN, (parent,)).fetchone()
        if not row or row["state"] != "ended":
            raise OrchError("invalid parent run")
    elif recovery_pending(row):
        raise OrchError("deadline recovery pending")
    if row["grant_id"] != grant["grant_id"]:
        raise OrchError("invalid parent run")
    root = str(row["root_run_id"] or parent)
    count = retry_usage(c, root, current)
    if count >= grant["max_retries_per_run"]:
        raise OrchError("retry limit")
    return root


def _check_fallback(grant: Json, needs: HardwareNeeds) -> None:
    if not needs.fallback_stages:
        return
    limits = policy(grant)
    allowed = json.loads(grant["allowed_compute_json"])
    for stage in needs.fallback_stages:
        for hw in stage.preferences:
            if not any(limits.permits(pid, hw) for pid in allowed):
                raise OrchError(f"fallback stage hardware not permitted by grant: {hw}")


def _request_payload(spec: TaskSpec, reuse_device: str | None, parent: str | None) -> tuple[str, str]:
    fields = asdict(spec)
    raw = json.dumps(fields, sort_keys=True, allow_nan=False)
    # Default controls must not invalidate request keys sealed by older masters.
    for name in (
        "input_stall_s",
        "final_ckpt_grace_s",
        "download_workers",
        "retry_backoff_s",
        "heartbeat_interval_s",
        "checkpoint_keep",
        "input_roots",
        "prefer",
        "reuse_policy",
        "input_cache",
        "input_cache_max_bytes",
        "code_root",
        "code_refs",
        "acquire_timeout_s",
        "auto_resume",
        "auto_extend_s",
        "auto_extend_max_s",
        "auto_extend_lead_s",
        "image_uuid",
        "save_image_name",
        "cuda_v_from",
    ):
        if fields[name] == getattr(TaskSpec, name):
            del fields[name]
    if isinstance(fields.get("needs"), dict) and not fields["needs"].get("fallback_stages"):
        fields["needs"].pop("fallback_stages", None)
    identity = json.dumps(fields, sort_keys=True)
    digest = hashlib.sha256(json.dumps([identity, reuse_device, parent]).encode()).hexdigest()
    return raw, digest


def _observe_balance(
    balances: dict[planning.Wallet, float | None], offer: Offer, balance: float | None
) -> None:
    # Targets sharing a wallet may have different cache ages. Call order
    # cannot establish freshness, so keep the lower bound for this pass.
    key = planning.wallet(offer)
    balances[key] = _balance_bound(balances.get(key, balance), balance)


@dataclass(slots=True)
class _Round:
    """Admission history that must survive a rejected offer or a cold fallback."""

    wallet_revisions: dict[planning.Wallet, int]
    reclaim: str | None
    busy: bool
    rejected: BudgetExceeded | None = None
    warm_candidates: list[Candidate] = field(default_factory=list)
    inspected_balances: dict[planning.Wallet, float | None] = field(default_factory=dict)
    skipped_accounts: set[tuple[str, str]] = field(default_factory=set)
    preflighted_caps: set[ComputeCapabilities] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class _Window:
    now: float
    stop: float
    deadline: float


@dataclass(frozen=True, slots=True)
class _Device:
    did: str
    gen: int
    stop: float
    deadline: float
    offer: Offer
    rollback: sqlite3.Row | None = None


@dataclass(frozen=True, slots=True)
class _Reservation:
    offer: Offer
    did: str
    gen: int
    tid: str
    stop: float
    deadline: float
    created_at: float
    create_window: float
    warm_rollback: sqlite3.Row | None
    ids: Json


class SchedulerMixin(MasterContext):
    _retry_usage = staticmethod(retry_usage)

    def _task(self, grant: Json, spec: TaskSpec, reuse_device: str | None = None) -> TaskSpec:
        limits = policy(grant)
        if spec.auto_resume != "off" and not limits.allow_auto_resume:
            raise OrchError("grant forbids auto_resume")
        _check_fallback(grant, spec.needs)
        limits.check_duration(spec.duration_s)
        limits.check_window(spec.keep_warm_s)
        if reuse_device == "":
            raise StaleLease()
        if (reuse_device is not None or spec.reuse_policy == "require") and not limits.allow_reuse:
            raise OrchError("grant forbids reuse")
        if (
            not spec.command
            or min(spec.duration_s, spec.create_timeout_s, spec.stall_timeout_s) <= 0
            or not math.isfinite(spec.duration_s)
            or (spec.heartbeat_timeout_s is not None and spec.heartbeat_timeout_s <= 0)
            or (spec.graceful_stop_s is not None and spec.graceful_stop_s < 0)
            or spec.receipt_grace_s <= 0
            or spec.prefer not in (None, "speed", "cost")
        ):
            raise OrchError("invalid task")
        for name in spec.required_outputs:
            component(name)
        if len(set(spec.required_outputs)) != len(spec.required_outputs):
            raise OrchError("duplicate required output")
        if (
            spec.input_roots
            or (spec.code_root and spec.code_refs is None)
            or any(r and not r.startswith("ref:") for r in (*spec.inputs, spec.code, spec.resume_from))
        ):
            spec = TaskSpec.parse(self.prepare(asdict(spec), grant["grant_id"]))
        return replace(spec, env=training_env(spec.env))

    @span("plan")
    def _offers(
        self,
        grant: Json,
        needs: HardwareNeeds,
        prefer: str | None,
        sources: tuple[StorageService, ...],
        warm: bool,
        revisions: dict[planning.Wallet, int],
        task: TaskSpec | None = None,
        run: str | None = None,
    ) -> list[Offer]:
        target, _ = self.storage.locate(grant["managed_output_prefix"])
        # Link provider calls before reservation, including an unavailable
        # wallet. A plan alone is not a provider probe or a task attempt.
        with self.diag.scope(run=run):
            return planning.offers_for(
                self.compute, target, grant, needs, prefer, sources, warm, task, self._wallets, revisions
            )

    def _sources(self, grant: Json, files: tuple[Json, ...]) -> tuple[StorageService, ...]:
        target, base = self.storage.locate(grant["managed_output_prefix"])
        sources: dict[str, StorageService] = {}
        groups: dict[str, list[Json]] = {target.storage_id: []}
        for item in files:
            service, uri = self.storage.locate(item["uri"])
            if require_read := getattr(service, "require_read", None):
                require_read(uri)
            sources[service.storage_id] = service
            groups.setdefault(service.storage_id, []).append(item | {"uri": uri})
        for key, items in groups.items():
            service = sources.get(key, target)
            if preflight := getattr(service, "preflight", None):
                namespace = join_uri(base, "t" + "0" * 20) if service is target else None
                preflight(items, namespace)
        return tuple(sources.values())

    def _warm_inventory(
        self, row: Json, offer: Offer, spec: TaskSpec, explicit: str | None
    ) -> list[InspectResult]:
        did, gen = row["device_lease_id"], row["generation"]
        adapter = self.compute[offer.provider_id]
        if isinstance(adapter, AutoDLAdapter):
            try:
                image = adapter.resolve_image(offer.hardware, spec)
                adapter.warm_endpoint(did, gen, image.image_uuid)
            except OrchError:
                if explicit:
                    raise
                return []
        else:
            default = getattr(adapter, "image_uuid", "") or ""
            previous = row["previous_image_uuid"] or default
            if previous.strip() != (spec.image_uuid or default).strip():
                if explicit:
                    raise OrchError("warm device image_uuid mismatch")
                return []
        # Provider I/O precedes the transaction that fences this generation.
        try:
            with transport_guard(partial(self._cancelled, did, gen)):
                return bounded_probe(
                    lambda: adapter.inspect(did),
                    20,
                    key=InventoryProbe(self.root, offer.provider_id, targeted=True),
                )
        except (OSError, subprocess.SubprocessError, OrchError):
            return []

    def _warm_ready(
        self,
        row: Json,
        offer: Offer,
        spec: TaskSpec,
        explicit: str | None,
        retire_lost: bool,
        balances: dict[planning.Wallet, float | None],
    ) -> bool:
        did, gen = row["device_lease_id"], row["generation"]
        adapter = self.compute[offer.provider_id]
        for item in self._warm_inventory(row, offer, spec, explicit):
            if (
                item.device_lease_id != did
                or item.generation not in (None, gen)
                or item.backend_ref != row["backend_ref"]
            ):
                continue
            # An expiring Colab snapshot can age out between the offer and inventory.
            if item.balance is not None or (
                isinstance(adapter, ColabAdapter) and adapter.usage_cache_ttl_s > 0
            ):
                _observe_balance(balances, offer, item.balance)
            if item.state == "finished" or (
                item.state == "unstarted" and gen >= 2 and row["handoff_until"]
            ):
                health = self._health(row)
                if health.healthy:
                    return True
                if health.reason in ("PROBE_UNCERTAIN", "UNREACHABLE"):
                    continue
                reason = retirement(health)
            elif item.state == "lost":
                reason = "AGENT_LOST"
            else:
                continue
            if retire_lost and (reason != "AGENT_LOST" or explicit or spec.reuse_policy == "prefer"):
                try:
                    self.release(did, reason, gen)
                except StaleLease:
                    pass
                cache = getattr(adapter, "_balance_cache", None)
                if isinstance(cache, tuple) and cache:
                    _observe_balance(balances, offer, cache[0])
        return False

    def _candidates(
        self,
        grant: Json,
        spec: TaskSpec,
        offers: list[Offer],
        explicit: str | None = None,
        *,
        state: _Round | None = None,
    ) -> list[Candidate]:
        result: list[Candidate] = []
        # Keep independent inventory evidence separate from replaceable catalog quotes.
        balances = state.inspected_balances if state else {}
        reclaim = state.reclaim if state else None
        if (explicit or spec.reuse_policy != "never") and policy(grant).allow_reuse:
            now = self.clock()
            grant_policy = policy(grant)
            warm_cutoff = (
                now if reclaim or explicit or grant_policy.allow_extension else now + spec.duration_s
            )
            warm = self.db.rows(
                WARM + " ORDER BY d.stop_by",
                grant["grant_id"],
                now,
                warm_cutoff,
            )
            for offer in offers:
                for row in warm:
                    if not planning.warm_matches(
                        offer, row, spec, grant, grant_policy, now, explicit, reclaim, self.compute
                    ):
                        continue
                    if self._warm_ready(row, offer, spec, explicit, state is not None, balances):
                        result.append(
                            (planning.reused(offer, spec), row["device_lease_id"], row["generation"])
                        )
        if explicit and not result:
            raise StaleLease()
        if not explicit and spec.reuse_policy != "require":
            result.extend((offer, None, None) for offer in offers)
        # Reservations apply these bounds after any required wallet refresh.
        if state is not None:
            return result
        return [(planning.with_inventory_balance(o, balances), did, gen) for o, did, gen in result]

    @scoped
    def plan(
        self,
        grant_id: str,
        needs: HardwareNeeds | TaskSpec | None = None,
        prefer: str | None = None,
        *,
        spec: TaskSpec | None = None,
        sources: tuple[StorageService, ...] = (),
    ) -> list[Offer]:
        grant = self.db.one(GRANT, grant_id)
        if isinstance(needs, TaskSpec):
            spec = needs
        if spec is None:
            hw_needs = needs if isinstance(needs, HardwareNeeds) else HardwareNeeds()
            _check_fallback(grant, hw_needs)
        else:
            spec = self._task(grant, spec)
            hw_needs = spec.needs
            prefer = prefer if prefer is not None else spec.prefer
            sources = (*sources, *self._sources(grant, self.files(grant, spec)))
        for _ in range(3):
            revisions = self._wallets.snapshot()
            offers = self._offers(
                grant, hw_needs, prefer, sources, bool(spec and spec.keep_warm_s), revisions, spec
            )
            candidates = self._candidates(grant, spec, offers) if spec is not None else []
            with closing(self.db.connect()) as c:
                c.execute("BEGIN")
                if not self._wallets.current(c, offers, revisions):
                    # Close the stale snapshot before retrying provider I/O.
                    continue
                if spec is None:
                    return offers
                live = c.execute(GRANT, (grant_id,)).fetchone()
                return planning.admissible(c, live, spec, candidates, self.compute, self.clock)
        raise CapacityUnavailable("wallet changed repeatedly while checking the balance")

    _check_new = staticmethod(planning.check_new)

    @scoped
    def submit(
        self,
        grant_id: str,
        spec: TaskSpec,
        request_key: str | None = None,
        reuse_device: str | None = None,
        parent: str | None = None,
        *,
        reuse_policy: str | None = None,
        _automatic: bool = False,
    ) -> Json:
        now = self.clock()
        if reuse_policy is not None:
            spec = replace(spec, reuse_policy=reuse_policy)
        grant = self.db.one(GRANT, grant_id)
        spec = self._task(grant, spec, reuse_device)
        raw, digest = _request_payload(spec, reuse_device, parent)

        # Replay needs neither mutable inputs nor a currently available provider.
        if request_key is not None:
            with self.db.transaction() as c:
                prior = acquisition.replay(c, grant_id, request_key, digest)
            if prior:
                return self.status(prior)
        timeout = spec.acquire_timeout_s
        if timeout is None:
            timeout = policy(grant).default_acquire_timeout_s
        files = self.files(grant, spec)
        run = "r" + secrets.token_hex(10)
        with self.db.transaction() as c:
            prior = acquisition.replay(c, grant_id, request_key, digest)
            if not prior:
                g = c.execute(GRANT, (grant_id,)).fetchone()
                if _automatic and (not parent or not self._auto_parent(c, parent)):
                    raise StaleLease()
                # A single-round submission blocked at the gate has no accepted Run.
                # Keep existing workflow deferral and concurrency error precedence.
                if not timeout and not reuse_device and spec.reuse_policy == "never":
                    self._check_new(c, g, now + spec.duration_s)
                root = retry_root(c, g, parent) if parent else run
                by = now + timeout
                if g["expires_at"] is not None:
                    by = min(by, g["expires_at"] - spec.duration_s)
                if g["status"] != "active" or by < now or (timeout and by == now):
                    raise OrchError("inactive grant or grant expires before stop_by")
                c.execute(
                    """INSERT INTO run_acquisitions(run_id,grant_id,request_key,request_hash,
                    spec_json,parent_run_id,root_run_id,reuse_device,state,started_at,acquire_by,next_attempt_at)
                    VALUES (?,?,?,?,?,?,?,?,'waiting_capacity',?,?,?)""",
                    (run, grant_id, request_key, digest, raw, parent, root, reuse_device, now, by, now),
                )
                if parent:
                    recovery.claim_successor(c, parent, run, self.clock())
                    c.execute(
                        """UPDATE run_acquisitions SET hw_faults_json=coalesce((SELECT hw_faults_json
                        FROM run_acquisitions WHERE grant_id=? AND root_run_id=? AND run_id!=? LIMIT 1),'{}') WHERE run_id=?""",
                        (grant_id, root, run, run),
                    )
                    if _automatic:
                        self._link_auto(c, parent, run)
                for file in files:
                    if not c.execute(
                        "UPDATE artifacts SET pinned=1 WHERE artifact_ref=?", (file["ref"],)
                    ).rowcount:
                        raise OrchError("expired input")
        return self.status(prior) if prior else self.advance_acquisition(run)

    @scoped
    def advance_acquisition(self, run_id: str) -> Json:
        q = acquisition.claim(self.db, run_id, self.clock())
        if q:
            try:
                with self._maintenance():
                    self._attempt_round(q)
            except Exception as exc:
                if (
                    isinstance(exc, (ConcurrencyLimit, CapacityUnavailable))
                    or acquisition.transient(exc)
                ) and self.db.rows(
                    "SELECT 1 FROM run_acquisitions WHERE run_id=? AND auto_resumed_to=?",
                    q["parent_run_id"],
                    run_id,
                ):
                    # The durable workflow link already points here. Preserve the claim for a later tick.
                    with self.db.transaction() as c:
                        c.execute(
                            f"""UPDATE run_acquisitions SET state='waiting_capacity',last_reason='ADMISSION_DEFERRED',
                            next_attempt_at=? WHERE run_id=? AND claim_generation=? AND {acquisition.UNBOUND}""",
                            (self.clock() + 2, run_id, q["claim_generation"]),
                        )
                        acquisition.expire(c, self.clock())
                    return self.status(run_id)
                if (q["round_no"] > 1 or q["acquire_by"] > q["started_at"]) and acquisition.transient(
                    exc
                ):
                    acquisition.complete_round(
                        self.db, q, self.clock(), self.uniform, "CONTROL_UNAVAILABLE", busy=True
                    )
                    return self.status(run_id)
                acquisition.reject(
                    self.db, q, exc.code if isinstance(exc, OrchError) else "DISPATCH_ERROR"
                )
                if q["round_no"] == 1:
                    raise
        return self.status(run_id)

    def _attempt_round(self, q: Json) -> None:
        run, grant_id = q["run_id"], q["grant_id"]
        grant = self.db.one(GRANT, grant_id)
        if grant["expires_at"] is not None and grant["expires_at"] <= self.clock():
            with self.db.transaction() as c:
                acquisition.expire(c, self.clock())
            return
        raw, parent, reuse_device = q["spec_json"], q["parent_run_id"], q["reuse_device"]
        spec = TaskSpec.parse(json.loads(raw))
        elapsed_wait = max(0.0, self.clock() - q["started_at"])
        effective_needs = spec.needs.effective(elapsed_wait)
        if effective_needs.preferences != spec.needs.preferences:
            unlocked = [s.after_s for s in spec.needs.fallback_stages if s.after_s <= elapsed_wait]
            stage_after = unlocked[-1]
            if not self.db.rows(
                """SELECT 1 FROM events WHERE event_type='hardware_stage_unlocked'
                AND run_id=? AND json_extract(payload_json,'$.after_s')=?""",
                run,
                stage_after,
            ):
                self.db.event(
                    "hardware_stage_unlocked",
                    {"grant_id": grant_id, "run_id": run},
                    after_s=stage_after,
                    preferences=list(effective_needs.preferences),
                )
        spec_for_round = replace(spec, needs=effective_needs)
        files = self.files(grant, spec)
        wallet_revisions = self._wallets.snapshot()
        offers = self._offers(
            grant,
            effective_needs,
            spec.prefer,
            self._sources(grant, files),
            bool(reuse_device or spec.keep_warm_s),
            wallet_revisions,
            spec_for_round,
            run,
        )
        busy = any(device is None for _, _, device in json.loads(q["tried_json"]))
        reclaim = None
        if parent and self.db.rows(
            "SELECT 1 FROM run_acquisitions WHERE run_id=? AND auto_resumed_to=?", parent, run
        ):
            reclaim = self.db.one(TASK, parent)["device_lease_id"]
        state = _Round(wallet_revisions, reclaim, busy)
        candidates = self._candidates(grant, spec_for_round, offers, reuse_device, state=state)
        self._try_candidates(q, grant, files, spec, spec_for_round, candidates, state)

    def _order_round(self, q: Json, grant: Json, candidates: list[Candidate]) -> None:
        demoted = recovery.demoted(q["hw_faults_json"], policy(grant), self.clock())
        now_sort = self.clock()
        cooldown_map: dict[tuple[str, str, str], float] = {}
        with closing(self.db.connect()) as c:
            accounts = {
                (offer.provider_id, offer.billing_account_id or "default")
                for offer, device, _ in candidates
                if device is None
            }
            for provider, account in accounts:
                cooldowns = acquisition.capacity_cooldowns(c, provider, account, now_sort)
                for hw, until in cooldowns.items():
                    cooldown_map[provider, account, hw] = until
        planning.order_candidates(candidates, demoted, cooldown_map, now_sort)

    def _try_candidates(
        self,
        q: Json,
        grant: Json,
        files: tuple[Json, ...],
        spec: TaskSpec,
        spec_for_round: TaskSpec,
        candidates: list[Candidate],
        state: _Round,
    ) -> None:
        unavailable: dict[planning.Wallet, planning.WalletUnavailable] = {}
        state.warm_candidates = [item for item in candidates if item[1] is not None]
        if state.warm_candidates:
            with closing(self.db.connect()) as c:
                unavailable = planning.unavailable_wallets(
                    c,
                    q["grant_id"],
                    self.clock(),
                    state.warm_candidates,
                    self.compute,
                    explicit=q["reuse_device"],
                )
            if unavailable and q["reuse_device"]:
                raise next(iter(unavailable.values()))
            candidates = [item for item in candidates if planning.wallet(item[0]) not in unavailable]
        if not q["reuse_device"]:
            self._order_round(q, grant, candidates)
        long_poll = any(
            device is None
            and getattr(self.compute[offer.provider_id], "probe_profile", "exponential") == "long_poll"
            for offer, device, _ in candidates
        )
        for index, choice in enumerate(candidates):
            quoted, device, _ = choice
            if planning.wallet(quoted) in unavailable:
                continue
            acct_key = (quoted.provider_id, quoted.billing_account_id or "default")
            if device is None and acct_key in state.skipped_accounts:
                continue
            later_warm = device is None and any(d is not None for _, d, _ in candidates[index + 1 :])
            try:
                reservation = self._reserve_candidate(
                    q, spec_for_round, choice, state, later_warm=later_warm
                )
            except planning.WalletUnavailable as exc:
                if q["reuse_device"]:
                    raise
                unavailable[planning.wallet(quoted)] = exc
                continue
            if reservation == "skip":
                continue
            if reservation == "cancelled":
                return
            if reservation == "limit":
                break
            assignment = self._assignment(q, grant, files, spec, reservation, state)
            if assignment is None:
                return
            deadline = self._begin_ensure(q, reservation)
            if deadline is None:
                return
            retry = self._dispatch(
                q, reservation, assignment, deadline, state, more=index + 1 < len(candidates)
            )
            if not retry:
                return
        if state.busy:
            acquisition.complete_round(
                self.db,
                q,
                self.clock(),
                self.uniform,
                "CONCURRENCY_LIMIT"
                if isinstance(state.rejected, ConcurrencyLimit)
                else "CAPACITY_UNAVAILABLE",
                busy=True,
                probe_profile="long_poll" if long_poll else "exponential",
            )
            return
        if unavailable:
            raise next(iter(unavailable.values()))
        if state.rejected:
            raise state.rejected
        if spec.reuse_policy == "require":
            raise WarmDeviceUnavailable()
        raise CapacityUnavailable()

    def _assignment(
        self,
        q: Json,
        grant: Json,
        files: tuple[Json, ...],
        spec: TaskSpec,
        reservation: _Reservation,
        state: _Round,
    ) -> EnsureSpec | None:
        offer, did, gen, tid = reservation.offer, reservation.did, reservation.gen, reservation.tid
        caps = self.compute[offer.provider_id].capabilities
        bind = partial(
            self._bind_and_record_expiries, grant, files, tid, reservation.stop, spec, caps, did, gen
        )
        lazy = reservation.warm_rollback is None and caps.lazy_storage_bind
        try:
            if lazy and caps not in state.preflighted_caps:
                self.preflight_access(grant, files, caps)
                state.preflighted_caps.add(caps)
            access = {} if lazy else bind()
        except Exception as exc:
            self.diag.emit("dispatch", "ERROR", error_code="IO", **reservation.ids)
            if self._handle_bind_failure(q, reservation, exc):
                return None
            raise
        return EnsureSpec(
            offer,
            spec,
            f"{did}:{gen}:{tid}",
            access,
            self.diag.capture_level.lower(),
            bind_access=bind if lazy else None,
        )

    def _begin_ensure(self, q: Json, reservation: _Reservation) -> float | None:
        run, parent = q["run_id"], q["parent_run_id"]
        did, gen, tid = reservation.did, reservation.gen, reservation.tid
        stop, deadline = reservation.stop, reservation.deadline
        now, create_window = reservation.created_at, reservation.create_window
        # Serialize the last cancellable point with stop/revoke and late inventory.
        with self.db.transaction() as c:
            # Binding may have overlapped an extension. Retain provider and device limits.
            live = c.execute(acquisition.RUN, (run,)).fetchone()
            if live["acquire_by"] != q["acquire_by"]:
                q["acquire_by"] = live["acquire_by"]
                deadline = min(stop, now + create_window, q["acquire_by"])
                c.execute(
                    "UPDATE device_leases SET create_by=? WHERE device_lease_id=? AND generation=? AND phase='acquiring'",
                    (deadline, did, gen),
                )
            blocked = bool(
                parent
                and not recovery.ready(
                    c, c.execute(TASK, (parent,)).fetchone(), self.clock(), reserved=did
                )
            )
            expired = self.clock() >= deadline
            launch = (
                not expired
                and not blocked
                and acquisition.safe_history(c, run, tid)
                and c.execute(
                    """UPDATE device_leases SET ensure_started=1 WHERE device_lease_id=? AND generation=?
                AND NOT release_requested AND EXISTS (SELECT 1 FROM run_acquisitions
                WHERE active_task_lease_id=? AND state='acquiring' AND NOT cancel_requested)""",
                    (did, gen, tid),
                ).rowcount
            )
            if launch:
                c.execute("UPDATE task_leases SET ensure_started=1 WHERE task_lease_id=?", (tid,))
        if not launch:
            if blocked and not expired:
                self.release(did, "BIND_FAILED", gen, busy=True)
                return None
            reason = "ACQUIRE_TIMEOUT" if deadline == q["acquire_by"] else "CREATE_EXPIRED"
            self.release(did, reason if expired else "STOP", gen)
            return None
        return deadline

    def _dispatch(
        self,
        q: Json,
        reservation: _Reservation,
        assignment: EnsureSpec,
        deadline: float,
        state: _Round,
        *,
        more: bool,
    ) -> bool:
        """Return whether another offer can be attempted in this round."""
        run = q["run_id"]
        offer, did, gen, tid = reservation.offer, reservation.did, reservation.gen, reservation.tid
        ids, stop = reservation.ids, reservation.stop
        device = did if reservation.warm_rollback is not None else None
        try:
            with (
                self.diag.scope(**ids),
                span("dispatch"),
                transport_guard(partial(self._cancelled, did, gen, tid)),
            ):
                result = self.compute[offer.provider_id].ensure(did, assignment, deadline, stop, device)
        except WarmHandoffUnstarted:
            self._unstarted(did, gen)
            return False
        except CapacityUnavailable as exc:
            return self._capacity_failed(q, assignment.task, reservation, state, exc, more)
        except (PendingVerify, OSError, HTTPException, subprocess.SubprocessError) as exc:
            self._pending_verify(run, reservation, exc)
            return False
        except OrchError as exc:
            self.release(did, exc.code, gen, busy=False)
            with self.db.transaction() as c:
                c.execute(
                    """UPDATE run_acquisitions SET state='ended',active_task_lease_id=NULL,
                    next_attempt_at=NULL,last_reason=? WHERE run_id=? AND active_task_lease_id=? AND NOT cancel_requested""",
                    (exc.code, run, tid),
                )
            raise
        if not self.activate(did, gen, result.backend_ref, asdict(result.offer)):
            return False
        self.db.event(
            "dispatch",
            self.db.one(TASK, run),
            capture_level=self.diag.capture_level,
            trace_id=trace_id(),
        )
        return False

    def _capacity_failed(
        self,
        q: Json,
        spec: TaskSpec,
        reservation: _Reservation,
        state: _Round,
        exc: CapacityUnavailable,
        more: bool,
    ) -> bool:
        run, reuse_device = q["run_id"], q["reuse_device"]
        offer, did, gen, tid = reservation.offer, reservation.did, reservation.gen, reservation.tid
        device = did if reservation.warm_rollback is not None else None
        warm_fallback = device is not None and reuse_device is None and spec.reuse_policy == "prefer"
        is_ineligible = isinstance(exc, HardwareIneligible)
        can_retry = (
            warm_fallback
            or (isinstance(exc, CapacityBusy) and device is None)
            or (is_ineligible and device is None and more)
        )
        if isinstance(exc, CapacityBusy) and device is None:
            with self.db.transaction() as c:
                cooldown_until = acquisition.record_capacity_failure(
                    c,
                    offer.provider_id,
                    offer.billing_account_id or "default",
                    offer.hardware,
                    self.clock(),
                    subcode=exc.subcode,
                    retry_after_s=exc.retry_after_s,
                )
                if exc.retry_after_s is not None and exc.retry_after_s > 0:
                    # Persist before release so another controller resuming
                    # this round cannot lose an explicit provider cooldown.
                    c.execute(
                        """UPDATE run_acquisitions SET retry_not_before=max(retry_not_before, ?)
                        WHERE run_id=? AND active_task_lease_id=?""",
                        (cooldown_until, run, tid),
                    )
            if exc.scope == "account":
                state.skipped_accounts.add((offer.provider_id, offer.billing_account_id or "default"))
        if not self.release(did, "CAPACITY_UNAVAILABLE", gen, busy=can_retry) or not can_retry:
            return False
        if self.db.one(acquisition.RUN, run)["active_task_lease_id"]:
            return False
        state.busy = state.busy or (not warm_fallback and not is_ineligible)
        return True

    def _pending_verify(self, run: str, reservation: _Reservation, exc: Exception) -> None:
        did, gen, tid = reservation.did, reservation.gen, reservation.tid
        with self.db.transaction() as c:
            entered = c.execute(
                """UPDATE run_acquisitions SET state='pending_verify',last_reason='PENDING_VERIFY'
                WHERE active_task_lease_id=? AND state='acquiring' AND NOT cancel_requested""",
                (tid,),
            ).rowcount
            if not entered:
                return
            c.execute(
                """UPDATE device_leases SET pending_verify_since=? WHERE device_lease_id=?
                AND generation=? AND phase='acquiring' AND NOT release_requested""",
                (self.clock(), did, gen),
            )
        detail = redact(getattr(exc, "detail", "") or str(exc))[:512]
        self.db.event(
            "pending_verify",
            self.db.one(TASK, run),
            error=type(exc).__name__,
            detail=detail,
        )

    def _reserve_candidate(
        self,
        q: Json,
        spec: TaskSpec,
        choice: Candidate,
        state: _Round,
        *,
        later_warm: bool,
    ) -> _Reservation | Literal["skip", "cancelled", "limit"]:
        """Recheck the claim, admit the quote and bind both leases in one wallet transaction."""
        run, grant_id = q["run_id"], q["grant_id"]
        parent = q["parent_run_id"]
        offer, device, inspected = choice
        candidate = [offer.provider_id, offer.hardware, device]
        if candidate in json.loads(q["tried_json"]):
            return "skip"
        started = monotonic()
        tid = "t" + secrets.token_hex(10)
        with self._wallets.transaction(
            self.compute,
            spec.needs,
            offer,
            snapshot=state.wallet_revisions,
            fallback=q["tried_json"] != "[]" and offer.billing_unit != "NONE",
        ) as (c, quote):
            offer = planning.with_inventory_balance(quote, state.inspected_balances)
            now = self.clock()
            acquisition.expire(c, now)
            live = c.execute(acquisition.RUN, (run,)).fetchone()
            if (
                live["state"] != "acquiring"
                or live["claim_generation"] != q["claim_generation"]
                or live["active_task_lease_id"]
                or live["cancel_requested"]
                or not acquisition.safe_history(c, run)
            ):
                return "cancelled"
            q["acquire_by"] = live["acquire_by"]
            stop = now + spec.duration_s
            create_window = max(
                spec.create_timeout_s,
                getattr(self.compute[offer.provider_id], "create_timeout_s", 0),
            )
            deadline = min(stop, now + create_window)
            if q["acquire_by"] > q["started_at"]:
                deadline = min(deadline, q["acquire_by"])
            g = c.execute(GRANT, (grant_id,)).fetchone()
            if not policy(g).permits(offer.provider_id, offer.hardware) or (
                spec.auto_resume != "off" and not policy(g).allow_auto_resume
            ):
                raise OrchError("grant policy changed")
            if parent:
                retry_root(c, g, parent, run)
                if not recovery.ready(c, c.execute(TASK, (parent,)).fetchone(), now):
                    raise ConcurrencyLimit("predecessor cleanup pending")
            if g["status"] != "active" or (g["expires_at"] is not None and now >= g["expires_at"]):
                raise OrchError("inactive grant")
            unavailable = planning.unavailable_wallets(
                c,
                grant_id,
                now,
                state.warm_candidates,
                self.compute,
                explicit=q["reuse_device"],
                selected=offer,
            )
            if unavailable:
                raise next(iter(unavailable.values()))
            window = _Window(now, stop, deadline)
            slot: _Device | Literal["skip", "limit"]
            if device is not None:
                slot = self._reserve_warm(c, g, q, offer, device, inspected, window, state)
            else:
                slot = self._reserve_cold(c, g, q, offer, spec.duration_s, window, state, later_warm)
            if isinstance(slot, str):
                return slot
            attempt = self._reserve_task(c, q, slot, tid, now)
            acquisition.reserve(c, q, tid, candidate)
        did, gen = slot.did, slot.gen
        ids = {"run": run, "device": did, "generation": gen, "task": tid, "attempt": attempt}
        self.diag.emit("admit", duration_ms=round((monotonic() - started) * 1000), **ids)
        return _Reservation(
            slot.offer, did, gen, tid, slot.stop, slot.deadline, now, create_window, slot.rollback, ids
        )

    def _reserve_warm(
        self,
        c: sqlite3.Connection,
        g: sqlite3.Row,
        q: Json,
        offer: Offer,
        did: str,
        inspected: int | None,
        window: _Window,
        state: _Round,
    ) -> _Device | Literal["skip"]:
        grant_id, reuse_device, reclaim = q["grant_id"], q["reuse_device"], state.reclaim
        now, stop, deadline = window.now, window.stop, window.deadline
        can_extend_warm = policy(g).allow_extension and getattr(
            self.compute[offer.provider_id], "supports_extension", True
        )
        old = c.execute(
            WARM + " AND d.device_lease_id=?",
            (
                grant_id,
                now,
                now if reuse_device or did == reclaim or can_extend_warm else stop,
                did,
            ),
        ).fetchone()
        if not old or inspected is not None and inspected != old["generation"]:
            if reuse_device:
                raise StaleLease()
            return "skip"
        original = Offer(**json.loads(old["spec_actual_json"]))
        if offer.provider_id != old["provider_id"] or offer.hardware != original.hardware:
            return "skip"
        if (
            offer.billing_account_id != original.billing_account_id
            or offer.billing_unit != original.billing_unit
        ):
            raise StaleLease()
        target = old["stop_by"] if reuse_device or did == reclaim else stop
        delta = planning.warm_delta(g, old, target, can_extend_warm)
        if delta is None:
            return "skip"
        try:
            contracted = planning.warm_quote(offer, old, self.compute)
            extra = admit(c, g, contracted, delta, now=self.clock())
        except BudgetExceeded as exc:
            if isinstance(exc, BalanceBelowFloor) and q["tried_json"] != "[]":
                raise
            state.rejected = exc
            return "skip"
        gen, stop = old["generation"] + 1, old["stop_by"] + delta
        deadline = min(deadline, stop)
        c.execute(
            """UPDATE device_leases SET generation=?,handoff_until=keep_warm_until,keep_warm_until=NULL,
                  health_checked_at=NULL,health_json=NULL,stop_by=?,worst_case_cost=worst_case_cost+?,
                  phase='acquiring',pending_verify_since=NULL,create_by=?,spec_requested_json=?
                  WHERE device_lease_id=?""",
            (gen, stop, extra, deadline, json.dumps(asdict(contracted)), did),
        )
        if delta > 0:
            c.execute(
                """INSERT INTO events(ts,grant_id,device_lease_id,generation,event_type,payload_json)
                VALUES(?,?,?,?,'lease_extended',?)""",
                (
                    now,
                    grant_id,
                    did,
                    gen,
                    json.dumps({"reason": "warm_handoff", "seconds": delta, "stop_by": stop}),
                ),
            )
        return _Device(did, gen, stop, deadline, contracted, old)

    def _reserve_cold(
        self,
        c: sqlite3.Connection,
        g: sqlite3.Row,
        q: Json,
        offer: Offer,
        duration: float,
        window: _Window,
        state: _Round,
        later_warm: bool,
    ) -> _Device | Literal["skip", "limit"]:
        now, stop, deadline = window.now, window.stop, window.deadline
        grant_id = q["grant_id"]
        try:
            worst = admit(c, g, offer, duration, now=self.clock())
            self._check_new(c, g, stop)
        except ConcurrencyLimit as exc:
            if later_warm:
                state.rejected = exc
                return "skip"
            if q["acquire_by"] == q["started_at"] and not state.busy:
                raise
            state.busy = True
            state.rejected = exc
            return "limit"
        except BudgetExceeded as exc:
            if isinstance(exc, BalanceBelowFloor) and q["tried_json"] != "[]":
                raise
            state.rejected = exc
            return "skip"
        if (
            getattr(self.compute[offer.provider_id], "exclusive_slot", False)
            and c.execute(
                "SELECT 1 FROM device_leases WHERE provider_id=? AND NOT device_released",
                (offer.provider_id,),
            ).fetchone()
        ):
            if later_warm:
                return "skip"
            if q["acquire_by"] == q["started_at"] and not state.busy:
                raise CapacityBusy("local slot occupied")
            state.busy = True
            return "skip"
        did, gen = "d" + secrets.token_hex(10), 1
        c.execute(
            """INSERT INTO device_leases(device_lease_id,grant_id,provider_id,
            ownership,reusable,generation,phase,spec_requested_json,billing_unit,rate_per_hour,
            worst_case_cost,balance_before,create_by,stop_by,created_at,ensure_started)
            VALUES(?,?,?,?,?,1,'acquiring',?,?,?,?,?,?,?,?,0)""",
            (
                did,
                grant_id,
                offer.provider_id,
                offer.ownership,
                offer.reusable,
                json.dumps(asdict(offer)),
                offer.billing_unit,
                offer.rate_per_hour,
                worst,
                offer.account_balance,
                deadline,
                stop,
                now,
            ),
        )
        return _Device(did, gen, stop, deadline, offer)

    @staticmethod
    def _reserve_task(c: sqlite3.Connection, q: Json, slot: _Device, tid: str, now: float) -> int:
        run, grant_id = q["run_id"], q["grant_id"]
        raw, parent = q["spec_json"], q["parent_run_id"]
        did, gen = slot.did, slot.gen
        attempt = c.execute(
            "SELECT coalesce(max(attempt_no),0)+1 FROM task_leases WHERE run_id=?", (run,)
        ).fetchone()[0]
        c.execute(
            """INSERT INTO task_leases(task_lease_id,run_id,parent_run_id,root_run_id,attempt_no,grant_id,
            request_key,request_hash,device_lease_id,generation,phase,spec_json,token_hash,created_at,ensure_started)
            VALUES(?,?,?,?,?,?,?,?,?,?,'acquiring',?,?,?,0)""",
            (
                tid,
                run,
                parent,
                q["root_run_id"],
                attempt,
                grant_id,
                q["request_key"],
                q["request_hash"],
                did,
                gen,
                raw,
                None,
                now,
            ),
        )
        return int(attempt)

    def _handle_bind_failure(self, q: Json, reservation: _Reservation, exc: Exception) -> bool:
        """Return True when a retry or concurrent release has taken over the failed bind."""
        run = q["run_id"]
        did, gen, tid = reservation.did, reservation.gen, reservation.tid
        old = reservation.warm_rollback
        retry_bind = (q["round_no"] > 1 or q["acquire_by"] > q["started_at"]) and acquisition.transient(
            exc
        )
        if gen >= 2 and old is not None:
            old_warm_until = old["keep_warm_until"]
            now_fail = self.clock()
            release_idle = old_warm_until is None or old_warm_until <= now_fail
            restored_warm = None if release_idle else min(old_warm_until, old["stop_by"])
            with self.db.transaction() as c:
                # An earlier aborted generation still needs its handoff fence for reuse.
                rolled = c.execute(
                    """UPDATE device_leases SET generation=?,phase='active',
                    create_by=?,stop_by=?,worst_case_cost=?,keep_warm_until=?,handoff_until=?,
                    spec_requested_json=?
                    WHERE device_lease_id=? AND generation=?
                    AND phase='acquiring' AND NOT release_requested""",
                    (
                        gen - 1,
                        old["create_by"],
                        old["stop_by"],
                        old["worst_case_cost"],
                        restored_warm,
                        old["handoff_until"],
                        old["spec_requested_json"],
                        did,
                        gen,
                    ),
                ).rowcount
                if rolled:
                    c.execute(
                        """DELETE FROM events WHERE event_type='lease_extended'
                        AND device_lease_id=? AND generation=?
                        AND json_extract(payload_json,'$.reason')='warm_handoff'""",
                        (did, gen),
                    )
                    if retry_bind:
                        next_at = acquisition.next_attempt(q, now_fail, self.uniform)
                        c.execute(
                            """UPDATE run_acquisitions SET state='waiting_capacity',
                            active_task_lease_id=NULL,last_reason='CONTROL_UNAVAILABLE',
                            next_attempt_at=? WHERE run_id=? AND active_task_lease_id=?
                            AND NOT cancel_requested""",
                            (next_at, run, tid),
                        )
                        acquisition.expire(c, now_fail)
                    else:
                        c.execute(
                            """UPDATE run_acquisitions SET state='ended',
                            active_task_lease_id=NULL,last_reason='BIND_FAILED',
                            next_attempt_at=NULL WHERE run_id=? AND active_task_lease_id=?
                            AND NOT cancel_requested""",
                            (run, tid),
                        )
                    c.execute(
                        """UPDATE task_leases SET device_lease_id=NULL,generation=NULL,
                        phase='ended',task_result='failed',reason_code='BIND_FAILED',
                        token_revoked=1,ended_at=?,log_gap=1
                        WHERE task_lease_id=? AND ensure_started=0 AND phase!='ended'""",
                        (now_fail, tid),
                    )
            if rolled and release_idle:
                self.release(did, "DEADLINE", gen - 1)
            return not rolled or retry_bind
        self.release(did, "BIND_FAILED", gen, busy=retry_bind)
        return retry_bind

    def _auto_parent(
        self, c: sqlite3.Connection, run: str
    ) -> tuple[sqlite3.Row, sqlite3.Row, sqlite3.Row] | None:
        q = c.execute(acquisition.RUN, (run,)).fetchone()
        if not q or q["state"] != "ended" or q["cancel_requested"] or q["auto_resumed_to"]:
            return None
        t = c.execute(TASK, (run,)).fetchone()
        if not t or recovery_pending(t) or t["task_lease_id"] != q["active_task_lease_id"]:
            return None
        grant = c.execute(GRANT, (t["grant_id"],)).fetchone()
        if (
            grant["status"] != "active"
            or (grant["expires_at"] is not None and grant["expires_at"] <= self.clock())
            or not policy(grant).allow_auto_resume
            or not recovery.eligible(c, t, grant["max_retries_per_run"])
            or c.execute("SELECT 1 FROM run_acquisitions WHERE parent_run_id=?", (run,)).fetchone()
        ):
            return None
        retry_root(c, grant, run)
        if not recovery.ready(c, t, self.clock()):
            raise ConcurrencyLimit("predecessor cleanup pending")
        return q, t, grant

    def evaluate_auto_resume(self, run: str, *, dispatch: bool = True) -> Json | None:
        """Return the linked child, a dry-run eligibility marker, or no retry."""
        try:
            with closing(self.db.connect()) as c:
                c.execute("BEGIN")
                decision = self._auto_parent(c, run)
                if not decision:
                    linked = c.execute(
                        "SELECT auto_resumed_to FROM run_acquisitions WHERE run_id=?", (run,)
                    ).fetchone()
                    return self.status(linked[0]) if linked and linked[0] else None
                q, t, _ = decision
                if not dispatch:
                    return {"eligible": True}
                spec = TaskSpec.parse(json.loads(t["spec_json"]))
                if t["latest_ckpt_ref"] and (not spec.resume_from or recovery.progressed(c, t)):
                    spec = replace(spec, resume_from=t["latest_ckpt_ref"])
            result = self.submit(
                t["grant_id"], spec, f"auto-resume:{run}", q["reuse_device"], parent=run, _automatic=True
            )
            return {"deferred": True} if result["reason"] == "ADMISSION_DEFERRED" else result
        except (OrchError, ValueError, KeyError, OSError, HTTPException) as exc:
            # A committed child survives an ambiguous reply or a failed admission.
            rows = self.db.rows("SELECT auto_resumed_to FROM run_acquisitions WHERE run_id=?", run)
            if rows and rows[0]["auto_resumed_to"]:
                return self.status(rows[0]["auto_resumed_to"])
            if isinstance(exc, (ConcurrencyLimit, CapacityUnavailable)) or acquisition.transient(exc):
                return {"deferred": True}
            self.db.event("auto_resume_blocked", {"run_id": run}, reason=type(exc).__name__)
            return None

    def _link_auto(self, c: sqlite3.Connection, parent: str, run: str) -> None:
        # Claim the child and move any workflow binding in the same transaction,
        # before its first paid reservation. A crash leaves a dispatchable Run.
        changed = c.execute(
            """UPDATE run_acquisitions SET auto_resumed_to=? WHERE run_id=? AND state='ended'
            AND NOT cancel_requested AND auto_resumed_to IS NULL RETURNING active_task_lease_id""",
            (run, parent),
        ).fetchone()
        if not changed:
            raise StaleLease()
        c.execute("UPDATE run_acquisitions SET replayed=1 WHERE run_id=?", (run,))
        if (
            c.execute("SELECT 1 FROM workflow_nodes WHERE active_run_id=?", (parent,)).fetchone()
            and not c.execute(
                """UPDATE workflow_nodes SET active_run_id=?,active_task_lease_id=NULL,updated_at=?
                WHERE active_run_id=? AND status='running' AND (active_task_lease_id=? OR active_task_lease_id IS NULL)""",
                (run, self.clock(), parent, changed[0]),
            ).rowcount
        ):
            raise StaleLease()

    def resume(
        self,
        run: str,
        *,
        request_key: str | None = None,
        reuse_device: str | None = None,
        reuse_policy: str | None = None,
        **changes: object,
    ) -> Json:
        t = self.db.one(TASK, run)
        data = json.loads(t["spec_json"])
        data.update(resume_from=t["latest_ckpt_ref"])
        if changes.get("code_root"):
            data.update(code=None, code_refs=None)
        elif changes.get("code"):
            data.update(code_root=None, code_refs=None)
        data.update(changes)
        if not data["resume_from"]:
            raise OrchError("missing checkpoint")
        return self.submit(
            t["grant_id"],
            TaskSpec.parse(data),
            request_key,
            reuse_device,
            parent=run,
            reuse_policy=reuse_policy,
        )

    def _extend_acquisition(self, run: str, delta: float, key: str | None) -> None:
        with self.db.transaction() as c:
            now = self.clock()
            acquisition.expire(c, now)
            q = c.execute(acquisition.RUN, (run,)).fetchone()
            if not q:
                raise StaleLease()
            if key is not None:
                prior = c.execute(
                    "SELECT seconds FROM acquisition_extensions WHERE run_id=? AND request_key=?",
                    (run, key),
                ).fetchone()
                if prior:
                    if prior[0] != delta:
                        raise IdempotencyConflict("extension key conflict")
                    return
            g = c.execute(GRANT, (q["grant_id"],)).fetchone()
            by = max(q["acquire_by"], now) + delta
            if (
                q["state"] not in ("waiting_capacity", "acquiring")
                or q["cancel_requested"]
                or (q["acquire_by"] > q["started_at"] and now >= q["acquire_by"])
            ):
                # Commit expiry before reporting that this run can no longer be extended.
                stale = True
            else:
                stale = False
                if g["status"] != "active" or not policy(g).allow_extension:
                    raise OrchError("grant forbids extension")
                duration = json.loads(q["spec_json"])["duration_s"]
                if not math.isfinite(by) or (
                    g["expires_at"] is not None and by + duration > g["expires_at"]
                ):
                    raise OrchError("grant expires before stop_by")
                if key is not None:
                    c.execute("INSERT INTO acquisition_extensions VALUES(?,?,?)", (run, key, delta))
                c.execute("UPDATE run_acquisitions SET acquire_by=? WHERE run_id=?", (by, run))
                c.execute(
                    "INSERT INTO events(ts,grant_id,run_id,event_type,payload_json) VALUES(?,?,?,'acquire_extended',?)",
                    (now, q["grant_id"], run, json.dumps({"acquire_by": by, "seconds": delta})),
                )
        if stale:
            raise StaleLease()

    def _extension_offer(self, lease: Json) -> Offer:
        # Some adapters return their own hardware description on activation.
        # The reservation retains the committed rate and contributing targets.
        requested = planning.reserved_offer(
            lease["spec_requested_json"], self.compute, lease["spec_actual_json"]
        )
        current = replace(
            Offer(**json.loads(lease["spec_actual_json"])),
            rate_per_hour=lease["rate_per_hour"],
            billing_account_id=requested.billing_account_id,
            balance_refreshable=requested.balance_refreshable,
            wallet_opening_balance=requested.wallet_opening_balance,
            wallet_live_providers=requested.wallet_live_providers,
        )
        provider = self.compute.get(current.provider_id)
        if provider is None:
            raise planning.WalletUnavailable("wallet provider unavailable")
        if not getattr(provider, "supports_extension", True):
            raise OrchError("the provider cannot extend the assigned wall time")
        return current

    @staticmethod
    def _extension_request(raw: str, quote: Offer) -> str:
        # Only update the wallet evidence. Keep the original hardware and rate.
        if quote.billing_unit == "NONE":
            return raw
        requested = json.loads(raw)
        requested.update(
            balance_refreshable=quote.balance_refreshable,
            wallet_opening_balance=quote.wallet_opening_balance,
            wallet_live_providers=quote.wallet_live_providers,
        )
        return json.dumps(requested)

    @staticmethod
    def _extension_step(
        c: sqlite3.Connection,
        run: str,
        d: sqlite3.Row,
        g: sqlite3.Row,
        seconds: float,
        cap: tuple[float, float] | None,
    ) -> tuple[float, float]:
        step = float(seconds)
        used_auto = 0.0
        if cap is not None:
            expected_stop_by, cap_max_s = cap
            if d["stop_by"] != expected_stop_by:
                return 0.0, 0.0
            used_auto = sum(
                float(json.loads(r[0]).get("seconds", 0.0))
                for r in c.execute(
                    "SELECT payload_json FROM events WHERE event_type='auto_extended' AND run_id=?",
                    (run,),
                ).fetchall()
            )
            step = min(step, cap_max_s - used_auto)
            if g["expires_at"] is not None:
                step = min(step, g["expires_at"] - d["stop_by"])
            limits = policy(g)
            if limits.max_duration_s is not None:
                step = min(step, (d["created_at"] + limits.max_duration_s) - d["stop_by"])
        elif g["expires_at"] and d["stop_by"] + step > g["expires_at"]:
            raise StaleLease()
        return step, used_auto

    def extend(
        self,
        run: str,
        seconds: float | None = None,
        *,
        acquire_timeout_s: float | None = None,
        request_key: str | None = None,
        _auto_extend_cap: tuple[float, float] | None = None,
    ) -> None:
        if (seconds is None) == (acquire_timeout_s is None):
            raise OrchError("specify exactly one of seconds or acquire_timeout_s")
        if acquire_timeout_s is not None:
            if type(acquire_timeout_s) not in (float, int) or not 0 < acquire_timeout_s < math.inf:
                raise OrchError("invalid acquisition extension")
            self._extend_acquisition(run, acquire_timeout_s, request_key)
            return
        if request_key is not None:
            raise OrchError("extension keys require acquire_timeout_s")
        assert seconds is not None
        self._extend_device(run, seconds, _auto_extend_cap)

    def _extend_device(self, run: str, seconds: float, cap: tuple[float, float] | None) -> None:
        if self._unbound(run):
            raise StaleLease()
        t = self.db.one(TASK, run)
        lease = self.db.one(DEV, t["device_lease_id"])
        if not lease["spec_actual_json"]:
            raise StaleLease()
        grant = self.db.one(GRANT, t["grant_id"])
        if not policy(grant).allow_extension:
            raise OrchError("grant forbids extension")
        offer = self._extension_offer(lease)
        needs = TaskSpec.parse(json.loads(t["spec_json"])).needs
        allowed = set(json.loads(grant["allowed_compute_json"]))
        with self._wallets.transaction(self.compute, needs, offer, allowed_compute=allowed) as (
            c,
            quote,
        ):
            t = c.execute(TASK, (run,)).fetchone()
            # Another attempt could have switched wallets during the quote.
            if (
                not t
                or t["device_lease_id"] != lease["device_lease_id"]
                or t["generation"] != lease["generation"]
            ):
                raise StaleLease()
            d = c.execute(DEV, (t["device_lease_id"],)).fetchone()
            g = c.execute(GRANT, (d["grant_id"],)).fetchone()
            now_ext = self.clock()
            if (
                d["generation"] != t["generation"]
                or d["spec_requested_json"] != lease["spec_requested_json"]
                or d["stop_by"] <= now_ext
                or d["release_requested"]
                or t["phase"] != "running"
                or t["stop_requested"]
                or g["status"] != "active"
                or seconds <= 0
                or not math.isfinite(seconds)
            ):
                raise StaleLease()
            step, used_auto = self._extension_step(c, run, d, g, seconds, cap)
            if step <= 0:
                return
            policy(g).check_duration(d["stop_by"] + step - d["created_at"])
            extra = admit(c, g, quote, step, now=now_ext)
            requested = self._extension_request(d["spec_requested_json"], quote)
            new_stop = d["stop_by"] + step
            c.execute(
                "UPDATE device_leases SET stop_by=?,worst_case_cost=worst_case_cost+?,spec_requested_json=? "
                "WHERE device_lease_id=?",
                (new_stop, extra, requested, d["device_lease_id"]),
            )
            c.execute(
                "UPDATE task_leases SET deadline_changed=1 WHERE task_lease_id=?", (t["task_lease_id"],)
            )
            if cap is not None:
                c.execute(
                    """INSERT INTO events(ts,grant_id,run_id,device_lease_id,task_lease_id,generation,event_type,payload_json)
                    VALUES(?,?,?,?,?,?,'auto_extended',?)""",
                    (
                        now_ext,
                        d["grant_id"],
                        run,
                        d["device_lease_id"],
                        t["task_lease_id"],
                        d["generation"],
                        json.dumps(
                            {
                                "seconds": step,
                                "stop_by": new_stop,
                                "total_auto_extended_s": used_auto + step,
                            }
                        ),
                    ),
                )
        self._control(d["device_lease_id"], d["generation"])

    def set_handoff(self, did: str, window_s: float | None) -> float | None:
        if window_s is not None and window_s <= 0:
            raise OrchError("handoff window must be positive")
        with self.db.transaction() as c:
            d = c.execute(DEV, (did,)).fetchone()
            now = self.clock()
            if (
                not d
                or d["phase"] != "active"
                or not d["reusable"]
                or d["release_requested"]
                or d["stop_by"] <= now
            ):
                raise StaleLease()
            limits = policy(c.execute(GRANT, (d["grant_id"],)).fetchone())
            limits.check_window(window_s or 0)
            gen = d["generation"]
            t = c.execute(
                "SELECT * FROM task_leases WHERE device_lease_id=? AND generation=?", (did, gen)
            ).fetchone()
            idle = t["phase"] == "ended"
            if idle and (d["keep_warm_until"] or 0) <= now:
                raise StaleLease()
            until = (
                min(d["stop_by"], t["ended_at"] + limits.max_handoff_s, now + window_s)
                if idle and window_s
                else None
            )
            c.execute("UPDATE device_leases SET keep_warm_until=? WHERE device_lease_id=?", (until, did))
            # A dynamic decision overrides the submission-time window, including cancellation.
            spec = json.loads(t["spec_json"])
            spec["keep_warm_s"] = 0 if idle else window_s or 0
            c.execute(
                "UPDATE task_leases SET spec_json=? WHERE task_lease_id=?",
                (json.dumps(spec), t["task_lease_id"]),
            )
        if idle and until is None:
            self.release(did, "HANDOFF_CANCELLED", gen)
        return until

    def _check_deadline_warning(self, d: Json, now: float, *, auto_extend: bool = False) -> None:
        did, gen = d["device_lease_id"], d["generation"]
        t = self.db.one("SELECT * FROM task_leases WHERE device_lease_id=? AND generation=?", did, gen)
        if not t or t["phase"] != "running" or t["stop_requested"]:
            return
        spec = TaskSpec.parse(json.loads(t["spec_json"]))
        remaining = d["stop_by"] - now
        lead = min(600.0, 0.15 * spec.duration_s) if spec.duration_s >= 120 else 0.0
        g = self.db.one(GRANT, d["grant_id"])
        can_ext = bool(
            g["status"] == "active"
            and policy(g).allow_extension
            and getattr(self.compute.get(d["provider_id"]), "supports_extension", True)
        )
        if (
            lead > 0
            and remaining <= lead
            and not self.db.rows(
                """SELECT 1 FROM events WHERE event_type='deadline_approaching'
            AND device_lease_id=? AND generation=? AND json_extract(payload_json,'$.stop_by')=?""",
                did,
                gen,
                d["stop_by"],
            )
        ):
            self.db.event(
                "deadline_approaching",
                t,
                remaining_s=round(remaining, 1),
                stop_by=d["stop_by"],
                can_extend=can_ext,
            )
        if (
            auto_extend
            and can_ext
            and spec.auto_extend_s > 0
            and spec.auto_extend_max_s > 0
            and remaining <= spec.auto_extend_lead_s
            and t["last_heartbeat_at"] is not None
        ):
            timeout = spec.heartbeat_timeout_s or self.heartbeat_timeout_s
            if now - t["last_heartbeat_at"] >= min(timeout, 120.0):
                return
            try:
                self.extend(
                    t["run_id"],
                    spec.auto_extend_s,
                    _auto_extend_cap=(d["stop_by"], spec.auto_extend_max_s),
                )
            except (OrchError, OSError, HTTPException, subprocess.SubprocessError) as exc:
                used = self.db.one(
                    """SELECT total(json_extract(payload_json,'$.seconds')) AS seconds FROM events
                    WHERE event_type='auto_extended' AND run_id=?""",
                    t["run_id"],
                )["seconds"]
                self.db.event(
                    "auto_extend_failed",
                    t,
                    reason=exc.code if isinstance(exc, OrchError) else type(exc).__name__,
                    remaining_allowance_s=max(0.0, spec.auto_extend_max_s - used),
                    remaining_s=max(0.0, remaining),
                    stop_by=d["stop_by"],
                )
