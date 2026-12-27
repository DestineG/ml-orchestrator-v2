"""Reconcile provider inventories, storage evidence and fenced lease state."""

import json
import math
import sqlite3
import subprocess
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from time import monotonic
from urllib.parse import urlsplit

from . import acquisition, recovery
from ._master_context import MasterContext, SyncFn
from .adapters.compute_autodl import AutoDLAdapter
from .agent.node_agent import redact
from .diagnostics import scoped
from .observations import classify, probe_delay, prune_checkpoints, recover_deadlines
from .planning import policy
from .protocols import join_uri
from .staging import artifact_name
from .teardown import DEV, GRANT, ProbeExpired, bounded_probe, retirement
from .types import (
    MAX_RECEIPT_GRACE_S,
    STRICT_DEADLINE_SQL,
    InspectResult,
    Json,
    OrchError,
    TaskSpec,
    is_strict_deadline,
)


class ReconcilerMixin(MasterContext):
    def activate(self, did: str, gen: int, backend: str, offer: Json, *, ack: bool = True) -> bool:
        with self.db.transaction() as c:
            d = c.execute(DEV, (did,)).fetchone()
            if d["generation"] != gen:
                return False
            if d["backend_ref"] not in (None, backend) and isinstance(
                self.compute.get(d["provider_id"]), AutoDLAdapter
            ):
                # A delayed ACK cannot replace a UUID established by recovery.
                return False
            cancelled = c.execute(
                """SELECT 1 FROM task_leases t JOIN run_acquisitions q USING(run_id)
                WHERE t.device_lease_id=? AND t.generation=? AND q.cancel_requested""",
                (did, gen),
            ).fetchone()
            now = self.clock()
            if d["cleanup_pending"]:
                return False
            if d["device_released"]:
                if not ack:
                    return False
                # An ACK alone cannot distinguish an old reply from a late VM.
                # Reserve exposure durably before attempting the fresh probe.
                c.execute(
                    """UPDATE device_leases SET device_released=0,cleanup_pending=1,
                    phase='releasing',backend_ref=? WHERE device_lease_id=?""",
                    (backend, did),
                )
                late = True
            else:
                if cancelled and not d["release_requested"]:
                    self._release_intent(c, d, "STOP")
                late = d["release_requested"] or cancelled or now >= d["stop_by"]
                c.execute(
                    """UPDATE device_leases SET creation_state='OBSERVED',backend_ref=?,spec_actual_json=?,last_seen_at=max(coalesce(last_seen_at,0),?),
                    phase=CASE WHEN release_requested THEN phase ELSE 'active' END WHERE device_lease_id=?""",
                    (backend, json.dumps(offer), now, did),
                )
                if not late:
                    c.execute(
                        """UPDATE task_leases SET phase='running',started_at=? WHERE device_lease_id=?
                              AND generation=? AND phase='acquiring'""",
                        (now, did, gen),
                    )
                    if hw := offer.get("hardware"):
                        acquisition.record_capacity_success(
                            c,
                            d["provider_id"],
                            offer.get("billing_account_id") or "default",
                            str(hw),
                            now,
                        )
        if d["device_released"]:
            try:
                _, frozen = self._inventory(d["provider_id"], did, timeout=20)
            except Exception as exc:  # noqa: BLE001 - reconcile retries the durable probe
                self.db.event("inventory_error", dict(d), error=type(exc).__name__)
            else:
                self._release_frozen(frozen)
        elif d["release_requested"] or cancelled:
            self.release(did, d["release_reason"] or "STOP", gen)
        elif late:
            self.release(did, "DEADLINE", gen, deadline_at=now)
        return not late

    def finish(self, d: Json, state: str, now: float, *, heartbeat_cutoff: float | None = None) -> None:
        did, gen = d["device_lease_id"], d["generation"]
        health = None
        while True:
            with self.db.transaction() as c:
                t = c.execute(
                    "SELECT * FROM task_leases WHERE device_lease_id=? AND generation=?",
                    (did, gen),
                ).fetchone()
                d = dict(c.execute(DEV, (did,)).fetchone())
                if t["phase"] == "ended" or d["generation"] != gen or d["device_released"]:
                    return
                if (
                    heartbeat_cutoff is not None
                    and t["last_heartbeat_at"] is not None
                    and t["last_heartbeat_at"] > heartbeat_cutoff
                ):
                    return
                outputs = {
                    (json.loads(a["meta_json"] or "{}").get("name") or artifact_name(a["uri"])): a[
                        "artifact_ref"
                    ]
                    for a in c.execute(
                        "SELECT * FROM artifacts WHERE producer_task_lease_id=? AND kind='output'",
                        (t["task_lease_id"],),
                    )
                }
                result, reason = classify(t, state, outputs)
                grant = c.execute(GRANT, (d["grant_id"],)).fetchone()
                spec_data = json.loads(t["spec_json"])
                save_img_name = spec_data.get("save_image_name")
                until = min(
                    d["stop_by"],
                    grant["expires_at"] or math.inf,
                    d["keep_warm_until"] or now + spec_data["keep_warm_s"],
                )
                current = max(now, self.clock())
                eligible = (
                    result != "lost"
                    and state == "finished"
                    and not save_img_name
                    and d["reusable"]
                    and not d["release_requested"]
                    and grant["status"] == "active"
                    and policy(grant).allow_reuse
                    and until > current
                )
                if eligible and health is None:
                    c.execute(
                        "UPDATE task_leases SET phase='finalizing' WHERE task_lease_id=?",
                        (t["task_lease_id"],),
                    )
                else:
                    retire_reason = retirement(health) if health and not health.healthy else None
                    if health:
                        self._record_health(c, did, health)
                    if retire_reason == "DEVICE_UNHEALTHY" and reason == "EXIT_NONZERO":
                        reason = retire_reason
                    c.execute(
                        """UPDATE task_leases SET phase='ended',task_result=?,reason_code=?,token_revoked=1,
                        ended_at=?,log_gap=(receipt_ref IS NULL OR log_gap),outputs_json=? WHERE task_lease_id=?""",
                        (result, reason, now, json.dumps(outputs), t["task_lease_id"]),
                    )
                    recovery.record(c, t, d, result, reason, current, retirement=retire_reason)
                    if eligible and health and health.healthy:
                        c.execute(
                            "UPDATE device_leases SET phase='active',keep_warm_until=? WHERE device_lease_id=?",
                            (until, did),
                        )
                        acquisition.wake_waiting(c, d["grant_id"], current)
                        return
                    release_reason = retire_reason or reason or "COMPLETE"
                    if (
                        save_img_name
                        and result == "succeeded"
                        and callable(getattr(self.compute.get(d["provider_id"]), "save_image", None))
                    ):
                        # Publish the disk protection and release intent together.
                        c.execute(
                            """UPDATE device_leases SET save_image_pending=1,save_image_name=?
                            WHERE device_lease_id=? AND generation=?""",
                            (save_img_name, did, gen),
                        )
                    self._release_intent(c, c.execute(DEV, (did,)).fetchone(), release_reason)
                    break
            health = self._health(d, deep=result == "failed")
        self.release(did, release_reason, gen)

    def _control(self, did: str, gen: int) -> None:
        rows = self.db.rows(
            """SELECT t.task_lease_id,t.run_id,t.grant_id,t.device_lease_id,t.generation,
            t.stop_requested,t.deadline_changed,d.provider_id,d.stop_by
            FROM task_leases t JOIN device_leases d USING(device_lease_id,generation)
            WHERE device_lease_id=? AND generation=? AND NOT d.release_requested
            AND t.phase!='ended' AND (t.stop_requested OR t.deadline_changed)""",
            did,
            gen,
        )
        if not rows:
            return
        row = rows[0]
        payload = {
            "fence": f"{did}:{gen}:{row['task_lease_id']}",
            "stop": bool(row["stop_requested"]),
            "stop_by": row["stop_by"],
        }
        try:
            self.compute[row["provider_id"]].send_control(did, gen, payload)
        except (OSError, HTTPException, subprocess.SubprocessError, OrchError) as exc:
            self.db.event("control_pending", row, error=type(exc).__name__)
            return
        if row["deadline_changed"]:
            # Delivery was outside SQLite. A concurrent extension or handoff
            # must retain its own pending notification.
            with self.db.transaction() as c:
                c.execute(
                    """UPDATE task_leases SET deadline_changed=0 WHERE task_lease_id=?
                    AND device_lease_id=? AND generation=? AND deadline_changed AND EXISTS (
                        SELECT 1 FROM device_leases d WHERE d.device_lease_id=task_leases.device_lease_id
                        AND d.generation=task_leases.generation AND d.stop_by=? AND NOT d.release_requested)""",
                    (row["task_lease_id"], did, gen, row["stop_by"]),
                )

    @scoped
    def refresh(self, d: Json, now: float) -> None:
        did, gen = d["device_lease_id"], d["generation"]
        t = self.db.one("SELECT * FROM task_leases WHERE device_lease_id=? AND generation=?", did, gen)
        if t["phase"] != "running":
            return
        expiries = json.loads(t["token_expiries_json"] or "{}")
        periodic = now - (t["refreshed_at"] or t["created_at"]) >= self.drive_refresh_interval_s
        if not periodic and not expiries:
            return
        # HTTP grants have a deadline of their own. A delivered stop_by update
        # cannot acknowledge credentials that still expire at the previous one.
        spec = TaskSpec.parse(json.loads(t["spec_json"]))
        until = d["stop_by"] + min(spec.receipt_grace_s, MAX_RECEIPT_GRACE_S)
        if not periodic and all(
            expiry >= until
            if getattr(self.storages.get(key), "driver", None) == "http"
            else now < expiry - self.drive_refresh_lead_s
            for key, expiry in expiries.items()
        ):
            return
        grant = self.db.one(GRANT, d["grant_id"])
        files = self.files(grant, spec)
        (target_id, target, base), *locations = self.storage.bindings(
            grant["managed_output_prefix"], files
        )
        groups = {k: (s, uri) for k, s, uri in locations}
        groups[target_id] = (target, base)
        tid = t["task_lease_id"]

        def renew(key: str) -> tuple[str, float] | None:
            service, uri = groups[key]
            old = expiries.get(key, 0)
            refresh = getattr(service, "refresh_token", None)
            if service.driver == "gdrive":
                if not periodic and now < old - self.drive_refresh_lead_s:
                    return None
                if not refresh:
                    return None
                remote = urlsplit(uri).netloc
                credentials = getattr(service, "refresh_credentials", None)
                if credentials:
                    token, expiry = credentials(remote)
                else:
                    token = refresh(remote)
                    get_expiry = getattr(service, "expiry", None)
                    expiry = (
                        get_expiry(remote) if get_expiry else getattr(service, "token_expires_at", 0.0)
                    )
                if expiry <= max(old, now):
                    return None
            elif service.driver == "http" and old and until > old:
                reads = [
                    i | {"uri": u} for i, (k, _, u) in zip(files, locations, strict=True) if k == key
                ]
                namespace = join_uri(base, tid) if service == target else None
                plan = service.bind(
                    tid, reads, namespace, until, self.compute[d["provider_id"]].capabilities
                )
                token, expiry = plan["access_token"], until
            elif refresh and periodic:
                token, expiry = refresh(), 0
            else:
                return None
            message: Json = {"storage_id": key, "access_token": token}
            if expiry:
                message["expires_at"] = expiry
            # OAuth can block past cancellation, expiry or a generation change.
            if not self.db.rows(
                """SELECT 1 FROM device_leases WHERE device_lease_id=? AND generation=?
                AND phase='active' AND NOT release_requested AND stop_by>?""",
                did,
                gen,
                self.clock(),
            ):
                return None
            self.compute[d["provider_id"]].send_control(did, gen, message)
            return key, expiry

        def isolated(key: str) -> tuple[str, float] | None:
            try:
                return renew(key)
            except Exception as exc:  # noqa: BLE001 - isolate failures by binding
                self.db.event("refresh_error", d, error=type(exc).__name__)
                return None

        if len(groups) > 1:
            with ThreadPoolExecutor(max_workers=min(16, len(groups))) as pool:
                results = list(pool.map(isolated, groups))
        else:
            results = [isolated(target_id)]
        if any(results):
            for result in results:
                if result and result[1]:
                    expiries[result[0]] = result[1]
            with self.db.transaction() as c:
                # A slower concurrent refresh must never move the stored expiry backwards.
                prior = c.execute(
                    "SELECT token_expiries_json FROM task_leases WHERE task_lease_id=?", (tid,)
                ).fetchone()
                for key, previous in json.loads(prior[0] or "{}").items():
                    expiries[key] = max(previous, expiries.get(key, 0))
                c.execute(
                    """UPDATE task_leases SET refreshed_at=?,token_expiries_json=? WHERE task_lease_id=?
                    AND phase='running' AND EXISTS(SELECT 1 FROM device_leases WHERE device_lease_id=?
                    AND generation=? AND NOT release_requested AND stop_by>?)""",
                    (now, json.dumps(expiries), tid, did, gen, self.clock()),
                )

    @scoped
    def reconcile(self, now: float | None = None, *, dispatch_due: bool = False) -> None:
        initial_deadline = None
        if now is None:
            initial_deadline = self.db.one(
                f"""SELECT min(min(stop_by,coalesce(keep_warm_until,stop_by))) AS due
                FROM device_leases WHERE NOT release_requested AND NOT device_released
                AND {STRICT_DEADLINE_SQL}""",
            )["due"]
        if initial_deadline is None:
            self._reconcile(now, dispatch_due, sync_fn=self._sync_fn)
        else:
            with self._maintenance(initial_deadline=initial_deadline):
                self._reconcile(now, dispatch_due, sync_fn=self._sync_fn)

    def _create_deadline(self, d: sqlite3.Row | Json) -> float:
        deadline = float(d["create_by"] + d["visibility_grace_s"])
        timeout = getattr(self.compute.get(d["provider_id"]), "pending_verify_timeout_s", None)
        if (
            d["generation"] == 1
            and d["creation_state"] == "UNKNOWN"
            and timeout is not None
            and d["pending_verify_since"] is not None
        ):
            deadline = min(deadline, d["pending_verify_since"] + timeout)
        return deadline

    def _expire_unknown(self, did: str, gen: int, now: float, *, terminated: bool = False) -> None:
        # Never infer absence from an inconclusive inventory. Fence the
        # original generation before cleanup, with no speculative successor.
        with self.db.transaction() as c:
            d = c.execute(DEV, (did,)).fetchone()
            if d["generation"] != gen or d["release_requested"] or d["device_released"]:
                return
            t = c.execute(
                "SELECT * FROM task_leases WHERE device_lease_id=? AND generation=?", (did, gen)
            ).fetchone()
            if not t or t["receipt_ref"] or t["phase"] == "ended":
                return
            spec = json.loads(t["spec_json"])
            timeout = spec.get("heartbeat_timeout_s") or self.heartbeat_timeout_s
            if terminated or t["verify_until"] is not None:
                # A scheduler can confirm completion after provisionally reporting
                # queued. Bound receipt recovery even when no heartbeat was ever due.
                until = t["verify_until"]
                if until is None:
                    grace = min(spec.get("receipt_grace_s", 15), MAX_RECEIPT_GRACE_S, timeout)
                    until = min(d["stop_by"], now + grace)
                    if t["phase"] == "running":
                        last = t["last_heartbeat_at"] or t["started_at"] or t["created_at"]
                        until = min(until, last + timeout)
                    c.execute(
                        """UPDATE task_leases SET verify_until=?,
                        phase=CASE WHEN phase='queued' THEN 'finalizing' ELSE phase END
                        WHERE task_lease_id=?""",
                        (until, t["task_lease_id"]),
                    )
                if now < until:
                    return
                reason = "AGENT_LOST"
            elif d["phase"] == "acquiring":
                # A warm generation already has its provider handle. A fresh
                # fenced heartbeat proves execution even if the ACK was lost.
                if (
                    gen >= 2
                    and d["backend_ref"]
                    and t["phase"] == "acquiring"
                    and t["last_heartbeat_at"] is not None
                    and now - t["last_heartbeat_at"] < timeout
                    and t["remote_ts"] is not None
                    and abs(now - t["remote_ts"]) < timeout
                    and not t["stop_requested"]
                    and not t["token_revoked"]
                    and now < d["stop_by"]
                ):
                    c.execute(
                        "UPDATE device_leases SET phase='active',last_seen_at=? WHERE device_lease_id=?",
                        (now, did),
                    )
                    c.execute(
                        "UPDATE task_leases SET phase='running',started_at=? WHERE task_lease_id=?",
                        (t["last_heartbeat_at"], t["task_lease_id"]),
                    )
                    return
                if now < self._create_deadline(d):
                    return
                reason = "CREATE_EXPIRED"
            elif t["phase"] == "running":
                if now - (t["last_heartbeat_at"] or t["started_at"] or t["created_at"]) < timeout:
                    return
                reason = "AGENT_LOST"
            else:
                return
            self._release_intent(c, d, reason)
        self.release(did, reason, gen)

    def _inventory(
        self, provider_id: str, did: str | None = None, *, timeout: float = 20
    ) -> tuple[dict[str, InspectResult], set[tuple[str, int]]]:
        # Snapshot the last committed release BEFORE I/O. Equal wall clocks
        # cannot hide late devices or turn delayed observations into fresh ones.
        provider = self.compute[provider_id]
        rev = self.db.one("SELECT coalesce(max(release_rev),0) AS rev FROM device_leases")["rev"]
        rows = bounded_probe(lambda: provider.inspect(did), timeout)
        inventory = {item.device_lease_id: item for item in rows if did in (None, item.device_lease_id)}
        affected: set[tuple[str, int]] = set()
        with self.db.transaction() as c:
            for item in inventory.values():
                if (
                    item.state != "unknown"
                    and c.execute(
                        """SELECT 1 FROM device_leases WHERE device_lease_id=?
                    AND provider_id=? AND (device_released OR cleanup_pending)
                    AND generation=coalesce(?,generation)""",
                        (item.device_lease_id, provider_id, item.generation),
                    ).fetchone()
                ):
                    affected.update(
                        acquisition.freeze_late(
                            c, item.device_lease_id, item.backend_ref, self.clock(), observed_rev=rev
                        )
                    )
            # An empty fresh result resolves a delayed ACK as an old reply.
            # Unknown/mismatched rows are inconclusive and keep their reservation.
            c.execute(
                """UPDATE device_leases SET cleanup_pending=0,device_released=1,phase='released'
                WHERE cleanup_pending AND released_at IS NOT NULL AND provider_id=? AND release_rev<=?
                AND (? IS NULL OR device_lease_id=?)
                AND device_lease_id NOT IN (SELECT value FROM json_each(?))""",
                (provider_id, rev, did, did, json.dumps(list(inventory))),
            )
            c.executemany(
                """UPDATE device_leases SET creation_state='OBSERVED',backend_ref=coalesce(backend_ref,?)
                WHERE device_lease_id=? AND provider_id=? AND generation=coalesce(?, generation)
                  AND NOT device_released AND NOT cleanup_pending
                  AND (creation_state!='OBSERVED' OR backend_ref IS NULL)""",
                [
                    (row.backend_ref or None, row.device_lease_id, provider_id, row.generation)
                    for row in inventory.values()
                ],
            )
        return inventory, affected

    def _reconcile(self, now: float | None, dispatch_due: bool, *, sync_fn: SyncFn) -> None:
        fixed = now

        def observation_time() -> float:
            return self.clock() if fixed is None else fixed

        now = observation_time()
        inventories: dict[str, dict[str, InspectResult]] = {}
        failures: dict[str, Exception] = {}
        frozen: set[tuple[str, int]] = set()

        def inventory(provider_id: str, verify_until: float | None = None) -> dict[str, InspectResult]:
            if provider_id in failures:
                raise failures[provider_id]
            if provider_id not in inventories:
                try:
                    timeout = (
                        20.0
                        if verify_until is None
                        else verify_until - (fixed if fixed is not None else self.clock())
                    )
                    inventories[provider_id], affected = self._inventory(provider_id, timeout=timeout)
                    frozen.update(affected)
                except Exception as exc:
                    failures[provider_id] = exc
                    raise
            return inventories[provider_id]

        def paid_deadline(row: Json) -> bool:
            return now >= row["stop_by"] and is_strict_deadline(row)

        def release_if_due(row: Json) -> bool:
            # Provider and storage calls can take longer than a sibling's remaining lease.
            nonlocal now
            if fixed is None:
                now = self.clock()
            if not paid_deadline(row):
                return False
            self.release(row["device_lease_id"], "DEADLINE", row["generation"], deadline_at=now)
            return True

        for d in sorted(
            self.leases(),
            key=lambda row: (not row["release_requested"], not paid_deadline(row), row["stop_by"]),
        ):
            did, gen = d["device_lease_id"], d["generation"]
            started = monotonic()
            try:
                if d["release_requested"]:
                    self.release(did, d["release_reason"] or "RELEASE", gen)
                    continue
                if release_if_due(d):
                    continue
                if now < d["stop_by"]:
                    self._control(did, gen)
                    if release_if_due(d):
                        continue
                    try:
                        with self.diag.scope(device=did, generation=gen):
                            self.refresh(d, now)
                    except (
                        OSError,
                        HTTPException,
                        ValueError,
                        KeyError,
                        subprocess.SubprocessError,
                    ) as exc:
                        self.db.event("refresh_error", d, error=type(exc).__name__)
                    if release_if_due(d):
                        continue
                verification = self.db.rows(
                    """SELECT receipt_ref FROM task_leases WHERE device_lease_id=?
                    AND generation=? AND (receipt_ref IS NOT NULL OR verify_until IS NOT NULL)
                    AND phase!='ended'""",
                    did,
                    gen,
                )
                storage_failed = False
                storage_transient = False
                try:
                    with self.diag.scope(device=did, generation=gen):
                        terminal = bool(verification and verification[0]["receipt_ref"]) or sync_fn(
                            self.db, self.storage, d, self.diag, clock=observation_time
                        )
                except (
                    OSError,
                    HTTPException,
                    ValueError,
                    KeyError,
                    TypeError,
                    OrchError,
                    sqlite3.Error,
                ) as exc:
                    self.diag.emit("reconcile", "WARN", device=did, generation=gen, error_code="IO")
                    self.db.event("storage_error", d, error=type(exc).__name__)
                    storage_failed = True
                    storage_transient = (
                        acquisition.transient(exc)
                        or isinstance(exc, (TimeoutError, subprocess.SubprocessError))
                        or (
                            isinstance(exc, OSError)
                            and not isinstance(exc, (FileNotFoundError, PermissionError))
                            and getattr(exc, "errno", None) not in (401, 403, 404)
                        )
                    )
                    terminal = False
                if not storage_failed:
                    self._outage_devices.discard((did, gen))
                if not terminal and not storage_failed and now < d["stop_by"]:
                    self._check_deadline_warning(d, now, auto_extend=dispatch_due)
                    d = self.db.one(DEV, did) or d
                if release_if_due(d):
                    continue
                if verification and not terminal:
                    # Confirmed termination survives restart and later inventory outages.
                    self._expire_unknown(did, gen, now)
                    continue
                if terminal:
                    # A receipt proves the task exited. Confirm cleanup before offering a warm slot.
                    if d["reusable"] and now < d["stop_by"]:
                        current = self.db.one(
                            "SELECT spec_json FROM task_leases WHERE device_lease_id=? AND generation=?",
                            did,
                            gen,
                        )
                        if json.loads(current["spec_json"])["keep_warm_s"] > 0:
                            with self.db.transaction() as c:
                                verdict = c.execute(
                                    """UPDATE task_leases SET verify_until=coalesce(verify_until,?)
                                WHERE device_lease_id=? AND generation=? AND phase!='ended' RETURNING verify_until""",
                                    (min(now + 20, d["stop_by"]), did, gen),
                                ).fetchone()
                            if not verdict:
                                continue
                            if now >= verdict[0]:
                                self.finish(d, "unavailable", now)
                                continue
                            try:
                                instance = inventory(d["provider_id"], verdict[0]).get(did)
                            except Exception as exc:
                                if (
                                    isinstance(exc, ProbeExpired)
                                    or (self.clock() if fixed is None else now) >= verdict[0]
                                ):
                                    self.finish(d, "unavailable", now)
                                raise
                            if release_if_due(d):
                                continue
                            if instance and instance.state in ("running", "unknown"):
                                if now >= verdict[0]:
                                    self.finish(d, "unavailable", now)
                                continue
                            if (
                                not instance
                                or instance.state != "finished"
                                or instance.generation not in (None, gen)
                            ):
                                self.finish(d, "unavailable", now)
                                continue
                    self.finish(d, "finished", now)
                    continue
                if d["keep_warm_until"] or now >= d["stop_by"]:
                    task = self.db.one(
                        "SELECT * FROM task_leases WHERE device_lease_id=? AND generation=?", did, gen
                    )
                    if task["phase"] == "ended":
                        if now >= d["stop_by"]:
                            self.release(did, "DEADLINE", gen, deadline_at=now)
                        elif now >= (d["keep_warm_until"] or 0):
                            self.release(did, "DEADLINE", gen)
                        continue
                    # An unbilled attached supervisor may drain a receipt after
                    # its independent child-kill deadline. Paid leases stop immediately.
                    grace = (
                        min(
                            MAX_RECEIPT_GRACE_S, json.loads(task["spec_json"]).get("receipt_grace_s", 15)
                        )
                        if not is_strict_deadline(d) and d["phase"] == "active"
                        else 0
                    )
                    if task["stop_requested"] and now >= (d["keep_warm_until"] or 0):
                        self.release(did, "DEADLINE", gen)
                        continue
                    if now >= d["stop_by"] + grace:
                        self.release(did, "DEADLINE", gen, deadline_at=now - grace)
                        continue
                try:
                    # Consume this device so an old snapshot cannot trigger a second release.
                    item = inventory(d["provider_id"]).pop(did, None)
                except Exception as inv_exc:
                    if release_if_due(d):
                        continue
                    inv_transient = acquisition.transient(inv_exc) or isinstance(
                        inv_exc, (TimeoutError, subprocess.SubprocessError, OSError)
                    )
                    if (
                        storage_transient
                        and inv_transient
                        and self.db.rows(
                            "SELECT 1 FROM task_leases WHERE device_lease_id=? AND generation=? AND phase='running'",
                            did,
                            gen,
                        )
                    ):
                        if (did, gen) not in self._outage_devices:
                            self._outage_devices.add((did, gen))
                            self.db.event("controller_outage", d, reason="LOCAL_IO_OUTAGE")
                        raise
                    self._expire_unknown(did, gen, now)
                    raise
                if release_if_due(d):
                    continue
                if item is None:
                    # A missing session is inconclusive for a warm trainer even
                    # after adoption. Keep using its fenced heartbeat deadline.
                    if gen >= 2 or storage_failed or d["phase"] == "acquiring":
                        self._expire_unknown(did, gen, now)
                    else:
                        self.finish(d, "lost", now)
                    continue
                if item.generation is not None and item.generation != gen:
                    self._expire_unknown(did, gen, now)
                    continue
                if item.state == "unstarted":
                    if gen >= 2 and d["phase"] == "acquiring":
                        if now < d["create_by"] and not self.db.rows(
                            """SELECT 1 FROM run_acquisitions q JOIN task_leases t ON t.task_lease_id=q.active_task_lease_id WHERE t.device_lease_id=? AND t.generation=? AND q.state='pending_verify'""",
                            did,
                            gen,
                        ):
                            continue
                        if self._unstarted(did, gen):
                            continue
                    self._expire_unknown(did, gen, now)
                    continue
                if item.state == "unknown" or (
                    storage_failed and item.state not in ("queued", "running")
                ):
                    if (
                        item.state == "unknown"
                        and storage_transient
                        and self.db.rows(
                            "SELECT 1 FROM task_leases WHERE device_lease_id=? AND generation=? AND phase='running'",
                            did,
                            gen,
                        )
                    ):
                        if (did, gen) not in self._outage_devices:
                            self._outage_devices.add((did, gen))
                            self.db.event("controller_outage", d, reason="LOCAL_IO_OUTAGE")
                        continue
                    self._expire_unknown(did, gen, now, terminated=item.state in ("finished", "lost"))
                    continue
                if d["phase"] == "acquiring" and not self.activate(
                    did,
                    gen,
                    item.backend_ref,
                    json.loads(d["spec_requested_json"]),
                    ack=False,
                ):
                    continue
                with self.db.transaction() as c:
                    c.execute(
                        """UPDATE device_leases SET last_seen_at=max(coalesce(last_seen_at,0),?),
                              balance_after=coalesce(?,balance_after) WHERE device_lease_id=? AND generation=? AND NOT release_requested""",
                        (0 if item.state == "lost" else now, item.balance, did, gen),
                    )
                    if item.state == "queued":
                        c.execute(
                            "UPDATE task_leases SET started_at=NULL,phase='queued' WHERE device_lease_id=? AND generation=? AND phase='running'",
                            (did, gen),
                        )
                    if item.state == "running":
                        c.execute(
                            """UPDATE task_leases SET started_at=?,phase='running',
                                last_heartbeat_at=CASE WHEN last_heartbeat_at>=? THEN last_heartbeat_at END
                                WHERE device_lease_id=? AND generation=? AND phase='queued'""",
                            (now, now, did, gen),
                        )
                        active = c.execute(
                            """SELECT coalesce(last_heartbeat_at,started_at,created_at),spec_json
                            FROM task_leases t WHERE device_lease_id=? AND generation=? AND phase!='ended'
                            """,
                            (did, gen),
                        ).fetchone()
                        if not active:
                            continue
                        timeout = (
                            json.loads(active[1]).get("heartbeat_timeout_s") or self.heartbeat_timeout_s
                        )
                        if now - active[0] <= timeout:
                            continue
                if item.state == "queued":
                    continue
                if storage_failed:
                    if storage_transient and item.state == "running" and item.agent_alive:
                        if (did, gen) not in self._outage_devices:
                            self._outage_devices.add((did, gen))
                            self.db.event("storage_outage", d, reason="LOCAL_STORAGE_OUTAGE")
                        continue
                    # Apply heartbeat expiry only after the scheduler has
                    # established whether the job is queued or executing.
                    self._expire_unknown(did, gen, now)
                elif item.state == "running":
                    self.finish(d, "lost", now, heartbeat_cutoff=now - timeout)
                else:
                    # A very fast agent can exit between the storage and inventory reads.
                    terminal = sync_fn(self.db, self.storage, d, self.diag, clock=observation_time)
                    if not release_if_due(d):
                        self.finish(d, "finished" if terminal else item.state, now)
            except Exception as exc:  # noqa: BLE001 - isolate each provider failure
                self.diag.emit("reconcile", "ERROR", device=did, generation=gen, error_code="IO")
                self.db.event("reconcile_error", d, error=redact(str(exc)))
            finally:
                self.diag.emit(
                    "reconcile",
                    "DEBUG",
                    device=did,
                    generation=gen,
                    duration_ms=round((monotonic() - started) * 1000),
                )
                # No cached observation predating this decision is evidence of a late create.
                inventories.get(d["provider_id"], {}).pop(did, None)

        # A create can become visible after an earlier absence proof. Only act on
        # leases owned by this database with an irreversible release decision.
        # A target with no release history cannot own a late allocation.
        for provider in self.db.rows(
            "SELECT DISTINCT provider_id FROM device_leases WHERE release_requested"
        ):
            provider_id = provider["provider_id"]
            if provider_id not in self.compute:
                continue
            try:
                inventory(provider_id)
            except Exception as exc:  # noqa: BLE001 - isolate inventory failures
                self.db.event("inventory_error", {}, provider=provider_id, error=redact(str(exc)))
        self._release_frozen(frozen)

        # Evidence probes may block on storage. Confirm outstanding paid releases first.
        if fixed is None:
            now = self.clock()
        allow_io = not any(d["release_requested"] and paid_deadline(d) for d in self.leases())
        recover_deadlines(self.db, self.storage, self.diag, allow_io=allow_io)
        if allow_io:
            prune_checkpoints(self.db, self.storage)

        dispatch_time = fixed if fixed is not None else self.clock()
        with self.db.transaction() as c:
            acquisition.expire(c, dispatch_time)
        if dispatch_due:
            for ended in self.db.rows("""SELECT run_id FROM run_acquisitions q WHERE state='ended' AND NOT cancel_requested
                    AND auto_resumed_to IS NULL AND json_extract(spec_json,'$.auto_resume') IN ('infra','progress')
                    AND NOT EXISTS (SELECT 1 FROM run_acquisitions child WHERE child.parent_run_id=q.run_id)"""):
                self.evaluate_auto_resume(ended["run_id"])
            for q in self.db.rows(
                f"""SELECT run_id FROM run_acquisitions
                WHERE {acquisition.UNBOUND} AND next_attempt_at<=? ORDER BY next_attempt_at""",
                dispatch_time,
            ):
                self.advance_acquisition(q["run_id"])

    def poll_delay(self, interval: float | None = None, *, runs: tuple[str, ...] | None = None) -> float:
        if interval is not None and (interval < 0 or not math.isfinite(interval)):
            raise OrchError("invalid poll interval")
        leases = self.leases()
        if interval is None:
            fast = all(getattr(self.compute.get(d["provider_id"]), "fast_poll", False) for d in leases)
            interval = 0.1 if fast else self.poll_interval_s
        now = self.clock()
        for d in leases:
            if d["release_requested"]:
                interval = min(interval, 1.0)
            else:
                deadline = min(d["stop_by"], d["keep_warm_until"] or d["stop_by"])
                interval = min(interval, max(0.0, deadline - now))
                t_ext = self.db.rows(
                    "SELECT spec_json FROM task_leases WHERE device_lease_id=? AND generation=? AND phase='running'",
                    d["device_lease_id"],
                    d["generation"],
                )
                if t_ext:
                    sp_ext = json.loads(t_ext[0]["spec_json"])
                    if sp_ext.get("auto_extend_s", 0) > 0:
                        lead_at = d["stop_by"] - sp_ext.get("auto_extend_lead_s", 300.0)
                        if lead_at > now:
                            interval = min(interval, lead_at - now)
        # A general scheduler can plan its next wakeup, but a due detached job
        # must not keep an unscoped maintenance loop spinning.
        for q in self.db.rows(
            f"""SELECT next_attempt_at,retry_not_before,acquire_by,started_at,spec_json
            FROM run_acquisitions WHERE {acquisition.UNBOUND}
            AND (?1 IS NULL OR run_id IN (SELECT value FROM json_each(?1)))""",
            None if runs is None else json.dumps(runs),
        ):
            due = max(q["next_attempt_at"], q["retry_not_before"])
            if q["acquire_by"] > q["started_at"]:
                due = min(due, q["acquire_by"])
            spec_q = json.loads(q["spec_json"])
            stages_q = (spec_q.get("needs") or {}).get("fallback_stages") or ()
            if stages_q:
                elapsed_q = max(0.0, now - q["started_at"])
                for st_q in stages_q:
                    after_q = st_q["after_s"]
                    if after_q > elapsed_q:
                        due = min(due, max(q["retry_not_before"], q["started_at"] + after_q))
                        break
            if runs is not None or due > now:
                interval = min(interval, max(0.0, due - now))
        verify_rows = self.db.rows(
            """SELECT d.device_lease_id,d.generation,d.provider_id,d.phase,d.creation_state,
                d.create_by,d.visibility_grace_s,d.pending_verify_since,CASE
                WHEN t.verify_until IS NOT NULL THEN t.verify_until
                WHEN d.phase!='acquiring' AND t.phase='running' THEN coalesce(t.last_heartbeat_at,t.started_at,t.created_at)
                    + coalesce(json_extract(t.spec_json,'$.heartbeat_timeout_s'),?)
                END AS due
            FROM task_leases t JOIN device_leases d USING(device_lease_id,generation)
            WHERE t.phase!='ended' AND NOT d.release_requested""",
            self.heartbeat_timeout_s,
        )
        for vrow in verify_rows:
            due_v = vrow["due"]
            if due_v is None and vrow["phase"] == "acquiring":
                due_v = self._create_deadline(vrow)
            if due_v is None:
                continue
            if (vrow["device_lease_id"], vrow["generation"]) in self._outage_devices and due_v <= now:
                continue
            interval = min(interval, due_v - now if due_v > now else 0.25)
        return probe_delay(self.db, now, interval)
