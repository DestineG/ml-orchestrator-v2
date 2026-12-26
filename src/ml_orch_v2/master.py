"""Durable decisions under BEGIN IMMEDIATE. Provider and transfer I/O outside it."""

import hashlib
import json
import math
import os
import random
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from contextvars import copy_context
from dataclasses import asdict, fields, replace
from functools import partial
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.parse import unquote, urlsplit

from . import acquisition, recovery
from .adapters.compute_autodl import AutoDLAdapter
from .adapters.compute_colab import ColabAdapter
from .adapters.compute_local import LocalProcessCompute
from .adapters.registry import StorageRegistry, settings, storages, targets
from .adapters.remote import transport_guard
from .agent.node_agent import lock_agent, redact, training_env
from .db import Database
from .diagnostics import Diagnostics, scoped, span, trace_id
from .observations import (
    arm_recovery,
    classify,
    probe_delay,
    prune_checkpoints,
    recover_deadlines,
    recovery_pending,
    sync,
)
from .protocols import (
    ComputeAdapter,
    GuardedStorage,
    StorageService,
    canonical,
    component,
    join_uri,
    tree_parts,
    verify_metadata,
    within,
)
from .types import (
    MAX_RECEIPT_GRACE_S,
    BalanceBelowFloor,
    BudgetExceeded,
    CapacityBusy,
    CapacityUnavailable,
    ComputeCapabilities,
    ConcurrencyLimit,
    EnsureSpec,
    Grant,
    GrantPolicy,
    HardwareIneligible,
    HardwareNeeds,
    HealthResult,
    IdempotencyConflict,
    InspectResult,
    Json,
    NoCompatibleAccess,
    ObjectMeta,
    Offer,
    OrchError,
    PendingVerify,
    ProviderAuthError,
    ReadOnlyViolationError,
    ReleaseResult,
    StaleLease,
    TaskSpec,
    WarmDeviceUnavailable,
    WarmHandoffUnstarted,
    default_speed_rank,
)

type ArtifactRow = tuple[str, str, str, str, str, int, str, float]

DEV = "SELECT * FROM device_leases WHERE device_lease_id=?"
TASK = "SELECT * FROM task_leases WHERE run_id=? ORDER BY attempt_no DESC LIMIT 1"
GRANT = "SELECT * FROM grants WHERE grant_id=?"
WARM = """SELECT d.*, json_extract(t.spec_json,'$.image_uuid') AS previous_image_uuid
    FROM device_leases d JOIN task_leases t USING(device_lease_id,generation)
    WHERE d.grant_id=? AND d.reusable AND d.phase='active' AND NOT d.release_requested
    AND d.keep_warm_until>? AND d.stop_by>=? AND t.phase='ended' AND t.token_revoked
    AND t.task_result IN ('succeeded','stopped','failed')"""
type Candidate = tuple[Offer, str | None, int | None]


class ProbeExpired(TimeoutError):
    """The controller's total verification budget elapsed."""


def bounded_probe[T](probe: Callable[[], T], timeout: float) -> T:
    """Abandon a wedged read-only provider call. Only the caller may publish the result."""
    if timeout <= 0:
        raise TimeoutError
    reply: Future[T] = Future()

    def worker() -> None:
        try:
            reply.set_result(probe())
        except Exception as exc:  # noqa: BLE001 - propagate to the controller thread
            reply.set_exception(exc)

    threading.Thread(target=copy_context().run, args=(worker,), daemon=True).start()
    if not wait([reply], timeout=timeout).done:
        raise ProbeExpired
    return reply.result()


def retirement(health: HealthResult) -> str:
    if health.reason in ("DISK", "DISK_LOW"):
        return "DISK_LOW"
    if health.reason in ("PROBE_UNCERTAIN", "UNREACHABLE"):
        return health.reason
    return "DEVICE_UNHEALTHY"


def costs(
    conn: sqlite3.Connection,
    grant_id: str | None,
    unit: str,
    provider: str | None = None,
    *,
    now: float | None = None,
) -> tuple[float, float]:
    actual, upper = conn.execute(
        """SELECT total(actual_cost) FILTER (WHERE device_released), total(CASE
        WHEN device_released AND (actual_cost IS NOT NULL OR creation_state='NEVER_CREATED') THEN 0
        ELSE max(CASE WHEN NOT device_released OR backend_ref IS NULL THEN worst_case_cost ELSE 0 END,
                 rate_per_hour/3600 * (coalesce(CASE WHEN device_released THEN released_at END,?)-created_at)) END)
        FROM device_leases WHERE billing_unit=? AND (? IS NULL OR grant_id=?)
        AND (? IS NULL OR coalesce(nullif(json_extract(spec_requested_json,'$.billing_account_id'),''),provider_id)=?)""",
        (time.time() if now is None else now, unit, grant_id, grant_id, provider, provider),
    ).fetchone()
    return actual, upper


def admit(
    conn: sqlite3.Connection,
    grant: sqlite3.Row | Json,
    offer: Offer,
    seconds: float,
    *,
    now: float | None = None,
) -> float:
    unit = offer.billing_unit
    budget = json.loads(grant["budgets_json"]).get(unit)
    if budget is None and unit != "NONE":
        raise BudgetExceeded(unit)
    actual, upper = costs(conn, grant["grant_id"], unit, now=now)
    new = seconds / 3600 * offer.rate_per_hour
    limit = (budget or {}).get("max_total")
    floor = (budget or {}).get("min_balance")
    if limit is not None and actual + upper + new > limit:
        raise BudgetExceeded(unit)
    if unit != "NONE" and floor is not None:
        _, reserved = costs(conn, None, unit, offer.billing_account_id or offer.provider_id, now=now)
        balance = offer.account_balance
        if balance is None or not math.isfinite(balance) or balance - reserved - new < floor:
            raise BalanceBelowFloor(unit)
    return new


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


def validate_code_root_command(
    command: tuple[str, ...] | list[str],
    code_root: str | None,
    staged_code_relpaths: set[str] | None = None,
) -> None:
    """Precheck `../code/...` relative paths in `command` against `code_root` staging layout."""
    if not code_root:
        return
    code_name = component(artifact_name(code_root) or urlsplit(code_root).netloc)
    code_dirs: set[str] = {code_name}
    if staged_code_relpaths is not None:
        for rp in staged_code_relpaths:
            parts = rp.split("/")
            for i in range(1, len(parts)):
                code_dirs.add("/".join(parts[:i]))
    pattern = re.compile(r"""(?<![\w/.-])\.\./code/([^\s"'`;&|():<>,]+)""")
    for token in command:
        for match in pattern.finditer(token):
            rel = match.group(1).rstrip("/")
            if not rel or any(ch in rel for ch in "$*?[]{}"):
                continue
            first = rel.split("/", 1)[0]
            if first != code_name:
                raise OrchError(
                    f"command references '../code/{rel}', but code_root '{code_root}' "
                    f"stages files under '../code/{code_name}/...'"
                )
            if (
                staged_code_relpaths is not None
                and rel not in staged_code_relpaths
                and rel not in code_dirs
            ):
                raise OrchError(
                    f"command references '../code/{rel}', which is not present under code_root '{code_root}'"
                )


def policy(grant: Json | sqlite3.Row) -> GrantPolicy:
    return GrantPolicy(**json.loads(grant["policy_json"]))


def ranked(offer: Offer, needs: HardwareNeeds) -> Offer:
    rank = offer.speed_rank or default_speed_rank(offer.hardware, offer.ram_gb)
    warnings = offer.warnings
    if offer.disk_gb < 2 * needs.disk_gb:
        warnings = (*warnings, "DISK_HEADROOM_BELOW_2X")
    return replace(offer, speed_rank=rank, warnings=warnings)


def artifact_name(uri: str) -> str:
    path = canonical(uri)
    return path.name if isinstance(path, Path) else unquote(path.rsplit("/", 1)[-1])


class LocalMaster:
    def __init__(
        self,
        root: Path,
        compute: dict[str, ComputeAdapter] | None = None,
        storage: StorageService | dict[str, StorageService] | None = None,
        heartbeat_timeout_s: float | None = None,
        poll_interval_s: float | None = None,
        diag_level: str | None = None,
        *,
        clock: Callable[[], float] | None = None,
        uniform: Callable[[float, float], float] = random.uniform,
    ):
        self.clock = clock or (lambda: time.time())
        self.uniform = uniform
        self._maintenance_lock = threading.Lock()
        self._servicing: set[tuple[str, bool]] = set()
        self._releasing: dict[str, int] = {}
        self._outage_devices: set[tuple[str, int]] = set()
        self.root = root.resolve()
        config = settings(self.root)
        master = config.get("master", {})
        self.heartbeat_timeout_s = (
            master.get("heartbeat_timeout_s", 180.0)
            if heartbeat_timeout_s is None
            else heartbeat_timeout_s
        )
        self.disk_floor: float | None = master.get("min_free_disk_gb")
        if self.disk_floor is not None and not 0 < self.disk_floor < math.inf:
            raise OrchError("invalid free disk floor")
        self.drive_refresh_lead_s = master.get("drive_refresh_lead_s", 600.0)
        self.drive_refresh_interval_s = master.get("drive_refresh_interval_s", 2100.0)
        if not 0 < self.heartbeat_timeout_s < math.inf:
            raise OrchError("invalid heartbeat timeout")
        if (
            not 0 <= self.drive_refresh_lead_s < math.inf
            or not 0 < self.drive_refresh_interval_s < math.inf
        ):
            raise OrchError("invalid Drive refresh settings")
        self.db = Database(self.root / "state.db")
        self.diag = Diagnostics(self.root, config.get("diagnostics", {}), diag_level)
        if poll_interval_s is None:
            poll_interval_s = master.get("poll_interval_s", 5.0)
        if poll_interval_s is None or not math.isfinite(poll_interval_s) or poll_interval_s <= 0:
            raise OrchError("invalid poll interval")
        self.poll_interval_s = poll_interval_s
        self.compute = compute if compute is not None else targets(self.root / "slots", config)
        for provider_id, adapter in self.compute.items():
            if isinstance(adapter, ColabAdapter):
                adapter.is_active = lambda did, provider=provider_id: bool(
                    self.db.rows(
                        "SELECT 1 FROM device_leases WHERE device_lease_id=? AND provider_id=? AND NOT release_requested",
                        did,
                        provider,
                    )
                )
        self.storages = storages(config, self.root)
        if storage is not None:
            self.storages.update(storage if isinstance(storage, dict) else {storage.storage_id: storage})
        self.storage = StorageRegistry(self.storages, self.root)

    def close(self) -> None:
        pass

    def create_grant(self, grant: Grant) -> None:
        roots = [str(canonical(r)) for r in grant.readonly_roots]
        prefix = grant.managed_output_prefix
        prefix = str(canonical(prefix) if "://" in prefix else (self.root / prefix).resolve())
        service, base = self.storage.locate(prefix)
        if canonical(base) == self.root:
            raise ReadOnlyViolationError(prefix)
        GuardedStorage(service, base, [str(self.storage.resolve(r)) for r in roots]).writable(base)
        with self.db.transaction() as c:
            c.execute(
                """INSERT INTO grants(grant_id,name,budgets_json,allowed_compute_json,
                readonly_roots_json,managed_output_prefix,max_concurrent_devices,max_retries_per_run,
                created_at,expires_at,policy_json) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    grant.grant_id,
                    grant.grant_id,
                    json.dumps(asdict(grant)["budgets"] or {}, allow_nan=False),
                    json.dumps(grant.allowed_compute),
                    json.dumps(roots),
                    prefix,
                    grant.max_concurrent_devices,
                    grant.max_retries_per_run,
                    self.clock(),
                    grant.expires_at,
                    json.dumps(
                        {f.name: getattr(grant, f.name) for f in fields(GrantPolicy)}, allow_nan=False
                    ),
                ),
            )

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

    def leases(self, grant_id: str | None = None) -> list[Json]:
        return self.db.rows(
            "SELECT * FROM device_leases WHERE NOT device_released AND (? IS NULL OR grant_id=?)",
            grant_id,
            grant_id,
        )

    @scoped
    def prepare(self, data: Json, grant_id: str) -> Json:
        """Resolve CLI paths and workflow inputs to immutable references."""
        g = self.db.one(GRANT, grant_id)
        roots = [self.storage.resolve(r) for r in json.loads(g["readonly_roots_json"])]

        TaskSpec.validate_fields(data)

        def resolve(value: str, kind: str) -> str:
            if value.startswith("ref:"):
                return value
            if not any(within(self.storage.resolve(value), r) for r in roots):
                raise ReadOnlyViolationError(value)
            return self.seal(value, kind)

        spec = data.copy()
        tree_roots = spec.pop("input_roots", ())
        tree_refs = spec.pop("tree_refs", None)
        pending = list(tree_roots) if tree_refs is None else []
        code_root = spec.get("code_root")
        if code_root:
            code_root = spec["code_root"] = str(canonical(code_root))
            if spec.get("code_refs") is None:
                pending.append(code_root)
            elif not any(within(self.storage.resolve(code_root), r) for r in roots):
                raise ReadOnlyViolationError(code_root)
        trees = self.seal_trees(pending, grant_id) if pending else {}
        if code_root and spec.get("code_refs") is None:
            spec["code_refs"] = trees[code_root]
        if tree_refs is None:
            tree_refs = [
                r for root in dict.fromkeys(str(canonical(p)) for p in tree_roots) for r in trees[root]
            ]
        elif (
            not tree_roots
            or not isinstance(tree_refs, list)
            or not all(isinstance(r, str) and r.startswith("ref:") for r in tree_refs)
        ):
            raise OrchError("invalid tree references")
        elif any(not any(within(self.storage.resolve(p), r) for r in roots) for p in tree_roots):
            raise ReadOnlyViolationError("input_roots")
        for key, kind in (("code", "code"), ("resume_from", "checkpoint")):
            if spec.get(key) is not None:
                spec[key] = resolve(spec[key], kind)
        if "inputs" in spec or tree_roots:
            spec["inputs"] = [resolve(r, "dataset") for r in spec.get("inputs", ())]
            spec["inputs"].extend(tree_refs)
        return spec

    @scoped
    def seal_trees(self, paths: list[str] | tuple[str, ...], grant_id: str) -> dict[str, list[str]]:
        start = monotonic()
        grant = self.db.one(GRANT, grant_id)
        allowed = [self.storage.resolve(r) for r in json.loads(grant["readonly_roots_json"])]
        roots = dict.fromkeys(str(canonical(path)) for path in paths)
        for root in roots:
            resolved = self.storage.resolve(root)
            if not any(within(resolved, r) for r in allowed):
                raise ReadOnlyViolationError(root)

        rows: list[ArtifactRow] = []
        result: dict[str, list[str]] = {}
        for root in roots:
            service, _ = self.storage.locate(root)
            name = component(artifact_name(root) or urlsplit(root).netloc)
            refs = result[root] = []
            for meta in sorted(self.storage.list_tree(root), key=lambda m: m.uri):
                relpath = "/".join((name, *tree_parts(root, meta.uri)))
                row = self._artifact_row(service.storage_id, meta.uri, "dataset", meta, relpath)
                rows.append(row)
                refs.append(row[0])
        self._insert_artifacts(rows)
        if roots:
            self.diag.emit(
                "seal",
                files=len(rows),
                bytes=sum(row[5] for row in rows),
                duration_ms=round((monotonic() - start) * 1000),
            )
        return result

    @staticmethod
    def _artifact_row(
        storage_id: str, uri: str, kind: str, meta: ObjectMeta, relpath: str = ""
    ) -> ArtifactRow:
        verify_metadata(meta)
        if kind not in ("code", "dataset", "env", "checkpoint", "receipt", "output"):
            raise OrchError("invalid artifact kind")
        details = asdict(meta)
        if relpath:
            details["relpath"] = relpath
        info = json.dumps(details, sort_keys=True)
        identity = json.dumps([storage_id, uri, kind, info]).encode()
        ref = "ref:" + hashlib.sha256(identity).hexdigest()
        return ref, storage_id, uri, kind, meta.sha256, meta.size_bytes, info, time.time()

    def _insert_artifacts(self, rows: list[ArtifactRow]) -> None:
        if rows:
            with self.db.transaction() as c:
                c.executemany(
                    """INSERT OR IGNORE INTO artifacts(artifact_ref,storage_id,uri,kind,sha256,size_bytes,meta_json,created_at)
                       VALUES(?,?,?,?,?,?,?,?)""",
                    rows,
                )

    @scoped
    def seal(self, path: Path | str, kind: str) -> str:
        path = str(canonical(str(path)))
        service, uri = self.storage.locate(path)
        with span("seal", files=1) as metrics:
            row = self._artifact_row(service.storage_id, path, kind, service.seal(uri))
            self._insert_artifacts([row])
            metrics["bytes"] = row[5]
        return row[0]

    def files(self, grant: Json, spec: TaskSpec) -> tuple[Json, ...]:
        roots = [self.storage.resolve(r) for r in json.loads(grant["readonly_roots_json"])]
        managed = self.storage.resolve(grant["managed_output_prefix"])
        code_name = ""
        if spec.code_root:
            code_path = self.storage.resolve(spec.code_root)
            if not any(within(code_path, root) for root in roots):
                raise ReadOnlyViolationError(spec.code_root)
            code_name = component(artifact_name(spec.code_root) or urlsplit(spec.code_root).netloc)
        files = []
        names: set[tuple[str, str]] = set()
        directories: set[tuple[str, str]] = set()
        destinations = [
            ("code", spec.code),
            *(("code", r) for r in spec.code_refs or ()),
            ("resume", spec.resume_from),
            *(("inputs", r) for r in spec.inputs),
        ]
        refs = [ref for _, ref in destinations if ref]
        query = "SELECT * FROM artifacts WHERE artifact_ref IN (SELECT value FROM json_each(?))"
        rows = self.db.rows(query, json.dumps(refs)) if refs else []
        artifacts = {row["artifact_ref"]: row for row in rows}
        for folder, ref in destinations:
            if not ref:
                continue
            if ref not in artifacts:
                raise OrchError("Unknown id")
            item = artifacts[ref]
            path = self.storage.resolve(item["uri"])
            own = within(path, managed) and self.db.rows(
                "SELECT 1 FROM task_leases WHERE task_lease_id=? AND grant_id=?",
                item["producer_task_lease_id"],
                grant["grant_id"],
            )
            if not own and not any(within(path, root) for root in roots):
                raise ReadOnlyViolationError(str(path))
            if folder == "resume" and item["kind"] != "checkpoint":
                raise OrchError("expected checkpoint")
            meta = json.loads(item["meta_json"] or "{}")
            name = component(meta.get("name") or artifact_name(item["uri"]))
            relpath = "/".join(component(p) for p in meta.get("relpath", name).split("/"))
            if folder == "code":
                if spec.code_root:
                    expected = "/".join((code_name, *tree_parts(spec.code_root, item["uri"])))
                    if item["kind"] != "dataset" or relpath != expected:
                        raise ReadOnlyViolationError(item["uri"])
                elif item["kind"] != "code":
                    raise OrchError("expected code")
            # Derive a prefix only from a sealed tree, never from common ancestors
            # of individually granted objects. Check the entire subtree against this grant.
            if "relpath" in meta and isinstance(path, str) and path.startswith(("http://", "https://")):
                prefix = str(canonical(path.rsplit("/", relpath.count("/"))[0]))
                if any(within(prefix, root) for root in roots) and tree_parts(prefix, path) == tuple(
                    relpath.split("/")[1:]
                ):
                    meta["read_prefix"] = prefix
            key = folder, relpath.casefold()
            if key in names or key in directories:
                raise OrchError(f"duplicate input path: {relpath}")
            names.add(key)
            parent = key[1].rpartition("/")[0]
            while parent:
                if (folder, parent) in names:
                    raise OrchError(f"input file shadows directory: {parent}")
                directories.add((folder, parent))
                parent = parent.rpartition("/")[0]
            files.append(
                {
                    **meta,
                    "uri": item["uri"],
                    "storage_id": item["storage_id"],
                    "size_bytes": item["size_bytes"],
                    "dir": folder,
                    "name": name,
                    "relpath": relpath,
                    "ref": ref,
                    "sha256": item["sha256"],
                }
            )
        return tuple(files)

    def access(
        self, grant: Json, files: tuple[Json, ...], tid: str, stop: float, caps: ComputeCapabilities
    ) -> Json:
        (target_id, target, base), *locations = self.storage.bindings(
            grant["managed_output_prefix"], files
        )
        groups: dict[str, list[Json]] = {target_id: []}
        services = {target_id: target}
        for item, (key, service, uri) in zip(files, locations, strict=True):
            if service.storage_id != item["storage_id"]:
                raise ReadOnlyViolationError(uri)
            services[key] = service
            groups.setdefault(key, []).append(item | {"uri": uri})
        roots = [str(self.storage.resolve(r)) for r in json.loads(grant["readonly_roots_json"])]
        guard = GuardedStorage(target, base, roots)
        plans = [
            guard.bind(tid, groups.pop(target_id), join_uri(base, tid), stop, caps)
            | {"storage_id": target_id}
        ]
        plans.extend(
            services[k].bind(tid, items, None, stop, caps) | {"storage_id": k}
            for k, items in groups.items()
        )
        return {"stores": plans}

    def preflight_access(self, grant: Json, files: tuple[Json, ...], caps: ComputeCapabilities) -> None:
        """Read-only storage validation without creating remote write folders (Lazy Storage Bind)."""
        (target_id, target, base), *locations = self.storage.bindings(
            grant["managed_output_prefix"], files
        )
        groups: dict[str, list[Json]] = {target_id: []}
        services = {target_id: target}
        for item, (key, service, uri) in zip(files, locations, strict=True):
            if service.storage_id != item["storage_id"]:
                raise ReadOnlyViolationError(uri)
            services[key] = service
            groups.setdefault(key, []).append(item | {"uri": uri})
        for key, service in services.items():
            if service.driver not in caps.protocols:
                raise NoCompatibleAccess(f"protocol {service.driver} unsupported")
            if service.driver != "posix" and not (service.reachable_from & caps.network_zones):
                raise NoCompatibleAccess(f"network zone incompatible for {key}")
            if key == target_id and (req_write := getattr(service, "require_write", None)):
                req_write()
            if pre := getattr(service, "preflight", None):
                pre(groups.get(key, []), join_uri(base, "preflight") if key == target_id else None)

    def _bind_and_record_expiries(
        self,
        grant: Json,
        files: tuple[Json, ...],
        tid: str,
        stop: float,
        spec: TaskSpec,
        caps: ComputeCapabilities,
    ) -> Json:
        access = self.access(
            grant,
            files,
            tid,
            stop + min(spec.receipt_grace_s, MAX_RECEIPT_GRACE_S),
            caps,
        )
        expiries = {
            p["storage_id"]: p["token_expires_at"] for p in access["stores"] if p.get("token_expires_at")
        }
        if expiries:
            with self.db.transaction() as c:
                c.execute(
                    "UPDATE task_leases SET token_expiries_json=? WHERE task_lease_id=?",
                    (json.dumps(expiries), tid),
                )
        return access

    def _task(self, grant: Json, spec: TaskSpec, reuse_device: str | None = None) -> TaskSpec:
        limits = policy(grant)
        if spec.auto_resume != "off" and not limits.allow_auto_resume:
            raise OrchError("grant forbids auto_resume")
        if spec.needs.fallback_stages:
            allowed_compute = json.loads(grant["allowed_compute_json"])
            for stage in spec.needs.fallback_stages:
                for hw in stage.preferences:
                    if not any(limits.permits(pid, hw) for pid in allowed_compute):
                        raise OrchError(f"fallback stage hardware not permitted by grant: {hw}")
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
        task: TaskSpec | None = None,
    ) -> list[Offer]:
        limits = policy(grant)
        if prefer is None:
            prefer = limits.default_prefer
        if prefer not in ("speed", "cost"):
            raise OrchError("prefer must be speed or cost")
        prefs = needs.preferences
        target, _ = self.storage.locate(grant["managed_output_prefix"])
        if validate_write := getattr(target, "require_write", None):
            validate_write()
        allowed = json.loads(grant["allowed_compute_json"])
        providers = [
            name
            for name in allowed
            if name in self.compute
            and all(
                service.compatible(self.compute[name].capabilities) for service in (target, *sources)
            )
        ]
        if allowed and not providers:
            raise NoCompatibleAccess("no common input and output access")
        image_error: OrchError | None = None

        def eligible(provider: str, o: Offer) -> bool:
            nonlocal image_error
            if not (
                o.provider_id == provider
                and limits.permits(provider, o.hardware)
                and (not warm or o.reusable)
                and (not prefs or o.hardware in prefs)
                and o.ram_gb >= needs.ram_gb
                and o.disk_gb >= needs.disk_gb
            ):
                return False
            adapter = self.compute[provider]
            if isinstance(adapter, AutoDLAdapter):
                try:
                    adapter.resolve_image(o.hardware, task)
                except OrchError as exc:
                    image_error = exc
                    return False
            return True

        offers: list[Offer] = []
        for provider in providers:
            adapter = self.compute[provider]
            if isinstance(adapter, AutoDLAdapter):
                choices = adapter.offers(needs, eligible=partial(eligible, provider))
            else:
                choices = [o for o in adapter.offers(needs) if eligible(provider, o)]
            offers.extend(ranked(o, needs) for o in choices)
        if not offers and image_error:
            raise image_error
        offers.sort(key=lambda o: (prefs.index(o.hardware) if prefs else 0, -o.speed_rank))
        if prefer == "cost":
            # Keep incomparable billing units in their original positions.
            groups = {
                unit: iter(
                    sorted((o for o in offers if o.billing_unit == unit), key=lambda o: o.rate_per_hour)
                )
                for unit in {o.billing_unit for o in offers}
            }
            offers = [next(groups[o.billing_unit]) for o in offers]
        return offers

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

    def _candidates(
        self,
        grant: Json,
        spec: TaskSpec,
        offers: list[Offer],
        explicit: str | None = None,
        *,
        retire_lost: bool = False,
        reclaim: str | None = None,
    ) -> list[Candidate]:
        def reused(o: Offer) -> Offer:
            if (
                o.reusable
                and spec.input_cache != "off"
                and spec.input_cache_max_bytes != 0
                and spec.inputs
            ):
                return replace(o, warnings=tuple(w for w in o.warnings if w != "DISK_HEADROOM_BELOW_2X"))
            return o

        result: list[Candidate] = []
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
                    if not offer.reusable or row["provider_id"] != offer.provider_id:
                        continue
                    if explicit and row["device_lease_id"] != explicit:
                        continue
                    if (
                        not explicit
                        and row["device_lease_id"] != reclaim
                        and row["stop_by"] < now + spec.duration_s
                        and not (
                            grant_policy.allow_extension
                            and getattr(self.compute[offer.provider_id], "supports_extension", True)
                            and (
                                grant["expires_at"] is None
                                or now + spec.duration_s <= grant["expires_at"]
                            )
                            and (
                                grant_policy.max_duration_s is None
                                or (now + spec.duration_s) - row["created_at"]
                                <= grant_policy.max_duration_s
                            )
                        )
                    ):
                        continue
                    actual = Offer(**json.loads(row["spec_actual_json"]))
                    if (
                        actual.hardware != offer.hardware
                        or actual.billing_account_id != offer.billing_account_id
                        or actual.billing_unit != offer.billing_unit
                        or actual.ram_gb < spec.needs.ram_gb
                        or actual.disk_gb < spec.needs.disk_gb
                    ):
                        continue
                    did, gen = row["device_lease_id"], row["generation"]
                    adapter = self.compute[offer.provider_id]
                    if isinstance(adapter, AutoDLAdapter):
                        try:
                            image = adapter.resolve_image(offer.hardware, spec)
                            adapter.warm_endpoint(did, gen, image.image_uuid)
                        except OrchError:
                            if explicit:
                                raise
                            continue
                    else:
                        default = getattr(adapter, "image_uuid", "") or ""
                        previous = row["previous_image_uuid"] or default
                        if previous.strip() != (spec.image_uuid or default).strip():
                            if explicit:
                                raise OrchError("warm device image_uuid mismatch")
                            continue
                    # Provider I/O stays outside the write transaction. Fence the
                    # inspected generation again at the point of reservation.
                    try:
                        with transport_guard(partial(self._cancelled, did, gen)):
                            inventory = self.compute[offer.provider_id].inspect(did)
                    except (OSError, subprocess.SubprocessError, OrchError):
                        continue
                    for item in inventory:
                        if (
                            item.device_lease_id != did
                            or item.generation not in (None, gen)
                            or item.backend_ref != row["backend_ref"]
                        ):
                            continue
                        if item.state == "finished" or (
                            item.state == "unstarted" and gen >= 2 and row["handoff_until"]
                        ):
                            health = self._health(row)
                            if health.healthy:
                                result.append((reused(offer), did, gen))
                                continue
                            if health.reason in ("PROBE_UNCERTAIN", "UNREACHABLE"):
                                continue
                            reason = retirement(health)
                        elif item.state == "lost":
                            reason = "AGENT_LOST"
                        else:
                            continue
                        if retire_lost and (
                            reason != "AGENT_LOST" or explicit or spec.reuse_policy == "prefer"
                        ):
                            try:
                                self.release(did, reason, gen)
                            except StaleLease:
                                pass
        if explicit and not result:
            raise StaleLease()
        if not explicit and spec.reuse_policy != "require":
            result.extend((offer, None, None) for offer in offers)
        return result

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
            if hw_needs.fallback_stages:
                limits = policy(grant)
                allowed_compute = json.loads(grant["allowed_compute_json"])
                for stage in hw_needs.fallback_stages:
                    for hw in stage.preferences:
                        if not any(limits.permits(pid, hw) for pid in allowed_compute):
                            raise OrchError(f"fallback stage hardware not permitted by grant: {hw}")
            return self._offers(
                grant,
                hw_needs,
                prefer,
                sources,
                False,
            )
        spec = self._task(grant, spec)
        files = self.files(grant, spec)
        if spec.code_root:
            validate_code_root_command(
                spec.command,
                spec.code_root,
                {f["relpath"] for f in files if f["dir"] == "code"},
            )
        sources = (*sources, *self._sources(grant, files))
        offers = self._offers(
            grant,
            spec.needs,
            prefer if prefer is not None else spec.prefer,
            sources,
            spec.keep_warm_s > 0,
            spec,
        )
        candidates = self._candidates(grant, spec, offers)
        eligible: list[Offer] = []
        rejected = None
        with closing(self.db.connect()) as c:
            c.execute("BEGIN")
            live = c.execute(GRANT, (grant_id,)).fetchone()
            now = self.clock()
            if live["status"] != "active" or (
                live["expires_at"] is not None and now >= live["expires_at"]
            ):
                raise OrchError("inactive grant")
            for offer, device, generation in candidates:
                if any(
                    (o.provider_id, o.hardware) == (offer.provider_id, offer.hardware) for o in eligible
                ):
                    continue
                try:
                    if device is None:
                        self._check_new(c, live, now + spec.duration_s)
                        delta = spec.duration_s
                    else:
                        can_ext = policy(live).allow_extension and getattr(
                            self.compute[offer.provider_id], "supports_extension", True
                        )
                        warm_row = c.execute(
                            WARM + " AND d.device_lease_id=? AND d.generation=?",
                            (
                                grant_id,
                                now,
                                now if can_ext else now + spec.duration_s,
                                device,
                                generation,
                            ),
                        ).fetchone()
                        if not warm_row:
                            continue
                        delta = max(0.0, (now + spec.duration_s) - warm_row["stop_by"])
                        if delta > 0:
                            if not can_ext or (
                                live["expires_at"] is not None
                                and warm_row["stop_by"] + delta > live["expires_at"]
                            ):
                                continue
                            try:
                                policy(live).check_duration(
                                    warm_row["stop_by"] + delta - warm_row["created_at"]
                                )
                            except OrchError:
                                continue
                    admit(c, live, offer, delta, now=self.clock())
                except BudgetExceeded as exc:
                    rejected = exc
                else:
                    eligible.append(offer)
        if not eligible and rejected:
            raise rejected
        if not eligible and spec.reuse_policy == "require":
            raise WarmDeviceUnavailable()
        return eligible

    @staticmethod
    def _check_new(c: sqlite3.Connection, grant: sqlite3.Row, stop: float) -> None:
        if grant["status"] != "active" or (
            grant["expires_at"] is not None and stop > grant["expires_at"]
        ):
            raise OrchError("inactive grant or grant expires before stop_by")
        count = c.execute(
            "SELECT count(*) FROM device_leases WHERE grant_id=? AND NOT device_released",
            (grant["grant_id"],),
        ).fetchone()[0]
        if count >= grant["max_concurrent_devices"]:
            raise ConcurrencyLimit("concurrency")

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

    @contextmanager
    def _maintenance(self, *, initial_deadline: float | None = None) -> Iterator[None]:
        done = threading.Event()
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
                while True:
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

        worker = threading.Thread(target=service)
        worker.start()
        try:
            yield
        finally:
            done.set()
            worker.join()

    def _service_deadlines(
        self,
        releases: ThreadPoolExecutor,
        renewals: ThreadPoolExecutor | None,
        retry_at: dict[tuple[str, bool], float],
        pending: set[Future[None]],
        reconciling: bool = False,
    ) -> float:
        # Fence *all* newly due leases in one write transaction before any I/O.
        now = self.clock()
        due = """NOT release_requested AND NOT device_released AND
            (billing_unit!='NONE' OR rate_per_hour>0 OR ownership!='attached') AND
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
                pending.add(executor.submit(work, row, release))
        return delay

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
        offers = self._offers(
            grant,
            effective_needs,
            spec.prefer,
            self._sources(grant, files),
            bool(reuse_device or spec.keep_warm_s),
            spec_for_round,
        )
        busy = any(device is None for _, _, device in json.loads(q["tried_json"]))
        rejected: BudgetExceeded | None = None
        reclaim = None
        if parent and self.db.rows(
            "SELECT 1 FROM run_acquisitions WHERE run_id=? AND auto_resumed_to=?", parent, run
        ):
            reclaim = self.db.one(TASK, parent)["device_lease_id"]
        candidates = self._candidates(
            grant, spec_for_round, offers, reuse_device, retire_lost=True, reclaim=reclaim
        )
        if not reuse_device:
            demoted = recovery.demoted(q["hw_faults_json"], policy(grant), self.clock())
            now_sort = self.clock()
            cooldown_map: dict[tuple[str, str, str], float] = {}
            with closing(self.db.connect()) as c:
                seen_keys: set[tuple[str, str]] = set()
                for offer, device, _ in candidates:
                    if device is not None:
                        continue
                    acct = offer.billing_account_id or "default"
                    if (offer.provider_id, acct) not in seen_keys:
                        seen_keys.add((offer.provider_id, acct))
                        for hw, until in acquisition.capacity_cooldowns(
                            c, offer.provider_id, acct, now_sort
                        ).items():
                            cooldown_map[offer.provider_id, acct, hw] = until

            def _cand_key(item: tuple[Offer, str | None, int | None]) -> tuple[int, int, float]:
                o, dev, _ = item
                is_demoted = int((o.provider_id, o.hardware) in demoted)
                if dev is not None:
                    return (is_demoted, 0, 0.0)
                cd = cooldown_map.get(
                    (o.provider_id, o.billing_account_id or "default", o.hardware), 0.0
                )
                return (is_demoted, 1 if cd > now_sort else 0, cd if cd > now_sort else 0.0)

            candidates.sort(key=_cand_key)
        probe_profile = (
            "long_poll"
            if any(
                device is None
                and getattr(self.compute[offer.provider_id], "probe_profile", "exponential")
                == "long_poll"
                for offer, device, _ in candidates
            )
            else "exponential"
        )
        min_retry_after_s: float | None = None
        skipped_accounts: set[tuple[str, str]] = set()
        preflighted_caps: set[ComputeCapabilities] = set()
        for index, (offer, device, inspected) in enumerate(candidates):
            acct_key = (offer.provider_id, offer.billing_account_id or "default")
            if device is None and acct_key in skipped_accounts:
                continue
            later_warm = (
                any(d is not None for _, d, _ in candidates[index + 1 :]) if device is None else False
            )
            candidate = [offer.provider_id, offer.hardware, device]
            if candidate in json.loads(q["tried_json"]):
                continue
            if q["tried_json"] != "[]" and offer.billing_unit != "NONE":
                # Admission must use a snapshot obtained after the last cleanup.
                fresh = next(
                    (
                        o
                        for o in self.compute[offer.provider_id].offers(effective_needs)
                        if (o.provider_id, o.hardware, o.billing_unit, o.billing_account_id)
                        == (
                            offer.provider_id,
                            offer.hardware,
                            offer.billing_unit,
                            offer.billing_account_id,
                        )
                    ),
                    None,
                )
                if fresh is None:
                    raise CapacityUnavailable("offer withdrawn")
                offer = replace(
                    offer, account_balance=fresh.account_balance, rate_per_hour=fresh.rate_per_hour
                )
            started = monotonic()
            tid = "t" + secrets.token_hex(10)
            warm_rollback: tuple[float, float, float | None] | None = None
            with self.db.transaction() as c:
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
                    return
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
                attempt = c.execute(
                    "SELECT coalesce(max(attempt_no),0)+1 FROM task_leases WHERE run_id=?", (run,)
                ).fetchone()[0]
                if g["status"] != "active" or (g["expires_at"] is not None and now >= g["expires_at"]):
                    raise OrchError("inactive grant")
                if device is not None:
                    did = device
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
                        continue
                    original = Offer(**json.loads(old["spec_actual_json"]))
                    if offer.provider_id != old["provider_id"] or offer.hardware != original.hardware:
                        continue
                    if (
                        offer.billing_account_id != original.billing_account_id
                        or offer.billing_unit != original.billing_unit
                    ):
                        raise StaleLease()
                    delta = (
                        max(0.0, stop - old["stop_by"])
                        if (not reuse_device and did != reclaim and old["stop_by"] < stop)
                        else 0.0
                    )
                    if delta > 0:
                        if not can_extend_warm or (
                            g["expires_at"] is not None and old["stop_by"] + delta > g["expires_at"]
                        ):
                            continue
                        try:
                            policy(g).check_duration(old["stop_by"] + delta - old["created_at"])
                        except OrchError:
                            continue
                    try:
                        extra = admit(c, g, offer, delta, now=self.clock())
                    except BudgetExceeded as exc:
                        if isinstance(exc, BalanceBelowFloor) and q["tried_json"] != "[]":
                            raise
                        rejected = exc
                        continue
                    warm_rollback = (old["stop_by"], old["worst_case_cost"], old["keep_warm_until"])
                    gen, stop = old["generation"] + 1, old["stop_by"] + delta
                    deadline = min(deadline, stop)
                    c.execute(
                        """UPDATE device_leases SET generation=?,handoff_until=keep_warm_until,keep_warm_until=NULL,
                              health_checked_at=NULL,health_json=NULL,stop_by=?,worst_case_cost=worst_case_cost+?,
                              phase='acquiring',pending_verify_since=NULL,create_by=? WHERE device_lease_id=?""",
                        (gen, stop, extra, deadline, did),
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
                                json.dumps(
                                    {"reason": "warm_handoff", "seconds": delta, "stop_by": stop}
                                ),
                            ),
                        )
                else:
                    try:
                        worst = admit(c, g, offer, spec.duration_s, now=self.clock())
                        self._check_new(c, g, stop)
                    except ConcurrencyLimit as exc:
                        if later_warm:
                            rejected = exc
                            continue
                        if q["acquire_by"] == q["started_at"] and not busy:
                            raise
                        busy = True
                        rejected = exc
                        break
                    except BudgetExceeded as exc:
                        if isinstance(exc, BalanceBelowFloor) and q["tried_json"] != "[]":
                            raise
                        rejected = exc
                        continue
                    if (
                        getattr(self.compute[offer.provider_id], "exclusive_slot", False)
                        and c.execute(
                            "SELECT 1 FROM device_leases WHERE provider_id=? AND NOT device_released",
                            (offer.provider_id,),
                        ).fetchone()
                    ):
                        if later_warm:
                            continue
                        if q["acquire_by"] == q["started_at"] and not busy:
                            raise CapacityBusy("local slot occupied")
                        busy = True
                        continue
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
                acquisition.reserve(c, q, tid, candidate)
            ids = {"run": run, "device": did, "generation": gen, "task": tid, "attempt": attempt}
            self.diag.emit("admit", duration_ms=round((monotonic() - started) * 1000), **ids)
            adapter = self.compute[offer.provider_id]
            use_lazy_bind = device is None and bool(getattr(adapter, "lazy_storage_bind", False))
            access: Json = {}
            bind_fn = None
            try:
                if use_lazy_bind:
                    if adapter.capabilities not in preflighted_caps:
                        self.preflight_access(grant, files, adapter.capabilities)
                        preflighted_caps.add(adapter.capabilities)
                    bind_fn = partial(
                        self._bind_and_record_expiries,
                        grant,
                        files,
                        tid,
                        stop,
                        spec,
                        adapter.capabilities,
                    )
                else:
                    access = self._bind_and_record_expiries(
                        grant, files, tid, stop, spec, adapter.capabilities
                    )
            except Exception as exc:
                self.diag.emit("dispatch", "ERROR", error_code="IO", **ids)
                retry_bind = (
                    q["round_no"] > 1 or q["acquire_by"] > q["started_at"]
                ) and acquisition.transient(exc)
                if gen >= 2 and warm_rollback is not None:
                    old_stop_by, old_worst, old_handoff_until = warm_rollback
                    now_fail = self.clock()
                    release_idle = old_handoff_until is None or old_handoff_until <= now_fail
                    restored_warm = (
                        None
                        if old_handoff_until is None or release_idle
                        else min(old_handoff_until, old_stop_by)
                    )
                    with self.db.transaction() as c:
                        rolled = c.execute(
                            """UPDATE device_leases SET generation=?,phase='active',
                            stop_by=?,worst_case_cost=?,keep_warm_until=?,handoff_until=NULL
                            WHERE device_lease_id=? AND generation=?
                            AND phase='acquiring' AND NOT release_requested""",
                            (
                                gen - 1,
                                old_stop_by,
                                old_worst,
                                restored_warm,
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
                    if not rolled or retry_bind:
                        return
                    raise
                self.release(did, "BIND_FAILED", gen, busy=retry_bind)
                if retry_bind:
                    return
                raise
            assignment = EnsureSpec(
                offer,
                spec,
                f"{did}:{gen}:{tid}",
                access,
                self.diag.capture_level.lower(),
                bind_access=bind_fn,
            )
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
                    return
                reason = "ACQUIRE_TIMEOUT" if deadline == q["acquire_by"] else "CREATE_EXPIRED"
                self.release(did, reason if expired else "STOP", gen)
                return
            try:
                with (
                    self.diag.scope(**ids),
                    span("dispatch"),
                    transport_guard(partial(self._cancelled, did, gen, tid)),
                ):
                    result = self.compute[offer.provider_id].ensure(
                        did, assignment, deadline, stop, device
                    )
            except WarmHandoffUnstarted:
                self._unstarted(did, gen)
                return
            except CapacityUnavailable as exc:
                warm_fallback = (
                    device is not None and reuse_device is None and spec.reuse_policy == "prefer"
                )
                is_ineligible = isinstance(exc, HardwareIneligible)
                can_retry = (
                    warm_fallback
                    or (isinstance(exc, CapacityBusy) and device is None)
                    or (is_ineligible and device is None and index + 1 < len(candidates))
                )
                if isinstance(exc, CapacityBusy) and device is None:
                    with self.db.transaction() as c:
                        acquisition.record_capacity_failure(
                            c,
                            offer.provider_id,
                            offer.billing_account_id or "default",
                            offer.hardware,
                            self.clock(),
                            subcode=exc.subcode,
                            retry_after_s=exc.retry_after_s,
                        )
                    if exc.scope == "account":
                        skipped_accounts.add((offer.provider_id, offer.billing_account_id or "default"))
                    if exc.retry_after_s is not None:
                        min_retry_after_s = max(min_retry_after_s or 0.0, exc.retry_after_s)
                if not self.release(did, "CAPACITY_UNAVAILABLE", gen, busy=can_retry) or not can_retry:
                    return
                if self.db.one(acquisition.RUN, run)["active_task_lease_id"]:
                    return
                busy = busy or (not warm_fallback and not is_ineligible)
                continue
            except (PendingVerify, OSError, subprocess.SubprocessError) as exc:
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
                return
            except (ProviderAuthError, BalanceBelowFloor, OrchError) as exc:
                self.release(did, exc.code, gen, busy=False)
                with self.db.transaction() as c:
                    c.execute(
                        """UPDATE run_acquisitions SET state='ended',active_task_lease_id=NULL,
                        next_attempt_at=NULL,last_reason=? WHERE run_id=? AND active_task_lease_id=?""",
                        (exc.code, run, tid),
                    )
                raise
            if not self.activate(did, gen, result.backend_ref, asdict(result.offer)):
                return
            self.db.event(
                "dispatch",
                self.db.one(TASK, run),
                capture_level=self.diag.capture_level,
                trace_id=trace_id(),
            )
            return
        if busy:
            acquisition.complete_round(
                self.db,
                q,
                self.clock(),
                self.uniform,
                "CONCURRENCY_LIMIT"
                if isinstance(rejected, ConcurrencyLimit)
                else "CAPACITY_UNAVAILABLE",
                busy=True,
                probe_profile=probe_profile,
                min_retry_after_s=min_retry_after_s,
            )
            return
        if rejected:
            raise rejected
        if spec.reuse_policy == "require":
            raise WarmDeviceUnavailable()
        raise CapacityUnavailable()

    def _cancelled(self, did: str, gen: int, tid: str | None = None) -> bool:
        return not self.db.rows(
            """SELECT 1 FROM device_leases d JOIN grants g USING(grant_id)
            JOIN task_leases t USING(device_lease_id,generation)
            LEFT JOIN run_acquisitions q ON q.run_id=t.run_id
            WHERE d.device_lease_id=?1 AND d.generation=?2 AND (?3 IS NULL OR t.task_lease_id=?3)
            AND g.status='active' AND (g.expires_at IS NULL OR g.expires_at>?4) AND NOT d.release_requested AND NOT d.device_released
            AND (?3 IS NULL OR NOT q.cancel_requested)""",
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

    def activate(self, did: str, gen: int, backend: str, offer: Json, *, ack: bool = True) -> bool:
        with self.db.transaction() as c:
            d = c.execute(DEV, (did,)).fetchone()
            if d["generation"] != gen:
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

    def diagnose(
        self, run: str, min_level: str = "DEBUG", op: str | None = None, limit: int = 50
    ) -> Json:
        return self.diag.diagnose(self.db, run, min_level, op, limit)

    def status(self, run: str) -> Json:
        # A rejection ends T before the release proof is recorded. Read the Run
        # and its task in one snapshot so no waiter mistakes that T for a final result.
        with closing(self.db.connect()) as c:
            c.execute("BEGIN")
            q = c.execute(acquisition.RUN, (run,)).fetchone()
            task = c.execute(TASK, (run,)).fetchone()
            released = bool(c.execute(acquisition.RELEASED, (run,)).fetchone()[0])
            extra: Json = {
                "auto_resumed_to": None,
                "demoted_hardware": [],
                "acquisition_state": None,
                "acquire_by": None,
            }
            if q:
                limits = policy(c.execute(GRANT, (q["grant_id"],)).fetchone())
                demoted = recovery.demoted(q["hw_faults_json"], limits, self.clock())
                extra.update(
                    acquisition_state=q["state"],
                    acquire_by=q["acquire_by"],
                    auto_resumed_to=q["auto_resumed_to"],
                    demoted_hardware=sorted({h for _, h in demoted}),
                )
        if q and not q["active_task_lease_id"]:
            ended = q["state"] == "ended"
            return {
                "v": 1,
                **extra,
                "run": run,
                "device_lease": None,
                "task_lease": None,
                "generation": None,
                "phase": q["state"],
                "round": q["round_no"],
                "next_attempt_at": q["next_attempt_at"],
                "reason": q["last_reason"],
                "recovery_pending": False,
                "task_result": ("stopped" if q["last_reason"] == "STOP" else "failed")
                if ended
                else None,
                "device_released": released,
                "outputs": {},
                "checkpoint": None,
                "receipt": None,
                "exit_code": None,
                "log_gap": False,
                "next": None if ended and released else "status",
                "retry_after_s": self.poll_delay(runs=(run,)),
            }
        if not task:
            raise OrchError("Unknown id")
        t = dict(task)
        if q and q["last_reason"] == "CLEARING":
            t.update(phase="acquiring", task_result=None, reason_code=None)
        d = self.db.one(DEV, t["device_lease_id"])
        return {
            "v": 1,
            **extra,
            "run": run,
            "device_lease": d["device_lease_id"],
            "task_lease": t["task_lease_id"],
            "generation": t["generation"],
            "phase": t["phase"],
            "task_result": t["task_result"],
            "reason": t["reason_code"],
            "stop_by": d["stop_by"],
            "recovery_pending": d["release_reason"] == "DEADLINE"
            and recovery_pending(t)
            and self.db.one(GRANT, t["grant_id"])["status"] != "revoked",
            "device_released": released,
            "checkpoint": t["latest_ckpt_ref"],
            "receipt": t["receipt_ref"],
            "exit_code": t["exit_code"],
            "log_gap": bool(t["log_gap"]),
            "outputs": json.loads(t["outputs_json"] or "{}"),
            "next": "status" if not released else None,
            "retry_after_s": self.poll_delay(runs=(run,)),
        }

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
        if self._unbound(run):
            raise StaleLease()
        t = self.db.one(TASK, run)
        lease = self.db.one(DEV, t["device_lease_id"])
        if not lease["spec_actual_json"]:
            raise StaleLease()
        if not policy(self.db.one(GRANT, t["grant_id"])).allow_extension:
            raise OrchError("grant forbids extension")
        current = Offer(**json.loads(lease["spec_actual_json"]))
        provider = self.compute[current.provider_id]
        if not getattr(provider, "supports_extension", True):
            raise OrchError("the provider cannot extend the assigned wall time")
        offers = provider.offers(TaskSpec.parse(json.loads(t["spec_json"])).needs)
        fresh = next(
            (
                o
                for o in offers
                if o.hardware == current.hardware
                and o.billing_unit == current.billing_unit
                and o.provider_id == current.provider_id
                and o.billing_account_id == current.billing_account_id
            ),
            None,
        )
        if not fresh:
            raise CapacityUnavailable("assigned offer unavailable")
        with self.db.transaction() as c:
            t = c.execute(TASK, (run,)).fetchone()
            d = c.execute(DEV, (t["device_lease_id"],)).fetchone()
            g = c.execute(GRANT, (d["grant_id"],)).fetchone()
            now_ext = self.clock()
            if (
                d["generation"] != t["generation"]
                or d["stop_by"] <= now_ext
                or d["release_requested"]
                or t["phase"] != "running"
                or t["stop_requested"]
                or g["status"] != "active"
                or seconds <= 0
                or not math.isfinite(seconds)
            ):
                raise StaleLease()
            step = float(seconds)
            used_auto = 0.0
            if _auto_extend_cap is not None:
                expected_stop_by, cap_max_s = _auto_extend_cap
                if d["stop_by"] != expected_stop_by:
                    return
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
                if step <= 0:
                    return
            elif g["expires_at"] and d["stop_by"] + step > g["expires_at"]:
                raise StaleLease()
            policy(g).check_duration(d["stop_by"] + step - d["created_at"])
            extra = admit(
                c, g, replace(current, account_balance=fresh.account_balance), step, now=now_ext
            )
            new_stop = d["stop_by"] + step
            c.execute(
                "UPDATE device_leases SET stop_by=?,worst_case_cost=worst_case_cost+? "
                "WHERE device_lease_id=?",
                (new_stop, extra, d["device_lease_id"]),
            )
            c.execute(
                "UPDATE task_leases SET deadline_changed=1 WHERE task_lease_id=?", (t["task_lease_id"],)
            )
            if _auto_extend_cap is not None:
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
                uid = saver(did, name)
                if not uid:
                    raise OrchError("Image save returned no image UUID")
                event, payload = "image_saved", {"image_name": name, "image_uuid": str(uid)}
            except Exception as exc:  # noqa: BLE001 - record a definitive adapter failure before teardown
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
                if changed and changed["release_reason"] != "LATE_CREATE":
                    c.execute(
                        """UPDATE run_acquisitions SET state='waiting_capacity',active_task_lease_id=NULL,
                        next_attempt_at=?,last_reason='HANDOFF_RETRY' WHERE state='acquiring'
                        AND last_reason='CLEARING' AND NOT cancel_requested AND active_task_lease_id IN
                        (SELECT task_lease_id FROM task_leases WHERE device_lease_id=? AND generation=?
                        AND reason_code='HANDOFF_UNSTARTED')""",
                        (self.clock() + 2, did, d["generation"]),
                    )
                    acquisition.expire(c, self.clock())
                if changed and changed["release_reason"] == "BIND_FAILED":
                    acquisition.retry_binding(c, did, d["generation"], self.clock(), self.uniform)
                if changed and changed["release_reason"] == "CREATE_EXPIRED":
                    settle_expired_create(c, self.clock(), did)
                if changed and changed["release_reason"] == "CAPACITY_UNAVAILABLE":
                    # Commit clearance and the durable cursor together. A successor
                    # can resume this round without repeating its rejected offers.
                    retry = d["generation"] > 1 or (
                        changed["creation_state"] != "OBSERVED"
                        and (proof.actual_cost == 0.0 or changed["creation_state"] == "NEVER_CREATED")
                    )
                    c.execute(
                        """UPDATE run_acquisitions SET last_reason='CAPACITY_UNAVAILABLE',
                        state=CASE WHEN ? THEN 'acquiring' ELSE 'ended' END,
                        active_task_lease_id=CASE WHEN ? THEN NULL ELSE active_task_lease_id END,
                        next_attempt_at=CASE WHEN ? THEN 0 END
                        WHERE last_reason='CLEARING' AND NOT cancel_requested AND active_task_lease_id IN
                        (SELECT task_lease_id FROM task_leases WHERE device_lease_id=? AND generation=?)""",
                        (retry, retry, retry, did, d["generation"]),
                    )
                if changed and changed["release_reason"] == "DEADLINE":
                    arm_recovery(c, did, d["generation"])
                if changed:
                    acquisition.wake_waiting(c, d["grant_id"], self.clock())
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
            used = retry_usage(c, q["root_run_id"])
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
            """SELECT t.task_lease_id,t.stop_requested,d.provider_id,d.stop_by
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
        except (OSError, subprocess.SubprocessError) as exc:
            self.db.event("control_pending", row, error=type(exc).__name__)

    @scoped
    def refresh(self, d: Json, now: float) -> None:
        did, gen = d["device_lease_id"], d["generation"]
        t = self.db.one("SELECT * FROM task_leases WHERE device_lease_id=? AND generation=?", did, gen)
        if t["phase"] != "running":
            return
        expiries = json.loads(t["token_expiries_json"] or "{}")
        periodic = now - (t["refreshed_at"] or t["created_at"]) >= self.drive_refresh_interval_s
        if (
            not periodic
            and not t["deadline_changed"]
            and all(now < expiry - self.drive_refresh_lead_s for expiry in expiries.values())
        ):
            return
        grant = self.db.one(GRANT, d["grant_id"])
        spec = TaskSpec.parse(json.loads(t["spec_json"]))
        files = self.files(grant, spec)
        (target_id, target, base), *locations = self.storage.bindings(
            grant["managed_output_prefix"], files
        )
        groups = {k: (s, uri) for k, s, uri in locations}
        groups[target_id] = (target, base)
        tid = t["task_lease_id"]
        until = d["stop_by"] + min(spec.receipt_grace_s, MAX_RECEIPT_GRACE_S)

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
                """SELECT min(min(stop_by,coalesce(keep_warm_until,stop_by))) AS due
                FROM device_leases WHERE NOT release_requested AND NOT device_released
                AND (ownership!='attached' OR billing_unit!='NONE' OR rate_per_hour>0)""",
            )["due"]
        if initial_deadline is None:
            self._reconcile(now, dispatch_due)
        else:
            with self._maintenance(initial_deadline=initial_deadline):
                self._reconcile(now, dispatch_due)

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
                verify_timeout = getattr(
                    self.compute.get(d["provider_id"]), "pending_verify_timeout_s", None
                )
                deadline = d["create_by"] + d["visibility_grace_s"]
                if (
                    gen == 1
                    and d["creation_state"] == "UNKNOWN"
                    and verify_timeout is not None
                    and d["pending_verify_since"] is not None
                ):
                    deadline = min(deadline, d["pending_verify_since"] + verify_timeout)
                if now < deadline:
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
                """UPDATE device_leases SET creation_state='OBSERVED'
                WHERE device_lease_id=? AND provider_id=? AND generation=coalesce(?, generation)
                  AND NOT device_released AND NOT cleanup_pending AND creation_state!='OBSERVED'""",
                [(row.device_lease_id, provider_id, row.generation) for row in inventory.values()],
            )
        return inventory, affected

    def _reconcile(self, now: float | None, dispatch_due: bool) -> None:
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
            return bool(
                now >= row["stop_by"]
                and (
                    row["billing_unit"] != "NONE"
                    or row["rate_per_hour"] > 0
                    or row["ownership"] != "attached"
                )
            )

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
                    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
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
                        terminal = bool(verification and verification[0]["receipt_ref"]) or sync(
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
                        if d["ownership"] == "attached"
                        and d["billing_unit"] == "NONE"
                        and d["phase"] == "active"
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
                    terminal = sync(self.db, self.storage, d, self.diag, clock=observation_time)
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
            f"""SELECT next_attempt_at,acquire_by,started_at,spec_json
            FROM run_acquisitions WHERE {acquisition.UNBOUND}
            AND (?1 IS NULL OR run_id IN (SELECT value FROM json_each(?1)))""",
            None if runs is None else json.dumps(runs),
        ):
            due = q["next_attempt_at"]
            if q["acquire_by"] > q["started_at"]:
                due = min(due, q["acquire_by"])
            spec_q = json.loads(q["spec_json"])
            stages_q = (spec_q.get("needs") or {}).get("fallback_stages") or ()
            if stages_q:
                elapsed_q = max(0.0, now - q["started_at"])
                for st_q in stages_q:
                    after_q = st_q["after_s"]
                    if after_q > elapsed_q:
                        due = min(due, q["started_at"] + after_q)
                        break
            if runs is not None or due > now:
                interval = min(interval, max(0.0, due - now))
        verify_rows = self.db.rows(
            """SELECT d.device_lease_id,d.generation,CASE
                WHEN t.verify_until IS NOT NULL THEN t.verify_until
                WHEN d.phase='acquiring' THEN d.create_by+d.visibility_grace_s
                WHEN t.phase='running' THEN coalesce(t.last_heartbeat_at,t.started_at,t.created_at)
                    + coalesce(json_extract(t.spec_json,'$.heartbeat_timeout_s'),?)
                END AS due
            FROM task_leases t JOIN device_leases d USING(device_lease_id,generation)
            WHERE t.phase!='ended' AND NOT d.release_requested""",
            self.heartbeat_timeout_s,
        )
        for vrow in verify_rows:
            due_v = vrow["due"]
            if due_v is None:
                continue
            if (vrow["device_lease_id"], vrow["generation"]) in self._outage_devices and due_v <= now:
                continue
            interval = min(interval, due_v - now if due_v > now else 0.25)
        return probe_delay(self.db, now, interval)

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
            except (OrchError, OSError, subprocess.SubprocessError):
                return

    def wait(
        self,
        run: str,
        interval: float | None = None,
        *,
        exit_on_deadline_warning: bool = False,
    ) -> Json:
        self.poll_delay(interval)
        warned: set[tuple[str | None, int | None, float | None]] = set()
        while True:
            self.reconcile()
            status = self.advance_acquisition(run)
            if status["phase"] == "running" and status.get("stop_by") is not None:
                drow = self.db.one(DEV, status["device_lease"])
                old_stop_by = drow["stop_by"] if drow else None
                if drow and self.clock() < drow["stop_by"]:
                    self._check_deadline_warning(drow, self.clock(), auto_extend=True)
                    drow = self.db.one(DEV, status["device_lease"])
                extended = bool(drow and old_stop_by is not None and drow["stop_by"] > old_stop_by)
                rem = max(0.0, drow["stop_by"] - self.clock()) if drow else float("inf")
                trow = self.db.one(TASK, run)
                spec = TaskSpec.parse(json.loads(trow["spec_json"]))
                lead = min(600.0, 0.15 * spec.duration_s) if spec.duration_s >= 120 else 0.0
                key = (status["device_lease"], status["generation"], drow["stop_by"] if drow else None)
                if lead > 0 and rem <= lead and key not in warned:
                    warned.add(key)
                    sys.stderr.write(
                        f"[ml-orch-v2] WARNING: run {run} approaching stop_by ({rem:.0f}s remaining)\n"
                    )
                    sys.stderr.flush()
                auto_ext_enabled = (
                    spec.auto_extend_s > 0
                    and spec.auto_extend_max_s > 0
                    and drow is not None
                    and policy(self.db.one(GRANT, drow["grant_id"])).allow_extension
                    and getattr(self.compute.get(drow["provider_id"]), "supports_extension", True)
                )
                ready_to_wake = (
                    exit_on_deadline_warning
                    and not extended
                    and lead > 0
                    and rem <= lead
                    and (not auto_ext_enabled or rem <= spec.auto_extend_lead_s)
                )
                if ready_to_wake:
                    return {
                        **self.status(run),
                        "deadline_warning": True,
                        "remaining_s": round(rem, 1),
                        "next": "extend",
                    }
            if status["phase"] == "ended" and not status["recovery_pending"]:
                child = self.evaluate_auto_resume(run)
                if not child:
                    return status
                if child.get("run"):
                    run = child["run"]
                    continue
            time.sleep(self.poll_delay(interval, runs=(run,)))

    def _unbound(self, run: str) -> bool:
        return bool(
            self.db.rows(
                "SELECT 1 FROM run_acquisitions WHERE run_id=? AND active_task_lease_id IS NULL", run
            )
        )

    @scoped
    def logs(self, run: str, tail_bytes: int = 65536) -> Json:
        if tail_bytes < 0:
            raise OrchError("tail bytes must be nonnegative")
        if self._unbound(run):
            return {"tail": "", "log_gap": False}
        t = self.db.one(TASK, run)
        if t["phase"] != "ended":
            sync(
                self.db,
                self.storage,
                self.db.one(DEV, t["device_lease_id"]),
                self.diag,
                clock=self.clock,
            )
            t = self.db.one(TASK, run)
        data: Json = json.loads(t["status_json"] or "{}")
        if t["receipt_ref"]:
            data = json.loads(self.fetch(run, t["receipt_ref"]))
        data.pop("diag", None)
        data.pop("diag_seq", None)
        for key in tuple(data):
            if key == "deadline_probe" or key.startswith("probe_"):
                data.pop(key)
        tail = data.get("tail", "").encode()
        data["tail"] = tail[max(0, len(tail) - tail_bytes) :].decode(errors="ignore")
        data["log_gap"] = bool(t["log_gap"])
        return data

    def _artifact(self, run: str, ref: str) -> tuple[StorageService, str, str]:
        t = self.db.one(TASK, run)
        a = self.db.one(
            "SELECT * FROM artifacts WHERE artifact_ref=? AND producer_task_lease_id=?",
            ref,
            t["task_lease_id"],
        )
        service, uri = self.storage.locate(a["uri"])
        if service.storage_id != a["storage_id"]:
            raise ReadOnlyViolationError(uri)
        return service, uri, a["sha256"]

    @scoped
    def fetch_to(self, run: str, ref: str, dest: Path, *, exclusive: bool = False) -> int:
        service, uri, expected = self._artifact(run, ref)
        # Verify in the destination filesystem before publishing. link() is no-clobber.
        with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            if service.download_to(uri, partial) != expected:
                raise OrchError("digest mismatch")
            size = partial.stat().st_size
            if exclusive:
                os.link(partial, dest)
            else:
                partial.replace(dest)
            return size
        finally:
            partial.unlink(missing_ok=True)

    def fetch(self, run: str, ref: str) -> bytes:
        service, uri, expected = self._artifact(run, ref)
        data = service.read_small(uri)
        if hashlib.sha256(data).hexdigest() != expected:
            raise OrchError("digest mismatch")
        return data
