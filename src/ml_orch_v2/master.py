"""Local control plane. All domains share one database, clock and adapter registry."""

import hashlib
import json
import math
import os
import random
import sqlite3
import sys
import threading
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, fields
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

from . import acquisition, planning, recovery, staging
from ._master_context import SyncFn
from .adapters.compute_colab import ColabAdapter
from .adapters.registry import StorageRegistry, protect_pinned_instances, settings, storages, targets
from .db import Database
from .diagnostics import Diagnostics, scoped, span
from .observations import recovery_pending, sync
from .planning import policy
from .protocols import (
    ComputeAdapter,
    GuardedStorage,
    StorageService,
    canonical,
    join_uri,
)
from .reconciler import ReconcilerMixin
from .scheduler import SchedulerMixin, _balance_bound, retry_root, retry_usage
from .staging import ArtifactRow
from .teardown import (
    DEV,
    GRANT,
    TASK,
    ProbeExpired,
    TeardownMixin,
    bounded_probe,
    renewal_pending,
    retire_unstarted,
    retirement,
    settle_expired_create,
)
from .types import (
    MAX_RECEIPT_GRACE_S,
    ComputeCapabilities,
    Grant,
    GrantPolicy,
    Json,
    NoCompatibleAccess,
    OrchError,
    ReadOnlyViolationError,
    StaleLease,
    TaskSpec,
)

__all__ = [
    "DEV",
    "GRANT",
    "TASK",
    "LocalMaster",
    "ProbeExpired",
    "_balance_bound",
    "bounded_probe",
    "costs",
    "ranked",
    "retire_unstarted",
    "retirement",
    "retry_root",
    "retry_usage",
    "settle_expired_create",
    "sync",
    "time",
    "validate_code_root_command",
]

costs = planning.costs
ranked = planning.ranked
validate_code_root_command = staging.validate_code_root_command


class LocalMaster(SchedulerMixin, ReconcilerMixin, TeardownMixin):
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
        self._wallets = planning.WalletQuotes(self.db)
        self.diag = Diagnostics(self.root, config.get("diagnostics", {}), diag_level)
        if poll_interval_s is None:
            poll_interval_s = master.get("poll_interval_s", 5.0)
        if poll_interval_s is None or not math.isfinite(poll_interval_s) or poll_interval_s <= 0:
            raise OrchError("invalid poll interval")
        self.poll_interval_s = poll_interval_s
        self.compute = (
            compute
            if compute is not None
            else targets(self.root / "slots", config, state_root=self.root)
        )
        if compute is not None:
            protect_pinned_instances(self.compute, autodl_root=self.root / "slots" / "autodl")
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

    @property
    def _sync_fn(self) -> SyncFn:
        # Resolve the facade's observation hook for each reconcile pass.
        return sync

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
        return staging.prepare_inputs(data, g, self.storage, self.seal, self.seal_trees)

    @scoped
    def seal_trees(self, paths: list[str] | tuple[str, ...], grant_id: str) -> dict[str, list[str]]:
        start = monotonic()
        grant = self.db.one(GRANT, grant_id)
        result, rows = staging.collect_trees(paths, grant, self.storage)
        self._insert_artifacts(rows)
        if result:
            self.diag.emit(
                "seal",
                files=len(rows),
                bytes=sum(row[5] for row in rows),
                duration_ms=round((monotonic() - start) * 1000),
            )
        return result

    _artifact_row = staticmethod(staging.artifact_row)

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
        return staging.staged_files(self.storage, self.db, grant, spec)

    def access(
        self, grant: Json, files: tuple[Json, ...], tid: str, stop: float, caps: ComputeCapabilities
    ) -> Json:
        target_id, base, guard, services, groups = staging.access_groups(self.storage, grant, files)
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
        target_id, base, guard, services, groups = staging.access_groups(self.storage, grant, files)
        namespace = guard.writable(join_uri(base, "preflight"))
        for key, service in services.items():
            if not service.compatible(caps):
                raise NoCompatibleAccess(f"incompatible storage {key}")
            if key == target_id and (req_write := getattr(service, "require_write", None)):
                req_write()
            if pre := getattr(service, "preflight", None):
                pre(groups[key], namespace if key == target_id else None)

    def _bind_and_record_expiries(
        self,
        grant: Json,
        files: tuple[Json, ...],
        tid: str,
        stop: float,
        spec: TaskSpec,
        caps: ComputeCapabilities,
        did: str,
        gen: int,
    ) -> Json:
        if self._cancelled(did, gen, tid):
            raise StaleLease()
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
                    """UPDATE task_leases SET token_expiries_json=?1
                    WHERE task_lease_id=?2 AND device_lease_id=?3 AND generation=?4
                    AND phase='acquiring' AND NOT token_revoked AND NOT stop_requested
                    AND EXISTS (SELECT 1 FROM device_leases WHERE device_lease_id=?3 AND generation=?4
                        AND phase='acquiring' AND NOT release_requested AND NOT device_released)
                    AND EXISTS (SELECT 1 FROM run_acquisitions WHERE active_task_lease_id=?2
                        AND state='acquiring' AND NOT cancel_requested)""",
                    (json.dumps(expiries), tid, did, gen),
                )
        return access

    def diagnose(
        self, run: str, min_level: str = "DEBUG", op: str | None = None, limit: int = 50
    ) -> Json:
        return self.diag.diagnose(self.db, run, min_level, op, limit)

    def _acquisition_status(self, c: sqlite3.Connection, run: str, q: sqlite3.Row | None) -> Json:
        extra: Json = {
            "auto_resumed_to": None,
            "demoted_hardware": [],
            "acquisition_state": None,
            "acquire_by": None,
        }
        if q:
            grant = c.execute(GRANT, (q["grant_id"],)).fetchone()
            limits = policy(grant)
            if q["state"] in ("waiting_capacity", "acquiring", "pending_verify"):
                accounts = {
                    provider: getattr(self.compute.get(provider), "billing_account_id", None)
                    or "default"
                    for provider in json.loads(grant["allowed_compute_json"])
                }
                extra["provider_capacity_state"] = acquisition.capacity_status(
                    c, run, accounts, limits, self.clock()
                )
            demoted = recovery.demoted(q["hw_faults_json"], limits, self.clock())
            extra.update(
                acquisition_state=q["state"],
                acquire_by=q["acquire_by"],
                auto_resumed_to=q["auto_resumed_to"],
                demoted_hardware=sorted({h for _, h in demoted}),
            )
        return extra

    def status(self, run: str) -> Json:
        # A rejection ends T before the release proof is recorded. Read the Run
        # and its task in one snapshot so no waiter mistakes that T for a final result.
        with closing(self.db.connect()) as c:
            c.execute("BEGIN")
            q = c.execute(acquisition.RUN, (run,)).fetchone()
            task = c.execute(TASK, (run,)).fetchone()
            released = bool(c.execute(acquisition.RELEASED, (run,)).fetchone()[0])
            extra = self._acquisition_status(c, run, q)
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
        if t["phase"] == "running" and renewal_pending(self.root, t):
            extra["renewal_pending"] = True
        observed = json.loads(t["status_json"] or "{}")
        if "trainer_started" in observed:
            extra.update(
                trainer_started=observed["trainer_started"], failure_phase=observed.get("failure_phase")
            )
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
