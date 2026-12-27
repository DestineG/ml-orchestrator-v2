"""Bounded, best-effort local telemetry. No log messages or exception text."""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from subprocess import TimeoutExpired
from typing import Any, Concatenate

from . import acquisition
from .agent.node_agent import elapsed, lock_agent
from .db import Database
from .types import BudgetExceeded, Json

LEVELS = ("OFF", "ERROR", "WARN", "INFO", "DEBUG")
OPS = (  # noqa: SIM905
    "health_check seal plan admit dispatch reconcile release colab autodl rclone ssh ssh_control sbatch squeue "
    "scancel srun oauth status terminal download verify launch run checkpoint outputs finalize http"
).split()
CODES = (  # noqa: SIM905
    "UNHEALTHY HANDOFF_RETRY IO TIMEOUT EXIT INVALID RETRY FAILED MISSING CAPACITY_UNAVAILABLE "
    "PENDING_VERIFY BUDGET_EXCEEDED BALANCE_BELOW_FLOOR CONCURRENCY_LIMIT READ_ONLY_VIOLATION "
    "PROVIDER_RATE_LIMITED HARDWARE_INELIGIBLE PROVIDER_AUTH_ERROR WARM_DEVICE_UNAVAILABLE "
    "NO_COMPATIBLE_ACCESS TRANSIENT_IO BOOTSTRAP_FAILED"
).split()
NUMBERS = "v ts generation seq diag_seq attempt retry duration_ms bytes acked_bytes files rc http_status backoff_ms release_confirm_ms dropped_events".split()  # noqa: SIM905
ENUMS = {"op": OPS, "error_code": CODES, "level": LEVELS, "side": ("node", "master")}
GROUPS = {
    "phases_ms": "download verify run outputs finalize",
    "transfer": (
        "download_bytes upload_bytes retry_bytes retries goodput_mib_s cache_hits cache_hit_bytes "
        "cache_fast_hits cache_rehash_bytes cache_invalidations diagnostic_gaps"
    ),
    "checkpoint": "committed superseded max_upload_ms max_stall_ms",
    "http": "success resume auth missing range throttle server other",
}
_active: ContextVar[Diagnostics | None] = ContextVar("active", default=None)
_context: ContextVar[Json] = ContextVar("context")


def level(value: str) -> str:
    if value.upper() not in LEVELS:
        raise ValueError("invalid diagnostic level")
    return value.upper()


def numbers(data: Json, keys: list[str]) -> Json:
    return {
        k: v
        for k in keys
        if isinstance(v := data.get(k), (int, float)) and not isinstance(v, bool) and abs(v) < 2**63
    }


def clean(data: Json) -> Json:
    out = numbers(data, NUMBERS)
    for k, allowed in ENUMS.items():
        if data.get(k) in allowed:
            out[k] = data[k]
    for key, prefix in (("run", "r"), ("task", "t"), ("device", "d"), ("trace_id", "")):
        if isinstance(value := data.get(key), str) and re.fullmatch(prefix + "[a-f0-9]{20}", value):
            out[key] = value
    for key, fields in GROUPS.items():
        if isinstance(group := data.get(key), dict):
            out[key] = numbers(group, fields.split())
    if isinstance(box := data.get("black_box"), list):
        out["black_box"] = [
            clean({k: row.get(k) for k in ("op", "rc", "error_code", "http_status", "bytes")})
            for row in box[-16:]
            if isinstance(row, dict)
        ]
    return out


class Diagnostics:
    def __init__(self, root: Path, config: Json, override: str | None = None):
        self.directory = root / "diag"
        self.default = level(override or os.getenv("ML_ORCH_DIAG_LEVEL") or config.get("level", "INFO"))
        self.max_bytes = max(1, int(float(config.get("max_file_mib", 8)) * 1048576))
        self.backups = max(0, int(config.get("backup_count", 4)))
        self.dropped_events = 0

    @property
    def capture_level(self) -> str:
        return str(_context.get({})["capture"]) if _active.get() is self else self.default

    @contextmanager
    def scope(self, override: str | None = None, **ids: Any) -> Iterator[None]:
        ctx = _context.get({}) if _active.get() is self else {"trace_id": secrets.token_hex(10)}
        token = _context.set(ctx | ids | {"capture": level(override or self.capture_level)})
        previous = _active.set(self)
        try:
            yield
        finally:
            _active.reset(previous)
            _context.reset(token)

    def file(self, n: int) -> Path:
        return self.directory / ("orch.jsonl" + (f".{n}" if n else ""))

    def emit(self, op: str, severity: str = "INFO", **fields: Any) -> None:
        try:
            if op not in OPS or not 0 < LEVELS.index(severity) <= LEVELS.index(self.capture_level):
                return
            ctx = _context.get({}) if _active.get() is self else {}
            side = "node" if op in ("status", "terminal") else "master"
            fields.update(
                v=1, ts=time.time(), level=severity, op=op, side=side, dropped_events=self.dropped_events
            )
            record = clean(ctx | fields)
            data = (json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n").encode()
            self.directory.mkdir(mode=0o700, exist_ok=True)
            if os.name != "nt":
                self.directory.chmod(0o700)
            fd = os.open(self.directory / ".lock", os.O_CREAT | os.O_RDWR, 0o600)
            with os.fdopen(fd, "r+b") as lock:
                lock_agent(lock.fileno())
                path = self.file(0)
                if path.exists() and path.stat().st_size + len(data) > self.max_bytes:
                    for i in reversed(range(self.backups)):
                        if self.file(i).exists():
                            self.file(i).replace(self.file(i + 1))
                    if not self.backups:
                        path.unlink()
                fd = os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
                with os.fdopen(fd, "ab") as stream:
                    if hasattr(os, "fchmod"):
                        os.fchmod(fd, 0o600)
                    stream.write(data)
        except Exception:  # noqa: BLE001 - diagnostics must never veto a business operation
            self.dropped_events += 1

    def records(self) -> Iterator[Json]:
        for i in reversed(range(self.backups + 1)):
            with suppress(OSError), self.file(i).open("rb") as stream:
                for line in stream:
                    with suppress(ValueError, RecursionError):
                        if isinstance(row := json.loads(line), dict):
                            yield clean(row)

    def diagnose(
        self, db: Database, run: str, min_level: str = "DEBUG", op: str | None = None, limit: int = 50
    ) -> Json:
        threshold = LEVELS.index(level(min_level))
        if limit < 0:
            raise ValueError("negative limit")
        if db.rows(
            "SELECT 1 FROM run_acquisitions WHERE run_id=? AND active_task_lease_id IS NULL", run
        ):
            prior_tasks = db.rows(
                """SELECT t.task_lease_id,t.device_lease_id,t.generation,e.payload_json
                FROM task_leases t
                LEFT JOIN events e ON e.task_lease_id=t.task_lease_id AND e.event_type='dispatch'
                WHERE t.run_id=? ORDER BY t.attempt_no""",
                run,
            )
            # A rolled-back warm bind must not match unrelated records that
            # also lack both a device and a generation.
            devices = {
                (t["device_lease_id"], t["generation"])
                for t in prior_tasks
                if t["device_lease_id"] is not None
            }
            queue_records: deque[Json] = deque(maxlen=min(limit, 500))
            count = 0
            dropped = self.dropped_events
            for row in self.records():
                device = row.get("device"), row.get("generation")
                if row.get("run") != run and device not in devices:
                    continue
                dropped = max(dropped, row.get("dropped_events", 0))
                if (not op or row.get("op") == op) and row.get("level") in LEVELS[1 : threshold + 1]:
                    count += 1
                    queue_records.append(row)
            return dict(
                run=run,
                capture_level=self.capture_level,
                **{k: {} for k in GROUPS},
                retries=0,
                dropped_events=dropped,
                dropped_audit_events=db.dropped_events,
                diagnostic_gap=False,
                records=list(queue_records),
                truncated=count > len(queue_records),
                device_released=bool(db.one(acquisition.RELEASED, run)["released"]),
            )
        tasks = db.rows(
            """SELECT t.task_lease_id,t.device_lease_id,t.generation,t.receipt_ref,d.device_released,
            e.payload_json FROM task_leases t JOIN device_leases d USING(device_lease_id)
            LEFT JOIN events e ON e.task_lease_id=t.task_lease_id AND e.event_type='dispatch'
            WHERE t.run_id=? ORDER BY t.attempt_no""",
            run,
        )
        if not tasks:
            raise ValueError("unknown run")
        dispatch = json.loads(tasks[-1]["payload_json"] or "{}")
        capture = dispatch.get("capture_level")
        traces = {json.loads(t["payload_json"] or "{}").get("trace_id") for t in tasks} - {None}
        devices = {(t["device_lease_id"], t["generation"]) for t in tasks}
        records: deque[Json] = deque(maxlen=min(limit, 500))
        count = 0
        summary: Json = {}
        dropped = self.dropped_events
        for row in self.records():
            linked = row.get("trace_id") in traces and "run" not in row and "device" not in row
            device = row.get("device"), row.get("generation")
            if not linked and row.get("run") != run and device not in devices:
                continue
            dropped = max(dropped, row.get("dropped_events", 0))
            if row.get("task") == tasks[-1]["task_lease_id"] and row.get("diag_seq", 0) > summary.get(
                "diag_seq", 0
            ):
                summary = row
            if (not op or row.get("op") == op) and row.get("level") in LEVELS[1 : threshold + 1]:
                count += 1
                records.append(row)
        return dict(
            run=run,
            capture_level=capture if capture in LEVELS else self.capture_level,
            **{k: summary.get(k, {}) for k in GROUPS},
            retries=summary.get("transfer", {}).get("retries", 0),
            dropped_events=dropped,
            dropped_audit_events=db.dropped_events,
            diagnostic_gap=not tasks[-1]["receipt_ref"]
            or bool(summary.get("transfer", {}).get("diagnostic_gaps")),
            records=list(records),
            truncated=count > len(records),
            device_released=all(t["device_released"] for t in tasks),
        )


def scoped[**P, T](fn: Callable[Concatenate[Any, P], T]) -> Callable[Concatenate[Any, P], T]:
    @wraps(fn)
    def wrapper(self: Any, /, *args: P.args, **kwargs: P.kwargs) -> T:
        with self.diag.scope():
            try:
                return fn(self, *args, **kwargs)
            except BudgetExceeded as exc:
                self.diag.emit("admit", "WARN", error_code=exc.code)
                raise

    return wrapper


@contextmanager
def span(op: str, **fields: Any) -> Iterator[Json]:
    start = time.monotonic()
    try:
        yield fields
    except Exception as exc:
        fields.setdefault("rc", -1)
        code = getattr(exc, "code", None)
        fallback = "TIMEOUT" if isinstance(exc, (TimeoutError, TimeoutExpired)) else "IO"
        fields["error_code"] = code if code in CODES else fallback
        raise
    finally:
        if diag := _active.get():
            if fields.get("rc") and "error_code" not in fields:
                fields["error_code"] = "EXIT"
            severity = "ERROR" if "error_code" in fields else "INFO"
            diag.emit(op, severity, duration_ms=elapsed(start), **fields)


def trace_id() -> str | None:
    return _context.get({}).get("trace_id")
