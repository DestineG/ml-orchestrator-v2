"""Import immutable task evidence. Never trust an agent-supplied storage path."""

import hashlib
import http.client
import json
import math
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from . import recovery
from .adapters.registry import StorageRegistry
from .adapters.storage_gdrive import RemoteObjectNotFoundError
from .agent.node_agent import redact
from .db import Database
from .diagnostics import GROUPS, Diagnostics
from .protocols import SMALL, GuardedStorage, component, join_uri, tree_parts
from .types import Json

TASK = """SELECT t.*,d.stop_by,g.managed_output_prefix,g.readonly_roots_json FROM task_leases t
JOIN device_leases d USING(device_lease_id,generation)
JOIN grants g ON g.grant_id=t.grant_id WHERE d.grant_id=t.grant_id """
FENCE = " AND t.device_lease_id=? AND t.generation=?"
ACTIVE = TASK + FENCE + " AND NOT d.release_requested AND NOT t.token_revoked AND t.phase!='ended'"
DEADLINE = (
    TASK
    + """ AND d.release_reason='DEADLINE' AND d.device_released
AND t.phase='ended' AND t.task_result='lost' AND t.reason_code='DEADLINE'
AND NOT t.stop_requested AND t.token_revoked AND g.status!='revoked'
AND json_extract(t.status_json,'$.deadline_probe') IS NULL
AND coalesce(json_extract(t.status_json,'$.probe_state'),'pending')='pending'"""
)


PROBE_SECONDS = 12.0
PROBE_WINDOW = 60.0
PROBE_ATTEMPTS = 3


@contextmanager
def _storage_io(driver: str) -> Iterator[None]:
    """Only a confirmed missing Drive object is evidence of absence."""
    try:
        yield
    except FileNotFoundError as exc:
        if driver == "gdrive" and not isinstance(exc, RemoteObjectNotFoundError):
            raise OSError("Drive control plane unavailable") from exc
        raise


def _valid_terminal(doc: Json) -> bool:
    if "exit_code" not in doc:
        return False
    code = doc["exit_code"]
    if "trainer_started" not in doc and "failure_phase" not in doc:
        return type(code) is int  # Legacy receipt.
    started = doc.get("trainer_started")
    phase = doc.get("failure_phase")
    if type(started) is not bool or "failure_phase" not in doc:
        return False
    if phase is None:
        return started and type(code) is int
    if phase in ("download", "launch"):
        return not started and code is None
    return bool(phase == "run" and started and code is None)


def arm_recovery(c: sqlite3.Connection, did: str, gen: int) -> None:
    """Record eligibility. A sibling may still block all storage I/O."""
    task = c.execute(DEADLINE + FENCE, (did, gen)).fetchone()
    if task:
        c.execute(
            """UPDATE task_leases SET status_json=json_set(coalesce(status_json,'{}'),
            '$.probe_state','pending') WHERE task_lease_id=?""",
            (task["task_lease_id"],),
        )


def probe_delay(db: Database, now: float, interval: float) -> float:
    # A claim can outlive its controller. Wake up for either its release or the
    # final expiry. Explicit reconciles may retry sooner than the normal poll.
    row = db.one(
        """SELECT min(min(coalesce(json_extract(status_json,'$.probe_until'),
        json_extract(status_json,'$.probe_next'),?),
        coalesce(json_extract(status_json,'$.probe_expires'),?))) AS wake
        FROM ("""
        + DEADLINE
        + ")",
        now + 1,
        now + PROBE_WINDOW,
    )
    return interval if row["wake"] is None else min(interval, max(0.0, row["wake"] - now))


def recovery_pending(t: Json | sqlite3.Row) -> bool:
    if t["reason_code"] != "DEADLINE" or t["task_result"] != "lost" or t["stop_requested"]:
        return False
    status = json.loads(t["status_json"] or "{}")
    # Only a committed decision can make the failed task retryable.
    return status.get("deadline_probe") is None and status.get("probe_state", "pending") == "pending"


def classify(t: sqlite3.Row | Json, state: str, outputs: Json) -> tuple[str, str | None]:
    memory = json.loads(t["telemetry_json"] or "{}")
    kills = memory.get("oom_kill") if isinstance(memory, dict) else None
    if t["exit_code"] in (-9, 137) and type(kills) is int and kills > (t["oom_kill_baseline"] or 0):
        return "failed", "OOM"
    if state in ("lost", "oom") or not t["receipt_ref"]:
        return "lost", "OOM" if state == "oom" else "AGENT_LOST"
    if t["stop_requested"]:
        return "stopped", "STOP"
    if t["exit_code"] is None:
        phase = json.loads(t["status_json"] or "{}").get("failure_phase")
        if phase in ("download", "launch", "run"):
            return "failed", f"{phase.upper()}_FAILED"
        return "lost", "AGENT_LOST"
    if t["exit_code"] != 0:
        return "failed", "EXIT_NONZERO"
    if set(json.loads(t["spec_json"])["required_outputs"]) - outputs.keys():
        return "failed", "MISSING_OUTPUT"
    return "succeeded", None


def recover_deadlines(
    db: Database, stores: StorageRegistry, diag: Diagnostics, *, allow_io: bool = True
) -> None:
    if not allow_io:
        return
    # A claim expires even if its controller dies. Only a definitive outcome or
    # exhausted retry window seals the probe. Storage I/O is outside SQLite.
    for task in db.rows(DEADLINE):
        key = task["device_lease_id"], task["generation"]
        tid = task["task_lease_id"]
        with db.transaction() as c:
            live = c.execute(DEADLINE + FENCE, key).fetchone()
            if not live or live["task_lease_id"] != tid:
                continue
            status = json.loads(live["status_json"] or "{}")
            now = time.time()
            # Start the window with the first I/O claim, including legacy untried probes.
            if not status.get("probe_count"):
                status["probe_expires"] = now + PROBE_WINDOW
            expires = status["probe_expires"]
            budget = min(PROBE_SECONDS, expires - now)
            if budget > 0 and status.get("probe_until", 0) > now:
                continue
            attempt = status.get("probe_count", 0) + 1
            status.pop("probe_next", None)
            if attempt > PROBE_ATTEMPTS or budget <= 0:
                status.pop("probe_until", None)
                status["probe_state"] = "expired"
            else:
                status.update(probe_state="pending", probe_count=attempt, probe_until=now + budget + 1)
            c.execute(
                "UPDATE task_leases SET status_json=? WHERE task_lease_id=?", (json.dumps(status), tid)
            )
        if status["probe_state"] == "expired":
            continue
        db.event("deadline_probe", task, attempt=attempt)
        outcome = "invalid"
        try:
            if sync(db, stores, task, diag, recover_by=time.monotonic() + budget, probe_attempt=attempt):
                continue
        except Exception as exc:  # noqa: BLE001 - never undo confirmed release
            if isinstance(exc, FileNotFoundError):
                outcome = "missing"
            elif isinstance(exc, (OSError, http.client.HTTPException, sqlite3.OperationalError)):
                outcome = "pending" if attempt < PROBE_ATTEMPTS and time.time() < expires else "expired"
            db.event("deadline_probe_error", task, error=type(exc).__name__)
        with db.transaction() as c:
            live = c.execute(DEADLINE + FENCE, key).fetchone()
            if not live or live["task_lease_id"] != tid:
                continue
            status = json.loads(live["status_json"])
            if status.get("probe_count") != attempt:
                continue
            status.pop("probe_until", None)
            status["probe_state"] = outcome
            if outcome == "pending":
                status["probe_next"] = time.time() + 1
            c.execute(
                "UPDATE task_leases SET status_json=? WHERE task_lease_id=?", (json.dumps(status), tid)
            )


def sync(
    db: Database,
    stores: StorageRegistry,
    d: Json,
    diag: Diagnostics | None = None,
    *,
    recover_by: float | None = None,
    probe_attempt: int | None = None,
    clock: Callable[[], float] | None = None,
) -> bool:
    key = d["device_lease_id"], d["generation"]
    query = ACTIVE if recover_by is None else DEADLINE + FENCE
    rows = db.rows(query, *key)
    if not rows:
        return False
    t = rows[0]
    tid = t["task_lease_id"]
    fence = f"{key[0]}:{key[1]}:{tid}"
    prefix = t["managed_output_prefix"]
    service, base = stores.locate(prefix)
    ns = join_uri(base, tid)
    roots = [str(stores.resolve(r)) for r in json.loads(t["readonly_roots_json"])]
    guard = GuardedStorage(service, base, roots)
    guard.writable(ns)

    def read(name: str) -> tuple[Json, bytes]:
        try:
            with _storage_io(service.driver):
                data = service.read_small(guard.writable(join_uri(ns, name + ".json")))
        except FileNotFoundError:
            if recover_by is not None and name == "terminal":
                raise
            return {}, b""
        doc = json.loads(data)
        if not isinstance(doc, dict) or doc.get("fence") != fence:
            return {}, b""
        if name == "terminal" and not _valid_terminal(doc):
            raise ValueError("invalid terminal exit evidence")
        return doc, data

    def checkpoint(doc: Json) -> Json:
        latest: Json = doc.get("latest_ckpt") or {}
        try:
            pointer, _ = read("latest")
        except (OSError, ValueError, http.client.HTTPException):
            if "exit_code" not in doc:
                raise
            return latest
        seq = pointer.get("seq")
        if type(seq) is int and seq > latest.get("seq", 0):
            return pointer
        return latest

    if recover_by is None:
        doc, body = read("terminal")
    else:
        if tid != d["task_lease_id"]:
            return False
        # Only the caller can commit. A slow storage read can never mutate the
        # ledger after the bounded collection window.
        verified: Future[tuple[Json, bytes, Json] | None] = Future()

        def collect() -> tuple[Json, bytes, Json] | None:
            receipt, raw = read("terminal")
            if (
                not receipt
                or not (t["created_at"] <= float(receipt["ts"]) <= t["stop_by"])
                or receipt.get("phase", "ended") != "ended"
            ):
                return None
            sha = hashlib.sha256(raw).hexdigest()
            if (
                t["receipt_ref"]
                and t["receipt_ref"]
                != "ref:" + hashlib.sha256(f"{fence}/receipt/1/{sha}".encode()).hexdigest()
            ):
                return None
            objects: list[tuple[str, Json]] = []
            if service.driver == "posix":
                objects.append(("terminal.json", {"size_bytes": len(raw), "sha256": sha}))
            for output in receipt.get("outputs", []):
                objects.append(("out-" + component(output["name"]), output))
            if time.monotonic() >= recover_by:
                raise TimeoutError()
            last = checkpoint(receipt)
            if last:
                objects.append((f"ckpt-{int(last['seq'])}", last))
            for filename, item in objects:
                if time.monotonic() >= recover_by:
                    raise TimeoutError()
                uri = guard.writable(join_uri(ns, filename))
                with _storage_io(service.driver):
                    meta = service.stat(uri)
                object_id = item.get("file_id") or item.get("object_id") or ""
                if meta.size_bytes != item["size_bytes"] or meta.file_id != object_id:
                    return None
                if service.driver == "posix" and Path(uri).stat().st_mtime > t["stop_by"]:
                    return None
                digest = meta.sha256
                if not digest and meta.md5 and item.get("md5"):
                    if (
                        not re.fullmatch("[0-9a-f]{32}", meta.md5.lower())
                        or meta.md5.lower() != item["md5"].lower()
                    ):
                        return None
                    continue
                if not digest:
                    if not 0 <= meta.size_bytes <= SMALL:
                        return None
                    if time.monotonic() >= recover_by:
                        raise TimeoutError()
                    with TemporaryDirectory() as temp, _storage_io(service.driver):
                        digest = service.download_to(uri, Path(temp) / "object")
                if digest != item["sha256"]:
                    return None
            return receipt, raw, last

        def verify() -> None:
            try:
                verified.set_result(collect())
            except Exception as exc:  # noqa: BLE001 - propagate to waiting controller
                verified.set_exception(exc)

        threading.Thread(target=verify, daemon=True).start()
        result = verified.result(timeout=max(0, recover_by - time.monotonic()))
        if not result:
            return False
        doc, body, latest = result
    terminal = bool(doc)
    if not terminal:
        doc, _ = read("status")
    if recover_by is None:
        latest = checkpoint(doc)
    if not doc and not latest:
        return False
    spec = json.loads(t["spec_json"])
    # Stamp receipt after all storage reads, including the checkpoint pointer.
    now = time.time() if clock is None else clock()
    sample: Json = {}
    with db.transaction() as c:
        if recover_by is not None and time.monotonic() >= recover_by:
            raise TimeoutError()
        live = c.execute(query, key).fetchone()
        if not live or live["task_lease_id"] != tid:
            return False
        if recover_by is not None:
            claim = json.loads(live["status_json"])
            if claim["probe_count"] != probe_attempt or time.time() >= claim["probe_expires"]:
                raise TimeoutError()
        c.execute(
            """UPDATE device_leases SET creation_state='OBSERVED'
                    WHERE device_lease_id=? AND generation=? AND creation_state!='OBSERVED'""",
            key,
        )

        def record(kind: str, seq: int, filename: str, item: Json) -> str:
            uri = join_uri(prefix, tid, filename)
            sha = item["sha256"]
            if len(sha) != 64 or int(sha, 16) < 0:
                raise ValueError("invalid digest")
            ref = "ref:" + hashlib.sha256(f"{fence}/{kind}/{seq}/{sha}".encode()).hexdigest()
            meta = {k: item[k] for k in ("name", "file_id", "md5") if k in item}
            if live["receipt_ref"] and kind != "checkpoint":
                if not c.execute(
                    "SELECT 1 FROM artifacts WHERE artifact_ref=? AND producer_task_lease_id=?",
                    (ref, tid),
                ).fetchone():
                    raise ValueError("receipt identity mismatch")
                return ref
            c.execute(
                """INSERT INTO artifacts(artifact_ref,storage_id,uri,kind,sha256,size_bytes,producer_task_lease_id,seq,meta_json,created_at)
                VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (
                    ref,
                    service.storage_id,
                    uri,
                    kind,
                    sha,
                    item["size_bytes"],
                    tid,
                    seq,
                    json.dumps(meta),
                    now,
                ),
            )
            return ref

        if latest:
            seq = latest["seq"]
            if type(seq) != int or not 0 < seq < 2**63 or int(component(latest["name"])) != seq:
                raise ValueError("invalid checkpoint sequence")
            highest = c.execute(
                "SELECT coalesce(max(seq),0) FROM artifacts WHERE producer_task_lease_id=? AND kind='checkpoint'",
                (tid,),
            ).fetchone()[0]
            if seq > highest:
                ref = record("checkpoint", seq, f"ckpt-{seq}", latest)
                c.execute(
                    """UPDATE task_leases SET latest_ckpt_ref=?,checkpoint_gc_seq=?
                              WHERE task_lease_id=?""",
                    (ref, seq, tid),
                )
        if live["receipt_ref"] and recover_by is None:
            return True
        if doc:
            ts = float(doc["ts"])
            if not math.isfinite(ts):
                raise ValueError("invalid heartbeat")
            if terminal or live["remote_ts"] is None or ts > live["remote_ts"]:
                status: Json = {"tail": redact(doc.get("tail", ""))}
                if terminal and "trainer_started" in doc:
                    status.update(
                        trainer_started=doc["trainer_started"], failure_phase=doc["failure_phase"]
                    )
                if recover_by is not None:
                    status.update(
                        probe_state="verified",
                        probe_expires=claim["probe_expires"],
                        probe_count=probe_attempt,
                    )
                previous = json.loads(live["status_json"] or "{}").get("diag_seq", 0)
                metrics = doc.get("diag")
                if (
                    isinstance(metrics, dict)
                    and type(seq_no := metrics.get("diag_seq")) is int
                    and previous < seq_no < 2**63
                ):
                    previous = seq_no
                    sample = {k: metrics[k] for k in (*GROUPS, "black_box", "diag_seq") if k in metrics}
                if previous:
                    status["diag_seq"] = previous
                # Warm adoption checks remote_ts separately for stale evidence.
                c.execute(
                    """UPDATE task_leases SET last_heartbeat_at=?,remote_ts=?,telemetry_json=?,
                  oom_kill_baseline=coalesce(oom_kill_baseline,?), status_json=? WHERE task_lease_id=?""",
                    (
                        now,
                        ts,
                        json.dumps(doc.get("memory", {})),
                        doc.get("oom_kill_baseline", doc.get("memory", {}).get("oom_kill")),
                        json.dumps(status),
                        tid,
                    ),
                )
        if terminal:
            outputs = {}
            for output in doc.get("outputs", []):
                name = component(output["name"])
                i = spec["required_outputs"].index(name) + 1
                outputs[name] = record("output", i, "out-" + name, output)
            receipt = record(
                "receipt",
                1,
                "terminal.json",
                {"sha256": hashlib.sha256(body).hexdigest(), "size_bytes": len(body)},
            )
            if recover_by is not None:
                current = dict(
                    c.execute("SELECT * FROM task_leases WHERE task_lease_id=?", (tid,)).fetchone()
                )
                current.update(receipt_ref=receipt, exit_code=doc["exit_code"])
                result_code, reason = classify(current, "finished", outputs)
                c.execute(
                    """UPDATE task_leases SET receipt_ref=?,exit_code=?,log_gap=?,task_result=?,
                    reason_code=?,outputs_json=? WHERE task_lease_id=?""",
                    (
                        receipt,
                        doc["exit_code"],
                        bool(doc.get("log_gap", True)),
                        result_code,
                        reason,
                        json.dumps(outputs),
                        tid,
                    ),
                )
                device = c.execute(
                    "SELECT * FROM device_leases WHERE device_lease_id=?", (current["device_lease_id"],)
                ).fetchone()
                recovery.record(c, current, device, result_code, reason, now)
                resolved = outputs.copy()
                if current["latest_ckpt_ref"]:
                    resolved["checkpoint"] = current["latest_ckpt_ref"]
                c.execute(
                    """UPDATE workflow_nodes SET status=?,resolved_outputs_json=?,updated_at=?
                    WHERE active_task_lease_id=? AND active_run_id=? AND status IN ('running','failed')""",
                    (
                        "running"
                        if reason == "EXIT_NONZERO" and spec.get("auto_resume") == "progress"
                        else result_code,
                        json.dumps(resolved),
                        now,
                        tid,
                        t["run_id"],
                    ),
                )
            else:
                c.execute(
                    """UPDATE task_leases SET receipt_ref=?,exit_code=?,log_gap=?,phase='finalizing' WHERE task_lease_id=?""",
                    (receipt, doc["exit_code"], bool(doc.get("log_gap", True)), tid),
                )
    if sample and diag:
        failed = terminal and (
            doc["exit_code"] != 0
            or doc.get("log_gap")
            or len(doc.get("outputs", [])) < len(spec["required_outputs"])
        )
        severity = "ERROR" if failed else "WARN" if "black_box" in sample else "INFO"
        diag.emit(
            "terminal" if terminal else "status",
            severity,
            run=t["run_id"],
            device=key[0],
            generation=key[1],
            task=tid,
            **sample,
        )
    return terminal


def prune_checkpoints(db: Database, stores: StorageRegistry) -> None:
    # The watermark is a durable work item. It survives crashes, failed listings
    # and partial deletes, and cannot acknowledge a newer checkpoint by mistake.
    for task in db.rows("""SELECT t.*,g.managed_output_prefix,g.readonly_roots_json
        FROM task_leases t JOIN grants g USING(grant_id) WHERE checkpoint_gc_seq IS NOT NULL"""):
        try:
            _prune_task(db, stores, task)
        except Exception as exc:  # noqa: BLE001 - retry independently on next reconcile
            db.event("checkpoint_cleanup_pending", task, error=type(exc).__name__)


def _prune_task(db: Database, stores: StorageRegistry, task: Json) -> None:
    tid, high = task["task_lease_id"], task["checkpoint_gc_seq"]
    keep = json.loads(task["spec_json"]).get("checkpoint_keep", 3)
    service, base = stores.locate(task["managed_output_prefix"])
    roots = [str(stores.resolve(r)) for r in json.loads(task["readonly_roots_json"])]
    guard = GuardedStorage(service, base, roots)
    ns = guard.writable(join_uri(base, tid))
    sequences = {high}
    if high > keep:
        # Never expand range(1, high): the queue can supersede arbitrary sequences.
        if names := getattr(service, "checkpoint_names", None):
            files = names(ns)
        else:
            files = ("/".join(tree_parts(ns, obj.uri)) for obj in service.list_tree(ns))
        for filename in files:
            if re.fullmatch(r"ckpt-[1-9][0-9]{0,18}", filename) and (seq := int(filename[5:])) <= high:
                sequences.add(seq)
    with db.transaction() as c:
        rows = c.execute(
            """SELECT seq,pinned FROM artifacts WHERE producer_task_lease_id=?
                        AND kind='checkpoint' AND seq<=?""",
            (tid, high),
        ).fetchall()
        sequences.update(row["seq"] for row in rows)
        protected = {row["seq"] for row in rows if row["pinned"]}
        retire = set(sorted(sequences, reverse=True)[keep:]) - protected
        # Serialize retirement with dispatch pinning. A consumer can no longer
        # acquire these references once storage deletion becomes possible.
        c.executemany(
            """DELETE FROM artifacts WHERE producer_task_lease_id=? AND kind='checkpoint'
            AND seq=? AND NOT pinned""",
            [(tid, seq) for seq in retire],
        )
    failure = None
    for seq in sorted(retire):
        try:
            with _storage_io(service.driver):
                service.delete(guard.writable(join_uri(ns, f"ckpt-{seq}")))
        except FileNotFoundError:
            pass
        except (OSError, http.client.HTTPException) as exc:
            failure = exc
    if failure:
        raise failure
    with db.transaction() as c:
        c.execute(
            """UPDATE task_leases SET checkpoint_gc_seq=NULL
            WHERE task_lease_id=? AND checkpoint_gc_seq=?""",
            (tid, high),
        )
