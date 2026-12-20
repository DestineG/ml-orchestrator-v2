"""Loopback only. Each request is authorized against durable lease state."""

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from .agent.node_agent import redact
from .db import Database
from .protocols import GuardedStorage, StorageAdapter, UploadGuard, component, join_uri, staging
from .types import MAX_RECEIPT_GRACE_S, Json, OrchError, PutResult, StaleLease

BLOCK = 256 * 1024
AUTH = """SELECT t.*,d.stop_by,g.managed_output_prefix,g.readonly_roots_json
 FROM task_leases t JOIN device_leases d USING(device_lease_id,grant_id,generation)
 JOIN grants g USING(grant_id)
 WHERE t.device_lease_id=? AND t.generation=? AND t.task_lease_id=?
 AND NOT t.token_revoked AND NOT d.release_requested AND d.stop_by>?
 AND g.status='active' AND t.phase!='ended'"""


class Progress:
    def __init__(self, timeout: float):
        self.timeout = timeout
        self.high = 0
        self.last = time.monotonic()
        self.cancelled = False

    def remaining(self) -> float:
        left = self.timeout - (time.monotonic() - self.last)
        if self.cancelled or left <= 0:
            self.cancelled = True
            raise TimeoutError("UPLOAD_STALLED")
        return left

    def on_ack(self, count: int) -> None:
        self.remaining()
        if count > self.high:
            self.high, self.last = count, time.monotonic()


class TransferServer(ThreadingHTTPServer):
    request_queue_size = 64


class ScopedTransferProxy:
    def __init__(self, db: Database, storage: StorageAdapter):
        self.db, self.storage = db, storage
        # Serialize commits for a task without blocking streams, receipts or stops.
        self.checkpoints = [threading.Lock() for _ in range(64)]

        class Handler(Request):
            proxy = self

        self.server = TransferServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


class Request(BaseHTTPRequestHandler):
    proxy: ScopedTransferProxy
    protocol_version = "HTTP/1.1"

    streaming = False

    def handle(self) -> None:
        with suppress(ConnectionError):
            super().handle()

    def setup(self) -> None:
        self.request.settimeout(10)
        super().setup()

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def authorize(self, conn: sqlite3.Connection | None = None) -> Json:
        fence = self.headers.get("X-Lease-Fence", "").split(":")
        if len(fence) != 3:
            raise StaleLease()
        receipt = self.command == "POST" and urlsplit(self.path).path == "/v1/receipt"
        now = time.time()
        args = (*fence, now - (MAX_RECEIPT_GRACE_S if receipt else 0))
        rows = list(conn.execute(AUTH, args)) if conn else self.proxy.db.rows(AUTH, *args)
        auth = self.headers.get("Authorization", "")
        if (
            not rows
            or not auth.startswith("Bearer ")
            or not hmac.compare_digest(
                rows[0]["token_hash"] or "", hashlib.sha256(auth[7:].encode()).hexdigest()
            )
        ):
            raise StaleLease()
        if receipt and now >= rows[0]["stop_by"] + min(
            MAX_RECEIPT_GRACE_S, json.loads(rows[0]["spec_json"]).get("receipt_grace_s", 15)
        ):
            raise StaleLease()
        return dict(rows[0])

    def reply(self, status: int, **result: Any) -> None:
        if self.streaming:
            # The advertised body is now incomplete. Close without appending a second response.
            return
        body = json.dumps(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        with suppress(ConnectionError):
            self.end_headers()
            self.wfile.write(body)

    def handle_request(self) -> None:
        self.close_connection = True
        try:
            self.route()
        except StaleLease:
            self.reply(403, error=StaleLease.code)
        except TimeoutError:
            self.reply(504, error="UPLOAD_STALLED")
        except (ValueError, KeyError, TypeError, OrchError, IndexError):
            self.reply(400, error="INVALID_REQUEST")
        except (OSError, sqlite3.Error):
            self.reply(503, error="TRANSFER_FAILED")

    do_GET = do_POST = do_PUT = handle_request

    def route(self) -> None:
        task = self.authorize()
        spec = json.loads(task["spec_json"])
        tid = task["task_lease_id"]
        url = urlsplit(self.path)
        path = unquote(url.path)
        db = self.proxy.db
        if self.command == "GET" and path == "/v1/health":
            return self.reply(200, ok=True)
        if self.command == "GET" and path.startswith("/v1/in/"):
            ref = path[7:]
            if ref not in [spec["code"], spec["resume_from"], *spec["inputs"]]:
                raise StaleLease()
            item = db.one("SELECT * FROM artifacts WHERE artifact_ref=?", ref)
            source = iter(self.proxy.storage.get(item["uri"]))
            first = next(source, b"")
            if not first and item["size_bytes"]:
                raise OSError("empty input")
            self.authorize()
            self.request.settimeout(spec.get("input_stall_s", 120))
            self.streaming = True
            self.send_response(200)
            self.send_header("Content-Length", str(item["size_bytes"]))
            self.end_headers()
            checked_at = time.monotonic()
            for block in chain((first,), source):
                if time.monotonic() - checked_at >= 1.0:
                    self.authorize()
                    checked_at = time.monotonic()
                self.wfile.write(block)
            return

        def seen(conn: sqlite3.Connection) -> None:
            conn.execute(
                """UPDATE device_leases SET last_seen_at=max(coalesce(last_seen_at,0),?)
                WHERE device_lease_id=? AND generation=? AND NOT release_requested""",
                (time.time(), task["device_lease_id"], task["generation"]),
            )

        size = int(self.headers["Content-Length"])
        if size < 0:
            raise ValueError()
        if self.command == "POST":
            if size > 128 * 1024:
                return self.reply(413)
            self.connection.settimeout(3)
            body = self.rfile.read(size)
            value = json.loads(body)
            if not isinstance(value, dict) or len(body) != size:
                raise ValueError()
            if path == "/v1/heartbeat":
                with db.transaction() as conn:
                    task = self.authorize(conn)
                    seen(conn)
                    kills = value.get("oom_kill")
                    baseline = kills if type(kills) is int and 0 <= kills < 2**63 else 0
                    conn.execute(
                        "UPDATE task_leases SET oom_kill_baseline=CASE WHEN last_heartbeat_at IS NULL AND receipt_ref IS NULL THEN ? ELSE oom_kill_baseline END, "
                        "telemetry_json=CASE WHEN receipt_ref IS NULL THEN ? ELSE telemetry_json END,last_heartbeat_at=? "
                        "WHERE task_lease_id=?",
                        (baseline, body.decode(), time.time(), tid),
                    )
                return self.reply(
                    200,
                    stop=bool(task["stop_requested"]),
                    stop_by=task["stop_by"],
                    generation=task["generation"],
                )
            token = self.headers["Authorization"][7:]
            if path == "/v1/logs":
                text = value["text"]
                if not isinstance(text, str):
                    raise ValueError()
                with db.transaction() as conn:
                    self.authorize(conn)
                    seen(conn)
                db.event("logs", task, entry={"text": redact(text, token)})
                return self.reply(200)
            if path != "/v1/receipt" or not isinstance(value.get("exit_code"), int):
                raise ValueError()
            if "tail" in value:
                if not isinstance(value["tail"], str):
                    raise ValueError()
                value["tail"] = redact(value["tail"], token)
                body = json.dumps(value, ensure_ascii=False).encode()
                size = len(body)
            kind, name, seq = "receipt", "terminal.json", 1
        elif self.command == "PUT" and path.startswith("/v1/out/"):
            kind, name = path[8:].split("/")
            seq = int(parse_qs(url.query)["seq"][0])
            if kind != "checkpoint" and (kind != "output" or name not in spec["required_outputs"]):
                raise StaleLease()
            if not 0 < seq < 2**63:
                raise ValueError()
        else:
            raise ValueError()
        prefix = task["managed_output_prefix"]
        storage = GuardedStorage(self.proxy.storage, prefix, json.loads(task["readonly_roots_json"]))
        namespace = join_uri(prefix, tid)
        watch = Progress(spec["stall_timeout_s"])

        def blocks() -> Iterator[bytes]:
            remaining = size
            while remaining:
                self.connection.settimeout(watch.remaining())
                data = self.rfile.read(min(remaining, BLOCK))
                if not data:
                    raise ValueError("short read")
                self.authorize()
                yield data
                remaining -= len(data)
            watch.remaining()
            self.authorize()

        def check() -> None:
            if guard.cancel.is_set():
                raise TimeoutError("cancelled")
            watch.remaining()
            self.authorize()

        upload_id = secrets.token_hex(12)

        def acknowledge(count: int) -> None:
            watch.on_ack(count)
            with db.transaction() as conn:
                self.authorize(conn)
                seen(conn)
                conn.execute(
                    "UPDATE active_uploads SET expires_at=? WHERE upload_id=?",
                    (time.time() + watch.remaining(), upload_id),
                )

        guard = UploadGuard(acknowledge, check)

        def commit() -> Json:
            receipt = kind == "receipt"
            result = storage.put(
                namespace,
                kind,
                seq,
                component(name),
                [body] if receipt else blocks(),
                size,
                None if receipt else guard,
            )
            if not receipt:
                watch.remaining()
            if kind != "checkpoint":
                return record(result)
            locks = self.proxy.checkpoints
            with locks[hash(tid) % len(locks)]:
                guard.check()
                if guard.install:
                    guard.install()
                return record(result)

        def record(result: PutResult) -> Json:
            receipt = kind == "receipt"
            ref = "ref:" + secrets.token_hex(12)
            with db.transaction() as conn:
                current = self.authorize(conn)
                seen(conn)
                inserted = conn.execute(
                    """INSERT OR IGNORE INTO artifacts(artifact_ref,storage_id,uri,kind,
                    sha256,size_bytes,producer_task_lease_id,seq,created_at)
                    VALUES(?,?,?,?,?,?,?,?,?)""",
                    (
                        ref,
                        getattr(self.proxy.storage, "storage_id", "local"),
                        result.uri,
                        kind,
                        result.sha256,
                        size,
                        tid,
                        seq,
                        time.time(),
                    ),
                )
                stored = conn.execute(
                    "SELECT * FROM artifacts WHERE producer_task_lease_id=? AND kind=? AND seq=?",
                    (tid, kind, seq),
                ).fetchone()
                if stored["uri"] != result.uri:
                    raise ValueError()
                ref = stored["artifact_ref"]
                if receipt:
                    memory = value.get("memory", value.get("telemetry"))
                    conn.execute(
                        "UPDATE task_leases SET receipt_ref=?,exit_code=?,log_gap=?,"
                        "telemetry_json=coalesce(?,telemetry_json),phase='finalizing' WHERE task_lease_id=?",
                        (
                            ref,
                            value["exit_code"],
                            int(bool(value.get("log_gap"))),
                            json.dumps(memory) if memory is not None else None,
                            tid,
                        ),
                    )
                elif kind == "checkpoint":
                    advanced = conn.execute(
                        """UPDATE task_leases SET latest_ckpt_ref=? WHERE task_lease_id=?
                        AND COALESCE((SELECT seq FROM artifacts WHERE artifact_ref=latest_ckpt_ref),0)<?""",
                        (ref, tid, seq),
                    )
            if kind == "checkpoint":
                guard.committed.set()
                # SQL decides the winner before a storage reader can observe the pointer.
                # Never hold the SQLite writer lock over a remote rename.
                if guard.publish and (advanced.rowcount or current["latest_ckpt_ref"] == ref):
                    try:
                        guard.check()
                        guard.publish()
                        guard.published.set()
                    except Exception:
                        # Restore the old pointer only if no newer commit won in the meantime.
                        if inserted.rowcount and advanced.rowcount:
                            with db.transaction() as conn:
                                conn.execute(
                                    """UPDATE task_leases SET latest_ckpt_ref=? WHERE task_lease_id=? AND latest_ckpt_ref=?""",
                                    (current["latest_ckpt_ref"], tid, ref),
                                )
                                conn.execute(
                                    "DELETE FROM artifacts WHERE artifact_ref=? AND NOT pinned", (ref,)
                                )
                        raise
                with db.transaction() as conn:
                    # Retain the requested window and all pinned inputs.
                    expired = conn.execute(
                        """DELETE FROM artifacts WHERE producer_task_lease_id=?
                        AND kind='checkpoint' AND NOT pinned AND seq < (
                            SELECT seq FROM artifacts WHERE producer_task_lease_id=?
                            AND kind='checkpoint' ORDER BY seq DESC LIMIT 1 OFFSET ?
                        ) RETURNING seq,artifact_ref""",
                        (tid, tid, spec.get("checkpoint_keep", 3) - 1),
                    ).fetchall()
                for row in expired:
                    with suppress(OSError, OrchError):
                        storage.prune(join_uri(namespace, kind, str(row["seq"])), frozenset())
                if any(row["artifact_ref"] == ref for row in expired):
                    return {"superseded": True}
            return {"ref": ref}

        if kind == "receipt":
            return self.reply(200, **commit())
        with db.transaction() as conn:
            self.authorize(conn)
            seen(conn)
            conn.execute(
                "INSERT INTO active_uploads VALUES(?,?,?)",
                (upload_id, tid, time.time() + watch.remaining()),
            )
        done = threading.Event()
        errors: list[Exception] = []
        refs: list[Json] = []

        def transfer() -> None:
            token = staging.set(guard if kind == "checkpoint" else None)
            try:
                refs.append(commit())
            except Exception as exc:  # noqa: BLE001 - relay worker errors to request handler
                errors.append(exc)
            finally:
                staging.reset(token)
                done.set()
                if guard.discard:
                    with suppress(OSError):
                        guard.discard()

        threading.Thread(target=transfer, daemon=True).start()
        try:
            while not done.wait(min(0.2, watch.remaining())):
                try:
                    self.authorize()
                except StaleLease:
                    if guard.published.is_set():
                        continue
                    guard.cancel.set()
                    if not guard.committed.is_set():
                        raise
                    if not done.wait(min(2, watch.remaining())):
                        raise TimeoutError("Publication outcome unknown") from None
                    if not guard.published.is_set():
                        raise
                    break
            if errors:
                raise errors[0]
        finally:
            guard.cancel.set()
            with db.transaction() as conn:
                conn.execute("DELETE FROM active_uploads WHERE upload_id=?", (upload_id,))
        self.reply(200, **refs[0])
