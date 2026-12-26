"""One short-lived connection per operation, shared WAL across agents."""

import json
import os
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from threading import Lock
from typing import Any

from .types import Json, OrchError

BUSY_TIMEOUT_S = 10.0
# Allow a burst of short reservations on shared WAL without imposing the
# normal ten-second writer wait on cleanup when a transaction is stuck.
AUDIT_TIMEOUT_S = 0.25

SCHEMA = """
CREATE TABLE IF NOT EXISTS grants (
    grant_id               TEXT PRIMARY KEY,
    name                   TEXT NOT NULL,
    status                 TEXT NOT NULL DEFAULT 'active'
                           CHECK (status IN ('active', 'exhausted', 'revoked')),
    budgets_json           TEXT NOT NULL,
    policy_json            TEXT NOT NULL DEFAULT '{}',
    allowed_compute_json   TEXT NOT NULL,
    readonly_roots_json    TEXT NOT NULL,
    managed_output_prefix  TEXT NOT NULL,
    max_concurrent_devices INTEGER NOT NULL DEFAULT 2 CHECK (max_concurrent_devices >= 1),
    max_retries_per_run    INTEGER NOT NULL DEFAULT 3 CHECK (max_retries_per_run >= 0),
    created_at             REAL NOT NULL,
    expires_at             REAL
);

CREATE TABLE IF NOT EXISTS device_leases (
    device_lease_id     TEXT PRIMARY KEY,
    grant_id            TEXT NOT NULL REFERENCES grants(grant_id),
    idempotency_key     TEXT UNIQUE,
    provider_id         TEXT NOT NULL,
    backend_ref         TEXT,
    creation_state      TEXT NOT NULL DEFAULT 'UNKNOWN' CHECK(creation_state IN ('UNKNOWN','OBSERVED','NEVER_CREATED')),
    ensure_started      INTEGER NOT NULL DEFAULT 1 CHECK(ensure_started IN (0,1)),
    ownership           TEXT NOT NULL CHECK (ownership IN ('ephemeral', 'attached')),
    reusable            INTEGER NOT NULL DEFAULT 0 CHECK (reusable IN (0, 1)),
    generation          INTEGER NOT NULL DEFAULT 0 CHECK (generation >= 0),
    phase               TEXT NOT NULL CHECK (phase IN ('acquiring', 'active', 'releasing', 'released')),
    release_requested   INTEGER NOT NULL DEFAULT 0 CHECK (release_requested IN (0, 1)),
    device_released     INTEGER NOT NULL DEFAULT 0 CHECK (device_released IN (0, 1)),
    spec_requested_json TEXT NOT NULL,
    spec_actual_json    TEXT,
    billing_unit        TEXT NOT NULL DEFAULT 'NONE',
    rate_per_hour       REAL NOT NULL DEFAULT 0.0 CHECK (rate_per_hour >= 0.0),
    worst_case_cost     REAL NOT NULL DEFAULT 0.0 CHECK (worst_case_cost >= 0.0),
    actual_cost         REAL CHECK (actual_cost IS NULL OR actual_cost >= 0.0),
    balance_before      REAL,
    balance_after       REAL,
    create_by           REAL NOT NULL,
    stop_by             REAL NOT NULL,
    visibility_grace_s  REAL NOT NULL DEFAULT 120.0,
    pending_verify_since REAL,
    save_image_pending  INTEGER NOT NULL DEFAULT 0 CHECK(save_image_pending IN (0,1)),
    save_image_name     TEXT,
    save_image_started  INTEGER NOT NULL DEFAULT 0 CHECK(save_image_started IN (0,1)),
    keep_warm_until     REAL,
    last_seen_at        REAL,
    created_at          REAL NOT NULL,
    released_at         REAL,
    release_reason      TEXT,
    health_json         TEXT,
    health_checked_at   REAL,
    handoff_until       REAL,
    release_rev         INTEGER NOT NULL DEFAULT 0,
    cleanup_pending     INTEGER NOT NULL DEFAULT 0,
    CHECK (stop_by >= create_by),
    CHECK (device_released = 0 OR release_requested = 1)
);

CREATE INDEX IF NOT EXISTS idx_dl_grant_active
    ON device_leases(grant_id, device_released, phase);
CREATE INDEX IF NOT EXISTS idx_dl_provider_ref
    ON device_leases(provider_id, backend_ref);
CREATE INDEX IF NOT EXISTS idx_dl_reconcile
    ON device_leases(device_released, release_requested, stop_by);

CREATE TABLE IF NOT EXISTS task_leases (
    task_lease_id       TEXT PRIMARY KEY,
    ensure_started      INTEGER NOT NULL DEFAULT 1 CHECK(ensure_started IN (0,1)),
    run_id              TEXT NOT NULL,
    parent_run_id       TEXT,
    root_run_id         TEXT,
    checkpoint_gc_seq   INTEGER,
    attempt_no          INTEGER NOT NULL DEFAULT 1 CHECK (attempt_no >= 1),
    grant_id            TEXT NOT NULL REFERENCES grants(grant_id),
    request_key         TEXT,
    request_hash        TEXT,
    device_lease_id     TEXT REFERENCES device_leases(device_lease_id),
    generation          INTEGER,
    phase               TEXT NOT NULL CHECK (phase IN ('queued', 'acquiring', 'running', 'finalizing', 'ended')),
    task_result         TEXT CHECK (task_result IS NULL OR task_result IN ('succeeded', 'failed', 'stopped', 'lost')),
    reason_code         TEXT,
    error_message       TEXT,
    stop_requested      INTEGER NOT NULL DEFAULT 0 CHECK (stop_requested IN (0, 1)),
    spec_json           TEXT NOT NULL,
    token_hash          TEXT,
    token_revoked       INTEGER NOT NULL DEFAULT 0 CHECK (token_revoked IN (0, 1)),
    latest_ckpt_ref     TEXT REFERENCES artifacts(artifact_ref),
    receipt_ref         TEXT REFERENCES artifacts(artifact_ref),
    outputs_json        TEXT,
    exit_code           INTEGER,
    log_gap             INTEGER NOT NULL DEFAULT 0 CHECK (log_gap IN (0, 1)),
    telemetry_json      TEXT,
    oom_kill_baseline   INTEGER,
    last_heartbeat_at   REAL,
    created_at          REAL NOT NULL,
    started_at          REAL,
    ended_at            REAL,
    verify_until        REAL,
    status_json         TEXT,
    refreshed_at        REAL,
    remote_ts           REAL,
    token_expiries_json TEXT,
    deadline_changed    INTEGER NOT NULL DEFAULT 0,
    UNIQUE (run_id, attempt_no),
    CHECK ((device_lease_id IS NULL AND generation IS NULL)
        OR (device_lease_id IS NOT NULL AND generation IS NOT NULL AND generation >= 1)),
    CHECK ((phase = 'ended' AND task_result IS NOT NULL)
        OR (phase != 'ended' AND task_result IS NULL))
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_tl_device_gen
    ON task_leases(device_lease_id, generation)
    WHERE device_lease_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS uq_tl_request_key
    ON task_leases(grant_id, request_key)
    WHERE request_key IS NOT NULL AND attempt_no = 1;
CREATE INDEX IF NOT EXISTS idx_tl_run ON task_leases(run_id, attempt_no);
CREATE INDEX IF NOT EXISTS idx_tl_active ON task_leases(phase, last_heartbeat_at);

CREATE TABLE IF NOT EXISTS run_acquisitions (
    run_id TEXT PRIMARY KEY,
    grant_id TEXT NOT NULL REFERENCES grants(grant_id),
    request_key TEXT,
    request_hash TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    parent_run_id TEXT,
    root_run_id TEXT NOT NULL,
    reuse_device TEXT,
    state TEXT NOT NULL CHECK(state IN ('waiting_capacity','acquiring','pending_verify','running','ended')),
    round_no INTEGER NOT NULL DEFAULT 0,
    started_at REAL NOT NULL,
    acquire_by REAL NOT NULL,
    next_attempt_at REAL,
    active_task_lease_id TEXT UNIQUE REFERENCES task_leases(task_lease_id),
    claim_generation INTEGER NOT NULL DEFAULT 0,
    hw_faults_json TEXT NOT NULL DEFAULT '{}',
    auto_resumed_to TEXT,
    replayed INTEGER NOT NULL DEFAULT 0 CHECK(replayed IN (0,1)),
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    last_reason TEXT,
    round_start REAL,
    tried_json TEXT NOT NULL DEFAULT '[]',
    retry_not_before REAL NOT NULL DEFAULT 0,
    UNIQUE(grant_id,request_key)
);
CREATE TABLE IF NOT EXISTS acquisition_extensions (
    run_id TEXT NOT NULL REFERENCES run_acquisitions(run_id) ON DELETE CASCADE,
    request_key TEXT NOT NULL,
    seconds REAL NOT NULL,
    PRIMARY KEY(run_id,request_key)
);

CREATE TABLE IF NOT EXISTS provider_capacity_state (
    provider_id          TEXT NOT NULL,
    account_key          TEXT NOT NULL,
    hardware             TEXT NOT NULL,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    last_failure_at      REAL,
    last_success_at      REAL,
    cooldown_until       REAL NOT NULL DEFAULT 0.0,
    last_subcode         TEXT,
    PRIMARY KEY (provider_id, account_key, hardware)
);

CREATE INDEX IF NOT EXISTS idx_acquire_due ON run_acquisitions(state,next_attempt_at);

CREATE TABLE IF NOT EXISTS recovery_claims (
    task_lease_id TEXT PRIMARY KEY REFERENCES task_leases(task_lease_id),
    successor TEXT UNIQUE REFERENCES run_acquisitions(run_id) ON DELETE CASCADE
);

-- All terminal paths (including stop, release and receipt recovery) share this fence.
DROP TRIGGER IF EXISTS acquisition_phase;
DROP TRIGGER IF EXISTS acquisition_phase_v2;
DROP TRIGGER IF EXISTS acquisition_phase_v3;
CREATE TRIGGER acquisition_phase_v3 AFTER UPDATE OF phase ON task_leases
WHEN NEW.phase IN ('running','ended') AND NEW.reason_code IS NOT 'HANDOFF_UNSTARTED'
BEGIN
    -- The attempt has ended. A cold create timeout is only final once
    -- release proves whether the provider allocated a device.
    UPDATE run_acquisitions SET last_reason='CLEARING'
    WHERE NEW.reason_code='CREATE_EXPIRED' AND NEW.generation=1
    AND state IN ('acquiring','pending_verify') AND NOT cancel_requested
    AND active_task_lease_id=NEW.task_lease_id AND acquire_by>NEW.ended_at;
    UPDATE run_acquisitions SET state=NEW.phase, last_reason=NEW.reason_code
    WHERE active_task_lease_id=NEW.task_lease_id AND NOT cancel_requested
    AND NOT ((NEW.reason_code IS 'CAPACITY_UNAVAILABLE' OR NEW.reason_code IS 'BIND_FAILED'
              OR NEW.reason_code IS 'CREATE_EXPIRED')
             AND last_reason IS 'CLEARING');
END;

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_ref            TEXT PRIMARY KEY,
    storage_id              TEXT NOT NULL,
    uri                     TEXT NOT NULL,
    kind                    TEXT NOT NULL CHECK (kind IN ('code', 'dataset', 'env', 'checkpoint', 'receipt', 'output')),
    sha256                  TEXT NOT NULL,
    size_bytes              INTEGER NOT NULL CHECK (size_bytes >= 0),
    format                  TEXT NOT NULL DEFAULT 'file',
    producer_task_lease_id  TEXT REFERENCES task_leases(task_lease_id),
    seq                     INTEGER CHECK (seq IS NULL OR seq >= 1),
    pinned                  INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0, 1)),
    meta_json               TEXT,
    created_at              REAL NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_art_task_kind_seq
    ON artifacts(producer_task_lease_id, kind, seq)
    WHERE producer_task_lease_id IS NOT NULL AND seq IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_art_storage_uri ON artifacts(storage_id, uri);

CREATE TABLE IF NOT EXISTS workflows (
    workflow_id TEXT PRIMARY KEY,
    grant_id    TEXT NOT NULL REFERENCES grants(grant_id),
    name        TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'succeeded', 'failed', 'stopped')),
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS workflow_nodes (
    workflow_id           TEXT NOT NULL REFERENCES workflows(workflow_id) ON DELETE CASCADE,
    node_id               TEXT NOT NULL,
    deps_json             TEXT NOT NULL DEFAULT '[]',
    spec_template_json    TEXT NOT NULL,
    status                TEXT NOT NULL DEFAULT 'pending'
                          CHECK (status IN ('pending', 'running', 'succeeded', 'failed', 'skipped')),
    active_run_id         TEXT,
    active_task_lease_id  TEXT REFERENCES task_leases(task_lease_id),
    resolved_outputs_json TEXT,
    updated_at            REAL NOT NULL,
    PRIMARY KEY (workflow_id, node_id)
);

CREATE TABLE IF NOT EXISTS workflow_dispatches (
    workflow_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    request_key TEXT NOT NULL,
    resolved_spec_json TEXT NOT NULL,
    PRIMARY KEY (workflow_id,node_id),
    FOREIGN KEY (workflow_id,node_id) REFERENCES workflow_nodes(workflow_id,node_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS events (
    event_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL NOT NULL,
    grant_id        TEXT,
    run_id          TEXT,
    device_lease_id TEXT,
    task_lease_id   TEXT,
    generation      INTEGER,
    event_type      TEXT NOT NULL,
    billing_unit    TEXT,
    cost_delta      REAL,
    payload_json    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ev_ts ON events(ts);
CREATE INDEX IF NOT EXISTS idx_ev_run ON events(run_id, event_id);
CREATE INDEX IF NOT EXISTS idx_ev_device ON events(device_lease_id, event_id);
"""


class Database:
    def __init__(self, path: Path):
        self.path = path
        self.dropped_events = 0
        self._drop_lock = Lock()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name != "nt":
            with suppress(OSError):
                path.parent.chmod(0o700)
        with closing(self.connect()) as conn, conn:
            if os.name != "nt":
                with suppress(OSError):
                    path.chmod(0o600)
            conn.executescript("BEGIN IMMEDIATE;" + SCHEMA)
            device_columns = {r[1] for r in conn.execute("PRAGMA table_info(device_leases)")}
            for name, kind in (
                ("health_json", "TEXT"),
                ("health_checked_at", "REAL"),
                ("handoff_until", "REAL"),
                ("pending_verify_since", "REAL"),
                ("save_image_pending", "INTEGER NOT NULL DEFAULT 0 CHECK(save_image_pending IN (0,1))"),
                ("save_image_name", "TEXT"),
                ("save_image_started", "INTEGER NOT NULL DEFAULT 0 CHECK(save_image_started IN (0,1))"),
                ("release_rev", "INTEGER NOT NULL DEFAULT 0"),
                ("cleanup_pending", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if name not in device_columns:
                    conn.execute(f"ALTER TABLE device_leases ADD COLUMN {name} {kind}")
            # A provider snapshot may only reopen releases committed before it began.
            # SQLite serializes writers, so the indexed maximum is a logical clock.
            conn.execute("CREATE INDEX IF NOT EXISTS idx_release_rev ON device_leases(release_rev)")
            conn.execute("""CREATE TRIGGER IF NOT EXISTS release_revision
                AFTER UPDATE OF device_released,cleanup_pending ON device_leases
                WHEN OLD.device_released != NEW.device_released OR OLD.cleanup_pending != NEW.cleanup_pending
                BEGIN
                    UPDATE device_leases SET release_rev=(SELECT max(release_rev)+1 FROM device_leases)
                    WHERE device_lease_id=NEW.device_lease_id;
                END""")
            queue_columns = {r[1] for r in conn.execute("PRAGMA table_info(run_acquisitions)")}
            if "hw_faults_json" not in queue_columns:
                conn.execute(
                    "ALTER TABLE run_acquisitions ADD COLUMN hw_faults_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "auto_resumed_to" not in queue_columns:
                conn.execute("ALTER TABLE run_acquisitions ADD COLUMN auto_resumed_to TEXT")
            if "retry_not_before" not in queue_columns:
                conn.execute(
                    "ALTER TABLE run_acquisitions ADD COLUMN retry_not_before REAL NOT NULL DEFAULT 0"
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_acquire_root ON run_acquisitions(grant_id,root_run_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_acquire_parent ON run_acquisitions(parent_run_id)"
            )
            # Older reservations may already have reached the provider.
            if "ensure_started" not in {r[1] for r in conn.execute("PRAGMA table_info(device_leases)")}:
                conn.execute(
                    "ALTER TABLE device_leases ADD COLUMN ensure_started INTEGER NOT NULL DEFAULT 1"
                )
            if "creation_state" not in {r[1] for r in conn.execute("PRAGMA table_info(device_leases)")}:
                conn.execute("""ALTER TABLE device_leases ADD COLUMN creation_state TEXT NOT NULL DEFAULT 'UNKNOWN'
                    CHECK(creation_state IN ('UNKNOWN','OBSERVED','NEVER_CREATED'))""")
                conn.execute("""UPDATE device_leases AS d SET creation_state=CASE
                    WHEN backend_ref IS NOT NULL OR last_seen_at IS NOT NULL OR EXISTS(
                    SELECT 1 FROM task_leases t WHERE t.device_lease_id=d.device_lease_id
                    AND (last_heartbeat_at IS NOT NULL OR latest_ckpt_ref IS NOT NULL OR receipt_ref IS NOT NULL))
                    THEN 'OBSERVED' ELSE 'UNKNOWN' END""")
            if "policy_json" not in {r[1] for r in conn.execute("PRAGMA table_info(grants)")}:
                conn.execute("ALTER TABLE grants ADD COLUMN policy_json TEXT NOT NULL DEFAULT '{}'")
            if "oom_kill_baseline" not in {r[1] for r in conn.execute("PRAGMA table_info(task_leases)")}:
                conn.execute("ALTER TABLE task_leases ADD COLUMN oom_kill_baseline INTEGER")
            columns = {r[1] for r in conn.execute("PRAGMA table_info(task_leases)")}
            if "replayed" not in {r[1] for r in conn.execute("PRAGMA table_info(run_acquisitions)")}:
                conn.execute(
                    "ALTER TABLE run_acquisitions ADD COLUMN replayed INTEGER NOT NULL DEFAULT 0"
                )
                conn.execute("UPDATE run_acquisitions SET replayed=1")
            if "verify_until" not in columns:
                conn.execute("ALTER TABLE task_leases ADD COLUMN verify_until REAL")
            if "ensure_started" not in columns:
                conn.execute(
                    "ALTER TABLE task_leases ADD COLUMN ensure_started INTEGER NOT NULL DEFAULT 1"
                )
                conn.execute("""UPDATE task_leases SET ensure_started=0 WHERE generation=1
                    AND device_lease_id IN (SELECT device_lease_id FROM device_leases WHERE NOT ensure_started)""")
            if "root_run_id" not in columns:
                conn.execute("ALTER TABLE task_leases ADD COLUMN root_run_id TEXT")
                conn.execute("""WITH RECURSIVE tree(run,root) AS (
                    SELECT run_id,run_id FROM task_leases WHERE parent_run_id IS NULL
                    UNION SELECT t.run_id,tree.root FROM task_leases t JOIN tree ON t.parent_run_id=tree.run
                ) UPDATE task_leases SET root_run_id=coalesce(
                    (SELECT root FROM tree WHERE run=task_leases.run_id),run_id)""")
            conn.execute("""CREATE INDEX IF NOT EXISTS idx_task_root
                ON task_leases(grant_id,root_run_id,run_id) WHERE attempt_no=1""")
            if "checkpoint_gc_seq" not in columns:
                conn.execute("ALTER TABLE task_leases ADD COLUMN checkpoint_gc_seq INTEGER")
                conn.execute("""UPDATE task_leases SET checkpoint_gc_seq=(
                    SELECT seq FROM artifacts WHERE artifact_ref=task_leases.latest_ckpt_ref
                ) WHERE latest_ckpt_ref IS NOT NULL""")
            conn.execute("""CREATE INDEX IF NOT EXISTS idx_pending_gc
                ON task_leases(checkpoint_gc_seq) WHERE checkpoint_gc_seq IS NOT NULL""")
            for column, kind in (
                ("status_json", "TEXT"),
                ("refreshed_at", "REAL"),
                ("remote_ts", "REAL"),
                ("token_expiries_json", "TEXT"),
                ("deadline_changed", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if column not in columns:
                    conn.execute(f"ALTER TABLE task_leases ADD COLUMN {column} {kind}")

    def connect(self, *, timeout: float = BUSY_TIMEOUT_S) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=timeout, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            conn.executescript("""
                PRAGMA journal_mode=WAL;
                PRAGMA foreign_keys=ON;
                PRAGMA synchronous=NORMAL;
            """)
        except BaseException:
            conn.close()
            raise
        return conn

    @contextmanager
    def transaction(self, *, timeout: float | None = None) -> Iterator[sqlite3.Connection]:
        conn = self.connect() if timeout is None else self.connect(timeout=timeout)
        with closing(conn), conn:
            conn.execute("BEGIN IMMEDIATE")
            yield conn

    def rows(self, sql: str, *params: Any) -> list[Json]:
        with closing(self.connect()) as conn:
            return [dict(row) for row in conn.execute(sql, params)]

    def one(self, sql: str, *params: Any) -> Json:
        rows = self.rows(sql, *params)
        if not rows:
            raise OrchError("Unknown id")
        return rows[0]

    def event(self, name: str, task: Json, **payload: Any) -> None:
        # A contended ledger or invalid payload must never block cleanup.
        try:
            with self.transaction(timeout=AUDIT_TIMEOUT_S) as conn:
                conn.execute(
                    """INSERT INTO events(ts,grant_id,run_id,device_lease_id,
                    task_lease_id,generation,event_type,payload_json) VALUES(?,?,?,?,?,?,?,?)""",
                    (
                        time.time(),
                        task.get("grant_id"),
                        task.get("run_id"),
                        task.get("device_lease_id"),
                        task.get("task_lease_id"),
                        task.get("generation"),
                        name,
                        json.dumps(payload),
                    ),
                )
        except (sqlite3.Error, OSError, TypeError, ValueError, OverflowError, RuntimeError):
            with self._drop_lock:
                self.dropped_events += 1

    def events(self, after: int = 0, run: str | None = None, limit: int = 100) -> list[Json]:
        return self.rows(
            """SELECT * FROM events WHERE event_id>? AND (? IS NULL OR run_id=?)
            ORDER BY event_id LIMIT ?""",
            after,
            run,
            run,
            limit,
        )
