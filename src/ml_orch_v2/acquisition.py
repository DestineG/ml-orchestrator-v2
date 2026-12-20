"""Run-level acquisition journal. A claim without a task can be stolen after expiry.
Once a task is reserved, only a confirmed capacity rejection can reopen the claim.
"""

import json
import sqlite3
from collections.abc import Callable

from .db import Database
from .types import Json

RUN = "SELECT * FROM run_acquisitions WHERE run_id=?"
LOOKUP = """SELECT run_id,request_hash FROM run_acquisitions WHERE grant_id=?1 AND request_key=?2
UNION ALL SELECT run_id,request_hash FROM task_leases
WHERE grant_id=?1 AND request_key=?2 AND attempt_no=1 LIMIT 1"""
UNBOUND = """active_task_lease_id IS NULL AND NOT cancel_requested
    AND state IN ('waiting_capacity','acquiring')"""


def expire(c: sqlite3.Connection, now: float) -> None:
    c.execute(
        f"""UPDATE run_acquisitions SET state='ended',last_reason='ACQUIRE_TIMEOUT',
        next_attempt_at=NULL WHERE {UNBOUND} AND acquire_by>started_at AND acquire_by<=?""",
        (now,),
    )


def claim(db: Database, run: str, now: float) -> Json | None:
    with db.transaction() as c:
        expire(c, now)
        row = c.execute(
            f"""UPDATE run_acquisitions SET
            claim_generation=claim_generation+1, next_attempt_at=?,
            round_no=round_no+(state='waiting_capacity'),
            round_start=CASE WHEN state='waiting_capacity' THEN ? ELSE round_start END,
            tried_json=CASE WHEN state='waiting_capacity' THEN '[]' ELSE tried_json END,
            state='acquiring'
            WHERE run_id=? AND {UNBOUND} AND next_attempt_at<=? RETURNING *""",
            (now + 60, now, run, now),
        ).fetchone()
        return dict(row) if row else None


def reject(db: Database, q: Json, reason: str) -> None:
    """An admission failure before the first reservation never consumed a key."""
    with db.transaction() as c:
        args = (q["run_id"], q["claim_generation"])
        if c.execute(
            f"""DELETE FROM run_acquisitions WHERE run_id=? AND claim_generation=?
            AND round_no=1 AND {UNBOUND} AND NOT EXISTS
            (SELECT 1 FROM task_leases WHERE run_id=run_acquisitions.run_id)""",
            args,
        ).rowcount:
            return
        c.execute(
            f"""UPDATE run_acquisitions SET state='ended',next_attempt_at=NULL,last_reason=?
            WHERE run_id=? AND claim_generation=? AND {UNBOUND}""",
            (reason, *args),
        )


def freeze_late(c: sqlite3.Connection, did: str) -> None:
    # A late allocation voids its absence proof, even if cleanup immediately succeeds.
    c.execute(
        """UPDATE run_acquisitions SET cancel_requested=1, next_attempt_at=NULL,
        state='ended',last_reason='LATE_CREATE' WHERE state IN ('waiting_capacity','acquiring')
        AND run_id IN (SELECT run_id FROM task_leases WHERE device_lease_id=?)""",
        (did,),
    )


def safe_history(c: sqlite3.Connection, run: str, current: str | None = None) -> bool:
    # Warm handoff rejection ends an existing VM. Only cold candidates need a
    # zero-cost absence proof. A live historical device always vetoes a new one.
    conflict = c.execute(
        """SELECT 1 FROM task_leases t JOIN device_leases d USING(device_lease_id)
        WHERE t.run_id=? AND t.task_lease_id IS NOT ? AND (NOT d.device_released
        OR d.release_reason='LATE_CREATE' OR (t.generation=1 AND (d.creation_state='OBSERVED'
        OR (d.creation_state!='NEVER_CREATED' AND d.actual_cost IS NOT 0.0)))) LIMIT 1""",
        (run, current),
    ).fetchone()
    if conflict:
        c.execute(
            """UPDATE run_acquisitions SET state='ended',last_reason='LATE_CREATE',
            cancel_requested=1,next_attempt_at=NULL WHERE run_id=? AND state='acquiring'""",
            (run,),
        )
    return not conflict


def reserve(c: sqlite3.Connection, q: Json, tid: str, candidate: list[str | None]) -> None:
    tried = json.loads(q["tried_json"])
    tried.append(candidate)
    q["tried_json"] = json.dumps(tried)
    c.execute(
        """UPDATE run_acquisitions SET active_task_lease_id=?,tried_json=?,
        next_attempt_at=NULL,last_reason=NULL WHERE run_id=?""",
        (tid, q["tried_json"], q["run_id"]),
    )


def complete_round(
    db: Database,
    q: Json,
    now: float,
    uniform: Callable[[float, float], float],
    reason: str,
    *,
    busy: bool = False,
) -> None:
    state = "ended"
    due = None
    if busy and q["acquire_by"] > q["started_at"]:
        if now >= q["acquire_by"]:
            reason = "ACQUIRE_TIMEOUT"
        else:
            period = min(300.0, 10.0 * 2 ** min(q["round_no"] - 1, 5)) * uniform(0.8, 1.0)
            due = max(now + uniform(3.0, 8.0), q["round_start"] + period)
            state = "waiting_capacity"
    with db.transaction() as c:
        c.execute(
            f"""UPDATE run_acquisitions SET state=?,next_attempt_at=?,last_reason=?
            WHERE run_id=? AND claim_generation=? AND {UNBOUND}""",
            (state, due, reason, q["run_id"], q["claim_generation"]),
        )
