"""Run-level acquisition journal. A claim without a task can be stolen after expiry.
After reservation, retry requires proof of cleanup or an unstarted binding.
"""

import errno
import json
import sqlite3
import ssl
from collections.abc import Callable
from http.client import HTTPException, InvalidURL

from .db import Database
from .types import IdempotencyConflict, Json

RUN = "SELECT * FROM run_acquisitions WHERE run_id=?"
LOOKUP = """SELECT run_id,request_hash FROM run_acquisitions WHERE grant_id=?1 AND request_key=?2
UNION ALL SELECT run_id,request_hash FROM task_leases
WHERE grant_id=?1 AND request_key=?2 AND attempt_no=1 LIMIT 1"""
UNBOUND = """active_task_lease_id IS NULL AND NOT cancel_requested
    AND state IN ('waiting_capacity','acquiring')"""


RELEASED = """SELECT NOT EXISTS(SELECT 1 FROM task_leases t JOIN device_leases d USING(device_lease_id)
    WHERE t.run_id=? AND NOT d.device_released) AS released"""


def replay(c: sqlite3.Connection, grant: str, key: str | None, digest: str) -> str | None:
    if key is None:
        return None
    prior = c.execute(LOOKUP, (grant, key)).fetchone()
    if not prior:
        return None
    if prior["request_hash"] != digest:
        raise IdempotencyConflict("idempotency key conflict")
    run = str(prior["run_id"])
    # Serialize publication with first-round deletion, before returning the ID.
    c.execute("UPDATE run_acquisitions SET replayed=1 WHERE run_id=? AND NOT replayed", (run,))
    return run


def transient(exc: BaseException) -> bool:
    if isinstance(exc, (ssl.SSLCertVerificationError, InvalidURL)):
        return False
    return isinstance(exc, (ConnectionError, TimeoutError, ssl.SSLError, HTTPException)) or (
        isinstance(exc, OSError)
        and (
            exc.errno
            in (
                errno.ECONNRESET,
                errno.ECONNABORTED,
                errno.ECONNREFUSED,
                errno.ETIMEDOUT,
                errno.ENETUNREACH,
                errno.EHOSTUNREACH,
                10053,
                10054,
                10060,
                10061,
            )
            or getattr(exc, "winerror", None) in (10053, 10054, 10060, 10061)
        )
    )


def expire(c: sqlite3.Connection, now: float) -> None:
    c.execute(
        f"""UPDATE run_acquisitions SET state='ended',last_reason='ACQUIRE_TIMEOUT',
        next_attempt_at=NULL WHERE {UNBOUND} AND (
          (acquire_by>started_at AND acquire_by<=?1) OR EXISTS (
              SELECT 1 FROM grants g WHERE g.grant_id=run_acquisitions.grant_id AND g.expires_at<=?1)
        )""",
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
        # Check before starting maintenance. Otherwise a fast background cleanup
        # can erase the very conflict that made this claim unsafe.
        return dict(row) if row and safe_history(c, run) else None


def reject(db: Database, q: Json, reason: str) -> None:
    """An admission failure before the first reservation never consumed a key."""
    with db.transaction() as c:
        args = (q["run_id"], q["claim_generation"])
        if c.execute(
            f"""DELETE FROM run_acquisitions WHERE run_id=? AND claim_generation=?
            AND round_no=1 AND NOT replayed AND {UNBOUND} AND NOT EXISTS
            (SELECT 1 FROM task_leases WHERE run_id=run_acquisitions.run_id)""",
            args,
        ).rowcount:
            return
        c.execute(
            f"""UPDATE run_acquisitions SET state='ended',next_attempt_at=NULL,last_reason=?
            WHERE run_id=? AND claim_generation=? AND {UNBOUND}""",
            (reason, *args),
        )


def chain(c: sqlite3.Connection, run: str) -> list[str]:
    """Walk only durable automatic links while holding the caller's writer lock."""
    runs = [run]
    while row := c.execute(
        "SELECT auto_resumed_to FROM run_acquisitions WHERE run_id=?", (runs[-1],)
    ).fetchone():
        if not row[0] or row[0] in runs:
            break
        runs.append(row[0])
    return runs


def freeze_late(
    c: sqlite3.Connection, did: str, backend: str, now: float, *, observed_rev: int
) -> set[tuple[str, int]]:
    reopened = c.execute(
        """UPDATE device_leases SET backend_ref=?,creation_state='OBSERVED',actual_cost=NULL,
        release_requested=1,device_released=0,cleanup_pending=0,phase='releasing',released_at=NULL,
        release_reason=CASE WHEN release_reason='DEADLINE' THEN release_reason ELSE 'LATE_CREATE' END
        WHERE device_lease_id=? AND (device_released OR cleanup_pending) AND release_rev<=? RETURNING device_lease_id,generation""",
        (backend, did, observed_rev),
    )
    affected = {(device, gen) for device, gen in reopened}
    if not affected:
        return set()
    # The late VM and its replacement are a single cancellation decision.
    runs = {
        r
        for (parent,) in c.execute(
            "SELECT DISTINCT run_id FROM task_leases WHERE device_lease_id=?", (did,)
        )
        for r in chain(c, parent)
    }
    for run in runs:
        c.execute(
            """UPDATE run_acquisitions SET cancel_requested=1,next_attempt_at=NULL,
        state='ended',last_reason='LATE_CREATE' WHERE run_id=?""",
            (run,),
        )
        replacements = c.execute(
            """UPDATE device_leases AS d SET release_requested=1,phase='releasing',
            keep_warm_until=NULL,release_reason=coalesce(release_reason,'LATE_CREATE')
            WHERE NOT device_released AND EXISTS (SELECT 1 FROM task_leases t
                WHERE t.run_id=? AND t.device_lease_id=d.device_lease_id AND t.generation=d.generation)
            RETURNING device_lease_id,generation""",
            (run,),
        )
        affected.update((device, gen) for device, gen in replacements)
        c.execute(
            """UPDATE task_leases SET phase='ended',task_result='lost',reason_code='LATE_CREATE',
            token_revoked=1,stop_requested=1,ended_at=?,log_gap=(receipt_ref IS NULL OR log_gap)
            WHERE run_id=? AND phase!='ended'""",
            (now, run),
        )
    return affected


def safe_history(c: sqlite3.Connection, run: str, current: str | None = None) -> bool:
    # Warm handoff rejection ends an existing VM. Only cold candidates need a
    # zero-cost absence proof. A live historical device always vetoes a new one.
    conflict = c.execute(
        """SELECT 1 FROM task_leases t JOIN device_leases d USING(device_lease_id)
        WHERE t.run_id=?1 AND t.task_lease_id IS NOT ?2 AND (
          d.release_reason='LATE_CREATE' OR (d.release_requested AND NOT d.device_released)
          OR (NOT d.device_released AND NOT (
            t.generation>=2 AND t.reason_code IS 'HANDOFF_UNSTARTED' AND NOT d.release_requested
            AND ((d.phase='active' AND d.keep_warm_until IS NOT NULL) OR EXISTS (
                SELECT 1 FROM task_leases cur WHERE cur.task_lease_id=?2
                AND cur.device_lease_id=d.device_lease_id AND cur.generation=d.generation
                AND cur.run_id=t.run_id AND d.phase='acquiring'))))
          OR (t.generation=1 AND (d.creation_state='OBSERVED'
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


def next_attempt(q: Json | sqlite3.Row, now: float, uniform: Callable[[float, float], float]) -> float:
    period = min(300.0, 10.0 * 2 ** min(q["round_no"] - 1, 5)) * uniform(0.8, 1.0)
    due = float(max(now + uniform(3.0, 8.0), q["round_start"] + period))
    spec_raw = dict(q).get("spec_json")
    if spec_raw:
        stages = (json.loads(spec_raw).get("needs") or {}).get("fallback_stages") or ()
        elapsed = max(0.0, now - q["started_at"])
        for stage in stages:
            if stage["after_s"] > elapsed:
                due = min(due, float(q["started_at"] + stage["after_s"]))
                break
    return due


def retry_binding(
    c: sqlite3.Connection, did: str, gen: int, now: float, uniform: Callable[[float, float], float]
) -> None:
    # Detach a failed binding only in the transaction that confirms cleanup.
    q = c.execute(
        """SELECT q.* FROM run_acquisitions q JOIN task_leases t
        ON t.task_lease_id=q.active_task_lease_id JOIN device_leases d USING(device_lease_id)
        WHERE t.device_lease_id=? AND t.generation=? AND NOT t.ensure_started AND d.device_released
        AND q.last_reason='CLEARING' AND q.state='acquiring' AND NOT q.cancel_requested""",
        (did, gen),
    ).fetchone()
    if q:
        c.execute(
            """UPDATE run_acquisitions SET state='waiting_capacity',active_task_lease_id=NULL,
            last_reason='CONTROL_UNAVAILABLE',next_attempt_at=? WHERE run_id=?""",
            (next_attempt(q, now, uniform), q["run_id"]),
        )
        expire(c, now)


def complete_round(
    db: Database,
    q: Json,
    now: float,
    uniform: Callable[[float, float], float],
    reason: str,
    *,
    busy: bool = False,
) -> None:
    with db.transaction() as c:
        live = c.execute(RUN, (q["run_id"],)).fetchone()
        if not live or live["claim_generation"] != q["claim_generation"]:
            return
        state = "ended"
        due = None
        if busy and live["acquire_by"] > live["started_at"]:
            if now >= live["acquire_by"]:
                reason = "ACQUIRE_TIMEOUT"
            else:
                due = next_attempt(live, now, uniform)
                state = "waiting_capacity"
        c.execute(
            f"""UPDATE run_acquisitions SET state=?,next_attempt_at=?,last_reason=?
            WHERE run_id=? AND claim_generation=? AND {UNBOUND}""",
            (state, due, reason, q["run_id"], q["claim_generation"]),
        )
