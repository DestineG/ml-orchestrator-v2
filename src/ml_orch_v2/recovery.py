"""Run-lineage policy. No provider operations or implicit scheduling."""

import json
import re
import sqlite3

from .types import ConcurrencyLimit, GrantPolicy, Json, OrchError

INFRA = ("AGENT_LOST", "DEADLINE", "DEVICE_UNHEALTHY")
HARDWARE_ERROR = re.compile(
    r"\b(?:NVRM:\s*)?Xid(?:\s*\(PCI:[^)]+\))?\s*[:= ]\s*\d+"
    r"|GPU has fallen off the bus|uncorrectable ECC"
    r"|CUDA (?:error|failure):\s*(?:an illegal memory access|unknown error|unspecified launch failure|device is lost)"
    r"|CUDA_ERROR_(?:ECC_UNCORRECTABLE|ILLEGAL_ADDRESS|LAUNCH_FAILED|DEVICE_UNAVAILABLE)"
    r"|(?:failed to initialize NVML|NVML (?:error|failure)):\s*(?:unknown error|GPU is lost|driver not loaded)"
    r"|(?:CUDNN_STATUS_(?:INTERNAL_ERROR|EXECUTION_FAILED)|ncclUnhandledCudaError)\b"
    r"|NCCL (?:WARN|error)[^\n]{0,120}(?:unhandled cuda error|GPU is lost)",
    re.IGNORECASE,
)
USER_ERROR = re.compile(r"device[- ]side assert|out of memory|OutOfMemoryError|\bOOM\b", re.IGNORECASE)


def demoted(raw: str, policy: GrantPolicy, now: float) -> set[tuple[str, str]]:
    if not policy.hardware_demote_threshold:
        return set()
    return {
        (p, h)
        for p, models in json.loads(raw).items()
        for h, (count, ts) in models.items()
        if count >= policy.hardware_demote_threshold and now - ts < policy.hardware_demote_ttl_s
    }


def record(
    c: sqlite3.Connection,
    t: sqlite3.Row | Json,
    d: sqlite3.Row | Json,
    result: str,
    reason: str | None,
    now: float,
    *,
    retirement: str | None = None,
) -> None:
    if result != "succeeded" and retirement == "DISK_LOW":
        return
    if result != "succeeded" and reason != "DEVICE_UNHEALTHY":
        if reason != "EXIT_NONZERO":
            return
        tail = json.loads(t["status_json"] or "{}").get("tail", "")
        if not HARDWARE_ERROR.search(tail) or USER_ERROR.search(tail):
            return
    row = c.execute(
        """SELECT q.hw_faults_json,g.policy_json FROM run_acquisitions q
        JOIN grants g USING(grant_id) WHERE run_id=?""",
        (t["run_id"],),
    ).fetchone()
    if not row:
        return
    policy = GrantPolicy(**json.loads(row["policy_json"]))
    faults: Json = {}
    if result != "succeeded" and policy.hardware_demote_threshold:
        faults = json.loads(row["hw_faults_json"])
        model = json.loads(d["spec_actual_json"] or d["spec_requested_json"])["hardware"]
        models = faults.setdefault(d["provider_id"], {})
        count, ts = models.get(model, (0, 0))
        models[model] = [1 if now - ts >= policy.hardware_demote_ttl_s else count + 1, now]
    c.execute(
        "UPDATE run_acquisitions SET hw_faults_json=? WHERE grant_id=? AND root_run_id=?",
        (json.dumps(faults), t["grant_id"], t["root_run_id"] or t["run_id"]),
    )


def progressed(c: sqlite3.Connection, t: sqlite3.Row) -> bool:
    current = t["latest_ckpt_ref"]
    previous = json.loads(t["spec_json"]).get("resume_from")
    if not current or current == previous:
        return False
    query = "SELECT seq,sha256,producer_task_lease_id FROM artifacts WHERE artifact_ref=? AND kind='checkpoint'"
    out = c.execute(query, (current,)).fetchone()
    if not out or out[2] != t["task_lease_id"] or not out[0] or not out[1]:
        return False
    if not previous:
        return True
    old = c.execute(query, (previous,)).fetchone()
    if not old or out[0] <= (old[0] or 0):
        return False
    if old[1]:
        return bool(out[1] != old[1])
    return bool(old[2] != t["task_lease_id"])


def eligible(c: sqlite3.Connection, t: sqlite3.Row, limit: int) -> bool:
    mode = json.loads(t["spec_json"]).get("auto_resume", "off")
    if (
        mode == "off"
        or t["phase"] != "ended"
        or t["task_result"] not in ("failed", "lost")
        or t["stop_requested"]
    ):
        return False
    if t["reason_code"] == "EXIT_NONZERO":
        return mode == "progress" and progressed(c, t)
    if t["reason_code"] not in INFRA:
        return False
    # Only consecutive zero-progress infrastructure retries use the tighter cap.
    if (
        t["reason_code"] == "DEADLINE"
        and not c.execute(
            """SELECT 1 FROM artifacts WHERE artifact_ref=? AND kind='checkpoint'
        AND producer_task_lease_id=? AND seq>0 AND length(sha256)=64""",
            (t["latest_ckpt_ref"], t["task_lease_id"]),
        ).fetchone()
    ):
        return False
    left = min(1, limit)
    while t and t["reason_code"] in INFRA and not progressed(c, t):
        if not left:
            return False
        left -= 1
        t = c.execute(
            "SELECT * FROM task_leases WHERE run_id=? ORDER BY attempt_no DESC LIMIT 1",
            (t["parent_run_id"],),
        ).fetchone()
    return True


def claim_successor(c: sqlite3.Connection, parent: str, run: str, now: float) -> None:
    """A cancelled reservation with no execution does not spend a recovery claim."""
    t = c.execute(
        """SELECT * FROM task_leases WHERE run_id=? ORDER BY attempt_no DESC LIMIT 1""", (parent,)
    ).fetchone()
    if not t or t["task_result"] not in ("failed", "lost"):
        return
    if not ready(c, t, now):
        raise ConcurrencyLimit("predecessor cleanup pending")
    prior = c.execute(
        """SELECT 1 FROM run_acquisitions q LEFT JOIN recovery_claims r ON r.successor=q.run_id
        WHERE q.parent_run_id=? AND q.run_id!=? AND (r.task_lease_id IS NULL OR r.task_lease_id=?) AND (
        q.state!='ended' OR EXISTS (SELECT 1 FROM task_leases a JOIN device_leases d USING(device_lease_id)
            WHERE a.run_id=q.run_id AND (NOT d.device_released OR
            (a.ensure_started AND d.creation_state!='NEVER_CREATED'))))""",
        (parent, run, t["task_lease_id"]),
    ).fetchone()
    if prior:
        raise OrchError("retry limit: recovery successor already claimed")
    c.execute(
        """INSERT INTO recovery_claims(task_lease_id,successor) VALUES(?,?)
        ON CONFLICT(task_lease_id) DO UPDATE SET successor=excluded.successor""",
        (t["task_lease_id"], run),
    )


def ready(
    c: sqlite3.Connection, t: sqlite3.Row | None, now: float, *, reserved: str | None = None
) -> bool:
    if not t or t["task_result"] not in ("failed", "lost"):
        return True
    # A failed bind rolled the untouched warm slot back to its prior generation.
    # A missing device is safe only for this explicitly unstarted reservation.
    if t["device_lease_id"] is None:
        return bool(
            t["reason_code"] == "BIND_FAILED" and not t["ensure_started"] and t["generation"] is None
        )
    d = c.execute(
        "SELECT * FROM device_leases WHERE device_lease_id=?", (t["device_lease_id"],)
    ).fetchone()
    if not d or d["release_reason"] == "LATE_CREATE":
        return False
    if d["device_released"]:
        return True
    if d["release_requested"] or d["stop_by"] <= now:
        return False
    if reserved == d["device_lease_id"]:
        # This child won the warm reservation CAS, which cleared the old health snapshot.
        return bool(d["phase"] == "acquiring" and d["generation"] > t["generation"])
    return bool(
        d["phase"] == "active"
        and (d["keep_warm_until"] or 0) > now
        and json.loads(d["health_json"] or "{}").get("healthy") is True
    )
