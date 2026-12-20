"""Import immutable task evidence. Never trust an agent-supplied storage path."""

import hashlib
import json
import math
import time

from .adapters.registry import StorageRegistry
from .agent.node_agent import redact
from .db import Database
from .diagnostics import GROUPS, Diagnostics
from .protocols import GuardedStorage, component, join_uri
from .types import Json

ACTIVE = """SELECT t.*, g.managed_output_prefix,g.readonly_roots_json FROM task_leases t
JOIN device_leases d USING(device_lease_id,generation)
JOIN grants g ON g.grant_id=t.grant_id WHERE t.device_lease_id=? AND t.generation=?
AND NOT d.release_requested AND NOT t.token_revoked AND t.phase!='ended'"""


def sync(db: Database, stores: StorageRegistry, d: Json, diag: Diagnostics | None = None) -> bool:
    key = d["device_lease_id"], d["generation"]
    rows = db.rows(ACTIVE, *key)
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
            data = service.read_small(guard.writable(join_uri(ns, name + ".json")))
        except FileNotFoundError:
            return {}, b""
        doc = json.loads(data)
        if not isinstance(doc, dict) or doc.get("fence") != fence:
            return {}, b""
        return doc, data

    doc, body = read("terminal")
    terminal = bool(doc)
    if not terminal:
        doc, _ = read("status")
    latest = doc.get("latest_ckpt") or {}
    if not terminal:
        pointer, _ = read("latest")
        if pointer.get("seq", 0) > latest.get("seq", 0):
            latest = pointer
    if not doc and not latest:
        return False
    spec = json.loads(t["spec_json"])
    now = time.time()
    obsolete = []
    sample: Json = {}
    with db.transaction() as c:
        live = c.execute(ACTIVE, key).fetchone()
        if not live or live["task_lease_id"] != tid:
            return False
        if live["receipt_ref"]:
            return True

        def record(kind: str, seq: int, filename: str, item: Json) -> str:
            uri = join_uri(prefix, tid, filename)
            sha = item["sha256"]
            if len(sha) != 64 or int(sha, 16) < 0:
                raise ValueError("invalid digest")
            ref = "ref:" + hashlib.sha256(f"{fence}/{kind}/{seq}/{sha}".encode()).hexdigest()
            meta = {k: item[k] for k in ("name", "file_id") if k in item}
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
                c.execute("UPDATE task_leases SET latest_ckpt_ref=? WHERE task_lease_id=?", (ref, tid))
                old = c.execute(
                    """SELECT * FROM artifacts WHERE producer_task_lease_id=? AND kind='checkpoint'
                     ORDER BY seq DESC LIMIT -1 OFFSET ?""",
                    (tid, spec.get("checkpoint_keep", 3)),
                ).fetchall()
                for row in old:
                    if not row["pinned"]:
                        c.execute("DELETE FROM artifacts WHERE artifact_ref=?", (row["artifact_ref"],))
                        obsolete.append(row["uri"])
        if doc:
            ts = float(doc["ts"])
            if not math.isfinite(ts):
                raise ValueError("invalid heartbeat")
            if terminal or live["remote_ts"] is None or ts > live["remote_ts"]:
                status = {"tail": redact(doc.get("tail", ""))}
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
            for output in doc.get("outputs", []):
                name = component(output["name"])
                i = spec["required_outputs"].index(name) + 1
                record("output", i, "out-" + name, output)
            receipt = record(
                "receipt",
                1,
                "terminal.json",
                {"sha256": hashlib.sha256(body).hexdigest(), "size_bytes": len(body)},
            )
            c.execute(
                """UPDATE task_leases SET receipt_ref=?,exit_code=?,log_gap=?,phase='finalizing' WHERE task_lease_id=?""",
                (receipt, doc["exit_code"], bool(doc.get("log_gap", True)), tid),
            )
    if sample and diag:
        failed = terminal and (
            doc["exit_code"]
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
    for uri in obsolete:
        service.delete(guard.writable(str(stores.resolve(uri))))
    return terminal
