"""JSON arguments may be inline or @path."""

import argparse
import json
import sqlite3
from dataclasses import asdict
from http.client import HTTPException
from pathlib import Path
from typing import Any

from . import acquisition
from .diagnostics import LEVELS
from .master import GRANT, TASK, LocalMaster
from .planning import policy
from .teardown import renewal_pending
from .types import Budget, Grant, Json, OrchError, TaskSpec, envelope
from .workflow import WorkflowEngine


def read(value: str | Json) -> Json:
    if isinstance(value, dict):
        return value.copy()
    data = json.loads(Path(value[1:]).read_bytes() if value.startswith("@") else value)
    if not isinstance(data, dict):
        raise OrchError("expected JSON object")
    return data


def execute(m: LocalMaster, args: argparse.Namespace) -> Any:
    cmd, key = args.cmd, args.id
    if cmd in ("submit", "resume", "wf_tick", "wf_watch") and args.interval is not None:
        m.poll_delay(args.interval)  # Reject invalid intervals before dispatch.
    if cmd.startswith("wf_"):
        engine = WorkflowEngine(m)
        match cmd:
            case "wf_create":
                nodes = read(args.spec)
                if getattr(args, "reuse_policy", None) is not None:
                    for node in nodes.values():
                        node.setdefault("reuse_policy", args.reuse_policy)
                return engine.create(key, args.grant_id, nodes)
            case "wf_plan":
                return engine.plan(key, read(args.spec))
            case "wf_show":
                return engine.show(key)
            case "wf_tick":
                return engine.tick(key, wait=args.wait, interval=args.interval)
            case "wf_watch":
                return engine.watch(key, interval=args.interval)
            case "wf_patch":
                changes = read(args.spec)
                if getattr(args, "reuse_policy", None) is not None:
                    changes["reuse_policy"] = args.reuse_policy
                return engine.patch(
                    key, args.node_id, changes, retry=args.retry, resume=args.resume, skip=args.skip
                )
    match cmd:
        case "create" | "show":
            if cmd == "create":
                config = read(args.spec)
                budgets = config.get("budgets", {})
                if not isinstance(budgets, dict):
                    raise OrchError("budgets must be an object")
                config["budgets"] = {u: Budget(**b) for u, b in budgets.items()}
                m.create_grant(Grant(key, **config))
            row = m.db.one(GRANT, key)
            return row | asdict(policy(row))
        case "revoke":
            return m.revoke(key)
        case "plan":
            raw = read(args.spec)
            request = (
                TaskSpec.parse({"command": ("_",), "needs": raw}).needs
                if raw.keys() <= {"preferences", "ram_gb", "disk_gb", "fallback_stages"}
                else TaskSpec.parse(raw)
            )
            return [asdict(o) for o in m.plan(key, request, args.prefer)]
        case "handoff":
            return {"device_lease": key, "keep_warm_until": m.set_handoff(key, args.window)}
        case "submit" | "resume":
            grant_id = m.db.one(TASK, key)["grant_id"] if cmd == "resume" else key
            raw = read(args.spec)
            request_key = getattr(args, "request_key", None)
            if request_key is not None and args.key is not None and args.key != request_key:
                raise OrchError("conflicting request keys")
            if request_key is None:
                request_key = args.key
            for field in ("resume_from", "code", "prefer", "reuse_policy", "acquire_timeout_s"):
                if (value := getattr(args, field, None)) is not None:
                    raw[field] = value
            data = m.prepare(raw, grant_id)
            if cmd == "resume":
                run = m.resume(key, request_key=request_key, reuse_device=args.reuse_device, **data)
            else:
                run = m.submit(key, TaskSpec.parse(data), request_key, args.reuse_device)
            if not args.wait:
                return run
            try:
                return m.wait(
                    run["run"],
                    args.interval,
                    exit_on_deadline_warning=bool(getattr(args, "exit_on_deadline_warning", False)),
                )
            except KeyboardInterrupt:
                m.stop(run["run"])
                return m.status(run["run"])
        case "status":
            m.reconcile()
            return m.status(key)
        case "stop":
            m.stop(key, keep_device=args.keep_device)
            return m.status(key)
        case "logs":
            return m.logs(key, args.tail_bytes)
        case "extend":
            m.extend(
                key,
                getattr(args, "seconds", None),
                acquire_timeout_s=getattr(args, "acquire_timeout_s", None),
                request_key=getattr(args, "request_key", None),
            )
            return m.status(key)
        case "fetch":
            return m.fetch_to(key, args.ref, args.destination)
        case "release":
            return {"device_released": m.release(key)}
        case "list":
            return m.leases()
        case "reconcile":
            m.reconcile(dispatch_due=getattr(args, "dispatch_due", False))
            leases = m.leases()
            for row in leases:
                if renewal_pending(m.root, row):
                    row["renewal_pending"] = True
            return leases
        case "diagnose":
            return m.diagnose(key, args.min_level, args.op, args.limit)
        case "events":
            if args.limit < 1:
                raise OrchError("limit must be positive")
            return m.db.events(args.after, args.run, args.limit)
    raise OrchError(cmd)


def failure(exc: Exception) -> Json:
    if not isinstance(exc, OrchError) and acquisition.transient(exc):
        return envelope(
            error={
                "code": "TRANSIENT_IO",
                "message": str(exc),
                "retryable": True,
                "hint": "Transient network or proxy error; retry with the same --key.",
            }
        )
    return envelope(
        error={
            "code": getattr(exc, "code", OrchError.code),
            "message": str(exc),
            "retryable": getattr(exc, "retryable", False),
            "hint": getattr(exc, "hint", OrchError.hint),
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser(prog="ml-orch-v2", description=__doc__)
    parser.add_argument("--diag-level", type=str.upper, choices=LEVELS)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(".ml-orch-v2"))
    commands = parser.add_subparsers(required=True, dest="cmd")
    for group, actions in {
        "grant": "create show revoke",
        "run": "submit resume status logs stop extend fetch",
        "lease": "list handoff release",
        "wf": "create plan show patch tick watch",
        "": "plan reconcile events diagnose",
    }.items():
        sub = commands.add_parser(group).add_subparsers(dest="cmd", required=True) if group else commands
        for name in actions.split():
            p = sub.add_parser(name)
            p.set_defaults(id=None, wait=True)
            if name in ("submit", "resume", "tick"):
                p.add_argument("--interval", type=float)
                p.add_argument(
                    "--no-wait", action="store_false", dest="wait", help="return after dispatch"
                )
            if group == "wf":
                p.set_defaults(cmd="wf_" + name)
                p.add_argument("id", help="grant ID for plan, otherwise workflow ID")
                if name == "create":
                    p.add_argument("grant_id")
                if name in ("create", "patch"):
                    p.add_argument("--reuse-policy", choices=["never", "prefer", "require"])
                if name == "patch":
                    p.add_argument("node_id")
                    flags = p.add_mutually_exclusive_group()
                    flags.add_argument("--retry", action="store_true")
                    flags.add_argument("--resume", action="store_true")
                    flags.add_argument("--skip", action="store_true")
                if name in ("create", "plan", "patch"):
                    p.add_argument("spec", nargs="?", default="{}", help="JSON object or @file")
                if name == "watch":
                    p.add_argument("--interval", type=float, default=1)
                continue
            if name == "reconcile":
                p.add_argument("--dispatch-due", action="store_true")
            if name not in ("events", "reconcile", "list"):
                p.add_argument(
                    "id",
                    help="grant ID for create/show/revoke/plan/submit, device ID for release/handoff, otherwise run ID",
                )
            if name in ("create", "plan", "submit", "resume"):
                p.add_argument("spec", nargs="?", default="{}", help="JSON object or @file")
            if name == "resume":
                p.add_argument("--from", dest="resume_from", help="checkpoint reference or path")
                p.add_argument("--code", help="replacement code reference or path")
            if name in ("submit", "resume"):
                p.add_argument("--reuse-policy", choices=["never", "prefer", "require"])
                p.add_argument("--key")
                p.add_argument("--acquire-timeout-s", type=float)
                p.add_argument("--reuse-device")
                p.add_argument(
                    "--exit-on-deadline-warning",
                    action="store_true",
                    help="Return structured JSON when stop_by approaches and auto-extend is exhausted (does not stop remote VM)",
                )
            if name == "handoff":
                group_args = p.add_mutually_exclusive_group(required=True)
                group_args.add_argument("--window", type=float)
                group_args.add_argument("--cancel", action="store_true")
            if name == "stop":
                p.add_argument("--keep-device", action="store_true")
            if name == "logs":
                p.add_argument("--tail-bytes", type=int, default=65536)
            if name in ("plan", "submit", "resume"):
                p.add_argument("--prefer", choices=["speed", "cost"])
            if name == "extend":
                p.add_argument("seconds", type=float, nargs="?")
                p.add_argument(
                    "--acquire-timeout", "--acquire-timeout-s", dest="acquire_timeout_s", type=float
                )
                p.add_argument("--key", dest="request_key")
            if name == "fetch":
                p.add_argument("ref")
                p.add_argument("destination", type=Path)
            if name == "diagnose":
                p.add_argument("--min-level", type=str.upper, choices=LEVELS, default="DEBUG")
                p.add_argument("--op")
                p.add_argument("--limit", type=int, default=50)
            if name == "events":
                p.add_argument("--after", type=int, default=0)
                p.add_argument("--run")
                p.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    try:
        master = LocalMaster(args.root, diag_level=args.diag_level)
        try:
            with master.diag.scope():
                result = envelope(execute(master, args))
        finally:
            master.close()
    except (
        OrchError,
        sqlite3.Error,
        ValueError,
        KeyError,
        AttributeError,
        TypeError,
        OverflowError,
        OSError,
        HTTPException,
    ) as exc:
        result = failure(exc)
    print(json.dumps(result, indent=None if args.json else 2))
    return int(not result["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
