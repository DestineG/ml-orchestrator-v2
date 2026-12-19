"""JSON arguments may be inline or @path. Submit keeps the local proxy alive until exit."""

import argparse
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .master import GRANT, LocalMaster
from .types import Budget, Grant, HardwareNeeds, Json, OrchError, TaskSpec, envelope


def read(value: str) -> Json:
    data = json.loads(Path(value[1:]).read_bytes() if value.startswith("@") else value)
    if not isinstance(data, dict):
        raise OrchError("expected JSON object")
    return data


def execute(m: LocalMaster, args: argparse.Namespace) -> Any:
    cmd, key = args.cmd, args.id
    match cmd:
        case "create":
            config = read(args.spec)
            config["budgets"] = {u: Budget(**b) for u, b in config.get("budgets", {}).items()}
            m.create_grant(Grant(key, **config))
            return m.db.one(GRANT, key)
        case "show":
            return m.db.one(GRANT, key)
        case "revoke":
            return m.revoke(key)
        case "plan":
            return [asdict(o) for o in m.plan(key, HardwareNeeds(**read(args.spec)), args.prefer)]
        case "handoff":
            return {"device_lease": key, "keep_warm_until": m.set_handoff(key, args.window)}
        case "submit" | "resume":
            data = read(args.spec)
            for field, kind in (("code", "code"), ("resume_from", "checkpoint")):
                if data.get(field) and not data[field].startswith("ref:"):
                    data[field] = m.seal(Path(data[field]), kind)
            if "inputs" in data:
                data["inputs"] = [
                    r if r.startswith("ref:") else m.seal(Path(r), "dataset") for r in data["inputs"]
                ]
            if cmd == "resume":
                run = m.resume(key, **data)
            else:
                run = m.submit(key, TaskSpec.parse(data), args.key, args.reuse_device)
            try:
                return m.wait(run["run"])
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
            m.extend(key, args.seconds)
            return m.status(key)
        case "fetch":
            return args.destination.write_bytes(m.fetch(key, args.ref))
        case "release":
            return {"device_released": m.release(key)}
        case "list":
            return m.leases()
        case "reconcile":
            m.reconcile()
            return m.leases()
        case "events":
            return m.db.events(args.after)
    raise OrchError(cmd)


def main() -> int:
    parser = argparse.ArgumentParser(prog="ml-orch-v2", description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(".ml-orch-v2"))
    commands = parser.add_subparsers(required=True, dest="cmd")
    for group, actions in {
        "grant": "create show revoke",
        "run": "submit resume status logs stop extend fetch",
        "lease": "list handoff release",
        "": "plan reconcile events",
    }.items():
        sub = commands.add_parser(group).add_subparsers(dest="cmd", required=True) if group else commands
        for name in actions.split():
            p = sub.add_parser(name)
            p.set_defaults(id=None)
            if name not in ("events", "reconcile", "list"):
                p.add_argument(
                    "id",
                    help="grant ID for create/show/revoke/plan/submit, device ID for release/handoff, otherwise run ID",
                )
            if name in ("create", "plan", "submit", "resume"):
                p.add_argument("spec", nargs="?", default="{}", help="JSON object or @file")
            if name == "submit":
                p.add_argument("--key")
                p.add_argument("--reuse-device")
            if name == "handoff":
                group_args = p.add_mutually_exclusive_group(required=True)
                group_args.add_argument("--window", type=float)
                group_args.add_argument("--cancel", action="store_true")
            if name == "stop":
                p.add_argument("--keep-device", action="store_true")
            if name == "logs":
                p.add_argument("--tail-bytes", type=int, default=65536)
            if name == "plan":
                p.add_argument("--prefer", choices=["speed", "cost"], default="speed")
            if name == "extend":
                p.add_argument("seconds", type=float)
            if name == "fetch":
                p.add_argument("ref")
                p.add_argument("destination", type=Path)
            if name == "events":
                p.add_argument("--after", type=int, default=0)
    args = parser.parse_args()
    try:
        master = LocalMaster(args.root)
        try:
            result = envelope(execute(master, args))
        finally:
            master.close()
    except (OrchError, sqlite3.Error, ValueError, KeyError, TypeError, OSError) as exc:
        result = envelope(
            error={
                "code": getattr(exc, "code", OrchError.code),
                "message": str(exc),
                "retryable": getattr(exc, "retryable", False),
                "hint": getattr(exc, "hint", OrchError.hint),
            }
        )
    print(json.dumps(result, indent=None if args.json else 2))
    return int(not result["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
