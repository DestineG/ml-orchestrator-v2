"""JSON arguments may be inline or @path. Submit keeps the local proxy alive until exit."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .master import GRANT, TASK, LocalMaster
from .types import Budget, Grant, HardwareNeeds, Json, OrchError, TaskSpec, envelope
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
    if cmd.startswith("wf_"):
        engine = WorkflowEngine(m)
        match cmd:
            case "wf_create":
                return engine.create(key, args.grant_id, read(args.spec))
            case "wf_plan":
                return engine.plan(key, read(args.spec))
            case "wf_show":
                return engine.show(key)
            case "wf_tick":
                return engine.tick(key, wait=args.wait)
            case "wf_watch":
                return engine.watch(key, interval=args.interval)
            case "wf_patch":
                return engine.patch(
                    key, args.node_id, read(args.spec), retry=args.retry, resume=args.resume
                )
    match cmd:
        case "create":
            config = read(args.spec)
            budgets = config.get("budgets", {})
            if not isinstance(budgets, dict):
                raise OrchError("budgets must be an object")
            config["budgets"] = {u: Budget(**b) for u, b in budgets.items()}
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
            grant_id = m.db.one(TASK, key)["grant_id"] if cmd == "resume" else key
            raw = read(args.spec)
            for field in ("resume_from", "code"):
                if (value := getattr(args, field, None)) is not None:
                    raw[field] = value
            data = m.prepare(raw, grant_id)
            if cmd == "resume":
                run = m.resume(key, **data)
            else:
                run = m.submit(key, TaskSpec.parse(data), args.key, args.reuse_device)
            if not args.wait:
                return run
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


def failure(exc: Exception) -> Json:
    return envelope(
        error={
            "code": getattr(exc, "code", OrchError.code),
            "message": str(exc),
            "retryable": getattr(exc, "retryable", False),
            "hint": getattr(exc, "hint", OrchError.hint),
        }
    )


def background() -> Json:
    """Return the dispatch envelope while its own CLI process keeps the proxy alive."""
    worker = subprocess.Popen(
        [sys.executable, "-m", "ml_orch_v2.cli", "--drain", "--json", *sys.argv[1:]],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=os.name != "nt",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    threading.Thread(target=worker.wait, daemon=True).start()
    assert worker.stdout
    with worker.stdout:
        response = worker.stdout.readline()
    if not response:
        raise OrchError("background dispatch exited before reporting status")
    result: Json = json.loads(response)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(prog="ml-orch-v2", description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--drain", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--root", type=Path, default=Path(".ml-orch-v2"))
    commands = parser.add_subparsers(required=True, dest="cmd")
    for group, actions in {
        "grant": "create show revoke",
        "run": "submit resume status logs stop extend fetch",
        "lease": "list handoff release",
        "wf": "create plan show patch tick watch",
        "": "plan reconcile events",
    }.items():
        sub = commands.add_parser(group).add_subparsers(dest="cmd", required=True) if group else commands
        for name in actions.split():
            p = sub.add_parser(name)
            p.set_defaults(id=None, wait=True)
            if name in ("submit", "resume", "tick"):
                p.add_argument(
                    "--no-wait", action="store_false", dest="wait", help="return after dispatch"
                )
            if group == "wf":
                p.set_defaults(cmd="wf_" + name)
                p.add_argument("id", help="grant ID for plan, otherwise workflow ID")
                if name == "create":
                    p.add_argument("grant_id")
                if name == "patch":
                    p.add_argument("node_id")
                    flags = p.add_mutually_exclusive_group()
                    flags.add_argument("--retry", action="store_true")
                    flags.add_argument("--resume", action="store_true")
                if name in ("create", "plan", "patch"):
                    p.add_argument("spec", nargs="?", default="{}", help="JSON object or @file")
                if name == "watch":
                    p.add_argument("--interval", type=float, default=1)
                continue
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
        if not args.wait and not args.drain:
            result = background()
        else:
            master = LocalMaster(args.root)
            try:
                data = execute(master, args)
                result = envelope(data)
                if args.drain and not args.wait:
                    print(json.dumps(result), flush=True)
                    runs = (
                        [
                            n["run"]
                            for n in data["nodes"].values()
                            if n["status"] == "running" and n["run"]
                        ]
                        if args.cmd == "wf_tick"
                        else [data["run"]]
                    )
                    for run in runs:
                        master.wait(run)
                    return 0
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
    ) as exc:
        result = failure(exc)
    print(json.dumps(result, indent=None if args.json else 2))
    return int(not result["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
