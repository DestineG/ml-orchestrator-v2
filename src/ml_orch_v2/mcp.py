"""Line-delimited MCP stdio. Dispatch through the same in-process actions as the CLI."""

import argparse
import json
import os
import sqlite3
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPException
from pathlib import Path
from weakref import WeakSet

from .cli import execute, failure
from .master import LocalMaster
from .types import Json, OrchError, ReadOnlyViolationError, envelope

# Each stdio session owns one master. Direct dispatch uses the same lifetime.
_initialized: WeakSet[LocalMaster] = WeakSet()
TOOL_ERRORS = (
    OrchError,
    sqlite3.Error,
    ValueError,
    KeyError,
    AttributeError,
    TypeError,
    OverflowError,
    OSError,
    HTTPException,
)

# The first identifier maps to the CLI's positional id. A ? marks an optional field.
TOOLS = {
    "grant_create": "grant_id spec?",
    "grant_show": "grant_id",
    "grant_revoke": "grant_id",
    "plan": "grant_id spec? prefer?",
    "run_submit": "grant_id spec key? request_key? reuse_device? reuse_policy? prefer? acquire_timeout_s? wait? interval? exit_on_deadline_warning?",
    "run_resume": "run spec? key? request_key? reuse_device? reuse_policy? resume_from? code? prefer? acquire_timeout_s? wait? interval? exit_on_deadline_warning?",
    "run_status": "run",
    "run_logs": "run tail_bytes?",
    "run_stop": "run keep_device?",
    "run_extend": "run seconds? acquire_timeout_s? request_key?",
    "run_fetch": "run ref destination",
    "lease_list": "",
    "lease_release": "device",
    "lease_handoff": "device window?",
    "events": "after? run? limit?",
    "diagnose": "run min_level? op? limit?",
    "reconcile": "dispatch_due?",
    "wf_create": "workflow_id grant_id spec reuse_policy?",
    "wf_plan": "grant_id spec",
    "wf_show": "workflow_id",
    "wf_patch": "workflow_id node_id spec? retry? resume? skip? reuse_policy?",
    "wf_tick": "workflow_id wait? interval?",
    "wf_watch": "workflow_id interval?",
}
DEFAULTS: Json = {
    "min_level": "DEBUG",
    "op": None,
    "limit": 50,
    "spec": {},
    "prefer": None,
    "key": None,
    "reuse_device": None,
    "wait": False,
    "exit_on_deadline_warning": False,
    "tail_bytes": 65536,
    "keep_device": False,
    "window": None,
    "after": 0,
    "retry": False,
    "resume": False,
    "skip": False,
    "interval": 1,
}
KINDS = {
    "spec": "object",
    "seconds": "number",
    "acquire_timeout_s": "number",
    "dispatch_due": "boolean",
    "window": "number",
    "interval": "number",
    "after": "integer",
    "limit": "integer",
    "tail_bytes": "integer",
    "wait": "boolean",
    "exit_on_deadline_warning": "boolean",
    "keep_device": "boolean",
    "retry": "boolean",
    "resume": "boolean",
    "skip": "boolean",
}


def schema(name: str) -> Json:
    fields = [*TOOLS[name].split(), "diag_level?"]
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {k.rstrip("?"): {"type": KINDS.get(k.rstrip("?"), "string")} for k in fields},
        "required": [k for k in fields if not k.endswith("?")],
    }


def validate(name: str, arguments: Json) -> None:
    spec = schema(name)
    if (
        not isinstance(arguments, dict)
        or set(spec["required"]) - arguments.keys()
        or arguments.keys() - spec["properties"].keys()
    ):
        raise ValueError("invalid tool arguments")
    for k, v in arguments.items():
        kind = spec["properties"][k]["type"]
        valid = {
            "object": (dict,),
            "number": (float, int),
            "integer": (int,),
            "boolean": (bool,),
            "string": (str,),
        }
        if type(v) not in valid[kind]:
            raise ValueError(f"invalid {k}")


def call(master: LocalMaster, name: str, arguments: Json) -> Json:
    validate(name, arguments)
    with master.diag.scope(arguments.get("diag_level")):
        values = DEFAULTS | arguments
        if name == "events":
            values.setdefault("run", None)
            values["limit"] = arguments.get("limit", 100)
        if name != "wf_watch":
            values["interval"] = arguments.get("interval")
        return invoke(master, name, values)


def invoke(master: LocalMaster, name: str, values: Json) -> Json:
    primary = next(iter(TOOLS[name].split()), "")
    cmd = name if name.startswith("wf_") else name.split("_")[-1]
    try:
        if name == "run_fetch":
            root = master.root / "exports"
            root.mkdir(exist_ok=True)
            dest = Path(values["destination"])
            path = dest if dest.is_absolute() else root / dest
            # Only new files directly under the export directory. Exclusive create
            # also refuses hard links, dangling symlinks and existing files.
            if (
                root.resolve() != root
                or path.parent != root
                or path.resolve().parent != root
                or ":" in path.name
                or path.is_symlink()
                or (os.path.isreserved(path) if hasattr(os.path, "isreserved") else path.is_reserved())
            ):
                raise ReadOnlyViolationError("choose a new filename in exports")
            result = envelope(master.fetch_to(values["run"], values["ref"], path, exclusive=True))
        else:
            args = argparse.Namespace(cmd=cmd, id=values.get(primary), **values)
            result = envelope(execute(master, args))
    except TOOL_ERRORS as exc:
        result = failure(exc)
    return tool_result(result)


def tool_result(result: Json) -> Json:
    return {
        "content": [{"type": "text", "text": json.dumps(result)}],
        "structuredContent": result,
        "isError": not result["ok"],
    }


def prepare_control(master: LocalMaster, name: str, args: Json) -> Callable[[], object]:
    if name == "grant_revoke":
        return master.request_revoke(args["grant_id"])
    if name == "lease_release":
        release = master.request_release(args["device"])
        return lambda: {"device_released": release()}
    if name == "run_stop":
        stop = master.request_stop(args["run"], args.get("keep_device", False))

        def stopped() -> Json:
            stop()
            return master.status(args["run"])

        return stopped
    raise ValueError("unknown control")


def handle(
    master: LocalMaster, request: Json, defer: Callable[[Callable[[], Json]], None] | None = None
) -> Json | None:
    reply: Json = {"jsonrpc": "2.0", "id": request.get("id") if isinstance(request, dict) else None}

    def error(code: int, message: str) -> Json:
        return reply | {"error": {"code": code, "message": message}}

    if (
        not isinstance(request, dict)
        or request.get("jsonrpc") != "2.0"
        or not isinstance(request.get("method"), str)
    ):
        return error(-32600, "Invalid request")
    if "id" not in request:
        # notifications/initialized and other notifications require no reply.
        return None
    if type(request["id"]) not in (int, str):
        reply["id"] = None
        return error(-32600, "Invalid request id")
    params = request.get("params", {})
    if not isinstance(params, dict):
        return error(-32602, "Invalid params")
    result: Json
    match request["method"]:
        case "initialize":
            _initialized.add(master)
            versions = ("2025-06-18", "2025-03-26", "2024-11-05")
            version = params.get("protocolVersion")
            result = {
                "protocolVersion": version if version in versions else versions[0],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "ml-orch-v2", "version": "0.1.0"},
            }
        case "ping":
            result = {}
        case "tools/list":
            result = {
                "tools": [
                    {"name": n, "description": n.replace("_", " "), "inputSchema": schema(n)}
                    for n in TOOLS
                ]
            }
        case "tools/call":
            if master not in _initialized:
                return error(-32002, "Initialize the session first")
            try:
                name, args = params["name"], params.get("arguments") or {}
                if defer is not None:
                    validate(name, args)
                    with master.diag.scope(args.get("diag_level")):
                        try:
                            cleanup = prepare_control(master, name, args)
                        except TOOL_ERRORS as exc:
                            return reply | {"result": tool_result(failure(exc))}

                    def finish() -> Json:
                        try:
                            with master.diag.scope(args.get("diag_level")):
                                data = envelope(cleanup())
                        except TOOL_ERRORS as exc:
                            data = failure(exc)
                        except Exception:  # noqa: BLE001 - isolate provider failures
                            return error(-32603, "Internal error")
                        return reply | {"result": tool_result(data)}

                    defer(finish)
                    return None
                result = call(master, name, args)
            except (KeyError, TypeError, ValueError) as exc:
                return error(-32602, str(exc))
            except Exception:  # noqa: BLE001 - isolate a failed tool from the rest of the session
                return error(-32603, "Internal error")
        case _:
            return error(-32601, "Method not found")
    return reply | {"result": result}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(".ml-orch-v2"))
    output = threading.Lock()

    def emit(response: Json | None) -> None:
        if response is not None:
            with output:
                print(json.dumps(response), flush=True)

    def dispatch(request: Json) -> None:
        emit(handle(master, request))

    def defer(finish: Callable[[], Json]) -> None:
        control.submit(lambda: emit(finish()))

    with (
        closing(LocalMaster(parser.parse_args().root)) as master,
        ThreadPoolExecutor(1) as ordinary,
        ThreadPoolExecutor(4) as control,
        ThreadPoolExecutor(2) as extensions,
    ):
        for line in sys.stdin.buffer:
            if not line.strip():
                continue
            try:
                request = json.loads(line)
            except (ValueError, RecursionError):
                ordinary.submit(
                    emit,
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error"},
                    },
                )
                continue
            method = request.get("method") if isinstance(request, dict) else None
            params = request.get("params") if method == "tools/call" else None
            # Preserve pipeline order except for liveness and cancellation during a long wait.
            if master not in _initialized or method == "ping":
                dispatch(request)
            elif isinstance(params, dict) and params.get("name") == "run_extend":
                args = params.get("arguments")
                if isinstance(args, dict) and "acquire_timeout_s" in args:
                    # SQLite-only. Preserve ordering with subsequent cancellations.
                    dispatch(request)
                else:
                    # Balance probes and control delivery must neither wait for a watch
                    # nor hold up the stdio reader or a cancellation.
                    extensions.submit(dispatch, request)
            elif isinstance(params, dict) and params.get("name") in (
                "grant_revoke",
                "run_stop",
                "lease_release",
            ):
                # Validate and commit before reading another request. Only backend I/O queues.
                emit(handle(master, request, defer))
            else:
                ordinary.submit(dispatch, request)


if __name__ == "__main__":
    main()
