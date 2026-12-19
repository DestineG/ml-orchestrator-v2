"""Shared command boundary. No shell, no task tokens on the command line or in lease metadata."""

import json
import re
import subprocess
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

from ..types import CapacityUnavailable, EnsureSpec, PendingVerify
from .compute_local import AGENT


class Runner(Protocol):
    def __call__(
        self, argv: list[str], *, input: str | None = None, timeout: float
    ) -> subprocess.CompletedProcess[str]: ...


def run(
    argv: list[str], *, input: str | None = None, timeout: float
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            argv,
            input=input,
            text=True,
            encoding="utf8",
            errors="replace",
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(argv[0]) from exc


def checked(result: subprocess.CompletedProcess[str]) -> str:
    if result.returncode:
        raise OSError(result.stderr or result.stdout or "command failed")
    return result.stdout


def lease(root: Path, did: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", did):
        raise ValueError("invalid lease id")
    return root / did


def claim(root: Path, did: str, spec: EnsureSpec, create_by: float, stop_by: float) -> tuple[Path, bool]:
    device = lease(root, did)
    owner, generation, _ = spec.fence.split(":")
    gen = int(generation)
    if owner != did or gen < 1:
        raise ValueError("invalid lease fence")
    slot = device / str(gen)
    if (device / "released").exists() or (device / "release").exists() or time.time() >= stop_by:
        raise CapacityUnavailable("closed lease")
    if slot.exists():
        if not (slot / "active").exists() or (slot / "task").read_text() != spec.fence:
            raise PendingVerify(did)
        return slot, False
    if time.time() >= create_by:
        raise CapacityUnavailable("create_by expired")
    try:
        slot.mkdir(parents=True)
    except FileExistsError as exc:
        raise PendingVerify(did) from exc
    (slot / "task").write_text(spec.fence)
    (slot / "pending").write_text(str(create_by + 120))
    return slot, True


def slots(root: Path, did: str | None) -> list[Path]:
    devices = [lease(root, did)] if did else (root.iterdir() if root.exists() else [])
    result = []
    for d in devices:
        if d.is_dir() and not (d / "released").exists():
            versions = [p for p in d.iterdir() if p.name.isdecimal()]
            if versions:
                result.append(max(versions, key=lambda p: int(p.name)))
    return result


def pending(slot: Path) -> bool:
    marker = slot / "pending"
    try:
        return time.time() < float(marker.read_text())
    except FileNotFoundError:
        return False


def mark(slot: Path, ref: str) -> None:
    (slot / "active").write_text(ref)
    (slot / "pending").unlink(missing_ok=True)


def bootstrap(slot: Path, spec: EnsureSpec, stop_by: float, gpus: tuple[int, ...] = ()) -> str:
    config = asdict(spec)
    config["stop_by"] = stop_by
    for name in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        config["task"]["env"].pop(name, None)
        if gpus:
            config["task"]["env"][name] = ",".join(map(str, gpus))
    # Agent takes stdin as JSON. Transfer both source and config over the protected channel.
    return f"""import os,sys,io,time,fcntl
from pathlib import Path
os.umask(0o077)
root=Path.home()/'.ml-orch-v2'/{slot.parent.name!r}
slot=root/{slot.name!r}
slot.mkdir(parents=True,exist_ok=True)
locks=[]
for gpu in {gpus!r}:
    locks.append((root.parent/f'gpu-{{gpu}}').open('a'))
    fcntl.flock(locks[-1],fcntl.LOCK_EX|fcntl.LOCK_NB)
os.chdir(slot)
if os.getpgrp()!=os.getpid(): os.setpgid(0,0)
Path('pid').write_text(str(os.getpid()))
if (root/'release').exists() or time.time()>={stop_by!r}: sys.exit(1)
sys.stdin=io.StringIO({json.dumps(config)!r})
{AGENT.read_text(encoding="utf8")}
if not Path('clean').exists(): sys.exit(1)
"""


def tunnel(
    runner: Runner,
    ssh: list[str],
    host: str,
    slot: Path,
    spec: EnsureSpec,
    stop_by: float,
    gpus: tuple[int, ...] = (),
) -> None:
    port = urlsplit(spec.proxy_url).port
    if not port:
        raise ValueError("missing local proxy port")
    command = [
        *ssh,
        "-o",
        "ExitOnForwardFailure=yes",
        "-R",
        f"127.0.0.1:{port}:127.0.0.1:{port}",
        "--",
        host,
        "python3",
        "-I",
        "-",
    ]
    script = bootstrap(slot, spec, stop_by, gpus)

    def supervise() -> None:
        state = "lost"
        try:
            checked(runner(command, input=script, timeout=max(1, stop_by - time.time() + 30)))
            state = "finished"
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            (slot / state).touch()

    threading.Thread(target=supervise, daemon=True).start()


def state(slot: Path) -> str:
    return next((s for s in ("lost", "finished") if (slot / s).exists()), "running")
