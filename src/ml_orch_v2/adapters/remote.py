"""Shared command boundary. No shell, no task tokens on the command line or in lease metadata."""

import errno
import json
import re
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from queue import Empty, Queue
from tempfile import NamedTemporaryFile
from typing import Protocol
from urllib.parse import urlsplit

from ..agent.node_agent import lock_agent
from ..types import CapacityUnavailable, EnsureSpec, PendingVerify
from .compute_local import AGENT


class Runner(Protocol):
    def __call__(
        self, argv: list[str], *, input: str | None = None, timeout: float | None
    ) -> subprocess.CompletedProcess[str]: ...


def run(
    argv: list[str], *, input: str | None = None, timeout: float | None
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


@contextmanager
def slot_lock(directory: Path) -> Iterator[None]:
    """All local masters sharing the registry use the same OS lock inode."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a+b") as lock:
        lock.seek(0)
        while True:
            try:
                lock_agent(lock.fileno())
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                time.sleep(0.01)
        yield


def write_marker(path: Path, value: str) -> None:
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as temp:
        temp.write(value)
    Path(temp.name).replace(path)


def claim(
    root: Path,
    did: str,
    spec: EnsureSpec,
    create_by: float,
    stop_by: float,
    *,
    visibility_until: float | None = None,
) -> tuple[Path, bool]:
    device = lease(root, did)
    owner, generation, _ = spec.fence.split(":")
    gen = int(generation)
    if owner != did or gen < 1:
        raise ValueError("invalid lease fence")
    slot = device / str(gen)
    with slot_lock(device):
        if (device / "released").exists() or (device / "release").exists() or time.time() >= stop_by:
            raise CapacityUnavailable("closed lease")
        if slot.exists():
            if not (slot / "active").exists() or (slot / "task").read_text() != spec.fence:
                raise PendingVerify(did)
            return slot, False
        if time.time() >= create_by:
            raise CapacityUnavailable("create_by expired")
        slot.mkdir()
        # The task fence uniquely identifies the creator. The pending marker must
        # be visible to release before any provider operation can start.
        write_marker(slot / "task", spec.fence)
        write_marker(slot / "pending", str((visibility_until or create_by) + 120))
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
    # Caller holds the device lock. A late provider handle voids an absence proof.
    (slot.parent / "released").unlink(missing_ok=True)
    write_marker(slot / "active", ref)
    (slot / "pending").unlink(missing_ok=True)


def bootstrap(
    slot: Path, spec: EnsureSpec, stop_by: float, gpus: tuple[int, ...] = (), *, forward: bool = False
) -> str:
    config = asdict(spec)
    config["stop_by"] = stop_by
    for name in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        config["task"]["env"].pop(name, None)
        if gpus:
            config["task"]["env"][name] = ",".join(map(str, gpus))
    # Agent takes stdin as JSON. Transfer both source and config over the protected channel.
    redirect = ""
    if forward:
        redirect = """cfg=json.load(sys.stdin)
cfg['proxy_url']="http://127.0.0.1:"+os.environ['ML_FORWARD_PORT']
sys.stdin=io.StringIO(json.dumps(cfg))"""
    return f"""import os,sys,io,time,fcntl,json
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
{redirect}
{AGENT.read_text(encoding="utf8")}
if not Path('clean').exists(): sys.exit(1)
"""


class TunnelLease:
    root: Path

    def set_deadline(self, did: str, generation: int, stop_by: float) -> None:
        slot = lease(self.root, did) / str(generation)
        write_marker(slot / "stop_by", str(stop_by))


def run_forward(
    command: list[str], slot: Path, spec: EnsureSpec, stop_by: float, gpus: tuple[int, ...]
) -> None:
    """OpenSSH reports the port assigned by sshd on stderr before remote Python reads stdin."""
    ports: Queue[int] = Queue()
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    ) as child:
        assert child.stdin and child.stderr

        def drain() -> None:
            assert child.stderr
            for line in child.stderr:
                match = re.search(rb"Allocated port (\d+) for remote forward", line)
                if match:
                    ports.put(int(match[1]))
            ports.put(0)

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        try:
            try:
                port = ports.get(timeout=max(0.01, min(30, stop_by - time.time())))
            except Empty as exc:
                raise TimeoutError("remote port allocation") from exc
            if not 0 < port <= 65535 or (slot.parent / "release").exists():
                raise OSError("reverse forwarding failed")
            url = urlsplit(spec.proxy_url)._replace(netloc=f"127.0.0.1:{port}")
            with child.stdin:
                child.stdin.write(
                    bootstrap(slot, replace(spec, proxy_url=url.geturl()), stop_by, gpus).encode()
                )
            while child.poll() is None:
                deadline = slot / "stop_by"
                if deadline.exists():
                    stop_by = float(deadline.read_text())
                if time.time() >= stop_by + 30:
                    raise TimeoutError("tunnel deadline")
                time.sleep(0.2)
            if child.returncode:
                raise OSError("SSH session failed")
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()
            reader.join()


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
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-R",
        f"127.0.0.1:0:127.0.0.1:{port}",
        "--",
        host,
        "python3",
        "-I",
        "-",
    ]

    def supervise() -> None:
        state = "lost"
        try:
            if runner is run:
                run_forward(command, slot, spec, stop_by, gpus)
            else:
                checked(runner(command, input=bootstrap(slot, spec, stop_by, gpus), timeout=None))
            state = "finished"
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            (slot / state).touch()

    threading.Thread(target=supervise, daemon=True).start()


def state(slot: Path) -> str:
    return next((s for s in ("lost", "finished") if (slot / s).exists()), "running")
