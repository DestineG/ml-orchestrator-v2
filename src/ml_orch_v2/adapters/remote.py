"""Shared command boundary. No shell, no task tokens on the command line or in lease metadata."""

import errno
import hashlib
import inspect
import json
import math
import os
import re
import shlex
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Protocol
from urllib.parse import urlsplit

from ..agent.node_agent import lock_agent, redact
from ..diagnostics import span
from ..types import (
    BootstrapFailed,
    CapacityUnavailable,
    EnsureSpec,
    HealthResult,
    Json,
    PendingVerify,
    WarmHandoffUnstarted,
)
from . import _process, health
from .compute_local import AGENT, control

if TYPE_CHECKING:
    from ._transport import ReverseTunnelManager


def validate_number(name: str, value: object, *, allow_zero: bool = False) -> None:
    try:
        valid = (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and (value >= 0 if allow_zero else value > 0)
        )
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"invalid {name}")


@dataclass(frozen=True)
class RemoteConfig:
    remote_root: str = "~/.ml-orch-v2"
    python: str = "python3"
    connect_timeout_s: int = 20
    keepalive_interval_s: int = 30
    keepalive_count: int = 4
    control_timeout_s: float = 60.0
    startup_timeout_s: float = 180.0

    def __post_init__(self) -> None:
        validate_number("control_timeout_s", self.control_timeout_s)
        validate_number("startup_timeout_s", self.startup_timeout_s, allow_zero=True)
        if not self.remote_root or not self.python:
            raise ValueError("invalid remote configuration")
        for name, value in (
            ("connect_timeout_s", self.connect_timeout_s),
            ("keepalive_interval_s", self.keepalive_interval_s),
            ("keepalive_count", self.keepalive_count),
        ):
            validate_number(name, value, allow_zero=name != "connect_timeout_s")
            if type(value) is not int:
                raise ValueError(f"expected integer {name}")

    def keepalive(self) -> list[str]:
        return [
            "-o",
            f"ServerAliveInterval={self.keepalive_interval_s}",
            "-o",
            f"ServerAliveCountMax={self.keepalive_count}",
        ]

    def ssh(self, *args: str) -> list[str]:
        return [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={self.connect_timeout_s}",
            *args,
        ]

    def python_cmd(self, ssh: list[str], host: str, *, python: str | None = None) -> list[str]:
        interpreter = self.python if python is None else python
        return [*ssh, *self.keepalive(), "--", host, shlex.quote(interpreter), "-I", "-"]


class Runner(Protocol):
    def __call__(
        self, argv: list[str], *, input: str | None = None, timeout: float | None
    ) -> subprocess.CompletedProcess[str]: ...


def run(
    argv: list[str],
    *,
    input: str | None = None,
    timeout: float | None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    proc_env = (os.environ | env) if env else None
    try:
        if isinstance(input, BatchScript):
            if not hasattr(os, "memfd_create"):
                raise ValueError("Slurm submission requires a Linux submit host")
            # Keep the launch payload out of argv and the submitted batch script.
            with os.fdopen(os.memfd_create("assignment"), "w+b") as fd:
                fd.write(b"ORCH_INIT=" + input.assignment.encode() + b"\0")
                fd.seek(0)
                return subprocess.run(
                    [*argv, f"--export-file={fd.fileno()}"],
                    input=str(input),
                    text=True,
                    encoding="utf8",
                    capture_output=True,
                    timeout=timeout,
                    env=proc_env,
                    pass_fds=(fd.fileno(),),
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    check=False,
                )
        return subprocess.run(
            argv,
            input=input,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            text=True,
            encoding="utf8",
            errors="replace",
            capture_output=True,
            timeout=timeout,
            env=proc_env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(argv[0]) from exc


def _run_ssh(
    argv: list[str], *, input: str | None = None, timeout: float | None
) -> subprocess.CompletedProcess[str]:
    # subprocess.run hides whether the failure happened before or after spawn.
    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            text=True,
            encoding="utf8",
            errors="replace",
        )
    except OSError:
        raise _process.ControlNotStarted("SSH process could not start") from None
    with proc:
        try:
            stdout, stderr = proc.communicate(input, timeout=timeout)
        except BaseException as exc:
            proc.kill()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise TimeoutError(argv[0]) from exc
            raise
        return subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr)


def _control_command(
    runner: Runner, argv: list[str], timeout: float | None
) -> subprocess.CompletedProcess[str]:
    """Do not propagate argument-bearing exceptions, even from injected runners."""
    try:
        if runner is run:
            return _process.run_control(argv, timeout=timeout)
        return runner(argv, timeout=timeout)
    except (TimeoutError, subprocess.TimeoutExpired):
        raise TimeoutError("SSH lifecycle command timed out") from None
    except _process.ControlNotStarted:
        raise _process.ControlNotStarted("SSH lifecycle command could not start") from None
    except Exception:  # noqa: BLE001 - even a custom runner's error may contain the full argv
        raise OSError("SSH lifecycle command failed") from None


def invoke(
    op: str,
    runner: Runner,
    argv: list[str],
    *,
    input: str | None = None,
    timeout: float | None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    with span(op) as fields:
        if op == "ssh_control":
            result = _control_command(runner, argv, timeout)
            fields["rc"] = result.returncode
            return result
        accepts_env = False
        if env is not None:
            try:
                sig = inspect.signature(runner)
                accepts_env = "env" in sig.parameters
            except (TypeError, ValueError):
                accepts_env = False
        if accepts_env and env is not None:
            env_runner: Callable[..., subprocess.CompletedProcess[str]] = runner
            result = (
                env_runner(argv, timeout=timeout, env=env)
                if input is None
                else env_runner(argv, input=input, timeout=timeout, env=env)
            )
        else:
            result = (
                runner(argv, timeout=timeout)
                if input is None
                else runner(argv, input=input, timeout=timeout)
            )
        fields["rc"] = result.returncode
        return result


def checked(result: subprocess.CompletedProcess[str]) -> str:
    if result.returncode:
        raise OSError(result.stderr or result.stdout or "command failed")
    return result.stdout


def lease(root: Path, did: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", did):
        raise ValueError("invalid lease id")
    return root / did


@contextmanager
def slot_lock(directory: Path, *, timeout: float | None = None) -> Iterator[None]:
    """All local masters sharing the registry use the same OS lock inode."""
    deadline = None if timeout is None else time.monotonic() + timeout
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
                remaining = 0.01 if deadline is None else deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("slot lock timed out") from exc
                time.sleep(min(0.01, remaining))
        yield


def write_marker(path: Path, value: str) -> None:
    marker = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as temp:
            marker = Path(temp.name)
            temp.write(value)
        marker.replace(path)
    finally:
        if marker is not None:
            marker.unlink(missing_ok=True)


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
        write_marker(
            slot / "pending", str(create_by + 120 if visibility_until is None else visibility_until)
        )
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


def pending(slot: Path, marker: str = "pending") -> bool:
    try:
        return time.time() < float((slot / marker).read_text())
    except FileNotFoundError:
        return False


def mark(slot: Path, ref: str) -> None:
    # Caller holds the device lock. A late provider handle voids an absence proof.
    (slot.parent / "released").unlink(missing_ok=True)
    write_marker(slot / "active", ref)
    (slot / "pending").unlink(missing_ok=True)


def assignment(spec: EnsureSpec, stop_by: float, gpus: tuple[int, ...] | None = None) -> str:
    config: Json = asdict(spec) | {"stop_by": stop_by}
    for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        config["task"]["env"].pop(key, None)
        if gpus is not None:
            config["task"]["env"][key] = ",".join(map(str, gpus))
    return json.dumps(config)


class BatchScript(str):
    assignment: str


def batch_assignment(slot: Path, spec: EnsureSpec, stop_by: float) -> str:
    """Keep credentials in the scheduler export, never in the shared manifest."""
    raw = assignment(spec, stop_by)
    if len(raw.encode()) <= 16 * 1024:
        return raw
    config = json.loads(raw)
    # The supervisor stages from bound reads, not these redundant artifact IDs.
    for name in ("inputs", "code_refs"):
        config["task"].pop(name, None)
    reads = []
    fields = {
        "uri",
        "file_id",
        "dir",
        "name",
        "relpath",
        "size_bytes",
        "sha256",
        "md5",
        "etag",
        "ref",
        "storage_id",
    }
    for plan in config["access_plan"]["stores"]:
        items = plan.pop("reads", [])
        for item in items:
            url = urlsplit(item["uri"])
            if url.username is not None or url.query or url.fragment:
                raise CapacityUnavailable("unsafe Slurm manifest URI")
        reads.append([{k: v for k, v in item.items() if k in fields} for item in items])
    manifest = json.dumps(reads, separators=(",", ":"))
    config["manifest_sha256"] = hashlib.sha256(manifest.encode()).hexdigest()
    raw = json.dumps(config, separators=(",", ":"))
    if len(raw.encode()) > 120 * 1024:
        raise CapacityUnavailable("Slurm ORCH_INIT exceeds 120 KiB")
    write_marker(slot / "manifest.json", manifest)
    return raw


def batch_script(
    slot: Path, spec: EnsureSpec, stop_by: float, remote: RemoteConfig, *, reusable: bool = False
) -> BatchScript:
    # The trusted scheduler delivers the launch field. Remove it before starting the agent.
    script = BatchScript(f"""#!/bin/sh
exec {shlex.quote(remote.python)} -I - <<'ML_ORCH_AGENT'
import os,sys,subprocess,tempfile,json,hashlib
data=os.environ.pop('ORCH_INIT').encode()
os.umask(0o077)
os.chdir({str(slot.resolve())!r})
from pathlib import Path
from multiprocessing.connection import Listener
slot=Path.cwd()
init=json.loads(data)
if digest:=init.pop("manifest_sha256",None):
    raw=Path("manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest: raise SystemExit("invalid manifest")
    stores,groups=init["access_plan"]["stores"],json.loads(raw)
    if len(stores)!=len(groups): raise SystemExit("invalid manifest length")
    for plan,items in zip(stores,groups):
        plan["reads"]=items
    data=json.dumps(init).encode()
    del raw,stores,groups
del init
listener=None
if {reusable!r}:
    listener=Listener()
    Path("handoff").write_text(listener.address)
with tempfile.TemporaryDirectory(dir=slot) as directory:
    source=Path(directory)/"node_agent.py"
    source.write_bytes({AGENT.read_bytes()!r})
    flags=getattr(subprocess,"CREATE_NO_WINDOW",0)
    while True:
        try: boot=(slot/"agent_boot.log").open("ab")
        except OSError: boot=open(os.devnull,"ab")
        with boot:
            rc=subprocess.run([sys.executable,"-I",str(source)],cwd=slot,input=data,stderr=boot,creationflags=flags).returncode
        if rc or not listener or not (slot/"clean").exists(): sys.exit(rc)
        while True:
            with listener.accept() as conn, (slot.parent/".lock").open("a+b") as lock:
                data=conn.recv_bytes()
                if os.name=="nt":
                    import msvcrt
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(),msvcrt.LK_LOCK,1)
                else:
                    import fcntl
                    fcntl.flock(lock,fcntl.LOCK_EX)
                did,generation,task=json.loads(data)["fence"].split(":")
                target=slot.parent/str(int(generation))
                if (slot.parent/"release").exists(): raise SystemExit(1)
                if (int(generation)<=int(slot.name) or (target/"aborted").exists()
                    or json.loads(data)["fence"]!=(target/"task").read_text()):
                    continue
                (target/"accepted").touch()
                slot=target
                try: conn.send_bytes(b"ok")
                except OSError: pass
                break
ML_ORCH_AGENT
""")
    script.assignment = batch_assignment(slot, spec, stop_by)
    return script


def bootstrap(
    slot: Path,
    spec: EnsureSpec,
    stop_by: float,
    gpus: tuple[int, ...] | None = None,
    *,
    remote_root: str = "~/.ml-orch-v2",
    create_by: float | None = None,
    forwarded_hosts: tuple[str, ...] = (),
) -> str:
    return f"""import os,sys,time,fcntl,subprocess
from pathlib import Path
os.umask(0o077)
root=Path({remote_root!r}).expanduser().resolve()/{slot.parent.name!r}
slot=root/{slot.name!r}
slot.mkdir(parents=True,exist_ok=True)
guard=(slot/'.boot.lock').open('a')
fcntl.flock(guard,fcntl.LOCK_EX)
if (root/'release').exists() or (slot/'aborted').exists() or time.time()>={min(create_by or stop_by, stop_by)!r}: sys.exit(1)
fence=slot/'fence'
if fence.exists() and fence.read_text()!={spec.fence!r}: sys.exit(1)
def started():
    if fence.exists():
        print('ALREADY_STARTED')
        sys.exit(0)
    sys.exit(3)
if (slot/'clean').exists(): started()
if (slot/'alive').exists():
    with (slot/'alive').open('r+b') as marker:
        try: fcntl.flock(marker,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: started()
if any((slot/p).exists() for p in ('alive','pid','sandbox','launching')):
    print('ALREADY_DEAD')
    sys.exit(3)
locks=[]
for gpu in {gpus or ()!r}:
    lock_dir=Path.home()/'.ml-orch-v2'
    lock_dir.mkdir(exist_ok=True)
    locks.append((lock_dir/f'gpu-{{gpu}}').open('a'))
    fcntl.flock(locks[-1],fcntl.LOCK_EX|fcntl.LOCK_NB)
if (root/'release').exists() or time.time()>={min(create_by or stop_by, stop_by)!r}: sys.exit(1)
fence.write_text({spec.fence!r})
(slot/'launching').touch()
r,w=os.pipe()
null=subprocess.DEVNULL
forwarded={forwarded_hosts!r}
if forwarded:
    prior=(os.environ.get('NO_PROXY'),os.environ.get('no_proxy'))
    os.environ['NO_PROXY']=os.environ['no_proxy']=','.join(filter(None,(*prior,*forwarded)))
try: boot=(slot/"agent_boot.log").open("ab")
except OSError: boot=open(os.devnull,"ab")
with boot:
    child=subprocess.Popen([sys.executable,'-I','-c',{AGENT.read_text(encoding="utf8")!r},str(r)],
    cwd=slot,start_new_session=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),stdin=null,stdout=null,stderr=boot,
    pass_fds=(r,*(f.fileno() for f in locks)))
os.close(r)
(slot/'pid').write_text(str(child.pid))
(slot/'birth').write_text(Path(f'/proc/{{child.pid}}/stat').read_text().rsplit(')',1)[1].split()[19])
with os.fdopen(w,'w') as out:
    out.write({assignment(spec, stop_by, gpus)!r})
for _ in range(200):
    if (slot/'alive').exists(): break
    if child.poll() is not None: sys.exit(1)
    time.sleep(.05)
else: sys.exit(1)
"""


def control_source(path: str, payload: Json) -> str:
    return f"""import os,json,sys,time
from pathlib import Path
from tempfile import NamedTemporaryFile
from multiprocessing.connection import Client
Json=dict
{inspect.getsource(lock_agent)}
{inspect.getsource(control)}
control(Path({path!r}).expanduser().resolve(),{payload!r})
"""


# Per-operation guard, never shared mutable state on a provider used by parallel runs.
_cancel: ContextVar[Callable[[], bool] | None] = ContextVar("launch_cancel", default=None)


@contextmanager
def transport_guard(cancelled: Callable[[], bool]) -> Iterator[None]:
    token = _cancel.set(cancelled)
    try:
        yield
    finally:
        _cancel.reset(token)


def transport_cancelled() -> bool:
    guard = _cancel.get()
    return guard is not None and guard()


class DetachedLease:
    def transport_timeout(
        self,
        did: str | None,
        delay: int,
        deadline: float | None,
        cancelled: Callable[[], bool] | None = None,
    ) -> float:
        guard = cancelled or _cancel.get()
        for pause in (delay, 0):
            if (did and (lease(self.root, did) / "release").exists()) or (guard and guard()):
                raise OSError("lease cancelled")
            timeout = self.remote.control_timeout_s
            if deadline is not None:
                remaining = deadline - time.time()
                if remaining <= pause:
                    raise TimeoutError("control deadline")
                timeout = min(timeout, remaining)
            if not pause:
                return timeout
            if pause <= 4:
                time.sleep(pause)
                continue
            slept = 0.0
            while slept < pause:
                if (did and (lease(self.root, did) / "release").exists()) or (guard and guard()):
                    raise OSError("lease cancelled")
                step = min(1.0, pause - slept)
                if deadline is not None and time.time() + step >= deadline:
                    raise TimeoutError("control deadline")
                time.sleep(step)
                slept += step
        raise TimeoutError

    root: Path
    runner: Runner
    remote: RemoteConfig

    def connection(self, did: str) -> tuple[list[str], str]:
        raise NotImplementedError

    def remote_python(self, did: str) -> str:
        return self.remote.python

    @contextmanager
    def _ssh_attempt(
        self,
        did: str,
        delay: int,
        deadline: float | None,
        cancelled: Callable[[], bool] | None,
    ) -> Iterator[float]:
        """A provider can keep its preflight valid through one SSH invocation."""
        yield self.transport_timeout(did, delay, deadline, cancelled)

    def _invoke_ssh(
        self, command: list[str], source: str, timeout: float, *, first: bool
    ) -> subprocess.CompletedProcess[str]:
        runner = _run_ssh if self.runner is run else self.runner
        try:
            return invoke("ssh", runner, command, input=source, timeout=timeout)
        except (FileNotFoundError, PermissionError, _process.ControlNotStarted) as exc:
            # Only injected runners need the legacy missing-executable convention.
            if runner is _run_ssh and not isinstance(exc, _process.ControlNotStarted):
                raise
            # A failed local retry cannot rule out a lost ACK from a previous attempt.
            if first:
                raise _process.ControlNotStarted("SSH process could not start") from None
            raise OSError("SSH retry could not start") from None

    def _execute_until(
        self,
        did: str,
        command: list[str],
        source: str,
        retry_until: float,
        deadline: float | None,
        cancelled: Callable[[], bool] | None,
    ) -> str:
        backoffs = (0, 2, 4, 8, 15)
        idx = 0
        retry_limit = min(retry_until, deadline) if deadline is not None else retry_until
        while True:
            delay = backoffs[min(idx, len(backoffs) - 1)]
            idx += 1
            if idx > 1:
                rem_retry = retry_limit - time.time()
                if rem_retry <= 0:
                    break
                delay = min(delay, int(rem_retry))
            with self._ssh_attempt(did, delay, deadline, cancelled) as timeout:
                try:
                    reply = self._invoke_ssh(command, source, timeout, first=idx == 1)
                except (TimeoutError, subprocess.TimeoutExpired):
                    if time.time() >= retry_limit:
                        raise
                    continue
            if not reply.returncode:
                return reply.stdout.strip()
            if reply.returncode != 255 or time.time() >= retry_limit:
                break
        raise OSError("remote control unavailable")

    def execute(
        self,
        did: str,
        source: str,
        *,
        retry: bool = False,
        deadline: float | None = None,
        cancelled: Callable[[], bool] | None = None,
        retry_until: float | None = None,
    ) -> str:
        ssh, host = self.connection(did)
        command = self.remote.python_cmd(ssh, host, python=self.remote_python(did))
        if retry and retry_until is not None:
            return self._execute_until(did, command, source, retry_until, deadline, cancelled)
        for delay in (0, 2, 4):
            with self._ssh_attempt(did, delay, deadline, cancelled) as timeout:
                reply = self._invoke_ssh(command, source, timeout, first=delay == 0)
            if not reply.returncode:
                return reply.stdout.strip()
            if not retry or reply.returncode != 255:
                break
        raise OSError("remote control unavailable")

    def start(
        self,
        slot: Path,
        spec: EnsureSpec,
        stop_by: float,
        gpus: tuple[int, ...] | None = None,
        *,
        create_by: float | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        did = slot.parent.name
        bound = min(create_by or stop_by, stop_by)
        retry_until = (
            min(time.time() + self.remote.startup_timeout_s, bound)
            if int(slot.name) == 1 and self.remote.startup_timeout_s > 0
            else None
        )
        # AutoDL always sets up forwards. SSH targets opt in and Colab has no tunnel manager.
        tunnels: ReverseTunnelManager | None = getattr(self, "_tunnels", None)
        forwarded = (
            tunnels.proxy_bypass_hosts(spec.access_plan)
            if tunnels is not None and getattr(self, "reverse_tunnel", True)
            else ()
        )
        try:
            self.execute(
                did,
                bootstrap(
                    slot,
                    spec,
                    stop_by,
                    gpus,
                    remote_root=self.remote.remote_root,
                    create_by=create_by,
                    forwarded_hosts=forwarded,
                ),
                cancelled=cancelled,
                retry=True,
                deadline=bound,
                retry_until=retry_until,
            )
        except _process.ControlNotStarted:
            raise BootstrapFailed("SSH bootstrap process could not start") from None
        except (OSError, subprocess.SubprocessError) as exc:
            (slot / "uncertain").touch()
            if int(slot.name) == 1:
                raise
            try:
                state = self.state(
                    slot, deadline=min(create_by or stop_by, stop_by), cancelled=cancelled
                )
                if state in ("running", "finished"):
                    return
                if state == "unstarted" and self.abort_unstarted(did, int(slot.name)):
                    raise WarmHandoffUnstarted(did) from exc
            except (OSError, subprocess.SubprocessError):
                pass
            raise PendingVerify(did, detail=redact(f"{type(exc).__name__}: {exc}")[:512]) from exc

    def abort_unstarted(self, device_lease_id: str, generation: int) -> bool:
        if generation < 2:
            return False
        slot = lease(self.root, device_lease_id) / str(generation)
        if (slot / "aborted").exists():
            return True
        try:
            answer = self.execute(
                device_lease_id,
                f"""import fcntl,os
from pathlib import Path
os.umask(0o077)
slot=Path({self.remote.remote_root!r}).expanduser()/{device_lease_id!r}/{str(generation)!r}
slot.mkdir(exist_ok=True,parents=True)
with (slot/'.boot.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if not any((slot/p).exists() for p in ('alive','pid','sandbox','clean','launching')):
        (slot/'aborted').touch()
        print('aborted')
""",
            )
            if answer == "aborted":
                slot.mkdir(parents=True, exist_ok=True)
                (slot / "aborted").touch()
                return True
        except (OSError, subprocess.SubprocessError):
            pass
        return False

    def health_check(
        self,
        device_lease_id: str,
        *,
        hardware: str = "",
        min_free_disk_gb: float = 1.0,
        deadline: float | None = None,
        deep: bool = False,
    ) -> HealthResult:
        try:
            lease(self.root, device_lease_id)
            source = health.source(
                f"{self.remote.remote_root}/{device_lease_id}",
                hardware,
                getattr(self, "gpus", None),
                deep,
            )
            return health.result(
                self.execute(
                    device_lease_id,
                    source,
                    retry=True,
                    deadline=min(time.time() + 20, deadline or float("inf")),
                ),
                min_free_disk_gb,
            )
        except Exception:  # noqa: BLE001 - probes fail closed
            return health.failed()

    def send_control(self, did: str, gen: int, payload: Json) -> None:
        lease(self.root, did)
        self.execute(did, control_source(f"{self.remote.remote_root}/{did}/{gen}", payload))

    def state(
        self, slot: Path, *, deadline: float | None = None, cancelled: Callable[[], bool] | None = None
    ) -> str:
        did = slot.parent.name
        result = self.execute(
            did,
            f"""from pathlib import Path
import fcntl,sys
slot=Path({self.remote.remote_root!r}).expanduser()/{did!r}/{slot.name!r}
if not slot.is_dir():
    print('unstarted')
    sys.exit(0)
guard=(slot/'.boot.lock').open('a')
try: fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:
    print('unknown')
    sys.exit(0)
if (slot/'clean').exists():
    print('finished')
elif (slot/'alive').exists():
    with (slot/'alive').open('r+b') as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: print('running')
        else: print('lost')
elif any((slot/p).exists() for p in ('pid','sandbox','launching')): print('lost')
else: print('unstarted')
""",
            retry=True,
            deadline=deadline,
            cancelled=cancelled,
        )
        if result not in ("running", "finished", "lost", "unstarted", "unknown"):
            raise OSError("missing remote process state")
        return result
