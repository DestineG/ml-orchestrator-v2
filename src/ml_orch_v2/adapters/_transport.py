"""Shared SSH command construction, lease cleanup and durable reverse tunnels."""

import json
import logging
import os
import re
import shlex
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import closing, suppress
from pathlib import Path
from urllib.parse import urlsplit

from ..types import Json
from . import _process
from .remote import RemoteConfig, Runner, checked, invoke, slot_lock, write_marker

HOST_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,253}[A-Za-z0-9])?$")


def extract_loopback_ports(plan: Json) -> tuple[int, ...]:
    ports: set[int] = set()
    for store in plan.get("stores", ()):
        if not isinstance(store, dict) or store.get("driver") != "http":
            continue
        urls = [store.get("namespace")]
        urls.extend(item.get("uri") for item in store.get("reads", ()) if isinstance(item, dict))
        for url in urls:
            if not isinstance(url, str):
                continue
            u = urlsplit(url)
            if u.hostname in ("127.0.0.1", "localhost", "::1") and u.port and 1 <= u.port <= 65535:
                ports.add(u.port)
    return tuple(sorted(ports))


def build_ssh_args(
    remote: RemoteConfig,
    *,
    ssh_args: tuple[str, ...] = (),
    port: int | None = None,
    identity: str | Path | None = None,
    known_hosts: str | Path | None = None,
    accept_new: bool = False,
) -> list[str]:
    """Build the SSH prefix, leaving keepalives and destination to each operation."""
    args = remote.ssh(*ssh_args)
    if accept_new:
        args.extend(["-o", "StrictHostKeyChecking=accept-new"])
    if known_hosts is not None:
        kh = Path(known_hosts).expanduser().resolve().as_posix()
        args.extend(["-o", f'UserKnownHostsFile="{kh}"'])
    if port is not None:
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("invalid SSH port")
        args.extend(["-p", str(port)])
    if identity:
        args.extend(["-i", str(Path(identity).expanduser())])
    return args


def _python_cmd(ssh: list[str], host: str, remote: RemoteConfig) -> list[str]:
    return [*ssh, *remote.keepalive(), "--", host, shlex.quote(remote.python), "-I", "-"]


def probe_python(
    runner: Runner, ssh: list[str], host: str, remote: RemoteConfig, *, deadline: float | None = None
) -> tuple[int, int]:
    """Check the exact interpreter used by the detached agent before bootstrap."""
    timeout = remote.control_timeout_s
    if deadline is not None:
        timeout = min(timeout, deadline - time.time())
        if timeout <= 0:
            raise TimeoutError("SSH Python probe deadline exceeded")
    result = invoke(
        "ssh",
        runner,
        _python_cmd(ssh, host, remote),
        input="import sys\nprint('%d.%d' % sys.version_info[:2])\n",
        timeout=timeout,
    )
    if result.returncode == 255:
        raise ConnectionError("SSH unavailable during Python probe")
    match = re.fullmatch(r"([0-9]{1,3})[. ]([0-9]{1,3})", (result.stdout or "").strip())
    if result.returncode or not match:
        raise OSError("SSH Python probe failed, remote Python >= 3.8 required")
    version = int(match[1]), int(match[2])
    if version < (3, 8):
        raise OSError(f"remote Python >= 3.8 required, found {version[0]}.{version[1]}")
    return version


def cleanup_lease(runner: Runner, ssh: list[str], host: str, remote: RemoteConfig, did: str) -> None:
    """Fence a late bootstrap, validate process groups, and remove only this lease's slots."""
    cleanup = f"""import os,signal,time,shutil
from pathlib import Path
root=Path({remote.remote_root!r}).expanduser().resolve()/{did!r}
root.mkdir(parents=True,exist_ok=True)
(root/'release').touch()
for slot in root.iterdir():
    if not slot.name.isdecimal(): continue
    guard=(slot/'.boot.lock').open('a')
    if os.name!='nt':
        import fcntl
        fcntl.flock(guard,fcntl.LOCK_EX)
    for marker in ('child_pgid','pid'):
        try:
            pid=int((slot/marker).read_text())
            def alive():
                stat=Path(f'/proc/{{pid}}/stat').read_text().rsplit(')',1)[1].split()
                match=stat[19]==(slot/'birth').read_text() if marker=='pid' else Path(f'/proc/{{pid}}/cwd').resolve(strict=True)==slot.resolve()
                return pid>1 and stat[0]!='Z' and match and os.getpgid(pid)==pid
            signals=(signal.SIGKILL,) if marker=='child_pgid' else (signal.SIGTERM,signal.SIGKILL)
            for sig in signals:
                if not alive(): break
                os.killpg(pid,sig)
                time.sleep(.25)
            if alive(): raise RuntimeError('still running')
        except (ProcessLookupError,FileNotFoundError):
            continue
        except PermissionError:
            raise SystemExit('unable to confirm process group cleanup')
    # A killed agent may leave read-only staging directories behind.
    sandbox=slot/'sandbox'
    if sandbox.is_dir() and sandbox.resolve()==sandbox:
        for directory,_,_ in os.walk(sandbox):
            os.chmod(directory,0o700)
    shutil.rmtree(slot)
cache=root/'_cache'
if cache.is_dir() and not cache.is_symlink() and cache.resolve() == cache: shutil.rmtree(cache)
"""
    cmd = _python_cmd(ssh, host, remote)
    checked(invoke("ssh", runner, cmd, input=cleanup, timeout=remote.control_timeout_s))


class ReverseTunnelManager:
    """Own SSH processes and the durable desired/bound port sets for each lease."""

    def __init__(
        self,
        remote: RemoteConfig,
        ssh_base_args_fn: Callable[[Path, str, int], list[str]] | None = None,
        ssh_target_fn: Callable[[str], str] | str | None = None,
        token_env: str | None = None,
        *,
        ssh_base_args: Callable[[Path, str, int], list[str]] | None = None,
        launcher: Callable[[list[str]], subprocess.Popen[bytes]] | None = None,
        process_birth: Callable[[int], int | None] | None = None,
        terminate_pid: Callable[[int, int], None] | None = None,
    ) -> None:
        if launcher is not None and (process_birth is None or terminate_pid is None):
            raise ValueError("custom tunnel_launcher requires process_birth and terminate_pid")
        # Existing callers supplied (remote, ssh_base_args, token_env).
        if isinstance(ssh_target_fn, str):
            token_env, ssh_target_fn = ssh_target_fn, None
        if ssh_target_fn is None:
            ssh_target_fn = (lambda host: "root@" + host) if token_env is not None else str
        if ssh_base_args_fn is None:
            ssh_base_args_fn = ssh_base_args
        if ssh_base_args_fn is None:
            raise TypeError("ssh_base_args_fn is required")
        self.remote = remote
        self._ssh_base_args = ssh_base_args_fn
        self._ssh_target = ssh_target_fn
        self.token_env = token_env
        self._launcher = launcher
        self._process_birth = _process.process_birth if process_birth is None else process_birth
        self._terminate_pid = _process.terminate_pid if terminate_pid is None else terminate_pid
        self._procs: dict[str, subprocess.Popen[bytes]] = {}

    def _read_meta(self, d: Path, filename: str = "tunnel.json") -> Json | None:
        try:
            data = json.loads((d / filename).read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    @staticmethod
    def _reap(proc: subprocess.Popen[bytes]) -> None:
        if proc.poll() is None:
            with suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                with suppress(OSError):
                    proc.kill()
                proc.wait(timeout=2.0)

    def _live_identity(self, meta: Json | None) -> tuple[int, int] | None:
        if not meta:
            return None
        pid, birth = meta.get("pid"), meta.get("birth")
        if type(pid) is not int or pid <= 1 or type(birth) is not int or birth <= 0:
            return None
        current = self._process_birth(pid)
        return (pid, birth) if type(current) is int and current == birth else None

    def stop_locked(self, d: Path) -> None:
        proc = self._procs.pop(d.name, None)
        if proc is not None:
            self._reap(proc)
        if identity := self._live_identity(self._read_meta(d)):
            self._terminate_pid(*identity)
        (d / "tunnel.json").unlink(missing_ok=True)

    def _ensure_locked(self, d: Path, host: str, port: int, tunnel_ports: tuple[int, ...]) -> None:
        if not tunnel_ports or (d / "release").exists() or (d / "released").exists():
            return
        existing = self._read_meta(d)
        # Migrate legacy combined metadata and persist the union before
        # retiring a dead or undersized tunnel. Failed retries keep this file.
        previous = self._read_meta(d, "tunnel_desired.json") or existing or {}
        ports = set(tunnel_ports)
        if previous.get("host") == host and previous.get("port") == port:
            ports.update(int(p) for p in previous.get("ports", ()))
        if any(type(p) is not int or not 1 <= p <= 65535 for p in ports):
            raise ValueError("invalid tunnel port")
        desired_ports = sorted(ports)
        desired = {"host": host, "port": port, "ports": desired_ports}
        if desired != previous or not (d / "tunnel_desired.json").is_file():
            write_marker(d / "tunnel_desired.json", json.dumps(desired))
        if (
            existing is not None
            and all(existing.get(k) == v for k, v in desired.items())
            and self._live_identity(existing)
        ):
            return
        if existing is not None or d.name in self._procs:
            self.stop_locked(d)

        self._bind(d, self._launch(d, host, port, desired_ports), desired)

    def _bind(self, d: Path, proc: subprocess.Popen[bytes], desired: Json) -> None:
        reader: threading.Thread | None = None
        stdout = getattr(proc, "stdout", None)
        bound = False
        try:
            if stdout is not None:
                ready_line: list[bytes] = []

                def read_ready() -> None:
                    with suppress(OSError, ValueError), closing(stdout):
                        ready_line.append(stdout.readline(256))

                reader = threading.Thread(target=read_ready, name="autodl-tunnel-ready", daemon=True)
                reader.start()
                reader.join(timeout=float(self.remote.connect_timeout_s))
                if not ready_line or ready_line[0].strip() != b"TUNNEL_READY":
                    raise OSError("SSH reverse tunnel failed to bind")
            if proc.poll() is not None:
                raise OSError(f"SSH reverse tunnel exited immediately (rc={proc.returncode})")
            if type(proc.pid) is not int or proc.pid <= 1:
                raise OSError("SSH reverse tunnel has no verifiable PID")
            birth = self._process_birth(proc.pid)
            if type(birth) is not int or birth <= 0:
                raise OSError("SSH reverse tunnel has no verifiable birth timestamp")
            write_marker(d / "tunnel.json", json.dumps(dict(desired, pid=proc.pid, birth=birth)))
            self._procs[d.name] = proc
            bound = True
        finally:
            try:
                if not bound:
                    self._reap(proc)
            finally:
                if reader is not None and reader.ident is not None:
                    reader.join(timeout=2.0)
                elif stdout is not None:
                    stdout.close()
                if stderr := getattr(proc, "stderr", None):
                    with suppress(OSError):
                        stderr.close()

    def _launch(self, d: Path, host: str, port: int, ports: list[int]) -> subprocess.Popen[bytes]:
        cmd = self._ssh_base_args(d, host, port).copy()
        cmd.extend(["-o", "ExitOnForwardFailure=yes", *self.remote.keepalive()])
        for lp in ports:
            cmd.extend(["-R", f"127.0.0.1:{lp}:127.0.0.1:{lp}"])
        cmd.extend(["--", self._ssh_target(host), "printf 'TUNNEL_READY\\n'; exec sleep 2147483647"])

        if self._launcher is not None:
            return self._launcher(cmd)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        return subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={k: v for k, v in os.environ.items() if k != self.token_env},
            start_new_session=(os.name != "nt"),
            creationflags=flags if os.name == "nt" else 0,
        )

    def ensure(self, d: Path, host: str, port: int, tunnel_ports: tuple[int, ...]) -> None:
        with slot_lock(d):
            self._ensure_locked(d, host, port, tunnel_ports)

    def maybe_heal(self, d: Path) -> None:
        if not any((d / path).is_file() for path in ("tunnel_desired.json", "tunnel.json")):
            return
        try:
            with slot_lock(d):
                if (d / "release").exists() or (d / "released").exists():
                    return
                meta = self._read_meta(d, "tunnel_desired.json") or self._read_meta(d)
                if not meta:
                    raise ValueError("missing tunnel configuration")
                ports = tuple(int(p) for p in meta["ports"])
                self._ensure_locked(d, str(meta["host"]), int(meta["port"]), ports)
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
            logging.getLogger(__name__).warning(
                "tunnel reconnect failed (%s), will retry on next inspection", type(exc).__name__
            )
