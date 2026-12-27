"""Shared SSH command construction, lease cleanup and durable reverse tunnels."""

import getopt
import json
import logging
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import closing, suppress
from pathlib import Path
from urllib.parse import urlsplit

from ..agent.node_agent import endpoint
from ..types import Json
from . import _process
from .remote import RemoteConfig, Runner, checked, invoke, slot_lock, transport_cancelled, write_marker

HOST_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,253}[A-Za-z0-9])?$")
type Endpoint = tuple[str, int]
type TunnelPorts = tuple[int, ...] | tuple[Endpoint, ...]


def _storage_urls(store: Json) -> Iterator[object]:
    yield store.get("namespace")
    for item in store.get("reads", ()):
        if isinstance(item, dict):
            yield item.get("uri")
    # The agent prefers "METHOD uri" to a bare URI. Include write overrides,
    # whose final output names may not yet be known when starting the tunnel.
    urls = store.get("urls")
    if isinstance(urls, dict):
        for key in urls:
            if not isinstance(key, str):
                continue
            method, sep, uri = key.partition(" ")
            if not sep or "://" in method:
                method, uri = "GET", key
            if method in ("GET", "PUT"):
                yield endpoint(store, uri, method)[0]


def extract_loopback_endpoints(access_plan: Json) -> tuple[Endpoint, ...]:
    endpoints: set[Endpoint] = set()
    for store in access_plan.get("stores", ()):
        if not isinstance(store, dict) or store.get("driver") != "http":
            continue
        for url in _storage_urls(store):
            if not isinstance(url, str):
                continue
            try:
                u = urlsplit(url)
                host = "127.0.0.1" if u.hostname == "localhost" else u.hostname
                if u.scheme in ("http", "https") and (port := u.port) and host in ("127.0.0.1", "::1"):
                    endpoints.add((host, port))
            except ValueError:
                raise ValueError("invalid HTTP storage endpoint") from None
    return tuple(sorted(endpoints, key=lambda pair: (pair[1], pair[0])))


def extract_loopback_ports(access_plan: Json) -> tuple[int, ...]:
    """Compatibility view for callers that need only the distinct port numbers."""
    return tuple(sorted({port for _, port in extract_loopback_endpoints(access_plan)}))


def ssh_options(argv: list[str]) -> list[tuple[str, str]]:
    """Parse clustered switches and preserve option values that look like switches."""
    flags = "1246AaCfGgKkMNnqsTtVvXxYy"
    values = "B:b:c:D:E:e:F:I:i:J:L:l:m:O:o:P:p:Q:R:S:W:w:"
    try:
        options, positional = getopt.getopt(argv, flags + values)
    except getopt.GetoptError:
        raise ValueError("invalid SSH arguments") from None
    if positional:
        raise ValueError("unexpected SSH destination in ssh_args")
    return options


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


class RemotePythonError(OSError):
    """An SSH reply proves the host was reached, but Python is unusable."""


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
        remote.python_cmd(ssh, host),
        input="import sys\nprint('%d.%d' % sys.version_info[:2])\n",
        timeout=timeout,
    )
    if result.returncode == 255 or result.returncode < 0:
        raise ConnectionError("SSH unavailable during Python probe")
    match = re.fullmatch(r"([0-9]{1,3})[. ]([0-9]{1,3})", (result.stdout or "").strip())
    if result.returncode or not match:
        raise RemotePythonError("SSH Python probe failed, remote Python >= 3.8 required")
    version = int(match[1]), int(match[2])
    if version < (3, 8):
        raise RemotePythonError(f"remote Python >= 3.8 required, found {version[0]}.{version[1]}")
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
    cmd = remote.python_cmd(ssh, host)
    checked(invoke("ssh", runner, cmd, input=cleanup, timeout=remote.control_timeout_s))


def _endpoints(values: object) -> set[Endpoint]:
    """Legacy leases store only port numbers and always bound IPv4."""
    if not isinstance(values, (tuple, list)):
        raise TypeError("invalid tunnel endpoints")
    endpoints: set[Endpoint] = set()
    for value in values:
        if isinstance(value, (tuple, list)) and len(value) == 2:
            addr, port = value
        else:
            addr, port = "127.0.0.1", value
        if addr not in ("127.0.0.1", "::1") or type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("invalid tunnel endpoint")
        endpoints.add((addr, port))
    return endpoints


def _saved_endpoints(meta: Json) -> set[Endpoint]:
    return _endpoints(meta.get("endpoints", meta.get("ports", ())))


def _remaining(d: Path, deadline: float | None, cancelled: Callable[[], bool] | None) -> float:
    if (
        (d / "release").exists()
        or (d / "released").exists()
        or transport_cancelled()
        or (cancelled and cancelled())
    ):
        raise OSError("SSH reverse tunnel cancelled")
    remaining = float("inf") if deadline is None else deadline - time.time()
    if remaining <= 0:
        raise TimeoutError("SSH reverse tunnel deadline exceeded")
    return remaining


class ReverseTunnelManager:
    """Own SSH processes and the durable desired/bound port sets for each lease."""

    def __init__(
        self,
        remote: RemoteConfig,
        ssh_base_args_fn: Callable[[Path, str, int], list[str]],
        ssh_target_fn: Callable[[str], str] | str | None = None,
        token_env: str | None = None,
        *,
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
        self.remote = remote
        self._ssh_base_args = ssh_base_args_fn
        self._ssh_target = ssh_target_fn
        self.token_env = token_env
        self._launcher = launcher
        self._process_birth = (
            _process.checked_birth
            if process_birth is None or process_birth is _process.process_birth
            else process_birth
        )
        self._terminate_pid = _process.terminate_pid if terminate_pid is None else terminate_pid
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._terminating: dict[str, threading.Thread] = {}

    def _read_meta(self, d: Path, filename: str = "tunnel.json") -> Json | None:
        try:
            data = json.loads((d / filename).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except ValueError:
            raise OSError("invalid SSH tunnel metadata") from None
        if not isinstance(data, dict):
            raise OSError("invalid SSH tunnel metadata")
        return data

    @staticmethod
    def _reap(proc: subprocess.Popen[bytes]) -> bool:
        # An injected process can fail at any step. Keep trying through kill
        # and require a successful poll or wait to confirm the process exited.
        with suppress(Exception):
            if proc.poll() is not None:
                return True
        for signal in (proc.terminate, proc.kill):
            with suppress(Exception):
                signal()
            with suppress(Exception):
                proc.wait(timeout=0.25)
                return True
        return False

    def _discard_startup(self, d: Path, proc: subprocess.Popen[bytes]) -> None:
        self._procs[d.name] = proc
        if self._reap(proc):
            self._procs.pop(d.name, None)
            return
        # A failed bind is never evidence of a usable forward. Save only its
        # verified identity so a later release can retry cleanup after restart.
        if type(proc.pid) is not int or proc.pid <= 1:
            return
        birth = self._process_birth(proc.pid)
        if type(birth) is int and birth > 0 and proc.poll() is None:
            write_marker(d / "tunnel.json", json.dumps({"pid": proc.pid, "birth": birth}))

    def _live_identity(self, meta: Json | None) -> tuple[int, int] | None:
        if meta is None:
            return None
        pid, birth = meta.get("pid"), meta.get("birth")
        if type(pid) is not int or pid <= 1 or type(birth) is not int or birth <= 0:
            raise OSError("invalid SSH reverse tunnel process identity")
        current = self._process_birth(pid)
        if current is not None and (type(current) is not int or current <= 0):
            raise OSError("invalid SSH reverse tunnel process identity")
        return (pid, birth) if current == birth else None

    def _terminate_bounded(self, did: str, identity: tuple[int, int]) -> None:
        # Retries under the same lease lock must not stack up wedged callbacks.
        pending = self._terminating.get(did)
        if pending is not None and pending.is_alive():
            raise TimeoutError("SSH reverse tunnel termination pending")
        errors: list[BaseException] = []

        def terminate() -> None:
            try:
                self._terminate_pid(*identity)
            except BaseException as exc:  # noqa: BLE001 - re-raise on the calling thread
                errors.append(exc)

        # Executor workers are joined at interpreter exit. Only this caller
        # may confirm death or remove the marker, even if the callback returns late.
        worker = threading.Thread(target=terminate, name="ssh-tunnel-stop", daemon=True)
        worker.start()
        worker.join(timeout=min(0.25, self.remote.control_timeout_s))
        if worker.is_alive():
            self._terminating[did] = worker
            raise TimeoutError("SSH reverse tunnel termination timed out")
        if errors:
            raise errors[0]

    def stop_locked(self, d: Path) -> None:
        proc = self._procs.get(d.name)
        reaped = proc is None or self._reap(proc)
        meta = self._read_meta(d)
        if identity := self._live_identity(meta):
            self._terminate_bounded(d.name, identity)
            deadline = time.monotonic() + 0.5
            while self._live_identity(meta) == identity:
                if time.monotonic() >= deadline:
                    raise OSError("SSH reverse tunnel termination not confirmed")
                time.sleep(0.025)
        elif not reaped and not meta:
            raise OSError("SSH reverse tunnel termination not confirmed")
        self._procs.pop(d.name, None)
        self._terminating.pop(d.name, None)
        (d / "tunnel.json").unlink(missing_ok=True)

    def _ensure_locked(
        self,
        d: Path,
        host: str,
        port: int,
        endpoints: set[Endpoint],
        deadline: float | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        if not endpoints:
            return
        _remaining(d, deadline, cancelled)
        existing = self._read_meta(d)
        # Migrate legacy combined metadata and persist the union before
        # retiring a dead or undersized tunnel. Failed retries keep this file.
        previous = self._read_meta(d, "tunnel_desired.json") or existing or {}
        if previous.get("host") == host and previous.get("port") == port:
            endpoints.update(_saved_endpoints(previous))
        ordered = sorted(endpoints, key=lambda pair: (pair[1], pair[0]))
        desired = {
            "host": host,
            "port": port,
            "ports": sorted({p for _, p in ordered}),
            "endpoints": [list(pair) for pair in ordered],
        }
        if desired != previous or not (d / "tunnel_desired.json").is_file():
            write_marker(d / "tunnel_desired.json", json.dumps(desired))
        if (
            existing is not None
            and existing.get("host") == host
            and existing.get("port") == port
            and _saved_endpoints(existing) == endpoints
            and self._live_identity(existing)
        ):
            return
        if existing is not None or d.name in self._procs:
            self.stop_locked(d)

        _remaining(d, deadline, cancelled)
        self._bind(d, self._launch(d, host, port, ordered), desired, deadline, cancelled)

    def _bind(
        self,
        d: Path,
        proc: subprocess.Popen[bytes],
        desired: Json,
        deadline: float | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        reader: threading.Thread | None = None
        stdout = getattr(proc, "stdout", None)
        bound = False
        try:
            if stdout is not None:
                ready_line: list[bytes] = []

                def read_ready() -> None:
                    with suppress(Exception), closing(stdout):
                        ready_line.append(stdout.readline(256))

                reader = threading.Thread(target=read_ready, name="autodl-tunnel-ready", daemon=True)
                reader.start()
                end = time.monotonic() + min(
                    self.remote.connect_timeout_s, _remaining(d, deadline, cancelled)
                )
                while reader.is_alive():
                    left = min(end - time.monotonic(), _remaining(d, deadline, cancelled))
                    if left <= 0:
                        raise TimeoutError("SSH reverse tunnel readiness timed out")
                    reader.join(timeout=min(0.05, left))
                if not ready_line or ready_line[0].strip() != b"TUNNEL_READY":
                    raise OSError("SSH reverse tunnel failed to bind")
            _remaining(d, deadline, cancelled)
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
            # Preserve the primary bind error even if a custom cleanup callback fails.
            if not bound:
                with suppress(Exception):
                    self._discard_startup(d, proc)
            with suppress(Exception):
                if reader is not None and reader.ident is not None:
                    reader.join(timeout=0.25)
                elif stdout is not None:
                    stdout.close()
            with suppress(Exception):
                if stderr := getattr(proc, "stderr", None):
                    stderr.close()

    def _launch(
        self, d: Path, host: str, port: int, endpoints: list[Endpoint]
    ) -> subprocess.Popen[bytes]:
        cmd = self._ssh_base_args(d, host, port).copy()
        # Unlike -o settings, -S and -M can override earlier multiplexing options.
        if any(key in ("-S", "-M") for key, _ in ssh_options(cmd[1:])):
            raise ValueError("SSH reverse tunnels do not support -S or -M")
        # The recorded PID must own every requested forward. Put our settings
        # first, ahead of the caller's -o options and the client's config files.
        cmd[1:1] = [
            "-o",
            "ControlMaster=no",
            "-o",
            "ControlPath=none",
            "-o",
            "ControlPersist=no",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ClearAllForwardings=no",
        ]
        cmd.extend(self.remote.keepalive())
        for addr, lp in endpoints:
            target = f"[{addr}]" if addr == "::1" else addr
            cmd.extend(["-R", f"{target}:{lp}:{target}:{lp}"])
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

    def ensure(
        self,
        d: Path,
        host: str,
        port: int,
        tunnel_ports: TunnelPorts,
        *,
        deadline: float | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        if not tunnel_ports:
            return
        timeout = min(self.remote.connect_timeout_s, _remaining(d, deadline, cancelled))
        with slot_lock(d, timeout=timeout):
            self._ensure_locked(d, host, port, _endpoints(tunnel_ports), deadline, cancelled)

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
                self._ensure_locked(d, str(meta["host"]), int(meta["port"]), _saved_endpoints(meta))
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
            logging.getLogger(__name__).warning(
                "tunnel reconnect failed (%s), will retry on next inspection", type(exc).__name__
            )
