"""Standalone supervisor. Read one JSON assignment from stdin. No project imports."""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import math
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing, contextmanager, suppress
from contextvars import ContextVar
from io import BufferedReader, BytesIO, RawIOBase
from itertools import count
from multiprocessing.connection import Listener
from pathlib import Path
from subprocess import DEVNULL, PIPE, STDOUT, Popen
from tempfile import mkstemp
from typing import TYPE_CHECKING, Any, BinaryIO, TypedDict
from urllib.parse import quote, urlencode, urljoin, urlsplit
from urllib.request import getproxies, proxy_bypass

if TYPE_CHECKING:
    Json = dict[str, Any]
else:
    Json = dict
Streams = TypedDict("Streams", {"stdin": int, "stdout": int, "stderr": int})
BLOCK = 256 * 1024
TAIL = 64 * 1024
ERRORS = (OSError, ValueError, http.client.HTTPException, subprocess.SubprocessError)


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


def _is_junction(path: Path) -> bool:
    fn = getattr(path, "is_junction", None)
    return bool(fn()) if callable(fn) else False


def _md5() -> Any:
    try:
        return hashlib.md5(usedforsecurity=False)
    except TypeError:
        return hashlib.md5()


def telemetry(root: Path = Path("/sys/fs/cgroup"), proc: Path = Path("/proc/self/cgroup")) -> Json:
    stats = {}
    with suppress(OSError, ValueError):
        if membership := re.search(r"(?m)^0::/(.*)$", proc.read_text()):
            group = (root / membership[1]).resolve()
            if _is_relative_to(group, root.resolve()) and group.is_dir():
                root = group
    with suppress(OSError, ValueError):
        stats["current"] = int((root / "memory.current").read_text())
    fields = {"stat": {"anon", "shmem", "file", "file_dirty"}, "events": {"oom", "oom_kill"}}
    for file, keys in fields.items():
        with suppress(OSError, ValueError):
            lines = (root / ("memory." + file)).read_text().splitlines()
            stats.update((k, int(v)) for k, v in map(str.split, lines) if k in keys)
    return stats


def evict(fd: int, size: int) -> None:
    if size > 16 * 1024**2 and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        with suppress(OSError):
            os.posix_fadvise(fd, 0, 0, vars(os)["POSIX_FADV_DONTNEED"])


_local = threading.local()


def elapsed(start: float) -> int:
    return round((time.monotonic() - start) * 1000)


def transfer_lock(agent: Any) -> threading.Lock:
    # Standalone transfer helpers may run without a supervisor.
    return agent.cache.commit if hasattr(agent, "cache") else _transfer_lock


_transfer_lock = threading.Lock()


def note_retry(op: str, size: int = 0) -> None:
    if a := getattr(_local, "agent", None):
        with transfer_lock(a):
            a.transfer.update(retries=1, retry_bytes=size)
        a.box.append({"op": op, "error_code": "RETRY", "bytes": size})


class Checkpoints:
    """One consumer. Newer sequences supersede the single pending item."""

    def __init__(self, send: Callable[[int, Path], None], release: Path | None = None):
        self.release = release
        self.cancelled = threading.Event()
        self.send = send
        self.pending: tuple[int, Path] | None = None
        self.high = self.superseded = 0
        self.cv = threading.Condition()
        self.deadline: float | None = None
        self.worker = threading.Thread(target=self.consume, daemon=True)
        self.worker.start()

    def stopped(self) -> bool:
        if (self.release and self.release.exists()) or (
            self.deadline is not None and time.time() >= self.deadline
        ):
            self.cancelled.set()
        return self.cancelled.is_set()

    def offer(self, seq: int, file: Path) -> None:
        # The ledger stores signed 64-bit sequences. An invalid high watermark
        # would otherwise supersede every later checkpoint.
        if type(seq) is not int or not 0 < seq < 2**63:
            return
        with self.cv:
            if seq > self.high and self.deadline is None and not self.stopped():
                self.superseded += int(self.pending is not None)
                self.high, self.pending = seq, (seq, file)
                self.cv.notify()

    def consume(self) -> None:
        _local.queue = self
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.deadline is not None or self.pending is not None)
                item, self.pending = self.pending, None
                if not item or self.stopped():
                    return
            try:
                self.send(*item)
            except ERRORS as exc:
                if self.stopped():
                    return
                if a := getattr(_local, "agent", None):
                    a.ckpt["max_stall_ms"] = max(a.ckpt["max_stall_ms"], elapsed(a.upload_start))
                    a.box.append({"op": "checkpoint", "error_code": "IO"})
                print("checkpoint warning:", type(exc).__name__, file=sys.stderr, flush=True)
                with self.cv:
                    permanent = isinstance(exc, (ValueError, FileNotFoundError))
                    if permanent or getattr(exc, "errno", 0) in (400, 403):
                        continue
                    retry = self.deadline is None or time.time() + 0.25 < self.deadline < math.inf
                    if not self.pending and retry:
                        note_retry("checkpoint", getattr(_local, "size", 0))
                        self.pending = item
                        self.cv.wait(0.25)

    def finish(self, deadline: float | None = None, release: Path | None = None) -> None:
        with self.cv:
            self.release = release or self.release
            self.deadline = deadline if deadline is not None else math.inf
            self.cv.notify()
        while self.worker.is_alive():
            if self.stopped():
                with self.cv:
                    self.pending = None
                    self.cv.notify()
                break
            self.worker.join(min(0.05, max(0, self.deadline - time.time())))


def check_checkpoint() -> None:
    # Only the checkpoint worker is cancellable. Receipt delivery stays independent.
    if (queue := getattr(_local, "queue", None)) and queue.stopped():
        raise TimeoutError("checkpoint cancelled")


def training_env(extra: dict[str, str]) -> dict[str, str]:
    blocked = re.compile(
        r"(?i)^(AWS|GOOGLE|GCP|AZURE|COLAB|RCLONE|ML_ORCH|SSH|CLOUD|OPENAI|GITHUB|HF|WANDB|HUGGING_?FACE)_"
        r"|TOKEN|SECRET|PASSWORD|CREDENTIAL|API_KEY|PRIVATE_KEY|ACCESS_KEY"
    )
    safe = {"HF_HOME", "HF_HUB_OFFLINE", "WANDB_MODE", "TOKENIZERS_PARALLELISM"}
    return {k: v for k, v in extra.items() if k in safe or not blocked.search(k)}


def environment(root: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    allowed = {"PATH", "SystemRoot", "WINDIR", "LANG", "LC_ALL", "ROCR_VISIBLE_DEVICES", "PJRT_DEVICE"}
    allowed.update(("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"))
    env = {**{k: os.environ[k] for k in allowed if k in os.environ}, **training_env(extra or {})}
    (root / "control").mkdir(parents=True)
    for directory in ("code", "inputs", "resume", "work", "ckpt", "out"):
        key = {"inputs": "INPUT", "out": "OUTPUT"}.get(directory, directory.upper())
        path = root / directory
        path.mkdir(parents=True)
        env[f"ML_{key}_DIR"] = str(path)
    (root / "ckpt/ready").mkdir()
    env.update(dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(root / "work")))
    return {**env, "ML_STOP_FILE": str(root / "control/STOP"), "PYTHONDONTWRITEBYTECODE": "1"}


def launch(command: list[str], root: Path, env: Json) -> tuple[Popen[bytes], Callable[[], None]]:
    io: Streams = {"stdin": DEVNULL, "stdout": PIPE, "stderr": STDOUT}
    cwd = root / "work"
    if sys.platform == "win32":
        import ctypes

        flags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        kernel = ctypes.WinDLL("kernel32")
        kernel.CreateJobObjectW.restype = ctypes.c_void_p
        job = ctypes.c_void_p(kernel.CreateJobObjectW(None, None))
        if not job:
            raise OSError("job creation failed")
        job_lock = threading.Lock()

        def kill() -> None:
            # Both the deadline guard and the main loop can call this.
            with job_lock:
                if job:
                    try:
                        kernel.TerminateJobObject(job, 1)
                    finally:
                        kernel.CloseHandle(job)
                        job.value = None

        try:
            # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE also covers supervisor crashes.
            info = ctypes.create_string_buffer(144 if sys.maxsize > 2**32 else 112)
            ctypes.c_uint32.from_buffer(info, 16).value = 0x2000
            if not kernel.SetInformationJobObject(job, 9, info, len(info)):
                raise OSError("job configuration failed")
            proc = Popen(command, cwd=cwd, env=env, creationflags=flags, **io)
            try:
                handle = ctypes.c_void_p(int(vars(proc)["_handle"]))
                if not kernel.AssignProcessToJobObject(job, handle):
                    raise OSError("job assignment failed")
                (root.parent / "child_pgid").write_text(str(proc.pid))
            except BaseException:
                with proc:
                    proc.kill()
                raise
        except BaseException:
            kill()
            raise
    else:
        # A dedicated group leader gets EOF even when the supervisor dies by SIGKILL.
        if sys.version_info >= (3, 11):  # noqa: UP036 - remote agent runs on Py3.8+ containers
            watch = "import os,signal; os.read(0,1); os.killpg(0,signal.SIGKILL)"
            leader = Popen(
                [sys.executable, "-IS", "-c", watch],
                stdin=PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                process_group=0,
            )
        else:
            # Stay in the supervisor's session (not setsid) so child os.setpgid(0, leader.pid) works.
            watch = "import os,signal; os.setpgid(0,0); os.write(1,b'1'); os.read(0,1); os.killpg(0,signal.SIGKILL)"
            leader = Popen(
                [sys.executable, "-IS", "-c", watch],
                stdin=PIPE,
                stdout=PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            assert leader.stdout
            ready = leader.stdout.read(1)
            leader.stdout.close()
            if ready != b"1":
                raise OSError("group leader failed to initialize")

        def kill() -> None:
            assert leader.stdin
            leader.stdin.close()
            leader.wait()

        try:
            proc_kw: dict[str, Any] = {}
            setup = ""
            if sys.version_info >= (3, 11):  # noqa: UP036 - remote agent runs on Py3.8+ containers
                if sys.platform == "linux":
                    # Set the death signal before exec, never preexec_fn in a threaded supervisor.
                    setup = (
                        "import ctypes,os,sys; p=int(sys.argv[1]); "
                        "ctypes.CDLL(None).prctl(1,9,0,0,0)==0 and os.getppid()==p "
                        "and os.execvpe(sys.argv[2],sys.argv[2:],os.environ); sys.exit(1)"
                    )
                    command = [str(os.getpid()), *command]
                proc_kw["process_group"] = leader.pid
            elif sys.platform == "linux":
                setup = (
                    "import ctypes,os,sys; p=int(sys.argv[1]); g=int(sys.argv[2]); "
                    "os.setpgid(0,g); "
                    "ctypes.CDLL(None).prctl(1,9,0,0,0)==0 and os.getppid()==p "
                    "and os.execvpe(sys.argv[3],sys.argv[3:],os.environ); sys.exit(1)"
                )
                command = [str(os.getpid()), str(leader.pid), *command]
            else:
                setup = (
                    "import os,sys; os.setpgid(0,int(sys.argv[1])); "
                    "os.execvpe(sys.argv[2],sys.argv[2:],os.environ)"
                )
                command = [str(leader.pid), *command]
            with ExitStack() as pipes:
                if setup:
                    # Popen confirms only the Python wrapper. A successful exec closes
                    # this descriptor, while setup/exec failure writes a single byte.
                    r, w = os.pipe()
                    reader = pipes.enter_context(os.fdopen(r, "rb"))
                    writer = pipes.enter_context(os.fdopen(w, "wb"))
                    proc_kw["pass_fds"] = (w,)
                    wrapper = (
                        "import os,sys\nfd=int(sys.argv.pop(1))\nos.set_inheritable(fd,False)\n"
                        f"try:\n    {setup}\nfinally:\n    os.write(fd,b'1')"
                    )
                    command = [sys.executable, "-IS", "-c", wrapper, str(w), *command]
                proc = Popen(
                    command,
                    cwd=cwd,
                    env=env,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    **proc_kw,
                    **io,
                )
                try:
                    (root.parent / "child_pgid").write_text(str(leader.pid))
                    if setup:
                        writer.close()
                        if reader.read(1):
                            raise OSError("trainer exec failed")
                except BaseException:
                    with proc:
                        proc.kill()
                    raise
        except BaseException:
            kill()
            raise

    return proc, kill


def redact(data: bytes | bytearray | str) -> str:
    text = data if isinstance(data, str) else data.decode(errors="replace")
    return re.sub(
        r"""(?i)(token|secret|password|api[-_]?key|access_key|authorization)["']?\s*[:=]\s*"""
        r"""(?:(?:bearer|basic)\s+)?(?:"[^"\n]*"?|'[^'\n]*'?|[^\s,;]+)""",
        r"\1=[REDACTED]",
        re.sub(r"(?i)\bbearer\s+\S+", "Bearer [REDACTED]", text),
    )


DRIVE = "https://www.googleapis.com"
HTTP_KIND = {308: "resume", 401: "auth", 403: "auth", 404: "missing", 416: "range", 429: "throttle"}


def _is_private_host(host: str) -> bool:
    if host in ("127.0.0.1", "localhost", "::1"):
        return True
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
        return ip.is_private or ip.is_loopback or ip.is_link_local
    except ValueError:
        return False


def _no_proxy_match(host: str) -> bool:
    raw = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    if not raw:
        return False
    h = host.lower().strip("[]")
    try:
        host_ip = ipaddress.ip_address(h)
    except ValueError:
        host_ip = None
    for entry in (p.strip() for p in raw.split(",") if p.strip()):
        if entry == "*":
            return True
        if "/" in entry and host_ip is not None:
            with suppress(ValueError):
                if host_ip in ipaddress.ip_network(entry, strict=False):
                    return True
            continue
        if entry.startswith("["):
            target = entry[1:].partition("]")[0].lower()
        elif entry.count(":") > 1:
            target = entry.lower()
        else:
            target = entry.split(":", 1)[0].lower()
        target = target.lstrip("*.")
        if target and (h == target or h.endswith("." + target)):
            return True
    return False


def _resolve_proxy(scheme: str, hostname: str | None, proxy_mode: str = "auto") -> str | None:
    if proxy_mode == "direct" or not hostname:
        return None
    if hostname in ("127.0.0.1", "localhost", "::1"):
        return None
    if _no_proxy_match(hostname):
        return None
    env_val = os.environ.get(f"{scheme}_proxy") or os.environ.get(f"{scheme.upper()}_PROXY")
    if env_val is not None:
        return env_val.strip() or None
    if _is_private_host(hostname):
        return None
    try:
        if proxy_bypass(hostname):
            return None
    except (OSError, ValueError, re.error):
        if agent := getattr(_local, "agent", None):
            agent.note_diagnostic_gap()
    return getproxies().get(scheme)


# Carry the whole-transfer deadline through HTTP and Drive context managers.
# An idle-only download uses infinity. Ordinary API calls keep their own deadline.
HTTP_DEADLINE: ContextVar[float | None] = ContextVar("http_deadline", default=None)


@contextmanager
def transfer_deadline(deadline: float) -> Iterator[None]:
    token = HTTP_DEADLINE.set(deadline)
    try:
        yield
    finally:
        HTTP_DEADLINE.reset(token)


def _time_left(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("transfer exceeded total_timeout_s")
    return left


class _DeadlineReader(RawIOBase):
    """Bound every socket refill, including inside readline and chunk framing."""

    def __init__(self, stream: BufferedReader, sock: socket.socket, deadline: float, stall: float):
        self.stream = stream
        self.sock = sock
        self.deadline = deadline
        self.stall = stall

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        # readinto1 performs at most one socket read, so each successful refill
        # buys a fresh idle interval even inside a partial header or trailer.
        self.sock.settimeout(min(self.stall, _time_left(self.deadline)))
        size = self.stream.readinto1(buffer)
        _time_left(self.deadline)
        return size

    def close(self) -> None:
        self.stream.close()
        super().close()


def limit_response(response: http.client.HTTPResponse, deadline: float, stall: float) -> bool:
    """Return whether the response now enforces timeouts at the socket layer."""
    fp = response.fp
    if fp is None:
        return False
    raw = fp.raw
    if isinstance(raw, _DeadlineReader):
        raw.deadline = min(raw.deadline, deadline)
        raw.stall = min(raw.stall, stall)
    else:
        sock = getattr(raw, "_sock", None)
        if sock is None:
            return False
        response.fp = BufferedReader(_DeadlineReader(fp, sock, deadline, stall))
    return True


def _connect(conn: http.client.HTTPConnection, deadline: float) -> None:
    # Socket timeouts alone do not bound DNS or a sequence of address attempts.
    # Only connect in the worker. A late connection must never send the request.
    try:
        ipaddress.ip_address(conn.host)
    except ValueError:
        pass
    else:
        if not isinstance(conn, http.client.HTTPSConnection):
            conn.connect()
            return
    connected: Future[None] = Future()

    def open_socket() -> None:
        try:
            conn.connect()
            _time_left(deadline)
        except Exception as exc:  # noqa: BLE001 - forward connect errors to the caller
            conn.close()
            connected.set_exception(exc)
        else:
            connected.set_result(None)

    threading.Thread(target=open_socket, daemon=True).start()
    if not wait([connected], timeout=_time_left(deadline)).done:
        raise TimeoutError("connection exceeded total_timeout_s")
    connected.result()


@contextmanager
def request(
    method: str,
    url: str,
    token: str,
    timeout: float,
    body: bytes | BinaryIO | None = None,
    headers: dict[str, str] | None = None,
    *,
    proxy_mode: str = "auto",
) -> Iterator[http.client.HTTPResponse]:
    outer = HTTP_DEADLINE.get()
    deadline = time.monotonic() + timeout if outer is None else outer
    check_checkpoint()
    u = urlsplit(url)
    if u.scheme not in ("http", "https"):
        raise ValueError("invalid storage URL")
    proxy = _resolve_proxy(u.scheme, u.hostname, proxy_mode)
    client = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    connect_timeout = max(0.05, min(timeout, _time_left(deadline)))

    class TimedResponse(http.client.HTTPResponse):
        def __init__(self, sock: socket.socket, *args: Any, **kwargs: Any):
            super().__init__(sock, *args, **kwargs)
            limit_response(self, deadline, timeout)

    auth = {"Authorization": "Bearer " + token} if token else {}
    target = (u.path or "/") + ("?" + u.query if u.query else "")
    if proxy:
        pu = urlsplit(proxy if "://" in proxy else "http://" + proxy)
        conn = client(pu.netloc, timeout=connect_timeout)
        if u.scheme == "https":
            conn.set_tunnel(u.hostname or "", u.port or 443)
        else:
            target = url
    else:
        conn = client(u.netloc, timeout=connect_timeout)
    with closing(conn):
        conn.response_class = TimedResponse
        # DNS and multiple address attempts must also fit in one idle interval.
        _connect(conn, min(deadline, time.monotonic() + timeout))
        sock = conn.sock
        assert sock is not None

        def blocks(stream: BinaryIO) -> Iterator[bytes]:
            while block := stream.read(BLOCK):
                sock.settimeout(max(0.05, min(timeout, _time_left(deadline))))
                yield block

        data = body if body is None or isinstance(body, bytes) else blocks(body)
        sock.settimeout(max(0.05, min(timeout, _time_left(deadline))))
        conn.request(method, target, data, {**auth, **(headers or {})})
        sock.settimeout(max(0.05, min(timeout, _time_left(deadline))))
        with conn.getresponse() as r:
            _time_left(deadline)
            if a := getattr(_local, "agent", None):
                status = r.status
                kind = "success" if status < 300 else "server" if status >= 500 else "other"
                a.http[HTTP_KIND.get(status, kind)] += 1
            if r.status == 404:
                raise FileNotFoundError("object not found")
            if not (200 <= r.status < 300 or r.status == 308 and method == "PUT"):
                raise OSError(r.status, "storage request failed")
            yield r


# Serialize only publication of a particular path, never the streaming transfer.
_COMMITS = tuple(threading.Lock() for _ in range(64))


def replace_file(temp: Path | str, path: Path) -> None:
    for retry in range(40):
        check_checkpoint()
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if retry == 39 or os.name != "nt":
                raise
            time.sleep(0.01)


class Digests:
    def __init__(self) -> None:
        self.sha = hashlib.sha256()
        self.md5 = _md5()

    def update(self, block: bytes) -> None:
        self.sha.update(block)
        self.md5.update(block)

    def pair(self) -> tuple[str, str]:
        return self.sha.hexdigest(), self.md5.hexdigest()


def hash_file(path: Path, hashes: Digests | None = None) -> tuple[str, str]:
    hashes = hashes or Digests()
    with path.open("rb") as stream:
        while block := stream.read(BLOCK):
            hashes.update(block)
    return hashes.pair()


def atomic_copy(
    path: Path, src: BinaryIO, size: int | None = None, *, hashes: Digests | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.resolve() != path.parent or path.is_symlink():
        raise ValueError("unsafe destination")
    fd, temp = mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as tmp:
            while size is None or size > 0:
                check_checkpoint()
                block = src.read(min(size or BLOCK, BLOCK))
                if not block:
                    if size:
                        raise ConnectionError("short write")
                    break
                tmp.write(block)
                if hashes:
                    hashes.update(block)
                if size is not None:
                    size -= len(block)
            tmp.flush()
            os.fsync(tmp.fileno())
            evict(tmp.fileno(), tmp.tell())
        with _COMMITS[hash(path) % 64]:
            replace_file(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def drive_url(api: str, path: str, **params: str) -> str:
    return api + path + "?" + urlencode({"supportsAllDrives": "true", **params})


def drive_find(
    api: str,
    token: str,
    parent: str,
    name: str,
    timeout: float,
    *,
    folder: bool = False,
    proxy_mode: str = "auto",
) -> str:
    escaped = name.replace("\\", "\\\\").replace("'", "\\'")
    op = "=" if folder else "!="
    q = f"'{parent}' in parents and name='{escaped}' and trashed=false and mimeType{op}'application/vnd.google-apps.folder'"
    url = drive_url(api, "/drive/v3/files", q=q, fields="files(id)", includeItemsFromAllDrives="true")
    with request("GET", url, token, timeout, proxy_mode=proxy_mode) as response:
        rows = json.load(response)["files"]
    if len(rows) > 1:
        raise ValueError("ambiguous Drive name")
    return str(rows[0]["id"]) if rows else ""


def drive_put(plan: Json, name: str, src: BinaryIO, size: int, timeout: float) -> str:
    api_timeout = min(plan.get("api_timeout_s", timeout), timeout)
    ids = plan.setdefault("ids", {})
    api = plan.get("api_base", DRIVE)
    for attempt in range(4):
        check_checkpoint()
        token = plan["access_token"]
        try:
            file = ids.get(name) or drive_find(
                api,
                token,
                plan["write_folder_id"],
                name,
                api_timeout,
                proxy_mode=plan.get("proxy", "auto"),
            )
            ids[name] = drive_session(plan, name, src, size, timeout, file, token)
            return str(ids[name])
        except FileNotFoundError:
            note_retry("http")
            ids.pop(name, None)
        except OSError as exc:
            if exc.errno != 401:
                raise
            note_retry("http")
            if not renewed(plan, token, timeout):
                raise
    raise OSError("Drive session could not be renewed")


def drive_session(
    plan: Json, name: str, src: BinaryIO, size: int, timeout: float, file: str, token: str
) -> str:
    path = "/upload/drive/v3/files" + ("/" + file if file else "")
    url = drive_url(plan.get("api_base", DRIVE), path, uploadType="resumable")
    meta = {} if file else {"name": name, "parents": [plan["write_folder_id"]]}
    headers = {"Content-Type": "application/json", "X-Upload-Content-Length": str(size)}
    method = "PATCH" if file else "POST"
    body = json.dumps(meta).encode()
    proxy_mode = plan.get("proxy", "auto")
    with request(
        method,
        url,
        token,
        min(plan.get("api_timeout_s", timeout), timeout),
        body,
        headers,
        proxy_mode=proxy_mode,
    ) as r:
        session = urljoin(url, r.getheader("Location") or "")
        if urlsplit(session)[:2] != urlsplit(url)[:2] or session == url:
            raise ValueError("invalid upload session")
    offset = 0
    probe = False
    last = time.monotonic()
    while True:
        check_checkpoint()
        src.seek(offset)
        block = b"" if probe else src.read(CHUNK)
        span = f"{offset}-{offset + len(block) - 1}" if block else "*"
        try:
            headers = {"Content-Range": f"bytes {span}/{size}"}
            with request("PUT", session, token, timeout, block, headers, proxy_mode=proxy_mode) as r:
                if (a := getattr(_local, "agent", None)) and name.startswith("ckpt-"):
                    a.ckpt["max_stall_ms"] = max(a.ckpt["max_stall_ms"], elapsed(last))
                if r.status != 308:
                    return str(json.load(r)["id"])
                ack = r.getheader("Range")
                end = int(ack.rsplit("-", 1)[1]) + 1 if ack else 0
                if end > offset:
                    offset, last = end, time.monotonic()
                probe = False
        except ERRORS as exc:
            if isinstance(exc, FileNotFoundError) or getattr(exc, "errno", None) == 401:
                raise
            note_retry("http", len(block))
            probe = True
        if time.monotonic() - last >= timeout:
            raise TimeoutError("Drive upload stalled")
        if probe:
            time.sleep(0.1)


def endpoint(plan: Json, uri: str, method: str) -> tuple[str, str]:
    urls = plan.get("urls", {})
    url = urls.get(method + " " + uri, urls.get(uri, uri))
    return url, plan.get("access_token", "") if url == uri else ""


def backoff() -> tuple[float | None, ...]:
    agent = getattr(_local, "agent", None)
    delays = agent.spec.get("retry_backoff_s") if agent else None
    return (*(delays if delays is not None else (1, 2, 4, 8, 16)), None)


def remaining(timeout: float) -> float:
    check_checkpoint()
    if agent := getattr(_local, "agent", None):
        timeout = min(timeout, agent.stop_by - time.time())
        if timeout <= 0 or agent.release.exists():
            raise TimeoutError("transfer cancelled")
    return timeout


def pause(delay: float) -> None:
    if not getattr(_local, "agent", None):
        time.sleep(delay)
        return
    end = time.monotonic() + delay
    while (left := end - time.monotonic()) > 0:
        time.sleep(remaining(min(left, 0.1)))


def renewed(plan: Json, token: str, timeout: float) -> bool:
    end = time.monotonic() + timeout
    while token and plan.get("access_token") == token and (left := end - time.monotonic()) > 0:
        pause(min(left, 0.1))
    return bool(token and plan.get("access_token") != token)


def download(plan: Json, item: Json, path: Path, timeout: float) -> tuple[str, str]:
    """Use input_stall_s for idle reads and honor a separate, explicit transfer cap."""
    deadline = time.monotonic() + remaining(plan.get("transfer_timeout_s", math.inf))

    def read_timeout() -> float:
        return remaining(min(timeout, _time_left(deadline)))

    for delay in backoff():
        token = ""
        hashes = Digests()
        read_timeout()
        try:
            if plan["driver"] == "posix":
                with Path(item["uri"]).open("rb") as src:
                    atomic_copy(path, src, hashes=hashes)
            else:
                url, token = endpoint(plan, item["uri"], "GET")
                if plan["driver"] == "gdrive":
                    base = plan.get("api_base", DRIVE)
                    file_id = quote(item["file_id"], safe="")
                    url = drive_url(base, "/drive/v3/files/" + file_id, alt="media")
                n = path.stat().st_size if path.exists() else 0
                if n > item["size_bytes"]:
                    path.unlink()
                    n = 0
                headers = {"Range": f"bytes={n}-"} if n else {}
                if item.get("etag"):
                    headers["If-Match"] = item["etag"]
                response = request(
                    "GET",
                    url,
                    token,
                    read_timeout(),
                    headers=headers,
                    proxy_mode=plan.get("proxy", "auto"),
                )
                with transfer_deadline(deadline), response as r:
                    span = r.getheader("Content-Range") or ""
                    if r.status == 206 and not span.startswith(f"bytes {n}-"):
                        raise ValueError("bad range")
                    if r.status == 206 and n:
                        hash_file(path, hashes)
                    with path.open("ab" if r.status == 206 else "wb") as dest:
                        while True:
                            read_timeout()
                            block = r.read1(BLOCK)
                            read_timeout()
                            if not block:
                                break
                            dest.write(block)
                            hashes.update(block)
                        dest.flush()
                        evict(dest.fileno(), dest.tell())
            if path.stat().st_size != item["size_bytes"]:
                raise OSError("short input")
            verifying = time.monotonic()
            pair = hashes.pair()
            sha = item.get("sha256")
            if (sha and pair[0] != sha) or (not sha and item.get("md5") and pair[1] != item["md5"]):
                path.unlink()
                raise ValueError("input digest mismatch")
            path.chmod(0o444)
            if a := getattr(_local, "agent", None):
                with transfer_lock(a):
                    a.transfer["download_bytes"] += item["size_bytes"]
                    a.phases["verify"] += elapsed(max(verifying, a.verified))
                    a.verified = time.monotonic()
            return pair
        except ERRORS as exc:
            if getattr(exc, "errno", None) == 416:
                path.unlink(missing_ok=True)
            if (
                delay is None
                or isinstance(exc, (FileNotFoundError, TimeoutError, socket.timeout))
                or getattr(exc, "errno", 0) in (400, 403)
            ):
                raise
            left = read_timeout()
            note_retry("download", item["size_bytes"] if isinstance(exc, ValueError) else 0)
            if getattr(exc, "errno", None) == 401:
                if not renewed(plan, token, left):
                    raise
            else:
                # Leave room for a range or digest retry.
                pause(min(delay, left / 2))
    raise TimeoutError("download failed")


CHUNK = 16 << 20


def http_put(
    url: str,
    token: str,
    src: BinaryIO,
    size: int,
    sha: str,
    timeout: float,
    *,
    proxy_mode: str = "auto",
) -> None:
    # Negotiate before sending any partial PUT to a generic object service.
    chunks = False
    if size > CHUNK:
        with suppress(OSError, http.client.HTTPException):  # noqa: SIM117 - Python 3.8 compat
            with request("OPTIONS", url, token, remaining(timeout), proxy_mode=proxy_mode) as r:
                chunks = r.getheader("X-Orch-Upload") == "range-v1"
    if not chunks:
        if size > CHUNK:
            timeout = remaining(timeout)
        with request(
            "PUT", url, token, timeout, src, {"Content-Length": str(size)}, proxy_mode=proxy_mode
        ) as r:
            if r.status == 308:
                raise ValueError("incomplete PUT")
        return

    offset, probe = 0, True
    delays = iter(backoff())
    while True:
        check_checkpoint()
        src.seek(offset)
        block = b"" if probe else src.read(CHUNK)
        if not block and not probe:
            raise ValueError("short upload source")
        span = "*" if probe else f"{offset}-{offset + len(block) - 1}"
        headers = {"Content-Range": f"bytes {span}/{size}", "X-Checksum-Sha256": sha}
        try:
            with request(
                "PUT", url, token, remaining(timeout), block, headers, proxy_mode=proxy_mode
            ) as r:
                if r.status != 308:
                    if r.getheader("X-Checksum-Sha256") != sha:
                        raise ValueError("unverified upload")
                    return
                ack = int(r.getheader("Upload-Offset") or "-1")
                if not offset <= ack < size or (not probe and ack != offset + len(block)):
                    raise ValueError("invalid upload offset")
                if ack > offset:
                    delays = iter(backoff())
                offset, probe = ack, False
        except (OSError, http.client.HTTPException) as exc:
            delay = next(delays, None)
            if delay is None or getattr(exc, "errno", 0) in (400, 401, 403, 409):
                raise
            note_retry("http", len(block))
            pause(delay)
            probe = True


def upload(plan: Json, name: str, data: Path | bytes, timeout: float) -> Json:
    if isinstance(data, Path) and (not data.is_file() or data.resolve() != data):
        raise ValueError("missing or unsafe output")
    size = len(data) if isinstance(data, bytes) else data.stat().st_size
    timeout = min(
        timeout, plan.get("transfer_timeout_s" if isinstance(data, Path) else "api_timeout_s", timeout)
    )
    meta: Json = {"size_bytes": size}
    with BytesIO(data) if isinstance(data, bytes) else data.open("rb") as src:
        if isinstance(data, Path):
            _local.size = size
            sha256, md5 = hashlib.sha256(), _md5()
            while block := src.read(BLOCK):
                check_checkpoint()
                sha256.update(block)
                md5.update(block)
            meta.update(sha256=sha256.hexdigest(), md5=md5.hexdigest())
            src.seek(0)
        if plan["driver"] == "posix":
            atomic_copy(Path(plan["namespace"]) / name, src, size)
        elif plan["driver"] == "http":
            url, token = endpoint(
                plan, plan["namespace"].rstrip("/") + "/" + quote(name, safe=""), "PUT"
            )
            sha = hashlib.sha256(data).hexdigest() if isinstance(data, bytes) else meta["sha256"]
            http_put(url, token, src, size, sha, timeout, proxy_mode=plan.get("proxy", "auto"))
        else:
            meta["file_id"] = drive_put(plan, name, src, size, timeout)
    if isinstance(data, Path) and (a := getattr(_local, "agent", None)):
        with transfer_lock(a):
            a.transfer["upload_bytes"] += size
    return meta


INPUT_DIRS = ("code", "inputs", "resume")


def resolve_path(path: Path) -> Path:
    resolved = path.resolve()
    # On Windows a concurrent mkdir can change ERROR_PATH_NOT_FOUND to
    # ERROR_FILE_NOT_FOUND mid-resolve, leaving an extended prefix on a normal path.
    if os.name == "nt" and resolved.drive.startswith("\\\\?\\") and not path.drive.startswith("\\\\?\\"):
        return path.resolve()
    return resolved


def input_path(root: Path, item: Json) -> Path:
    folder: str = item["dir"]
    if folder not in INPUT_DIRS:
        raise ValueError("unsafe input folder")
    relative = item.get("relpath", item.get("name"))
    if not isinstance(relative, str) or not relative:
        raise ValueError("invalid input path")
    parts = relative.split("/")
    if any(p in ("", ".", "..") or re.search(r"[\\:\x00]", p) for p in parts):
        raise ValueError("unsafe input path")
    base = root / folder
    path = base.joinpath(*parts)
    resolved = resolve_path(path)
    if not _is_relative_to(resolved, base) or resolved != path:
        raise ValueError("unsafe input path")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def input_modes(root: Path, mode: int) -> None:
    for folder in INPUT_DIRS:
        base = root / folder
        if base.is_dir() and base.resolve() == base:
            for dirpath, children, _ in os.walk(base):
                directory = Path(dirpath)
                children[:] = [p for p in children if not _is_junction(directory / p)]
                directory.chmod(mode)


def cleanup_sandbox(root: Path) -> None:
    if not root.exists():
        return
    if root.is_symlink() or _is_junction(root) or root.resolve() != root:
        raise ValueError("invalid sandbox")

    def retry(fn: Callable[..., Any], path: str, exc: BaseException) -> None:
        if not isinstance(exc, PermissionError) or Path(path).is_symlink():
            raise exc
        if os.name == "nt" and os.path.isfile(path) and os.stat(path).st_nlink > 1:
            discard(Path(path))
            return
        os.chmod(path, 0o700)
        fn(path)

    with suppress(OSError):
        input_modes(root, 0o755)
    if sys.version_info >= (3, 12):  # noqa: UP036 - remote agent runs on Py3.8+ containers
        shutil.rmtree(root, onexc=retry)
    else:

        def _onerror(fn: Callable[..., Any], path: str, exc_info: Any) -> None:
            retry(fn, path, exc_info[1])

        shutil.rmtree(root, onerror=_onerror)


def discard(path: Path) -> None:
    if sys.platform == "win32" and path.is_file() and not path.is_symlink():
        # Clearing a read-only attribute on one hardlink alters every alias.
        # Delete the directory entry with FILE_DISPOSITION_IGNORE_READONLY_ATTRIBUTE.
        st = os.lstat(path)
        if st.st_nlink > 1 and not st.st_mode & 0o222:
            import ctypes

            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.CreateFileW.restype = ctypes.c_void_p
            handle = ctypes.c_void_p(kernel.CreateFileW(str(path), 0x10000, 7, None, 3, 0, None))
            if handle.value == ctypes.c_void_p(-1).value:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                flags = ctypes.c_uint32(1 | 2 | 16)
                if not kernel.SetFileInformationByHandle(handle, 21, ctypes.byref(flags), 4):
                    raise ctypes.WinError(ctypes.get_last_error())
                return
            finally:
                kernel.CloseHandle(handle)
        path.chmod(0o600)
    path.unlink(missing_ok=True)


def change_time(path: Path, st: os.stat_result) -> int | None:
    # Windows st_ctime is creation time. Query the NT change time while all
    # staged links still exist, before unlink itself can change this timestamp.
    if sys.platform != "win32":
        return st.st_ctime_ns
    import ctypes
    import msvcrt

    info = (ctypes.c_int64 * 5)()
    with suppress(OSError, AttributeError), path.open("rb") as f:
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(f.fileno()))
        if ctypes.windll.kernel32.GetFileInformationByHandleEx(
            handle, 0, ctypes.byref(info), ctypes.sizeof(info)
        ):
            return info[3] * 100 if info[3] else None
    return None


class InputCache:
    """One device, one active generation. Only immutable dataset bytes are shared."""

    def __init__(self, slot: Path, config: Json):
        task = config["task"]
        self.root = slot.parent / "_cache"
        self.mode = task.get("input_cache", "auto")
        self.enabled = self.mode != "off" and config.get("offer", {}).get("reusable", False)
        self.limit = task.get("input_cache_max_bytes")
        self.locks: dict[str, threading.Lock] = {}
        self.commit = threading.Lock()
        self.content: dict[str, threading.Lock] = {}
        self.meta: Json = {}
        self.sealed: Json = {}
        self.sidecar = self.root / "meta.json"
        # Providers with only MD5 or ETag metadata need a pinned object -> SHA-256 hint.
        self.keys: dict[str, str] = {}
        self.sources: dict[str, set[str]] = {}
        self.index = self.root / "keys.json"
        if (
            self.enabled
            and self.root.is_dir()
            and self.root.resolve() == self.root
            and not self.index.is_symlink()
        ):
            if not self.sidecar.is_symlink() and self.sidecar.is_file():
                with suppress(OSError, ValueError, RecursionError):
                    meta = json.loads(self.sidecar.read_bytes())
                    if isinstance(meta, dict):
                        self.meta = meta
            with suppress(OSError, ValueError, RecursionError):
                keys = json.loads(self.index.read_bytes())
                if isinstance(keys, dict):
                    self.keys = {
                        k: v
                        for k, v in keys.items()
                        if isinstance(v, str)
                        and re.fullmatch("[a-f0-9]{64}", k)
                        and re.fullmatch("[a-f0-9]{64}", v)
                    }

            for key, digest in self.keys.items():
                record = self.meta.get(digest)
                if (
                    isinstance(record, dict)
                    and isinstance(record.get("sources"), list)
                    and key in record["sources"]
                ):
                    self.sources.setdefault(digest, set()).add(key)

    @staticmethod
    def _stamp(st: os.stat_result) -> Json:
        return {"dev": st.st_dev, "ino": st.st_ino, "size": st.st_size, "mtime_ns": st.st_mtime_ns}

    def _verified(self, path: Path, digest: str, item: Json) -> str | None:
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return None
        agent = getattr(_local, "agent", None)
        record = self.meta.get(digest)
        if stat.S_ISREG(st.st_mode) and st.st_size == item["size_bytes"]:
            md5 = item.get("md5") if not item.get("sha256") else None
            if (
                self.mode == "auto"
                and not st.st_mode & 0o222
                and st.st_ino
                and isinstance(record, dict)
                and all(record.get(k) == v for k, v in self._stamp(st).items())
                and record.get("ctime_ns") == st.st_ctime_ns
                and (
                    sys.platform != "win32"
                    or (
                        record.get("change_ns") is not None
                        and record["change_ns"] == change_time(path, st)
                    )
                )
                and isinstance(record.get("md5"), str)
                and re.fullmatch("[0-9a-f]{32}", record["md5"])
                and (not md5 or record["md5"] == md5)
            ):
                if agent:
                    with self.commit:
                        agent.transfer["cache_fast_hits"] += 1
                return str(record["md5"])
            start = time.monotonic()
            pair = hash_file(path)
            if agent:
                with self.commit:
                    agent.transfer["cache_rehash_bytes"] += st.st_size
                    agent.phases["verify"] += elapsed(max(start, agent.verified))
                    agent.verified = time.monotonic()
            if pair[0] == digest and (not md5 or pair[1] == md5):
                path.chmod(0o444)
                return pair[1]
        if agent:
            with self.commit:
                agent.transfer["cache_invalidations"] += 1
        return None

    def _link(self, cached: Path, path: Path, md5: str) -> None:
        # Per-content locks serialize aliases. Neither copies nor hashing use the global lock.
        try:
            os.link(cached, path)
        except OSError:
            shutil.copyfile(cached, path)
            path.chmod(0o444)
        st = os.lstat(cached)
        self.meta[cached.name] = self.sealed[cached.name] = {
            **self._stamp(st),
            "ctime_ns": st.st_ctime_ns,
            "change_ns": change_time(cached, st),
            "md5": md5,
            "sources": list(self.sources.get(cached.name, ())),
        }

    def stage(self, plan: Json, item: Json, path: Path, timeout: float) -> None:
        size = item["size_bytes"]
        if not self.enabled or item["dir"] != "inputs" or (self.limit is not None and size > self.limit):
            download(plan, item, path, timeout)
            return
        self.root.mkdir(mode=0o700, exist_ok=True)
        if self.root.resolve() != self.root or _is_junction(self.root):
            raise ValueError("unsafe cache directory")
        sha = item.get("sha256")
        key = (
            sha
            or hashlib.sha256(
                json.dumps(
                    [item["uri"], size, item.get("md5"), item.get("etag"), item.get("file_id")]
                ).encode()
            ).hexdigest()
        )
        if not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("invalid digest")
        with self.locks.setdefault(key, threading.Lock()):
            digest = sha or self.keys.get(key)
            if digest and not sha and not item.get("md5"):
                # An ETag authenticates a source version, not the bytes of a different cache entry.
                record = self.meta.get(digest)
                if (
                    not isinstance(record, dict)
                    or record.get("size") != size
                    or not isinstance(record.get("sources"), list)
                    or key not in record["sources"]
                ):
                    digest = None
            hint = digest
            if digest:
                with self.content.setdefault(digest, threading.Lock()):
                    cached = self.root / digest
                    if md5 := self._verified(cached, digest, item):
                        self._link(cached, path, md5)
                        if agent := getattr(_local, "agent", None):
                            with self.commit:
                                agent.transfer.update(cache_hits=1, cache_hit_bytes=size)
                        return
            temp = self.root / (key + ".tmp")
            discard(temp)
            try:
                digest, md5 = download(plan, item, temp, timeout) or hash_file(temp)
                with self.content.setdefault(digest, threading.Lock()):
                    cached = self.root / digest
                    # Different object keys can converge after their parallel transfers.
                    if (digest == hint and digest not in self.sealed) or not self._verified(
                        cached, digest, item
                    ):
                        if cached.is_symlink() or cached.exists():
                            discard(cached)
                        os.replace(temp, cached)
                        cached.chmod(0o444)
                    if not sha:
                        self.keys[key] = digest
                        self.sources.setdefault(digest, set()).add(key)
                    self._link(cached, path, md5)
            finally:
                discard(temp)

    def before_cleanup(self) -> None:
        # POSIX unlink changes ctime. Check it before removing our own links.
        for digest, entry in self.sealed.items():
            try:
                st = os.lstat(self.root / digest)
                if (
                    stat.S_ISREG(st.st_mode)
                    and not st.st_mode & 0o222
                    and st.st_ctime_ns == entry["ctime_ns"]
                    and entry["change_ns"] is not None
                    and change_time(self.root / digest, st) == entry["change_ns"]
                ):
                    continue
            except OSError:
                pass
            entry.clear()

    def prune(self, *, final: bool = False) -> None:
        if not self.enabled or not self.root.is_dir() or self.root.resolve() != self.root:
            return
        if not final and self.limit is None:
            return
        entries = [
            (os.lstat(p), p)
            for p in self.root.iterdir()
            if re.fullmatch("[a-f0-9]{64}", p.name) and not p.is_symlink() and p.is_file()
        ]
        total = sum(st.st_size for st, _ in entries)
        records = {}
        for st, path in sorted(entries, key=lambda pair: pair[0].st_mtime_ns):
            if self.limit is not None and total > self.limit and st.st_nlink == 1:
                discard(path)
                total -= st.st_size
            elif final:
                entry = self.sealed.get(path.name, self.meta.get(path.name))
                if (
                    isinstance(entry, dict)
                    and not st.st_mode & 0o222
                    and st.st_nlink == 1
                    and all(entry.get(k) == v for k, v in self._stamp(st).items())
                    and (
                        entry.get("ctime_ns") == st.st_ctime_ns
                        or (os.name != "nt" and path.name in self.sealed)
                    )
                ):
                    # Unlinking our staged links can advance NT ChangeTime too.
                    # Never refresh the seal of an untouched, unverified entry.
                    change = change_time(path, st)
                    if path.name in self.sealed or entry.get("change_ns") == change:
                        records[path.name] = {**entry, "ctime_ns": st.st_ctime_ns, "change_ns": change}
        if final:
            remaining = {k: v for k, v in self.keys.items() if v in records}
            for sidecar, data in ((self.index, remaining), (self.sidecar, records)):
                if not sidecar.is_symlink() and not _is_junction(sidecar):
                    atomic_copy(sidecar, BytesIO(json.dumps(data).encode()))


class Agent:
    def __init__(self, config: Json, slot: Path):
        self.slot, self.root = slot, slot / "sandbox"
        self.spec, self.stop_by = config["task"], config["stop_by"]
        self.cache = InputCache(slot, config)
        self.fence = config["fence"]
        self.stores = config["access_plan"]["stores"]
        self.target = next(p for p in self.stores if p["namespace"])
        self.env = environment(self.root, self.spec.get("env"))
        self.grace = min(120, self.spec.get("receipt_grace_s", 15))
        self.timeout = self.spec.get("stall_timeout_s", 120)
        self.stop, self.done = threading.Event(), threading.Event()
        self.release = slot.parent / "release"
        self.kill: Callable[[], None] | None = None
        self.kill_at = 0.0
        self.tail = b""
        self.latest: Json = {}
        self.baseline = telemetry().get("oom_kill", 0)
        self.phase, self.start = "preparing", time.monotonic()
        self.level = config.get("diag_level", "info").lower()
        self.seq = count(1)
        self.verified = self.start
        self.phases = dict.fromkeys(("download", "verify", "run", "outputs", "finalize"), 0)
        self.transfer: Counter[str] = Counter(
            download_bytes=0,
            upload_bytes=0,
            retry_bytes=0,
            retries=0,
            cache_hits=0,
            cache_hit_bytes=0,
            cache_fast_hits=0,
            cache_rehash_bytes=0,
            cache_invalidations=0,
            diagnostic_gaps=0,
        )
        self.ckpt = dict.fromkeys(("committed", "superseded", "max_upload_ms", "max_stall_ms"), 0)
        self.http: Counter[str] = Counter()
        self.box: deque[Json] = deque(maxlen=16)

    def note_diagnostic_gap(self) -> None:
        with transfer_lock(self):
            self.transfer["diagnostic_gaps"] += 1

    def summary(self, terminal: bool, failed: bool) -> Json:
        total = self.transfer["download_bytes"] + self.transfer["upload_bytes"]
        speed = round(total / 1048576 * 1000 / max(1, elapsed(self.start)), 3)
        data: Json = {
            "diag_seq": next(self.seq),
            "phases_ms": self.phases.copy(),
            "transfer": dict(self.transfer, goodput_mib_s=speed),
            "checkpoint": self.ckpt.copy(),
            "http": self.http.copy(),
        }
        if terminal and (failed or self.level == "debug") and self.box:
            data["black_box"] = list(self.box)
        return data

    def apply_refresh(self, msg: Json) -> None:
        token = msg["access_token"]
        expiry = msg.get("expires_at", 0)
        if not isinstance(token, str) or not token or not math.isfinite(expiry):
            return
        for plan in self.stores:
            if msg["storage_id"] == plan["storage_id"]:
                old = plan.get("token_expires_at") or 0
                if expiry > old or (not old and "expires_at" not in msg):
                    plan.update(access_token=token, token_expires_at=expiry)

    def refresh(self) -> None:
        address = None if os.name == "nt" else str(self.slot / "refresh")
        with Listener(address, family="AF_PIPE" if os.name == "nt" else "AF_UNIX") as listener:
            if not address:
                (self.slot / "endpoint").write_text(listener.address)
            while True:
                try:
                    with listener.accept() as conn:
                        self.apply_refresh(json.loads(conn.recv_bytes()))
                except (OSError, EOFError, ValueError, KeyError, TypeError):
                    continue

    def guard(self) -> None:
        early = self.spec.get("graceful_stop_s")
        window = early if early is not None else min(60, max(1, (self.stop_by - time.time()) * 0.1))
        sentinel = Path(self.env["ML_STOP_FILE"])
        release = self.release
        channel = self.slot / "control.json"
        while True:
            requested = False
            with suppress(OSError, ValueError, TypeError):
                if channel.exists():
                    msg = json.loads(channel.read_bytes())
                    if isinstance(msg, dict) and msg.get("fence", self.fence) == self.fence:
                        requested = bool(msg.get("stop"))
                        self.stop_by = max(self.stop_by, float(msg.get("stop_by", 0)))
            end = requested or self.stop.wait(0.05) or release.exists() or time.time() >= self.stop_by
            if end or (time.time() >= self.stop_by - window and not sentinel.exists()):
                with suppress(OSError):
                    sentinel.touch()
            if end:
                break
        # Publish the grace deadline before the run loop can observe the stop.
        self.kill_at = min(self.stop_by, time.time() + window)
        self.stop.set()
        while not release.exists() and time.time() < self.kill_at:
            time.sleep(0.05)
        if kill := self.kill:
            kill()
        while not release.exists() and time.time() < self.stop_by:
            time.sleep(0.05)
        time.sleep(self.grace)
        (self.slot / "lost").touch()
        os._exit(1)

    def _kill_if_due(self) -> None:
        kill = self.kill
        if kill and self.stop.is_set() and (time.time() >= self.kill_at or self.release.exists()):
            kill()

    def publish(self, name: str, **fields: Any) -> None:
        terminal = name == "terminal"
        fields.update(fence=self.fence, phase="ended" if terminal else self.phase, ts=time.time())
        fields.update(memory=telemetry(), oom_kill_baseline=self.baseline, latest_ckpt=self.latest)
        limit = TAIL if terminal else 4096
        text = redact(self.tail).encode()[-limit:].decode(errors="ignore")
        while True:
            data = json.dumps({**fields, "tail": text}, ensure_ascii=False).encode()
            if terminal or len(data) < 8192:
                break
            if not text:
                raise ValueError("oversized status")
            text = text[512:]
        failed = bool(fields.get("exit_code") or fields.get("log_gap") or self.box)
        if self.level in ("info", "debug") or (self.level != "off" and terminal and failed):
            try:
                sample = json.dumps(self.summary(terminal, failed), allow_nan=False).encode()
                budget = 4096 if terminal else min(1024, 8181 - len(data))
                if len(sample) <= budget:
                    data = data[:-1] + b', "diag": ' + sample + b"}"
                else:
                    self.note_diagnostic_gap()
            except (TypeError, ValueError, OverflowError, RuntimeError):
                # Concurrent updates can invalidate a diagnostic snapshot.
                self.note_diagnostic_gap()
        upload(self.target, name + ".json", data, self.grace)

    def monitor(self) -> None:
        _local.agent = self
        interval = self.spec.get("heartbeat_interval_s", 15)
        delay = min(0.5, interval)
        while not self.done.is_set() and not self.release.exists():
            with suppress(*ERRORS):
                self.publish("status")
            self.done.wait(delay)
            delay = interval

    def checkpoint(self, seq: int, file: Path) -> None:
        if seq <= self.latest.get("seq", 0):
            return
        _local.agent = self
        self.upload_start = time.monotonic()
        meta = {
            **upload(self.target, f"ckpt-{seq}", file, self.timeout),
            "seq": seq,
            "name": file.name,
        }
        pointer = json.dumps({**meta, "fence": self.fence}).encode()
        check_checkpoint()
        upload(self.target, "latest.json", pointer, self.timeout)
        self.ckpt["committed"] += 1
        duration = elapsed(self.upload_start)
        self.ckpt["max_upload_ms"] = max(self.ckpt["max_upload_ms"], duration)
        if self.target["driver"] != "gdrive":
            self.ckpt["max_stall_ms"] = max(self.ckpt["max_stall_ms"], duration)
        self.latest = meta
        if file.parent.resolve() != file.parent:
            return
        for ready in file.parent.iterdir():
            if ready.name.isdecimal() and int(ready.name) <= seq:
                with suppress(OSError):
                    ready.unlink()

    def outputs(self) -> list[Json]:
        outputs = []
        for name in self.spec["required_outputs"]:
            for delay in backoff():
                left = self.stop_by - time.time()
                if left <= 0 or self.release.exists():
                    break
                try:
                    meta = upload(
                        self.target, "out-" + name, self.root / "out" / name, min(left, self.timeout)
                    )
                    outputs.append({**meta, "name": name})
                    break
                except (ValueError, FileNotFoundError):
                    self.box.append({"op": "outputs", "error_code": "MISSING"})
                    break
                except ERRORS:
                    if delay is None:
                        break
                    note_retry("outputs", getattr(_local, "size", 0))
                    try:
                        pause(delay)
                    except TimeoutError:
                        break
        return outputs

    def run(self) -> None:
        _local.agent = self
        for job in (self.guard, self.monitor):
            threading.Thread(target=job, daemon=True).start()
        if any(p.get("access_token") for p in self.stores):
            threading.Thread(target=self.refresh, daemon=True).start()
        code: int | None = None
        gap = trainer_started = False
        operation = "download"
        failure_phase: str | None = None
        queue = Checkpoints(self.checkpoint, self.release)

        def scan() -> None:
            for file in (self.root / "ckpt/ready").iterdir():
                if file.name.isdecimal() and file.is_file():
                    queue.offer(int(file.name), file)

        def stage(pair: tuple[Json, Json]) -> None:
            _local.agent = self
            plan, item = pair
            path = input_path(self.root, item)
            self.cache.stage(plan, item, path, self.spec.get("input_stall_s", 120))

        try:
            with ThreadPoolExecutor(self.spec.get("download_workers", 4)) as pool:
                list(pool.map(stage, ((p, i) for p in self.stores for i in p["reads"])))
            self.cache.prune()
            self.phases["download"] = max(0, elapsed(self.start) - self.phases["verify"])
            input_modes(self.root, 0o555)
            operation = "launch"
            released = (self.slot.parent / "release").exists()
            if released or self.stop.is_set() or time.time() >= self.stop_by:
                raise ValueError("stopped")
            running = time.monotonic()
            proc, self.kill = launch(self.spec["command"], self.root, self.env)
            trainer_started = True
            # The guard may have exhausted the grace period while launch blocked.
            self._kill_if_due()
            operation = "run"
            self.phase = "running"

            def drain() -> None:
                assert proc.stdout
                with proc.stdout as output:
                    while block := os.read(output.fileno(), 8192):
                        self.tail = (self.tail + block)[-2 * TAIL :]

            reader = threading.Thread(target=drain, daemon=True)
            reader.start()
            try:
                while proc.poll() is None:
                    self._kill_if_due()
                    scan()
                    time.sleep(0.05)
                code = proc.wait()
                self.phases["run"] = elapsed(running)
            finally:
                self.kill()
                self.kill = None
                if code is None:
                    # Reap an interrupted trainer without inventing an exit code.
                    proc.wait(timeout=3)
                reader.join(3)
            gap = reader.is_alive()
            scan()
        except ERRORS as exc:
            self.tail += type(exc).__name__.encode()
            gap = True
            if code is None:
                failure_phase = operation
            error = "TIMEOUT" if isinstance(exc, TimeoutError) else "FAILED"
            self.box.append({"op": operation, "error_code": error})
        finally:
            if self.kill:
                self.kill()
        self.phase = "finalizing"
        if code:
            self.box.append({"op": "run", "error_code": "EXIT", "rc": code})
        started = time.monotonic()
        outputs = self.outputs() if code == 0 else []
        self.phases["outputs"] = elapsed(started)
        started = time.monotonic()
        deadline = self.stop_by
        if code != 0:
            deadline = min(deadline, time.time() + self.spec.get("final_ckpt_grace_s", 30.0))
        queue.finish(deadline=deadline, release=self.release)
        self.phases["finalize"] = elapsed(started)
        self.ckpt["superseded"] = queue.superseded
        end = time.monotonic() + self.grace
        while True:
            try:
                self.publish(
                    "terminal",
                    exit_code=code,
                    trainer_started=trainer_started,
                    failure_phase=failure_phase,
                    log_gap=gap,
                    outputs=outputs,
                )
                self.done.set()
                return
            except ERRORS:
                if self.release.exists() or time.monotonic() >= end:
                    return
                time.sleep(0.2)


def lock_agent(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


if __name__ == "__main__":
    if sys.platform == "linux":
        import ctypes

        if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) != 0:
            raise OSError("cannot disable dumps")
    slot = Path.cwd().resolve()
    # The OS drops this lock even on a hard kill. Publish only once locked.
    fd = os.open(slot / "alive", os.O_RDWR | os.O_CREAT)
    lock_agent(fd)
    if sys.platform == "linux":
        (slot / "birth").write_text(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
    os.write(fd, f"@{os.getpid()}".encode())
    supervisor: Agent | None = None
    try:
        with os.fdopen(int(sys.argv[1])) if len(sys.argv) > 1 else sys.stdin as stream:
            assignment = json.load(stream)
        supervisor = Agent(assignment, slot)
        supervisor.run()
    finally:
        if supervisor is not None:
            supervisor.cache.before_cleanup()
        cleanup_sandbox(slot / "sandbox")
        if supervisor is not None:
            supervisor.cache.prune(final=True)
        (slot / "clean").touch()
