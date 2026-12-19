"""Standalone supervisor. Read one JSON assignment from stdin. No project imports."""

import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import closing, suppress
from pathlib import Path
from subprocess import DEVNULL, PIPE, STDOUT, Popen
from typing import Any, TypedDict
from urllib.parse import quote, urlsplit

type Json = dict[str, Any]
Streams = TypedDict("Streams", {"stdin": int, "stdout": int, "stderr": int})
BLOCK = 256 * 1024
TAIL = 64 * 1024
ERRORS = (OSError, ValueError, http.client.HTTPException, subprocess.SubprocessError)


def telemetry(root: Path = Path("/sys/fs/cgroup"), proc: Path = Path("/proc/self/cgroup")) -> Json:
    stats = {}
    with suppress(OSError, ValueError):
        if membership := re.search(r"(?m)^0::/(.*)$", proc.read_text()):
            group = (root / membership[1]).resolve()
            if group.is_relative_to(root.resolve()) and group.is_dir():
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


class Checkpoints:
    """One consumer. Newer sequences supersede the single pending item."""

    def __init__(self, send: Callable[[int, Path], None]):
        self.send = send
        self.pending: tuple[int, Path] | None = None
        self.high = 0
        self.cv = threading.Condition()
        self.deadline: float | None = None
        self.worker = threading.Thread(target=self.consume, daemon=True)
        self.worker.start()

    def offer(self, seq: int, file: Path) -> None:
        with self.cv:
            if seq > self.high:
                self.high, self.pending = seq, (seq, file)
                self.cv.notify()

    def consume(self) -> None:
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.deadline is not None or self.pending is not None)
                item, self.pending = self.pending, None
                if not item:
                    return
            try:
                self.send(*item)
            except ERRORS as exc:
                print("checkpoint warning:", exc, file=sys.stderr, flush=True)
                with self.cv:
                    if isinstance(exc, OSError) and exc.errno in (400, 403):
                        continue
                    retry = self.deadline is None or time.time() + 0.25 < self.deadline
                    if not self.pending and retry:
                        self.pending = item
                        self.cv.wait(0.25)

    def finish(self, deadline: float | None = None) -> None:
        with self.cv:
            self.deadline = deadline or time.time()
            self.cv.notify()
        self.worker.join(None if deadline is None else max(0, deadline - time.time()))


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
    env = {k: os.environ[k] for k in allowed if k in os.environ} | training_env(extra or {})
    (root / "control").mkdir(parents=True)
    for directory in ("code", "inputs", "resume", "work", "ckpt", "out"):
        key = {"inputs": "INPUT", "out": "OUTPUT"}.get(directory, directory.upper())
        path = root / directory
        path.mkdir(parents=True)
        env[f"ML_{key}_DIR"] = str(path)
    (root / "ckpt/ready").mkdir()
    env.update(dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(root / "work")))
    return env | {"ML_STOP_FILE": str(root / "control/STOP"), "PYTHONDONTWRITEBYTECODE": "1"}


def launch(command: list[str], root: Path, env: Json) -> tuple[Popen[bytes], Callable[[], None]]:
    io: Streams = {"stdin": DEVNULL, "stdout": PIPE, "stderr": STDOUT}
    cwd = root / "work"
    if sys.platform == "win32":
        import ctypes

        proc = Popen(command, cwd=cwd, env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP, **io)
        kernel = ctypes.WinDLL("kernel32")
        kernel.CreateJobObjectW.restype = ctypes.c_void_p
        job = ctypes.c_void_p(kernel.CreateJobObjectW(None, None))
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE also covers supervisor crashes.
        info = ctypes.create_string_buffer(144 if sys.maxsize > 2**32 else 112)
        ctypes.c_uint32.from_buffer(info, 16).value = 0x2000
        handle = ctypes.c_void_p(int(vars(proc)["_handle"]))
        configured = kernel.SetInformationJobObject(job, 9, info, len(info))
        if not configured or not kernel.AssignProcessToJobObject(job, handle):
            proc.kill()
            raise OSError("job assignment failed")

        (root.parent / "child_pgid").write_text(str(proc.pid))

        def kill() -> None:
            kernel.TerminateJobObject(job, 1)
    else:
        # A dedicated group leader gets EOF even when the supervisor dies by SIGKILL.
        watch = "import os,signal; os.read(0,1); os.killpg(0,signal.SIGKILL)"
        leader = Popen([sys.executable, "-IS", "-c", watch], stdin=PIPE, process_group=0)

        def kill() -> None:
            assert leader.stdin
            leader.stdin.close()
            leader.wait()

        try:
            if sys.platform == "linux":
                # Set the death signal before exec, never preexec_fn in a threaded supervisor.
                setup = (
                    "import ctypes,os,sys; p=int(sys.argv[1]); "
                    "ctypes.CDLL(None).prctl(1,9,0,0,0)==0 and os.getppid()==p "
                    "and os.execvpe(sys.argv[2],sys.argv[2:],os.environ); sys.exit(1)"
                )
                command = [sys.executable, "-IS", "-c", setup, str(os.getpid()), *command]
            proc = Popen(command, cwd=cwd, env=env, process_group=leader.pid, **io)
            (root.parent / "child_pgid").write_text(str(leader.pid))
        except (OSError, ValueError):
            kill()
            raise

    return proc, kill


def redact(data: bytes | bytearray | str, token: str = "") -> str:
    text = data if isinstance(data, str) else data.decode(errors="replace")
    if token:
        text = text.replace(token, "[REDACTED]")
    return re.sub(
        r"""(?i)(token|secret|password|api[-_]?key|access_key|authorization)["']?\s*[:=]\s*"""
        r"""(?:(?:bearer|basic)\s+)?(?:"[^"\n]*"?|'[^'\n]*'?|[^\s,;]+)""",
        r"\1=[REDACTED]",
        re.sub(r"(?i)\bbearer\s+\S+", "Bearer [REDACTED]", text),
    )


class Agent:
    def __init__(self, config: Json, slot: Path):
        self.slot, self.root = slot, slot / "sandbox"
        self.config, self.spec, self.stop_by = config, config["task"], config["stop_by"]
        self.env = environment(self.root, self.spec.get("env"))
        self.grace = min(120, self.spec.get("receipt_grace_s", 15))
        self.upload_timeout = max(30, self.spec.get("stall_timeout_s", 120))
        self.logs: deque[bytes] = deque(maxlen=64)
        self.stop = threading.Event()
        self.kill: Callable[[], None] | None = None

    def request(self, route: str, data: Json | Path, timeout: float = 3) -> Json:
        cfg = self.config
        url = urlsplit(cfg["proxy_url"])
        headers = {"Authorization": "Bearer " + cfg["token"], "X-Lease-Fence": cfg["fence"]}
        client = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        with closing(client(url.netloc, timeout=timeout)) as conn:
            if isinstance(data, Path) and route.startswith("in/"):
                conn.request("GET", "/v1/" + route, headers=headers)
            elif isinstance(data, Path):
                if not data.is_file() or data.resolve() != data:
                    raise ValueError("unsafe output")
                headers["Content-Length"] = str(data.stat().st_size)
                with data.open("rb") as src:
                    conn.request("PUT", "/v1/" + route, src, headers)
                # Only the proxy sees storage ACKs. It enforces inactivity after send.
                if conn.sock:
                    conn.sock.settimeout(max(0.001, self.stop_by - time.time()))
            else:
                body = json.dumps(data, ensure_ascii=False).encode()
                conn.request("POST", "/v1/" + route, body, headers)
            response = conn.getresponse()
            if response.status != 200:
                raise OSError(response.status, route)
            if isinstance(data, Path) and route.startswith("in/"):
                digest = hashlib.sha256()
                with data.open("xb") as dest:
                    while chunk := response.read(BLOCK):
                        digest.update(chunk)
                        dest.write(chunk)
                    dest.flush()
                    evict(dest.fileno(), dest.tell())
                return {"sha256": digest.hexdigest()}
            return dict(json.loads(response.read()))

    def heartbeat(self) -> None:
        reply = self.request("heartbeat", telemetry())
        if reply["generation"] != int(self.config["fence"].split(":")[1]) or reply["stop"]:
            self.stop.set()
        self.stop_by = reply["stop_by"]

    def prepare(self, item: Json | None) -> None:
        path = self.root / item["dir"] / item["name"] if item else None
        for delay in (0.1, 0.2, 0):
            try:
                if not item or not path:
                    return self.heartbeat()
                reply = self.request("in/" + item["ref"], path, self.spec.get("input_stall_s", 120))
                if reply["sha256"] != item["sha256"]:
                    raise ValueError("input digest mismatch")
                path.chmod(0o444)
                return
            except ERRORS as exc:
                if path and not isinstance(exc, FileExistsError):
                    path.unlink(missing_ok=True)
                if not delay or getattr(exc, "errno", None) in (400, 403) or self.stop.wait(delay):
                    raise

    def guard(self) -> None:
        early = self.spec.get("graceful_stop_s")
        window = early if early is not None else min(60, max(1, (self.stop_by - time.time()) * 0.1))
        sentinel = Path(self.env["ML_STOP_FILE"])
        release = self.slot.parent / "release"
        while True:
            end = self.stop.wait(0.05) or release.exists() or time.time() >= self.stop_by
            if end or (time.time() >= self.stop_by - window and not sentinel.exists()):
                with suppress(OSError):
                    sentinel.touch()
            if end:
                break
        self.stop.set()
        if not release.exists():
            time.sleep(min(window, max(0, self.stop_by - time.time())))
        if self.kill:
            self.kill()
        time.sleep(self.grace + (0 if release.exists() else max(0, self.stop_by - time.time())))
        (self.slot / "lost").touch()
        os._exit(1)

    def stream_logs(self) -> None:
        token, partial = self.config["token"], b""
        while not self.stop.wait(0 if self.logs else 0.1):
            data = b"".join(self.logs.popleft() for _ in range(min(2, len(self.logs))))
            if data:
                combined = partial + data
                text = redact(combined, token)[len(redact(partial, token)) :]
                partial = combined.rsplit(b"\n", 1)[-1][-TAIL:]
                with suppress(Exception):
                    self.request("logs", {"text": text}, 1)

    def deliver(self, route: str, data: Json | Path) -> None:
        output = isinstance(data, Path)
        end = time.monotonic() + (self.stop_by - time.time() if output else self.grace)
        retries, delay = (5, 1.0) if output else (0, 0.1)
        while (left := end - time.monotonic()) > 0 and not (output and self.stop.is_set()):
            try:
                self.request(route, data, min(left, self.upload_timeout if output else self.grace))
                return
            except (OSError, ValueError, http.client.HTTPException) as exc:
                if getattr(exc, "errno", None) in (400, 403):
                    return
                if output and (not retries or isinstance(exc, (ValueError, FileNotFoundError))):
                    return
                retries -= 1
                time.sleep(max(0, min(delay, end - time.monotonic())))
                delay = min(16 if output else 1, 2 * delay)

    def checkpoint(self, seq: int, file: Path) -> None:
        self.request(f"out/checkpoint/{quote(file.name)}?seq={seq}", file, self.upload_timeout)
        if file.parent.resolve() == file.parent:
            for ready in file.parent.iterdir():
                if ready.name.isdecimal() and int(ready.name) <= seq and ready.is_file():
                    with suppress(OSError):
                        ready.unlink()

    def run(self) -> None:
        def monitor() -> None:
            while not self.stop.wait(self.spec.get("heartbeat_interval_s", 2.0)):
                with suppress(Exception):
                    self.heartbeat()

        for job in (self.guard, monitor, self.stream_logs):
            threading.Thread(target=job, daemon=True).start()
        tail, code, gap = b"", -1, False
        queue = Checkpoints(self.checkpoint)

        def scan() -> None:
            for file in (self.root / "ckpt/ready").iterdir():
                if file.name.isdecimal() and file.is_file():
                    queue.offer(int(file.name), file)

        try:
            for item in (*self.config["files"], None):
                self.prepare(item)
            for folder in ("code", "inputs", "resume"):
                (self.root / folder).chmod(0o555)
            if self.stop.is_set() or time.time() >= self.stop_by:
                return
            proc, self.kill = launch(self.spec["command"], self.root, self.env)

            def drain() -> None:
                nonlocal tail
                assert proc.stdout
                with proc.stdout as output:
                    while block := os.read(output.fileno(), 8192):
                        tail = (tail + block)[-TAIL:]
                        self.logs.append(block)

            reader = threading.Thread(target=drain, daemon=True)
            reader.start()
            while proc.poll() is None:
                scan()
                time.sleep(0.05)
            code = proc.wait()
            self.kill()
            self.kill = None
            reader.join(3)
            gap = reader.is_alive()
        except ERRORS as exc:
            tail, gap = tail + str(exc).encode(), True
        finally:
            if self.kill:
                self.kill()
            text = redact(tail[-TAIL:], self.config["token"])
            receipt = {"exit_code": code, "log_gap": gap, "memory": telemetry(), "tail": text}
            while len(text.encode()) > TAIL or len(json.dumps(receipt).encode()) > 2 * TAIL:
                receipt["tail"] = text = text[1024:]
            self.deliver("receipt", receipt)
        scan()
        if code == 0 and not self.stop.is_set():
            for i, name in enumerate(self.spec["required_outputs"], 1):
                self.deliver(f"out/output/{quote(name)}?seq={i}", self.root / "out" / name)
        queue.finish(deadline=self.stop_by)


def lock_agent(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


if __name__ == "__main__":
    slot = Path.cwd().resolve()
    # The OS drops this lock even on a hard kill. Publish only once locked.
    fd = os.open(slot / "alive", os.O_RDWR | os.O_CREAT)
    lock_agent(fd)
    os.write(fd, f"@{os.getpid()}".encode())
    try:
        Agent(json.load(sys.stdin), slot).run()
    finally:
        root = slot / "sandbox"

        def retry(fn: Callable[..., Any], path: str, exc: BaseException) -> None:
            if not isinstance(exc, PermissionError) or Path(path).is_symlink():
                raise exc
            os.chmod(path, 0o700)
            fn(path)

        for folder in ("code", "inputs", "resume"):
            with suppress(OSError):
                (root / folder).chmod(0o755)
        shutil.rmtree(root, onexc=retry)
        (slot / "clean").touch()
