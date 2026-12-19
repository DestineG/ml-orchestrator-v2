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
from typing import Any
from urllib.parse import quote, urlsplit

type Json = dict[str, Any]
BLOCK = 256 * 1024
TAIL = 64 * 1024


def telemetry(root: Path = Path("/sys/fs/cgroup")) -> dict[str, int]:
    stats = {}
    with suppress(OSError, ValueError):
        stats["current"] = int((root / "memory.current").read_text())
    fields = {"stat": {"anon", "shmem", "file", "file_dirty"}, "events": {"oom", "oom_kill"}}
    for file, keys in fields.items():
        with suppress(OSError, ValueError):
            for line in (root / ("memory." + file)).read_text().splitlines():
                key, value = line.split()
                if key in keys:
                    stats[key] = int(value)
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
        self.closed = False
        self.worker = threading.Thread(target=self.consume, daemon=True)
        self.worker.start()

    def offer(self, seq: int, file: Path) -> None:
        with self.cv:
            if seq > self.high:
                self.high = seq
                self.pending = (seq, file)
                self.cv.notify()

    def consume(self) -> None:
        final_retry = True
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.closed or self.pending is not None)
                if not self.pending:
                    return
                item, self.pending = self.pending, None
            try:
                self.send(*item)
            except (OSError, ValueError, http.client.HTTPException, subprocess.SubprocessError) as exc:
                print("checkpoint warning:", exc, file=sys.stderr, flush=True)
                with self.cv:
                    if not self.pending and (not self.closed or final_retry):
                        final_retry = not self.closed
                        self.pending = item
                        self.cv.wait(0.25)

    def finish(self, deadline: float | None = None) -> None:
        with self.cv:
            self.closed = True
            self.cv.notify()
        self.worker.join(None if deadline is None else max(0, deadline - time.time()))


def training_env(extra: dict[str, str]) -> dict[str, str]:
    blocked = re.compile(
        r"^(AWS|GOOGLE|GCP|AZURE|COLAB|RCLONE|ML_ORCH|SSH|CLOUD|OPENAI|GITHUB|HF|WANDB|HUGGING_?FACE)_"
        r"|TOKEN|SECRET|PASSWORD|CREDENTIAL|API_KEY|PRIVATE_KEY|ACCESS_KEY",
        re.IGNORECASE,
    )
    return {k: v for k, v in extra.items() if not blocked.search(k)}


def environment(root: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    allowed = {"PATH", "SystemRoot", "WINDIR", "LANG", "LC_ALL"}
    allowed.update(("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"))
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    env.update(training_env(extra or {}))
    (root / "control").mkdir(parents=True)
    for directory in ("code", "inputs", "resume", "work", "ckpt", "out"):
        key = {"inputs": "INPUT", "out": "OUTPUT"}.get(directory, directory.upper())
        path = root / directory
        path.mkdir(parents=True)
        env[f"ML_{key}_DIR"] = str(path)
    (root / "ckpt/ready").mkdir()
    env.update(dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(root / "work")))
    return env | {"ML_STOP_FILE": str(root / "control/STOP"), "PYTHONDONTWRITEBYTECODE": "1"}


def launch(
    command: list[str], root: Path, env: dict[str, str]
) -> tuple[subprocess.Popen[bytes], Callable[[], None]]:
    def start(group: int | None = None) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            command,
            cwd=root / "work",
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            process_group=group,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )

    if sys.platform == "win32":
        import ctypes

        proc = start()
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

        def kill() -> None:
            kernel.TerminateJobObject(job, 1)
    else:
        # A dedicated group leader gets EOF even when the supervisor dies by SIGKILL.
        watch = "import os,signal; os.read(0,1); os.killpg(0,signal.SIGKILL)"
        cmd = [sys.executable, "-IS", "-c", watch]
        leader = subprocess.Popen(cmd, stdin=subprocess.PIPE, process_group=0)

        def kill() -> None:
            assert leader.stdin
            leader.stdin.close()
            leader.wait()

        try:
            proc = start(leader.pid)
        except (OSError, ValueError):
            kill()
            raise

    return proc, kill


def redact(data: bytes | bytearray | str, token: str = "") -> str:
    text = data if isinstance(data, str) else data.decode(errors="replace")
    return re.sub(
        r"""(?i)(token|secret|password|api[-_]?key|access_key|authorization)["']?\s*[:=]\s*"""
        r"""(?:(?:bearer|basic)\s+)?(?:"[^"\n]*"?|'[^'\n]*'?|[^\s,;]+)""",
        r"\1=[REDACTED]",
        text.replace(token, "[REDACTED]") if token else text,
    )


class Agent:
    def __init__(self, config: Json, slot: Path):
        self.slot = slot
        self.root = slot / "sandbox"
        self.spec = config["task"]
        self.env = environment(self.root, self.spec.get("env"))
        self.grace = self.spec.get("receipt_grace_s", 15)
        self.logs: deque[bytes] = deque(maxlen=64)
        self.flush = threading.Event()
        self.config = config
        self.stop_by = config["stop_by"]
        self.stop = threading.Event()
        self.kill: Callable[[], None] | None = None

    def request(self, route: str, data: Json | Path, timeout: float = 3) -> Json:
        url = urlsplit(self.config["proxy_url"])
        headers = {
            "Authorization": "Bearer " + self.config["token"],
            "X-Lease-Fence": self.config["fence"],
        }
        with closing(http.client.HTTPConnection(url.netloc, timeout=timeout)) as conn:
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
                    conn.sock.settimeout(max(1, self.stop_by - time.time()))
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
                data.chmod(0o444)
                return {"sha256": digest.hexdigest()}
            value: Json = json.loads(response.read())
            return value

    def heartbeat(self) -> None:
        while not self.stop.is_set():
            with suppress(Exception):
                reply = self.request("heartbeat", telemetry())
                if reply["generation"] != int(self.config["fence"].split(":")[1]) or reply["stop"]:
                    self.stop.set()
                self.stop_by = reply["stop_by"]
            self.stop.wait(0.4)

    def guard(self) -> None:
        started = time.time()
        early = self.spec.get("graceful_stop_s")
        sentinel = Path(self.env["ML_STOP_FILE"])
        while time.time() < self.stop_by and not (self.slot.parent / "release").exists():
            window = early if early is not None else min(60, max(1, (self.stop_by - started) * 0.1))
            if time.time() >= self.stop_by - window and not sentinel.exists():
                with suppress(OSError):
                    sentinel.touch()
            if self.stop.wait(0.05):
                break
        self.stop.set()
        with suppress(OSError):
            sentinel.touch()
        time.sleep(max(0, min(0.2, self.stop_by - time.time())))
        if self.kill:
            self.kill()
        # Bound even a wedged network call or input stage.
        time.sleep(self.grace)
        if self.kill:
            self.kill()
        (self.slot / "lost").touch()
        os._exit(1)

    def stream_logs(self) -> None:
        token, partial = self.config["token"], b""
        while True:
            self.flush.wait(1)
            self.flush.clear()
            data = bytearray()
            while self.logs and len(data) < 16384:
                data.extend(self.logs.popleft())
            if self.logs:
                self.flush.set()
            if data:
                with suppress(Exception):
                    # Reapply redaction across a split credential without resending its prefix.
                    combined = partial + data
                    text = redact(combined, token)[len(redact(partial, token)) :]
                    partial = combined.rsplit(b"\n", 1)[-1][-TAIL:]
                    if text:
                        self.request("logs", {"text": text}, 1)

    def receipt(self, data: Json) -> None:
        end, delay = time.monotonic() + self.grace, 0.1
        while (left := end - time.monotonic()) > 0:
            try:
                self.request("receipt", data, min(3, left))
                return
            except (OSError, ValueError, http.client.HTTPException) as exc:
                if isinstance(exc, OSError) and exc.errno == 403:
                    return
                time.sleep(max(0, min(delay, end - time.monotonic())))
                delay = min(1, 2 * delay)

    def upload(self, kind: str, seq: int, file: Path) -> None:
        self.request(f"out/{kind}/{quote(file.name)}?seq={seq}", file, self.spec["stall_timeout_s"] + 1)

    def run(self) -> None:
        for job in (self.guard, self.heartbeat, self.stream_logs):
            threading.Thread(target=job, daemon=True).start()
        tail = bytearray()
        code, gap = -1, False
        queue = Checkpoints(lambda seq, f: self.upload("checkpoint", seq, f))

        def scan() -> None:
            for file in (self.root / "ckpt/ready").iterdir():
                if file.name.isdecimal() and file.is_file():
                    queue.offer(int(file.name), file)

        try:
            for item in self.config["files"]:
                path = self.root / item["dir"] / item["name"]
                if self.request("in/" + item["ref"], path, 30)["sha256"] != item["sha256"]:
                    raise ValueError("input digest mismatch")
            for folder in ("code", "inputs", "resume"):
                (self.root / folder).chmod(0o555)
            if self.stop.is_set():
                return
            proc, self.kill = launch(self.spec["command"], self.root, self.env)

            def drain() -> None:
                assert proc.stdout
                with proc.stdout as output:
                    while block := os.read(output.fileno(), 8192):
                        tail.extend(block)
                        del tail[:-TAIL]
                        self.logs.append(block)
                        if len(self.logs) >= 2 or len(block) >= 8192:
                            self.flush.set()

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
        except (OSError, ValueError, http.client.HTTPException, subprocess.SubprocessError) as exc:
            tail.extend(str(exc).encode())
            gap = True
        finally:
            if self.kill:
                self.kill()
            self.flush.set()
            text = redact(tail[-TAIL:], self.config["token"])
            receipt = {"exit_code": code, "log_gap": gap, "memory": telemetry(), "tail": text}
            while (
                len(json.dumps(receipt, ensure_ascii=False).encode()) > 2 * TAIL
                or len(text.encode()) > TAIL
            ):
                text = text[1024:]
                receipt["tail"] = text
            self.receipt(receipt)
        scan()
        try:
            if code == 0:
                for i, name in enumerate(self.spec["required_outputs"], 1):
                    self.upload("output", i, self.root / "out" / name)
        finally:
            queue.finish(deadline=self.stop_by)


def lock_agent(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def main() -> None:
    config = json.load(sys.stdin)
    slot = Path.cwd().resolve()
    # The OS drops this lock even on a hard kill. Publish only once locked.
    fd = os.open(slot / "alive", os.O_RDWR | os.O_CREAT)
    lock_agent(fd)
    os.write(fd, b"1")
    try:
        Agent(config, slot).run()
    finally:
        root = slot / "sandbox"
        for folder in ("code", "inputs", "resume"):
            with suppress(OSError):
                (root / folder).chmod(0o755)
                for file in (root / folder).iterdir():
                    file.chmod(0o644)
        shutil.rmtree(root, ignore_errors=True)
        if not root.exists():
            (slot / "clean").touch()


if __name__ == "__main__":
    main()
