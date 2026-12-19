"""Standalone supervisor. Read one JSON assignment from stdin. No project imports."""

import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import suppress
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
    for file, keys in (
        ("stat", {"anon", "shmem", "file", "file_dirty"}),
        ("events", {"oom", "oom_kill"}),
    ):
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
                    if not self.closed and not self.pending:
                        self.pending = item
                        self.cv.wait(0.25)

    def finish(self) -> None:
        with self.cv:
            self.closed = True
            self.cv.notify()
        self.worker.join(2)


def environment(root: Path) -> dict[str, str]:
    env = {
        k: os.environ[k] for k in ("PATH", "SystemRoot", "WINDIR", "LANG", "LC_ALL") if k in os.environ
    }
    for key, directory in zip(
        ("CODE", "INPUT", "RESUME", "WORK", "CKPT", "OUTPUT"),
        ("code", "inputs", "resume", "work", "ckpt", "out"),
        strict=True,
    ):
        path = root / directory
        path.mkdir(parents=True)
        env[f"ML_{key}_DIR"] = str(path)
    (root / "ckpt/ready").mkdir()
    env.update(
        TMPDIR=str(root / "work"),
        TEMP=str(root / "work"),
        TMP=str(root / "work"),
        ML_STOP_FILE=str(root / "work/stop"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    return env


def launch(
    command: list[str], root: Path, env: dict[str, str]
) -> tuple[subprocess.Popen[bytes], Callable[[], None]]:
    proc = subprocess.Popen(
        command,
        cwd=root / "work",
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=os.name != "nt",
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.WinDLL("kernel32")
        kernel.CreateJobObjectW.restype = ctypes.c_void_p
        job = ctypes.c_void_p(kernel.CreateJobObjectW(None, None))
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE also covers supervisor crashes.
        info = ctypes.create_string_buffer(144 if sys.maxsize > 2**32 else 112)
        ctypes.c_uint32.from_buffer(info, 16).value = 0x2000
        if not kernel.SetInformationJobObject(
            job, 9, info, len(info)
        ) or not kernel.AssignProcessToJobObject(job, ctypes.c_void_p(int(vars(proc)["_handle"]))):
            proc.kill()
            raise OSError("job assignment failed")

        def kill() -> None:
            kernel.TerminateJobObject(job, 1)
    else:

        def kill() -> None:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)

    return proc, kill


class Agent:
    def __init__(self, config: Json, slot: Path):
        self.slot = slot
        self.root = slot / "sandbox"
        self.env = environment(self.root)
        self.spec = config["task"]
        self.config = config
        self.stop_by = config["stop_by"]
        self.stop = threading.Event()
        self.kill: Callable[[], None] | None = None

    def request(self, route: str, data: Json | Path, timeout: float = 3) -> Json:
        url = urlsplit(self.config["proxy_url"])
        conn = http.client.HTTPConnection(url.netloc, timeout=timeout)
        headers = {
            "Authorization": "Bearer " + self.config["token"],
            "X-Lease-Fence": self.config["fence"],
        }
        try:
            if isinstance(data, Path) and route.startswith("in/"):
                conn.request("GET", "/v1/" + route, headers=headers)
            elif isinstance(data, Path):
                if not data.is_file() or data.resolve() != data:
                    raise ValueError("unsafe output")
                headers["Content-Length"] = str(data.stat().st_size)
                with data.open("rb") as src:
                    conn.request("PUT", "/v1/" + route, src, headers)
            else:
                conn.request(
                    "POST", "/v1/" + route, json.dumps(data, ensure_ascii=False).encode(), headers
                )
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
        finally:
            conn.close()

    def heartbeat(self) -> None:
        while not self.stop.is_set():
            with suppress(Exception):
                reply = self.request("heartbeat", telemetry())
                if reply["generation"] != int(self.config["fence"].split(":")[1]) or reply["stop"]:
                    self.stop.set()
                self.stop_by = reply["stop_by"]
            self.stop.wait(0.4)

    def guard(self) -> None:
        while time.time() < self.stop_by and not (self.slot.parent / "release").exists():
            if self.stop.wait(0.05):
                break
        self.stop.set()
        with suppress(OSError):
            Path(self.env["ML_STOP_FILE"]).touch()
        time.sleep(max(0, min(0.2, self.stop_by - time.time())))
        if self.kill:
            self.kill()
        # Bound even a wedged network call or input stage.
        time.sleep(1)
        if self.kill:
            self.kill()
        (self.slot / "lost").touch()
        os._exit(1)

    def upload(self, kind: str, seq: int, file: Path) -> None:
        self.request(f"out/{kind}/{quote(file.name)}?seq={seq}", file, self.spec["stall_timeout_s"] + 1)

    def run(self) -> None:
        threading.Thread(target=self.guard, daemon=True).start()
        threading.Thread(target=self.heartbeat, daemon=True).start()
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
                    while block := os.read(output.fileno(), TAIL):
                        tail.extend(block)
                        del tail[:-TAIL]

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
            text = tail[-TAIL:].decode(errors="replace").replace(self.config["token"], "[REDACTED]")
            text = re.sub(
                r"(?i)(token|secret|password|api_key|authorization)\s*[:=]\s*(?:Bearer )?\S+",
                r"\1=[REDACTED]",
                text,
            )
            receipt = {"exit_code": code, "log_gap": gap, "memory": telemetry(), "tail": text}
            while (
                len(json.dumps(receipt, ensure_ascii=False).encode()) > 128 * 1024
                or len(text.encode()) > TAIL
            ):
                text = text[1024:]
                receipt["tail"] = text
            self.request("receipt", receipt)
        scan()
        if code == 0:
            for i, name in enumerate(self.spec["required_outputs"], 1):
                self.upload("output", i, self.root / "out" / name)
        queue.finish()


def main() -> None:
    config = json.load(sys.stdin)
    slot = Path.cwd()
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
