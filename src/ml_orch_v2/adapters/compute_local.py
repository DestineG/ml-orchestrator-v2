"""Attached slots. Generation-specific directories and a durable release tombstone."""

import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from contextlib import suppress
from dataclasses import asdict
from multiprocessing.connection import Client
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..agent.node_agent import cleanup_sandbox, discard, lock_agent
from ..protocols import component
from ..types import (
    CapacityUnavailable,
    ComputeCapabilities,
    EnsureResult,
    EnsureSpec,
    HardwareNeeds,
    HealthResult,
    InspectResult,
    Json,
    Offer,
    ReleaseResult,
    validate_billing_account_id,
)
from . import _process, health

STARTUP_LIMIT_S = 30.0
AGENT = Path(__file__).resolve().parents[1] / "agent/node_agent.py"
windows_identity = _process.windows_identity


def system_ram_gb() -> float:
    if sys.platform == "win32":
        status = (ctypes.c_ulonglong * 8)(64)
        kernel = _process.win_kernel32()
        assert kernel is not None
        kernel.GlobalMemoryStatusEx(status)
        return status[1] / 2**30
    return float(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30)


def terminate_peer(slot: Path) -> None:
    pid = int((slot / "pid").read_text())
    with (slot / "alive").open("rb") as marker:
        marker.seek(1)  # Windows byte zero is locked for the supervisor's lifetime.
        if pid <= 1 or marker.read() != str(pid).encode():
            return
    _process.terminate_pid(pid, int((slot / "birth").read_text()), grace_s=0)


def control(slot: Path, payload: Json) -> None:
    if "access_token" in payload:
        address = (slot / "endpoint").read_text() if os.name == "nt" else str(slot / "refresh")
        with Client(address) as conn:
            conn.send_bytes(json.dumps(payload).encode())
        return

    # Lock a stable inode, not the document replaced by each delivery. Different
    # masters can send snapshots of the same generation in either order.
    channel = slot / "control.json"
    with (slot / ".control.lock").open("a+b") as lock:
        lock.seek(0)
        lock_deadline = time.monotonic() + 2
        while True:
            try:
                lock_agent(lock.fileno())
                break
            except (BlockingIOError, PermissionError):
                if time.monotonic() >= lock_deadline:
                    raise
                time.sleep(0.01)
        try:
            previous = json.loads(channel.read_bytes())
        except (FileNotFoundError, ValueError):
            previous = {}
        message = payload.copy()
        if isinstance(previous, dict):
            fence = previous.get("fence")
            if fence is not None and message.setdefault("fence", fence) != fence:
                raise OSError("control fence mismatch")
            old_stop_by = previous.get("stop_by")
            if isinstance(old_stop_by, (int, float)):
                message["stop_by"] = max(old_stop_by, message.get("stop_by", old_stop_by))
            if previous.get("stop"):
                message["stop"] = True
        with NamedTemporaryFile(dir=slot, mode="w", delete=False) as f:
            json.dump(message, f)
        try:
            for attempt in range(20):
                try:
                    os.replace(f.name, channel)
                    return
                except PermissionError:
                    if attempt == 19:
                        raise
                    time.sleep(0.01)
        finally:
            Path(f.name).unlink(missing_ok=True)


def clear_cache(device: Path) -> None:
    cache = device / "_cache"
    if cache.is_symlink() or cache.is_junction():
        raise OSError("invalid cache directory")
    # A killed supervisor can leave hard links in its sandbox. Only remove
    # these after confirming the device is stopped. Keep the release fence.
    for slot in device.iterdir():
        if slot.name.isdecimal() and not slot.is_symlink() and not slot.is_junction():
            cleanup_sandbox(slot / "sandbox")
    if cache.is_dir():
        for path in cache.iterdir():
            discard(path)
        with suppress(FileNotFoundError):
            cache.rmdir()


class LocalProcessCompute:
    fast_poll = True

    def send_control(self, did: str, gen: int, payload: Json) -> None:
        control(self.root / component(did) / str(gen), payload)

    def __init__(
        self,
        root: Path,
        *,
        provider_id: str = "local",
        hardware: str = "cpu",
        gpus: tuple[int, ...] | None = None,
        ram_gb: float | None = None,
        disk_gb: float | None = None,
        network_zones: tuple[str, ...] = ("local", "internet"),
        mounted_volumes: tuple[str, ...] = ("local",),
        reusable: bool = True,
        billing_unit: str = "NONE",
        rate_per_hour: float = 0,
        billing_account_id: str | None = None,
        account_balance: float | None = None,
    ):
        if gpus is not None and (
            any(type(g) is not int or g < 0 for g in gpus) or len(set(gpus)) != len(gpus)
        ):
            raise ValueError("invalid GPU list")
        self.gpus = None if gpus is None else tuple(gpus)
        self.exclusive_slot = bool(self.gpus)
        self.capabilities = ComputeCapabilities(
            network_zones=frozenset(network_zones), mounted_volumes=frozenset(mounted_volumes)
        )
        self.provider_id, self.hardware = provider_id, hardware
        self.ram_gb, self.disk_gb = ram_gb, disk_gb
        self.reusable, self.billing_unit, self.rate_per_hour = reusable, billing_unit, rate_per_hour
        validate_billing_account_id(billing_account_id)
        self.billing_account_id, self.account_balance = billing_account_id, account_balance
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.children: dict[Path, subprocess.Popen[bytes]] = {}

    def health_check(
        self,
        device_lease_id: str,
        *,
        hardware: str = "",
        min_free_disk_gb: float = 0.1,
        deadline: float | None = None,
        deep: bool = False,
    ) -> HealthResult:
        try:
            path = self.root / component(device_lease_id)
            return health.result(
                health.probe(str(path), hardware or self.hardware, self.gpus, deep, deadline),
                min_free_disk_gb,
            )
        except Exception:  # noqa: BLE001 - probes fail closed
            return health.failed()

    def abort_unstarted(self, device_lease_id: str, generation: int) -> bool:
        # mkdir is the local launch claim. Never infer absence from an empty slot.
        slot = self.root / component(device_lease_id) / str(generation)
        if generation < 2 or not slot.parent.is_dir():
            return False
        try:
            slot.mkdir()
        except FileExistsError:
            return (slot / "aborted").exists()
        (slot / "aborted").touch()
        (slot / "clean").touch()
        return True

    def offers(self, needs: HardwareNeeds) -> list[Offer]:
        ram = system_ram_gb() if self.ram_gb is None else self.ram_gb
        disk = shutil.disk_usage(self.root).free / 2**30 if self.disk_gb is None else self.disk_gb
        return [
            Offer(
                self.provider_id,
                self.hardware,
                ram,
                disk,
                self.billing_unit,
                self.rate_per_hour,
                self.account_balance,
                reusable=self.reusable,
                billing_account_id=self.billing_account_id,
                balance_refreshable=False,
            )
        ]

    def ensure(
        self,
        device_lease_id: str,
        spec: EnsureSpec,
        create_by: float,
        stop_by: float,
        reuse_device: str | None = None,
    ) -> EnsureResult:
        if reuse_device and (not self.reusable or reuse_device != device_lease_id):
            raise CapacityUnavailable("reuse disabled")
        device = self.root / component(device_lease_id)
        slot = device / str(int(spec.fence.split(":")[1]))
        device.mkdir(exist_ok=True)
        result = EnsureResult(device_lease_id, spec.offer)
        try:
            slot.mkdir()
        except FileExistsError:
            if (slot / "aborted").exists():
                raise CapacityUnavailable("aborted")
            return result
        deadline = min(create_by, stop_by, time.time() + STARTUP_LIMIT_S)
        (slot / "creating").write_text(str(deadline))
        if time.time() >= deadline or (device / "release").exists():
            (slot / "clean").touch()
            raise CapacityUnavailable("expired or released")
        try:
            with (slot / "warnings.log").open("wb") as warnings:
                child = subprocess.Popen(
                    [getattr(sys, "_base_executable", sys.executable), "-I", "-B", str(AGENT)],
                    cwd=slot,
                    start_new_session=sys.platform != "win32",
                    creationflags=(
                        vars(subprocess)["CREATE_NEW_PROCESS_GROUP"]
                        | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    )
                    if sys.platform == "win32"
                    else 0,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=warnings,
                )
            self.children[slot] = child
            # A sibling master may observe cleanup first. Always reap our own process.
            threading.Thread(target=child.wait, daemon=True).start()
            (slot / "pid").write_text(str(child.pid))
            assert child.stdin
            with child.stdin as stream:
                if sys.platform in ("win32", "linux"):
                    birth = _process.process_birth(child.pid)
                    if birth is None or birth <= 0:
                        raise OSError("local supervisor has no verifiable birth timestamp")
                    (slot / "birth").write_text(str(birth))
                config: Json = asdict(spec) | {"stop_by": stop_by}
                if self.gpus is not None:
                    env = config["task"]["env"]
                    for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
                        env[key] = ",".join(map(str, self.gpus))
                stream.write(json.dumps(config).encode())
            (slot / "creating").unlink(missing_ok=True)
        except OSError:
            if slot not in self.children:
                (slot / "clean").touch()
            raise
        return result

    def state(self, device: Path) -> tuple[str, int]:
        slots = [p for p in device.iterdir() if p.name.isdecimal()]
        if not slots:
            return "absent", 0
        slot = max(slots, key=lambda p: int(p.name))
        child = self.children.get(slot)
        if child:
            if child.poll() is None:
                return "running", int(slot.name)
            self.children.pop(slot, None)
            if not (slot / "clean").exists():
                (slot / "lost").touch()
        elif (slot / "alive").exists() and (slot / "alive").stat().st_size:
            # Another master launched this generation. Never signal an unverified PID.
            with (slot / "alive").open("r+b") as marker:
                try:
                    lock_agent(marker.fileno())
                except OSError:
                    return "running", int(slot.name)
                if not (slot / "clean").exists():
                    (slot / "lost").touch()
        elif not (slot / "clean").exists():
            # A creator can disappear even before writing its marker. Neither
            # an empty slot nor a partially written timestamp proves liveness.
            deadline = slot.stat().st_mtime + STARTUP_LIMIT_S
            with suppress(FileNotFoundError, ValueError):
                deadline = min(deadline, float((slot / "creating").read_text()))
            if time.time() >= deadline:
                (slot / "lost").touch()
        if (slot / "lost").exists():
            return "lost", int(slot.name)
        return ("finished" if (slot / "clean").exists() else "running"), int(slot.name)

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        devices = [self.root / component(device_lease_id)] if device_lease_id else self.root.iterdir()
        return [
            InspectResult(d.name, d.name, state, generation=gen, agent_alive=(state == "running"))
            for d in devices
            if d.is_dir() and not (d / "released").exists()
            for state, gen in [self.state(d)]
            if state != "absent"
        ]

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        device = self.root / component(device_lease_id)
        device.mkdir(exist_ok=True)
        (device / "release").touch()
        # Signal first, then bound the wait even if the supervisor is wedged.
        state, gen = self.state(device)
        child = self.children.get(device / str(gen))
        if state == "running" and child:
            try:
                child.wait(timeout=0.6)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:
                    child.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=1)
        elif state == "running":
            # A sibling may own the process. Give its independent guard a chance first.
            for attempt in range(40):
                if self.state(device)[0] != "running":
                    break
                if attempt == 15:
                    with suppress(OSError, ValueError):
                        terminate_peer(device / str(gen))
                time.sleep(0.04)
        clean = self.state(device)[0] != "running"
        if clean:
            clear_cache(device)
            (device / "released").touch()
        return ReleaseResult(clean)
