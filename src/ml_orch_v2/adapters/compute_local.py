"""Attached slots. Generation-specific directories and a durable release tombstone."""

import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

from ..agent.node_agent import lock_agent
from ..protocols import component
from ..types import (
    CapacityUnavailable,
    EnsureResult,
    EnsureSpec,
    HardwareNeeds,
    InspectResult,
    Offer,
    ReleaseResult,
)

AGENT = Path(__file__).resolve().parents[1] / "agent/node_agent.py"


def ram_gb() -> float:
    if sys.platform == "win32":
        status = (ctypes.c_ulonglong * 8)(64)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(status)
        return status[1] / 2**30
    return float(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30)


class LocalProcessCompute:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.children: dict[Path, subprocess.Popen[bytes]] = {}

    def offers(self, needs: HardwareNeeds) -> list[Offer]:
        return [Offer("local", "cpu", ram_gb(), shutil.disk_usage(self.root).free / 2**30)]

    def ensure(
        self,
        device_lease_id: str,
        spec: EnsureSpec,
        create_by: float,
        stop_by: float,
        reuse_device: str | None = None,
    ) -> EnsureResult:
        device = self.root / component(device_lease_id)
        slot = device / str(int(spec.fence.split(":")[1]))
        device.mkdir(exist_ok=True)
        result = EnsureResult(device_lease_id, spec.offer)
        try:
            slot.mkdir()
        except FileExistsError:
            return result
        if time.time() >= create_by or (device / "release").exists():
            (slot / "clean").touch()
            raise CapacityUnavailable("expired or released")
        try:
            with (slot / "warnings.log").open("wb") as warnings:
                child = subprocess.Popen(
                    [getattr(sys, "_base_executable", sys.executable), "-I", "-B", str(AGENT)],
                    cwd=slot,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=warnings,
                )
            self.children[slot] = child
            # A sibling master may observe cleanup first. Always reap our own process.
            threading.Thread(target=child.wait, daemon=True).start()
            assert child.stdin
            with child.stdin as stream:
                stream.write(json.dumps(asdict(spec) | {"stop_by": stop_by}).encode())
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
        if (slot / "lost").exists():
            return "lost", int(slot.name)
        return ("finished" if (slot / "clean").exists() else "running"), int(slot.name)

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        devices = [self.root / component(device_lease_id)] if device_lease_id else self.root.iterdir()
        return [
            InspectResult(d.name, d.name, state, generation=gen)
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
        clean = self.state(device)[0] != "running"
        if clean:
            (device / "released").touch()
        return ReleaseResult(clean)
