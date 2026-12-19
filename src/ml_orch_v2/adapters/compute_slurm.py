"""Submit one self-contained assignment on the Slurm submit host."""

import math
import re
import shlex
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from ..types import (
    CapacityUnavailable,
    EnsureResult,
    EnsureSpec,
    HardwareNeeds,
    InspectResult,
    Offer,
    PendingVerify,
    ReleaseResult,
)
from .remote import (
    Runner,
    bootstrap,
    checked,
    claim,
    lease,
    mark,
    pending,
    run,
    slot_lock,
    write_marker,
)


class SlurmAdapter:
    supports_extension = False

    def __init__(
        self,
        hardware: str,
        ram_gb: float,
        disk_gb: float,
        *,
        partition: str | None = None,
        proxy_url: str | None = None,
        submit_host: str | None = None,
        root: Path = Path(".ml-orch-v2/slots/slurm"),
        runner: Runner = run,
    ):
        if submit_host and (proxy_url or submit_host.startswith("-")):
            raise ValueError("configure one trusted callback route")
        self.submit_host = submit_host
        self.offer = Offer("slurm", hardware, ram_gb, disk_gb, ownership="ephemeral", reusable=False)
        self.root, self.runner, self.partition, self.proxy_url = root, runner, partition, proxy_url

    def offers(self, needs: HardwareNeeds) -> list[Offer]:
        return [self.offer]

    def ensure(
        self,
        device_lease_id: str,
        spec: EnsureSpec,
        create_by: float,
        stop_by: float,
        reuse_device: str | None = None,
    ) -> EnsureResult:
        if reuse_device or not spec.fence.startswith(f"{device_lease_id}:1:"):
            raise CapacityUnavailable("one job per device")
        did = device_lease_id
        slot, new = claim(self.root, did, spec, create_by, stop_by)
        if new:
            seconds = max(1, math.floor(stop_by - time.time()))
            cmd = [
                "sbatch",
                "--parsable",
                "--export=NONE",
                "--no-requeue",
                "--output=/dev/null",
                "--job-name=orch-" + did,
                f"--time={seconds // 60}:{seconds % 60:02}",
            ]
            if self.partition:
                cmd.append("--partition=" + self.partition)
            if self.offer.hardware != "cpu":
                cmd.append("--gres=gpu:" + self.offer.hardware + ":1")
            if self.proxy_url:
                spec = replace(spec, proxy_url=self.proxy_url)
            setup = ""
            if self.submit_host:
                port = urlsplit(spec.proxy_url).port
                if not port:
                    raise ValueError("missing submit host port")
                setup = f"""export ML_FORWARD_PORT=$(python3 -Ic 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
ssh -NT -o BatchMode=yes -o ExitOnForwardFailure=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -L "127.0.0.1:$ML_FORWARD_PORT:127.0.0.1:{port}" -- {shlex.quote(self.submit_host)} &
SSH_PID=$!
trap 'kill "$SSH_PID" 2>/dev/null || true' EXIT
python3 -I - <<'WAIT_FOR_SSH' || exit 1
import os,socket,time
for attempt in range(120):
    try:
        with socket.create_connection(("127.0.0.1",int(os.environ["ML_FORWARD_PORT"])),timeout=.2):
            break
    except OSError:
        time.sleep(.1)
else:
    raise SystemExit(1)
WAIT_FOR_SSH
kill -0 "$SSH_PID" || exit 1
"""
            script = (
                "#!/bin/sh\n"
                + setup
                + ("" if setup else "exec ")
                + "python3 -I - <<'ML_ORCH_AGENT'\n"
                + bootstrap(slot, spec, stop_by, forward=bool(setup))
                + "\nML_ORCH_AGENT\n"
            )
            try:
                result = self.runner(cmd, input=script, timeout=max(1, create_by - time.time()))
            except (OSError, subprocess.TimeoutExpired) as exc:
                (slot / "uncertain").touch()
                raise PendingVerify(did) from exc
            if result.returncode:
                if re.search(
                    "Invalid|QOSMaxJobsPerUserLimit|Requested node configuration is not available",
                    result.stderr + " " + result.stdout,
                    re.IGNORECASE,
                ):
                    with slot_lock(slot.parent):
                        (slot / "rejected").touch()
                        (slot / "pending").unlink(missing_ok=True)
                    raise CapacityUnavailable(result.stderr)
                (slot / "uncertain").touch()
                raise PendingVerify(did)
            job, _, cluster = result.stdout.strip().partition(";")
            if not job.isdecimal() or (cluster and not re.fullmatch(r"[\w.-]+", cluster)):
                (slot / "uncertain").touch()
                raise PendingVerify(did)
            with slot_lock(slot.parent):
                write_marker(slot / "cluster", cluster)
                (slot / "absent").unlink(missing_ok=True)
                mark(slot, job)
                late = (slot.parent / "release").exists() or time.time() >= stop_by
            if late:
                self.release(did, job)
                raise PendingVerify(did)
        return EnsureResult((slot / "active").read_text(), self.offer)

    def queue(self, cluster: str = "") -> dict[tuple[str, str], tuple[str, str]]:
        scope = ["--clusters=" + cluster] if cluster else []
        text = checked(
            self.runner(["squeue", *scope, "--me", "--noheader", "--format=%i|%j|%T"], timeout=30)
        )
        jobs = {}
        for line in text.splitlines():
            match = re.fullmatch(r"(\d+)\|orch-([\w-]+)\|([A-Z_]+)", line.strip())
            if match:
                jobs[cluster, match[1]] = (match[2], match[3])
        return jobs

    @staticmethod
    def _identity(slot: Path) -> tuple[str, str]:
        cluster = slot / "cluster"
        active = slot / "active"
        return (
            cluster.read_text() if cluster.exists() else "",
            active.read_text() if active.exists() else "",
        )

    @staticmethod
    def _absent(slot: Path) -> bool:
        """Require observations separated by a visibility interval across reconciles."""
        marker = slot / "absent"
        if not marker.exists():
            marker.touch()
            return False
        return time.time() - marker.stat().st_mtime >= 3

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        rows = []
        devices = (
            [lease(self.root, device_lease_id)]
            if device_lease_id
            else (list(self.root.iterdir()) if self.root.exists() else [])
        )
        inventories: dict[str, dict[tuple[str, str], tuple[str, str]]] = {}
        for device in devices:
            slot = device / "1"
            if not slot.is_dir():
                continue
            did = device.name
            with slot_lock(device):
                if (slot / "rejected").exists():
                    continue
                cluster, job = self._identity(slot)
                if cluster not in inventories:
                    inventories[cluster] = self.queue(cluster)
                jobs = inventories[cluster]
                if not job:
                    if pending(slot) and not (slot / "uncertain").exists():
                        continue
                    matches = [jid for (_, jid), (name, _) in jobs.items() if name == did]
                    if len(matches) != 1:
                        continue
                    job = matches[0]
                    mark(slot, job)
                row = jobs.get((cluster, job))
                if row:
                    if row[0] != did:
                        continue
                    (slot / "absent").unlink(missing_ok=True)
                    phase = "queued" if row[1] in {"PENDING", "CONFIGURING"} else "running"
                elif (device / "released").exists():
                    continue
                else:
                    phase = "finished" if self._absent(slot) else "queued"
                rows.append(InspectResult(did, job, phase, generation=1))
        return rows

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        did = device_lease_id
        device = lease(self.root, did)
        slot = device / "1"
        with slot_lock(device):
            (device / "release").touch()
            # A definitive sbatch rejection proves no allocation was made.
            if (slot / "rejected").exists() and not backend_ref:
                (device / "released").touch()
                return ReleaseResult(True)
            cluster, known = self._identity(slot)
            if backend_ref and known and backend_ref != known:
                return ReleaseResult(False)
            job = known or backend_ref
            jobs = self.queue(cluster)
            if not job:
                if pending(slot) and not (slot / "uncertain").exists():
                    return ReleaseResult(False)
                matches = [jid for (_, jid), (name, _) in jobs.items() if name == did]
                if len(matches) > 1:
                    return ReleaseResult(False)
                if not matches:
                    slot.mkdir(exist_ok=True)
                    if pending(slot) or (not (device / "released").exists() and not self._absent(slot)):
                        return ReleaseResult(False)
                    (device / "released").touch()
                    return ReleaseResult(True)
                job = matches[0]
            if not job.isdecimal():
                return ReleaseResult(False)
            if not known:
                slot.mkdir(exist_ok=True)
                mark(slot, job)
            row = jobs.get((cluster, job))
            if row:
                if row[0] != did:
                    return ReleaseResult(False)
                (device / "released").unlink(missing_ok=True)
                (slot / "absent").unlink(missing_ok=True)
                scope = ["--clusters=" + cluster] if cluster else []
                cancelled = self.runner(["scancel", *scope, job], timeout=30)
                if cancelled.returncode or (cluster, job) in self.queue(cluster):
                    return ReleaseResult(False)
            elif not (device / "released").exists() and not self._absent(slot):
                return ReleaseResult(False)
            (device / "released").touch()
            return ReleaseResult(True)
