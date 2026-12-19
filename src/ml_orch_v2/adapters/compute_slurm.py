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
from .remote import Runner, bootstrap, checked, claim, lease, mark, pending, run, slots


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
                raise PendingVerify(did) from exc
            if result.returncode:
                if re.search(
                    "Invalid|QOSMaxJobsPerUserLimit|Requested node configuration is not available",
                    result.stderr + " " + result.stdout,
                    re.IGNORECASE,
                ):
                    (slot / "pending").unlink()
                    raise CapacityUnavailable(result.stderr)
                raise PendingVerify(did)
            job = result.stdout.strip().split(";")[0]
            if not job.isdecimal():
                raise PendingVerify(did)
            mark(slot, job)
            if (slot.parent / "release").exists() or time.time() >= stop_by:
                self.release(did, job)
                raise PendingVerify(did)
        return EnsureResult((slot / "active").read_text(), self.offer)

    def queue(self) -> dict[str, tuple[str, str]]:
        text = checked(self.runner(["squeue", "--me", "--noheader", "--format=%i|%j|%T"], timeout=30))
        jobs = {}
        for line in text.splitlines():
            match = re.fullmatch(r"(\d+)\|orch-([\w-]+)\|([A-Z_]+)", line.strip())
            if match:
                jobs[match[2]] = (match[1], match[3])
        return jobs

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        jobs = self.queue()
        rows = []
        known = slots(self.root, device_lease_id)
        if device_lease_id is None:
            tracked = {s.parent.name for s in known}
            for name, (jid, _) in jobs.items():
                if name not in tracked:
                    rows.append(InspectResult(name, jid, "running", generation=1))
        for slot in known:
            did = slot.parent.name
            if did in jobs:
                job, status = jobs[did]
                (slot / "seen").touch()
                if not (slot / "active").exists():
                    mark(slot, job)
                phase = "queued" if status in {"PENDING", "CONFIGURING"} else "running"
            elif (slot / "active").exists():
                job = (slot / "active").read_text()
                phase = (
                    "finished"
                    if (slot / "seen").exists() or time.time() - (slot / "active").stat().st_mtime >= 3
                    else "queued"
                )
            else:
                continue
            rows.append(InspectResult(did, job, phase, generation=1))
        return rows

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        did = device_lease_id
        d = lease(self.root, did)
        d.mkdir(parents=True, exist_ok=True)
        (d / "release").touch()
        job = self.queue().get(did)
        if job:
            for slot in slots(self.root, did):
                mark(slot, job[0])
            self.runner(["scancel", job[0]], timeout=30)
            if did in self.queue():
                return ReleaseResult(False)
        if any(pending(s) for s in slots(self.root, did)):
            return ReleaseResult(False)
        (d / "released").touch()
        return ReleaseResult(True)
