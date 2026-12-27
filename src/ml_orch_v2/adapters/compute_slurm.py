"""Submit one self-contained assignment on the Slurm submit host."""

import math
import re
import subprocess
import time
from pathlib import Path

from ..types import (
    CapacityBusy,
    CapacityUnavailable,
    ComputeCapabilities,
    EnsureResult,
    EnsureSpec,
    HardwareNeeds,
    HealthResult,
    InspectResult,
    Json,
    Offer,
    PendingVerify,
    ReleaseResult,
    validate_billing_account_id,
)
from . import health
from .compute_local import clear_cache
from .remote import (
    RemoteConfig,
    Runner,
    assignment,
    batch_script,
    checked,
    claim,
    invoke,
    lease,
    mark,
    pending,
    run,
    slot_lock,
    validate_number,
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
        root: Path = Path(".ml-orch-v2/slots/slurm"),
        runner: Runner = run,
        provider_id: str = "slurm",
        sbatch_args: tuple[str, ...] = (),
        gpu_count: int = 1,
        bootstrap_output: str | None = None,
        reusable: bool = False,
        billing_account_id: str | None = None,
        account_balance: float | None = None,
        billing_unit: str = "NONE",
        rate_per_hour: float = 0.0,
        network_zones: tuple[str, ...] = ("internet",),
        mounted_volumes: tuple[str, ...] = (),
        protocols: tuple[str, ...] = ("posix", "http", "gdrive"),
        remote_root: str = RemoteConfig.remote_root,
        python: str = RemoteConfig.python,
        connect_timeout_s: int = RemoteConfig.connect_timeout_s,
        keepalive_interval_s: int = RemoteConfig.keepalive_interval_s,
        keepalive_count: int = RemoteConfig.keepalive_count,
        control_timeout_s: float = RemoteConfig.control_timeout_s,
    ):
        self.capabilities = ComputeCapabilities(
            frozenset(protocols), frozenset(network_zones), frozenset(mounted_volumes), "scheduler"
        )
        self.remote = RemoteConfig(
            remote_root,
            python,
            connect_timeout_s,
            keepalive_interval_s,
            keepalive_count,
            control_timeout_s,
        )
        self.control_timeout_s = control_timeout_s
        validate_billing_account_id(billing_account_id)
        validate_number("ram_gb", ram_gb, allow_zero=True)
        validate_number("disk_gb", disk_gb, allow_zero=True)
        validate_number("rate_per_hour", rate_per_hour, allow_zero=True)
        if account_balance is not None:
            validate_number("account_balance", account_balance, allow_zero=True)
        if type(gpu_count) is not int or gpu_count < 0:
            raise ValueError("gpu_count must be non-negative")
        self.bootstrap_output = bootstrap_output
        self.gpu_count, self.sbatch_args = gpu_count, tuple(sbatch_args)
        self.cluster = ""
        for i, arg in enumerate(self.sbatch_args):
            if arg in ("-M", "--clusters"):
                if i + 1 >= len(self.sbatch_args):
                    raise ValueError("missing Slurm cluster")
                self.cluster = self.sbatch_args[i + 1]
            elif arg.startswith(("--clusters=", "-M=")):
                self.cluster = arg.partition("=")[2]
            elif arg.startswith("-M"):
                self.cluster = arg[2:]
        self.offer = Offer(
            provider_id,
            hardware,
            ram_gb,
            disk_gb,
            billing_unit,
            rate_per_hour,
            ownership="ephemeral",
            reusable=reusable,
            billing_account_id=billing_account_id,
            account_balance=account_balance,
            balance_refreshable=False,
        )
        self.root, self.runner, self.partition = root, runner, partition

    def health_check(
        self,
        device_lease_id: str,
        *,
        hardware: str = "",
        min_free_disk_gb: float = 1.0,
        deadline: float | None = None,
        deep: bool = False,
    ) -> HealthResult:
        if not self.offer.reusable:
            return health.failed()
        try:
            device = lease(self.root, device_lease_id)
            cluster, job = self._identity(device / "1")
            source = health.source(
                str(device.resolve()),
                hardware or self.offer.hardware,
                None if self.gpu_count else (),
                deep,
            )
            return health.result(
                checked(
                    invoke(
                        "srun",
                        self.runner,
                        self._step(cluster, job),
                        input=source,
                        timeout=min(
                            20,
                            self.control_timeout_s,
                            deadline - time.time() if deadline is not None else 20,
                        ),
                    )
                ),
                min_free_disk_gb,
            )
        except Exception:  # noqa: BLE001 - probes fail closed
            return health.failed()

    def abort_unstarted(self, device_lease_id: str, generation: int) -> bool:
        if generation < 2 or not self.offer.reusable:
            return False
        slot = lease(self.root, device_lease_id) / str(generation)
        with slot_lock(slot.parent):
            if not slot.is_dir() or any(
                (slot / p).exists() for p in ("accepted", "active", "alive", "clean", "sandbox")
            ):
                return False
            (slot / "aborted").touch()
            return True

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
        if reuse_device is not None:
            if (
                not self.offer.reusable
                or reuse_device != device_lease_id
                or int(spec.fence.split(":")[1]) < 2
            ):
                raise CapacityUnavailable("invalid Slurm handoff")
            return self._reuse(device_lease_id, spec, create_by, stop_by)
        if not spec.fence.startswith(f"{device_lease_id}:1:"):
            raise CapacityUnavailable("one job per device")
        did = device_lease_id
        slot, new = claim(self.root, did, spec, create_by, stop_by)
        if new:
            seconds = max(1, math.floor(stop_by - time.time()))
            cmd = [
                "sbatch",
                *self.sbatch_args,
                "--parsable",
                "--no-requeue",
                "--job-name=orch-" + did,
                f"--time={seconds // 60}:{seconds % 60:02}",
            ]
            flags = {a.partition("=")[0] for a in self.sbatch_args}
            if self.bootstrap_output is not None:
                cmd.append("--output=" + self.bootstrap_output)
            if self.partition:
                cmd.append("--partition=" + self.partition)
            if (
                self.gpu_count
                and self.offer.hardware.lower() != "cpu"
                and not flags
                & {"--gres", "--gpus", "-G", "--gpus-per-node", "--gpus-per-task", "--gpus-per-socket"}
            ):
                cmd.append(f"--gres=gpu:{self.offer.hardware}:{self.gpu_count}")
            try:
                script = batch_script(slot, spec, stop_by, self.remote, reusable=self.offer.reusable)
            except CapacityUnavailable:
                (slot / "rejected").touch()
                (slot / "pending").unlink(missing_ok=True)
                raise
            try:
                result = invoke(
                    "sbatch",
                    self.runner,
                    cmd,
                    input=script,
                    timeout=min(self.control_timeout_s, max(1, create_by - time.time())),
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                (slot / "uncertain").touch()
                raise PendingVerify(did) from exc
            if result.returncode:
                # Only a single unambiguous rejection is proof. Site wrappers can
                # print notices and an accepted job ID on either stream.
                lines = [
                    line.strip()
                    for stream in (result.stdout, result.stderr)
                    for line in stream.splitlines()
                    if line.strip()
                ]
                if len(lines) == 1 and not re.search(r"\d", lines[0]):
                    message = lines[0]
                    busy = re.fullmatch(
                        r"(?:sbatch:\s*(?:error:\s*)?)?(?:Batch job submission failed:\s*)?"
                        r"((?:QOS|Assoc)Max(?:Submit)?Jobs?(?:PerUser)?Limit)",
                        message,
                        re.IGNORECASE,
                    )
                    if busy or re.search(
                        r"Invalid|Requested node configuration is not available", message, re.IGNORECASE
                    ):
                        with slot_lock(slot.parent):
                            (slot / "rejected").touch()
                            (slot / "pending").unlink(missing_ok=True)
                        if busy:
                            raise CapacityBusy(busy[1])
                        raise CapacityUnavailable(message)
                (slot / "uncertain").touch()
                raise PendingVerify(did)
            job, _, cluster = result.stdout.strip().partition(";")
            if (
                result.stderr.strip()
                or not job.isdecimal()
                or (cluster and not re.fullmatch(r"[\w.-]+", cluster))
            ):
                (slot / "uncertain").touch()
                raise PendingVerify(did)
            with slot_lock(slot.parent):
                write_marker(slot / "cluster", cluster or self.cluster)
                (slot / "absent").unlink(missing_ok=True)
                mark(slot, job)
                late = (slot.parent / "release").exists() or time.time() >= stop_by
            if late:
                self.release(did, job)
                raise PendingVerify(did)
        return EnsureResult((slot / "active").read_text(), self.offer)

    def _reuse(self, did: str, spec: EnsureSpec, create_by: float, stop_by: float) -> EnsureResult:
        slot, new = claim(self.root, did, spec, create_by, stop_by)
        base = slot.parent / "1"
        cluster, job = self._identity(base)
        if new:
            previous = slot.parent / str(int(slot.name) - 1)
            if (
                not job
                or not ((previous / "clean").exists() or (previous / "aborted").exists())
                or self.queue(cluster).get((cluster, job)) != (did, "RUNNING")
            ):
                raise CapacityUnavailable("allocation is not ready")
            # Only the address lives on shared storage. Deliver credentials via the step's stdin.
            source = f"""import os
from multiprocessing.connection import Client
from pathlib import Path
os.chdir({str(base.resolve())!r})
with Client(Path('handoff').read_text()) as conn:
    conn.send_bytes({assignment(spec, stop_by).encode()!r})
    if conn.recv_bytes()!=b'ok': raise SystemExit(1)
"""
            checked(
                invoke(
                    "srun",
                    self.runner,
                    self._step(cluster, job),
                    input=source,
                    timeout=self.control_timeout_s,
                )
            )
            with slot_lock(slot.parent):
                mark(slot, job)
        return EnsureResult(job, self.offer)

    def send_control(self, did: str, gen: int, payload: Json) -> None:
        from .compute_local import control

        slot = lease(self.root, did) / str(gen)
        if "access_token" in payload:
            from .remote import control_source

            cluster, job = self._identity(slot.parent / "1")
            checked(
                invoke(
                    "srun",
                    self.runner,
                    self._step(cluster, job),
                    input=control_source(str(slot), payload),
                    timeout=self.control_timeout_s,
                )
            )
        else:
            control(slot, payload)

    def _step(self, cluster: str, job: str) -> list[str]:
        if not job.isdecimal():
            raise OSError("missing Slurm allocation")
        scope = ["--clusters=" + cluster] if cluster else []
        return [
            "srun",
            *scope,
            "--overlap",
            "--jobid=" + job,
            "-N1",
            "-n1",
            self.remote.python,
            "-I",
            "-",
        ]

    def queue(self, cluster: str = "") -> dict[tuple[str, str], tuple[str, str]]:
        cluster = cluster or self.cluster
        scope = ["--clusters=" + cluster] if cluster else []
        text = checked(
            invoke(
                "squeue",
                self.runner,
                ["squeue", *scope, "--me", "--noheader", "--format=%i|%j|%T"],
                timeout=self.control_timeout_s,
            )
        )
        jobs = {}
        for line in text.splitlines():
            match = re.fullmatch(r"(\d+)\|orch-([\w-]+)\|([A-Z_]+)", line.strip())
            if match:
                jobs[cluster, match[1]] = (match[2], match[3])
        return jobs

    def _identity(self, slot: Path) -> tuple[str, str]:
        cluster = slot / "cluster"
        active = slot / "active"
        return (
            (cluster.read_text() if cluster.exists() else "") or self.cluster,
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
                generation = 1
                if self.offer.reusable:
                    generation = max(int(p.name) for p in device.iterdir() if p.name.isdecimal())
                    current = device / str(generation)
                    # A running allocation alone does not prove srun delivered a new task.
                    if generation > 1 and not (current / "active").exists():
                        if not (current / "alive").exists() and not (current / "clean").exists():
                            if phase == "running":
                                rows.append(
                                    InspectResult(
                                        did,
                                        job,
                                        "unstarted",
                                        generation=generation,
                                    )
                                )
                            continue
                        mark(current, job)
                    if phase == "running" and (current / "clean").exists():
                        phase = "finished"
                    elif phase == "finished":
                        phase = "lost"
                rows.append(InspectResult(did, job, phase, generation=generation))
        return rows

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        did = device_lease_id
        device = lease(self.root, did)
        slot = device / "1"
        with slot_lock(device):
            (device / "release").touch()
            # A definitive sbatch rejection proves no allocation was made.
            if (slot / "rejected").exists() and not backend_ref:
                clear_cache(device)
                (device / "released").touch()
                return ReleaseResult(True, never_created=True)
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
                    clear_cache(device)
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
                cancelled = invoke(
                    "scancel", self.runner, ["scancel", *scope, job], timeout=self.control_timeout_s
                )
                if cancelled.returncode or (cluster, job) in self.queue(cluster):
                    return ReleaseResult(False)
            elif not (device / "released").exists() and not self._absent(slot):
                return ReleaseResult(False)
            clear_cache(device)
            (device / "released").touch()
            return ReleaseResult(True)
