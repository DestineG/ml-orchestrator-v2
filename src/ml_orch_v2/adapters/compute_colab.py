"""Named Colab sessions with detached SSH bootstrap."""

import os
import re
import shlex
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from ..agent.node_agent import redact
from ..types import (
    CapacityBusy,
    CapacityUnavailable,
    ComputeCapabilities,
    EnsureResult,
    EnsureSpec,
    HardwareNeeds,
    HealthResult,
    InspectResult,
    Offer,
    PendingVerify,
    ReleaseResult,
)
from .health import TPU_PREFIXES
from .remote import (
    DetachedLease,
    RemoteConfig,
    Runner,
    checked,
    claim,
    invoke,
    lease,
    mark,
    pending,
    run,
    slot_lock,
    slots,
    write_marker,
)

# Planning estimates, replace with account-specific (RAM GiB, disk GiB, CU/h).
SHAPES = {
    "H100": (167.1, 235, 11.80),
    "G4": (48.0, 235, 3.60),
    "A100": (83.5, 170, 11.77),
    "L4": (53.0, 170, 4.82),
    "T4": (12.7, 170, 1.07),
    "CPU": (12.7, 107, 0.08),
    "v5e1": (47.1, 170, 2.92),
    "v6e1": (173.0, 170, 4.08),
}
FIXED = {"l4", "g4", "h100", "v5e1", "v6e1", "cpu"}


def clean(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return "\n".join(
        line
        for line in text.splitlines()
        if not re.search(
            r"(?i)update available|new version|colab update|upgrade available|pip install|uv tool upgrade",
            line,
        )
    )


class ColabAdapter(DetachedLease):
    is_active: Callable[[str], bool] | None = None

    def __init__(
        self,
        *,
        root: Path = Path(".ml-orch-v2/slots/colab"),
        runner: Runner = run,
        shapes: dict[str, tuple[float, float, float]] | None = None,
        high_mem: bool = False,
        timeout: float = 300,
        provider_id: str = "colab",
        reusable: bool = True,
        billing_account_id: str | None = None,
        command: tuple[str, ...] = ("colab",),
        absence_grace_s: float = 30.0,
        fixed_ram: tuple[str, ...] | None = None,
        network_zones: tuple[str, ...] = ("internet",),
        mounted_volumes: tuple[str, ...] = (),
        protocols: tuple[str, ...] = ("posix", "http", "gdrive"),
        remote_root: str = RemoteConfig.remote_root,
        python: str = RemoteConfig.python,
        connect_timeout_s: int = RemoteConfig.connect_timeout_s,
        keepalive_interval_s: int = RemoteConfig.keepalive_interval_s,
        keepalive_count: int = RemoteConfig.keepalive_count,
        control_timeout_s: float = RemoteConfig.control_timeout_s,
        startup_timeout_s: float = RemoteConfig.startup_timeout_s,
    ):
        self.root, self.runner, self.timeout = root, runner, timeout
        self.reusable, self.billing_account_id = reusable, billing_account_id
        self.capabilities = ComputeCapabilities(
            frozenset(protocols), frozenset(network_zones), frozenset(mounted_volumes), "agent"
        )
        self.remote = RemoteConfig(
            remote_root,
            python,
            connect_timeout_s,
            keepalive_interval_s,
            keepalive_count,
            control_timeout_s,
            startup_timeout_s,
        )
        self.create_timeout_s = self.timeout + self.remote.startup_timeout_s
        self.control_timeout_s = control_timeout_s
        if not command or absence_grace_s < 0 or not 0 < timeout < float("inf"):
            raise ValueError("invalid Colab command, timeout or absence grace")
        self.provider_id, self.command = provider_id, tuple(command)
        self.absence_grace_s = absence_grace_s
        self.shapes = dict(SHAPES if shapes is None else shapes)
        self.fixed_ram = set(FIXED) if fixed_ram is None else {s.lower() for s in fixed_ram}
        self.high_mem = high_mem
        if high_mem:
            for model, (ram, disk, rate) in self.shapes.items():
                if model.lower() in self.fixed_ram:
                    continue
                if model.upper() == "A100":
                    self.shapes[model] = (max(ram, 167.1), disk, rate)
                elif model.upper() == "T4":
                    self.shapes[model] = (max(ram, 51), disk, 1.27 if rate == SHAPES["T4"][2] else rate)

    def usage(self) -> float | None:
        report = clean(
            checked(
                invoke("colab", self.runner, [*self.command, "usage"], timeout=self.control_timeout_s)
            )
        )
        match = re.search(
            r"(?i)(?:balance|remaining|available)(?:\s+compute units)?[^0-9\n-]*(-?[\d,.]+)", report
        )
        if not match:
            match = re.search(r"(?i)([\d,.]+)\s*(?:CU|compute units)\s+(?:remaining|available)", report)
        return float(match[1].replace(",", "")) if match else None

    def offers(self, needs: HardwareNeeds) -> list[Offer]:
        if not self.shapes:
            return []
        balance = self.snapshot()
        return [
            Offer(
                self.provider_id,
                model,
                ram,
                disk,
                "CU",
                rate,
                balance,
                "ephemeral",
                self.reusable,
                billing_account_id=self.billing_account_id,
            )
            for model, (ram, disk, rate) in self.shapes.items()
        ]

    def snapshot(self) -> float | None:
        try:
            return self.usage()
        except (ValueError, OSError, subprocess.SubprocessError):
            return None

    def sessions(self, timeout: float | None = None) -> set[str]:
        raw = checked(
            invoke(
                "colab",
                self.runner,
                [*self.command, "sessions"],
                timeout=timeout or self.control_timeout_s,
            )
        )
        output = clean(raw)
        if raw.strip() and not output.strip():
            raise OSError("missing Colab sessions report")
        names = set()
        for line in output.splitlines():
            line = re.sub(r"(?i)^\s*\[colab\]\s*", "", line).strip()
            if not line or re.match(r"(?i)^(?:active sessions\b|no (?:[\w-]+ )*sessions\b)", line):
                continue
            row = re.match(r"\[([^\]\s]+)\][ \t]+(\S+)", line)
            if row and row[1].lower() not in {"error", "warning", "warn", "fatal", "info", "debug"}:
                name, endpoint = row.groups()
                if name == "?":
                    names.add("?" + endpoint)
                elif re.fullmatch(r"orch-[\w-]+", name):
                    did = name[5:]
                    names.add(did)
                    for slot in slots(self.root, did):
                        write_marker(slot / "endpoint", endpoint)
            elif match := re.fullmatch(r"\s*orch-([\w-]+)\s*", line):
                names.add(match[1])
            else:
                raise OSError("unrecognized Colab sessions output")
        return names

    def warm_sessions(
        self,
        did: str | None = None,
        *,
        deadline: float | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> set[str]:
        deadline = min(time.time() + 20, deadline or float("inf"))
        for delay in (0, 2, 4):
            timeout = self.transport_timeout(did, delay, deadline, cancelled)
            try:
                return self.sessions(timeout)
            except (OSError, subprocess.SubprocessError):
                if delay == 4:
                    raise
        raise OSError("sessions unavailable")

    def health_check(
        self,
        device_lease_id: str,
        *,
        hardware: str = "",
        min_free_disk_gb: float = 1.0,
        deadline: float | None = None,
        deep: bool = False,
    ) -> HealthResult:
        try:
            deadline = min(time.time() + 20, deadline or float("inf"))
            if device_lease_id in self.warm_sessions(device_lease_id, deadline=deadline):
                return super().health_check(
                    device_lease_id,
                    hardware=hardware,
                    min_free_disk_gb=min_free_disk_gb,
                    deep=deep,
                    deadline=deadline,
                )
        except Exception:  # noqa: BLE001 - unknown session health
            return HealthResult(False, "UNREACHABLE", checked_at=time.time())
        return HealthResult(False, "UNREACHABLE", checked_at=time.time())

    def ensure(
        self,
        device_lease_id: str,
        spec: EnsureSpec,
        create_by: float,
        stop_by: float,
        reuse_device: str | None = None,
    ) -> EnsureResult:
        did = device_lease_id
        gen = int(spec.fence.split(":")[1])
        if (reuse_device is None and gen != 1) or (
            reuse_device is not None and (reuse_device != did or gen < 2 or not self.reusable)
        ):
            raise CapacityUnavailable("invalid Colab reuse")
        name = "orch-" + did
        slot, new = claim(
            self.root,
            did,
            spec,
            create_by,
            stop_by,
            visibility_until=min(stop_by, time.time() + self.timeout),
        )
        if new and reuse_device:
            previous = slot.parent / str(gen - 1)
            old_endpoint, endpoint = previous / "endpoint", slot / "endpoint"
            try:
                if (
                    not ((previous / "active").exists() or (previous / "aborted").exists())
                    or did not in self.warm_sessions(did, deadline=min(create_by, stop_by))
                    or (
                        old_endpoint.exists()
                        and endpoint.exists()
                        and old_endpoint.read_text() != endpoint.read_text()
                    )
                    or not (previous / "aborted").exists()
                    and self.state(previous, deadline=min(create_by, stop_by)) != "finished"
                ):
                    raise CapacityUnavailable("Colab session absent or not clean")
            except (OSError, subprocess.SubprocessError) as exc:
                (slot / "uncertain").touch()
                raise PendingVerify(name, detail=redact(f"{type(exc).__name__}: {exc}")[:512]) from exc
            except CapacityUnavailable:
                (slot / "pending").unlink(missing_ok=True)
                raise
        elif new:
            model = spec.offer.hardware
            cmd = [*self.command, "new", "-s", name]
            if model.lower() != "cpu":
                cmd.extend(["--tpu" if model.lower().startswith(TPU_PREFIXES) else "--gpu", model])
            if self.high_mem and model.lower() not in self.fixed_ram:
                cmd.append("--high-mem")
            timeout = min(self.timeout, stop_by - time.time())
            if timeout <= 0:
                (slot / "pending").unlink(missing_ok=True)
                raise CapacityUnavailable("deadline expired")
            try:
                result = invoke("colab", self.runner, cmd, timeout=timeout)
            except (OSError, subprocess.TimeoutExpired) as exc:
                (slot / "uncertain").touch()
                raise PendingVerify(name, detail=redact(f"{type(exc).__name__}: {exc}")[:512]) from exc
            if result.returncode:
                (slot / "uncertain").touch()
                # Only an unambiguous refusal of creation (with zero acceptance or
                # polling-phase indicators, and no unexpected stdout lines) can prove absence.
                out_clean = clean(result.stdout).strip()
                err_clean = clean(result.stderr).strip()
                message = (out_clean + "\n" + err_clean).strip()
                refusal_re = (
                    r"(?:HTTP(?:/\d(?:\.\d)?)?(?:[ \t]+error)?[: \t]+503\b"
                    r"|503[ \t:,-]+(?:service|capacity)[ \t]+unavailable"
                    r"|\bcapacity[ \t]+unavailable\b)"
                )
                unexpected_out = any(
                    line.strip()
                    and not line.strip()
                    .lower()
                    .startswith(("[colab]", "error:", "create failed:", "creation failed:"))
                    and not re.search(refusal_re, line, re.IGNORECASE)
                    for line in out_clean.splitlines()
                )
                ambiguous = re.search(
                    r"\b(?:created\s+session|session\s+created|assigned|endpoint|polling|connected|started)\b",
                    message,
                    re.IGNORECASE,
                )
                refusal = re.search(refusal_re, message, re.IGNORECASE)
                if refusal and not ambiguous and not unexpected_out:
                    present: set[str] | None = None
                    for attempt in range(3):
                        try:
                            present = self.sessions()
                            break
                        except (OSError, subprocess.SubprocessError):
                            if attempt < 2:
                                time.sleep(2.0)
                    if present is not None and did not in present:
                        (slot / "rejected").touch()
                        (slot / "pending").unlink(missing_ok=True)
                        raise CapacityBusy("503")
                excerpt = (err_clean or out_clean)[-400:]
                raise PendingVerify(
                    name,
                    detail=redact(f"colab new rc={result.returncode}: {excerpt}")[:512],
                )
        if new:
            # Keep the pending marker until SSH has had a chance to create the
            # agent's alive file. A concurrent inventory must not report it lost.
            failure = None
            if not (slot.parent / "release").exists() and time.time() < stop_by:
                try:
                    self.start(slot, spec, stop_by, create_by=create_by)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    failure = exc
            with slot_lock(slot.parent):
                mark(slot, name)
                late = (slot.parent / "release").exists() or time.time() >= stop_by
            if late:
                (slot / "uncertain").touch()
                if gen == 1:
                    self.release(did, name)
                raise PendingVerify(name)
            if failure is not None:
                # Loss of the SSH acknowledgement does not prove the agent failed.
                detail = redact(f"{type(failure).__name__}: {failure}")[:512]
                try:
                    state = self.state(slot)
                except (OSError, subprocess.SubprocessError):
                    raise PendingVerify(name, detail=detail) from failure
                if (
                    state == "unstarted"
                    and gen == 1
                    and time.time() < min(create_by, stop_by)
                    and not (slot.parent / "release").exists()
                ):
                    try:
                        self.start(slot, spec, stop_by, create_by=create_by)
                        with slot_lock(slot.parent):
                            (slot / "uncertain").unlink(missing_ok=True)
                            mark(slot, name)
                            late = (slot.parent / "release").exists() or time.time() >= stop_by
                        if late:
                            (slot / "uncertain").touch()
                            self.release(did, name)
                            raise PendingVerify(name, detail="lease released or expired during retry")
                        return EnsureResult(name, spec.offer)
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as retry_exc:
                        failure = retry_exc
                        detail = redact(f"{type(failure).__name__}: {failure}")[:512]
                        try:
                            state = self.state(slot)
                        except (OSError, subprocess.SubprocessError):
                            raise PendingVerify(name, detail=detail) from failure
                if state not in ("running", "finished"):
                    if gen == 1:
                        self.release(did, name)
                    raise PendingVerify(name, detail=detail) from failure
        return EnsureResult(name, spec.offer)

    def connection(self, did: str) -> tuple[list[str], str]:
        name = "orch-" + did
        command = subprocess.list2cmdline(self.command) if os.name == "nt" else shlex.join(self.command)
        return [
            *self.remote.ssh(),
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"ProxyCommand={command} ssh --proxy-mode -s {name}",
        ], "root@" + name

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        known = slots(self.root, device_lease_id)
        sessions = (
            self.warm_sessions(device_lease_id)
            if any(int(s.name) > 1 for s in known)
            else self.sessions()
        )
        for slot in known:
            if slot.parent.name in sessions:
                (slot / "absent").unlink(missing_ok=True)
        balance = self.snapshot()
        rows = []
        if device_lease_id is None:
            for did in sessions - {s.parent.name for s in known}:
                if not did.startswith("?"):
                    rows.append(InspectResult(did, "orch-" + did, "running", balance=balance))
        for slot in known:
            did = slot.parent.name
            status = "running"
            if not (slot / "active").exists() and not (slot / "uncertain").exists() and pending(slot):
                if int(slot.name) == 1:
                    continue
                status = "unknown"
            elif did in sessions and int(slot.name) == 1 and not (slot / "active").exists():
                with slot_lock(slot.parent):
                    if (slot / "active").exists() or (slot.parent / "release").exists():
                        continue
                    mark(slot, "orch-" + did)
                    (slot / "lost").touch()
                status = "lost"
            elif did in sessions:
                try:
                    status = self.state(slot)
                    if status in ("running", "finished") and not (slot / "active").exists():
                        with slot_lock(slot.parent):
                            mark(slot, "orch-" + did)
                except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
                    status = "unknown"
            else:
                if not (slot / "active").exists():
                    continue
                if int(slot.name) >= 2:
                    status = "unknown"
                gone = slot / "absent"
                if not gone.exists():
                    gone.touch()
                if time.time() - gone.stat().st_mtime >= self.absence_grace_s:
                    status = "lost"
            rows.append(
                InspectResult(
                    did,
                    "orch-" + did,
                    status,
                    balance=balance,
                    generation=int(slot.name),
                    agent_alive=(status == "running"),
                )
            )
        return rows

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        did = device_lease_id
        d = lease(self.root, did)
        with slot_lock(d):
            try:
                return self._release(d)
            except (OSError, subprocess.SubprocessError):
                return ReleaseResult(False, warning="Colab release could not be verified")

    def _release(self, d: Path) -> ReleaseResult:
        did = d.name
        (d / "release").touch()
        try:
            stopped = invoke(
                "colab",
                self.runner,
                [*self.command, "stop", "-s", "orch-" + did],
                timeout=self.control_timeout_s,
            )
            failed = bool(stopped.returncode)
        except (OSError, subprocess.SubprocessError):
            failed = True
        sessions = self.sessions()
        known = slots(self.root, did)
        endpoints = {p.read_text() for p in d.glob("*/endpoint")}
        anonymous = {s[1:] for s in sessions if s.startswith("?")}
        if did in sessions or endpoints & anonymous:
            return ReleaseResult(False, balance=self.snapshot(), warning="Colab stop not confirmed")
        if failed or not endpoints or any((s / "uncertain").exists() for s in known):
            for sibling in slots(self.root, None):
                endpoint = sibling / "endpoint"
                if (
                    sibling.parent != d
                    and (sibling / "active").exists()
                    and endpoint.exists()
                    and not (sibling.parent / "release").exists()
                    and (self.is_active is None or self.is_active(sibling.parent.name))
                ):
                    anonymous.discard(endpoint.read_text())
            if anonymous:
                return ReleaseResult(
                    False,
                    balance=self.snapshot(),
                    warning="Unattributed Colab endpoint(s): " + ", ".join(sorted(anonymous)),
                )
        if endpoints:
            for slot in known:
                (slot / "pending").unlink(missing_ok=True)
        if any(pending(s) for s in known):
            return ReleaseResult(False, balance=self.snapshot())
        (d / "released").touch()
        rejected = (d / "1" / "rejected").exists() and not endpoints
        return ReleaseResult(True, balance=self.snapshot(), never_created=rejected)
