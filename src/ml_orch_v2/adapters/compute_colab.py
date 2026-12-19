"""Named disposable Colab sessions with a loopback SSH reverse forward."""

import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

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
from .compute_ssh import SSH
from .remote import (
    Runner,
    TunnelLease,
    checked,
    claim,
    lease,
    mark,
    pending,
    run,
    slot_lock,
    slots,
    state,
    tunnel,
)

# Planning estimates, replace with account-specific (RAM GiB, disk GiB, CU/h).
SHAPES = {
    "A100": (83.5, 78, 5.30),
    "L4": (53, 78, 1.54),
    "T4": (12.7, 78, 1.07),
    "v5e1": (47.1, 78, 2.92),
    "v6e1": (173, 78, 4.08),
}
FIXED = {"l4", "v5e1", "v6e1"}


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


class ColabAdapter(TunnelLease):
    is_active: Callable[[str], bool] | None = None

    def __init__(
        self,
        *,
        root: Path = Path(".ml-orch-v2/slots/colab"),
        runner: Runner = run,
        shapes: dict[str, tuple[float, float, float]] | None = None,
        high_mem: bool = False,
        timeout: float = 300,
    ):
        self.root, self.runner, self.timeout = root, runner, max(240, timeout)
        self.create_timeout_s = self.timeout
        self.shapes = dict(shapes or SHAPES)
        self.high_mem = high_mem
        if high_mem and shapes is None:
            self.shapes.update(A100=(167.1, 78, 6.77), T4=(51, 78, 1.27))

    def usage(self) -> float | None:
        report = clean(checked(self.runner(["colab", "usage"], timeout=30)))
        match = re.search(
            r"(?i)(?:balance|remaining|available)(?:\s+compute units)?[^0-9\n-]*(-?[\d,.]+)", report
        )
        if not match:
            match = re.search(r"(?i)([\d,.]+)\s*(?:CU|compute units)\s+(?:remaining|available)", report)
        return float(match[1].replace(",", "")) if match else None

    def offers(self, needs: HardwareNeeds) -> list[Offer]:
        balance = self.snapshot()
        return [
            Offer("colab", model, ram, disk, "CU", rate, balance, "ephemeral", False)
            for model, (ram, disk, rate) in self.shapes.items()
        ]

    def snapshot(self) -> float | None:
        try:
            return self.usage()
        except (ValueError, OSError, subprocess.SubprocessError):
            return None

    def sessions(self) -> set[str]:
        output = clean(checked(self.runner(["colab", "sessions"], timeout=30)))
        names = set(re.findall(r"(?<![\w-])orch-([A-Za-z0-9_-]+)", output))
        for did, endpoint in re.findall(r"\[orch-([\w-]+)\]\s+(\S+)", output):
            for slot in slots(self.root, did):
                (slot / "endpoint").write_text(endpoint)
        return names | {"?" + s for s in re.findall(r"\[\?\][ \t]+(\S+)", output)}

    def ensure(
        self,
        device_lease_id: str,
        spec: EnsureSpec,
        create_by: float,
        stop_by: float,
        reuse_device: str | None = None,
    ) -> EnsureResult:
        if reuse_device:
            raise CapacityUnavailable("disposable session")
        did = device_lease_id
        name = "orch-" + did
        slot, new = claim(
            self.root,
            did,
            spec,
            create_by,
            stop_by,
            visibility_until=min(stop_by, time.time() + self.timeout),
        )
        if new:
            model = spec.offer.hardware
            cmd = [
                "colab",
                "new",
                "-s",
                name,
                "--tpu" if model.lower().startswith("v") else "--gpu",
                model,
            ]
            if self.high_mem and model.lower() not in FIXED:
                cmd.append("--high-mem")
            timeout = min(self.timeout, stop_by - time.time())
            if timeout <= 0:
                (slot / "pending").unlink(missing_ok=True)
                raise CapacityUnavailable("deadline expired")
            try:
                result = self.runner(cmd, timeout=timeout)
            except (OSError, subprocess.TimeoutExpired) as exc:
                (slot / "uncertain").touch()
                raise PendingVerify(name) from exc
            if result.returncode:
                (slot / "uncertain").touch()
                message = clean(result.stdout + "\n" + result.stderr)
                if re.search(r"\b503\b", message) and did not in self.sessions():
                    (slot / "pending").unlink(missing_ok=True)
                    raise CapacityUnavailable("503")
                raise PendingVerify(name)
            with slot_lock(slot.parent):
                mark(slot, name)
                late = (slot.parent / "release").exists() or time.time() >= stop_by
            if late:
                self.release(did, name)
                raise PendingVerify(name)
            ssh = [
                *SSH,
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                f"ProxyCommand=colab ssh --proxy-mode --rm -s {name}",
            ]
            tunnel(self.runner, ssh, "root@" + name, slot, spec, stop_by)
        return EnsureResult(name, spec.offer)

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        sessions = self.sessions()
        balance = self.snapshot()
        rows = []
        known = slots(self.root, device_lease_id)
        if device_lease_id is None:
            for did in sessions - {s.parent.name for s in known}:
                if not did.startswith("?"):
                    rows.append(InspectResult(did, "orch-" + did, "running", balance=balance))
        for slot in known:
            did = slot.parent.name
            status = state(slot)
            if did in sessions and not (slot / "active").exists():
                if not (slot / "uncertain").exists() and pending(slot):
                    continue
                with slot_lock(slot.parent):
                    if (slot / "active").exists() or (slot.parent / "release").exists():
                        continue
                    mark(slot, "orch-" + did)
                    (slot / "lost").touch()
                status = "lost"
            if did not in sessions and status == "running":
                if not (slot / "active").exists():
                    continue
                # --rm can remove the VM just before the SSH process returns.
                gone = slot / "absent"
                if not gone.exists():
                    gone.touch()
                if time.time() - gone.stat().st_mtime > 10:
                    status = "lost"
            rows.append(
                InspectResult(did, "orch-" + did, status, balance=balance, generation=int(slot.name))
            )
        return rows

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        did = device_lease_id
        d = lease(self.root, did)
        with slot_lock(d):
            return self._release(d)

    def _release(self, d: Path) -> ReleaseResult:
        did = d.name
        (d / "release").touch()
        sessions = self.sessions()
        known = slots(self.root, did)
        if did in sessions or any((s / "active").exists() for s in known):
            self.runner(["colab", "stop", "-s", "orch-" + did], timeout=60)
            sessions = self.sessions()
            if did in sessions:
                return ReleaseResult(False, balance=self.snapshot())
            for slot in known:
                (slot / "pending").unlink(missing_ok=True)
        if any((s / "uncertain").exists() for s in known):
            anonymous = {s[1:] for s in sessions if s.startswith("?")}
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
        if any(pending(s) for s in known):
            return ReleaseResult(False, balance=self.snapshot())
        (d / "released").touch()
        return ReleaseResult(True, balance=self.snapshot())
