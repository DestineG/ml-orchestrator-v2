"""An attached slot is a configured set of GPUs, never the host itself."""

from pathlib import Path

from ..types import (
    CapacityUnavailable,
    EnsureResult,
    EnsureSpec,
    HardwareNeeds,
    InspectResult,
    Offer,
    ReleaseResult,
)
from .remote import (
    Runner,
    TunnelLease,
    checked,
    claim,
    lease,
    mark,
    run,
    slot_lock,
    slots,
    state,
    tunnel,
    write_marker,
)

SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]


class SSHAdapter(TunnelLease):
    def __init__(
        self,
        host: str,
        gpus: tuple[int, ...],
        hardware: str,
        ram_gb: float,
        disk_gb: float,
        *,
        root: Path = Path(".ml-orch-v2/slots/ssh"),
        runner: Runner = run,
    ):
        if (
            not host
            or host.startswith("-")
            or not gpus
            or any(not isinstance(g, int) or g < 0 for g in gpus)
        ):
            raise ValueError("invalid SSH target")
        self.host, self.gpus, self.root, self.runner = host, tuple(gpus), root, runner
        self.offer = Offer("ssh", hardware, ram_gb, disk_gb)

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
        did = device_lease_id
        slot, new = claim(self.root, did, spec, create_by, stop_by)
        if new:
            with slot_lock(self.root):
                owner = self.root / "owner"
                if owner.exists() and owner.read_text().split(":")[0] != did:
                    (slot / "pending").unlink(missing_ok=True)
                    raise CapacityUnavailable("GPU slot occupied")
                if reuse_device and (
                    reuse_device != did or state(slot.parent / str(int(slot.name) - 1)) != "finished"
                ):
                    raise CapacityUnavailable("slot not clean")
                if (slot.parent / "release").exists():
                    raise CapacityUnavailable("released")
                write_marker(owner, spec.fence)
                tunnel(self.runner, SSH, self.host, slot, spec, stop_by, self.gpus)
                mark(slot, did)
        return EnsureResult(did, self.offer)

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        return [
            InspectResult(s.parent.name, s.parent.name, state(s), generation=int(s.name))
            for s in slots(self.root, device_lease_id)
            if (s / "active").exists()
        ]

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        d = lease(self.root, device_lease_id)
        d.mkdir(exist_ok=True, parents=True)
        owner = self.root / "owner"
        with slot_lock(self.root):
            (d / "release").touch()
            epoch = owner.read_text() if owner.exists() else ""
            if epoch.split(":")[0] != device_lease_id:
                return ReleaseResult(True)
        # Validate the group leader's cwd before signalling. Keep a tombstone
        # outside the generation workspaces to fence a late tunnel startup.
        cleanup = f"""import os,signal,time,shutil
from pathlib import Path
root=Path.home()/'.ml-orch-v2'/{d.name!r}
root.mkdir(parents=True,exist_ok=True)
(root/'release').touch()
for slot in root.iterdir():
    if not slot.name.isdecimal(): continue
    for marker in ('child_pgid','pid'):
        try:
            pid=int((slot/marker).read_text())
            def alive():
                return pid>1 and Path(f'/proc/{{pid}}/cwd').resolve(strict=True)==slot.resolve() and os.getpgid(pid)==pid
            signals=(signal.SIGKILL,) if marker=='child_pgid' else (signal.SIGTERM,signal.SIGKILL)
            for sig in signals:
                if not alive(): break
                os.killpg(pid,sig)
                time.sleep(.25)
            if alive(): raise RuntimeError('still running')
        except (ProcessLookupError,FileNotFoundError):
            continue
        except PermissionError:
            raise SystemExit('unable to confirm process group cleanup')
    shutil.rmtree(slot)
"""
        checked(self.runner([*SSH, "--", self.host, "python3", "-I", "-"], input=cleanup, timeout=30))
        with slot_lock(self.root):
            (d / "released").touch()
            if owner.exists() and owner.read_text() == epoch:
                owner.unlink()
        return ReleaseResult(True)
