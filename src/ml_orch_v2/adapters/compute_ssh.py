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
from .remote import Runner, checked, claim, lease, mark, run, slots, state, tunnel

SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]


class SSHAdapter:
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
            try:
                with (self.root / "owner").open("x") as f:
                    f.write(did)
            except FileExistsError as exc:
                if (self.root / "owner").read_text() != did:
                    (slot / "pending").unlink()
                    raise CapacityUnavailable("GPU slot occupied") from exc
            if reuse_device and (
                reuse_device != did or state(slot.parent / str(int(slot.name) - 1)) != "finished"
            ):
                raise CapacityUnavailable("slot not clean")
            if (slot.parent / "release").exists():
                self.release(did)
                raise CapacityUnavailable("released")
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
        (d / "release").touch()
        owner = self.root / "owner"
        if not owner.exists() or owner.read_text() != device_lease_id:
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
    if (slot/'pid').exists():
        pid=int((slot/'pid').read_text())
        def alive():
            return pid>1 and Path(f'/proc/{{pid}}/cwd').resolve()==slot.resolve()
        if alive():
            os.killpg(pid,signal.SIGTERM)
            time.sleep(.3)
        if alive():
            os.killpg(pid,signal.SIGKILL)
            time.sleep(.2)
        if alive(): raise RuntimeError('still running')
    shutil.rmtree(slot)
"""
        checked(self.runner([*SSH, "--", self.host, "python3", "-I", "-"], input=cleanup, timeout=30))
        (d / "released").touch()
        owner.unlink(missing_ok=True)
        return ReleaseResult(True)
