"""An attached slot is a configured set of GPUs, never the host itself."""

import shlex
from pathlib import Path

from ..agent.node_agent import redact
from ..types import (
    CapacityBusy,
    CapacityUnavailable,
    ComputeCapabilities,
    EnsureResult,
    EnsureSpec,
    HardwareNeeds,
    InspectResult,
    Offer,
    PendingVerify,
    ReleaseResult,
)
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


class SSHAdapter(DetachedLease):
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
        provider_id: str = "ssh",
        ssh_args: tuple[str, ...] = (),
        reusable: bool = True,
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
        startup_timeout_s: float = RemoteConfig.startup_timeout_s,
    ):
        if (
            not host
            or host.startswith("-")
            or len(set(gpus)) != len(gpus)
            or any(type(g) is not int or g < 0 for g in gpus)
        ):
            raise ValueError("invalid SSH target")
        self.host, self.gpus, self.root, self.runner = host, tuple(gpus), root, runner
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
        self.control_timeout_s = control_timeout_s
        self.ssh = self.remote.ssh(*ssh_args)
        self.offer = Offer(
            provider_id,
            hardware,
            ram_gb,
            disk_gb,
            billing_unit,
            rate_per_hour,
            account_balance,
            reusable=reusable,
            billing_account_id=billing_account_id,
        )

    def connection(self, did: str) -> tuple[list[str], str]:
        return self.ssh, self.host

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
        if reuse_device and not self.offer.reusable:
            raise CapacityUnavailable("reuse disabled")
        slot, new = claim(self.root, did, spec, create_by, stop_by)
        if new:
            with slot_lock(self.root):
                owner = self.root / "owner"
                if owner.exists() and owner.read_text().split(":")[0] != did:
                    (slot / "pending").unlink(missing_ok=True)
                    (slot / "rejected").touch()
                    raise CapacityBusy("GPU slot occupied")
                if reuse_device:
                    previous = slot.parent / str(int(slot.name) - 1)
                    try:
                        if reuse_device != did or (
                            not (previous / "aborted").exists()
                            and self.state(previous, deadline=min(create_by, stop_by)) != "finished"
                        ):
                            raise CapacityUnavailable("slot not clean")
                    except OSError as exc:
                        (slot / "uncertain").touch()
                        raise PendingVerify(
                            did, detail=redact(f"{type(exc).__name__}: {exc}")[:512]
                        ) from exc
                if (slot.parent / "release").exists():
                    raise CapacityUnavailable("released")
                write_marker(owner, spec.fence)
            self.start(slot, spec, stop_by, self.gpus, create_by=create_by)
            with slot_lock(slot.parent):
                if not (slot.parent / "release").exists():
                    mark(slot, did)
        return EnsureResult(did, self.offer)

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        results = []
        for slot in slots(self.root, device_lease_id):
            did, gen = slot.parent.name, int(slot.name)
            if (slot.parent / "release").exists() or (slot / "rejected").exists():
                continue
            active = (slot / "active").exists()
            if not active and not (slot / "uncertain").exists() and pending(slot):
                if gen == 1:
                    continue
                state = "unknown"
            else:
                # A bootstrap ACK can be lost even though the agent started.
                # If a concurrent release cancelled this slot mid-probe, skip it
                # so sibling lost-ACK leases can still be adopted.
                try:
                    state = self.state(slot)
                except OSError:
                    if (slot.parent / "release").exists():
                        continue
                    raise
                if not active and state in ("running", "finished"):
                    with slot_lock(slot.parent):
                        if not (slot.parent / "release").exists():
                            mark(slot, did)
            results.append(
                InspectResult(did, did, state, generation=gen, agent_alive=(state == "running"))
            )
        return results

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        d = lease(self.root, device_lease_id)
        d.mkdir(exist_ok=True, parents=True)
        owner = self.root / "owner"
        with slot_lock(self.root), slot_lock(d):
            (d / "release").touch()
            epoch = owner.read_text() if owner.exists() else ""
            if epoch.split(":")[0] != device_lease_id:
                # Release can win between claim() and acquisition of the GPU slot.
                if (d / "1").exists():
                    (d / "released").touch()
                return ReleaseResult(
                    True, never_created=not backend_ref and (d / "1" / "rejected").exists()
                )
        cleanup_lease(self.runner, self.ssh, self.host, self.remote, d.name)
        with slot_lock(self.root):
            (d / "released").touch()
            if owner.exists() and owner.read_text() == epoch:
                owner.unlink()
        return ReleaseResult(True)


def cleanup_lease(runner: Runner, ssh: list[str], host: str, remote: RemoteConfig, did: str) -> None:
    """Fence a late bootstrap, validate process groups, and remove only this lease's slots."""
    cleanup = f"""import os,signal,time,shutil
from pathlib import Path
root=Path({remote.remote_root!r}).expanduser().resolve()/{did!r}
root.mkdir(parents=True,exist_ok=True)
(root/'release').touch()
for slot in root.iterdir():
    if not slot.name.isdecimal(): continue
    guard=(slot/'.boot.lock').open('a')
    if os.name!='nt':
        import fcntl
        fcntl.flock(guard,fcntl.LOCK_EX)
    for marker in ('child_pgid','pid'):
        try:
            pid=int((slot/marker).read_text())
            def alive():
                stat=Path(f'/proc/{{pid}}/stat').read_text().rsplit(')',1)[1].split()
                match=stat[19]==(slot/'birth').read_text() if marker=='pid' else Path(f'/proc/{{pid}}/cwd').resolve(strict=True)==slot.resolve()
                return pid>1 and stat[0]!='Z' and match and os.getpgid(pid)==pid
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
    # A killed agent may leave read-only staging directories behind.
    sandbox=slot/'sandbox'
    if sandbox.is_dir() and sandbox.resolve()==sandbox:
        for directory,_,_ in os.walk(sandbox):
            os.chmod(directory,0o700)
    shutil.rmtree(slot)
cache=root/'_cache'
if cache.is_dir() and not cache.is_symlink() and cache.resolve() == cache: shutil.rmtree(cache)
"""
    checked(
        invoke(
            "ssh",
            runner,
            [*ssh, *remote.keepalive(), "--", host, shlex.quote(remote.python), "-I", "-"],
            input=cleanup,
            timeout=remote.control_timeout_s,
        )
    )
