"""Attached GPU slots with optional, explicitly managed host power controls."""

import hashlib
import json
import math
import subprocess
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Literal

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
from ._transport import (
    ReverseTunnelManager,
    build_ssh_args,
    cleanup_lease,
    extract_loopback_ports,
    probe_python,
)
from .remote import (
    DetachedLease,
    RemoteConfig,
    Runner,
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

__all__ = ["SSHAdapter", "cleanup_lease"]


def _argv(name: str, args: tuple[str, ...]) -> tuple[str, ...]:
    if (
        not isinstance(args, (list, tuple))
        or any(not isinstance(arg, str) or "\x00" in arg for arg in args)
        or (args and not args[0].strip())
    ):
        raise ValueError(f"{name} must be an argv sequence of strings")
    return tuple(args)


def _release_mode(offer: Offer, lifecycle: str, mode: str, power: bool, stop: bool) -> str:
    if (
        not isinstance(offer.billing_unit, str)
        or not offer.billing_unit.strip()
        or type(offer.rate_per_hour) not in (int, float)
        or not 0 <= offer.rate_per_hour < math.inf
    ):
        raise ValueError("invalid SSH billing_unit or rate_per_hour")
    if lifecycle not in ("auto", offer.lifecycle) or (
        lifecycle == "paid_attached" and offer.billing_unit == "NONE"
    ):
        raise ValueError("SSH lifecycle conflicts with billing settings")
    if offer.lifecycle == "free_attached" and (power or stop or mode == "stop"):
        raise ValueError("free_attached cannot manage power or stop the host")
    if mode == "auto":
        return "stop" if stop else "cleanup"
    if mode not in ("cleanup", "stop") or (mode == "stop" and not stop):
        raise ValueError("invalid SSH release_mode or missing stop_command")
    return mode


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
        network_zones: tuple[str, ...] | None = None,
        mounted_volumes: tuple[str, ...] = (),
        protocols: tuple[str, ...] = ("posix", "http", "gdrive"),
        remote_root: str = RemoteConfig.remote_root,
        python: str = RemoteConfig.python,
        connect_timeout_s: int = RemoteConfig.connect_timeout_s,
        keepalive_interval_s: int = RemoteConfig.keepalive_interval_s,
        keepalive_count: int = RemoteConfig.keepalive_count,
        control_timeout_s: float = RemoteConfig.control_timeout_s,
        startup_timeout_s: float = RemoteConfig.startup_timeout_s,
        lifecycle: Literal["auto", "free_attached", "paid_attached"] = "auto",
        release_mode: Literal["auto", "cleanup", "stop"] = "auto",
        port: int | None = None,
        ssh_identity: str | None = None,
        reverse_tunnel: bool = False,
        power_on_command: tuple[str, ...] = (),
        stop_command: tuple[str, ...] = (),
        status_command: tuple[str, ...] = (),
        balance_command: tuple[str, ...] = (),
        ready_timeout_s: float = 180.0,
        usage_cache_ttl_s: float = 20.0,
        tunnel_launcher: Callable[[list[str]], subprocess.Popen[bytes]] | None = None,
        process_birth: Callable[[int], int | None] | None = None,
        terminate_pid: Callable[[int, int], None] | None = None,
    ):
        if (
            not isinstance(host, str)
            or not host
            or host.startswith("-")
            or any(c.isspace() or c == "\x00" for c in host)
            or len(set(gpus)) != len(gpus)
            or any(type(g) is not int or g < 0 for g in gpus)
            or type(reverse_tunnel) is not bool
            or (
                ssh_identity is not None
                and (not isinstance(ssh_identity, str) or not ssh_identity.strip())
            )
            or type(ready_timeout_s) not in (int, float)
            or not 0 < ready_timeout_s < math.inf
            or type(usage_cache_ttl_s) not in (int, float)
            or not 0 <= usage_cache_ttl_s < math.inf
        ):
            raise ValueError("invalid SSH target or timeouts")
        self.host, self.gpus, self.root, self.runner = host, tuple(gpus), root, runner
        self.port, self.ssh_identity, self.reverse_tunnel = port, ssh_identity, reverse_tunnel
        self.power_on_command = _argv("power_on_command", power_on_command)
        self.stop_command = _argv("stop_command", stop_command)
        self.status_command = _argv("status_command", status_command)
        self.balance_command = _argv("balance_command", balance_command)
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
        self.release_mode = _release_mode(
            self.offer, lifecycle, release_mode, bool(self.power_on_command), bool(self.stop_command)
        )
        self.lifecycle = self.offer.lifecycle
        self.ready_timeout_s, self.usage_cache_ttl_s = ready_timeout_s, usage_cache_ttl_s
        self._balance_cache: tuple[float | None, float] | None = None
        self.lazy_storage_bind = bool(self.power_on_command)
        if self.lazy_storage_bind:
            self.create_timeout_s = ready_timeout_s + startup_timeout_s
        if network_zones is None:
            network_zones = ("internet", "ssh_tunnel") if reverse_tunnel else ("internet",)
        self.capabilities = ComputeCapabilities(
            frozenset(protocols),
            frozenset(network_zones),
            frozenset(mounted_volumes),
            lazy_storage_bind=self.lazy_storage_bind,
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
        self.ssh = build_ssh_args(
            self.remote, ssh_args=_argv("ssh_args", ssh_args), port=port, identity=ssh_identity
        )
        self._tunnels = ReverseTunnelManager(
            self.remote,
            lambda d, host, port: self.ssh,
            ssh_target_fn=str,
            launcher=tunnel_launcher,
            process_birth=process_birth,
            terminate_pid=terminate_pid,
        )
        self._policy = self._lease_policy(ssh_args)

    def _lease_policy(self, ssh_args: tuple[str, ...]) -> str:
        # Never persist the commands, key path or arbitrary SSH arguments in a lease.
        controls = json.dumps(
            [ssh_args, self.ssh_identity, self.power_on_command, self.stop_command, self.status_command]
        )
        return json.dumps(
            {
                "host": self.host,
                "port": self.port,
                "gpus": self.gpus,
                "remote_root": self.remote.remote_root,
                "lifecycle": self.lifecycle,
                "release_mode": self.release_mode,
                "controls_sha256": hashlib.sha256(controls.encode()).hexdigest(),
            }
        )

    def _matches_policy(self, d: Path) -> bool:
        try:
            return (d / "policy.json").read_text() == self._policy
        except FileNotFoundError:
            # Pre-upgrade leases never authorized power management.
            return not (self.power_on_command or self.stop_command or (d / "1/powering_on").exists())

    def connection(self, did: str) -> tuple[list[str], str]:
        if not self._matches_policy(lease(self.root, did)):
            raise OSError("SSH lease policy or physical target changed")
        return self.ssh, self.host

    def _command(self, args: tuple[str, ...], timeout: float) -> str:
        result = invoke("ssh_control", self.runner, list(args), timeout=timeout)
        if result.returncode:
            raise OSError(f"SSH lifecycle command failed (rc={result.returncode})")
        return (result.stdout or "").strip()

    def offers(self, needs: HardwareNeeds) -> list[Offer]:
        if not self.balance_command:
            return [self.offer]
        cache = self._balance_cache
        if cache is not None and time.monotonic() - cache[1] < self.usage_cache_ttl_s:
            return [replace(self.offer, account_balance=cache[0])]
        return self.fresh_offers(needs)

    def fresh_offers(self, needs: HardwareNeeds) -> list[Offer]:
        if not self.balance_command:
            return [self.offer]
        started = time.monotonic()
        try:
            value = float(self._command(self.balance_command, self.control_timeout_s))
            balance = value if math.isfinite(value) else None
        except (ValueError, OSError, subprocess.SubprocessError):
            balance = None
        self._balance_cache = (balance, started)
        return [replace(self.offer, account_balance=balance)]

    def _status(self, timeout: float) -> str:
        state = self._command(self.status_command, timeout)
        if state not in ("running", "stopped", "booting"):
            raise OSError("invalid SSH host status")
        return state

    def _await_ready(self, did: str, deadline: float) -> None:
        while True:
            timeout = self.transport_timeout(did, 0, deadline)
            try:
                if not self.status_command or self._status(timeout) == "running":
                    probe_python(self.runner, self.ssh, self.host, self.remote, deadline=deadline)
                    return
            except (ConnectionError, TimeoutError, subprocess.TimeoutExpired):
                # The power command can return before sshd starts accepting connections.
                self.transport_timeout(did, 0, deadline)
            time.sleep(min(1.0, max(0.0, deadline - time.time())))

    def _claim_owner(
        self, slot: Path, spec: EnsureSpec, reuse_device: str | None, deadline: float
    ) -> None:
        d, owner = slot.parent, self.root / "owner"
        if (d / "release").exists():
            raise CapacityUnavailable("released")
        if reuse_device:
            previous = d / str(int(slot.name) - 1)
            try:
                if (
                    reuse_device != d.name
                    or not self._matches_policy(d)
                    or (
                        not (previous / "aborted").exists()
                        and self.state(previous, deadline=deadline) != "finished"
                    )
                ):
                    raise CapacityUnavailable("slot not clean or SSH target changed")
            except OSError as exc:
                (slot / "uncertain").touch()
                raise PendingVerify(d.name, detail=redact(f"{type(exc).__name__}: {exc}")[:512]) from exc
        with slot_lock(self.root):
            if owner.exists() and owner.read_text().split(":")[0] != d.name:
                (slot / "pending").unlink(missing_ok=True)
                (slot / "rejected").touch()
                raise CapacityBusy("GPU slot occupied")
            if slot.name == "1":
                write_marker(d / "policy.json", self._policy)
            write_marker(owner, spec.fence)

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
        d = slot.parent
        if not new:
            if not self._matches_policy(d):
                raise CapacityUnavailable("SSH lease policy or physical target changed")
            return EnsureResult(did, self.offer)
        deadline = min(create_by, stop_by)
        powering_on = False
        try:
            with slot_lock(d):
                self._claim_owner(slot, spec, reuse_device, deadline)
                if self.power_on_command and slot.name == "1":
                    ready_by = min(deadline, time.time() + self.ready_timeout_s)
                    timeout = self.transport_timeout(did, 0, ready_by)
                    write_marker(slot / "powering_on", str(time.time() + self.ready_timeout_s))
                    powering_on = True
                    self._command(self.power_on_command, timeout)
            if powering_on:
                self._await_ready(did, ready_by)
            if spec.bind_access is not None:
                spec = replace(spec, access_plan=spec.bind_access(), bind_access=None)
            if self.reverse_tunnel:
                self._tunnels.ensure(
                    d, self.host, self.port or 22, extract_loopback_ports(spec.access_plan)
                )
            self.start(slot, spec, stop_by, self.gpus, create_by=create_by)
            with slot_lock(d):
                if not (d / "release").exists():
                    mark(slot, did)
        except Exception as exc:
            if not powering_on and not (slot / "powering_on").exists():
                raise
            (slot / "uncertain").touch()
            raise PendingVerify(did, detail=f"SSH startup uncertain ({type(exc).__name__})") from exc
        return EnsureResult(did, self.offer)

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        results = []
        for slot in slots(self.root, device_lease_id):
            d, gen = slot.parent, int(slot.name)
            if (d / "release").exists() or (slot / "rejected").exists():
                continue
            active = (slot / "active").exists()
            if not active and not (slot / "uncertain").exists() and pending(slot):
                if gen == 1 and not (slot / "powering_on").exists():
                    continue
                state = "unknown"
            else:
                try:
                    state = self._inspect_slot(slot, active)
                except OSError:
                    # A cancellation during a probe must not hide sibling lost ACKs.
                    if (d / "release").exists():
                        continue
                    raise
            results.append(
                InspectResult(d.name, d.name, state, generation=gen, agent_alive=state == "running")
            )
        return results

    def _inspect_slot(self, slot: Path, active: bool) -> str:
        d = slot.parent
        if not self._matches_policy(d):
            raise OSError("SSH lease policy or physical target changed")
        if self.status_command:
            status = self._status(self.control_timeout_s)
            if status != "running":
                return (
                    "unknown"
                    if status == "booting" or (not active and pending(slot, "powering_on"))
                    else "lost"
                )
        if self.reverse_tunnel:
            self._tunnels.maybe_heal(d)
        state = self.state(slot)
        if not active and state in ("running", "finished"):
            with slot_lock(d):
                if not (d / "release").exists():
                    mark(slot, d.name)
        return state

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        d = lease(self.root, device_lease_id)
        owner = self.root / "owner"
        first = d / "1"
        with slot_lock(d):
            (d / "release").touch()
            with slot_lock(self.root):
                epoch = owner.read_text() if owner.exists() else ""
                if epoch.split(":")[0] != d.name:
                    # Release can win between claim() and acquisition of the GPU slot.
                    if not (d / "released").exists() and (
                        (first / "powering_on").exists() or (first / "active").exists()
                    ):
                        return ReleaseResult(False, warning="SSH lease owner mismatch")
                    if first.exists():
                        (d / "released").touch()
                    return ReleaseResult(
                        True, never_created=not backend_ref and (first / "rejected").exists()
                    )
            if backend_ref not in (None, d.name) or not self._matches_policy(d):
                return ReleaseResult(False, warning="SSH lease policy or physical target changed")
            self._tunnels.stop_locked(d)
            never_powered = bool(self.power_on_command) and not (
                (first / "powering_on").exists() or (first / "active").exists()
            )
        # SSH cleanup is fenced by the lease ID. It may overlap a peer's retry.
        warning = None
        if not never_powered:
            try:
                cleanup_lease(self.runner, self.ssh, self.host, self.remote, d.name)
            except Exception as exc:  # noqa: BLE001 - a failed SSH cleanup must not prevent a paid stop
                warning = f"SSH remote cleanup failed ({type(exc).__name__})"
                if self.release_mode != "stop":
                    return ReleaseResult(False, warning=warning)
        with slot_lock(d):
            # A host stop, unlike remote cleanup, could affect a successor.
            with slot_lock(self.root):
                if not owner.exists() or owner.read_text() != epoch:
                    return ReleaseResult((d / "released").exists(), warning=warning)
            if self.release_mode == "stop" and not never_powered:
                failure = self._stop(first)
                if failure:
                    return ReleaseResult(False, warning=f"{warning}. {failure}" if warning else failure)
            elif self.lifecycle == "paid_attached" and not never_powered:
                warning = "SSH lease cleaned up. External billing stop is unmanaged."
            with slot_lock(self.root):
                (d / "released").touch()
                (first / "powering_on").unlink(missing_ok=True)
                owner.unlink()
            self._balance_cache = None
            return ReleaseResult(True, warning=warning, never_created=never_powered)

    def _stop(self, first: Path) -> str | None:
        # A crash during power-on can leave a delayed start in flight. An old
        # stopped snapshot alone is insufficient proof during this window.
        uncertain = not (first / "active").exists() and pending(first, "powering_on")
        if uncertain and self.status_command:
            try:
                uncertain = self._status(self.control_timeout_s) != "running"
            except (OSError, subprocess.SubprocessError):
                uncertain = True
        try:
            self._command(self.stop_command, self.control_timeout_s)
        except (OSError, subprocess.SubprocessError) as exc:
            if not self.status_command:
                return f"SSH host stop not confirmed ({type(exc).__name__})"
        # A lost acknowledgement or an already-stopped machine may give a
        # nonzero exit code. The provider's observed state is authoritative.
        if self.status_command:
            try:
                if self._status(self.control_timeout_s) != "stopped":
                    return "SSH host stop not confirmed"
            except (OSError, subprocess.SubprocessError) as exc:
                return f"SSH host status unavailable ({type(exc).__name__})"
        if uncertain:
            return "SSH power-on still pending"
        return None
