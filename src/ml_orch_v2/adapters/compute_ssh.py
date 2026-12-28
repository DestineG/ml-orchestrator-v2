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
    BootstrapFailed,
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
    validate_billing_account_id,
)
from ._process import ControlNotStarted
from ._transport import (
    RemotePythonError,
    ReverseTunnelManager,
    build_ssh_args,
    cleanup_lease,
    extract_loopback_endpoints,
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
    validate_number,
    write_marker,
)

__all__ = ["SSHAdapter", "cleanup_lease"]

_DISPATCH = "bootstrap_dispatched"


def _mark_active(slot: Path) -> None:
    mark(slot, slot.parent.name)
    (slot / _DISPATCH).unlink(missing_ok=True)


def _argv(name: str, args: tuple[str, ...]) -> tuple[str, ...]:
    if (
        not isinstance(args, (list, tuple))
        or any(not isinstance(arg, str) or "\x00" in arg for arg in args)
        or (args and not args[0].strip())
    ):
        raise ValueError(f"{name} must be an argv sequence of strings")
    return tuple(args)


def _validate_target(
    host: str,
    physical_host_id: str | None,
    gpus: tuple[int, ...],
    ssh_identity: str | None,
    reverse_tunnel: bool,
) -> None:
    if (
        not isinstance(host, str)
        or not host.rsplit("@", 1)[-1].rstrip(".")
        or host.startswith("-")
        or any(c.isspace() or c == "\x00" for c in host)
        or not isinstance(gpus, (list, tuple))
        or any(type(g) is not int or g < 0 for g in gpus)
        or len(set(gpus)) != len(gpus)
        or type(reverse_tunnel) is not bool
        or (ssh_identity is not None and (not isinstance(ssh_identity, str) or not ssh_identity.strip()))
    ):
        raise ValueError("invalid SSH target")
    if physical_host_id is not None and (
        not isinstance(physical_host_id, str)
        or not physical_host_id.strip()
        or "\x00" in physical_host_id
    ):
        raise ValueError("invalid SSH physical_host_id")


def _release_mode(offer: Offer, lifecycle: str, mode: str, power: bool, stop: bool) -> str:
    unit, balance = offer.billing_unit, offer.account_balance
    validate_number("rate_per_hour", offer.rate_per_hour, allow_zero=True)
    if balance is not None and (type(balance) not in (int, float) or not -math.inf < balance < math.inf):
        raise ValueError("invalid SSH account_balance")
    if not isinstance(unit, str) or not unit or unit != unit.strip():
        raise ValueError("invalid SSH billing_unit")
    if lifecycle not in ("auto", offer.lifecycle):
        raise ValueError("SSH lifecycle conflicts with billing settings")
    if unit.upper() == "NONE" and (
        offer.lifecycle == "paid_attached" or power or stop or mode == "stop"
    ):
        raise ValueError("paid or power-managed SSH requires a non-NONE billing_unit")
    if mode not in ("auto", "cleanup", "stop") or (mode == "stop" and not stop):
        raise ValueError("invalid SSH release_mode or missing stop_command")
    if power and (not stop or mode == "cleanup"):
        raise ValueError("power_on_command requires stop_command and release_mode auto or stop")
    if offer.lifecycle == "paid_attached" and not stop and mode != "cleanup":
        raise ValueError("externally managed paid SSH requires explicit release_mode='cleanup'")
    if mode == "auto":
        return "stop" if stop else "cleanup"
    return mode


class SSHAdapter(DetachedLease):
    exclusive_slot = True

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
        physical_host_id: str | None = None,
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
        _validate_target(host, physical_host_id, gpus, ssh_identity, reverse_tunnel)
        validate_billing_account_id(billing_account_id)
        validate_number("ram_gb", ram_gb, allow_zero=True)
        validate_number("disk_gb", disk_gb, allow_zero=True)
        validate_number("ready_timeout_s", ready_timeout_s)
        validate_number("usage_cache_ttl_s", usage_cache_ttl_s, allow_zero=True)
        self.host, self.gpus, self.root, self.runner = host, tuple(gpus), root, runner
        self.physical_host_id = physical_host_id.strip().casefold() if physical_host_id else None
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
            balance_refreshable=bool(self.balance_command),
        )
        self.release_mode = _release_mode(
            self.offer, lifecycle, release_mode, bool(self.power_on_command), bool(self.stop_command)
        )
        self.lifecycle = self.offer.lifecycle
        self.ready_timeout_s, self.usage_cache_ttl_s = ready_timeout_s, usage_cache_ttl_s
        self._balance_cache: tuple[float | None, float] | None = None
        self.lazy_storage_bind = bool(self.power_on_command)
        self.remote = RemoteConfig(
            remote_root,
            python,
            connect_timeout_s,
            keepalive_interval_s,
            keepalive_count,
            control_timeout_s,
            startup_timeout_s,
        )
        self._configure_transport(
            _argv("ssh_args", ssh_args), tunnel_launcher, process_birth, terminate_pid
        )
        self.capabilities = self._capabilities(protocols, network_zones, mounted_volumes)

    def _capabilities(
        self,
        protocols: tuple[str, ...],
        network_zones: tuple[str, ...] | None,
        mounted_volumes: tuple[str, ...],
    ) -> ComputeCapabilities:
        if network_zones is None:
            network_zones = ("internet", "ssh_tunnel") if self.reverse_tunnel else ("internet",)
        return ComputeCapabilities(
            frozenset(protocols),
            frozenset(network_zones),
            frozenset(mounted_volumes),
            lazy_storage_bind=self.lazy_storage_bind,
        )

    def _configure_transport(
        self,
        ssh_args: tuple[str, ...],
        tunnel_launcher: Callable[[list[str]], subprocess.Popen[bytes]] | None,
        process_birth: Callable[[int], int | None] | None,
        terminate_pid: Callable[[int, int], None] | None,
    ) -> None:
        self.control_timeout_s = self.remote.control_timeout_s
        if self.lazy_storage_bind:
            self.create_timeout_s = self.ready_timeout_s + self.remote.startup_timeout_s
            validate_number("create_timeout_s", self.create_timeout_s)
        self.ssh = build_ssh_args(
            self.remote, ssh_args=ssh_args, port=self.port, identity=self.ssh_identity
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
        config: list[object] = [
            ssh_args,
            self.ssh_identity,
            self.power_on_command,
            self.stop_command,
            self.status_command,
        ]
        if self.physical_host_id:
            config.append(self.physical_host_id)
        controls = json.dumps(config)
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

    def _matches_policy(self, d: Path, *, allow_legacy: bool = True) -> bool:
        try:
            return (d / "policy.json").read_text() == self._policy
        except FileNotFoundError:
            # Pre-upgrade leases never authorized power management.
            return allow_legacy and not (
                self.power_on_command or self.stop_command or (d / "1/powering_on").exists()
            )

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
                    self.transport_timeout(did, 0, deadline)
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
            if (owner.exists() and owner.read_text().partition(":")[0] != d.name) or any(
                self._unresolved(other) for other in self.root.iterdir() if other != d and other.is_dir()
            ):
                (slot / "pending").unlink(missing_ok=True)
                (slot / "rejected").touch()
                raise CapacityBusy("GPU slot occupied")
            if slot.name == "1":
                write_marker(d / "policy.json", self._policy)
            write_marker(owner, spec.fence)

    def _power_on(self, slot: Path, deadline: float) -> float:
        did = slot.parent.name
        ready_until = time.time() + self.ready_timeout_s
        ready_by = min(deadline, ready_until)
        try:
            self.transport_timeout(did, 0, ready_by)
            write_marker(slot / "powering_on", str(ready_until))
            timeout = self.transport_timeout(did, 0, ready_by)
        except OSError as exc:
            (slot / "powering_on").unlink(missing_ok=True)
            raise BootstrapFailed(f"SSH power-on preflight failed ({type(exc).__name__})") from None
        try:
            self._command(self.power_on_command, timeout)
        except ControlNotStarted:
            (slot / "powering_on").unlink(missing_ok=True)
            raise BootstrapFailed("SSH power command could not start") from None
        except (OSError, subprocess.SubprocessError) as exc:
            (slot / "uncertain").touch()
            raise PendingVerify(did, detail=f"SSH power-on uncertain ({type(exc).__name__})") from None
        return ready_by

    def _prepare(self, d: Path, spec: EnsureSpec, deadline: float, ready_by: float | None) -> EnsureSpec:
        # No supervisor has been launched yet. A failure here can immediately
        # enter teardown even if the provider has already powered the host on.
        step = "Python readiness check"
        try:
            if ready_by is not None:
                try:
                    self._await_ready(d.name, ready_by)
                except RemotePythonError:
                    # A reply proves boot even if the interpreter cannot run the agent.
                    (d / "1/reached").touch()
                    raise
                if not self.status_command:
                    # The successful probe proves the start happened even if
                    # binding fails before the supervisor can become active.
                    (d / "1/ready").touch()
                self.transport_timeout(d.name, 0, ready_by)
            if spec.bind_access is not None:
                step = "storage binding"
                self.transport_timeout(d.name, 0, deadline)
                spec = replace(spec, access_plan=spec.bind_access(), bind_access=None)
            if self.reverse_tunnel:
                step = "reverse tunnel"
                endpoints = extract_loopback_endpoints(spec.access_plan)
                self.transport_timeout(d.name, 0, deadline)
                self._tunnels.ensure(d, self.host, self.port or 22, endpoints, deadline=deadline)
            step = "bootstrap preflight"
            self.transport_timeout(d.name, 0, deadline)
            return spec
        except Exception as exc:  # noqa: BLE001 - callbacks can fail with credential-bearing errors
            raise BootstrapFailed(f"SSH {step} failed ({type(exc).__name__})") from None

    def start(
        self,
        slot: Path,
        spec: EnsureSpec,
        stop_by: float,
        gpus: tuple[int, ...] | None = None,
        *,
        create_by: float | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        # A crash after dispatch may leave neither an ACK nor an exception.
        # A claim or completed preflight alone does not establish dispatch.
        d = slot.parent
        try:
            with slot_lock(d), slot_lock(self.root):
                # Storage binding and tunnel setup run without the owner lock.
                # Only the current generation may turn its claim into dispatch.
                if (
                    not self._matches_policy(d, allow_legacy=slot.name != "1")
                    or slots(self.root, d.name) != [slot]
                    or (slot / "task").read_text() != spec.fence
                    or (self.root / "owner").read_text() != spec.fence
                    or (slot / "aborted").exists()
                    or (d / "release").exists()
                ):
                    raise BootstrapFailed("SSH bootstrap ownership changed")
                write_marker(slot / _DISPATCH, "")
        except OSError as exc:
            raise BootstrapFailed(f"SSH dispatch preflight failed ({type(exc).__name__})") from None
        try:
            super().start(slot, spec, stop_by, gpus, create_by=create_by, cancelled=cancelled)
        except (ControlNotStarted, BootstrapFailed):
            (slot / _DISPATCH).unlink(missing_ok=True)
            raise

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
        with slot_lock(d):
            self._claim_owner(slot, spec, reuse_device, deadline)
            ready_by = (
                self._power_on(slot, deadline) if self.power_on_command and slot.name == "1" else None
            )
        spec = self._prepare(d, spec, deadline, ready_by)
        try:
            self.start(slot, spec, stop_by, self.gpus, create_by=create_by)
            with slot_lock(d):
                if not (d / "release").exists():
                    _mark_active(slot)
        except (OSError, subprocess.SubprocessError) as exc:
            if ready_by is None:
                raise
            (slot / "uncertain").touch()
            raise PendingVerify(did, detail=f"SSH startup uncertain ({type(exc).__name__})") from None
        return EnsureResult(did, self.offer)

    def _owns_claim(self, slot: Path) -> bool:
        # Both the generation and its policy are published before ownership.
        # A recorded power-on attempt remains relevant even if the owner is lost.
        d = slot.parent
        if (slot / "powering_on").exists():
            return True
        try:
            return (self.root / "owner").read_text().partition(":")[0] == d.name
        except FileNotFoundError:
            return False

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        results = []
        for slot in slots(self.root, device_lease_id):
            d, gen = slot.parent, int(slot.name)
            if (d / "release").exists() or (slot / "rejected").exists():
                continue
            active = (slot / "active").exists()
            dispatched = (slot / _DISPATCH).exists()
            uncertain = (slot / "uncertain").exists()
            if not active and not self._owns_claim(slot):
                # A lost owner file is not proof that an unacknowledged startup failed.
                if not dispatched and not uncertain and not self._tunnels.has_evidence(d):
                    continue
                state = "unknown"
            elif not active and not uncertain and pending(slot):
                if gen == 1 and not dispatched and not (slot / "powering_on").exists():
                    continue
                state = "unknown"
            else:
                observed = self._inspect_slot(slot, active)
                if observed is None:
                    continue
                state = observed
            results.append(
                InspectResult(d.name, d.name, state, generation=gen, agent_alive=state == "running")
            )
        return results

    def _inspect_slot(self, slot: Path, active: bool) -> str | None:
        try:
            return self._observe(slot, active)
        except OSError:
            # A cancellation during a probe must not hide sibling lost ACKs.
            if (slot.parent / "release").exists():
                return None
            raise

    def _observe(self, slot: Path, active: bool) -> str:
        d = slot.parent
        if not self._matches_policy(d):
            raise OSError("SSH lease policy or physical target changed")
        if self.status_command:
            status = self._status(self.control_timeout_s)
            if status != "running":
                return (
                    "unknown"
                    if status == "booting" or (not active and (slot / "powering_on").exists())
                    else "lost"
                )
        if self.reverse_tunnel:
            self._tunnels.maybe_heal(d)
        state = self.state(slot)
        if not active and state in ("running", "finished"):
            with slot_lock(d):
                if not (d / "release").exists():
                    _mark_active(slot)
        return state

    @staticmethod
    def _has_started(d: Path) -> bool:
        # Acknowledged shutdown can precede both supervisor activation and
        # provider STOPPED. Keep this distinct from a never-powered claim.
        # Check intent before its replacement, so promotion to active cannot
        # slip between the two reads during a concurrent ownership scan.
        markers = (_DISPATCH, "active", "powering_on", "ready", "reached", "stop_sent")
        return any(
            (slot / name).exists() for slot in d.iterdir() if slot.name.isdecimal() for name in markers
        )

    def _unresolved(self, d: Path) -> bool:
        return not (d / "released").exists() and (
            self._has_started(d) or self._tunnels.has_evidence(d) or any(d.glob("*/uncertain"))
        )

    def _release_unowned(self, d: Path, backend_ref: str | None) -> ReleaseResult:
        # Release can win between claim() and acquisition of the GPU slot.
        first = d / "1"
        if self._unresolved(d):
            return ReleaseResult(False, warning="SSH lease owner mismatch")
        if first.exists():
            (d / "released").touch()
        return ReleaseResult(True, never_created=not backend_ref and (first / "rejected").exists())

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        d = lease(self.root, device_lease_id)
        owner = self.root / "owner"
        first = d / "1"
        # Signal a tunnel bind while it is still holding the device lock.
        d.mkdir(parents=True, exist_ok=True)
        (d / "release").touch()
        warnings = []
        with slot_lock(d):
            with slot_lock(self.root):
                epoch = owner.read_text() if owner.exists() else ""
                if epoch.split(":")[0] != d.name:
                    return self._release_unowned(d, backend_ref)
            if backend_ref not in (None, d.name) or not self._matches_policy(d):
                return ReleaseResult(False, warning="SSH lease policy or physical target changed")
            try:
                self._tunnels.stop_locked(d)
            except Exception as exc:  # noqa: BLE001 - custom termination must not block paid shutdown
                warnings.append(f"SSH tunnel cleanup failed ({type(exc).__name__})")
            tunnel_pending = bool(warnings)
            never_powered = bool(self.power_on_command) and not self._has_started(d)
        # SSH cleanup is fenced by the lease ID. It may overlap a peer's retry.
        if not never_powered and not (first / "stop_sent").exists():
            try:
                cleanup_lease(self.runner, self.ssh, self.host, self.remote, d.name)
            except Exception as exc:  # noqa: BLE001 - failed cleanup must not block paid shutdown
                warnings.append(f"SSH remote cleanup failed ({type(exc).__name__})")
                if self.release_mode != "stop":
                    return ReleaseResult(False, warning=". ".join(warnings))
        with slot_lock(d):
            # A host stop, unlike remote cleanup, could affect a successor.
            with slot_lock(self.root):
                if not owner.exists() or owner.read_text() != epoch:
                    return ReleaseResult((d / "released").exists(), warning=". ".join(warnings) or None)
            if self.release_mode == "stop" and not never_powered:
                failure = self._stop(first)
                if failure:
                    warnings.append(failure)
                    return ReleaseResult(False, warning=". ".join(warnings))
            elif self.lifecycle == "paid_attached" and not never_powered:
                warnings.append("SSH lease cleaned up. External billing stop is unmanaged.")
            if tunnel_pending:
                return ReleaseResult(False, warning=". ".join(warnings))
            with slot_lock(self.root):
                (d / "released").touch()
                (first / "powering_on").unlink(missing_ok=True)
                owner.unlink()
            self._balance_cache = None
            return ReleaseResult(True, warning=". ".join(warnings) or None, never_created=never_powered)

    def _stop(self, first: Path) -> str | None:
        # Readiness is a launch deadline, never a substitute for a shutdown ACK.
        intent = first / "powering_on"
        sent = first / "stop_sent"
        uncertain = intent.exists() and not any(
            (first / marker).exists() for marker in ("active", "ready", "reached")
        )
        if sent.exists() and not self.status_command and not uncertain:
            return None
        observed_running = False
        if (uncertain or sent.exists()) and self.status_command:
            try:
                status = self._status(self.control_timeout_s)
                if status == "stopped" and sent.exists() and not uncertain:
                    return None
                observed_running = status == "running"
            except (OSError, subprocess.SubprocessError):
                pass
        try:
            self._command(self.stop_command, self.control_timeout_s)
        except (OSError, subprocess.SubprocessError) as exc:
            # Only an already established lease can recover a lost stop ACK
            # from the stopped state alone. A delayed boot may still be in flight.
            if uncertain or not self.status_command:
                return f"SSH host stop not confirmed ({type(exc).__name__})"
        else:
            if observed_running or not uncertain:
                sent.touch()
                intent.unlink(missing_ok=True)
                uncertain = False
        if self.status_command:
            try:
                if self._status(self.control_timeout_s) != "stopped":
                    return "SSH host stop not confirmed"
            except (OSError, subprocess.SubprocessError) as exc:
                return f"SSH host status unavailable ({type(exc).__name__})"
        if uncertain and (not self.status_command or pending(first, "powering_on")):
            return "SSH power-on still pending"
        return None
