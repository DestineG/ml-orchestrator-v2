"""AutoDL Container Instance Pro adapter with SSH reverse-tunnel storage support."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from ..agent.node_agent import redact
from ..types import (
    BalanceBelowFloor,
    BootstrapFailed,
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
    OrchError,
    PendingVerify,
    ProviderAuthError,
    ReleaseResult,
    TaskSpec,
    default_speed_rank,
    validate_billing_account_id,
)
from . import _process, health
from ._transport import (
    HOST_RE,
    ReverseTunnelManager,
    TunnelPorts,
    build_ssh_args,
    cleanup_lease,
    extract_loopback_endpoints,
    extract_loopback_ports,
)
from .autodl_client import (
    BOOTING_STATUSES,
    DEFAULT_API_BASE,
    GONE_STATUSES,
    IMAGE_DONE,
    KNOWN_DATA_CENTERS,
    MODEL_BY_SPEC,
    PRESENT_STATUSES,
    REGION_SIGN_HINTS,
    SAVING_STATUSES,
    SHAPES,
    STOPPED_STATUSES,
    STOPPING_STATUSES,
    APICall,
    AutoDLClient,
    BalanceCache,
    InstanceProof,
    ProvisionTimeout,
    is_managed_row,
    is_not_found_error,
    is_saving_image_error,
    no_gpu,
    normalize_shapes,
    parse_ssh_endpoint,
    row_name,
    row_uuid,
    validate_data_centers,
)
from .autodl_images import (
    DEFAULT_IMAGE_UUID,
    AutoDLImageManager,
    ImageProfile,
    parse_image_profiles,
    resolve_pinned_image,
    verify_warm_endpoint,
)
from .autodl_images import resolve_image as resolve_image_profile
from .remote import (
    DetachedLease,
    RemoteConfig,
    Runner,
    claim,
    lease,
    mark,
    pending,
    run,
    slot_lock,
    slots,
    transport_cancelled,
    validate_number,
    write_marker,
)

__all__ = [
    "BOOTING_STATUSES",
    "DEFAULT_API_BASE",
    "DEFAULT_IMAGE_UUID",
    "GONE_STATUSES",
    "HOST_RE",
    "IMAGE_DONE",
    "KNOWN_DATA_CENTERS",
    "PRESENT_STATUSES",
    "REGION_SIGN_HINTS",
    "SAVING_STATUSES",
    "SHAPES",
    "STOPPED_STATUSES",
    "STOPPING_STATUSES",
    "AutoDLAdapter",
    "ImageProfile",
    "ReverseTunnelManager",
    "cleanup_lease",
    "os",
    "write_marker",
]

# Keep the adapter's original hooks available to legacy callers.
_extract_loopback_ports = extract_loopback_ports
_parse_ssh_endpoint = parse_ssh_endpoint
_win_kernel32 = _process.win_kernel32
_process_birth = _process.process_birth
_terminate_pid = _process.terminate_pid


class AutoDLAdapter(DetachedLease):
    """Manage AutoDL Container Instance Pro leases over OpenAPI + SSH."""

    lazy_storage_bind: bool = True

    def __init__(
        self,
        *,
        root: Path = Path(".ml-orch-v2/slots/autodl"),
        runner: Runner = run,
        token_file: str | None = None,
        token_env: str = "AUTODL_TOKEN",
        image_uuid: str = DEFAULT_IMAGE_UUID,
        cuda_v_from: int = 118,
        image_profiles: dict[str, Json] | None = None,
        expand_system_disk_by_gb: int = 0,
        data_center_list: tuple[str, ...] | list[str] = (),
        # Keep the raw configuration signature. normalize_shapes validates each tuple into a Shape.
        shapes: dict[str, tuple[Any, ...]] | None = None,
        release_mode: str | None = None,
        pinned_instance_uuid: str | None = None,
        lifecycle: Literal["auto", "paid_attached", "paid_ephemeral"] = "auto",
        ignore_instance_uuids: tuple[str, ...] | list[str] = (),
        proxy: str = "direct",
        api_base: str = DEFAULT_API_BASE,
        ssh_identity: str | None = None,
        ssh_args: tuple[str, ...] = (),
        provider_id: str = "autodl",
        reusable: bool = True,
        billing_account_id: str | None = None,
        network_zones: tuple[str, ...] = ("internet", "autodl_tunnel"),
        mounted_volumes: tuple[str, ...] = (),
        protocols: tuple[str, ...] = ("http", "gdrive", "posix"),
        remote_root: str = "/root/autodl-tmp/.ml-orch-v2",
        python: str = "/root/miniconda3/bin/python3",
        connect_timeout_s: int = RemoteConfig.connect_timeout_s,
        keepalive_interval_s: int = RemoteConfig.keepalive_interval_s,
        keepalive_count: int = RemoteConfig.keepalive_count,
        control_timeout_s: float = RemoteConfig.control_timeout_s,
        startup_timeout_s: float = RemoteConfig.startup_timeout_s,
        ready_timeout_s: float = 300.0,
        save_image_timeout_s: float = 600.0,
        usage_cache_ttl_s: float = 20.0,
        api_client: Callable[[str, str, Json | None, float], Json] | None = None,
        tunnel_launcher: Callable[[list[str]], subprocess.Popen[bytes]] | None = None,
        process_birth: Callable[[int], int | None] | None = None,
        terminate_pid: Callable[[int, int], None] | None = None,
    ):
        self.root = root
        self.image_lock_root = root
        self.runner = runner
        self.token_file = token_file
        self.token_env = token_env
        self.data_center_list = validate_data_centers(data_center_list)
        self.shapes = normalize_shapes(shapes)
        self.ssh_identity = ssh_identity
        self.ssh_args = tuple(ssh_args)
        self.provider_id = provider_id
        self.reusable = reusable
        validate_billing_account_id(billing_account_id)
        self.billing_account_id = billing_account_id
        self.capabilities = ComputeCapabilities(
            frozenset(protocols),
            frozenset(network_zones),
            frozenset(mounted_volumes),
            "agent",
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
        self._configure_lifecycle(pinned_instance_uuid, release_mode, lifecycle, ignore_instance_uuids)
        self._configure_image(image_uuid, cuda_v_from, image_profiles, expand_system_disk_by_gb)
        self._configure_timeouts(ready_timeout_s, save_image_timeout_s, usage_cache_ttl_s)
        self._configure_clients(proxy, api_base, api_client)
        self._configure_tunnels(tunnel_launcher, process_birth, terminate_pid)

    def _configure_lifecycle(
        self,
        pinned_instance_uuid: str | None,
        release_mode: str | None,
        lifecycle: str,
        ignore_instance_uuids: tuple[str, ...] | list[str],
    ) -> None:
        if pinned_instance_uuid is not None:
            if not isinstance(pinned_instance_uuid, str) or not pinned_instance_uuid.strip():
                raise ValueError("invalid pinned_instance_uuid")
            pinned_instance_uuid = pinned_instance_uuid.strip()
            if release_mode == "release":
                raise ValueError("pinned_instance_uuid requires release_mode='stop'")
        self.lifecycle = "paid_attached" if pinned_instance_uuid else "paid_ephemeral"
        if lifecycle not in ("auto", self.lifecycle):
            raise ValueError(
                f"AutoDL lifecycle must be 'auto' or '{self.lifecycle}' for this pinned_instance_uuid"
            )
        if release_mode is None:
            release_mode = "stop" if pinned_instance_uuid else "release"
        if release_mode not in ("release", "stop"):
            raise ValueError("release_mode must be 'release' or 'stop'")
        if not isinstance(ignore_instance_uuids, (tuple, list)) or any(
            not isinstance(uid, str) or not uid.strip() for uid in ignore_instance_uuids
        ):
            raise ValueError("invalid ignore_instance_uuids")
        self.pinned_instance_uuid = pinned_instance_uuid
        self.ignore_instance_uuids = frozenset(uid.strip() for uid in ignore_instance_uuids)
        self.release_mode = release_mode

    def _configure_image(
        self,
        image_uuid: str,
        cuda_v_from: int,
        image_profiles: dict[str, Json] | None,
        expand_system_disk_by_gb: int,
    ) -> None:
        if (
            not isinstance(image_uuid, str)
            or not image_uuid.strip()
            or type(expand_system_disk_by_gb) is not int
            or not 0 <= expand_system_disk_by_gb <= 500
            or type(cuda_v_from) is not int
            or cuda_v_from <= 0
        ):
            raise ValueError("invalid AutoDL image_uuid, cuda_v_from, or expand_system_disk_by_gb")
        self.image_uuid = image_uuid.strip()
        self.cuda_v_from = cuda_v_from
        self.image_profiles = parse_image_profiles(image_profiles, cuda_v_from, self.remote.python)
        self.expand_system_disk_by_gb = int(expand_system_disk_by_gb)

    def _configure_timeouts(
        self, ready_timeout_s: float, save_image_timeout_s: float, usage_cache_ttl_s: float
    ) -> None:
        validate_number("ready_timeout_s", ready_timeout_s)
        validate_number("save_image_timeout_s", save_image_timeout_s)
        validate_number("usage_cache_ttl_s", usage_cache_ttl_s, allow_zero=True)
        self.control_timeout_s = self.remote.control_timeout_s
        self.ready_timeout_s = ready_timeout_s
        self.save_image_timeout_s = save_image_timeout_s
        self.create_timeout_s = ready_timeout_s + self.remote.startup_timeout_s
        validate_number("create_timeout_s", self.create_timeout_s)
        self.pending_verify_timeout_s = max(ready_timeout_s + 30.0, 330.0)
        self.usage_cache_ttl_s = float(usage_cache_ttl_s)

    def _configure_clients(self, proxy: str, api_base: str, api_client: APICall | None) -> None:
        if proxy not in ("direct", "auto"):
            raise ValueError("proxy must be 'direct' or 'auto'")
        parsed_api = urlsplit(api_base)
        if parsed_api.scheme != "https" and parsed_api.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("AutoDL api_base must use https://")
        self.proxy = proxy
        self.api_base = api_base.rstrip("/")
        self._client = AutoDLClient(self, api_client, clock=time)
        self._images = AutoDLImageManager(self, self._client, clock=time)
        self._token = self._client.token
        self._image_name_lock = self._images.image_name_lock
        self._find_saved_image_status = self._images.find_saved_image_status

    def _configure_tunnels(
        self,
        tunnel_launcher: Callable[[list[str]], subprocess.Popen[bytes]] | None,
        process_birth: Callable[[int], int | None] | None,
        terminate_pid: Callable[[int, int], None] | None,
    ) -> None:
        if tunnel_launcher is None:
            process_birth = process_birth if process_birth is not None else _process_birth
            terminate_pid = terminate_pid if terminate_pid is not None else _terminate_pid
        self._tunnels = ReverseTunnelManager(
            self.remote,
            ssh_base_args_fn=self._ssh_base_args,
            ssh_target_fn=lambda host: "root@" + host,
            token_env=self.token_env,
            launcher=tunnel_launcher,
            process_birth=process_birth,
            terminate_pid=terminate_pid,
        )

    def _api(
        self, method: str, path: str, body: Json | None = None, *, timeout: float | None = None
    ) -> Json:
        return self._client._api(method, path, body, timeout=timeout)

    @property
    def _api_client(self) -> APICall | None:
        return self._client._api_client

    @_api_client.setter
    def _api_client(self, value: APICall | None) -> None:
        self._client._api_client = value

    @property
    def _balance_cache(self) -> BalanceCache | None:
        return self._client._balance_cache

    @_balance_cache.setter
    def _balance_cache(self, value: BalanceCache | None) -> None:
        self._client._balance_cache = value

    def balance(self) -> float | None:
        return self._client.balance(api=self._api)

    def snapshot(self) -> float | None:
        return self._client.snapshot(quote=self.balance)

    def list_instances(self) -> list[Json]:
        return self._client.list_instances()

    def list_private_images(self) -> list[Json]:
        return self._client.list_private_images()

    def resolve_image(self, hardware: str, task: TaskSpec | None = None) -> ImageProfile:
        return resolve_image_profile(self, hardware, task)

    def warm_endpoint(self, did: str, generation: int, image_uuid: str) -> Json:
        return verify_warm_endpoint(self.root, did, generation, image_uuid)

    def offers(
        self, needs: HardwareNeeds, *, eligible: Callable[[Offer], bool] | None = None
    ) -> list[Offer]:
        return self._catalog(eligible, refresh=False)

    def fresh_offers(
        self, needs: HardwareNeeds, *, eligible: Callable[[Offer], bool] | None = None
    ) -> list[Offer]:
        return self._catalog(eligible, refresh=True)

    def _catalog(self, eligible: Callable[[Offer], bool] | None, *, refresh: bool) -> list[Offer]:
        catalog = [
            Offer(
                self.provider_id,
                model,
                ram,
                disk,
                "CNY",
                rate,
                None,
                "attached" if self.pinned_instance_uuid else "ephemeral",
                self.reusable,
                billing_account_id=self.billing_account_id,
                speed_rank=default_speed_rank(MODEL_BY_SPEC.get(gpu_spec.lower(), model), ram),
            )
            for model, (gpu_spec, _, ram, disk, rate) in self.shapes.items()
        ]
        # Reject impossible image/hardware pairs before contacting the wallet endpoint.
        if eligible is not None:
            catalog = [o for o in catalog if eligible(o)]
        if not catalog:
            return []
        balance = (
            self._client.snapshot(quote=self.balance, allow_stale=False)
            if refresh
            else self._client.cached_snapshot(quote=self.balance)
        )
        return [replace(o, account_balance=balance) for o in catalog]

    def _owner(self) -> str:
        try:
            return (self.root / "owner").read_text(encoding="utf-8").split(":")[0]
        except FileNotFoundError:
            return ""

    @staticmethod
    def _recorded_uuid(d: Path, backend_ref: str | None = None) -> str:
        refs = {
            p.read_text(encoding="utf-8").strip()
            for marker in ("instance_uuid", "active")
            for p in d.glob("*/" + marker)
            if p.is_file()
        }
        refs -= {"", "orch-" + d.name}
        if not refs:
            # Older or interrupted registrations may have only an SSH endpoint.
            for path in d.glob("*/endpoint"):
                endpoint = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(endpoint, dict) or not row_uuid(endpoint):
                    raise OrchError("missing AutoDL endpoint identity")
                refs.add(row_uuid(endpoint))
        if backend_ref:
            refs.add(backend_ref)
        refs.discard("orch-" + d.name)
        if len(refs) > 1:
            raise OrchError("conflicting AutoDL lease UUIDs")
        return next(iter(refs), "")

    def _remember_uuid(self, d: Path, uid: str) -> None:
        """Bind the first proven identity under slot_lock(d), even before activation."""
        if not uid or self._recorded_uuid(d, uid) != uid:
            raise OrchError("missing AutoDL lease UUID")
        marker = d / "1" / "instance_uuid"
        if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != uid:
            marker.parent.mkdir(exist_ok=True)
            write_marker(marker, uid)

    def _probe_uuid(self, uid: str, did: str, *, require_name: bool = False) -> InstanceProof:
        try:
            snap = self._client.instance_snapshot(uid)
        except OSError as exc:
            if is_not_found_error(exc):
                return InstanceProof("ABSENT", uid)
            raise
        status = str(snap.get("status") or "").lower()
        if status in GONE_STATUSES:
            return InstanceProof("ABSENT", uid, status)
        if (
            not self.pinned_instance_uuid
            and (require_name or row_name(snap))
            and not is_managed_row(snap, did)
        ):
            return InstanceProof("UNKNOWN", uid, warning="AutoDL instance name mismatch")
        if status not in PRESENT_STATUSES:
            return InstanceProof("UNKNOWN", uid, warning="unknown AutoDL instance status")
        return InstanceProof("PRESENT", uid, status, no_gpu=no_gpu(snap))

    @staticmethod
    def _unadopted_pin(first: Path, recorded: str) -> bool:
        # The controller can die between reserving owner and inspecting the machine.
        # A caller's backend_ref cannot substitute for a local adoption or boot record.
        return (first / "external_boot").exists() or (
            not recorded and not (first / "powering_on").exists()
        )

    def _observe_instance(
        self, d: Path, backend_ref: str | None = None, *, inventory: list[Json] | None = None
    ) -> InstanceProof:
        """Prove identity before acting. A list omission alone cannot disprove a known UUID."""
        did = d.name
        if pinned := self.pinned_instance_uuid:
            recorded = self._recorded_uuid(d)
            if self._owner() != did or recorded not in ("", pinned) or backend_ref not in (None, pinned):
                return InstanceProof("UNKNOWN", warning="AutoDL pinned lease owner or UUID mismatch")
            first = d / "1"
            if self._unadopted_pin(first, recorded):
                return InstanceProof("UNKNOWN", warning="AutoDL pinned instance not yet adopted")
            return self._probe_uuid(pinned, did)
        uid = self._recorded_uuid(d, backend_ref)
        if uid in self.ignore_instance_uuids:
            return InstanceProof("UNKNOWN", warning="AutoDL UUID excluded from management")
        rows = self.list_instances() if inventory is None else inventory
        matches: list[Json] = []
        absent = InstanceProof("ABSENT")
        for row in rows:
            ref = row_uuid(row)
            if ref in self.ignore_instance_uuids:
                continue
            status = str(row.get("status") or "").lower()
            gone = status in GONE_STATUSES
            if not uid and not gone and not row_name(row).strip():
                return InstanceProof("UNKNOWN", warning="AutoDL instance name missing")
            if uid and ref == uid and not is_managed_row(row, did):
                return InstanceProof("UNKNOWN", uid, warning="AutoDL instance name mismatch")
            if not is_managed_row(row, did):
                continue
            if gone:
                absent = InstanceProof("ABSENT", ref, status)
                if uid == ref:
                    return absent
            else:
                matches.append(row)
        if not matches:
            if uid:
                return self._probe_uuid(uid, did, require_name=True)
            return absent
        if uid:
            matches = [row for row in matches if row_uuid(row) == uid]
        if len(matches) != 1:
            return InstanceProof("UNKNOWN", uid, warning="ambiguous or conflicting AutoDL instance UUID")
        row = matches[0]
        uid = row_uuid(row)
        status = str(row.get("status") or "").lower()
        if not status:
            return self._probe_uuid(uid, did)
        if status not in PRESENT_STATUSES:
            return InstanceProof("UNKNOWN", uid, warning="unknown AutoDL instance status")
        return InstanceProof("PRESENT", uid, status, no_gpu=no_gpu(row))

    def _find_instances_for_did(self, did: str) -> list[Json]:
        proof = self._observe_instance(lease(self.root, did))
        if proof.state == "UNKNOWN":
            raise OrchError(proof.warning)
        if proof.state == "ABSENT":
            return []
        return [{"instance_uuid": proof.uid, "status": proof.status}]

    def _ssh_base_args(self, d: Path, host: str, port: int) -> list[str]:
        if not HOST_RE.fullmatch(host) or not 1 <= port <= 65535:
            raise ValueError("invalid AutoDL SSH endpoint")
        return build_ssh_args(
            self.remote,
            ssh_args=self.ssh_args,
            port=port,
            identity=self.ssh_identity,
            known_hosts=d / "known_hosts",
            accept_new=True,
        )

    def _latest_endpoint(self, did: str) -> Json:
        d = lease(self.root, did)
        endpoints = sorted(d.glob("*/endpoint"), key=lambda p: int(p.parent.name))
        if not endpoints:
            raise OSError(f"AutoDL endpoint missing for {did}")
        info: Json = json.loads(endpoints[-1].read_text(encoding="utf-8"))
        return info

    def remote_python(self, did: str) -> str:
        return str(self._latest_endpoint(did).get("python") or self.remote.python)

    def connection(self, did: str) -> tuple[list[str], str]:
        d = lease(self.root, did)
        info = self._latest_endpoint(did)
        if self.pinned_instance_uuid and (
            self._owner() != did or row_uuid(info) != self.pinned_instance_uuid
        ):
            raise OSError("AutoDL pinned endpoint ownership changed")
        host = str(info["host"])
        port = int(info["port"])
        return self._ssh_base_args(d, host, port), "root@" + host

    def _stop_tunnel_locked(self, d: Path) -> None:
        self._tunnels.stop_locked(d)

    def _retire_tunnel(self, d: Path) -> str | None:
        try:
            self._stop_tunnel_locked(d)
        except Exception as exc:  # noqa: BLE001 - process cleanup cannot block a paid shutdown
            warning = f"AutoDL tunnel cleanup unconfirmed ({type(exc).__name__})"
            logging.getLogger(__name__).warning("%s for lease %s", warning, d.name)
            return warning
        return None

    def _ensure_tunnel(
        self,
        d: Path,
        host: str,
        port: int,
        tunnel_ports: TunnelPorts,
        *,
        deadline: float | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        self._tunnels.ensure(d, host, port, tunnel_ports, deadline=deadline, cancelled=cancelled)

    def _maybe_heal_tunnel(self, d: Path) -> None:
        self._tunnels.maybe_heal(d)

    def _running_pin_image(
        self, slot: Path, spec: EnsureSpec, profile: ImageProfile, snap: Json
    ) -> ImageProfile | None:
        if no_gpu(snap):
            raise CapacityBusy("AutoDL pinned instance has no GPU")
        try:
            return resolve_pinned_image(self, spec, profile, snap)
        except OrchError as exc:
            d = slot.parent
            if (slot / "powering_on").exists():
                result = self.release(d.name, self.pinned_instance_uuid)
                if not result.clean:
                    raise BootstrapFailed(f"{exc} Shutdown unconfirmed: {result.warning}") from exc
            else:
                with slot_lock(d):
                    if self._owner() == d.name and not (d / "release").exists():
                        self._reject_pinned_locked(slot)
            raise

    def _wait_ready(
        self,
        slot: Path,
        instance_uuid: str,
        deadline: float,
        spec: EnsureSpec,
        profile: ImageProfile,
        installed: ImageProfile | None,
    ) -> tuple[str, int, ImageProfile]:
        while True:
            if (slot.parent / "release").exists():
                raise PendingVerify(instance_uuid, detail="release requested while waiting for boot")
            snap = self._client.instance_snapshot(instance_uuid)
            status = str(snap.get("status") or "").lower()
            if status == "running":
                if self.pinned_instance_uuid:
                    # The first running snapshot may reveal the image before SSH is ready.
                    installed = self._running_pin_image(slot, spec, profile, snap) or installed
                ep = _parse_ssh_endpoint(snap)
                if ep is not None:
                    if self.pinned_instance_uuid:
                        # Configured Python remains useful, but config is not proof of the image.
                        profile = installed or replace(profile, image_uuid="")
                    return ep[0], ep[1], profile
            elif status in GONE_STATUSES or status in ("error", "failed", "create_failed"):
                raise CapacityUnavailable(f"AutoDL instance entered terminal status: {status}")
            if time.time() >= deadline:
                raise PendingVerify(
                    instance_uuid,
                    detail=f"AutoDL instance not ready before deadline (status={status})",
                )
            time.sleep(min(3.0, max(0.2, deadline - time.time())))

    def _provision_pending(self, slot: Path, observed_at: float) -> bool:
        marker = slot / ("powering_on" if self.pinned_instance_uuid else "pending")
        try:
            value = marker.read_text(encoding="utf-8").strip()
            # Older controllers wrote an empty powering_on file before the POST.
            if not value and self.pinned_instance_uuid:
                return observed_at < marker.stat().st_mtime + self.pending_verify_timeout_s
        except FileNotFoundError:
            return False
        return observed_at < float(value)

    def _reject_pinned_locked(self, slot: Path) -> None:
        """Drop a claim that never started the machine, without stopping an external boot."""
        for marker in ("powering_on", "pending", "instance_uuid"):
            (slot / marker).unlink(missing_ok=True)
        (slot / "rejected").touch()
        with slot_lock(self.root):
            if self._owner() == slot.parent.name:
                (self.root / "owner").unlink()

    def _provision_timeout(
        self,
        slot: Path,
        fence: str,
        deadline: float,
        *,
        visibility_limit: float = float("inf"),
    ) -> ProvisionTimeout:
        """Re-arm visibility at dispatch, then check the claim after the marker write."""

        def validate() -> float:
            cancelled = self._bootstrap_cancelled(slot, fence, deadline)
            now = time.time()
            if cancelled or now >= deadline:
                raise CapacityUnavailable("lease cancelled or expired before AutoDL provisioning")
            return now

        def remaining() -> float:
            return min(self.control_timeout_s, deadline - validate())

        def dispatch() -> float:
            marker = slot / ("powering_on" if self.pinned_instance_uuid else "pending")
            window = self.pending_verify_timeout_s
            start = latest = time.time()
            while True:
                until = min(visibility_limit, latest + window)
                try:
                    write_marker(marker, str(until))
                except OSError as exc:
                    raise CapacityUnavailable("AutoDL intent write failed before dispatch") from exc
                checked = validate()
                if until >= min(visibility_limit, checked + window):
                    return min(self.control_timeout_s, deadline - checked)
                # Publishing and rechecking the fence can themselves block. Allow
                # for the measured cost on retry, bounded by the last legal POST.
                latest = min(deadline, checked + max(0.01, checked - start))

        return ProvisionTimeout(remaining, dispatch)

    def _power_on_pinned(
        self, slot: Path, spec: EnsureSpec, uid: str, deadline: float, profile: ImageProfile
    ) -> ImageProfile | None:
        d = slot.parent
        owner = self.root / "owner"
        # Serialize power_on against release of this lease. The provider lock
        # only protects changes of ownership, so contenders can fail quickly.
        with slot_lock(d):
            if (d / "release").exists() or time.time() >= deadline:
                (slot / "pending").unlink(missing_ok=True)
                raise CapacityUnavailable("lease closed before AutoDL power_on")
            with slot_lock(self.root):
                if owner.exists() and self._owner() != d.name:
                    (slot / "pending").unlink(missing_ok=True)
                    (slot / "rejected").touch()
                    raise CapacityBusy("AutoDL pinned instance occupied")
                write_marker(owner, spec.fence)
            timeout = None
            try:
                snap = self._client.instance_snapshot(uid)
                if self._bootstrap_cancelled(slot, spec.fence, deadline):
                    raise CapacityUnavailable("lease closed during AutoDL snapshot")
                status = str(snap.get("status") or "").lower()
                installed = resolve_pinned_image(self, spec, profile, snap)
                if status in BOOTING_STATUSES | {"running"} and no_gpu(snap):
                    raise CapacityBusy("AutoDL pinned instance has no GPU")
                if status not in STOPPED_STATUSES | BOOTING_STATUSES | {"running"}:
                    raise CapacityUnavailable(f"AutoDL pinned instance unavailable: {status}")
                if status in BOOTING_STATUSES:
                    # Reserve the slot, but adopt an external boot only once a
                    # running GPU endpoint is observed. Release may race this wait.
                    write_marker(slot / "external_boot", uid)
                    return installed
                if status in STOPPED_STATUSES:
                    # Persist powering_on BEFORE instance_uuid so a crash prior to
                    # power_on never masquerades as an adopted GPU instance.
                    write_marker(slot / "powering_on", str(time.time() + self.pending_verify_timeout_s))
                    write_marker(slot / "instance_uuid", uid)
                    timeout = self._provision_timeout(slot, spec.fence, deadline)
                    self._client.power_on(uid, timeout=timeout)
                else:
                    write_marker(slot / "instance_uuid", uid)
                return installed
            except (OSError, OrchError) as exc:
                if isinstance(exc, OSError) and timeout is not None:
                    (slot / "uncertain").touch()
                    raise PendingVerify(uid, detail=redact(str(exc))[:512]) from exc
                # A read failed before power_on, or the provider explicitly declined it.
                self._reject_pinned_locked(slot)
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
        gen = int(spec.fence.split(":")[1])
        if (reuse_device is None and gen != 1) or (
            reuse_device is not None and (reuse_device != did or gen < 2 or not self.reusable)
        ):
            raise CapacityUnavailable("invalid AutoDL reuse")
        profile = self.resolve_image(spec.offer.hardware, spec.task)
        ep_data = self.warm_endpoint(did, gen - 1, profile.image_uuid) if reuse_device else {}
        d = lease(self.root, did)
        slot, new = claim(
            self.root,
            did,
            spec,
            create_by,
            stop_by,
            visibility_until=min(stop_by, create_by + 120, time.time() + self.pending_verify_timeout_s),
        )
        if self.pinned_instance_uuid and (reuse_device or not new):
            with slot_lock(d), slot_lock(self.root):
                if self._owner() != did or (d / "release").exists():
                    raise CapacityBusy("AutoDL pinned instance not owned by this lease")
                if self._recorded_uuid(d) != self.pinned_instance_uuid:
                    raise CapacityUnavailable("AutoDL pinned instance UUID changed")
                if new:
                    write_marker(self.root / "owner", spec.fence)
        if not new:
            endpoint = slot / "endpoint"
            uid = (
                row_uuid(json.loads(endpoint.read_text(encoding="utf-8"))) if endpoint.is_file() else ""
            )
            return EnsureResult(uid or ("orch-" + did), spec.offer)
        # The absence-verification window can close before a slow, healthy
        # bootstrap. Other controllers must still honor its creation deadline.
        write_marker(slot / "starting", str(min(create_by, stop_by)))
        try:
            return self._start_generation(slot, spec, profile, ep_data, create_by, stop_by)
        finally:
            (slot / "starting").unlink(missing_ok=True)

    def _start_generation(
        self,
        slot: Path,
        spec: EnsureSpec,
        profile: ImageProfile,
        ep_data: Json,
        create_by: float,
        stop_by: float,
    ) -> EnsureResult:
        deadline = min(create_by, stop_by)
        if int(slot.name) > 1:
            instance_uuid, host, port = self._reuse_generation(slot, profile, ep_data, deadline)
        else:
            installed = None
            if self.pinned_instance_uuid:
                instance_uuid = self.pinned_instance_uuid
                installed = self._power_on_pinned(slot, spec, instance_uuid, deadline, profile)
            else:
                instance_uuid, closed = self._create_instance(slot, spec, profile, create_by, stop_by)
                if closed:
                    return EnsureResult(instance_uuid, spec.offer)
            endpoint = self._first_endpoint(slot, instance_uuid, spec, profile, installed, deadline)
            if endpoint is None:
                return EnsureResult(instance_uuid, spec.offer)
            host, port = endpoint
        self._bootstrap(slot, spec, instance_uuid, host, port, create_by, stop_by)
        return EnsureResult(instance_uuid, spec.offer)

    @staticmethod
    def _record_endpoint(
        slot: Path, instance_uuid: str, host: str, port: int, profile: ImageProfile
    ) -> None:
        endpoint = {
            "host": host,
            "port": port,
            "instance_uuid": instance_uuid,
            "image_uuid": profile.image_uuid,
            "python": profile.python,
        }
        write_marker(slot / "endpoint", json.dumps(endpoint))

    def _reuse_generation(
        self, slot: Path, profile: ImageProfile, ep_data: Json, deadline: float
    ) -> tuple[str, str, int]:
        did, gen = slot.parent.name, int(slot.name)
        instance_uuid = ""
        previous = slot.parent / str(gen - 1)
        try:
            if not ((previous / "active").exists() or (previous / "aborted").exists()):
                raise CapacityUnavailable("AutoDL previous generation not active")
            instance_uuid = str(ep_data["instance_uuid"])
            if (
                self.pinned_instance_uuid and instance_uuid != self.pinned_instance_uuid
            ) or instance_uuid in self.ignore_instance_uuids:
                raise CapacityUnavailable("AutoDL instance not available for reuse")
            snap = self._client.instance_snapshot(instance_uuid)
            if self.pinned_instance_uuid and snap.get("image_uuid") not in (
                None,
                "",
                profile.image_uuid,
            ):
                raise CapacityUnavailable("AutoDL pinned instance image_uuid mismatch")
            if str(snap.get("status") or "").lower() != "running":
                raise CapacityUnavailable("AutoDL instance not running")
            fresh_ep = _parse_ssh_endpoint(snap)
            if fresh_ep is not None:
                host, port = fresh_ep
            else:
                host, port = str(ep_data["host"]), int(ep_data["port"])
            write_marker(slot / "instance_uuid", instance_uuid)
            self._record_endpoint(slot, instance_uuid, host, port, profile)
            if (
                not (previous / "aborted").exists()
                and self.state(previous, deadline=deadline) != "finished"
            ):
                raise CapacityUnavailable("AutoDL previous generation not finished")
        except (OSError, subprocess.SubprocessError) as exc:
            (slot / "uncertain").touch()
            raise PendingVerify(
                instance_uuid or did, detail=redact(f"{type(exc).__name__}: {exc}")[:512]
            ) from exc
        except CapacityUnavailable:
            (slot / "pending").unlink(missing_ok=True)
            raise
        return instance_uuid, host, port

    def _create_instance(
        self, slot: Path, spec: EnsureSpec, profile: ImageProfile, create_by: float, stop_by: float
    ) -> tuple[str, bool]:
        """Return the acknowledged UUID and whether release raced the create."""
        d, did = slot.parent, slot.parent.name
        model = spec.offer.hardware
        if model not in self.shapes:
            (slot / "pending").unlink(missing_ok=True)
            raise CapacityUnavailable(f"unknown AutoDL hardware: {model}")
        gpu_spec_uuid, gpu_count, _, _, _ = self.shapes[model]
        body: Json = {
            "gpu_spec_uuid": gpu_spec_uuid,
            "req_gpu_amount": gpu_count,
            "image_uuid": profile.image_uuid,
            "cuda_v_from": profile.cuda_v_from,
            "expand_system_disk_by_gb": self.expand_system_disk_by_gb,
            "instance_name": "orch-" + did,
        }
        if self.data_center_list:
            body["data_center_list"] = list(self.data_center_list)
        try:
            timeout = self._provision_timeout(
                slot, spec.fence, min(create_by, stop_by), visibility_limit=create_by + 120
            )
            instance_uuid = self._client.create_instance(body, timeout=timeout)
            with slot_lock(d):
                self._remember_uuid(d, instance_uuid)
                (slot / "rejected").unlink(missing_ok=True)
                if (d / "release").exists() or (d / "released").exists():
                    (d / "released").unlink(missing_ok=True)
                    return instance_uuid, True
                if instance_uuid in self.ignore_instance_uuids:
                    raise OSError("AutoDL returned an excluded UUID")
        except (CapacityBusy, BalanceBelowFloor, ProviderAuthError, OrchError):
            (slot / "rejected").touch()
            (slot / "pending").unlink(missing_ok=True)
            raise
        except (OSError, subprocess.SubprocessError) as exc:
            (slot / "uncertain").touch()
            raise PendingVerify(
                "orch-" + did, detail=redact(f"{type(exc).__name__}: {exc}")[:512]
            ) from exc
        return instance_uuid, False

    def _first_endpoint(
        self,
        slot: Path,
        instance_uuid: str,
        spec: EnsureSpec,
        profile: ImageProfile,
        installed: ImageProfile | None,
        deadline: float,
    ) -> tuple[str, int] | None:
        d, did = slot.parent, slot.parent.name
        ready_deadline = min(deadline, time.time() + self.ready_timeout_s)
        external = slot / "external_boot"
        try:
            host, port, profile = self._wait_ready(
                slot, instance_uuid, ready_deadline, spec, profile, installed
            )
            if self.pinned_instance_uuid and external.exists():
                with slot_lock(d):
                    if (d / "release").exists() or self._owner() != did:
                        raise CapacityBusy("AutoDL lease closed during external boot")
                    external.replace(slot / "instance_uuid")
            self._record_endpoint(slot, instance_uuid, host, port, profile)
            return host, port
        except CapacityBusy:
            if self.pinned_instance_uuid:
                with slot_lock(d):
                    if not (slot / "powering_on").exists():
                        self._reject_pinned_locked(slot)
            raise
        except (OSError, CapacityUnavailable, PendingVerify) as exc:
            if self.pinned_instance_uuid and external.exists():
                with slot_lock(d):
                    self._reject_pinned_locked(slot)
                raise CapacityBusy("AutoDL external boot not ready") from exc
            if (d / "release").exists():
                return None
            (slot / "uncertain").touch()
            raise BootstrapFailed(redact(getattr(exc, "detail", "") or str(exc))[:512]) from exc

    def _bootstrap_cancelled(self, slot: Path, fence: str, deadline: float) -> bool:
        """Revalidate the claim even for storage plans that need no tunnel."""
        d = slot.parent
        try:
            return (
                # Complete potentially slow identity reads before the last
                # cancellation, release and deadline checks at dispatch.
                (slot / "task").read_text(encoding="utf-8") != fence
                or slots(self.root, d.name) != [slot]
                or (slot / "aborted").exists()
                or transport_cancelled()
                or (d / "release").exists()
                or time.time() >= deadline
            )
        except (OSError, ValueError):
            return True

    def _bootstrap_tunnel(
        self, slot: Path, spec: EnsureSpec, host: str, port: int, deadline: float
    ) -> None:
        endpoints = extract_loopback_endpoints(spec.access_plan)
        if not endpoints:
            return
        d = slot.parent
        cancelled = partial(self._bootstrap_cancelled, slot, spec.fence, deadline)
        for attempt in range(2):
            if cancelled():
                raise OSError("AutoDL tunnel cancelled")
            try:
                self._ensure_tunnel(d, host, port, endpoints, deadline=deadline, cancelled=cancelled)
                return
            except OSError:
                if attempt or time.time() + 5 >= deadline or cancelled():
                    raise
                time.sleep(2.0)

    def _bootstrap(
        self,
        slot: Path,
        spec: EnsureSpec,
        instance_uuid: str,
        host: str,
        port: int,
        create_by: float,
        stop_by: float,
    ) -> None:
        deadline = min(create_by, stop_by)
        cancelled = partial(self._bootstrap_cancelled, slot, spec.fence, deadline)
        step = "storage binding"
        try:
            if spec.bind_access is not None:
                if cancelled():
                    raise OSError("AutoDL binding cancelled")
                spec = replace(spec, access_plan=spec.bind_access(), bind_access=None)
            step = "reverse tunnel"
            self._bootstrap_tunnel(slot, spec, host, port, deadline)
            step = "bootstrap preflight"
            if cancelled():
                raise OSError("AutoDL bootstrap cancelled")
        except Exception as exc:  # noqa: BLE001 - callbacks and storage URLs can contain credentials
            (slot / "uncertain").touch()
            raise BootstrapFailed(f"AutoDL {step} failed ({type(exc).__name__})") from None

        try:
            # DetachedLease owns bounded SSH retries. Only reconcile a lost acknowledgement.
            self.start(slot, spec, stop_by, create_by=create_by, cancelled=cancelled)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            detail = redact(f"{type(exc).__name__}: {exc}")[:512]
            (slot / "uncertain").touch()
            if cancelled():
                raise BootstrapFailed("lease cancelled or expired during bootstrap") from exc
            try:
                state = self.state(slot, deadline=deadline, cancelled=cancelled)
            except (OSError, subprocess.SubprocessError):
                raise PendingVerify(instance_uuid, detail=detail) from exc
            if state not in ("running", "finished"):
                raise BootstrapFailed(detail) from exc
        with slot_lock(slot.parent):
            if (slot.parent / "release").exists():
                return
            if cancelled():
                (slot / "uncertain").touch()
                raise BootstrapFailed("lease cancelled or expired during bootstrap")
            mark(slot, instance_uuid)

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
            rows = self._find_instances_for_did(device_lease_id)
            if not any(str(r.get("status") or "").lower() == "running" for r in rows):
                return HealthResult(False, "UNREACHABLE", checked_at=time.time())
            shape = self.shapes.get(hardware)
            probe_hw, probe_gpus = hardware, None
            if hardware and hardware.lower() != "cpu":
                probe_hw = MODEL_BY_SPEC.get(shape[0].lower(), "gpu") if shape else "gpu"
                if shape:
                    probe_gpus = tuple(range(shape[1]))
            src = health.source(
                f"{self.remote.remote_root}/{device_lease_id}", probe_hw, probe_gpus, deep
            )
            out = self.execute(
                device_lease_id,
                src,
                retry=True,
                deadline=min(time.time() + 20, deadline or float("inf")),
            )
            return health.result(out, min_free_disk_gb)
        except Exception:  # noqa: BLE001 - unknown health
            return HealthResult(False, "UNREACHABLE", checked_at=time.time())

    def _pin_ready_for_inspection(self, owner: str) -> bool:
        # The initial power_on holds the device lock through rejection or
        # acknowledgement. Never publish its provisional UUID to inventory.
        d = lease(self.root, owner)
        if not (d / "1" / "starting").exists():
            return True
        try:
            with slot_lock(d, timeout=0):
                return self._owner() == owner
        except TimeoutError:
            return False

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        if self.pinned_instance_uuid:
            owner = self._owner()
            if not owner or device_lease_id not in (None, owner):
                return []
            if not self._pin_ready_for_inspection(owner):
                return []
            device_lease_id = owner
        known = slots(self.root, device_lease_id)
        remote_rows = [] if self.pinned_instance_uuid else self.list_instances()
        terminal_statuses = GONE_STATUSES | (
            STOPPED_STATUSES if self.release_mode == "stop" else frozenset()
        )
        named = self._bind_inventory(remote_rows, device_lease_id)
        balance = self.snapshot()
        rows: list[InspectResult] = []
        extra_dids = named - {s.parent.name for s in known}
        for did in sorted(extra_dids):
            proof = self._observe_instance(lease(self.root, did), inventory=remote_rows)
            if proof.state == "PRESENT" and proof.status not in terminal_statuses:
                rows.append(
                    InspectResult(
                        did,
                        proof.uid,
                        "running" if proof.status == "running" else "queued",
                        balance=balance,
                    )
                )
        for slot in known:
            result = self._inspect_slot(slot, remote_rows, balance, terminal_statuses)
            if result is not None:
                rows.append(result)
        return rows

    def _bind_inventory(self, remote_rows: list[Json], device_lease_id: str | None) -> set[str]:
        # Bind unambiguous names before startup filters, wallet or SSH probes.
        # Even a booting or already-gone VM may disappear before the next controller runs.
        named: set[str] = set()
        all_named: dict[str, list[str]] = {}
        incomplete = False
        for row in remote_rows:
            uid = row_uuid(row)
            if uid in self.ignore_instance_uuids:
                continue
            row_status = str(row.get("status") or "").lower()
            if not row_name(row).strip():
                if row_status not in GONE_STATUSES:
                    incomplete = True
            elif is_managed_row(row, device_lease_id):
                did_key = row_name(row)[5:]
                all_named.setdefault(did_key, []).append(uid)
                if row_status not in GONE_STATUSES:
                    named.add(did_key)
        for did, refs in all_named.items():
            if incomplete or len(refs) != 1:
                continue
            d = lease(self.root, did)
            marker = d / "1" / "instance_uuid"
            if marker.is_file() and marker.read_text(encoding="utf-8").strip() == refs[0]:
                continue
            with slot_lock(d):
                if self._recorded_uuid(d) in ("", refs[0]):
                    self._remember_uuid(d, refs[0])
        return named

    def _inspect_slot(
        self,
        slot: Path,
        remote_rows: list[Json],
        balance: float | None,
        terminal_statuses: frozenset[str],
    ) -> InspectResult | None:
        did = slot.parent.name
        powering_on = bool(self.pinned_instance_uuid) and self._provision_pending(slot, time.time())
        if (
            not (slot / "active").exists()
            and not (slot.parent / "release").exists()
            and (pending(slot, "starting") or (not (slot / "uncertain").exists() and pending(slot)))
        ):
            if powering_on or int(slot.name) > 1:
                return InspectResult(
                    did,
                    self._recorded_uuid(slot.parent) or did,
                    "unknown",
                    generation=int(slot.name),
                    balance=balance,
                )
            return None
        proof = self._observe_instance(slot.parent, inventory=remote_rows)
        if proof.state == "UNKNOWN" and not proof.uid:
            return None
        backend_ref = proof.uid or ("orch-" + did)
        remote_status = proof.status
        if powering_on and remote_status != "running":
            status = "unknown"
        elif (
            (slot.parent / "release").exists()
            and proof.state == "PRESENT"
            and remote_status not in terminal_statuses
        ):
            # A late acknowledgement can race an earlier absence proof.
            # Surface the handle even if no SSH bootstrap ever started.
            status = "lost"
        elif (
            proof.state == "ABSENT"
            or remote_status in GONE_STATUSES
            or remote_status in STOPPED_STATUSES
            or remote_status in STOPPING_STATUSES
        ):
            if not (slot / "active").exists():
                return None
            status = "lost"
        elif remote_status == "running":
            status = self._running_status(slot, backend_ref)
        else:
            status = "unknown"
        return InspectResult(
            did,
            backend_ref,
            status,
            balance=balance,
            generation=int(slot.name),
            agent_alive=(status == "running"),
        )

    def _running_status(self, slot: Path, backend_ref: str) -> str:
        self._maybe_heal_tunnel(slot.parent)
        if (
            not (slot / "active").exists()
            and (slot / "uncertain").exists()
            and int(slot.name) == 1
            and not (slot / "endpoint").is_file()
        ):
            return "lost"
        try:
            status = self.state(slot)
            if status in ("running", "finished") and not (slot / "active").exists():
                with slot_lock(slot.parent):
                    if not (slot.parent / "release").exists():
                        mark(slot, backend_ref)
            return status
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
            return "unknown"

    def _power_off(self, did: str, uid: str, status: str) -> None:
        self._client.power_off(uid)
        if self.pinned_instance_uuid and status == "running":
            # Only an acknowledged shutdown following a running observation
            # supersedes the boot intent. Release still verifies STOPPED.
            (lease(self.root, did) / "1" / "powering_on").unlink(missing_ok=True)

    def save_image(self, device_lease_id: str, image_name: str, backend_ref: str | None = None) -> str:
        """Safely power off the instance, save its system disk as a private image, and wait until finished."""
        return self._images.save_image(device_lease_id, image_name, backend_ref)

    def image_save_pending(self, did: str) -> bool:
        """An outstanding POST must be reconciled before the disk can be released."""
        return self._images.saving_image_active(lease(self.root, did))

    def resume_image_save(self, did: str, name: str, backend_ref: str | None = None) -> str:
        """Observe a previous controller's request without issuing another save."""
        return self._images.resume_image_save(did, name, backend_ref)

    def power_off_for_image(self, did: str, backend_ref: str | None = None) -> None:
        """Stop compute billing while preserving the instance and image-save intent."""
        self._images.power_off_for_image(did, backend_ref)

    def _cleanup_pinned(self, did: str, status: str) -> str | None:
        """Fence the remote generations before shutdown. SSH failures must not prolong billing."""
        if self.pinned_instance_uuid and status == "running":
            try:
                ssh, host = self.connection(did)
                remote = replace(self.remote, python=self.remote_python(did))
                cleanup_lease(self.runner, ssh, host, remote, did)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError):
                warning = "AutoDL pinned remote cleanup could not be confirmed"
                logging.getLogger(__name__).warning("%s for lease %s", warning, did)
                return warning
        return None

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        d = lease(self.root, device_lease_id)
        # Signal an in-flight bind before waiting for the same device lock.
        d.mkdir(parents=True, exist_ok=True)
        (d / "release").touch()
        with slot_lock(d):
            tunnel_warning = self._retire_tunnel(d)
            try:
                result = self._release(d, backend_ref, tunnel_pending=bool(tunnel_warning))
            except (
                OSError,
                subprocess.SubprocessError,
                OrchError,
                KeyError,
                TypeError,
                ValueError,
            ) as exc:
                result = ReleaseResult(False, warning=redact(f"AutoDL release error: {exc}")[:240])
            if tunnel_warning:
                warning = ". ".join(filter(None, (tunnel_warning, result.warning)))
                return replace(result, clean=False, warning=warning)
            return result

    def _absence_warning(self, did: str, observed_at: float, status: str = "") -> str | None:
        if self.pinned_instance_uuid:
            return "AutoDL pinned instance missing"
        # An acknowledged UUID can take time to appear in both list and
        # snapshot. Only an explicit terminal state proves early deletion.
        first = lease(self.root, did) / "1"
        if status not in GONE_STATUSES and self._provision_pending(first, observed_at):
            return "AutoDL creation still pending"
        return None

    def _release_one_instance(self, did: str, instance_uuid: str, status: str) -> str | None:
        """Stop, then optionally destroy, verifying each transition by UUID."""
        if status in GONE_STATUSES:
            return "AutoDL pinned instance disappeared" if self.pinned_instance_uuid else None
        if status not in PRESENT_STATUSES:
            return "unknown AutoDL instance status"
        if status in SAVING_STATUSES:
            return f"AutoDL instance {instance_uuid} still saving image"
        removing = status in ("releasing", "removing")
        if status not in STOPPED_STATUSES and not removing:
            if status not in STOPPING_STATUSES:
                observed_at = time.time()
                try:
                    self._power_off(did, instance_uuid, status)
                except OSError as exc:
                    if not self.pinned_instance_uuid and is_not_found_error(exc):
                        return self._absence_warning(did, observed_at)
                    raise
            stop_deadline = time.time() + 60.0
            while True:
                observed_at = time.time()
                proof = self._probe_uuid(instance_uuid, did)
                if proof.state == "ABSENT":
                    return self._absence_warning(did, observed_at, proof.status)
                if proof.state == "UNKNOWN":
                    return proof.warning
                if proof.status in STOPPED_STATUSES:
                    break
                if time.time() >= stop_deadline:
                    return f"AutoDL power_off not confirmed (status={proof.status})"
                time.sleep(2.0)

        if self.pinned_instance_uuid or self.release_mode == "stop":
            return "AutoDL stop not confirmed" if removing else None

        if not removing:
            save_wait_deadline = time.time() + min(self.save_image_timeout_s, 180.0)
            while True:
                observed_at = time.time()
                try:
                    self._client.release_instance(instance_uuid)
                    break
                except OSError as exc:
                    if is_not_found_error(exc):
                        return self._absence_warning(did, observed_at)
                    if is_saving_image_error(exc) and time.time() < save_wait_deadline:
                        time.sleep(3.0)
                        continue
                    raise
        rel_deadline = time.time() + 45.0
        while True:
            observed_at = time.time()
            proof = self._probe_uuid(instance_uuid, did)
            if proof.state == "ABSENT":
                return self._absence_warning(did, observed_at, proof.status)
            if proof.state == "UNKNOWN":
                return proof.warning
            if time.time() >= rel_deadline:
                return f"AutoDL release not confirmed (status={proof.status})"
            time.sleep(2.0)

    def _release(
        self, d: Path, backend_ref: str | None = None, *, tunnel_pending: bool = False
    ) -> ReleaseResult:
        did = d.name
        if self._images.saving_image_active(d):
            return ReleaseResult(False, warning="AutoDL image save in progress")
        (d / "saving_image.json").unlink(missing_ok=True)
        first = d / "1"
        rejected = first / "rejected"
        # A caller's reference can recover a lost ephemeral UUID. Pinned handoff
        # still needs independent on-disk evidence of the former owner's lease.
        recorded = self._recorded_uuid(d, None if self.pinned_instance_uuid else backend_ref)
        if not self.pinned_instance_uuid and recorded:
            # A recovered database handle must survive even an absent snapshot.
            # Otherwise a future namesake could be adopted after release.
            self._remember_uuid(d, recorded)
        if backend_ref or recorded:
            rejected.unlink(missing_ok=True)
            if not self.pinned_instance_uuid:
                (d / "released").unlink(missing_ok=True)
        if self.pinned_instance_uuid and self._owner() != did:
            # A rejected contender (or a retry after handoff) cannot stop the owner's instance.
            if not backend_ref and not recorded:
                (d / "released").touch()
                return ReleaseResult(True, never_created=True)
            if (
                recorded == self.pinned_instance_uuid
                and backend_ref in (None, recorded)
                and (d / "released").exists()
            ):
                return ReleaseResult(True)
            return ReleaseResult(False, warning="AutoDL pinned lease owner mismatch")

        if self.pinned_instance_uuid and self._unadopted_pin(first, recorded):
            if recorded or backend_ref not in (None, self.pinned_instance_uuid):
                return ReleaseResult(False, warning="AutoDL external boot UUID conflict")
            first.mkdir(exist_ok=True)
            self._reject_pinned_locked(first)
            (d / "released").touch()
            return ReleaseResult(True, never_created=True)

        # Compare the latest intent with the start of the probe. A slow reply
        # can carry a stale observation across the end of the visibility window.
        observed_at = time.time()
        inventory = [] if self.pinned_instance_uuid else self.list_instances()
        if any(
            is_managed_row(r, did) and row_uuid(r) not in self.ignore_instance_uuids for r in inventory
        ):
            rejected.unlink(missing_ok=True)
            (d / "released").unlink(missing_ok=True)
        proof = self._observe_instance(d, backend_ref, inventory=inventory)
        # Persist unambiguous discovered UUIDs even if status is still UNKNOWN,
        # so a later namesake cannot substitute if this instance disappears.
        if proof.uid and not recorded:
            self._remember_uuid(d, proof.uid)
        if proof.state == "UNKNOWN":
            return ReleaseResult(False, warning=proof.warning)
        if proof.state == "ABSENT":
            if warning := self._absence_warning(did, observed_at, proof.status):
                return ReleaseResult(False, warning=warning)
            never_created = not (proof.uid or backend_ref or any(d.glob("*/active")))
            (first / "pending").unlink(missing_ok=True)
            (d / "released").touch()
            return ReleaseResult(True, balance=self.snapshot(), never_created=never_created)

        (d / "released").unlink(missing_ok=True)
        # A stale shutdown snapshot does not cancel a power_on. During its
        # visibility window require a fresh running -> power_off -> stopped proof.
        if (
            self.pinned_instance_uuid
            and proof.status != "running"
            and self._provision_pending(first, observed_at)
        ):
            return ReleaseResult(False, warning="AutoDL power_on still pending")
        warning = self._cleanup_pinned(did, proof.status)
        failure = self._release_one_instance(did, proof.uid, proof.status)
        if failure or tunnel_pending:
            return ReleaseResult(False, warning=failure or warning)
        for marker in d.glob("*/pending"):
            marker.unlink(missing_ok=True)
        (d / "released").touch()
        if self.pinned_instance_uuid:
            (first / "powering_on").unlink(missing_ok=True)
            with slot_lock(self.root):
                if self._owner() == did:
                    (self.root / "owner").unlink()
        return ReleaseResult(True, balance=self.snapshot(), warning=warning)
