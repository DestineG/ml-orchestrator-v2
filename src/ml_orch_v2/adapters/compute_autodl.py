"""AutoDL Container Instance Pro adapter with SSH reverse-tunnel storage support."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..agent.node_agent import redact, request
from ..types import (
    BalanceBelowFloor,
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
)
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
    write_marker,
)

# Default Pro GPU specs: model -> (gpu_spec_uuid, gpu_count, ram_gb, disk_gb, cny_per_hour).
SHAPES: dict[str, tuple[str, int, float, float, float]] = {
    "3090-48G": ("v-48g-350w", 1, 60.0, 50.0, 1.50),
    "4080S-32G": ("v-32g-p", 1, 60.0, 50.0, 2.00),
    "4090D": ("4090D", 1, 60.0, 50.0, 2.20),
    "4090-48G": ("v-48g", 1, 60.0, 50.0, 2.80),
    "5090-32G": ("5090-p", 1, 90.0, 50.0, 3.60),
    "Pro6000": ("pro6000-p", 1, 120.0, 50.0, 4.50),
    "H800": ("h800", 1, 180.0, 50.0, 8.00),
}

DEFAULT_API_BASE = "https://api.autodl.com"
DEFAULT_IMAGE_UUID = "base-image-l2t43iu6uk"
STOPPED_STATUSES = frozenset({"shutdown", "stopped"})
GONE_STATUSES = frozenset({"released", "deleted"})
BOOTING_STATUSES = frozenset({"creating", "created", "starting", "booting"})
STOPPING_STATUSES = frozenset({"shutting_down", "stopping"})


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        SYNCHRONIZE = 0x00100000
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return False
        kernel32 = windll.kernel32
        handle = kernel32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong(0)
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_pid(pid: int) -> None:
    if pid <= 0 or not _pid_alive(pid):
        return
    if os.name == "nt":
        import ctypes

        PROCESS_TERMINATE = 0x0001
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return
        kernel32 = windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_TERMINATE, False, pid)
        if handle:
            try:
                kernel32.TerminateProcess(handle, 1)
            finally:
                kernel32.CloseHandle(handle)
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and _pid_alive(pid):
        time.sleep(0.05)
    if _pid_alive(pid):
        try:
            os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        except OSError:
            pass


def _extract_loopback_ports(access_plan: Json) -> tuple[int, ...]:
    ports: set[int] = set()
    for store in access_plan.get("stores", ()):
        if not isinstance(store, dict) or store.get("driver") != "http":
            continue
        urls: list[str] = []
        if isinstance(ns := store.get("namespace"), str) and ns:
            urls.append(ns)
        for item in store.get("reads", ()):
            if isinstance(item, dict) and isinstance(uri := item.get("uri"), str):
                urls.append(uri)
        for raw_url in urls:
            u = urlsplit(raw_url)
            if u.hostname in ("127.0.0.1", "localhost") and u.port is not None:
                ports.add(u.port)
    return tuple(sorted(ports))


def _parse_ssh_endpoint(data: Json) -> tuple[str, int] | None:
    host = data.get("proxy_host") or data.get("ssh_host")
    port = data.get("ssh_port")
    if isinstance(host, str) and host and isinstance(port, int) and port > 0:
        return host, port
    ssh_cmd = data.get("ssh_command")
    if isinstance(ssh_cmd, str):
        m_port = re.search(r"-p\s+(\d+)", ssh_cmd)
        m_host = re.search(r"root@([A-Za-z0-9._-]+)", ssh_cmd)
        if m_port and m_host:
            return m_host.group(1), int(m_port.group(1))
    return None


def _normalize_shapes(
    shapes: dict[str, tuple[Any, ...]] | None,
) -> dict[str, tuple[str, int, float, float, float]]:
    raw = SHAPES if shapes is None else shapes
    out: dict[str, tuple[str, int, float, float, float]] = {}
    for model, entry in raw.items():
        if len(entry) != 5:
            raise ValueError(
                f"AutoDL shape '{model}' must be [gpu_spec_uuid, gpu_count, ram_gb, disk_gb, cny_per_hour]"
            )
        spec_uuid, gpu_count, ram_gb, disk_gb, rate = entry
        if (
            not isinstance(spec_uuid, str)
            or not spec_uuid
            or type(gpu_count) is not int
            or not 1 <= gpu_count <= 8
            or float(ram_gb) <= 0
            or float(disk_gb) <= 0
            or float(rate) < 0
        ):
            raise ValueError(f"invalid AutoDL shape for '{model}'")
        out[model] = (spec_uuid, gpu_count, float(ram_gb), float(disk_gb), float(rate))
    return out


class AutoDLAdapter(DetachedLease):
    """Manage AutoDL Container Instance Pro leases over OpenAPI + SSH."""

    lazy_storage_bind: bool = True
    pending_verify_timeout_s: float = 180.0

    def __init__(
        self,
        *,
        root: Path = Path(".ml-orch-v2/slots/autodl"),
        runner: Runner = run,
        token_file: str | None = None,
        token_env: str = "AUTODL_TOKEN",
        image_uuid: str = DEFAULT_IMAGE_UUID,
        cuda_v_from: int = 118,
        expand_system_disk_by_gb: int = 0,
        data_center_list: tuple[str, ...] | list[str] = (),
        shapes: dict[str, tuple[Any, ...]] | None = None,
        release_mode: str = "release",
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
        python: str = RemoteConfig.python,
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
    ):
        if release_mode not in ("release", "stop"):
            raise ValueError("release_mode must be 'release' or 'stop'")
        if proxy not in ("direct", "auto"):
            raise ValueError("proxy must be 'direct' or 'auto'")
        if not image_uuid or not 0 <= expand_system_disk_by_gb <= 500 or cuda_v_from <= 0:
            raise ValueError("invalid AutoDL image_uuid, cuda_v_from, or expand_system_disk_by_gb")
        if ready_timeout_s <= 0 or save_image_timeout_s <= 0:
            raise ValueError("invalid AutoDL timeouts")
        self.root = root
        self.runner = runner
        self.token_file = token_file
        self.token_env = token_env
        self.image_uuid = image_uuid
        self.cuda_v_from = int(cuda_v_from)
        self.expand_system_disk_by_gb = int(expand_system_disk_by_gb)
        self.data_center_list = tuple(data_center_list)
        self.shapes = _normalize_shapes(shapes)
        self.release_mode = release_mode
        self.proxy = proxy
        self.api_base = api_base.rstrip("/")
        self.ssh_identity = ssh_identity
        self.ssh_args = tuple(ssh_args)
        self.provider_id = provider_id
        self.reusable = reusable
        self.billing_account_id = billing_account_id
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
        self.ready_timeout_s = ready_timeout_s
        self.save_image_timeout_s = save_image_timeout_s
        self.create_timeout_s = ready_timeout_s + startup_timeout_s
        self.usage_cache_ttl_s = max(0.0, float(usage_cache_ttl_s))
        self._api_client = api_client
        self._tunnel_launcher = tunnel_launcher
        self._balance_cache: tuple[float | None, float] | None = None

    def _token(self) -> str:
        if self.token_file:
            p = Path(self.token_file).expanduser()
            if not p.is_file():
                raise ProviderAuthError(f"AutoDL token file not found: {p}")
            tok = p.read_text(encoding="utf-8").strip()
            if tok:
                return tok
            raise ProviderAuthError("AutoDL token file is empty")
        tok = os.environ.get(self.token_env, "").strip()
        if not tok:
            raise ProviderAuthError(f"AutoDL token missing (set token_file or env {self.token_env})")
        return tok

    def _api(
        self,
        method: str,
        path: str,
        body: Json | None = None,
        *,
        timeout: float | None = None,
    ) -> Json:
        eff_timeout = timeout if timeout is not None else min(self.control_timeout_s, 30.0)
        if self._api_client is not None:
            payload = self._api_client(method, path, body, eff_timeout)
        else:
            token = self._token()
            url = self.api_base + path
            encoded = json.dumps(body).encode("utf-8") if body is not None else b""
            headers = {
                "Authorization": token,
                "Content-Type": "application/json",
            }
            try:
                with request(
                    method,
                    url,
                    "",
                    eff_timeout,
                    encoded if encoded else None,
                    headers,
                    proxy_mode=self.proxy,
                ) as resp:
                    raw = resp.read()
                payload = json.loads(raw.decode("utf-8")) if raw else {}
            except OSError as exc:
                if getattr(exc, "errno", None) in (401, 403):
                    raise ProviderAuthError("AutoDL API authentication rejected") from exc
                raise
        if not isinstance(payload, dict):
            raise OSError("unexpected AutoDL API response")
        code = str(payload.get("code") or "")
        if code != "Success":
            msg = str(payload.get("msg") or "")
            self._raise_api_error(code, msg)
        return payload

    @staticmethod
    def _raise_api_error(code: str, msg: str) -> None:
        combined = f"{code}: {msg}" if msg else code
        low = combined.lower()
        if code in ("AuthorizeFailed", "Unauthorized", "InvalidToken") or any(
            k in low for k in ("unauthorized", "invalid token", "实名认证", "token无效", "认证失败")
        ):
            raise ProviderAuthError(redact(combined)[:240])
        if code == "InsufficientBalance" or any(
            k in low for k in ("insufficient balance", "余额不足", "欠费")
        ):
            raise BalanceBelowFloor(redact(combined)[:240])
        if any(
            k in low
            for k in (
                "库存不足",
                "资源不足",
                "无可用",
                "售罄",
                "机器不足",
                "out of stock",
                "sold out",
                "no available",
                "insufficient gpu",
                "capacity",
            )
        ):
            raise CapacityBusy(redact(combined)[:240], subcode="POOL_EMPTY")
        if code == "InvalidParameter":
            raise OrchError(redact(combined)[:240])
        raise OSError(redact(combined)[:240])

    def balance(self) -> float | None:
        data = self._api("POST", "/api/v1/dev/wallet/balance", {}).get("data")
        if not isinstance(data, dict):
            return None
        assets = data.get("assets")
        if isinstance(assets, (int, float)):
            return round(float(assets) / 1000.0, 4)
        return None

    def snapshot(self) -> float | None:
        now_m = time.monotonic()
        try:
            bal = self.balance()
        except (OSError, ValueError, OrchError):
            return self._balance_cache[0] if self._balance_cache is not None else None
        self._balance_cache = (bal, now_m)
        return bal

    def _cached_snapshot(self) -> float | None:
        now_m = time.monotonic()
        if (
            self.usage_cache_ttl_s > 0
            and self._balance_cache is not None
            and now_m - self._balance_cache[1] < self.usage_cache_ttl_s
        ):
            return self._balance_cache[0]
        return self.snapshot()

    def offers(self, needs: HardwareNeeds) -> list[Offer]:
        if not self.shapes:
            return []
        bal = self._cached_snapshot()
        return [
            Offer(
                self.provider_id,
                model,
                ram,
                disk,
                "CNY",
                rate,
                bal,
                "ephemeral",
                self.reusable,
                billing_account_id=self.billing_account_id,
            )
            for model, (_, _, ram, disk, rate) in self.shapes.items()
        ]

    def list_instances(self) -> list[Json]:
        items: list[Json] = []
        page = 1
        while page <= 50:
            res = self._api(
                "POST",
                "/api/v1/dev/instance/pro/list",
                {"page_index": page, "page_size": 50},
            )
            data = res.get("data") or {}
            rows = data.get("list") or []
            if isinstance(rows, list):
                items.extend(r for r in rows if isinstance(r, dict))
            max_page = int(data.get("max_page") or 1)
            if page >= max_page or not rows:
                break
            page += 1
        return items

    def list_private_images(self) -> list[Json]:
        items: list[Json] = []
        page = 1
        while page <= 50:
            res = self._api(
                "POST",
                "/api/v1/dev/image/private/list",
                {"page_index": page, "page_size": 50},
            )
            data = res.get("data") or {}
            rows = data.get("list") or []
            if isinstance(rows, list):
                items.extend(r for r in rows if isinstance(r, dict))
            max_page = int(data.get("max_page") or 1)
            if page >= max_page or not rows:
                break
            page += 1
        return items

    def _instance_snapshot(self, instance_uuid: str) -> Json:
        res = self._api(
            "GET",
            "/api/v1/dev/instance/pro/snapshot",
            {"instance_uuid": instance_uuid},
        )
        data = res.get("data")
        return data if isinstance(data, dict) else {}

    def _find_instance_for_did(self, did: str) -> Json | None:
        target_name = "orch-" + did
        d = lease(self.root, did)
        known_uuids = {
            p.read_text(encoding="utf-8").strip() for p in d.glob("*/instance_uuid") if p.is_file()
        } - {""}
        for row in self.list_instances():
            uid = str(row.get("instance_uuid") or "")
            name = str(row.get("name") or row.get("instance_name") or "")
            if (uid and uid in known_uuids) or name == target_name:
                return row
        return None

    def _ssh_base_args(self, host: str, port: int) -> list[str]:
        args = [
            *self.remote.ssh(*self.ssh_args),
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-p",
            str(port),
        ]
        if self.ssh_identity:
            args.extend(["-i", str(Path(self.ssh_identity).expanduser())])
        return args

    def connection(self, did: str) -> tuple[list[str], str]:
        d = lease(self.root, did)
        endpoints = sorted(d.glob("*/endpoint"), key=lambda p: int(p.parent.name))
        if not endpoints:
            raise OSError(f"AutoDL endpoint missing for {did}")
        info = json.loads(endpoints[-1].read_text(encoding="utf-8"))
        host = str(info["host"])
        port = int(info["port"])
        return self._ssh_base_args(host, port), "root@" + host

    def _ensure_tunnel(self, d: Path, host: str, port: int, tunnel_ports: tuple[int, ...]) -> None:
        if not tunnel_ports:
            return
        meta_path = d / "tunnel_ports.json"
        pid_path = d / "tunnel.pid"
        write_marker(
            meta_path,
            json.dumps({"host": host, "port": port, "ports": list(tunnel_ports)}),
        )
        if pid_path.is_file():
            try:
                old_pid = int(pid_path.read_text(encoding="utf-8").strip())
                if _pid_alive(old_pid):
                    return
            except ValueError:
                pass
        cmd = [
            *self._ssh_base_args(host, port),
            "-N",
            "-o",
            "ExitOnForwardFailure=yes",
            *self.remote.keepalive(),
        ]
        for lp in tunnel_ports:
            cmd.extend(["-R", f"127.0.0.1:{lp}:127.0.0.1:{lp}"])
        cmd.append("root@" + host)
        if self._tunnel_launcher is not None:
            proc = self._tunnel_launcher(cmd)
        else:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        time.sleep(0.3)
        if proc.poll() is not None:
            raise OSError(f"AutoDL SSH reverse tunnel exited immediately (rc={proc.returncode})")
        write_marker(pid_path, str(proc.pid))

    def _stop_tunnel(self, d: Path) -> None:
        pid_path = d / "tunnel.pid"
        if pid_path.is_file():
            try:
                pid = int(pid_path.read_text(encoding="utf-8").strip())
                _terminate_pid(pid)
            except ValueError:
                pass
            pid_path.unlink(missing_ok=True)
        (d / "tunnel_ports.json").unlink(missing_ok=True)

    def _maybe_heal_tunnel(self, d: Path) -> None:
        meta_path = d / "tunnel_ports.json"
        if not meta_path.is_file():
            return
        with suppress(Exception):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            ports = tuple(int(p) for p in meta.get("ports", ()))
            host = str(meta["host"])
            port = int(meta["port"])
            if ports:
                self._ensure_tunnel(d, host, port, ports)

    def _wait_ready(self, instance_uuid: str, deadline: float) -> tuple[str, int, Json]:
        while True:
            snap = self._instance_snapshot(instance_uuid)
            status = str(snap.get("status") or "").lower()
            if status == "running":
                ep = _parse_ssh_endpoint(snap)
                if ep is not None:
                    return ep[0], ep[1], snap
            elif status in GONE_STATUSES or status in ("error", "failed", "create_failed"):
                raise CapacityUnavailable(f"AutoDL instance entered terminal status: {status}")
            if time.time() >= deadline:
                raise PendingVerify(
                    instance_uuid, detail=f"AutoDL instance not ready before deadline (status={status})"
                )
            time.sleep(min(3.0, max(0.2, deadline - time.time())))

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
        d = lease(self.root, did)
        slot, new = claim(
            self.root,
            did,
            spec,
            create_by,
            stop_by,
            visibility_until=min(stop_by, time.time() + self.ready_timeout_s),
        )
        instance_uuid = ""
        host = ""
        port = 0
        if new and reuse_device:
            previous = slot.parent / str(gen - 1)
            prev_ep = previous / "endpoint"
            try:
                if not ((previous / "active").exists() or (previous / "aborted").exists()):
                    raise CapacityUnavailable("AutoDL previous generation not active")
                if not prev_ep.is_file():
                    raise CapacityUnavailable("AutoDL endpoint missing for reuse")
                ep_data = json.loads(prev_ep.read_text(encoding="utf-8"))
                instance_uuid = str(ep_data["instance_uuid"])
                host = str(ep_data["host"])
                port = int(ep_data["port"])
                snap = self._instance_snapshot(instance_uuid)
                if str(snap.get("status") or "").lower() != "running":
                    raise CapacityUnavailable("AutoDL instance not running")
                write_marker(slot / "instance_uuid", instance_uuid)
                write_marker(slot / "endpoint", json.dumps(ep_data))
                if (
                    not (previous / "aborted").exists()
                    and self.state(previous, deadline=min(create_by, stop_by)) != "finished"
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
        elif new:
            model = spec.offer.hardware
            if model not in self.shapes:
                (slot / "pending").unlink(missing_ok=True)
                raise CapacityUnavailable(f"unknown AutoDL hardware: {model}")
            gpu_spec_uuid, gpu_count, _, _, _ = self.shapes[model]
            image_uuid = spec.task.image_uuid or self.image_uuid
            body: Json = {
                "gpu_spec_uuid": gpu_spec_uuid,
                "req_gpu_amount": gpu_count,
                "image_uuid": image_uuid,
                "cuda_v_from": self.cuda_v_from,
                "expand_system_disk_by_gb": self.expand_system_disk_by_gb,
                "instance_name": "orch-" + did,
            }
            if self.data_center_list:
                body["data_center_list"] = list(self.data_center_list)
            try:
                res = self._api("POST", "/api/v1/dev/instance/pro/create", body)
                data = res.get("data")
                if isinstance(data, str) and data:
                    instance_uuid = data
                elif isinstance(data, dict) and data.get("instance_uuid"):
                    instance_uuid = str(data["instance_uuid"])
                else:
                    raise OSError("AutoDL create did not return instance_uuid")
                write_marker(slot / "instance_uuid", instance_uuid)
            except (CapacityBusy, BalanceBelowFloor, ProviderAuthError):
                (slot / "rejected").touch()
                (slot / "pending").unlink(missing_ok=True)
                raise
            except (OSError, subprocess.SubprocessError) as exc:
                (slot / "uncertain").touch()
                raise PendingVerify(
                    "orch-" + did, detail=redact(f"{type(exc).__name__}: {exc}")[:512]
                ) from exc
            ready_deadline = min(create_by, stop_by, time.time() + self.ready_timeout_s)
            try:
                host, port, _ = self._wait_ready(instance_uuid, ready_deadline)
                write_marker(
                    slot / "endpoint",
                    json.dumps({"host": host, "port": port, "instance_uuid": instance_uuid}),
                )
            except PendingVerify:
                (slot / "uncertain").touch()
                raise
            except (OSError, CapacityUnavailable) as exc:
                (slot / "uncertain").touch()
                self.release(did, instance_uuid)
                raise PendingVerify(
                    instance_uuid, detail=redact(f"{type(exc).__name__}: {exc}")[:512]
                ) from exc
        if new:
            if (
                spec.bind_access is not None
                and not (slot.parent / "release").exists()
                and time.time() < stop_by
            ):
                try:
                    spec = replace(spec, access_plan=spec.bind_access(), bind_access=None)
                except Exception as exc:
                    (slot / "uncertain").touch()
                    if gen == 1:
                        self.release(did, instance_uuid)
                    raise PendingVerify(
                        instance_uuid or did,
                        detail=redact(f"lazy bind failed: {type(exc).__name__}: {exc}")[:512],
                    ) from exc
            tunnel_ports = _extract_loopback_ports(spec.access_plan)
            if tunnel_ports:
                try:
                    self._ensure_tunnel(d, host, port, tunnel_ports)
                except OSError as exc:
                    (slot / "uncertain").touch()
                    if gen == 1:
                        self.release(did, instance_uuid)
                    raise PendingVerify(
                        instance_uuid or did,
                        detail=redact(f"SSH reverse tunnel failed: {exc}")[:512],
                    ) from exc
            failure: Exception | None = None
            if not (slot.parent / "release").exists() and time.time() < stop_by:
                # Allow 1 short retry for SSHD warm-up right after instance reports running.
                for attempt in range(2):
                    try:
                        self.start(slot, spec, stop_by, create_by=create_by)
                        failure = None
                        break
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                        failure = exc
                        if attempt == 0 and time.time() + 5 < min(create_by, stop_by):
                            time.sleep(3.0)
                        else:
                            break
            with slot_lock(slot.parent):
                mark(slot, instance_uuid)
                late = (slot.parent / "release").exists() or time.time() >= stop_by
            if late:
                (slot / "uncertain").touch()
                if gen == 1:
                    self.release(did, instance_uuid)
                raise PendingVerify(instance_uuid)
            if failure is not None:
                detail = redact(f"{type(failure).__name__}: {failure}")[:512]
                try:
                    st = self.state(slot)
                except (OSError, subprocess.SubprocessError):
                    raise PendingVerify(instance_uuid, detail=detail) from failure
                if st not in ("running", "finished"):
                    if gen == 1:
                        self.release(did, instance_uuid)
                    raise PendingVerify(instance_uuid, detail=detail) from failure
        else:
            ep_file = slot / "endpoint"
            if ep_file.is_file():
                instance_uuid = str(json.loads(ep_file.read_text(encoding="utf-8"))["instance_uuid"])
        return EnsureResult(instance_uuid or ("orch-" + did), spec.offer)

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
            row = self._find_instance_for_did(device_lease_id)
            if not row or str(row.get("status") or "").lower() != "running":
                return HealthResult(False, "UNREACHABLE", checked_at=time.time())
            return super().health_check(
                device_lease_id,
                hardware=hardware,
                min_free_disk_gb=min_free_disk_gb,
                deep=deep,
                deadline=deadline,
            )
        except Exception:  # noqa: BLE001 - unknown health
            return HealthResult(False, "UNREACHABLE", checked_at=time.time())

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        known = slots(self.root, device_lease_id)
        remote_rows = self.list_instances()
        by_did: dict[str, Json] = {}
        by_uuid: dict[str, Json] = {}
        for row in remote_rows:
            uid = str(row.get("instance_uuid") or "")
            name = str(row.get("name") or row.get("instance_name") or "")
            if uid:
                by_uuid[uid] = row
            if re.fullmatch(r"orch-[\w-]+", name):
                by_did[name[5:]] = row
        balance = self.snapshot()
        rows: list[InspectResult] = []
        known_dids = {s.parent.name for s in known}
        if device_lease_id is None:
            for did, r in by_did.items():
                if did not in known_dids:
                    st = str(r.get("status") or "").lower()
                    if st not in GONE_STATUSES:
                        rows.append(
                            InspectResult(
                                did,
                                str(r.get("instance_uuid") or ("orch-" + did)),
                                "running" if st == "running" else "queued",
                                balance=balance,
                            )
                        )
        for slot in known:
            did = slot.parent.name
            uid_file = slot / "instance_uuid"
            uid = uid_file.read_text(encoding="utf-8").strip() if uid_file.is_file() else ""
            remote = by_uuid.get(uid) if uid else None
            if remote is None:
                remote = by_did.get(did)
            backend_ref = (
                str(remote.get("instance_uuid"))
                if remote and remote.get("instance_uuid")
                else uid or ("orch-" + did)
            )
            remote_status = str(remote.get("status") or "").lower() if remote else ""
            if (
                remote is None
                or remote_status in GONE_STATUSES
                or remote_status in STOPPED_STATUSES
                or remote_status in STOPPING_STATUSES
            ):
                if not (slot / "active").exists():
                    continue
                status = "lost"
            elif remote_status in BOOTING_STATUSES:
                if (
                    not (slot / "active").exists()
                    and not (slot / "uncertain").exists()
                    and pending(slot)
                    and int(slot.name) == 1
                ):
                    continue
                status = "unknown"
            elif remote_status == "running":
                self._maybe_heal_tunnel(slot.parent)
                if (
                    not (slot / "active").exists()
                    and not (slot / "uncertain").exists()
                    and pending(slot)
                ):
                    if int(slot.name) == 1:
                        continue
                    status = "unknown"
                else:
                    try:
                        status = self.state(slot)
                        if status in ("running", "finished") and not (slot / "active").exists():
                            with slot_lock(slot.parent):
                                mark(slot, backend_ref)
                    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
                        status = "unknown"
            else:
                status = "unknown"
            rows.append(
                InspectResult(
                    did,
                    backend_ref,
                    status,
                    balance=balance,
                    generation=int(slot.name),
                    agent_alive=(status == "running"),
                )
            )
        return rows

    def save_image(self, device_lease_id: str, image_name: str) -> str:
        """Safely power off the instance, save its system disk as a private image, and wait until finished."""
        if not image_name.strip():
            raise OrchError("image_name must be non-empty")
        row = self._find_instance_for_did(device_lease_id)
        if not row or not row.get("instance_uuid"):
            raise OrchError(f"AutoDL instance not found for {device_lease_id}")
        instance_uuid = str(row["instance_uuid"])
        status = str(row.get("status") or "").lower()
        # Step 1: Ensure powered off before saving image.
        if status not in STOPPED_STATUSES:
            self._api("POST", "/api/v1/dev/instance/pro/power_off", {"instance_uuid": instance_uuid})
            stop_deadline = time.time() + 120.0
            while True:
                snap = self._instance_snapshot(instance_uuid)
                status = str(snap.get("status") or "").lower()
                if status in STOPPED_STATUSES:
                    break
                if status in GONE_STATUSES:
                    raise OrchError(f"AutoDL instance already gone before save_image: {instance_uuid}")
                if time.time() >= stop_deadline:
                    raise TimeoutError(f"AutoDL instance did not power off before save_image: {status}")
                time.sleep(2.0)
        # Step 2: Request image save.
        res = self._api(
            "POST",
            "/api/v1/dev/instance/pro/image/save",
            {"instance_uuid": instance_uuid, "image_name": image_name.strip()},
        )
        data = res.get("data")
        image_uuid = str(data.get("image_uuid") or "") if isinstance(data, dict) else ""
        if not image_uuid:
            raise OSError("AutoDL image/save did not return image_uuid")
        # Step 3: Poll private images list until finished.
        save_deadline = time.time() + self.save_image_timeout_s
        while True:
            for img in self.list_private_images():
                if str(img.get("image_uuid") or "") == image_uuid:
                    img_status = str(img.get("status") or "").lower()
                    if img_status == "finished":
                        return image_uuid
                    if img_status in ("failed", "error"):
                        raise OrchError(f"AutoDL save_image failed for {image_uuid}: {img_status}")
            if time.time() >= save_deadline:
                raise TimeoutError(f"AutoDL save_image timed out waiting for {image_uuid}")
            time.sleep(3.0)

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        did = device_lease_id
        d = lease(self.root, did)
        with slot_lock(d):
            try:
                return self._release(d, backend_ref)
            except (OSError, subprocess.SubprocessError, OrchError) as exc:
                return ReleaseResult(False, warning=redact(f"AutoDL release error: {exc}")[:240])

    def _release(self, d: Path, backend_ref: str | None = None) -> ReleaseResult:
        did = d.name
        (d / "release").touch()
        self._stop_tunnel(d)
        known = slots(self.root, did)
        if (
            (d / "1" / "rejected").exists()
            and not any((s / "instance_uuid").is_file() for s in known)
            and not any((s / "uncertain").exists() for s in known)
            and not any(pending(s) for s in known)
        ):
            (d / "released").touch()
            return ReleaseResult(True, balance=self._cached_snapshot(), never_created=True)

        row = self._find_instance_for_did(did)
        instance_uuid = ""
        if row and row.get("instance_uuid"):
            instance_uuid = str(row["instance_uuid"])
        elif backend_ref and backend_ref.startswith("pro-"):
            instance_uuid = backend_ref
        else:
            for s in known:
                uf = s / "instance_uuid"
                if uf.is_file():
                    instance_uuid = uf.read_text(encoding="utf-8").strip()
                    if instance_uuid:
                        break

        if not instance_uuid or row is None:
            if any(pending(s) for s in known) and not (d / "1" / "rejected").exists():
                return ReleaseResult(
                    False, balance=self.snapshot(), warning="AutoDL creation still pending"
                )
            (d / "released").touch()
            rejected = (d / "1" / "rejected").exists()
            return ReleaseResult(True, balance=self.snapshot(), never_created=rejected)

        status = str(row.get("status") or "").lower()
        if status in GONE_STATUSES:
            (d / "released").touch()
            return ReleaseResult(True, balance=self.snapshot())

        # Stage 1: Power off if not already stopped.
        if status not in STOPPED_STATUSES:
            self._api("POST", "/api/v1/dev/instance/pro/power_off", {"instance_uuid": instance_uuid})
            stop_deadline = time.time() + 60.0
            while True:
                snap = self._instance_snapshot(instance_uuid)
                status = str(snap.get("status") or "").lower()
                if status in STOPPED_STATUSES or status in GONE_STATUSES:
                    break
                if time.time() >= stop_deadline:
                    return ReleaseResult(
                        False,
                        balance=self.snapshot(),
                        warning=f"AutoDL power_off not confirmed (status={status})",
                    )
                time.sleep(2.0)

        if self.release_mode == "stop" or status in GONE_STATUSES:
            for s in known:
                (s / "pending").unlink(missing_ok=True)
            (d / "released").touch()
            return ReleaseResult(True, balance=self.snapshot())

        # Stage 2: Release (destroy) instance and verify disappearance.
        self._api("POST", "/api/v1/dev/instance/pro/release", {"instance_uuid": instance_uuid})
        after = self._find_instance_for_did(did)
        if after is not None and str(after.get("status") or "").lower() not in GONE_STATUSES:
            return ReleaseResult(
                False,
                balance=self.snapshot(),
                warning=f"AutoDL release not confirmed (status={after.get('status')})",
            )
        for s in known:
            (s / "pending").unlink(missing_ok=True)
        (d / "released").touch()
        return ReleaseResult(True, balance=self.snapshot())
