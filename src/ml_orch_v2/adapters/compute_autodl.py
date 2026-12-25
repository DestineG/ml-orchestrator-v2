"""AutoDL Container Instance Pro adapter with SSH reverse-tunnel storage support."""

from __future__ import annotations

import ctypes
import http.client
import json
import math
import os
import re
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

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
from . import health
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
SAVING_STATUSES = frozenset({"saving", "saving_image", "creating_image", "image_saving"})
IMAGE_IN_PROGRESS = frozenset({"saving", "creating", "building", "pending"})
IMAGE_DONE = frozenset({"finished", "created", "active", "available", "normal", "success", ""})
HOST_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,253}[A-Za-z0-9])?$")


def _scrub(text: str, token: str | None = None) -> str:
    if token:
        text = text.replace(token, "[REDACTED]")
    return redact(text)


def _win_kernel32() -> Any:
    windll_cls = getattr(ctypes, "WinDLL", None)
    if os.name != "nt" or windll_cls is None:
        return None
    k32 = windll_cls("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    k32.GetExitCodeProcess.restype = ctypes.c_int
    k32.GetProcessTimes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    k32.GetProcessTimes.restype = ctypes.c_int
    k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.TerminateProcess.restype = ctypes.c_int
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int
    return k32


def _reap_child(pid: int) -> None:
    waitpid = getattr(os, "waitpid", None)
    wnohang = getattr(os, "WNOHANG", None)
    if callable(waitpid) and wnohang is not None:
        with suppress(ChildProcessError, OSError):
            waitpid(pid, wnohang)


def _process_birth(pid: int) -> int | None:
    """Return OS process creation timestamp for PID-reuse verification, or None if not alive."""
    if pid <= 1:
        return None
    if os.name == "nt":
        k32 = _win_kernel32()
        if k32 is None:
            return None
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid)
        if not handle:
            return None
        try:
            code = ctypes.c_uint32(0)
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259:
                return None
            c_t, e_t, k_t, u_t = (
                ctypes.c_uint64(0),
                ctypes.c_uint64(0),
                ctypes.c_uint64(0),
                ctypes.c_uint64(0),
            )
            if not k32.GetProcessTimes(
                handle, ctypes.byref(c_t), ctypes.byref(e_t), ctypes.byref(k_t), ctypes.byref(u_t)
            ):
                return None
            return int(c_t.value)
        finally:
            k32.CloseHandle(handle)
    _reap_child(pid)
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        try:
            raw = stat_path.read_text(encoding="utf-8", errors="replace")
            after = raw.rsplit(")", 1)[1].split()
            if not after or after[0] == "Z":
                return None
            return int(after[19])
        except (OSError, IndexError, ValueError):
            return None
    try:
        os.kill(pid, 0)
        return 0
    except OSError:
        return None


def _pid_matches(pid: int, expected_birth: int | None) -> bool:
    birth = _process_birth(pid)
    if birth is None:
        return False
    return not (expected_birth is not None and birth != 0 and birth != expected_birth)


def _terminate_pid(pid: int, expected_birth: int | None = None) -> None:
    if pid <= 1:
        return
    if os.name == "nt":
        k32 = _win_kernel32()
        if k32 is None:
            return
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        PROCESS_TERMINATE = 0x0001
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE, 0, pid)
        if not handle:
            return
        try:
            code = ctypes.c_uint32(0)
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259:
                return
            if expected_birth is not None:
                c_t, e_t, k_t, u_t = (
                    ctypes.c_uint64(0),
                    ctypes.c_uint64(0),
                    ctypes.c_uint64(0),
                    ctypes.c_uint64(0),
                )
                if (
                    not k32.GetProcessTimes(
                        handle,
                        ctypes.byref(c_t),
                        ctypes.byref(e_t),
                        ctypes.byref(k_t),
                        ctypes.byref(u_t),
                    )
                    or int(c_t.value) != expected_birth
                ):
                    return
            k32.TerminateProcess(handle, 1)
        finally:
            k32.CloseHandle(handle)
        return
    if not _pid_matches(pid, expected_birth):
        return
    with suppress(OSError):
        os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and _pid_matches(pid, expected_birth):
        _reap_child(pid)
        time.sleep(0.05)
    if _pid_matches(pid, expected_birth):
        with suppress(OSError):
            os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        _reap_child(pid)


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
            if (
                u.hostname in ("127.0.0.1", "localhost", "::1")
                and u.port is not None
                and 1 <= u.port <= 65535
            ):
                ports.add(u.port)
    return tuple(sorted(ports))


def _parse_ssh_endpoint(data: Json) -> tuple[str, int] | None:
    host = data.get("proxy_host") or data.get("ssh_host")
    port = data.get("ssh_port")
    parsed_port: int | None = None
    if type(port) is int and 1 <= port <= 65535:
        parsed_port = port
    elif isinstance(port, str) and port.isdigit() and 1 <= int(port) <= 65535:
        parsed_port = int(port)
    if isinstance(host, str) and HOST_RE.fullmatch(host) and parsed_port is not None:
        return host, parsed_port
    ssh_cmd = data.get("ssh_command")
    if isinstance(ssh_cmd, str):
        m_port = re.search(r"-p\s+(\d+)", ssh_cmd)
        m_host = re.search(r"root@([A-Za-z0-9._-]+)", ssh_cmd)
        if m_port and m_host:
            h, p = m_host.group(1), int(m_port.group(1))
            if HOST_RE.fullmatch(h) and 1 <= p <= 65535:
                return h, p
    return None


def _row_uuid(row: Json) -> str:
    return str(row.get("instance_uuid") or row.get("uuid") or "")


def _row_name(row: Json) -> str:
    return str(row.get("name") or row.get("instance_name") or "")


def _is_managed_row(row: Json, did: str | None = None) -> bool:
    name = _row_name(row)
    if not re.fullmatch(r"orch-[\w-]+", name):
        return False
    return did is None or name == "orch-" + did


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
    ):
        if release_mode not in ("release", "stop"):
            raise ValueError("release_mode must be 'release' or 'stop'")
        if proxy not in ("direct", "auto"):
            raise ValueError("proxy must be 'direct' or 'auto'")
        if not image_uuid or not 0 <= expand_system_disk_by_gb <= 500 or cuda_v_from <= 0:
            raise ValueError("invalid AutoDL image_uuid, cuda_v_from, or expand_system_disk_by_gb")
        if ready_timeout_s <= 0 or save_image_timeout_s <= 0:
            raise ValueError("invalid AutoDL timeouts")
        parsed_api = urlsplit(api_base)
        if parsed_api.scheme != "https" and parsed_api.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("AutoDL api_base must use https://")
        self.root = root
        self.runner = runner
        self.token_file = token_file
        self.token_env = token_env
        self.image_uuid = image_uuid.strip()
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
        self.pending_verify_timeout_s = max(ready_timeout_s + 30.0, 330.0)
        self.usage_cache_ttl_s = max(0.0, float(usage_cache_ttl_s))
        self._api_client = api_client
        self._tunnel_launcher = tunnel_launcher
        self._balance_cache: tuple[float | None, float] | None = None
        self._tunnel_procs: dict[str, subprocess.Popen[bytes]] = {}

    def _token(self) -> str:
        if self.token_file:
            p = Path(self.token_file).expanduser()
            if not p.is_file():
                raise ProviderAuthError(f"AutoDL token file not found: {p}")
            tok = p.read_text(encoding="utf-8-sig").strip()
            if not tok:
                raise ProviderAuthError("AutoDL token file is empty")
        else:
            tok = os.environ.get(self.token_env, "").strip()
            if not tok:
                raise ProviderAuthError(f"AutoDL token missing (set token_file or env {self.token_env})")
        if not all(0x21 <= ord(ch) <= 0x7E for ch in tok):
            raise ProviderAuthError("AutoDL token contains invalid whitespace or control characters")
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
        token: str | None = None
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
                raise OSError(_scrub(str(exc), token)[:240]) from exc
            except (http.client.HTTPException, ValueError) as exc:
                raise OSError(
                    _scrub(f"AutoDL API transport error: {type(exc).__name__}: {exc}", token)[:240]
                ) from exc
        if not isinstance(payload, dict):
            raise OSError("unexpected AutoDL API response")
        code = str(payload.get("code") or "")
        if code != "Success":
            msg = str(payload.get("msg") or "")
            self._raise_api_error(code, msg, token=token)
        return payload

    @staticmethod
    def _is_not_found_error(exc: BaseException) -> bool:
        low = str(exc).lower()
        return any(k in low for k in ("instancenotfound", "not found", "实例不存在", "已释放", "不存在"))

    @staticmethod
    def _is_saving_image_error(exc: BaseException) -> bool:
        low = str(exc).lower()
        return any(k in low for k in ("正在保存镜像", "saving image", "saving_image"))

    @staticmethod
    def _raise_api_error(code: str, msg: str, *, token: str | None = None) -> None:
        combined = _scrub(f"{code}: {msg}" if msg else code, token)[:240]
        low = combined.lower()
        if code in ("AuthorizeFailed", "Unauthorized", "InvalidToken") or any(
            k in low for k in ("unauthorized", "invalid token", "实名认证", "token无效", "认证失败")
        ):
            raise ProviderAuthError(combined)
        if code == "InsufficientBalance" or any(
            k in low for k in ("insufficient balance", "余额不足", "欠费")
        ):
            raise BalanceBelowFloor(combined)
        if any(
            k in low
            for k in (
                "库存不足",
                "暂无库存",
                "无库存",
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
            raise CapacityBusy(combined, subcode="POOL_EMPTY")
        if code in ("InvalidParameter", "RequestParameterIsWrong"):
            raise OrchError(combined)
        raise OSError(combined)

    def balance(self) -> float | None:
        data = self._api("POST", "/api/v1/dev/wallet/balance", {}).get("data")
        if not isinstance(data, dict):
            return None
        assets = data.get("assets")
        if isinstance(assets, (int, float)) and not isinstance(assets, bool):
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
        page_size = 50
        while page <= 50:
            res = self._api(
                "POST",
                "/api/v1/dev/instance/pro/list",
                {"page_index": page, "page_size": page_size},
            )
            data = res.get("data") or {}
            rows = data.get("list") or []
            if isinstance(rows, list):
                items.extend(r for r in rows if isinstance(r, dict))
            total = int(data.get("result_total") or 0)
            max_page = int(data.get("max_page") or (math.ceil(total / page_size) if total > 0 else 1))
            if page >= max_page or not rows:
                break
            page += 1
        return items

    def list_private_images(self) -> list[Json]:
        items: list[Json] = []
        page = 1
        page_size = 50
        while page <= 50:
            res = self._api(
                "POST",
                "/api/v1/dev/image/private/list",
                {"page_index": page, "page_size": page_size},
            )
            data = res.get("data") or {}
            rows = data.get("list") or []
            if isinstance(rows, list):
                items.extend(r for r in rows if isinstance(r, dict))
            total = int(data.get("result_total") or 0)
            max_page = int(data.get("max_page") or (math.ceil(total / page_size) if total > 0 else 1))
            if page >= max_page or not rows:
                break
            page += 1
        return items

    def _instance_status(self, instance_uuid: str) -> str:
        res = self._api(
            "GET",
            f"/api/v1/dev/instance/pro/status?instance_uuid={quote(instance_uuid, safe='')}",
        )
        data = res.get("data")
        return str(data or "").lower() if isinstance(data, str) else ""

    def _instance_snapshot(self, instance_uuid: str) -> Json:
        res = self._api(
            "GET",
            f"/api/v1/dev/instance/pro/snapshot?instance_uuid={quote(instance_uuid, safe='')}",
        )
        data = res.get("data")
        snap: Json = dict(data) if isinstance(data, dict) else {}
        if not snap.get("status"):
            with suppress(OSError):
                st = self._instance_status(instance_uuid)
                if st:
                    snap["status"] = st
        return snap

    def _find_instances_for_did(self, did: str) -> list[Json]:
        """Return all managed non-gone instances belonging to `orch-<did>`."""
        d = lease(self.root, did)
        known_uuids = {
            p.read_text(encoding="utf-8").strip() for p in d.glob("*/instance_uuid") if p.is_file()
        } - {""}
        matches: list[Json] = []
        for row in self.list_instances():
            if not _is_managed_row(row, did):
                continue
            st = str(row.get("status") or "").lower()
            if st in GONE_STATUSES:
                continue
            uid = _row_uuid(row)
            if (uid and uid in known_uuids) or _row_name(row) == "orch-" + did:
                matches.append(row)
        return matches

    def _ssh_base_args(self, d: Path, host: str, port: int) -> list[str]:
        if not HOST_RE.fullmatch(host) or not 1 <= port <= 65535:
            raise ValueError("invalid AutoDL SSH endpoint")
        kh = (d / "known_hosts").resolve().as_posix()
        args = [
            *self.remote.ssh(*self.ssh_args),
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f'UserKnownHostsFile="{kh}"',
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
        return self._ssh_base_args(d, host, port), "root@" + host

    def _read_tunnel_meta(self, d: Path) -> Json | None:
        p = d / "tunnel.json"
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def _stop_tunnel_locked(self, d: Path) -> None:
        proc = self._tunnel_procs.pop(d.name, None)
        if proc is not None and proc.poll() is None:
            with suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                with suppress(OSError):
                    proc.kill()
                with suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=1.0)
        meta = self._read_tunnel_meta(d)
        if meta is not None:
            pid = meta.get("pid")
            birth = meta.get("birth")
            if type(pid) is int:
                _terminate_pid(pid, int(birth) if type(birth) is int else None)
        (d / "tunnel.json").unlink(missing_ok=True)

    def _ensure_tunnel_locked(
        self, d: Path, host: str, port: int, tunnel_ports: tuple[int, ...]
    ) -> None:
        if not tunnel_ports or (d / "release").exists() or (d / "released").exists():
            return
        existing = self._read_tunnel_meta(d)
        desired_ports = tuple(sorted(set(tunnel_ports)))
        if existing is not None:
            old_pid = existing.get("pid")
            old_birth = existing.get("birth")
            old_host = str(existing.get("host") or "")
            old_port = int(existing.get("port") or 0)
            old_ports = tuple(sorted(int(p) for p in existing.get("ports", ())))
            if (
                type(old_pid) is int
                and old_host == host
                and old_port == port
                and set(desired_ports) <= set(old_ports)
                and _pid_matches(old_pid, int(old_birth) if type(old_birth) is int else None)
            ):
                return
            if old_host == host and old_port == port:
                desired_ports = tuple(sorted(set(old_ports) | set(desired_ports)))
            self._stop_tunnel_locked(d)

        cmd = [
            *self._ssh_base_args(d, host, port),
            "-o",
            "ExitOnForwardFailure=yes",
            *self.remote.keepalive(),
        ]
        for lp in desired_ports:
            cmd.extend(["-R", f"127.0.0.1:{lp}:127.0.0.1:{lp}"])
        cmd.extend(["--", "root@" + host, "printf 'TUNNEL_READY\\n'; exec sleep 2147483647"])

        sub_env = {k: v for k, v in os.environ.items() if k != self.token_env}
        if self._tunnel_launcher is not None:
            proc = self._tunnel_launcher(cmd)
        else:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0
            )
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=sub_env,
                start_new_session=(os.name != "nt"),
                creationflags=flags if os.name == "nt" else 0,
            )
            ready_line: list[bytes] = []

            def _read_ready() -> None:
                if proc.stdout is not None:
                    with suppress(OSError):
                        ready_line.append(proc.stdout.readline())

            reader = threading.Thread(target=_read_ready, daemon=True)
            reader.start()
            reader.join(timeout=float(self.remote.connect_timeout_s))
            if not ready_line or b"TUNNEL_READY" not in ready_line[0]:
                err_txt = ""
                with suppress(OSError):
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=2.0)
                    if proc.stderr is not None:
                        err_txt = proc.stderr.read().decode("utf-8", "replace").strip()[:300]
                if proc.stdout is not None:
                    with suppress(OSError):
                        proc.stdout.close()
                if proc.stderr is not None:
                    with suppress(OSError):
                        proc.stderr.close()
                raise OSError(
                    f"AutoDL SSH reverse tunnel failed to bind (rc={proc.returncode}): {err_txt}"
                )
            # Close pipes now that tunnel is bound and sleeping remotely.
            if proc.stdout is not None:
                with suppress(OSError):
                    proc.stdout.close()
            if proc.stderr is not None:
                with suppress(OSError):
                    proc.stderr.close()
        if proc.poll() is not None:
            raise OSError(f"AutoDL SSH reverse tunnel exited immediately (rc={proc.returncode})")
        birth = _process_birth(proc.pid)
        if self._tunnel_launcher is None and birth is None:
            raise OSError("AutoDL SSH reverse tunnel exited before birth timestamp capture")
        self._tunnel_procs[d.name] = proc
        write_marker(
            d / "tunnel.json",
            json.dumps(
                {
                    "pid": proc.pid,
                    "birth": birth,
                    "host": host,
                    "port": port,
                    "ports": list(desired_ports),
                }
            ),
        )

    def _ensure_tunnel(self, d: Path, host: str, port: int, tunnel_ports: tuple[int, ...]) -> None:
        with slot_lock(d):
            self._ensure_tunnel_locked(d, host, port, tunnel_ports)

    def _maybe_heal_tunnel(self, d: Path) -> None:
        if not (d / "tunnel.json").is_file():
            return
        with suppress(Exception), slot_lock(d):
            if (d / "release").exists() or (d / "released").exists():
                return
            meta = self._read_tunnel_meta(d)
            if meta is None:
                return
            ports = tuple(int(p) for p in meta.get("ports", ()))
            host = str(meta.get("host") or "")
            port = int(meta.get("port") or 0)
            if ports and host and port:
                self._ensure_tunnel_locked(d, host, port, ports)

    def _wait_ready(self, d: Path, instance_uuid: str, deadline: float) -> tuple[str, int, Json]:
        while True:
            if (d / "release").exists():
                raise PendingVerify(instance_uuid, detail="release requested while waiting for boot")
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
                    instance_uuid,
                    detail=f"AutoDL instance not ready before deadline (status={status})",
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
                prev_image = str(ep_data.get("image_uuid") or "")
                want_image = (spec.task.image_uuid or self.image_uuid).strip()
                if prev_image and want_image and prev_image != want_image:
                    raise CapacityUnavailable(
                        f"AutoDL warm instance image mismatch ({prev_image} != {want_image})"
                    )
                snap = self._instance_snapshot(instance_uuid)
                if str(snap.get("status") or "").lower() != "running":
                    raise CapacityUnavailable("AutoDL instance not running")
                fresh_ep = _parse_ssh_endpoint(snap)
                if fresh_ep is not None:
                    host, port = fresh_ep
                else:
                    host, port = str(ep_data["host"]), int(ep_data["port"])
                updated_ep = {
                    "host": host,
                    "port": port,
                    "instance_uuid": instance_uuid,
                    "image_uuid": prev_image or want_image,
                }
                write_marker(slot / "instance_uuid", instance_uuid)
                write_marker(slot / "endpoint", json.dumps(updated_ep))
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
            if (d / "release").exists() or time.time() >= min(create_by, stop_by):
                (slot / "pending").unlink(missing_ok=True)
                raise CapacityUnavailable("lease released or deadline expired before create")
            model = spec.offer.hardware
            if model not in self.shapes:
                (slot / "pending").unlink(missing_ok=True)
                raise CapacityUnavailable(f"unknown AutoDL hardware: {model}")
            gpu_spec_uuid, gpu_count, _, _, _ = self.shapes[model]
            image_uuid = (spec.task.image_uuid or self.image_uuid).strip()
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
            create_timeout = min(self.control_timeout_s, max(1.0, min(create_by, stop_by) - time.time()))
            try:
                res = self._api("POST", "/api/v1/dev/instance/pro/create", body, timeout=create_timeout)
                data = res.get("data")
                if isinstance(data, str) and data:
                    instance_uuid = data
                elif isinstance(data, dict) and (data.get("instance_uuid") or data.get("uuid")):
                    instance_uuid = str(data.get("instance_uuid") or data.get("uuid"))
                else:
                    raise OSError("AutoDL create did not return instance_uuid")
                write_marker(slot / "instance_uuid", instance_uuid)
            except (CapacityBusy, BalanceBelowFloor, ProviderAuthError, OrchError):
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
                host, port, _ = self._wait_ready(d, instance_uuid, ready_deadline)
                write_marker(
                    slot / "endpoint",
                    json.dumps(
                        {
                            "host": host,
                            "port": port,
                            "instance_uuid": instance_uuid,
                            "image_uuid": image_uuid,
                        }
                    ),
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
                tunnel_err: Exception | None = None
                for t_attempt in range(2):
                    try:
                        self._ensure_tunnel(d, host, port, tunnel_ports)
                        tunnel_err = None
                        break
                    except OSError as exc:
                        tunnel_err = exc
                        if t_attempt == 0 and time.time() + 5 < min(create_by, stop_by):
                            time.sleep(2.0)
                if tunnel_err is not None:
                    (slot / "uncertain").touch()
                    if gen == 1:
                        self.release(did, instance_uuid)
                    raise PendingVerify(
                        instance_uuid or did,
                        detail=redact(f"SSH reverse tunnel failed: {tunnel_err}")[:512],
                    ) from tunnel_err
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
            rows = self._find_instances_for_did(device_lease_id)
            if not any(str(r.get("status") or "").lower() == "running" for r in rows):
                return HealthResult(False, "UNREACHABLE", checked_at=time.time())
            gpu_count = self.shapes[hardware][1] if hardware in self.shapes else None
            probe_hw = "gpu" if hardware and hardware.lower() != "cpu" else hardware
            probe_gpus = tuple(range(gpu_count)) if gpu_count and probe_hw == "gpu" else None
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

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        known = slots(self.root, device_lease_id)
        remote_rows = self.list_instances()
        terminal_statuses = GONE_STATUSES | (
            STOPPED_STATUSES if self.release_mode == "stop" else frozenset()
        )
        by_did: dict[str, Json] = {}
        by_uuid: dict[str, Json] = {}
        for row in remote_rows:
            if not _is_managed_row(row):
                continue
            uid = _row_uuid(row)
            name = _row_name(row)
            st = str(row.get("status") or "").lower()
            if uid and (uid not in by_uuid or st not in GONE_STATUSES):
                by_uuid[uid] = row
            did_key = name[5:]
            if did_key not in by_did or st not in GONE_STATUSES:
                by_did[did_key] = row
        balance = self.snapshot()
        rows: list[InspectResult] = []
        known_dids = {s.parent.name for s in known}
        extra_dids = (
            [did for did in by_did if did not in known_dids]
            if device_lease_id is None
            else (
                [device_lease_id]
                if device_lease_id in by_did and device_lease_id not in known_dids
                else []
            )
        )
        for did in extra_dids:
            r = by_did[did]
            st = str(r.get("status") or "").lower()
            if st not in terminal_statuses:
                rows.append(
                    InspectResult(
                        did,
                        _row_uuid(r) or ("orch-" + did),
                        "running" if st == "running" else "queued",
                        balance=balance,
                    )
                )
        for slot in known:
            did = slot.parent.name
            uid_file = slot / "instance_uuid"
            uid = uid_file.read_text(encoding="utf-8").strip() if uid_file.is_file() else ""
            remote = by_uuid.get(uid) if uid else None
            if remote is not None and not _is_managed_row(remote, did):
                remote = None
            if remote is None:
                remote = by_did.get(did)
            backend_ref = _row_uuid(remote) if remote and _row_uuid(remote) else uid or ("orch-" + did)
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
                    and (slot / "uncertain").exists()
                    and int(slot.name) == 1
                    and not (slot / "endpoint").is_file()
                ):
                    status = "lost"
                elif (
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

    def _find_saved_image_status(
        self, image_uuid: str, image_name: str, before_uuids: set[str]
    ) -> tuple[str | None, str | None]:
        """Return (matched_uuid, normalized_status) from private image list."""
        for img in self.list_private_images():
            uid = str(img.get("image_uuid") or "")
            name = str(img.get("image_name") or img.get("name") or "")
            if image_uuid and uid == image_uuid:
                return uid, str(img.get("status") or "").lower()
            if not image_uuid and uid and uid not in before_uuids and name == image_name:
                return uid, str(img.get("status") or "").lower()
        return None, None

    def save_image(self, device_lease_id: str, image_name: str) -> str:
        """Safely power off the instance, save its system disk as a private image, and wait until finished."""
        clean_name = image_name.strip()
        if not clean_name:
            raise OrchError("image_name must be non-empty")
        d = lease(self.root, device_lease_id)
        save_marker = d / "saving_image.json"
        with slot_lock(d):
            self._stop_tunnel_locked(d)
            rows = self._find_instances_for_did(device_lease_id)
            if not rows or not _row_uuid(rows[0]):
                raise OrchError(f"AutoDL instance not found for {device_lease_id}")
            instance_uuid = _row_uuid(rows[0])
            status = str(rows[0].get("status") or "").lower()
            save_deadline = time.time() + self.save_image_timeout_s
            write_marker(
                save_marker,
                json.dumps(
                    {
                        "instance_uuid": instance_uuid,
                        "image_uuid": "",
                        "image_name": clean_name,
                        "deadline": save_deadline,
                    }
                ),
            )
        try:
            # Step 1: Ensure powered off before saving image.
            if status not in STOPPED_STATUSES:
                if status not in STOPPING_STATUSES:
                    self._api(
                        "POST",
                        "/api/v1/dev/instance/pro/power_off",
                        {"instance_uuid": instance_uuid},
                    )
                stop_deadline = time.time() + 120.0
                while True:
                    try:
                        snap = self._instance_snapshot(instance_uuid)
                        status = str(snap.get("status") or "").lower()
                    except OSError:
                        status = ""
                    if status in STOPPED_STATUSES:
                        break
                    if status in GONE_STATUSES:
                        raise OrchError(
                            f"AutoDL instance already gone before save_image: {instance_uuid}"
                        )
                    if time.time() >= stop_deadline:
                        raise TimeoutError(
                            f"AutoDL instance did not power off before save_image: {status}"
                        )
                    time.sleep(2.0)

            # Step 2: Snapshot existing private images and request image save.
            before_uuids = {
                str(i.get("image_uuid") or "") for i in self.list_private_images() if i.get("image_uuid")
            }
            res = self._api(
                "POST",
                "/api/v1/dev/instance/pro/image/save",
                {"instance_uuid": instance_uuid, "image_name": clean_name},
            )
            data = res.get("data")
            image_uuid = ""
            if isinstance(data, dict) and data.get("image_uuid"):
                image_uuid = str(data["image_uuid"])
            elif isinstance(data, str) and data:
                image_uuid = data
            with slot_lock(d):
                write_marker(
                    save_marker,
                    json.dumps(
                        {
                            "instance_uuid": instance_uuid,
                            "image_uuid": image_uuid,
                            "image_name": clean_name,
                            "deadline": save_deadline,
                        }
                    ),
                )

            # Step 3: Poll instance status & private images list until finished.
            while True:
                inst_status = ""
                with suppress(OSError):
                    inst_status = str(self._instance_snapshot(instance_uuid).get("status") or "").lower()
                if inst_status and inst_status not in SAVING_STATUSES:
                    with suppress(OSError):
                        matched_uid, img_status = self._find_saved_image_status(
                            image_uuid, clean_name, before_uuids
                        )
                        if matched_uid:
                            image_uuid = matched_uid
                            if img_status in ("failed", "error"):
                                raise OrchError(
                                    f"AutoDL save_image failed for {image_uuid}: {img_status}"
                                )
                            if img_status in IMAGE_DONE and (
                                img_status != "" or inst_status in STOPPED_STATUSES
                            ):
                                return image_uuid
                if time.time() >= save_deadline:
                    raise TimeoutError(
                        f"AutoDL save_image timed out waiting for {image_uuid or clean_name}"
                    )
                time.sleep(3.0)
        finally:
            with slot_lock(d):
                save_marker.unlink(missing_ok=True)

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        did = device_lease_id
        d = lease(self.root, did)
        with slot_lock(d):
            try:
                return self._release(d, backend_ref)
            except (OSError, subprocess.SubprocessError, OrchError) as exc:
                return ReleaseResult(False, warning=redact(f"AutoDL release error: {exc}")[:240])

    def _release_one_instance(self, did: str, instance_uuid: str, status: str) -> str | None:
        """Power off (and optionally destroy) one managed instance. Return warning string on failure."""
        if status in GONE_STATUSES:
            return None
        if status in SAVING_STATUSES:
            return f"AutoDL instance {instance_uuid} still saving image"

        # Stage 1: Power off if not already stopped or releasing/removing.
        if status not in STOPPED_STATUSES and status not in ("releasing", "removing"):
            if status not in STOPPING_STATUSES:
                try:
                    self._api(
                        "POST",
                        "/api/v1/dev/instance/pro/power_off",
                        {"instance_uuid": instance_uuid},
                    )
                except OSError as exc:
                    if self._is_not_found_error(exc):
                        return None
                    raise
            stop_deadline = time.time() + 60.0
            while True:
                try:
                    snap = self._instance_snapshot(instance_uuid)
                    status = str(snap.get("status") or "").lower()
                except OSError as exc:
                    if self._is_not_found_error(exc):
                        return None
                    raise
                if status in STOPPED_STATUSES or status in GONE_STATUSES:
                    break
                if time.time() >= stop_deadline:
                    return f"AutoDL power_off not confirmed (status={status})"
                time.sleep(2.0)

        if self.release_mode == "stop" or status in GONE_STATUSES:
            return None

        # Stage 2: Release (destroy) instance and poll until disappeared/gone.
        if status not in ("releasing", "removing"):
            save_wait_deadline = time.time() + min(self.save_image_timeout_s, 180.0)
            while True:
                try:
                    self._api(
                        "POST",
                        "/api/v1/dev/instance/pro/release",
                        {"instance_uuid": instance_uuid},
                    )
                    break
                except OSError as exc:
                    if self._is_not_found_error(exc):
                        return None
                    if self._is_saving_image_error(exc) and time.time() < save_wait_deadline:
                        time.sleep(3.0)
                        continue
                    raise
        rel_deadline = time.time() + 45.0
        while True:
            try:
                snap = self._instance_snapshot(instance_uuid)
                status = str(snap.get("status") or "").lower()
            except OSError as exc:
                if self._is_not_found_error(exc):
                    return None
                raise
            if not status or status in GONE_STATUSES:
                return None
            if status in ("removing", "releasing") and not self._find_instances_for_did(did):
                return None
            if time.time() >= rel_deadline:
                return f"AutoDL release not confirmed (status={status})"
            time.sleep(2.0)

    def _release(self, d: Path, backend_ref: str | None = None) -> ReleaseResult:
        did = d.name
        (d / "release").touch()
        self._stop_tunnel_locked(d)
        known = slots(self.root, did)

        save_marker = d / "saving_image.json"
        if save_marker.is_file():
            try:
                sm = json.loads(save_marker.read_text(encoding="utf-8"))
                if time.time() < float(sm.get("deadline") or 0):
                    return ReleaseResult(
                        False,
                        balance=self._cached_snapshot(),
                        warning="AutoDL image save in progress",
                    )
            except (OSError, ValueError):
                pass
            save_marker.unlink(missing_ok=True)

        if (
            (d / "1" / "rejected").exists()
            and not any((s / "instance_uuid").is_file() for s in known)
            and not any((s / "uncertain").exists() for s in known)
            and not any(pending(s) for s in known)
        ):
            (d / "released").touch()
            return ReleaseResult(True, balance=self._cached_snapshot(), never_created=True)

        all_rows = self.list_instances()
        unmanaged_uuids = {
            _row_uuid(r) for r in all_rows if _row_uuid(r) and not _is_managed_row(r, did)
        }
        known_uuids = {
            p.read_text(encoding="utf-8").strip() for p in d.glob("*/instance_uuid") if p.is_file()
        } - {""}
        managed_rows = [
            r
            for r in all_rows
            if _is_managed_row(r, did)
            and str(r.get("status") or "").lower() not in GONE_STATUSES
            and ((_row_uuid(r) and _row_uuid(r) in known_uuids) or _row_name(r) == "orch-" + did)
        ]
        targets_to_release: list[tuple[str, str]] = [
            (_row_uuid(r), str(r.get("status") or "").lower()) for r in managed_rows if _row_uuid(r)
        ]

        # Snapshot fallback for locally recorded instance_uuid if list_instances() lagged.
        if not targets_to_release:
            for uid in sorted(known_uuids - unmanaged_uuids):
                try:
                    snap = self._instance_snapshot(uid)
                except OSError as exc:
                    if self._is_not_found_error(exc):
                        continue
                    raise
                if not snap:
                    continue
                if ("name" in snap or "instance_name" in snap) and not _is_managed_row(snap, did):
                    continue
                st = str(snap.get("status") or "").lower()
                if st and st not in GONE_STATUSES:
                    targets_to_release.append((uid, st))

        if not targets_to_release:
            if any(pending(s) for s in known) and not (d / "1" / "rejected").exists():
                return ReleaseResult(
                    False, balance=self.snapshot(), warning="AutoDL creation still pending"
                )
            (d / "released").touch()
            rejected = (d / "1" / "rejected").exists()
            return ReleaseResult(True, balance=self.snapshot(), never_created=rejected)

        for uid, st in targets_to_release:
            warn = self._release_one_instance(did, uid, st)
            if warn is not None:
                return ReleaseResult(False, balance=self.snapshot(), warning=warn)

        for s in known:
            (s / "pending").unlink(missing_ok=True)
        (d / "released").touch()
        return ReleaseResult(True, balance=self.snapshot())
