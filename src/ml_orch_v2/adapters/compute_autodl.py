"""AutoDL Container Instance Pro adapter with SSH reverse-tunnel storage support."""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, urlsplit

from ..agent.node_agent import redact, request
from ..diagnostics import span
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
)
from . import _process, health
from .compute_ssh import cleanup_lease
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
_MODEL_BY_SPEC = {shape[0].lower(): model for model, shape in SHAPES.items()}

DEFAULT_API_BASE = "https://api.autodl.com"
DEFAULT_IMAGE_UUID = "base-image-l2t43iu6uk"
KNOWN_DATA_CENTERS = frozenset(
    {
        "beijingDC1",
        "beijingDC2",
        "beijingDC3",
        "beijingDC4",
        "chongqingDC1",
        "foshanDC1",
        "neimengDC1",
        "neimengDC3",
        "westDC2",
        "westDC3",
        "yangzhouDC1",
    }
)
REGION_SIGN_HINTS = {"bj-B1": "beijingDC2"}
STOPPED_STATUSES = frozenset({"shutdown", "stopped"})
GONE_STATUSES = frozenset({"released", "deleted"})
BOOTING_STATUSES = frozenset({"creating", "created", "starting", "booting"})
STOPPING_STATUSES = frozenset({"shutting_down", "stopping"})
SAVING_STATUSES = frozenset({"saving", "saving_image", "creating_image", "image_saving"})
PRESENT_STATUSES = (
    STOPPED_STATUSES
    | BOOTING_STATUSES
    | STOPPING_STATUSES
    | SAVING_STATUSES
    | {"running", "releasing", "removing", "error", "failed", "create_failed"}
)
IMAGE_DONE = frozenset({"finished", "active", "available", "normal", "success"})
HOST_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,253}[A-Za-z0-9])?$")


def _scrub(text: str, token: str | None = None) -> str:
    if token:
        text = text.replace(token, "[REDACTED]")
    return redact(text)


# Keep the adapter's original process hooks available to legacy callers.
_win_kernel32 = _process.win_kernel32
_process_birth = _process.process_birth
_terminate_pid = _process.terminate_pid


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


def _page_number(data: Json, field: str, default: int | None) -> int | None:
    if field not in data:
        return default
    value = data[field]
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,10}", value):
        return int(value)
    raise OSError("invalid AutoDL inventory pagination")


def _is_managed_row(row: Json, did: str | None = None) -> bool:
    name = _row_name(row)
    if not re.fullmatch(r"orch-[a-zA-Z0-9_-]{1,80}", name):
        return False
    return did is None or name == "orch-" + did


@dataclass(frozen=True)
class _InstanceProof:
    state: Literal["PRESENT", "ABSENT", "UNKNOWN"]
    uid: str = ""
    status: str = ""
    warning: str = ""
    no_gpu: bool = False


def _data_centers(values: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)) or any(
        not isinstance(value, str) or value not in KNOWN_DATA_CENTERS for value in values
    ):
        bad = values if isinstance(values, (list, tuple)) else [values]
        hints = [
            f"Use {REGION_SIGN_HINTS[v]} for {v}. "
            for v in bad
            if isinstance(v, str) and v in REGION_SIGN_HINTS
        ]
        raise ValueError(
            "AutoDL data_center_list must be an array of data center IDs. "
            "The region_sign returned by pro/list is invalid here. "
            + "".join(hints)
            + "Valid IDs: "
            + ", ".join(sorted(KNOWN_DATA_CENTERS))
        )
    return tuple(values)


@dataclass(frozen=True)
class ImageProfile:
    image_uuid: str
    cuda_v_from: int
    python: str
    min_cuda: int = 0


def _image_profiles(
    entries: dict[str, Json] | None, cuda_v_from: int, python: str
) -> dict[str, ImageProfile]:
    if entries is None:
        return {}
    if not isinstance(entries, dict):
        raise TypeError("AutoDL image_profiles must be a table of named profiles")
    profiles: dict[str, ImageProfile] = {}
    for name, entry in entries.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(entry, dict):
            raise ValueError("invalid AutoDL image_profiles entry")
        image = entry.get("image_uuid")
        cuda = entry.get("cuda_v_from", cuda_v_from)
        executable = entry.get("python", python)
        minimum = entry.get("min_cuda", 0)
        if (
            entry.keys() - {"image_uuid", "cuda_v_from", "python", "min_cuda"}
            or not isinstance(image, str)
            or not image.strip()
            or type(cuda) is not int
            or cuda <= 0
            or not isinstance(executable, str)
            or not executable.strip()
            or type(minimum) is not int
            or minimum < 0
        ):
            raise ValueError(
                f"invalid AutoDL image_profiles.{name}: expected image_uuid, integer cuda_v_from "
                "and min_cuda, and a Python executable path"
            )
        profiles[name] = ImageProfile(image.strip(), cuda, executable.strip(), minimum)
    return profiles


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


class ReverseTunnelManager:
    """Own SSH processes and the durable desired/bound port sets for each lease."""

    def __init__(
        self,
        remote: RemoteConfig,
        ssh_base_args: Callable[[Path, str, int], list[str]],
        token_env: str,
        *,
        launcher: Callable[[list[str]], subprocess.Popen[bytes]] | None = None,
        process_birth: Callable[[int], int | None] | None = None,
        terminate_pid: Callable[[int, int], None] | None = None,
    ) -> None:
        if launcher is not None and (process_birth is None or terminate_pid is None):
            raise ValueError("custom tunnel_launcher requires process_birth and terminate_pid")
        self.remote = remote
        self._ssh_base_args = ssh_base_args
        self.token_env = token_env
        self._launcher = launcher
        self._process_birth = process_birth or _process_birth
        self._terminate_pid = terminate_pid or _terminate_pid
        self._procs: dict[str, subprocess.Popen[bytes]] = {}

    def _read_meta(self, d: Path, filename: str = "tunnel.json") -> Json | None:
        try:
            data = json.loads((d / filename).read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    @staticmethod
    def _reap(proc: subprocess.Popen[bytes]) -> None:
        if proc.poll() is None:
            with suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                with suppress(OSError):
                    proc.kill()
                proc.wait()

    def _live_identity(self, meta: Json | None) -> tuple[int, int] | None:
        if meta:
            pid, birth = meta.get("pid"), meta.get("birth")
            if (
                type(pid) is int
                and pid > 1
                and type(birth) is int
                and birth > 0
                and self._process_birth(pid) == birth
            ):
                return pid, birth
        return None

    def stop_locked(self, d: Path) -> None:
        proc = self._procs.pop(d.name, None)
        if proc is not None:
            self._reap(proc)
        if identity := self._live_identity(self._read_meta(d)):
            self._terminate_pid(*identity)
        (d / "tunnel.json").unlink(missing_ok=True)

    def _ensure_locked(self, d: Path, host: str, port: int, tunnel_ports: tuple[int, ...]) -> None:
        if not tunnel_ports or (d / "release").exists() or (d / "released").exists():
            return
        existing = self._read_meta(d)
        # Migrate legacy combined metadata and persist the union before
        # retiring a dead or undersized tunnel. Failed retries keep this file.
        previous = self._read_meta(d, "tunnel_desired.json") or existing or {}
        ports = set(tunnel_ports)
        if previous.get("host") == host and previous.get("port") == port:
            ports.update(int(p) for p in previous.get("ports", ()))
        if any(not 1 <= p <= 65535 for p in ports):
            raise ValueError("invalid AutoDL tunnel port")
        desired_ports = sorted(ports)
        desired = {"host": host, "port": port, "ports": desired_ports}
        if desired != previous or not (d / "tunnel_desired.json").is_file():
            write_marker(d / "tunnel_desired.json", json.dumps(desired))
        if (
            existing is not None
            and all(existing.get(k) == v for k, v in desired.items())
            and self._live_identity(existing)
        ):
            return
        if existing is not None or d.name in self._procs:
            self.stop_locked(d)

        proc = self._launch(d, host, port, desired_ports)
        reader: threading.Thread | None = None
        bound = False
        try:
            stdout = getattr(proc, "stdout", None)
            if stdout is not None:
                ready_line: list[bytes] = []

                def read_ready() -> None:
                    with suppress(OSError, ValueError):
                        ready_line.append(stdout.readline(256))

                reader = threading.Thread(target=read_ready, name="autodl-tunnel-ready", daemon=True)
                reader.start()
                reader.join(timeout=float(self.remote.connect_timeout_s))
                if not ready_line or ready_line[0].strip() != b"TUNNEL_READY":
                    raise OSError("AutoDL SSH reverse tunnel failed to bind")
            if proc.poll() is not None:
                raise OSError(f"AutoDL SSH reverse tunnel exited immediately (rc={proc.returncode})")
            birth = self._process_birth(proc.pid)
            if type(birth) is not int or birth <= 0:
                raise OSError("AutoDL SSH reverse tunnel has no verifiable birth timestamp")
            write_marker(d / "tunnel.json", json.dumps(dict(desired, pid=proc.pid, birth=birth)))
            self._procs[d.name] = proc
            bound = True
        finally:
            try:
                if not bound:
                    self._reap(proc)
            finally:
                if reader is not None and reader.ident is not None:
                    reader.join()
                for pipe in (getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
                    if pipe is not None:
                        with suppress(OSError):
                            pipe.close()

    def _launch(self, d: Path, host: str, port: int, ports: list[int]) -> subprocess.Popen[bytes]:
        cmd = [
            *self._ssh_base_args(d, host, port),
            "-o",
            "ExitOnForwardFailure=yes",
            *self.remote.keepalive(),
        ]
        for lp in ports:
            cmd.extend(["-R", f"127.0.0.1:{lp}:127.0.0.1:{lp}"])
        cmd.extend(["--", "root@" + host, "printf 'TUNNEL_READY\\n'; exec sleep 2147483647"])

        if self._launcher is not None:
            return self._launcher(cmd)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        return subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={k: v for k, v in os.environ.items() if k != self.token_env},
            start_new_session=(os.name != "nt"),
            creationflags=flags if os.name == "nt" else 0,
        )

    def ensure(self, d: Path, host: str, port: int, tunnel_ports: tuple[int, ...]) -> None:
        with slot_lock(d):
            self._ensure_locked(d, host, port, tunnel_ports)

    def maybe_heal(self, d: Path) -> None:
        if not any((d / path).is_file() for path in ("tunnel_desired.json", "tunnel.json")):
            return
        try:
            with slot_lock(d):
                if (d / "release").exists() or (d / "released").exists():
                    return
                meta = self._read_meta(d, "tunnel_desired.json") or self._read_meta(d)
                if not meta:
                    raise ValueError("missing tunnel configuration")
                ports = tuple(int(p) for p in meta["ports"])
                self._ensure_locked(d, str(meta["host"]), int(meta["port"]), ports)
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
            logging.getLogger(__name__).warning(
                "AutoDL tunnel reconnect failed (%s), will retry on next inspection", type(exc).__name__
            )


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
        shapes: dict[str, tuple[Any, ...]] | None = None,
        release_mode: str | None = None,
        pinned_instance_uuid: str | None = None,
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
        if pinned_instance_uuid is not None:
            if not isinstance(pinned_instance_uuid, str) or not pinned_instance_uuid.strip():
                raise ValueError("invalid pinned_instance_uuid")
            pinned_instance_uuid = pinned_instance_uuid.strip()
            if release_mode == "release":
                raise ValueError("pinned_instance_uuid requires release_mode='stop'")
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
        if proxy not in ("direct", "auto"):
            raise ValueError("proxy must be 'direct' or 'auto'")
        if (
            not isinstance(image_uuid, str)
            or not image_uuid.strip()
            or not 0 <= expand_system_disk_by_gb <= 500
            or type(cuda_v_from) is not int
            or cuda_v_from <= 0
        ):
            raise ValueError("invalid AutoDL image_uuid, cuda_v_from, or expand_system_disk_by_gb")
        if ready_timeout_s <= 0 or save_image_timeout_s <= 0:
            raise ValueError("invalid AutoDL timeouts")
        parsed_api = urlsplit(api_base)
        if parsed_api.scheme != "https" and parsed_api.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("AutoDL api_base must use https://")
        self.root = root
        self.image_lock_root = root
        self.runner = runner
        self.token_file = token_file
        self.token_env = token_env
        self.image_uuid = image_uuid.strip()
        self.cuda_v_from = cuda_v_from
        self.image_profiles = _image_profiles(image_profiles, cuda_v_from, python)
        self.expand_system_disk_by_gb = int(expand_system_disk_by_gb)
        self.data_center_list = _data_centers(data_center_list)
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
        self._tunnels = ReverseTunnelManager(
            self.remote,
            self._ssh_base_args,
            token_env,
            launcher=tunnel_launcher,
            process_birth=process_birth,
            terminate_pid=terminate_pid,
        )
        self._balance_cache: tuple[float | None, float] | None = None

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
        with span("autodl") as fields:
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
                        fields["http_status"] = resp.status
                        raw = resp.read()
                    payload = json.loads(raw.decode("utf-8")) if raw else {}
                except TimeoutError as exc:
                    raise TimeoutError("AutoDL API request timed out") from exc
                except OSError as exc:
                    if exc.errno is not None and 400 <= exc.errno <= 599:
                        fields["http_status"] = exc.errno
                    if exc.errno in (401, 403):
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
            fields["rc"] = 0
            return payload

    @staticmethod
    def _is_not_found_error(exc: BaseException) -> bool:
        low = str(exc).lower()
        return bool(re.search(r"\binstancenotfound\b|实例不存在|实例已释放|(?:^|:\s*)已释放$", low))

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
        if code.lower() in (
            "outofstock",
            "gpuoutofstock",
            "nogpu",
            "nogpuavailable",
            "noavailablegpu",
            "insufficientgpu",
        ) or any(
            k in low
            for k in (
                "库存不足",
                "暂无库存",
                "无库存",
                "资源不足",
                "无可用",
                "暂无可用",
                "显卡不足",
                "gpu不足",
                "售罄",
                "机器不足",
                "out of stock",
                "sold out",
                "no available",
                "no gpu",
                "无卡",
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
            if self._balance_cache is not None and time.monotonic() - self._balance_cache[1] < max(
                self.usage_cache_ttl_s * 3, 120.0
            ):
                return self._balance_cache[0]
            return None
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

    def resolve_image(self, hardware: str, task: TaskSpec | None = None) -> ImageProfile:
        """Resolve profile names or literal UUIDs identically during planning and creation."""
        name = (task.image_uuid if task and task.image_uuid else self.image_uuid).strip()
        return self._validate_image(hardware, self.image_profiles.get(name) or self._by_uuid(name), task)

    def _by_uuid(self, uid: str) -> ImageProfile:
        return next(
            (p for p in self.image_profiles.values() if p.image_uuid == uid),
            ImageProfile(uid, self.cuda_v_from, self.remote.python),
        )

    def _pinned_image(self, spec: EnsureSpec, profile: ImageProfile, snap: Json) -> ImageProfile | None:
        installed = str(snap.get("image_uuid") or "").strip()
        if not installed:
            return None
        if installed == profile.image_uuid:
            return profile
        if spec.task.image_uuid:
            raise OrchError("AutoDL pinned instance image_uuid mismatch")
        # The installed UUID is literal, even if it happens to be a profile name.
        return self._validate_image(spec.offer.hardware, self._by_uuid(installed), spec.task)

    def _validate_image(
        self, hardware: str, profile: ImageProfile, task: TaskSpec | None
    ) -> ImageProfile:
        if task and task.cuda_v_from is not None:
            profile = replace(profile, cuda_v_from=task.cuda_v_from)
        shape = self.shapes.get(hardware)
        model = _MODEL_BY_SPEC.get(shape[0].lower()) if shape else None
        blackwell = hardware.lower() in {"pro6000", "5090-32g"} or model in {"Pro6000", "5090-32G"}
        if blackwell and (profile.image_uuid == DEFAULT_IMAGE_UUID or profile.cuda_v_from < 128):
            raise OrchError(
                f"AutoDL {hardware} (Blackwell, sm_120) requires a CUDA 12.8+ private/custom "
                f"image_uuid and cuda_v_from=128 or higher. The legacy {DEFAULT_IMAGE_UUID} "
                "image is incompatible."
            )
        if profile.cuda_v_from < profile.min_cuda:
            raise OrchError(
                f"AutoDL image {profile.image_uuid} requires cuda_v_from >= {profile.min_cuda} "
                "(profile min_cuda)"
            )
        return profile

    def warm_endpoint(self, did: str, generation: int, image_uuid: str) -> Json:
        """Check the recorded image before reserving a new generation, even after config changes."""
        path = lease(self.root, did) / str(generation) / "endpoint"
        try:
            endpoint = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CapacityUnavailable("AutoDL endpoint missing or unreadable for reuse") from exc
        if not isinstance(endpoint, dict) or not endpoint.get("image_uuid"):
            raise CapacityUnavailable("AutoDL warm instance image_uuid unknown")
        if endpoint["image_uuid"] != image_uuid:
            raise OrchError(
                f"AutoDL warm instance image_uuid mismatch ({endpoint['image_uuid']} != {image_uuid})"
            )
        return endpoint

    def offers(
        self, needs: HardwareNeeds, *, eligible: Callable[[Offer], bool] | None = None
    ) -> list[Offer]:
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
                speed_rank=default_speed_rank(_MODEL_BY_SPEC.get(gpu_spec.lower(), model), ram),
            )
            for model, (gpu_spec, _, ram, disk, rate) in self.shapes.items()
        ]
        # Reject impossible image/hardware pairs before contacting the wallet endpoint.
        if eligible is not None:
            catalog = [o for o in catalog if eligible(o)]
        if not catalog:
            return []
        balance = self._cached_snapshot()
        return [replace(o, account_balance=balance) for o in catalog]

    def list_instances(self) -> list[Json]:
        return self._list_inventory("/api/v1/dev/instance/pro/list", "instance_uuid", "uuid")

    def list_private_images(self) -> list[Json]:
        return self._list_inventory("/api/v1/dev/instance/pro/image/private/list", "image_uuid")

    def _list_inventory(self, path: str, *id_fields: str) -> list[Json]:
        """Only a complete, consistent inventory can establish absence."""
        items: list[Json] = []
        seen: set[str] = set()
        page_size, limit = 50, 50
        expected: int | None = None
        last_page: int | None = None
        for page in range(1, limit + 1):
            res = self._api("POST", path, {"page_index": page, "page_size": page_size})
            data = res.get("data")
            if not isinstance(data, dict) or not isinstance(rows := data.get("list"), list):
                raise OSError("invalid AutoDL inventory")
            total = _page_number(data, "result_total", expected)
            max_page = _page_number(data, "max_page", last_page)
            if (
                _page_number(data, "page_index", page) != page
                or len(rows) > page_size
                or (expected is not None and total != expected)
                or (last_page is not None and max_page != last_page)
                or (max_page == 0 and (page > 1 or rows))
            ):
                raise OSError("inconsistent AutoDL inventory pagination")
            expected, last_page = total, max_page
            if (last_page or 0) > limit or (expected or 0) > limit * page_size:
                break
            for row in rows:
                if not isinstance(row, dict):
                    raise OSError("invalid AutoDL inventory entry")
                uid = next((row[k] for k in id_fields if row.get(k)), None)
                if not isinstance(uid, str) or not uid or uid.strip() != uid or uid in seen:
                    raise OSError("invalid or duplicate AutoDL inventory entry")
                seen.add(uid)
                items.append(row)
            if last_page is not None:
                if not rows and (page > 1 or page < last_page):
                    break
                more = page < last_page
            elif expected is not None:
                more = len(items) < expected
            else:
                more = len(rows) == page_size
            if not more:
                if expected is not None and len(items) != expected:
                    break
                return items
            if not rows or (expected is not None and len(items) >= expected):
                break
        raise OSError("truncated AutoDL inventory")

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
        if _row_uuid(snap) and _row_uuid(snap) != instance_uuid:
            raise OSError("AutoDL snapshot UUID mismatch")
        if not snap.get("status"):
            snap["status"] = self._instance_status(instance_uuid)
        return snap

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
                if not isinstance(endpoint, dict) or not _row_uuid(endpoint):
                    raise OrchError("missing AutoDL endpoint identity")
                refs.add(_row_uuid(endpoint))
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

    def _probe_uuid(self, uid: str, did: str, *, require_name: bool = False) -> _InstanceProof:
        try:
            snap = self._instance_snapshot(uid)
        except OSError as exc:
            if self._is_not_found_error(exc):
                return _InstanceProof("ABSENT", uid)
            raise
        status = str(snap.get("status") or "").lower()
        if status in GONE_STATUSES:
            return _InstanceProof("ABSENT", uid, status)
        if (
            not self.pinned_instance_uuid
            and (require_name or _row_name(snap))
            and not _is_managed_row(snap, did)
        ):
            return _InstanceProof("UNKNOWN", uid, warning="AutoDL instance name mismatch")
        if status not in PRESENT_STATUSES:
            return _InstanceProof("UNKNOWN", uid, warning="unknown AutoDL instance status")
        return _InstanceProof("PRESENT", uid, status, no_gpu=self._no_gpu(snap))

    @staticmethod
    def _unadopted_pin(first: Path, recorded: str) -> bool:
        # The controller can die between reserving owner and inspecting the machine.
        # A caller's backend_ref cannot substitute for a local adoption or boot record.
        return (first / "external_boot").exists() or (
            not recorded and not (first / "powering_on").exists()
        )

    def _observe_instance(
        self, d: Path, backend_ref: str | None = None, *, inventory: list[Json] | None = None
    ) -> _InstanceProof:
        """Prove identity before acting. A list omission alone cannot disprove a known UUID."""
        did = d.name
        if pinned := self.pinned_instance_uuid:
            recorded = self._recorded_uuid(d)
            if self._owner() != did or recorded not in ("", pinned) or backend_ref not in (None, pinned):
                return _InstanceProof("UNKNOWN", warning="AutoDL pinned lease owner or UUID mismatch")
            first = d / "1"
            if self._unadopted_pin(first, recorded):
                return _InstanceProof("UNKNOWN", warning="AutoDL pinned instance not yet adopted")
            return self._probe_uuid(pinned, did)
        uid = self._recorded_uuid(d, backend_ref)
        if uid in self.ignore_instance_uuids:
            return _InstanceProof("UNKNOWN", warning="AutoDL UUID excluded from management")
        rows = self.list_instances() if inventory is None else inventory
        matches: list[Json] = []
        gone_uid = ""
        for row in rows:
            ref = _row_uuid(row)
            if ref in self.ignore_instance_uuids:
                continue
            gone = str(row.get("status") or "").lower() in GONE_STATUSES
            if not uid and not gone and not _row_name(row).strip():
                return _InstanceProof("UNKNOWN", warning="AutoDL instance name missing")
            if uid and ref == uid and not _is_managed_row(row, did):
                return _InstanceProof("UNKNOWN", uid, warning="AutoDL instance name mismatch")
            if not _is_managed_row(row, did):
                continue
            if gone:
                if uid == ref:
                    return _InstanceProof("ABSENT", uid)
                gone_uid = ref
            else:
                matches.append(row)
        if not matches:
            if uid:
                return self._probe_uuid(uid, did, require_name=True)
            return _InstanceProof("ABSENT", gone_uid)
        if uid:
            matches = [row for row in matches if _row_uuid(row) == uid]
        if len(matches) != 1:
            return _InstanceProof(
                "UNKNOWN", uid, warning="ambiguous or conflicting AutoDL instance UUID"
            )
        row = matches[0]
        uid = _row_uuid(row)
        status = str(row.get("status") or "").lower()
        if not status:
            return self._probe_uuid(uid, did)
        if status not in PRESENT_STATUSES:
            return _InstanceProof("UNKNOWN", uid, warning="unknown AutoDL instance status")
        return _InstanceProof("PRESENT", uid, status, no_gpu=self._no_gpu(row))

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
            self._owner() != did or _row_uuid(info) != self.pinned_instance_uuid
        ):
            raise OSError("AutoDL pinned endpoint ownership changed")
        host = str(info["host"])
        port = int(info["port"])
        return self._ssh_base_args(d, host, port), "root@" + host

    def _stop_tunnel_locked(self, d: Path) -> None:
        self._tunnels.stop_locked(d)

    def _ensure_tunnel(self, d: Path, host: str, port: int, tunnel_ports: tuple[int, ...]) -> None:
        self._tunnels.ensure(d, host, port, tunnel_ports)

    def _maybe_heal_tunnel(self, d: Path) -> None:
        self._tunnels.maybe_heal(d)

    def _running_pin_image(
        self, slot: Path, spec: EnsureSpec, profile: ImageProfile, snap: Json
    ) -> ImageProfile | None:
        if self._no_gpu(snap):
            raise CapacityBusy("AutoDL pinned instance has no GPU")
        try:
            return self._pinned_image(spec, profile, snap)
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
            snap = self._instance_snapshot(instance_uuid)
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

    @staticmethod
    def _no_gpu(snap: Json) -> bool:
        return snap.get("payload") in ("cpu", "no_gpu") or any(
            snap.get(key) in (0, "0") for key in ("gpu_amount", "req_gpu_amount", "gpu_count")
        )

    def _power_on_pending(self, slot: Path) -> bool:
        marker = slot / "powering_on"
        try:
            value = marker.read_text(encoding="utf-8").strip()
            # Older controllers wrote an empty file before the POST.
            deadline = float(value) if value else marker.stat().st_mtime + self.pending_verify_timeout_s
        except FileNotFoundError:
            return False
        return time.time() < deadline

    def _reject_pinned_locked(self, slot: Path) -> None:
        """Drop a claim that never started the machine, without stopping an external boot."""
        for marker in ("powering_on", "pending", "instance_uuid"):
            (slot / marker).unlink(missing_ok=True)
        (slot / "rejected").touch()
        with slot_lock(self.root):
            if self._owner() == slot.parent.name:
                (self.root / "owner").unlink()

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
            try:
                snap = self._instance_snapshot(uid)
                status = str(snap.get("status") or "").lower()
                installed = self._pinned_image(spec, profile, snap)
                if status in BOOTING_STATUSES | {"running"} and self._no_gpu(snap):
                    raise CapacityBusy("AutoDL pinned instance has no GPU")
                if status not in STOPPED_STATUSES | BOOTING_STATUSES | {"running"}:
                    raise CapacityUnavailable(f"AutoDL pinned instance unavailable: {status}")
                if status in BOOTING_STATUSES:
                    # Reserve the slot, but adopt an external boot only once a
                    # running GPU endpoint is observed. Release may race this wait.
                    write_marker(slot / "external_boot", uid)
                    return installed
                if status in STOPPED_STATUSES:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        raise CapacityUnavailable("deadline expired before AutoDL power_on")
                    # Persist powering_on BEFORE instance_uuid so a crash prior to
                    # power_on never masquerades as an adopted GPU instance.
                    write_marker(slot / "powering_on", str(time.time() + self.pending_verify_timeout_s))
                    write_marker(slot / "instance_uuid", uid)
                    self._api(
                        "POST",
                        "/api/v1/dev/instance/pro/power_on",
                        {"instance_uuid": uid, "payload": "gpu"},
                        timeout=min(self.control_timeout_s, remaining),
                    )
                else:
                    write_marker(slot / "instance_uuid", uid)
                return installed
            except (OSError, OrchError) as exc:
                if isinstance(exc, OSError) and (slot / "powering_on").exists():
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
                _row_uuid(json.loads(endpoint.read_text(encoding="utf-8"))) if endpoint.is_file() else ""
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
        d = slot.parent
        did = d.name
        gen = int(slot.name)
        instance_uuid = ""
        host = ""
        port = 0
        installed = None
        if gen > 1:
            previous = slot.parent / str(gen - 1)
            try:
                if not ((previous / "active").exists() or (previous / "aborted").exists()):
                    raise CapacityUnavailable("AutoDL previous generation not active")
                instance_uuid = str(ep_data["instance_uuid"])
                if (
                    self.pinned_instance_uuid and instance_uuid != self.pinned_instance_uuid
                ) or instance_uuid in self.ignore_instance_uuids:
                    raise CapacityUnavailable("AutoDL instance not available for reuse")
                snap = self._instance_snapshot(instance_uuid)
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
                updated_ep = {
                    "host": host,
                    "port": port,
                    "instance_uuid": instance_uuid,
                    "image_uuid": profile.image_uuid,
                    "python": profile.python,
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
        elif self.pinned_instance_uuid:
            instance_uuid = self.pinned_instance_uuid
            installed = self._power_on_pinned(
                slot, spec, instance_uuid, min(create_by, stop_by), profile
            )
        else:
            if (d / "release").exists() or time.time() >= min(create_by, stop_by):
                (slot / "pending").unlink(missing_ok=True)
                raise CapacityUnavailable("lease released or deadline expired before create")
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
                with slot_lock(d):
                    self._remember_uuid(d, instance_uuid)
                    (slot / "rejected").unlink(missing_ok=True)
                    if (d / "release").exists() or (d / "released").exists():
                        (d / "released").unlink(missing_ok=True)
                        return EnsureResult(instance_uuid, spec.offer)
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
        if gen == 1:
            ready_deadline = min(create_by, stop_by, time.time() + self.ready_timeout_s)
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
                write_marker(
                    slot / "endpoint",
                    json.dumps(
                        {
                            "host": host,
                            "port": port,
                            "instance_uuid": instance_uuid,
                            "image_uuid": profile.image_uuid,
                            "python": profile.python,
                        }
                    ),
                )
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
                    return EnsureResult(instance_uuid, spec.offer)
                (slot / "uncertain").touch()
                raise BootstrapFailed(redact(getattr(exc, "detail", "") or str(exc))[:512]) from exc
        self._bootstrap(slot, spec, instance_uuid, host, port, create_by, stop_by)
        return EnsureResult(instance_uuid, spec.offer)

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
        d = slot.parent
        if (
            spec.bind_access is not None
            and not (slot.parent / "release").exists()
            and time.time() < stop_by
        ):
            try:
                spec = replace(spec, access_plan=spec.bind_access(), bind_access=None)
            except Exception as exc:
                (slot / "uncertain").touch()
                raise BootstrapFailed(
                    redact(f"lazy bind failed: {type(exc).__name__}: {exc}")[:512]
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
                raise BootstrapFailed(
                    redact(f"SSH reverse tunnel failed: {tunnel_err}")[:512],
                ) from tunnel_err
        if not (d / "release").exists() and time.time() < stop_by:
            try:
                # DetachedLease owns bounded SSH retries. Only reconcile a lost acknowledgement.
                self.start(slot, spec, stop_by, create_by=create_by)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                detail = redact(f"{type(exc).__name__}: {exc}")[:512]
                (slot / "uncertain").touch()
                try:
                    state = self.state(slot)
                except (OSError, subprocess.SubprocessError):
                    raise PendingVerify(instance_uuid, detail=detail) from exc
                if state not in ("running", "finished"):
                    raise BootstrapFailed(detail) from exc
        with slot_lock(slot.parent):
            if (slot.parent / "release").exists():
                return
            if time.time() >= stop_by:
                (slot / "uncertain").touch()
                raise BootstrapFailed("lease expired during bootstrap")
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
                probe_hw = _MODEL_BY_SPEC.get(shape[0].lower(), "gpu") if shape else "gpu"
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

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        if self.pinned_instance_uuid:
            owner = self._owner()
            if not owner or device_lease_id not in (None, owner):
                return []
            device_lease_id = owner
        known = slots(self.root, device_lease_id)
        remote_rows = [] if self.pinned_instance_uuid else self.list_instances()
        terminal_statuses = GONE_STATUSES | (
            STOPPED_STATUSES if self.release_mode == "stop" else frozenset()
        )
        # Bind unambiguous names before startup filters, wallet or SSH probes.
        # Even a booting or already-gone VM may disappear before the next controller runs.
        named: dict[str, list[str]] = {}
        all_named: dict[str, list[str]] = {}
        incomplete = False
        for row in remote_rows:
            uid = _row_uuid(row)
            if uid in self.ignore_instance_uuids:
                continue
            row_status = str(row.get("status") or "").lower()
            if not _row_name(row).strip():
                if row_status not in GONE_STATUSES:
                    incomplete = True
            elif _is_managed_row(row, device_lease_id):
                did_key = _row_name(row)[5:]
                all_named.setdefault(did_key, []).append(uid)
                if row_status not in GONE_STATUSES:
                    named.setdefault(did_key, []).append(uid)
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
        balance = self.snapshot()
        rows: list[InspectResult] = []
        extra_dids = named.keys() - {s.parent.name for s in known}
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
            did = slot.parent.name
            powering_on = bool(self.pinned_instance_uuid) and self._power_on_pending(slot)
            if (
                not (slot / "active").exists()
                and not (slot.parent / "release").exists()
                and (pending(slot, "starting") or (not (slot / "uncertain").exists() and pending(slot)))
            ):
                if powering_on or int(slot.name) > 1:
                    rows.append(
                        InspectResult(
                            did,
                            self._recorded_uuid(slot.parent) or did,
                            "unknown",
                            generation=int(slot.name),
                            balance=balance,
                        )
                    )
                continue
            proof = self._observe_instance(slot.parent, inventory=remote_rows)
            if proof.state == "UNKNOWN" and not proof.uid:
                continue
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
                    continue
                status = "lost"
            elif remote_status in BOOTING_STATUSES:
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
                else:
                    try:
                        status = self.state(slot)
                        if status in ("running", "finished") and not (slot / "active").exists():
                            with slot_lock(slot.parent):
                                if not (slot.parent / "release").exists():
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

    def _image_name_lock(self, name: str) -> Path:
        return self.image_lock_root / "image_name_locks" / hashlib.sha256(name.encode()).hexdigest()

    @staticmethod
    def _image_claims(directory: Path) -> dict[str, Json]:
        """Under the name lock, keep each lease's unresolved deadline or claimed UUID."""
        try:
            claims: dict[str, Json] = json.loads((directory / "claims.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        return claims

    def _find_saved_image_status(
        self, did: str, image_uuid: str, image_name: str, before_uuids: set[str]
    ) -> tuple[str | None, str | None]:
        directory = self._image_name_lock(image_name)
        claims = self._image_claims(directory)
        image_uuid = image_uuid or claims.get(did, {}).get("image_uuid", "")
        others = {claim.get("image_uuid", "") for owner, claim in claims.items() if owner != did}
        other_unresolved = any(
            not claim.get("image_uuid") for owner, claim in claims.items() if owner != did
        )
        # With two unresolved requests a new name alone proves neither owner.
        if image_uuid in others:
            return None, None
        matches = []
        for img in self.list_private_images():
            uid = str(img.get("image_uuid") or "")
            name = str(img.get("image_name") or img.get("name") or "")
            if image_uuid and uid == image_uuid:
                return uid, str(img.get("status") or "").lower()
            if (
                not image_uuid
                and not other_unresolved
                and uid
                and uid not in before_uuids
                and uid not in others
                and name == image_name
            ):
                matches.append((uid, str(img.get("status") or "").lower()))
        if len(matches) == 1:
            claims[did] = {"image_uuid": matches[0][0]}
            write_marker(directory / "claims.json", json.dumps(claims))
            return matches[0]
        return None, None

    def _power_off(self, did: str, uid: str, status: str) -> None:
        self._api("POST", "/api/v1/dev/instance/pro/power_off", {"instance_uuid": uid})
        if self.pinned_instance_uuid and status == "running":
            # Only an acknowledged shutdown following a running observation
            # supersedes the boot intent. Release still verifies STOPPED.
            (lease(self.root, did) / "1" / "powering_on").unlink(missing_ok=True)

    def save_image(self, device_lease_id: str, image_name: str, backend_ref: str | None = None) -> str:
        """Safely power off the instance, save its system disk as a private image, and wait until finished."""
        clean_name = image_name.strip()
        if not clean_name:
            raise OrchError("image_name must be non-empty")
        d = lease(self.root, device_lease_id)
        save_marker = d / "saving_image.json"
        with slot_lock(d):
            if self._saving_image(d):
                raise OrchError("AutoDL image save already in progress")
            if backend_ref and not self.pinned_instance_uuid:
                self._remember_uuid(d, backend_ref)
            proof = self._observe_instance(d, backend_ref)
            if proof.state != "PRESENT" or (backend_ref and proof.uid != backend_ref):
                raise OrchError(proof.warning or f"AutoDL instance not found for {device_lease_id}")
            instance_uuid, status = proof.uid, proof.status
            self._remember_uuid(d, instance_uuid)
            self._stop_tunnel_locked(d)
            self._cleanup_pinned(device_lease_id, status)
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
        keep_marker = False
        try:
            # Step 1: Ensure powered off before saving image.
            if status not in STOPPED_STATUSES:
                if status not in STOPPING_STATUSES:
                    self._power_off(device_lease_id, instance_uuid, status)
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

            # Serialize the baseline, POST and ACK with recovery of the same name.
            directory = self._image_name_lock(clean_name)
            with slot_lock(directory, timeout=max(0.0, save_deadline - time.time())):
                claims = self._image_claims(directory)
                intent: Json = {
                    "instance_uuid": instance_uuid,
                    "image_uuid": "",
                    "image_name": clean_name,
                    "before_uuids": sorted(i["image_uuid"] for i in self.list_private_images()),
                    "deadline": save_deadline,
                    "ambiguous": True,
                }
                if time.time() >= save_deadline:
                    raise TimeoutError("AutoDL save_image timed out before request")
                # Publish both barriers before the non-idempotent POST.
                claims[device_lease_id] = {"deadline": save_deadline}
                write_marker(directory / "claims.json", json.dumps(claims))
                write_marker(save_marker, json.dumps(intent))
                keep_marker = True
                try:
                    res = self._api(
                        "POST",
                        "/api/v1/dev/instance/pro/image/save",
                        {"instance_uuid": instance_uuid, "image_name": clean_name},
                    )
                except OrchError:
                    keep_marker = False
                    raise
                except OSError as exc:
                    # The HTTP transport wraps status errors in a redacted OSError.
                    keep_marker = not any(
                        isinstance(err, FileNotFoundError)
                        or (isinstance(err, OSError) and 400 <= (err.errno or 0) < 500)
                        for err in (exc, exc.__cause__)
                    )
                    raise
                finally:
                    if not keep_marker:
                        del claims[device_lease_id]
                        write_marker(directory / "claims.json", json.dumps(claims))
                data = res.get("data")
                image_uuid = data.get("image_uuid") if isinstance(data, dict) else data
                if isinstance(image_uuid, str) and image_uuid:
                    claims[device_lease_id] = {"image_uuid": image_uuid}
                    write_marker(directory / "claims.json", json.dumps(claims))
                    intent["image_uuid"] = image_uuid
                intent["ambiguous"] = False
                write_marker(save_marker, json.dumps(intent))
        finally:
            if not keep_marker:
                with slot_lock(d):
                    save_marker.unlink(missing_ok=True)
        return self.resume_image_save(device_lease_id, clean_name, backend_ref=backend_ref)

    def image_save_pending(self, did: str) -> bool:
        """An outstanding POST must be reconciled before the disk can be released."""
        return self._saving_image(lease(self.root, did))

    def resume_image_save(self, did: str, name: str, backend_ref: str | None = None) -> str:
        """Observe a previous controller's request without issuing another save."""
        d = lease(self.root, did)
        marker = d / "saving_image.json"
        with slot_lock(d):
            if backend_ref and not self.pinned_instance_uuid:
                self._remember_uuid(d, backend_ref)
            intent = json.loads(marker.read_text(encoding="utf-8"))
            if intent.get("image_name") != name.strip():
                raise OrchError("AutoDL image save name mismatch")
            if backend_ref and intent["instance_uuid"] != backend_ref:
                raise OrchError("AutoDL image save instance UUID mismatch")
            if self.pinned_instance_uuid and (
                self._owner() != did
                or self.pinned_instance_uuid != intent["instance_uuid"]
                or self._unadopted_pin(d / "1", self._recorded_uuid(d))
            ):
                raise OrchError("AutoDL pinned image source not owned")
            self._remember_uuid(d, intent["instance_uuid"])
        deadline = float(intent["deadline"])
        terminal = False
        try:
            if "before_uuids" not in intent:
                raise OrchError("Interrupted before the image save request")
            uid = self._wait_image(
                did,
                intent["instance_uuid"],
                intent["image_uuid"],
                intent["image_name"],
                set(intent["before_uuids"]),
                deadline,
            )
            terminal = True
            return uid
        except OrchError:
            # _wait_image only raises this for a confirmed failed image.
            terminal = True
            raise
        finally:
            if terminal or time.time() >= deadline:
                with slot_lock(d):
                    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) == intent:
                        marker.unlink()

    def _wait_image(
        self,
        did: str,
        instance_uuid: str,
        image_uuid: str,
        clean_name: str,
        before_uuids: set[str],
        save_deadline: float,
    ) -> str:
        # Step 3: Poll instance status & private images list until finished.
        while True:
            matched_uid, img_status = None, None
            with suppress(OSError, http.client.HTTPException, OrchError):
                inst_status = str(self._instance_snapshot(instance_uuid).get("status") or "").lower()
                if inst_status and inst_status not in SAVING_STATUSES:
                    directory = self._image_name_lock(clean_name)
                    with slot_lock(directory, timeout=max(0.0, save_deadline - time.time())):
                        matched_uid, img_status = self._find_saved_image_status(
                            did, image_uuid, clean_name, before_uuids
                        )
            if matched_uid:
                image_uuid = matched_uid
                if img_status in ("failed", "error"):
                    raise OrchError(f"AutoDL save_image failed for {image_uuid}: {img_status}")
                if img_status in IMAGE_DONE:
                    return image_uuid
            if time.time() >= save_deadline:
                raise TimeoutError(f"AutoDL save_image timed out waiting for {image_uuid or clean_name}")
            time.sleep(3.0)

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

    @staticmethod
    def _saving_image(d: Path) -> bool:
        marker = d / "saving_image.json"
        try:
            intent = json.loads(marker.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return False
        return time.time() < float(intent["deadline"])

    def power_off_for_image(self, did: str, backend_ref: str | None = None) -> None:
        """Stop compute billing while preserving the instance and image-save intent."""
        d = lease(self.root, did)
        with slot_lock(d):
            if self._saving_image(d):
                return
            proof = self._observe_instance(d, backend_ref)
            if proof.state != "PRESENT":
                raise OrchError(proof.warning or "AutoDL image source not found")
            if proof.status in STOPPING_STATUSES | STOPPED_STATUSES | SAVING_STATUSES:
                return
            if proof.status not in BOOTING_STATUSES | {"running"}:
                raise OrchError("AutoDL image source state not confirmed")
            self._stop_tunnel_locked(d)
            self._cleanup_pinned(did, proof.status)
            self._power_off(did, proof.uid, proof.status)

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        d = lease(self.root, device_lease_id)
        with slot_lock(d):
            try:
                return self._release(d, backend_ref)
            except (
                OSError,
                subprocess.SubprocessError,
                OrchError,
                KeyError,
                TypeError,
                ValueError,
            ) as exc:
                return ReleaseResult(False, warning=redact(f"AutoDL release error: {exc}")[:240])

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
                try:
                    self._power_off(did, instance_uuid, status)
                except OSError as exc:
                    if not self.pinned_instance_uuid and self._is_not_found_error(exc):
                        return None
                    raise
            stop_deadline = time.time() + 60.0
            while True:
                proof = self._probe_uuid(instance_uuid, did)
                if proof.state == "ABSENT":
                    return "AutoDL pinned instance disappeared" if self.pinned_instance_uuid else None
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
            proof = self._probe_uuid(instance_uuid, did)
            if proof.state == "ABSENT":
                return None
            if proof.state == "UNKNOWN":
                return proof.warning
            if time.time() >= rel_deadline:
                return f"AutoDL release not confirmed (status={proof.status})"
            time.sleep(2.0)

    def _release(self, d: Path, backend_ref: str | None = None) -> ReleaseResult:
        did = d.name
        (d / "release").touch()
        if self._saving_image(d):
            return ReleaseResult(False, warning="AutoDL image save in progress")
        (d / "saving_image.json").unlink(missing_ok=True)
        self._stop_tunnel_locked(d)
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

        inventory = [] if self.pinned_instance_uuid else self.list_instances()
        if any(
            _is_managed_row(r, did) and _row_uuid(r) not in self.ignore_instance_uuids for r in inventory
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
            if self.pinned_instance_uuid:
                return ReleaseResult(False, warning="AutoDL pinned instance missing")
            if pending(first) and not proof.uid:
                return ReleaseResult(False, warning="AutoDL creation still pending")
            never_created = not (proof.uid or backend_ref or any(d.glob("*/active")))
            (d / "released").touch()
            return ReleaseResult(True, balance=self.snapshot(), never_created=never_created)

        (d / "released").unlink(missing_ok=True)
        # A stale shutdown snapshot does not cancel a power_on. During its
        # visibility window require a fresh running -> power_off -> stopped proof.
        if self.pinned_instance_uuid and proof.status != "running" and self._power_on_pending(first):
            return ReleaseResult(False, warning="AutoDL power_on still pending")
        warning = self._cleanup_pinned(did, proof.status)
        failure = self._release_one_instance(did, proof.uid, proof.status)
        if failure:
            return ReleaseResult(False, warning=failure)
        for marker in d.glob("*/pending"):
            marker.unlink(missing_ok=True)
        (d / "released").touch()
        if self.pinned_instance_uuid:
            (first / "powering_on").unlink(missing_ok=True)
            with slot_lock(self.root):
                if self._owner() == did:
                    (self.root / "owner").unlink()
        return ReleaseResult(True, balance=self.snapshot(), warning=warning)
