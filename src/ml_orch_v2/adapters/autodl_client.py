"""AutoDL OpenAPI transport, wallet snapshots and instance inventory."""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import quote, urlsplit

from ..agent import node_agent
from ..agent.node_agent import redact
from ..diagnostics import span
from ..types import (
    BalanceBelowFloor,
    CapacityBusy,
    CapacityUnavailable,
    Json,
    OrchError,
    ProviderAuthError,
)
from ._transport import HOST_RE
from .remote import validate_number

type APICall = Callable[[str, str, Json | None, float], Json]
type RequestTimeout = float | Callable[[], float]
type BalanceCache = tuple[float | None, float]
type Shape = tuple[str, int, float, float, float]

# Default Pro GPU specs: model -> (gpu_spec_uuid, gpu_count, ram_gb, disk_gb, cny_per_hour).
SHAPES: dict[str, Shape] = {
    "3090-48G": ("v-48g-350w", 1, 60.0, 50.0, 1.50),
    "4080S-32G": ("v-32g-p", 1, 60.0, 50.0, 2.00),
    "4090D": ("4090D", 1, 60.0, 50.0, 2.20),
    "4090-48G": ("v-48g", 1, 60.0, 50.0, 2.80),
    "5090-32G": ("5090-p", 1, 90.0, 50.0, 3.60),
    "Pro6000": ("pro6000-p", 1, 120.0, 50.0, 4.50),
    "H800": ("h800", 1, 180.0, 50.0, 8.00),
}
MODEL_BY_SPEC = {shape[0].lower(): model for model, shape in SHAPES.items()}

DEFAULT_API_BASE = "https://api.autodl.com"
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


def _scrub(text: str, token: str | None = None) -> str:
    if token:
        text = text.replace(token, "[REDACTED]")
    return redact(text)


@dataclass(frozen=True)
class InstanceProof:
    state: Literal["PRESENT", "ABSENT", "UNKNOWN"]
    uid: str = ""
    status: str = ""
    warning: str = ""
    no_gpu: bool = False


def parse_ssh_endpoint(data: Json) -> tuple[str, int] | None:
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


def row_uuid(row: Json) -> str:
    return str(row.get("instance_uuid") or row.get("uuid") or "")


def row_name(row: Json) -> str:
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


def is_managed_row(row: Json, did: str | None = None) -> bool:
    name = row_name(row)
    if not re.fullmatch(r"orch-[a-zA-Z0-9_-]{1,80}", name):
        return False
    return did is None or name == "orch-" + did


def validate_data_centers(values: tuple[str, ...] | list[str]) -> tuple[str, ...]:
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


def normalize_shapes(
    shapes: Mapping[str, Sequence[str | int | float]] | None,
) -> dict[str, Shape]:
    raw = SHAPES if shapes is None else shapes
    out: dict[str, Shape] = {}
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
        ):
            raise ValueError(f"invalid AutoDL shape for '{model}'")
        validate_number(f"AutoDL {model} ram_gb", ram_gb)
        validate_number(f"AutoDL {model} disk_gb", disk_gb)
        validate_number(f"AutoDL {model} cny_per_hour", rate, allow_zero=True)
        out[model] = (spec_uuid, gpu_count, float(ram_gb), float(disk_gb), float(rate))
    return out


def is_not_found_error(exc: BaseException) -> bool:
    low = str(exc).lower()
    return bool(re.search(r"\binstancenotfound\b|实例不存在|实例已释放|(?:^|:\s*)已释放$", low))


def is_saving_image_error(exc: BaseException) -> bool:
    low = str(exc).lower()
    return any(k in low for k in ("正在保存镜像", "saving image", "saving_image"))


def raise_api_error(code: str, msg: str, *, token: str | None = None) -> None:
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


def no_gpu(snap: Json) -> bool:
    return snap.get("payload") in ("cpu", "no_gpu") or any(
        snap.get(key) in (0, "0") for key in ("gpu_amount", "req_gpu_amount", "gpu_count")
    )


class _ClientSettings(Protocol):
    """Read the current target settings, including overrides made after construction."""

    token_file: str | None
    token_env: str
    api_base: str
    proxy: str
    control_timeout_s: float
    usage_cache_ttl_s: float


class Clock(Protocol):
    def time(self) -> float: ...
    def monotonic(self) -> float: ...
    def sleep(self, seconds: float, /) -> None: ...


@dataclass(frozen=True)
class ProvisionTimeout:
    """Only the last deadline check before dispatch publishes a fresh visibility window."""

    remaining: Callable[[], float]
    dispatch: Callable[[], float]

    def __call__(self) -> float:
        return self.remaining()


@contextmanager
def request(
    method: str,
    url: str,
    headers: dict[str, str],
    timeout: float,
    body: bytes | None,
    *,
    proxy_mode: str,
    dispatch: Callable[[], float] | None,
) -> Iterator[http.client.HTTPResponse]:
    """Keep connection setup separate from dispatch for billable AutoDL requests."""
    if dispatch is None:
        with node_agent.request(method, url, "", timeout, body, headers, proxy_mode=proxy_mode) as resp:
            yield resp
        return

    sent = False
    try:
        deadline = time.monotonic() + timeout
        if (outer := node_agent.HTTP_DEADLINE.get()) is not None:
            deadline = min(deadline, outer)
        node_agent.check_checkpoint()
        u = urlsplit(url)
        if u.scheme not in ("http", "https"):
            raise ValueError("invalid AutoDL URL")
        proxy = node_agent._resolve_proxy(u.scheme, u.hostname, proxy_mode)
        client = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        target = (u.path or "/") + ("?" + u.query if u.query else "")
        host = u.netloc
        if proxy:
            host = urlsplit(proxy if "://" in proxy else "http://" + proxy).netloc
            if u.scheme == "http":
                target = url

        class TimedResponse(http.client.HTTPResponse):
            def __init__(self, sock: socket.socket, *args: Any, **kwargs: Any) -> None:
                super().__init__(sock, *args, **kwargs)
                node_agent.limit_response(self, deadline, timeout)

        with closing(client(host, timeout=node_agent._time_left(deadline))) as conn:
            conn.response_class = TimedResponse
            if proxy and u.scheme == "https":
                conn.set_tunnel(u.hostname or "", u.port or 443)
            # Only the caller can refresh intent after DNS, proxy CONNECT and TLS.
            node_agent._connect(conn, deadline)
            sock = conn.sock
            if sock is None:
                raise OSError("AutoDL connection closed before dispatch")
            remaining = dispatch()
            deadline = min(deadline, time.monotonic() + remaining)
            sock.settimeout(node_agent._time_left(deadline))
            # A failure inside request() may already have delivered the POST.
            sent = True
            conn.request(method, target, body, headers)
            sock.settimeout(node_agent._time_left(deadline))
            with conn.getresponse() as resp:
                node_agent._time_left(deadline)
                if not 200 <= resp.status < 300:
                    raise OSError(resp.status, "AutoDL API request failed")
                yield resp
    except (OSError, http.client.HTTPException, ValueError) as exc:
        if sent:
            raise
        raise CapacityUnavailable("AutoDL connection failed before dispatch") from exc


class AutoDLClient:
    def __init__(
        self, settings: _ClientSettings, api_client: APICall | None = None, *, clock: Clock = time
    ) -> None:
        self._settings = settings
        self._api_client = api_client
        self._balance_cache: BalanceCache | None = None
        self._clock = clock

    def token(self) -> str:
        if self._settings.token_file:
            p = Path(self._settings.token_file).expanduser()
            if not p.is_file():
                raise ProviderAuthError(f"AutoDL token file not found: {p}")
            tok = p.read_text(encoding="utf-8-sig").strip()
            if not tok:
                raise ProviderAuthError("AutoDL token file is empty")
        else:
            tok = os.environ.get(self._settings.token_env, "").strip()
            if not tok:
                raise ProviderAuthError(
                    f"AutoDL token missing (set token_file or env {self._settings.token_env})"
                )
        if not all(0x21 <= ord(ch) <= 0x7E for ch in tok):
            raise ProviderAuthError("AutoDL token contains invalid whitespace or control characters")
        return tok

    def _api(
        self,
        method: str,
        path: str,
        body: Json | None = None,
        *,
        timeout: RequestTimeout | None = None,
    ) -> Json:
        with span("autodl") as fields:
            dispatch = timeout.dispatch if isinstance(timeout, ProvisionTimeout) else timeout
            transport = self._api_client
            budget = timeout if transport is None else dispatch
            eff_timeout = budget() if callable(budget) else budget
            if eff_timeout is None:
                eff_timeout = min(self._settings.control_timeout_s, 30.0)
            token: str | None = None
            if transport is not None:
                payload = transport(method, path, body, eff_timeout)
            else:
                try:
                    token = self.token()
                except (OSError, ValueError) as exc:
                    if not isinstance(timeout, ProvisionTimeout):
                        raise
                    raise ProviderAuthError("AutoDL token unavailable before dispatch") from exc
                url = self._settings.api_base + path
                encoded = json.dumps(body).encode("utf-8") if body is not None else b""
                headers = {
                    "Authorization": token,
                    "Content-Type": "application/json",
                }
                # Token I/O can outlive the lease. Recheck before even opening a connection.
                if callable(timeout):
                    eff_timeout = timeout()
                try:
                    with request(
                        method,
                        url,
                        headers,
                        eff_timeout,
                        encoded if encoded else None,
                        proxy_mode=self._settings.proxy,
                        dispatch=dispatch if callable(dispatch) else None,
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
                raise_api_error(code, msg, token=token)
            fields["rc"] = 0
            return payload

    def balance(self, *, api: Callable[[str, str, Json], Json] | None = None) -> float | None:
        request_wallet = self._api if api is None else api
        data = request_wallet("POST", "/api/v1/dev/wallet/balance", {}).get("data")
        if not isinstance(data, dict):
            return None
        assets = data.get("assets")
        if isinstance(assets, (int, float)) and not isinstance(assets, bool):
            return round(float(assets) / 1000.0, 4)
        return None

    def snapshot(
        self, *, quote: Callable[[], float | None] | None = None, allow_stale: bool = True
    ) -> float | None:
        """Forced quotes must invalidate pre-settlement balances, even if the wallet is offline."""
        started = self._clock.monotonic()
        try:
            balance = self.balance() if quote is None else quote()
        except (OSError, ValueError, OrchError):
            if allow_stale:
                previous = self._balance_cache
                ttl = max(self._settings.usage_cache_ttl_s * 3, 120.0)
                if previous is not None and self._clock.monotonic() - previous[1] < ttl:
                    return previous[0]
                return None
            balance = None
        self._balance_cache = (balance, started)
        return balance

    def cached_snapshot(self, *, quote: Callable[[], float | None] | None = None) -> float | None:
        ttl = self._settings.usage_cache_ttl_s
        cached = self._balance_cache
        if ttl > 0 and cached is not None and self._clock.monotonic() - cached[1] < ttl:
            return cached[0]
        return self.snapshot(quote=quote)

    def list_instances(self) -> list[Json]:
        return self.list_inventory("/api/v1/dev/instance/pro/list", "instance_uuid", "uuid")

    def list_private_images(self) -> list[Json]:
        return self.list_inventory("/api/v1/dev/instance/pro/image/private/list", "image_uuid")

    def list_inventory(self, path: str, *id_fields: str) -> list[Json]:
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

    def instance_status(self, instance_uuid: str) -> str:
        res = self._api(
            "GET",
            f"/api/v1/dev/instance/pro/status?instance_uuid={quote(instance_uuid, safe='')}",
        )
        data = res.get("data")
        return str(data or "").lower() if isinstance(data, str) else ""

    def instance_snapshot(self, instance_uuid: str) -> Json:
        res = self._api(
            "GET",
            f"/api/v1/dev/instance/pro/snapshot?instance_uuid={quote(instance_uuid, safe='')}",
        )
        data = res.get("data")
        snap: Json = dict(data) if isinstance(data, dict) else {}
        if row_uuid(snap) and row_uuid(snap) != instance_uuid:
            raise OSError("AutoDL snapshot UUID mismatch")
        if not snap.get("status"):
            snap["status"] = self.instance_status(instance_uuid)
        return snap

    def create_instance(self, body: Json, *, timeout: RequestTimeout) -> str:
        data = self._api("POST", "/api/v1/dev/instance/pro/create", body, timeout=timeout).get("data")
        if isinstance(data, str) and data:
            return data
        if isinstance(data, dict) and (uid := row_uuid(data)):
            return uid
        raise OSError("AutoDL create did not return instance_uuid")

    def power_on(self, instance_uuid: str, *, timeout: RequestTimeout) -> None:
        self._api(
            "POST",
            "/api/v1/dev/instance/pro/power_on",
            {"instance_uuid": instance_uuid, "payload": "gpu"},
            timeout=timeout,
        )

    def power_off(self, instance_uuid: str) -> None:
        self._api("POST", "/api/v1/dev/instance/pro/power_off", {"instance_uuid": instance_uuid})

    def release_instance(self, instance_uuid: str) -> None:
        self._api("POST", "/api/v1/dev/instance/pro/release", {"instance_uuid": instance_uuid})

    def save_image_request(self, instance_uuid: str, image_name: str) -> Json:
        return self._api(
            "POST",
            "/api/v1/dev/instance/pro/image/save",
            {"instance_uuid": instance_uuid, "image_name": image_name},
        )
