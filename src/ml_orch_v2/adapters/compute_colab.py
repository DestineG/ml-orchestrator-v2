"""Named Colab sessions with detached SSH bootstrap."""

import hashlib
import importlib
import os
import re
import shlex
import subprocess
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..agent.node_agent import redact
from ..types import (
    AccountConcurrencyBusy,
    CapacityBusy,
    CapacityUnavailable,
    ComputeCapabilities,
    EnsureResult,
    EnsureSpec,
    HardwareIneligible,
    HardwareNeeds,
    HealthResult,
    InspectResult,
    Json,
    Offer,
    PendingVerify,
    ProviderAuthError,
    ProviderRateLimited,
    ReleaseResult,
)
from .health import TPU_PREFIXES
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

# Planning estimates, replace with account-specific (RAM GiB, disk GiB, CU/h).
SHAPES = {
    "H100": (167.1, 235, 11.80),
    "G4": (48.0, 235, 3.60),
    "A100": (83.5, 170, 11.77),
    "L4": (53.0, 170, 4.82),
    "T4": (12.7, 170, 1.07),
    "CPU": (12.7, 107, 0.08),
    "v5e1": (47.1, 170, 2.92),
    "v6e1": (173.0, 170, 4.08),
}
FIXED = {"l4", "g4", "h100", "v5e1", "v6e1", "cpu"}


def clean(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return "\n".join(
        line
        for line in text.splitlines()
        if not re.search(
            r"(?i)update available|new version|colab update|upgrade available|pip install|uv tool upgrade",
            line,
        )
    )


def _deterministic_nbh(did: str) -> str:
    """Deterministic notebook hash for idempotent Colab assign correlation."""
    return hashlib.sha256(f"ml-orch-v2:{did}".encode()).hexdigest()[:32]


def _sdk_client_compatible(client: Any) -> bool:
    has_create = callable(getattr(client, "assign", None)) or callable(
        getattr(client, "create_session", None)
    )
    has_sessions = callable(getattr(client, "list_sessions", None)) or callable(
        getattr(client, "sessions", None)
    )
    has_stop = callable(getattr(client, "stop_session", None)) or callable(
        getattr(client, "unassign", None)
    )
    return has_create and has_sessions and has_stop


def _load_sdk_client() -> Any:
    mod = importlib.import_module("colab_cli.client")
    client_cls = getattr(mod, "Client", None)
    if client_cls is None:
        raise ImportError("colab_cli.client.Client not found")
    client = client_cls()
    if not _sdk_client_compatible(client):
        raise ImportError("colab_cli.client.Client does not expose required transport methods")
    return client


class ColabAdapter(DetachedLease):
    is_active: Callable[[str], bool] | None = None
    probe_profile: str = "long_poll"
    pending_verify_timeout_s: float = 120.0
    lazy_storage_bind: bool = True

    def __init__(
        self,
        *,
        root: Path = Path(".ml-orch-v2/slots/colab"),
        runner: Runner = run,
        shapes: dict[str, tuple[float, float, float]] | None = None,
        high_mem: bool = False,
        timeout: float = 300,
        provider_id: str = "colab",
        reusable: bool = True,
        billing_account_id: str | None = None,
        command: tuple[str, ...] = ("colab",),
        absence_grace_s: float = 30.0,
        fixed_ram: tuple[str, ...] | None = None,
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
        usage_cache_ttl_s: float = 20.0,
        assign_request_timeout_s: int = 45,
        breaker_cooldown_s: float = 900.0,
        transport: str = "auto",
        sdk_client: Any = None,
    ):
        if transport not in ("auto", "sdk", "cli"):
            raise ValueError("transport must be 'auto', 'sdk', or 'cli'")
        self.root, self.runner, self.timeout = root, runner, timeout
        self.reusable, self.billing_account_id = reusable, billing_account_id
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
        self.create_timeout_s = self.timeout + self.remote.startup_timeout_s
        self.control_timeout_s = control_timeout_s
        if not command or absence_grace_s < 0 or not 0 < timeout < float("inf"):
            raise ValueError("invalid Colab command, timeout or absence grace")
        self.provider_id, self.command = provider_id, tuple(command)
        self.absence_grace_s = absence_grace_s
        self.shapes = dict(SHAPES if shapes is None else shapes)
        self.fixed_ram = set(FIXED) if fixed_ram is None else {s.lower() for s in fixed_ram}
        self.high_mem = high_mem
        self.usage_cache_ttl_s = max(0.0, float(usage_cache_ttl_s))
        self.assign_request_timeout_s = max(10, int(assign_request_timeout_s))
        self.breaker_cooldown_s = max(0.0, float(breaker_cooldown_s))
        self._balance_cache: tuple[float | None, float] | None = None
        self._breaker_until: float = 0.0
        self._fast_503_streak: int = 0
        self._post_create_drop_streak: int = 0
        self._last_sessions: tuple[set[str], float] | None = None
        self._eligible_hw_cache: tuple[set[str], float] | None = None
        self.transport = transport
        self._sdk_client: Any = None
        self._active_transport = "cli"
        if transport == "sdk":
            self._sdk_client = sdk_client if sdk_client is not None else _load_sdk_client()
            self._active_transport = "sdk"
        elif transport == "auto":
            if sdk_client is not None:
                self._sdk_client = sdk_client
                self._active_transport = "sdk"
            elif runner is run and tuple(command) == ("colab",):
                try:
                    self._sdk_client = _load_sdk_client()
                    self._active_transport = "sdk"
                except Exception:  # noqa: BLE001 - optional SDK, cleanly fall back to CLI
                    self._sdk_client = None
                    self._active_transport = "cli"
        if high_mem:
            for model, (ram, disk, rate) in self.shapes.items():
                if model.lower() in self.fixed_ram:
                    continue
                if model.upper() == "A100":
                    self.shapes[model] = (max(ram, 167.1), disk, rate)
                elif model.upper() == "T4":
                    self.shapes[model] = (max(ram, 51), disk, 1.27 if rate == SHAPES["T4"][2] else rate)

    @property
    def active_transport(self) -> str:
        return self._active_transport

    def _sdk_ccu_info(self) -> Json | None:
        if self._active_transport != "sdk" or self._sdk_client is None:
            return None
        fn = getattr(self._sdk_client, "ccu_info", None) or getattr(
            self._sdk_client, "get_ccu_info", None
        )
        if not callable(fn):
            return None
        try:
            info = fn()
        except Exception as exc:
            raise OSError(f"Colab SDK ccu_info failed: {type(exc).__name__}: {exc}") from exc
        if not isinstance(info, dict):
            return None
        eligible: set[str] = set()
        for key in ("eligibleGpus", "eligibleTpus"):
            vals = info.get(key)
            if isinstance(vals, (list, tuple, set)):
                eligible.update(str(v).upper() for v in vals if isinstance(v, str))
        if eligible:
            self._eligible_hw_cache = (eligible, time.monotonic())
        return info

    def usage(self) -> float | None:
        if (info := self._sdk_ccu_info()) is not None:
            bal = info.get("currentBalance")
            return float(bal) if isinstance(bal, (int, float)) else None
        report = clean(
            checked(
                invoke("colab", self.runner, [*self.command, "usage"], timeout=self.control_timeout_s)
            )
        )
        match = re.search(
            r"(?i)(?:balance|remaining|available)(?:\s+compute units)?[^0-9\n-]*(-?[\d,.]+)", report
        )
        if not match:
            match = re.search(r"(?i)([\d,.]+)\s*(?:CU|compute units)\s+(?:remaining|available)", report)
        return float(match[1].replace(",", "")) if match else None

    def offers(self, needs: HardwareNeeds) -> list[Offer]:
        if not self.shapes:
            return []
        balance = self._cached_snapshot()
        eligible: set[str] | None = None
        if self._eligible_hw_cache is not None and time.monotonic() - self._eligible_hw_cache[1] < max(
            self.usage_cache_ttl_s, 20.0
        ):
            eligible = self._eligible_hw_cache[0]
        return [
            Offer(
                self.provider_id,
                model,
                ram,
                disk,
                "CU",
                rate,
                balance,
                "ephemeral",
                self.reusable,
                billing_account_id=self.billing_account_id,
            )
            for model, (ram, disk, rate) in self.shapes.items()
            if eligible is None or model.upper() == "CPU" or model.upper() in eligible
        ]

    def snapshot(self) -> float | None:
        now_m = time.monotonic()
        try:
            bal = self.usage()
        except (ValueError, OSError, subprocess.SubprocessError):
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

    def _cached_balance(self) -> float | None:
        if self._balance_cache is not None:
            return self._balance_cache[0]
        return None

    def sessions(self, timeout: float | None = None) -> set[str]:
        if self._active_transport == "sdk" and self._sdk_client is not None:
            fn = getattr(self._sdk_client, "list_sessions", None) or getattr(
                self._sdk_client, "sessions", None
            )
            if callable(fn):
                try:
                    entries = list(fn())
                except Exception as exc:
                    raise OSError(f"Colab SDK sessions failed: {type(exc).__name__}: {exc}") from exc
                names: set[str] = set()
                for entry in entries:
                    if isinstance(entry, dict):
                        s_name = str(entry.get("name") or "?")
                        ep = str(entry.get("endpoint") or "")
                    else:
                        s_name = str(getattr(entry, "name", None) or "?")
                        ep = str(getattr(entry, "endpoint", None) or "")
                    if s_name == "?" and ep:
                        names.add("?" + ep)
                    elif re.fullmatch(r"orch-[\w-]+", s_name):
                        did = s_name[5:]
                        names.add(did)
                        if ep:
                            for slot in slots(self.root, did):
                                write_marker(slot / "endpoint", ep)
                self._last_sessions = (set(names), time.monotonic())
                return names
        raw = checked(
            invoke(
                "colab",
                self.runner,
                [*self.command, "sessions"],
                timeout=timeout or self.control_timeout_s,
            )
        )
        output = clean(raw)
        if raw.strip() and not output.strip():
            raise OSError("missing Colab sessions report")
        names = set()
        for line in output.splitlines():
            line = re.sub(r"(?i)^\s*\[colab\]\s*", "", line).strip()
            if not line or re.match(r"(?i)^(?:active sessions\b|no (?:[\w-]+ )*sessions\b)", line):
                continue
            row = re.match(r"\[([^\]\s]+)\][ \t]+(\S+)", line)
            if row and row[1].lower() not in {"error", "warning", "warn", "fatal", "info", "debug"}:
                name, endpoint = row.groups()
                if name == "?":
                    names.add("?" + endpoint)
                elif re.fullmatch(r"orch-[\w-]+", name):
                    did = name[5:]
                    names.add(did)
                    for slot in slots(self.root, did):
                        write_marker(slot / "endpoint", endpoint)
            elif match := re.fullmatch(r"\s*orch-([\w-]+)\s*", line):
                names.add(match[1])
            else:
                raise OSError("unrecognized Colab sessions output")
        self._last_sessions = (set(names), time.monotonic())
        return names

    def warm_sessions(
        self,
        did: str | None = None,
        *,
        deadline: float | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> set[str]:
        deadline = min(time.time() + 20, deadline or float("inf"))
        for delay in (0, 2, 4):
            timeout = self.transport_timeout(did, delay, deadline, cancelled)
            try:
                return self.sessions(timeout)
            except (OSError, subprocess.SubprocessError):
                if delay == 4:
                    raise
        raise OSError("sessions unavailable")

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
            deadline = min(time.time() + 20, deadline or float("inf"))
            if device_lease_id in self.warm_sessions(device_lease_id, deadline=deadline):
                return super().health_check(
                    device_lease_id,
                    hardware=hardware,
                    min_free_disk_gb=min_free_disk_gb,
                    deep=deep,
                    deadline=deadline,
                )
        except Exception:  # noqa: BLE001 - unknown session health
            return HealthResult(False, "UNREACHABLE", checked_at=time.time())
        return HealthResult(False, "UNREACHABLE", checked_at=time.time())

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
            raise CapacityUnavailable("invalid Colab reuse")
        name = "orch-" + did
        slot, new = claim(
            self.root,
            did,
            spec,
            create_by,
            stop_by,
            visibility_until=min(stop_by, time.time() + self.timeout),
        )
        if new and reuse_device:
            previous = slot.parent / str(gen - 1)
            old_endpoint, endpoint = previous / "endpoint", slot / "endpoint"
            try:
                if (
                    not ((previous / "active").exists() or (previous / "aborted").exists())
                    or did not in self.warm_sessions(did, deadline=min(create_by, stop_by))
                    or (
                        old_endpoint.exists()
                        and endpoint.exists()
                        and old_endpoint.read_text() != endpoint.read_text()
                    )
                    or not (previous / "aborted").exists()
                    and self.state(previous, deadline=min(create_by, stop_by)) != "finished"
                ):
                    raise CapacityUnavailable("Colab session absent or not clean")
            except (OSError, subprocess.SubprocessError) as exc:
                (slot / "uncertain").touch()
                raise PendingVerify(name, detail=redact(f"{type(exc).__name__}: {exc}")[:512]) from exc
            except CapacityUnavailable:
                (slot / "pending").unlink(missing_ok=True)
                raise
        elif new:
            if time.time() < self._breaker_until:
                (slot / "rejected").touch()
                (slot / "pending").unlink(missing_ok=True)
                raise ProviderRateLimited(
                    "account circuit breaker open",
                    retry_after_s=max(1.0, self._breaker_until - time.time()),
                )
            model = spec.offer.hardware
            cmd = [*self.command, "new", "-s", name]
            if model.lower() != "cpu":
                cmd.extend(["--tpu" if model.lower().startswith(TPU_PREFIXES) else "--gpu", model])
            if self.high_mem and model.lower() not in self.fixed_ram:
                cmd.append("--high-mem")
            timeout = min(self.timeout, stop_by - time.time())
            if timeout <= 0:
                (slot / "pending").unlink(missing_ok=True)
                raise CapacityUnavailable("deadline expired")
            assign_env = {
                "COLAB_CLI_ASSIGN_RETRIES": "0",
                "COLAB_CLI_REQUEST_TIMEOUT": str(self.assign_request_timeout_s),
            }
            baseline_anon: set[str] | None = None
            with slot_lock(self.root / ".account_flight"):
                timeout = min(self.timeout, stop_by - time.time())
                if timeout <= 0:
                    (slot / "pending").unlink(missing_ok=True)
                    raise CapacityUnavailable("deadline expired")
                if self._last_sessions is not None and time.monotonic() - self._last_sessions[1] <= 5.0:
                    baseline_anon = {s[1:] for s in self._last_sessions[0] if s.startswith("?")}
                else:
                    try:
                        pre_sessions = self.sessions(timeout=min(self.control_timeout_s, timeout))
                        baseline_anon = {s[1:] for s in pre_sessions if s.startswith("?")}
                    except (OSError, subprocess.SubprocessError):
                        if (
                            self._last_sessions is not None
                            and time.monotonic() - self._last_sessions[1] <= 60.0
                        ):
                            baseline_anon = {s[1:] for s in self._last_sessions[0] if s.startswith("?")}
                call_start = time.monotonic()
                if self._active_transport == "sdk" and self._sdk_client is not None:
                    result = self._sdk_create(
                        did,
                        name,
                        model,
                        high_mem=self.high_mem and model.lower() not in self.fixed_ram,
                        timeout=min(float(self.assign_request_timeout_s), timeout),
                    )
                else:
                    try:
                        result = invoke("colab", self.runner, cmd, timeout=timeout, env=assign_env)
                    except (OSError, subprocess.TimeoutExpired) as exc:
                        (slot / "uncertain").touch()
                        raise PendingVerify(
                            name, detail=redact(f"{type(exc).__name__}: {exc}")[:512]
                        ) from exc
                call_elapsed = time.monotonic() - call_start
                if result.returncode:
                    (slot / "uncertain").touch()
                    self._classify_create_failure(did, name, slot, result, call_elapsed, baseline_anon)
                else:
                    self._fast_503_streak = 0
                    self._post_create_drop_streak = 0
                    # Invalidate pre-create session cache so send_control never false-rejects the new VM.
                    self._last_sessions = None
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
                        self.release(did, name)
                    raise PendingVerify(
                        name, detail=redact(f"lazy bind failed: {type(exc).__name__}: {exc}")[:512]
                    ) from exc
            # Keep the pending marker until SSH has had a chance to create the
            # agent's alive file. A concurrent inventory must not report it lost.
            failure = None
            if not (slot.parent / "release").exists() and time.time() < stop_by:
                try:
                    self.start(slot, spec, stop_by, create_by=create_by)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    failure = exc
            with slot_lock(slot.parent):
                mark(slot, name)
                late = (slot.parent / "release").exists() or time.time() >= stop_by
            if late:
                (slot / "uncertain").touch()
                if gen == 1:
                    self.release(did, name)
                raise PendingVerify(name)
            if failure is not None:
                # Loss of the SSH acknowledgement does not prove the agent failed.
                detail = redact(f"{type(failure).__name__}: {failure}")[:512]
                try:
                    state = self.state(slot)
                except (OSError, subprocess.SubprocessError):
                    raise PendingVerify(name, detail=detail) from failure
                if (
                    state == "unstarted"
                    and gen == 1
                    and time.time() < min(create_by, stop_by)
                    and not (slot.parent / "release").exists()
                ):
                    try:
                        self.start(slot, spec, stop_by, create_by=create_by)
                        with slot_lock(slot.parent):
                            (slot / "uncertain").unlink(missing_ok=True)
                            mark(slot, name)
                            late = (slot.parent / "release").exists() or time.time() >= stop_by
                        if late:
                            (slot / "uncertain").touch()
                            self.release(did, name)
                            raise PendingVerify(name, detail="lease released or expired during retry")
                        return EnsureResult(name, spec.offer)
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as retry_exc:
                        failure = retry_exc
                        detail = redact(f"{type(failure).__name__}: {failure}")[:512]
                        try:
                            state = self.state(slot)
                        except (OSError, subprocess.SubprocessError):
                            raise PendingVerify(name, detail=detail) from failure
                if state not in ("running", "finished"):
                    if gen == 1:
                        self.release(did, name)
                    raise PendingVerify(name, detail=detail) from failure
        return EnsureResult(name, spec.offer)

    def _sdk_create(
        self,
        did: str,
        name: str,
        model: str,
        *,
        high_mem: bool,
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        fn = getattr(self._sdk_client, "assign", None) or getattr(
            self._sdk_client, "create_session", None
        )
        if not callable(fn):
            raise PendingVerify(name, detail="SDK client lacks assign/create_session")
        nbh = _deterministic_nbh(did)
        try:
            res = fn(
                name=name,
                hardware=model,
                high_mem=high_mem,
                timeout=timeout,
                nbh=nbh,
            )
            ep = res.get("endpoint") if isinstance(res, dict) else getattr(res, "endpoint", None)
            if isinstance(ep, str) and ep:
                for slot in slots(self.root, did):
                    write_marker(slot / "endpoint", ep)
            return subprocess.CompletedProcess(["sdk", "assign", name], 0, "", "")
        except Exception as exc:  # noqa: BLE001 - map SDK error to unified classifier
            status = getattr(exc, "status_code", None) or getattr(
                getattr(exc, "response", None), "status_code", None
            )
            prefix = f"HTTP {status} " if status else ""
            return subprocess.CompletedProcess(
                ["sdk", "assign", name], 1, "", f"{prefix}{type(exc).__name__}: {exc}"
            )

    def _check_absent(self, did: str, baseline_anon: set[str] | None) -> tuple[bool, bool]:
        """Return (did_absent, clean_anon_proof).
        clean_anon_proof is True only if no new unattributed `[?]` endpoint appeared.
        """
        present: set[str] | None = None
        for attempt in range(3):
            try:
                present = self.sessions()
                break
            except (OSError, subprocess.SubprocessError):
                if attempt < 2:
                    time.sleep(2.0)
        if present is None or did in present:
            return False, False
        post_anon = {s[1:] for s in present if s.startswith("?")}
        if not post_anon:
            return True, True
        return True, (baseline_anon is not None and post_anon <= baseline_anon)

    def _mark_refusal(self, slot: Path, clean_anon: bool) -> None:
        if clean_anon:
            (slot / "uncertain").unlink(missing_ok=True)
        (slot / "rejected").touch()
        (slot / "pending").unlink(missing_ok=True)

    def _classify_create_failure(
        self,
        did: str,
        name: str,
        slot: Path,
        result: subprocess.CompletedProcess[str],
        call_elapsed: float,
        baseline_anon: set[str] | None,
    ) -> None:
        out_clean = clean(result.stdout).strip()
        err_clean = clean(result.stderr).strip()
        message = (out_clean + "\n" + err_clean).strip()
        refusal_re = (
            r"(?:HTTP(?:/\d(?:\.\d)?)?(?:[ \t]+error)?[: \t]+(?:503|412|400|401|403|429|502|504)\b"
            r"|503[ \t:,-]+(?:service|capacity)[ \t]+unavailable"
            r"|\bcapacity[ \t]+unavailable\b"
            r"|\b412\b|\bprecondition[ \t]+failed\b|\btoo[ \t]+many[ \t]+sessions\b|\bassignment[ \t]+limit\b"
            r"|\btoo[ \t]+many[ \t]+requests\b|\brate[ \t]+limit"
            r"|\binvalid_grant\b|\bunauthenticated\b|\btoken[ \t]+expired\b"
            r"|\bnot[ \t]+eligible\b|\bineligible\b|\bunsupported[ \t]+(?:gpu|accelerator)\b"
            r"|\bSSLEOFError\b|\bConnectionResetError\b|\bRemoteDisconnected\b)"
        )
        unexpected_out = any(
            line.strip()
            and not line.strip()
            .lower()
            .startswith(("[colab]", "error:", "create failed:", "creation failed:"))
            and not re.search(refusal_re, line, re.IGNORECASE)
            for line in out_clean.splitlines()
        )
        ambiguous = re.search(
            r"\b(?:created\s+session|session\s+created|assigned|endpoint|polling|connected|started)\b",
            message,
            re.IGNORECASE,
        )
        if not ambiguous and not unexpected_out:
            # 1. Auth errors (401/403/invalid_grant)
            if re.search(
                r"(?:HTTP(?:/\d(?:\.\d)?)?(?:[ \t]+error)?[: \t]+(?:401|403)\b|\binvalid_grant\b|\bunauthenticated\b|\btoken[ \t]+expired\b)",
                message,
                re.IGNORECASE,
            ):
                absent, clean_anon = self._check_absent(did, baseline_anon)
                if absent:
                    self._mark_refusal(slot, clean_anon)
                    raise ProviderAuthError(redact(message)[-200:])
            # 2. Rate limit (429)
            elif re.search(
                r"(?:HTTP(?:/\d(?:\.\d)?)?(?:[ \t]+error)?[: \t]+429\b|\btoo[ \t]+many[ \t]+requests\b|\brate[ \t]+limit)",
                message,
                re.IGNORECASE,
            ):
                absent, clean_anon = self._check_absent(did, baseline_anon)
                if absent:
                    self._mark_refusal(slot, clean_anon)
                    self._breaker_until = max(self._breaker_until, time.time() + self.breaker_cooldown_s)
                    raise ProviderRateLimited("429", retry_after_s=self.breaker_cooldown_s)
            # 3. Hardware ineligible (400 / ineligible)
            elif re.search(
                r"(?:HTTP(?:/\d(?:\.\d)?)?(?:[ \t]+error)?[: \t]+400\b|\bnot[ \t]+eligible\b|\bineligible\b|\bunsupported[ \t]+(?:gpu|accelerator)\b)",
                message,
                re.IGNORECASE,
            ):
                absent, clean_anon = self._check_absent(did, baseline_anon)
                if absent:
                    self._mark_refusal(slot, clean_anon)
                    raise HardwareIneligible(redact(message)[-200:])
            # 4. Account concurrency / precondition (412)
            elif re.search(
                r"(?:HTTP(?:/\d(?:\.\d)?)?(?:[ \t]+error)?[: \t]+412\b|\bprecondition[ \t]+failed\b|\btoo[ \t]+many[ \t]+sessions\b|\bassignment[ \t]+limit\b)",
                message,
                re.IGNORECASE,
            ):
                absent, clean_anon = self._check_absent(did, baseline_anon)
                if absent:
                    self._mark_refusal(slot, clean_anon)
                    raise AccountConcurrencyBusy("412", retry_after_s=30.0)
            # 5. Gateway / proxy transient (502/504/SSLEOFError/ConnectionResetError)
            elif re.search(
                r"(?:HTTP(?:/\d(?:\.\d)?)?(?:[ \t]+error)?[: \t]+(?:502|504)\b|\bSSLEOFError\b|\bConnectionResetError\b|\bRemoteDisconnected\b)",
                message,
                re.IGNORECASE,
            ):
                absent, clean_anon = self._check_absent(did, baseline_anon)
                if absent:
                    self._mark_refusal(slot, clean_anon)
                    raise CapacityBusy(
                        "502_504_TRANSIENT", subcode="GATEWAY_TRANSIENT", retry_after_s=10.0
                    )
            # 6. Capacity 503 (30s long-poll pool empty vs <5s fast rejection streak)
            elif re.search(
                r"(?:HTTP(?:/\d(?:\.\d)?)?(?:[ \t]+error)?[: \t]+503\b|503[ \t:,-]+(?:service|capacity)[ \t]+unavailable|\bcapacity[ \t]+unavailable\b)",
                message,
                re.IGNORECASE,
            ):
                absent, clean_anon = self._check_absent(did, baseline_anon)
                if absent:
                    self._mark_refusal(slot, clean_anon)
                    if call_elapsed < 5.0:
                        self._fast_503_streak += 1
                    else:
                        self._fast_503_streak = 0
                    if self.breaker_cooldown_s > 0 and self._fast_503_streak >= 3:
                        self._fast_503_streak = 0
                        self._breaker_until = max(
                            self._breaker_until, time.time() + self.breaker_cooldown_s
                        )
                        raise ProviderRateLimited(
                            "fast 503 burst",
                            subcode="FAST_503_BURST",
                            retry_after_s=self.breaker_cooldown_s,
                        )
                    raise CapacityBusy("503", subcode="FAST_503" if call_elapsed < 5.0 else "POOL_EMPTY")
        excerpt = (err_clean or out_clean)[-400:]
        raise PendingVerify(
            name,
            detail=redact(f"colab new rc={result.returncode}: {excerpt}")[:512],
        )

    def send_control(self, device_lease_id: str, generation: int, payload: Json) -> None:
        # Fail-closed guard against `colab ssh --proxy-mode` auto-creating a default CPU session
        # after the session was pruned on Colab.
        if self._last_sessions is None or time.monotonic() - self._last_sessions[1] > 5.0:
            self.sessions(timeout=min(self.control_timeout_s, 10.0))
        if self._last_sessions is None or device_lease_id not in self._last_sessions[0]:
            raise OSError(f"Colab session orch-{device_lease_id} absent; refusing SSH proxy-mode")
        super().send_control(device_lease_id, generation, payload)

    def connection(self, did: str) -> tuple[list[str], str]:
        name = "orch-" + did
        command = subprocess.list2cmdline(self.command) if os.name == "nt" else shlex.join(self.command)
        return [
            *self.remote.ssh(),
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"ProxyCommand={command} ssh --proxy-mode -s {name}",
        ], "root@" + name

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        known = slots(self.root, device_lease_id)
        sessions = (
            self.warm_sessions(device_lease_id)
            if any(int(s.name) > 1 for s in known)
            else self.sessions()
        )
        for slot in known:
            if slot.parent.name in sessions:
                (slot / "absent").unlink(missing_ok=True)
        balance = self.snapshot()
        rows = []
        if device_lease_id is None:
            for did in sessions - {s.parent.name for s in known}:
                if not did.startswith("?"):
                    rows.append(InspectResult(did, "orch-" + did, "running", balance=balance))
        for slot in known:
            did = slot.parent.name
            status = "running"
            if not (slot / "active").exists() and not (slot / "uncertain").exists() and pending(slot):
                if int(slot.name) == 1:
                    continue
                status = "unknown"
            elif did in sessions and int(slot.name) == 1 and not (slot / "active").exists():
                with slot_lock(slot.parent):
                    if (slot / "active").exists() or (slot.parent / "release").exists():
                        continue
                    mark(slot, "orch-" + did)
                    (slot / "lost").touch()
                status = "lost"
            elif did in sessions:
                try:
                    status = self.state(slot)
                    if status in ("running", "finished") and not (slot / "active").exists():
                        with slot_lock(slot.parent):
                            mark(slot, "orch-" + did)
                except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
                    status = "unknown"
            else:
                if not (slot / "active").exists():
                    continue
                if int(slot.name) >= 2:
                    status = "unknown"
                gone = slot / "absent"
                if not gone.exists():
                    gone.touch()
                if time.time() - gone.stat().st_mtime >= self.absence_grace_s:
                    status = "lost"
            rows.append(
                InspectResult(
                    did,
                    "orch-" + did,
                    status,
                    balance=balance,
                    generation=int(slot.name),
                    agent_alive=(status == "running"),
                )
            )
        return rows

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        did = device_lease_id
        d = lease(self.root, did)
        with slot_lock(d):
            try:
                return self._release(d)
            except (OSError, subprocess.SubprocessError):
                return ReleaseResult(False, warning="Colab release could not be verified")

    def _release(self, d: Path) -> ReleaseResult:
        did = d.name
        (d / "release").touch()
        known = slots(self.root, did)
        endpoints = {p.read_text() for p in d.glob("*/endpoint")}
        # Clean refusal fast path: never created and no uncertainty -> skip doomed `colab stop`,
        # redundant `sessions`, and redundant `usage`.
        if (
            (d / "1" / "rejected").exists()
            and not endpoints
            and not any((s / "uncertain").exists() for s in known)
            and not any(pending(s) for s in known)
        ):
            (d / "released").touch()
            return ReleaseResult(True, balance=self._cached_balance(), never_created=True)
        try:
            if self._active_transport == "sdk" and self._sdk_client is not None:
                stop_fn = getattr(self._sdk_client, "stop_session", None) or getattr(
                    self._sdk_client, "unassign", None
                )
                if callable(stop_fn):
                    stop_fn("orch-" + did)
                    failed = False
                else:
                    failed = True
            else:
                stopped = invoke(
                    "colab",
                    self.runner,
                    [*self.command, "stop", "-s", "orch-" + did],
                    timeout=self.control_timeout_s,
                )
                failed = bool(stopped.returncode)
        except Exception:  # noqa: BLE001 - release must still verify absence via sessions
            failed = True
        sessions = self.sessions()
        anonymous = {s[1:] for s in sessions if s.startswith("?")}
        if did in sessions or endpoints & anonymous:
            return ReleaseResult(False, balance=self.snapshot(), warning="Colab stop not confirmed")
        if failed or not endpoints or any((s / "uncertain").exists() for s in known):
            for sibling in slots(self.root, None):
                endpoint = sibling / "endpoint"
                if (
                    sibling.parent != d
                    and (sibling / "active").exists()
                    and endpoint.exists()
                    and not (sibling.parent / "release").exists()
                    and (self.is_active is None or self.is_active(sibling.parent.name))
                ):
                    anonymous.discard(endpoint.read_text())
            if anonymous:
                return ReleaseResult(
                    False,
                    balance=self.snapshot(),
                    warning="Unattributed Colab endpoint(s): " + ", ".join(sorted(anonymous)),
                )
        if endpoints:
            for slot in known:
                (slot / "pending").unlink(missing_ok=True)
        if any(pending(s) for s in known):
            return ReleaseResult(False, balance=self.snapshot())
        (d / "released").touch()
        rejected = (d / "1" / "rejected").exists() and not endpoints
        return ReleaseResult(True, balance=self.snapshot(), never_created=rejected)
