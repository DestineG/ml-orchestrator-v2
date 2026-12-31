"""Named Colab sessions with detached SSH bootstrap."""

import hashlib
import os
import re
import shlex
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..agent.node_agent import redact
from ..types import (
    AccountConcurrencyBusy,
    BootstrapFailed,
    CapacityBusy,
    CapacityUnavailable,
    ComputeCapabilities,
    EnsureResult,
    EnsureSpec,
    HardwareIneligible,
    HardwareNeeds,
    InspectResult,
    Offer,
    PendingVerify,
    ProviderAuthError,
    ProviderRateLimited,
    ReleaseResult,
    validate_billing_account_id,
)
from ._transport import build_ssh_args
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
    validate_number,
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
    ):
        if transport == "sdk":
            raise ValueError(
                "Colab SDK transport is disabled until the real colab_cli.client.Client is wired"
            )
        if transport not in ("auto", "cli"):
            raise ValueError("transport must be 'auto' or 'cli'")
        self.root, self.runner, self.timeout = root, runner, timeout
        validate_billing_account_id(billing_account_id)
        self.reusable, self.billing_account_id = reusable, billing_account_id
        # Named targets under one registry can share a billing account. A digest
        # is path-safe on all platforms and avoids putting account IDs in paths.
        account = hashlib.sha256((billing_account_id or "default").encode()).hexdigest()
        self._flight_lock = root.parent / ".account_flight" / account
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
        if not command:
            raise ValueError("invalid Colab command")
        validate_number("timeout", timeout)
        validate_number("absence_grace_s", absence_grace_s, allow_zero=True)
        validate_number("usage_cache_ttl_s", usage_cache_ttl_s, allow_zero=True)
        validate_number("breaker_cooldown_s", breaker_cooldown_s, allow_zero=True)
        validate_number("assign_request_timeout_s", assign_request_timeout_s)
        self.create_timeout_s = self.timeout + self.remote.startup_timeout_s
        validate_number("create_timeout_s", self.create_timeout_s)
        self.control_timeout_s = control_timeout_s
        self.provider_id, self.command = provider_id, tuple(command)
        self.absence_grace_s = absence_grace_s
        self.shapes = dict(SHAPES if shapes is None else shapes)
        self.fixed_ram = set(FIXED) if fixed_ram is None else {s.lower() for s in fixed_ram}
        self.high_mem = high_mem
        self.usage_cache_ttl_s = float(usage_cache_ttl_s)
        self.assign_request_timeout_s = max(10, int(assign_request_timeout_s))
        self.breaker_cooldown_s = float(breaker_cooldown_s)
        self._balance_cache: tuple[float | None, float] | None = None
        self._breaker_until: float = 0.0
        self._fast_503_streak: int = 0
        self._last_sessions: tuple[set[str], float] | None = None
        self.transport = transport
        self._configure_shapes()

    def _configure_shapes(self) -> None:
        for model, (ram, disk, rate) in self.shapes.items():
            validate_number(f"Colab {model} ram_gb", ram)
            validate_number(f"Colab {model} disk_gb", disk)
            validate_number(f"Colab {model} rate_per_hour", rate, allow_zero=True)
            if not self.high_mem or model.lower() in self.fixed_ram:
                continue
            if model.upper() == "A100":
                self.shapes[model] = (max(ram, 167.1), disk, rate)
            elif model.upper() == "T4":
                self.shapes[model] = (max(ram, 51), disk, 1.27 if rate == SHAPES["T4"][2] else rate)

    @property
    def active_transport(self) -> str:
        return "cli"

    def usage(self) -> float | None:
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
        return self._catalog(self._fresh_balance(refresh=True)) if self.shapes else []

    def fresh_offers(self, needs: HardwareNeeds) -> list[Offer]:
        return self._catalog(self.snapshot(allow_stale=False)) if self.shapes else []

    def _catalog(self, balance: float | None) -> list[Offer]:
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
        ]

    def snapshot(self, *, allow_stale: bool = True) -> float | None:
        now_m = time.monotonic()
        try:
            bal = self.usage()
        except (ValueError, OSError, subprocess.SubprocessError):
            return self._cached_balance() if allow_stale else None
        self._balance_cache = (bal, now_m)
        return bal

    def _fresh_balance(self, *, refresh: bool) -> float | None:
        # A reporting snapshot can tolerate stale data. Admission cannot.
        cached = self._balance_cache
        if cached is not None and time.monotonic() - cached[1] < self.usage_cache_ttl_s:
            return cached[0]
        return self.snapshot(allow_stale=False) if refresh else None

    def _cached_balance(self) -> float | None:
        if self._balance_cache is None:
            return None
        balance, at = self._balance_cache
        if time.monotonic() - at >= max(self.usage_cache_ttl_s * 3, 120.0):
            return None
        return balance

    def sessions(self, timeout: float | None = None) -> set[str]:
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
        names: set[str] = set()
        endpoints: dict[str, str] = {}
        expected: int | None = None
        rows = 0
        for line in output.splitlines():
            line = re.sub(r"(?i)^\s*\[colab\]\s*", "", line).strip()
            if not line:
                continue
            if match := re.fullmatch(r"(?i)active sessions(?:\s*\((\d+)\))?:?", line):
                if rows or expected is not None:
                    raise OSError("conflicting Colab sessions reports")
                expected = int(match[1]) if match[1] is not None else None
                continue
            if re.fullmatch(r"(?i)no (?:[\w-]+ )*sessions(?: found(?: on server)?)?\.?", line):
                if rows or expected:
                    raise OSError("conflicting Colab sessions reports")
                expected = 0
                continue
            rows += 1
            row = re.match(r"\[([^\]\s]+)\][ \t]+(\S+)", line)
            if row and row[1].lower() not in {"error", "warning", "warn", "fatal", "info", "debug"}:
                name, endpoint = row.groups()
                if name == "?":
                    names.add("?" + endpoint)
                if not name.startswith("orch-"):
                    continue
                did = name[5:]
                endpoints[did] = endpoint
            elif line.startswith("orch-"):
                did = line[5:]
            else:
                raise OSError("unrecognized Colab sessions output")
            if did in names or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", did):
                raise OSError("invalid or duplicate Colab session name")
            names.add(did)
        if (expected is not None and expected != rows) or (output and not rows and expected is None):
            raise OSError("incomplete Colab sessions report")
        for did in names:
            if did.startswith("?"):
                continue
            device = lease(self.root, did)
            if (device / "1").is_dir() and not (device / "observed").exists():
                (device / "observed").touch()
            if did in endpoints:
                for slot in slots(self.root, did):
                    write_marker(slot / "endpoint", endpoints[did])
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

    @contextmanager
    def _ssh_attempt(
        self,
        did: str,
        delay: int,
        deadline: float | None,
        cancelled: Callable[[], bool] | None,
    ) -> Iterator[float]:
        # Back off outside the lock. Proxy-mode can implicitly create a CPU VM
        # if a local release stops the session between preflight and SSH.
        wait = self.transport_timeout(did, delay, deadline, cancelled)
        with slot_lock(lease(self.root, did), timeout=wait):
            timeout = self.transport_timeout(did, 0, deadline, cancelled)
            if did not in self.sessions(timeout=timeout):
                raise OSError(f"Colab session orch-{did} absent; refusing SSH proxy-mode")
            yield self.transport_timeout(did, 0, deadline, cancelled)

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
            visibility_until=min(stop_by, create_by + 120, time.time() + self.pending_verify_timeout_s),
        )
        if not new:
            return EnsureResult(name, spec.offer)
        if reuse_device:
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
        # An in-flight RPC or bootstrap may legitimately outlast the shorter
        # visibility window for an ambiguous response. Bound both by create_by.
        write_marker(slot / "starting", str(min(create_by, stop_by)))
        try:
            if not reuse_device:
                self._create(slot, spec.offer.hardware, min(create_by, stop_by))
            # The provider already acknowledged creation. Keep that evidence even
            # if binding or bootstrap fails and the master has not seen the ACK.
            with slot_lock(slot.parent):
                (slot.parent / "released").unlink(missing_ok=True)
                (slot / "created").touch()
                (slot / "pending").unlink(missing_ok=True)
            # Return a late handle to the master so it can fence late inventory
            # and own the release, even after a previous proof of absence.
            if not (slot.parent / "release").exists():
                self._bootstrap(slot, spec, create_by, stop_by)
                with slot_lock(slot.parent):
                    mark(slot, name)
        finally:
            (slot / "starting").unlink(missing_ok=True)
        return EnsureResult(name, spec.offer)

    def _create_timeout(self, slot: Path, deadline: float) -> float:
        try:
            self.transport_timeout(slot.parent.name, 0, deadline)
        except OSError as exc:
            self._mark_refusal(slot, True)
            raise CapacityUnavailable(str(exc)) from exc
        now = time.time()
        if now < self._breaker_until:
            self._mark_refusal(slot, True)
            raise ProviderRateLimited(
                "account circuit breaker open", retry_after_s=max(1.0, self._breaker_until - now)
            )
        if now >= deadline:
            self._mark_refusal(slot, True)
            raise CapacityUnavailable("deadline expired")
        return min(self.timeout, deadline - now)

    def _create(self, slot: Path, model: str, deadline: float) -> None:
        did = slot.parent.name
        name = "orch-" + did
        cmd = [*self.command, "new", "-s", name]
        if model.lower() != "cpu":
            cmd.extend(["--tpu" if model.lower().startswith(TPU_PREFIXES) else "--gpu", model])
        if self.high_mem and model.lower() not in self.fixed_ram:
            cmd.append("--high-mem")
        assign_env = {
            "COLAB_CLI_ASSIGN_RETRIES": "0",
            "COLAB_CLI_REQUEST_TIMEOUT": str(self.assign_request_timeout_s),
        }
        wait = min(self.control_timeout_s, self._create_timeout(slot, deadline))
        try:
            with slot_lock(self._flight_lock, timeout=wait):
                timeout = self._create_timeout(slot, deadline)
                baseline_anon: set[str] | None = None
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
                # The preflight itself can overlap a stop, cancellation or deadline.
                if baseline_anon is not None:
                    write_marker(slot / "baseline", "\n".join(sorted(baseline_anon)))
                timeout = self._create_timeout(slot, deadline)
                call_start = time.monotonic()
                try:
                    result = invoke("colab", self.runner, cmd, timeout=timeout, env=assign_env)
                except (OSError, subprocess.SubprocessError) as exc:
                    (slot / "uncertain").touch()
                    raise PendingVerify(
                        name, detail=redact(f"{type(exc).__name__}: {exc}")[:512]
                    ) from exc
                call_elapsed = time.monotonic() - call_start
                if result.returncode:
                    (slot / "uncertain").touch()
                    self._classify_create_failure(did, name, slot, result, call_elapsed, baseline_anon)
                self._fast_503_streak = 0
                self._last_sessions = None
        except TimeoutError as exc:
            self._mark_refusal(slot, True)
            raise AccountConcurrencyBusy("Colab account lock timed out") from exc

    def _bootstrap(self, slot: Path, spec: EnsureSpec, create_by: float, stop_by: float) -> None:
        name = "orch-" + slot.parent.name
        if time.time() >= min(create_by, stop_by):
            raise BootstrapFailed("Colab bootstrap deadline expired")
        if spec.bind_access is not None:
            try:
                spec = replace(spec, access_plan=spec.bind_access(), bind_access=None)
            except Exception as exc:
                detail = redact(f"lazy bind failed: {type(exc).__name__}: {exc}")[:512]
                raise BootstrapFailed(detail) from exc
        for attempt in range(2):
            try:
                self.start(slot, spec, stop_by, create_by=create_by)
                return
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                # Losing the SSH acknowledgement does not prove the agent failed.
                detail = redact(f"{type(exc).__name__}: {exc}")[:512]
                try:
                    state = self.state(slot)
                except (OSError, subprocess.SubprocessError):
                    (slot / "uncertain").touch()
                    raise PendingVerify(name, detail=detail) from exc
                if state in ("running", "finished"):
                    return
                if (
                    attempt == 0
                    and state == "unstarted"
                    and slot.name == "1"
                    and time.time() < min(create_by, stop_by)
                    and not (slot.parent / "release").exists()
                ):
                    continue
                raise BootstrapFailed(detail) from exc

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
            r"\b(?:created|assigned|endpoint|polling|connected|started)\b",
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

    def send_control(self, device_lease_id: str, generation: int, payload: dict[str, Any]) -> None:
        super().send_control(device_lease_id, generation, payload)

    def connection(self, did: str) -> tuple[list[str], str]:
        name = "orch-" + did
        command = subprocess.list2cmdline(self.command) if os.name == "nt" else shlex.join(self.command)
        return [
            *build_ssh_args(self.remote, accept_new=True),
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
        balance = self._fresh_balance(refresh=False)
        rows = []
        for did in sessions - {s.parent.name for s in known}:
            if not did.startswith("?") and device_lease_id in (None, did):
                rows.append(InspectResult(did, "orch-" + did, "running", balance=balance))
        for slot in known:
            did = slot.parent.name
            status = "running"
            starting = pending(slot, "starting")
            if did in sessions and (slot.parent / "release").exists():
                # A late provider handle must remain visible for master cleanup.
                status = "lost"
            elif not (slot / "active").exists() and (
                starting or (not (slot / "uncertain").exists() and pending(slot))
            ):
                if int(slot.name) == 1:
                    continue
                status = "unknown"
            elif (
                did in sessions
                and int(slot.name) == 1
                and not (slot / "active").exists()
                and not (slot / "created").exists()
            ):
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
                return self._release(d, backend_ref)
            except (OSError, subprocess.SubprocessError):
                return ReleaseResult(False, warning="Colab release could not be verified")

    @staticmethod
    def _baseline(slot: Path) -> set[str] | None:
        for name in ("baseline", "baseline_unknowns"):
            try:
                return set((slot / name).read_text().splitlines())
            except FileNotFoundError:
                continue
        return None

    def _release(self, d: Path, backend_ref: str | None) -> ReleaseResult:
        did = d.name
        (d / "release").touch()
        known = slots(self.root, did)
        # A live assignment can outlast the shorter ambiguity window. A stale
        # starting marker from a crashed creator expires at its own deadline.
        starting = any(pending(s, "starting") for s in known)
        endpoints = {p.read_text() for p in d.glob("*/endpoint")}
        first = d / "1"
        rejected, observed = first / "rejected", d / "observed"
        confirmed = bool(
            backend_ref or endpoints or (first / "created").exists() or (first / "active").exists()
        )
        if confirmed:
            observed.touch()
        uncertain = (first / "uncertain").exists()
        baseline = self._baseline(first)
        # Even an in-flight new can have a visible VM before the creator has
        # written any outcome marker. Stop may erase the only evidence.
        # If pre-stop inventory fails, still attempt named stop before verifying.
        before: set[str] | None = None
        try:
            before = self.sessions()
        except (OSError, subprocess.SubprocessError):
            before = None
        before_unknowns: set[str] = set()
        if before is not None:
            if did in before:
                confirmed = True
                observed.touch()
                endpoints.update(p.read_text() for p in d.glob("*/endpoint"))
            elif baseline is not None:
                before_unknowns = {s[1:] for s in before if s.startswith("?")} - baseline
        # A crash after preflight can leave a baseline without an uncertain marker.
        expired = (
            not starting
            and not pending(first)
            and (baseline is not None or (uncertain and (first / "pending").exists()))
        )
        if (
            before is not None
            and rejected.exists()
            and not uncertain
            and not starting
            and not any(pending(s) for s in known)
            and {s[1:] for s in before if s.startswith("?")} <= (baseline or set())
            and not observed.exists()
        ):
            (d / "released").touch()
            return ReleaseResult(True, balance=self._cached_balance(), never_created=True)
        try:
            stopped = invoke(
                "colab",
                self.runner,
                [*self.command, "stop", "-s", "orch-" + did],
                timeout=self.control_timeout_s,
            )
            failed = bool(stopped.returncode)
        except Exception:  # noqa: BLE001 - release must still verify absence via sessions
            failed = True
        if not failed:
            observed.touch()
        sessions = self.sessions()
        if did in sessions:
            observed.touch()
        anonymous = {s[1:] for s in sessions if s.startswith("?")}
        sibling_endpoints = {
            (sibling / "endpoint").read_text()
            for sibling in slots(self.root, None)
            if sibling.parent != d
            and (sibling / "active").exists()
            and (sibling / "endpoint").exists()
            and not (sibling.parent / "release").exists()
            and (self.is_active is None or self.is_active(sibling.parent.name))
        }
        # If an unattributed anonymous endpoint disappeared across our stop call,
        # treat stop as having observed/terminated a real VM even if its ACK was lost.
        if (before_unknowns - sibling_endpoints) - anonymous:
            observed.touch()
        if observed.exists():
            rejected.unlink(missing_ok=True)
        if did in sessions or endpoints & anonymous:
            return ReleaseResult(False, balance=self.snapshot(), warning="Colab stop not confirmed")
        if failed or not endpoints or any((s / "uncertain").exists() for s in known):
            if expired and not confirmed and baseline is not None:
                # A prior stop ACK precludes a refund, but does not make a
                # pre-existing anonymous endpoint part of this assignment.
                anonymous.difference_update(baseline)
            anonymous.difference_update(sibling_endpoints)
            if anonymous:
                return ReleaseResult(
                    False,
                    balance=self.snapshot(),
                    warning="Unattributed Colab endpoint(s): " + ", ".join(sorted(anonymous)),
                )
        # Stop success rules out a refund, but cannot by itself shorten the
        # visibility window for an assignment that has yet to appear.
        if confirmed:
            for slot in known:
                (slot / "pending").unlink(missing_ok=True)
        if starting or any(pending(s) for s in known):
            return ReleaseResult(False, balance=self._cached_balance())
        (d / "released").touch()
        never_created = (rejected.exists() or expired) and not observed.exists()
        return ReleaseResult(True, balance=self.snapshot(), never_created=never_created)
