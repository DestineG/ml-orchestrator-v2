"""Wire values are plain JSON. Only the supervisor receives an EnsureSpec."""

from dataclasses import dataclass, field
from typing import Any, Self

type Json = dict[str, Any]
MAX_RECEIPT_GRACE_S = 120


class OrchError(Exception):
    code = "INVALID_REQUEST"
    retryable = False
    hint = "Check the request arguments and identifiers."


class IdempotencyConflict(OrchError):
    code = "IDEMPOTENCY_CONFLICT"
    hint = "Use the original specification or a new request key."


class CapacityUnavailable(OrchError):
    code = "CAPACITY_UNAVAILABLE"
    retryable = True
    hint = "Retry later or allow another hardware model."


class CapacityBusy(CapacityUnavailable):
    """Temporary rejection. A clean release is still required before fallback."""


class WarmDeviceUnavailable(CapacityUnavailable):
    code = "WARM_DEVICE_UNAVAILABLE"
    hint = "Wait for a compatible warm device or use reuse_policy=prefer."


class WarmHandoffUnstarted(OrchError):
    """A remote abort fence proved no trainer ran for this generation."""


@dataclass(frozen=True)
class HealthResult:
    healthy: bool
    reason: str | None = None
    free_disk_gb: float | None = None
    gpu_ok: bool | None = None
    checked_at: float | None = None


class PendingVerify(OrchError):
    code = "PENDING_VERIFY"

    def __init__(self, *args: Any, detail: str = "") -> None:
        super().__init__(*args)
        self.detail = detail


class NoCompatibleAccess(OrchError):
    code = "NO_COMPATIBLE_ACCESS"


@dataclass(frozen=True)
class ComputeCapabilities:
    protocols: frozenset[str] = frozenset({"http", "gdrive", "posix"})
    network_zones: frozenset[str] = frozenset({"internet"})
    mounted_volumes: frozenset[str] = frozenset()
    deadline_mode: str = "agent"


class ReadOnlyViolationError(OrchError):
    code = "READ_ONLY_VIOLATION"


class BudgetExceeded(OrchError):
    code = "BUDGET_EXCEEDED"
    hint = "Reduce the duration or choose a lower-cost offer."


class BalanceBelowFloor(BudgetExceeded):
    code = "BALANCE_BELOW_FLOOR"
    hint = "Check the available balance and the grant's minimum balance."


class ConcurrencyLimit(BudgetExceeded):
    code = "CONCURRENCY_LIMIT"
    retryable = True
    hint = "Wait for a device to be released."


class StaleLease(OrchError):
    code = "TOKEN_REVOKED_OR_STALE_GEN"


@dataclass(frozen=True)
class Budget:
    max_total: float | None = None
    min_balance: float | None = None


def check_timeout(seconds: float) -> None:
    if type(seconds) not in (int, float) or not 0 <= seconds < float("inf"):
        raise OrchError("invalid acquisition timeout")


type HardwareList = tuple[str, ...] | list[str]


@dataclass(frozen=True, kw_only=True)
class GrantPolicy:
    allowed_hardware: HardwareList | dict[str, HardwareList] = ()
    max_duration_s: float | None = None
    max_handoff_s: float = 900.0
    allow_reuse: bool = True
    allow_extension: bool = True
    allow_auto_resume: bool = True
    hardware_demote_threshold: int = 2
    hardware_demote_ttl_s: float = 3600.0
    default_prefer: str = "speed"
    default_acquire_timeout_s: float = 0.0

    def __post_init__(self) -> None:
        check_timeout(self.default_acquire_timeout_s)
        allowed = self.allowed_hardware
        for models in allowed.values() if isinstance(allowed, dict) else (allowed,):
            if not isinstance(models, (list, tuple)) or not all(
                isinstance(m, str) and m for m in models
            ):
                raise OrchError("invalid hardware allowlist")
        if (
            self.default_prefer not in ("speed", "cost")
            or type(self.allow_reuse) is not bool
            or type(self.allow_extension) is not bool
            or type(self.allow_auto_resume) is not bool
            or type(self.hardware_demote_threshold) is not int
            or self.hardware_demote_threshold < 0
            or type(self.hardware_demote_ttl_s) not in (int, float)
            or not 0 < self.hardware_demote_ttl_s < float("inf")
        ):
            raise OrchError("invalid grant policy")
        if self.max_duration_s is not None and not 0 < self.max_duration_s < float("inf"):
            raise OrchError("invalid duration limit")
        if not 0 <= self.max_handoff_s < float("inf"):
            raise OrchError("invalid handoff limit")

    def permits(self, provider: str, model: str) -> bool:
        allowed = self.allowed_hardware
        # An empty policy is unrestricted. A nonempty map is a closed allowlist:
        # omitted providers and explicitly empty entries authorize no hardware.
        if not allowed:
            return True
        return model in (allowed.get(provider, ()) if isinstance(allowed, dict) else allowed)

    def check_window(self, window: float) -> None:
        if not 0 <= window <= self.max_handoff_s or (window and not self.allow_reuse):
            raise OrchError("handoff exceeds grant policy")

    def check_duration(self, seconds: float) -> None:
        if self.max_duration_s is not None and seconds > self.max_duration_s:
            raise OrchError("duration exceeds grant policy")


@dataclass(frozen=True)
class Grant(GrantPolicy):
    grant_id: str
    allowed_compute: tuple[str, ...] = ("local",)
    readonly_roots: tuple[str, ...] = ()
    managed_output_prefix: str = "runs"
    budgets: dict[str, Budget] | None = None
    max_concurrent_devices: int = 2
    max_retries_per_run: int = 3
    expires_at: float | None = None


@dataclass(frozen=True)
class HardwareNeeds:
    preferences: tuple[str, ...] = ()
    ram_gb: float = 0
    disk_gb: float = 0


@dataclass(frozen=True)
class TaskSpec:
    command: tuple[str, ...]
    code: str | None = None
    inputs: tuple[str, ...] = ()
    resume_from: str | None = None
    required_outputs: tuple[str, ...] = ()
    needs: HardwareNeeds = HardwareNeeds()
    duration_s: float = 3600
    create_timeout_s: float = 30
    keep_warm_s: float = 0
    stall_timeout_s: float = 120
    heartbeat_timeout_s: float | None = None
    graceful_stop_s: float | None = None
    receipt_grace_s: float = 15
    env: dict[str, str] = field(default_factory=dict)
    input_stall_s: float = 120.0
    final_ckpt_grace_s: float = 30.0
    download_workers: int = 4
    retry_backoff_s: tuple[float, ...] = (1, 2, 4, 8, 16)
    heartbeat_interval_s: float = 15.0
    checkpoint_keep: int = 3
    input_roots: tuple[str, ...] = ()
    prefer: str | None = None
    reuse_policy: str = "never"
    input_cache: str = "auto"
    input_cache_max_bytes: int | None = None
    code_root: str | None = None
    code_refs: tuple[str, ...] | None = None
    acquire_timeout_s: float | None = None
    auto_resume: str = "off"

    def __post_init__(self) -> None:
        if self.auto_resume not in ("off", "infra", "progress"):
            raise OrchError("invalid auto_resume")
        if self.acquire_timeout_s is not None:
            check_timeout(self.acquire_timeout_s)
        if type(self.download_workers) is not int or not 1 <= self.download_workers <= 16:
            raise OrchError("download_workers must be in 1..16")
        if not 0 <= self.final_ckpt_grace_s < float("inf"):
            raise OrchError("invalid checkpoint grace")
        if (
            not isinstance(self.retry_backoff_s, (tuple, list))
            or len(self.retry_backoff_s) > 16
            or any(
                type(delay) not in (int, float) or not 0 <= delay < float("inf")
                for delay in self.retry_backoff_s
            )
        ):
            raise OrchError("invalid retry backoff")
        if self.reuse_policy not in ("never", "prefer", "require"):
            raise OrchError("invalid reuse_policy")
        if self.input_cache not in ("auto", "verify", "off") or (
            self.input_cache_max_bytes is not None
            and (type(self.input_cache_max_bytes) is not int or self.input_cache_max_bytes < 0)
        ):
            raise OrchError("invalid input cache settings")
        if self.code_root is not None and (self.code is not None or not self.code_root):
            raise OrchError("code and code_root are mutually exclusive")
        if self.code_refs is not None and not self.code_root:
            raise OrchError("code_refs require code_root")
        if type(self.checkpoint_keep) is not int or self.checkpoint_keep < 1:
            raise OrchError("checkpoint_keep must be a positive integer")
        if not (0 < self.input_stall_s < float("inf") and 0 < self.heartbeat_interval_s < float("inf")):
            raise OrchError("invalid transfer or heartbeat interval")

    @staticmethod
    def validate_fields(data: Json) -> None:
        for field_name in ("command", "inputs", "required_outputs", "input_roots", "deps"):
            args = data.get(field_name, ())
            if not isinstance(args, (list, tuple)) or not all(isinstance(a, str) for a in args):
                raise OrchError(f"{field_name} must be an array of strings")
        env = data.get("env", {})
        if not isinstance(env, dict) or not all(isinstance(v, str) for v in env.values()):
            raise OrchError("env must map names to strings")
        if data.get("code") is not None and data.get("code_root") is not None:
            raise OrchError("code and code_root are mutually exclusive")
        for key in ("code", "code_root", "resume_from"):
            value = data.get(key)
            if value is not None and (not isinstance(value, str) or not value):
                raise OrchError(f"{key} must be a path or artifact reference")

    @classmethod
    def parse(cls, data: Json) -> Self:
        cls.validate_fields(data)
        values = data.copy()
        values["input_roots"] = tuple(data.get("input_roots", ()))
        if data.get("code_refs") is not None:
            refs = data["code_refs"]
            if not isinstance(refs, (list, tuple)) or not all(
                isinstance(r, str) and r.startswith("ref:") for r in refs
            ):
                raise OrchError("invalid code tree references")
            values["code_refs"] = tuple(refs)
        if isinstance(values.get("retry_backoff_s"), list):
            values["retry_backoff_s"] = tuple(values["retry_backoff_s"])
        values["needs"] = HardwareNeeds(**data.get("needs", {}))
        return cls(**values)


@dataclass(frozen=True)
class Offer:
    provider_id: str
    hardware: str
    ram_gb: float
    disk_gb: float
    billing_unit: str = "NONE"
    rate_per_hour: float = 0
    account_balance: float | None = None
    ownership: str = "attached"
    reusable: bool = True
    isolation: str = "process_group"
    warnings: tuple[str, ...] = ()
    billing_account_id: str | None = None
    speed_rank: float = 0.0


@dataclass(frozen=True)
class EnsureSpec:
    offer: Offer
    task: TaskSpec
    fence: str
    access_plan: Json = field(default_factory=dict, repr=False)
    diag_level: str = "info"


@dataclass(frozen=True)
class EnsureResult:
    backend_ref: str
    offer: Offer


@dataclass(frozen=True)
class InspectResult:
    device_lease_id: str
    backend_ref: str
    state: str
    actual_cost: float | None = None
    balance: float | None = None
    generation: int | None = None
    agent_alive: bool = False


@dataclass(frozen=True)
class ReleaseResult:
    clean: bool
    actual_cost: float | None = None
    balance: float | None = None
    warning: str | None = None
    never_created: bool = False


@dataclass(frozen=True)
class ObjectMeta:
    uri: str
    size_bytes: int
    sha256: str = ""
    md5: str = ""
    file_id: str = ""
    etag: str = ""


@dataclass(frozen=True)
class ListPage:
    objects: list[ObjectMeta]
    cursor: str | None = None


def envelope(data: Any = None, error: Json | None = None, truncated: bool = False) -> Json:
    return {"v": 1, "ok": error is None, "data": data, "error": error, "truncated": truncated}
