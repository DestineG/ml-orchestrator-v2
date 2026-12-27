"""Wire values are plain JSON. Only the supervisor receives an EnsureSpec."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self

type Json = dict[str, Any]
type LifecycleMode = Literal["free_attached", "paid_attached", "paid_ephemeral"]
STRICT_DEADLINE_SQL = "(ownership!='attached' OR billing_unit!='NONE' OR rate_per_hour>0)"
MAX_RECEIPT_GRACE_S = 120


def classify_lifecycle(ownership: str, billing_unit: str, rate_per_hour: float) -> LifecycleMode:
    if ownership != "attached":
        return "paid_ephemeral"
    if billing_unit != "NONE" or rate_per_hour > 0:
        return "paid_attached"
    return "free_attached"


def is_strict_deadline(row: Mapping[str, Any]) -> bool:
    return (
        classify_lifecycle(row["ownership"], row["billing_unit"], row["rate_per_hour"])
        != "free_attached"
    )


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

    def __init__(
        self,
        *args: Any,
        subcode: str = "POOL_EMPTY",
        scope: str = "hardware",
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(*args)
        self.subcode = subcode
        self.scope = scope
        self.retry_after_s = retry_after_s


class AccountConcurrencyBusy(CapacityBusy):
    """Provider account-level concurrency or assignment limit reached."""

    def __init__(
        self,
        *args: Any,
        subcode: str = "CONCURRENCY",
        retry_after_s: float | None = 30.0,
    ) -> None:
        super().__init__(*args, subcode=subcode, scope="account", retry_after_s=retry_after_s)


class HardwareIneligible(CapacityUnavailable):
    """Requested hardware is not eligible for the current account."""

    code = "HARDWARE_INELIGIBLE"
    retryable = False


class ProviderRateLimited(CapacityBusy):
    """Provider rate limit or anti-ban circuit breaker triggered."""

    code = "PROVIDER_RATE_LIMITED"

    def __init__(
        self,
        *args: Any,
        subcode: str = "RATE_LIMITED",
        retry_after_s: float | None = 900.0,
    ) -> None:
        super().__init__(*args, subcode=subcode, scope="account", retry_after_s=retry_after_s)


class ProviderAuthError(OrchError):
    """Provider authentication/authorization failed."""

    code = "PROVIDER_AUTH_ERROR"
    retryable = False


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


class BootstrapFailed(OrchError):
    """A known instance failed to start its supervisor and needs immediate teardown."""

    code = "BOOTSTRAP_FAILED"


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
    lazy_storage_bind: bool = False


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


def _check_cuda(value: object) -> None:
    if value is not None and (type(value) is not int or value <= 0):
        raise OrchError("cuda_v_from must be a positive integer (e.g. 128 for CUDA 12.8)")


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
class HardwareStage:
    after_s: float
    preferences: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.after_s) not in (int, float) or not 0 < self.after_s < float("inf"):
            raise OrchError("stage after_s must be a positive finite number")
        if (
            not isinstance(self.preferences, (tuple, list))
            or not self.preferences
            or not all(isinstance(p, str) and p for p in self.preferences)
        ):
            raise OrchError("stage preferences must be a non-empty list of hardware names")
        if isinstance(self.preferences, list):
            object.__setattr__(self, "preferences", tuple(self.preferences))


@dataclass(frozen=True)
class HardwareNeeds:
    preferences: tuple[str, ...] = ()
    ram_gb: float = 0
    disk_gb: float = 0
    fallback_stages: tuple[HardwareStage, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.preferences, list):
            object.__setattr__(self, "preferences", tuple(self.preferences))
        if isinstance(self.fallback_stages, list):
            object.__setattr__(self, "fallback_stages", tuple(self.fallback_stages))
        if self.fallback_stages:
            if not self.preferences:
                raise OrchError("fallback_stages require non-empty base preferences")
            if len(self.fallback_stages) > 8:
                raise OrchError("at most 8 fallback_stages are allowed")
            prev = 0.0
            for stage in self.fallback_stages:
                if not isinstance(stage, HardwareStage):
                    raise OrchError("invalid fallback_stages entry")
                if stage.after_s <= prev:
                    raise OrchError("fallback_stages after_s must be strictly increasing")
                prev = stage.after_s

    def effective(self, elapsed_s: float) -> Self:
        if not self.fallback_stages:
            return self
        ordered = list(self.preferences)
        for stage in self.fallback_stages:
            if stage.after_s <= elapsed_s:
                for hw in stage.preferences:
                    if hw not in ordered:
                        ordered.append(hw)
        return type(self)(
            preferences=tuple(ordered),
            ram_gb=self.ram_gb,
            disk_gb=self.disk_gb,
            fallback_stages=self.fallback_stages,
        )

    def next_stage_after(self, elapsed_s: float) -> float | None:
        for stage in self.fallback_stages:
            if stage.after_s > elapsed_s:
                return stage.after_s
        return None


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
    auto_extend_s: float = 0.0
    auto_extend_max_s: float = 0.0
    auto_extend_lead_s: float = 300.0
    image_uuid: str | None = None
    save_image_name: str | None = None
    cuda_v_from: int | None = None

    def __post_init__(self) -> None:
        _check_cuda(self.cuda_v_from)
        if self.image_uuid is not None and (
            not isinstance(self.image_uuid, str) or not self.image_uuid.strip()
        ):
            raise OrchError("invalid image_uuid")
        if self.save_image_name is not None and (
            not isinstance(self.save_image_name, str) or not self.save_image_name.strip()
        ):
            raise OrchError("invalid save_image_name")
        if self.auto_resume not in ("off", "infra", "progress"):
            raise OrchError("invalid auto_resume")
        if self.acquire_timeout_s is not None:
            check_timeout(self.acquire_timeout_s)
        if (
            type(self.auto_extend_s) not in (int, float)
            or not 0 <= self.auto_extend_s < float("inf")
            or type(self.auto_extend_max_s) not in (int, float)
            or not 0 <= self.auto_extend_max_s < float("inf")
            or type(self.auto_extend_lead_s) not in (int, float)
            or not 0 < self.auto_extend_lead_s < float("inf")
        ):
            raise OrchError("invalid auto_extend settings")
        if self.auto_extend_s > 0 and self.auto_extend_max_s <= 0:
            raise OrchError("auto_extend_s requires a positive finite auto_extend_max_s cap")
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
        _check_cuda(data.get("cuda_v_from"))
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
        for key in ("image_uuid", "save_image_name"):
            value = data.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise OrchError(f"invalid {key}")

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
        raw_needs_val = data.get("needs", {})
        if not isinstance(raw_needs_val, dict):
            raise OrchError("needs must be a mapping")
        raw_needs = dict(raw_needs_val)
        if "fallback_stages" in raw_needs:
            raw_stages = raw_needs["fallback_stages"]
            if not isinstance(raw_stages, (list, tuple)):
                raise OrchError("fallback_stages must be a list of stage objects")
            parsed_stages: list[HardwareStage] = []
            for s in raw_stages:
                if isinstance(s, HardwareStage):
                    parsed_stages.append(s)
                elif isinstance(s, dict):
                    try:
                        parsed_stages.append(HardwareStage(**s))
                    except TypeError as exc:
                        raise OrchError("invalid fallback_stages entry") from exc
                else:
                    raise OrchError("invalid fallback_stages entry")
            raw_needs["fallback_stages"] = tuple(parsed_stages)
        values["needs"] = HardwareNeeds(**raw_needs)
        return cls(**values)


_SPEED_TIERS = {
    "CPU": 0,
    "T4": 2,
    "L4": 3,
    "A100": 4,
    "G4": 5,
    "H100": 6,
    "3090-48G": 2,
    "4080S-32G": 3,
    "4090D": 3,
    "4090-48G": 4,
    "5090-32G": 5,
    "PRO6000": 6,
    "H800": 7,
}


def default_speed_rank(hardware: str, ram_gb: float) -> float:
    # Hardware tier dominates RAM, with stable ordering for equal offers.
    return _SPEED_TIERS.get(hardware.upper(), 1) * 10000 + min(ram_gb, 9999)


def validate_billing_account_id(value: object) -> None:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError("invalid billing_account_id")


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
    # A static estimate is an opening balance for the lifetime of this ledger.
    balance_refreshable: bool = True
    # Preserve the opening estimate separately when merging live sibling quotes.
    wallet_opening_balance: float | None = None
    # Include live targets even when their hardware was filtered out.
    wallet_live_providers: tuple[str, ...] = ()

    @property
    def lifecycle(self) -> LifecycleMode:
        return classify_lifecycle(self.ownership, self.billing_unit, self.rate_per_hour)


@dataclass(frozen=True)
class EnsureSpec:
    offer: Offer
    task: TaskSpec
    fence: str
    access_plan: Json = field(default_factory=dict, repr=False)
    diag_level: str = "info"
    bind_access: Callable[[], Json] | None = field(default=None, repr=False)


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
