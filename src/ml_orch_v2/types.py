"""Wire values are plain JSON. Only the supervisor receives an EnsureSpec."""

from dataclasses import asdict, dataclass
from typing import Any, Self

type Json = dict[str, Any]


class OrchError(Exception):
    code = "INVALID_REQUEST"


class CapacityUnavailable(OrchError):
    code = "CAPACITY_UNAVAILABLE"


class PendingVerify(OrchError):
    code = "PENDING_VERIFY"


class ReadOnlyViolationError(OrchError):
    code = "READ_ONLY_VIOLATION"


class BudgetExceeded(OrchError):
    code = "BUDGET_EXCEEDED"


class StaleLease(OrchError):
    code = "TOKEN_REVOKED_OR_STALE_GEN"


@dataclass(frozen=True)
class Budget:
    max_total: float | None = None
    min_balance: float = 0


@dataclass(frozen=True)
class Grant:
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

    @classmethod
    def parse(cls, data: Json) -> Self:
        values = data.copy()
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
    account_balance: float = 0
    ownership: str = "attached"
    reusable: bool = True
    isolation: str = "process_group"


@dataclass(frozen=True)
class EnsureSpec:
    offer: Offer
    task: TaskSpec
    fence: str
    token: str
    proxy_url: str
    files: tuple[Json, ...] = ()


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


@dataclass(frozen=True)
class ReleaseResult:
    clean: bool
    actual_cost: float | None = None
    balance: float | None = None


@dataclass(frozen=True)
class ObjectMeta:
    uri: str
    size_bytes: int


@dataclass(frozen=True)
class PutResult(ObjectMeta):
    sha256: str

    def ref(self, kind: str) -> Json:
        return asdict(self) | {"kind": kind}


@dataclass(frozen=True)
class ListPage:
    objects: list[ObjectMeta]
    cursor: str | None = None


def envelope(data: Any = None, error: Json | None = None, truncated: bool = False) -> Json:
    return {"v": 1, "ok": error is None, "data": data, "error": error, "truncated": truncated}
