"""Scriptable ephemeral cloud. Normal allocations run the real standalone supervisor."""

import time
from dataclasses import replace
from pathlib import Path

from ..types import (
    CapacityBusy,
    EnsureResult,
    EnsureSpec,
    HardwareNeeds,
    HealthResult,
    InspectResult,
    Offer,
    PendingVerify,
    ReleaseResult,
)
from .compute_local import LocalProcessCompute


class MockCloudCompute(LocalProcessCompute):
    def __init__(
        self, root: Path, faults: dict[str, str] | None = None, *, unhealthy: set[str] | None = None
    ):
        super().__init__(root)
        self.unhealthy = unhealthy if unhealthy is not None else set()
        self.faults = faults or {}
        self.catalog = [
            Offer("mock", gpu, ram, 100, "CU", rate, 100, "ephemeral")
            for gpu, ram, rate in [("H100", 80, 5), ("A100", 40, 3), ("L4", 24, 1)]
        ]
        self.rejected: set[str] = set()
        self.pending: dict[str, float] = {}
        self.allocations: dict[str, str] = {}
        self.actual_cost: float | None = None

    def abort_unstarted(self, device_lease_id: str, generation: int) -> bool:
        if generation >= 2 and self.allocations.get(device_lease_id) == "unstarted":
            return True
        return super().abort_unstarted(device_lease_id, generation)

    def health_check(
        self,
        device_lease_id: str,
        *,
        hardware: str = "",
        min_free_disk_gb: float = 1.0,
        deadline: float | None = None,
        deep: bool = False,
    ) -> HealthResult:
        bad = device_lease_id in self.unhealthy or self.faults.get(hardware) == "unhealthy"
        return HealthResult(not bad, "UNHEALTHY" if bad else None, checked_at=time.time())

    def offers(self, needs: HardwareNeeds) -> list[Offer]:
        return self.catalog

    def ensure(
        self,
        device_lease_id: str,
        spec: EnsureSpec,
        create_by: float,
        stop_by: float,
        reuse_device: str | None = None,
    ) -> EnsureResult:
        fault = self.faults.get(spec.offer.hardware, "")
        if fault == "503":
            self.rejected.add(device_lease_id)
            raise CapacityBusy("503")
        if fault == "pending":
            self.pending[device_lease_id] = create_by
            raise PendingVerify()
        if fault in {"lost", "poweroff", "running", "oom"}:
            self.allocations[device_lease_id] = "lost" if fault == "poweroff" else fault
            return EnsureResult(device_lease_id, spec.offer)
        return super().ensure(device_lease_id, spec, create_by, stop_by, reuse_device)

    def send_control(self, did: str, gen: int, payload: dict[str, object]) -> None:
        if did not in self.allocations:
            super().send_control(did, gen, payload)

    def late_create(self, device: str) -> None:
        self.pending.pop(device, None)
        self.allocations[device] = "running"

    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]:
        return super().inspect(device_lease_id) + [
            InspectResult(d, d, s) for d, s in self.allocations.items() if device_lease_id in (None, d)
        ]

    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult:
        if time.time() < self.pending.get(device_lease_id, 0):
            return ReleaseResult(False)
        absent = (
            device_lease_id in self.pending or device_lease_id in self.rejected
        ) and device_lease_id not in self.allocations
        self.rejected.discard(device_lease_id)
        self.pending.pop(device_lease_id, None)
        self.allocations.pop(device_lease_id, None)
        return replace(
            super().release(device_lease_id, backend_ref),
            actual_cost=self.actual_cost,
            never_created=absent,
        )
