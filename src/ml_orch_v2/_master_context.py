"""State and cross-domain operations shared by the three LocalMaster mixins."""

import sqlite3
import threading
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Protocol

from .adapters.registry import StorageRegistry
from .db import Database
from .diagnostics import Diagnostics
from .planning import WalletQuotes
from .protocols import ComputeAdapter, StorageService
from .types import ComputeCapabilities, HealthResult, Json, TaskSpec


class SyncFn(Protocol):
    def __call__(
        self,
        db: Database,
        stores: StorageRegistry,
        d: Json,
        diag: Diagnostics,
        /,
        *,
        clock: Callable[[], float],
    ) -> bool: ...


class MasterContext(Protocol):
    """Only dependencies crossing a mixin boundary belong here."""

    db: Database
    diag: Diagnostics
    compute: dict[str, ComputeAdapter]
    storage: StorageRegistry
    storages: dict[str, StorageService]
    root: Path
    clock: Callable[[], float]
    uniform: Callable[[float, float], float]
    heartbeat_timeout_s: float
    disk_floor: float | None
    drive_refresh_lead_s: float
    drive_refresh_interval_s: float
    poll_interval_s: float
    _wallets: WalletQuotes
    _maintenance_lock: threading.Lock
    _servicing: set[tuple[str, bool]]
    _releasing: dict[str, int]
    _outage_devices: set[tuple[str, int]]

    @property
    def _sync_fn(self) -> SyncFn: ...
    def leases(self, grant_id: str | None = None) -> list[Json]: ...
    def prepare(self, data: Json, grant_id: str) -> Json: ...
    def files(self, grant: Json, spec: TaskSpec) -> tuple[Json, ...]: ...
    def preflight_access(
        self, grant: Json, files: tuple[Json, ...], caps: ComputeCapabilities
    ) -> None: ...
    def _bind_and_record_expiries(
        self,
        grant: Json,
        files: tuple[Json, ...],
        tid: str,
        stop: float,
        spec: TaskSpec,
        caps: ComputeCapabilities,
        did: str,
        gen: int,
    ) -> Json: ...
    def status(self, run: str) -> Json: ...
    def _unbound(self, run: str) -> bool: ...

    @staticmethod
    def _retry_usage(c: sqlite3.Connection, root: str, current: str | None = None) -> int: ...
    def advance_acquisition(self, run_id: str) -> Json: ...
    def evaluate_auto_resume(self, run: str, *, dispatch: bool = True) -> Json | None: ...
    def _check_deadline_warning(self, d: Json, now: float, *, auto_extend: bool = False) -> None: ...

    def activate(self, did: str, gen: int, backend: str, offer: Json, *, ack: bool = True) -> bool: ...
    def _control(self, did: str, gen: int) -> None: ...
    def refresh(self, d: Json, now: float) -> None: ...

    def _maintenance(self, *, initial_deadline: float | None = None) -> AbstractContextManager[None]: ...
    def _cancelled(self, did: str, gen: int, tid: str | None = None) -> bool: ...
    def _health(self, d: Json, deep: bool = False) -> HealthResult: ...
    @staticmethod
    def _record_health(c: sqlite3.Connection, did: str, h: HealthResult) -> None: ...
    def _unstarted(self, did: str, gen: int) -> bool: ...
    def _release_intent(
        self, c: sqlite3.Connection, d: sqlite3.Row, reason: str, busy: bool = False
    ) -> None: ...
    def _release_frozen(self, affected: set[tuple[str, int]]) -> None: ...
    def release(
        self,
        did: str,
        reason: str = "RELEASE",
        generation: int | None = None,
        *,
        deadline_at: float | None = None,
        busy: bool = False,
    ) -> bool: ...
