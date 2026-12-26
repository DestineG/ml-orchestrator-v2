"""Offer selection and budget checks. Read queries use the caller's snapshot."""

import json
import math
import sqlite3
import time
from collections.abc import Callable
from dataclasses import replace
from functools import partial

from .adapters.compute_autodl import AutoDLAdapter
from .protocols import ComputeAdapter, StorageService
from .types import (
    BalanceBelowFloor,
    BudgetExceeded,
    ConcurrencyLimit,
    GrantPolicy,
    HardwareNeeds,
    Json,
    NoCompatibleAccess,
    Offer,
    OrchError,
    TaskSpec,
    WarmDeviceUnavailable,
    default_speed_rank,
)

WARM = """SELECT d.*, json_extract(t.spec_json,'$.image_uuid') AS previous_image_uuid
    FROM device_leases d JOIN task_leases t USING(device_lease_id,generation)
    WHERE d.grant_id=? AND d.reusable AND d.phase='active' AND NOT d.release_requested
    AND d.keep_warm_until>? AND d.stop_by>=? AND t.phase='ended' AND t.token_revoked
    AND t.task_result IN ('succeeded','stopped','failed')"""
type Candidate = tuple[Offer, str | None, int | None]


def costs(
    conn: sqlite3.Connection,
    grant_id: str | None,
    unit: str,
    provider: str | None = None,
    *,
    now: float | None = None,
) -> tuple[float, float]:
    # Inventory can bind a UUID before activation. Without an actual spec,
    # retain the full reservation until attributed cost or non-creation is proven.
    actual, upper = conn.execute(
        """SELECT total(actual_cost) FILTER (WHERE device_released), total(CASE
        WHEN device_released AND (actual_cost IS NOT NULL OR creation_state='NEVER_CREATED') THEN 0
        ELSE max(CASE WHEN NOT device_released OR backend_ref IS NULL OR spec_actual_json IS NULL
                 THEN worst_case_cost ELSE 0 END,
                 rate_per_hour/3600 * (coalesce(CASE WHEN device_released THEN released_at END,?)-created_at)) END)
        FROM device_leases WHERE billing_unit=? AND (? IS NULL OR grant_id=?)
        AND (? IS NULL OR coalesce(nullif(json_extract(spec_requested_json,'$.billing_account_id'),''),provider_id)=?)""",
        (time.time() if now is None else now, unit, grant_id, grant_id, provider, provider),
    ).fetchone()
    return actual, upper


def admit(
    conn: sqlite3.Connection,
    grant: sqlite3.Row | Json,
    offer: Offer,
    seconds: float,
    *,
    now: float | None = None,
) -> float:
    unit = offer.billing_unit
    budget = json.loads(grant["budgets_json"]).get(unit)
    if budget is None and unit != "NONE":
        raise BudgetExceeded(unit)
    actual, upper = costs(conn, grant["grant_id"], unit, now=now)
    new = seconds / 3600 * offer.rate_per_hour
    limit = (budget or {}).get("max_total")
    floor = (budget or {}).get("min_balance")
    if limit is not None and actual + upper + new > limit:
        raise BudgetExceeded(unit)
    if unit != "NONE" and floor is not None:
        _, reserved = costs(conn, None, unit, offer.billing_account_id or offer.provider_id, now=now)
        balance = offer.account_balance
        if balance is None or not math.isfinite(balance) or balance - reserved - new < floor:
            raise BalanceBelowFloor(unit)
    return new


def policy(grant: Json | sqlite3.Row) -> GrantPolicy:
    return GrantPolicy(**json.loads(grant["policy_json"]))


def ranked(offer: Offer, needs: HardwareNeeds) -> Offer:
    rank = offer.speed_rank or default_speed_rank(offer.hardware, offer.ram_gb)
    warnings = offer.warnings
    if offer.disk_gb < 2 * needs.disk_gb:
        warnings = (*warnings, "DISK_HEADROOM_BELOW_2X")
    return replace(offer, speed_rank=rank, warnings=warnings)


def check_new(c: sqlite3.Connection, grant: sqlite3.Row, stop: float) -> None:
    if grant["status"] != "active" or (grant["expires_at"] is not None and stop > grant["expires_at"]):
        raise OrchError("inactive grant or grant expires before stop_by")
    count = c.execute(
        "SELECT count(*) FROM device_leases WHERE grant_id=? AND NOT device_released",
        (grant["grant_id"],),
    ).fetchone()[0]
    if count >= grant["max_concurrent_devices"]:
        raise ConcurrencyLimit("concurrency")


def offers_for(
    compute: dict[str, ComputeAdapter],
    target: StorageService,
    grant: Json,
    needs: HardwareNeeds,
    prefer: str | None,
    sources: tuple[StorageService, ...],
    warm: bool,
    task: TaskSpec | None = None,
) -> list[Offer]:
    limits = policy(grant)
    if prefer is None:
        prefer = limits.default_prefer
    if prefer not in ("speed", "cost"):
        raise OrchError("prefer must be speed or cost")
    prefs = needs.preferences
    if validate_write := getattr(target, "require_write", None):
        validate_write()
    allowed = json.loads(grant["allowed_compute_json"])
    providers = [
        name
        for name in allowed
        if name in compute
        and all(service.compatible(compute[name].capabilities) for service in (target, *sources))
    ]
    if allowed and not providers:
        raise NoCompatibleAccess("no common input and output access")
    image_error: OrchError | None = None

    def eligible(provider: str, o: Offer) -> bool:
        nonlocal image_error
        if not (
            o.provider_id == provider
            and limits.permits(provider, o.hardware)
            and (not warm or o.reusable)
            and (not prefs or o.hardware in prefs)
            and o.ram_gb >= needs.ram_gb
            and o.disk_gb >= needs.disk_gb
        ):
            return False
        adapter = compute[provider]
        if isinstance(adapter, AutoDLAdapter):
            try:
                adapter.resolve_image(o.hardware, task)
            except OrchError as exc:
                image_error = exc
                return False
        return True

    offers: list[Offer] = []
    wallet_bounds: dict[tuple[str, str], float | None] = {}
    for provider in providers:
        adapter = compute[provider]
        if isinstance(adapter, AutoDLAdapter):
            raw_choices = adapter.offers(needs, eligible=partial(eligible, provider))
            choices = raw_choices
        else:
            raw_choices = adapter.offers(needs)
            choices = [o for o in raw_choices if eligible(provider, o)]
        for o in raw_choices:
            wkey = (o.billing_unit, o.billing_account_id or o.provider_id)
            cur = wallet_bounds.get(wkey, o.account_balance)
            wallet_bounds[wkey] = (
                None if cur is None or o.account_balance is None else min(cur, o.account_balance)
            )
        offers.extend(ranked(o, needs) for o in choices)
    if wallet_bounds:
        offers = [
            replace(
                o,
                account_balance=wallet_bounds[(o.billing_unit, o.billing_account_id or o.provider_id)],
            )
            for o in offers
        ]
    if not offers and image_error:
        raise image_error
    offers.sort(key=lambda o: (prefs.index(o.hardware) if prefs else 0, -o.speed_rank))
    if prefer == "cost":
        # Keep incomparable billing units in their original positions.
        groups = {
            unit: iter(
                sorted((o for o in offers if o.billing_unit == unit), key=lambda o: o.rate_per_hour)
            )
            for unit in {o.billing_unit for o in offers}
        }
        offers = [next(groups[o.billing_unit]) for o in offers]
    return offers


def reused(o: Offer, spec: TaskSpec) -> Offer:
    if o.reusable and spec.input_cache != "off" and spec.input_cache_max_bytes != 0 and spec.inputs:
        return replace(o, warnings=tuple(w for w in o.warnings if w != "DISK_HEADROOM_BELOW_2X"))
    return o


def warm_matches(
    offer: Offer,
    row: Json,
    spec: TaskSpec,
    grant: Json,
    grant_policy: GrantPolicy,
    now: float,
    explicit: str | None,
    reclaim: str | None,
    compute: dict[str, ComputeAdapter],
) -> bool:
    if not offer.reusable or row["provider_id"] != offer.provider_id:
        return False
    if explicit and row["device_lease_id"] != explicit:
        return False
    if (
        not explicit
        and row["device_lease_id"] != reclaim
        and row["stop_by"] < now + spec.duration_s
        and not (
            grant_policy.allow_extension
            and getattr(compute[offer.provider_id], "supports_extension", True)
            and (grant["expires_at"] is None or now + spec.duration_s <= grant["expires_at"])
            and (
                grant_policy.max_duration_s is None
                or (now + spec.duration_s) - row["created_at"] <= grant_policy.max_duration_s
            )
        )
    ):
        return False
    actual = Offer(**json.loads(row["spec_actual_json"]))
    return (
        actual.hardware == offer.hardware
        and actual.billing_account_id == offer.billing_account_id
        and actual.billing_unit == offer.billing_unit
        and actual.ram_gb >= spec.needs.ram_gb
        and actual.disk_gb >= spec.needs.disk_gb
    )


def admissible(
    c: sqlite3.Connection,
    live: sqlite3.Row,
    spec: TaskSpec,
    candidates: list[Candidate],
    compute: dict[str, ComputeAdapter],
    clock: Callable[[], float],
) -> list[Offer]:
    grant_id = live["grant_id"]
    eligible: list[Offer] = []
    rejected = None
    now = clock()
    if live["status"] != "active" or (live["expires_at"] is not None and now >= live["expires_at"]):
        raise OrchError("inactive grant")
    for offer, device, generation in candidates:
        if any((o.provider_id, o.hardware) == (offer.provider_id, offer.hardware) for o in eligible):
            continue
        try:
            if device is None:
                check_new(c, live, now + spec.duration_s)
                delta = spec.duration_s
            else:
                can_ext = policy(live).allow_extension and getattr(
                    compute[offer.provider_id], "supports_extension", True
                )
                warm_row = c.execute(
                    WARM + " AND d.device_lease_id=? AND d.generation=?",
                    (
                        grant_id,
                        now,
                        now if can_ext else now + spec.duration_s,
                        device,
                        generation,
                    ),
                ).fetchone()
                if not warm_row:
                    continue
                delta = max(0.0, (now + spec.duration_s) - warm_row["stop_by"])
                if delta > 0:
                    if not can_ext or (
                        live["expires_at"] is not None
                        and warm_row["stop_by"] + delta > live["expires_at"]
                    ):
                        continue
                    try:
                        policy(live).check_duration(warm_row["stop_by"] + delta - warm_row["created_at"])
                    except OrchError:
                        continue
            admit(c, live, offer, delta, now=clock())
        except BudgetExceeded as exc:
            rejected = exc
        else:
            eligible.append(offer)
    if not eligible and rejected:
        raise rejected
    if not eligible and spec.reuse_policy == "require":
        raise WarmDeviceUnavailable()
    return eligible


def order_candidates(
    candidates: list[Candidate],
    demoted: set[tuple[str, str]],
    cooldown_map: dict[tuple[str, str, str], float],
    now_sort: float,
) -> None:
    """Prefer healthy hardware first, then probes outside a soft cooldown."""

    def _cand_key(item: Candidate) -> tuple[int, int, float]:
        o, dev, _ = item
        is_demoted = int((o.provider_id, o.hardware) in demoted)
        if dev is not None:
            return (is_demoted, 0, 0.0)
        cd = cooldown_map.get((o.provider_id, o.billing_account_id or "default", o.hardware), 0.0)
        return (is_demoted, 1 if cd > now_sort else 0, cd if cd > now_sort else 0.0)

    candidates.sort(key=_cand_key)
