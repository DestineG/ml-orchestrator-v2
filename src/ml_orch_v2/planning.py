"""Offer selection, wallet quote validation and budget checks."""

import json
import math
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from functools import partial
from time import sleep

from .adapters.compute_autodl import AutoDLAdapter
from .adapters.compute_colab import ColabAdapter
from .adapters.compute_local import LocalProcessCompute
from .adapters.compute_ssh import SSHAdapter
from .adapters.remote import validate_number
from .db import Database
from .protocols import ComputeAdapter, StorageService
from .types import (
    BalanceBelowFloor,
    BudgetExceeded,
    CapacityUnavailable,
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
type Wallet = tuple[str, str]
# SQLite trim() needs an explicit character set matching Python str.strip().
_WHITESPACE = (
    "\t\n\v\f\r\x1c\x1d\x1e\x1f \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004"
    "\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
)
# Legacy rows may contain a boolean or number. SQLite extracts JSON booleans
# as integers, so check the original type before using the value as a key.
_ACCOUNT = f"""CASE WHEN json_type(spec_requested_json,'$.billing_account_id') = 'text'
    AND trim(json_extract(spec_requested_json,'$.billing_account_id'),'{_WHITESPACE}') != ''
    THEN json_extract(spec_requested_json,'$.billing_account_id') ELSE provider_id END"""


def wallet(offer: Offer) -> Wallet:
    account = offer.billing_account_id
    if not isinstance(account, str) or not account.strip():
        account = offer.provider_id
    return offer.billing_unit, account


def balance_bound(prior: float | None, observed: float | None) -> float | None:
    if prior is None or observed is None or not math.isfinite(prior) or not math.isfinite(observed):
        return None
    return min(prior, observed)


def with_inventory_balance(offer: Offer, balances: dict[Wallet, float | None]) -> Offer:
    key = wallet(offer)
    if key not in balances:
        return offer
    return replace(offer, account_balance=balance_bound(offer.account_balance, balances[key]))


def _revision(conn: sqlite3.Connection, key: Wallet) -> int:
    if key[0] == "NONE":
        return 0
    row = conn.execute(
        f"""SELECT coalesce(max(release_rev),0) FROM device_leases
        WHERE release_rev>0 AND billing_unit=? AND {_ACCOUNT}=?""",
        key,
    ).fetchone()
    return int(row[0])


def _matches_catalog(provider: ComputeAdapter, eligible: Callable[[Offer], bool]) -> bool:
    """Rule out unrelated targets using local descriptions before any wallet I/O."""
    if isinstance(provider, ColabAdapter):
        return any(map(eligible, provider._catalog(None)))
    slot = getattr(provider, "offer", None)
    if isinstance(slot, Offer):
        return eligible(slot)
    catalog = getattr(provider, "catalog", None)
    if isinstance(catalog, (list, tuple)) and all(isinstance(o, Offer) for o in catalog):
        return any(map(eligible, catalog))
    # AutoDL applies the predicate itself. Other dynamic catalogs need a read.
    return True


class WalletUnavailable(CapacityUnavailable):
    """A required live contributor is missing from this wallet's quote."""


def reserved_offer(raw: str, compute: dict[str, ComputeAdapter], actual_raw: str | None = None) -> Offer:
    persisted = json.loads(raw)
    offer = Offer(**persisted)
    provider = compute.get(offer.provider_id)
    if (
        "wallet_opening_balance" not in persisted
        and "balance_refreshable" not in persisted
        and isinstance(provider, SSHAdapter)
        and not provider.balance_command
    ):
        # Legacy SSH returned its configured estimate on activation. The
        # requested balance may already include a live sibling's observation.
        opening = offer.account_balance
        if actual_raw:
            actual = json.loads(actual_raw)
            if (
                actual.get("provider_id") == offer.provider_id
                and actual.get("hardware") == offer.hardware
                and actual.get("billing_unit") == offer.billing_unit
                and actual.get("billing_account_id") == offer.billing_account_id
                and not actual.get("balance_refreshable")
                and actual.get("account_balance") is not None
            ):
                opening = actual["account_balance"]
        return replace(offer, balance_refreshable=False, wallet_opening_balance=opening)
    return offer


def _missing_source(
    quote: Offer, required: set[str], compute: dict[str, ComputeAdapter]
) -> WalletUnavailable | None:
    if required.difference(compute):
        return WalletUnavailable("wallet provider unavailable")
    if required.difference(quote.wallet_live_providers):
        return WalletUnavailable("wallet quote withdrawn")
    return None


def _committed_quote(
    quote: Offer, previous: Offer, rate: float, compute: dict[str, ComputeAdapter]
) -> Offer:
    """Keep the lease's committed rate, opening bound and required live sources."""
    if error := _missing_source(quote, set(previous.wallet_live_providers), compute):
        raise error
    opening = quote.wallet_opening_balance
    balance = quote.account_balance
    if (prior := previous.wallet_opening_balance) is not None:
        opening = prior if opening is None else min(prior, opening)
        balance = balance_bound(balance, opening)
    return replace(quote, rate_per_hour=rate, wallet_opening_balance=opening, account_balance=balance)


def _wallet_filter(wallets: set[Wallet], include_static: bool) -> Callable[[Offer], bool]:
    return lambda o: wallet(o) in wallets and (o.balance_refreshable or include_static)


def _extension_quote(
    compute: dict[str, ComputeAdapter], needs: HardwareNeeds, offer: Offer, allowed_compute: set[str]
) -> Offer:
    """Include new live sources even outside the grant, as at admission."""
    key = wallet(offer)
    catalogs = {}
    for name, provider in compute.items():
        assigned = name == offer.provider_id
        if not assigned and type(provider) is LocalProcessCompute:
            continue
        contributes = _wallet_filter({key}, assigned or name in allowed_compute)
        if not _matches_catalog(provider, contributes):
            continue
        if isinstance(provider, AutoDLAdapter):
            rows = provider.fresh_offers(needs, eligible=contributes)
        else:
            fresh: Callable[[HardwareNeeds], list[Offer]] = getattr(
                provider, "fresh_offers", provider.offers
            )
            rows = fresh(needs)
        catalogs[name] = [o for o in rows if o.provider_id == name and contributes(o)]
    for selected in catalogs.get(offer.provider_id, ()):
        if (
            selected.hardware == offer.hardware
            and selected.billing_account_id == offer.billing_account_id
        ):
            # Merge the entire wallet, including hardware ineligible for this task.
            (quote,) = _merge_wallets([selected], catalogs)
            return _committed_quote(quote, offer, offer.rate_per_hour, compute)
    raise CapacityUnavailable("assigned offer unavailable")


def _requote(
    compute: dict[str, ComputeAdapter],
    needs: HardwareNeeds,
    offer: Offer,
    *,
    bypass: bool,
    extension: bool,
) -> Offer:
    """Rebuild the wallet from the selected target and every live contributor."""
    selected = None
    live: list[float | None] = []
    for name in dict.fromkeys((offer.provider_id, *offer.wallet_live_providers)):
        provider = compute.get(name)
        if provider is None:
            raise WalletUnavailable("wallet provider unavailable")
        fetch = getattr(provider, "fresh_offers", provider.offers) if bypass else provider.offers
        matches = [o for o in fetch(needs) if o.provider_id == name and wallet(o) == wallet(offer)]
        if name == offer.provider_id:
            selected = next(
                (
                    o
                    for o in matches
                    if o.hardware == offer.hardware and o.billing_account_id == offer.billing_account_id
                ),
                None,
            )
        observations = [o.account_balance for o in matches if o.balance_refreshable]
        if not observations and name in offer.wallet_live_providers:
            raise WalletUnavailable("wallet quote withdrawn")
        live.extend(observations)
    if selected is None:
        raise CapacityUnavailable("assigned offer unavailable" if extension else "offer withdrawn")
    opening = offer.wallet_opening_balance
    balance = selected.account_balance
    if opening is not None:
        balance = balance_bound(balance, opening)
    if not selected.balance_refreshable:
        opening = balance
    for observed in live:
        balance = balance_bound(balance, observed)
    if not extension and offer.account_balance is None:
        # A missing static estimate from a filtered sibling cannot be refreshed.
        balance = None
    return replace(
        offer,
        account_balance=balance,
        wallet_opening_balance=opening,
        rate_per_hour=offer.rate_per_hour if extension else selected.rate_per_hour,
        balance_refreshable=selected.balance_refreshable,
    )


class WalletQuotes:
    """Pair provider reads with the ledger revision preceding each read."""

    def __init__(self, db: Database):
        self.db = db
        self._observed: dict[Wallet, tuple[int, float]] = {}

    def _observe(self, key: Wallet, revision: int) -> float:
        previous = self._observed.get(key)
        if previous is not None and previous[0] == revision:
            return previous[1]
        now = time.monotonic()
        self._observed[key] = (revision, now)
        return now

    def snapshot(self) -> dict[Wallet, int]:
        # An adapter may expose several accounts. Their identities become known
        # only after offers(), so capture the paid wallets together beforehand.
        rows = self.db.rows(
            f"""SELECT billing_unit, {_ACCOUNT} AS account, max(release_rev) AS rev
            FROM device_leases WHERE release_rev>0 AND billing_unit!='NONE'
            GROUP BY billing_unit, {_ACCOUNT}"""
        )
        revisions = {(r["billing_unit"], r["account"]): r["rev"] for r in rows}
        for key, revision in revisions.items():
            self._observe(key, revision)
        return revisions

    def catalog(
        self,
        provider: ComputeAdapter,
        needs: HardwareNeeds,
        revisions: dict[Wallet, int],
        eligible: Callable[[Offer], bool],
    ) -> list[Offer]:
        # Check each source before merging. A static target may be selected even
        # when the only live quote came from an ineligible hardware model.
        if isinstance(provider, AutoDLAdapter):
            offers = provider.offers(needs, eligible=eligible)
        else:
            offers = provider.offers(needs)
        if any(self._stale_cache(provider, o, revisions.get(wallet(o), 0)) for o in offers):
            if isinstance(provider, AutoDLAdapter):
                return provider.fresh_offers(needs, eligible=eligible)
            fresh: Callable[[HardwareNeeds], list[Offer]] = getattr(
                provider, "fresh_offers", provider.offers
            )
            return fresh(needs)
        return offers

    def _stale_cache(self, provider: ComputeAdapter, offer: Offer, revision: int) -> bool:
        if not offer.balance_refreshable or not revision or not hasattr(provider, "fresh_offers"):
            return False
        # Adapters stamp the start of a fetch. An older in-flight fetch can
        # overwrite the cache even after another controller has settled.
        cached = getattr(provider, "_balance_cache", None)
        if cached is None or cached[1] <= self._observe(wallet(offer), revision):
            return True
        return balance_bound(offer.account_balance, cached[0]) != offer.account_balance

    @staticmethod
    def current(conn: sqlite3.Connection, offers: list[Offer], revisions: dict[Wallet, int]) -> bool:
        return all(_revision(conn, key) == revisions.get(key, 0) for key in {wallet(o) for o in offers})

    @contextmanager
    def transaction(
        self,
        compute: dict[str, ComputeAdapter],
        needs: HardwareNeeds,
        offer: Offer,
        *,
        snapshot: dict[Wallet, int] | None = None,
        fallback: bool = False,
        allowed_compute: set[str] | None = None,
    ) -> Iterator[tuple[sqlite3.Connection, Offer]]:
        key = wallet(offer)
        extension = snapshot is None
        revision = (snapshot or {}).get(key, 0)
        quote = offer
        for attempt in range(3):
            if attempt:
                # Let concurrent releases settle outside the writer. A revision
                # read in the previous transaction may already be out of date.
                sleep(0.01 * attempt)
            if extension or fallback or attempt:
                with closing(self.db.connect()) as conn:
                    revision = _revision(conn, key)
                self._observe(key, revision)
            if extension and key[0] != "NONE":
                # Discover outside the writer, after the revision read, on each retry.
                assert allowed_compute is not None
                quote = _extension_quote(compute, needs, quote, allowed_compute)
            elif extension or fallback or attempt:
                quote = _requote(
                    compute, needs, offer, bypass=bool(revision or attempt), extension=extension
                )
            with self.db.transaction() as conn:
                if _revision(conn, key) == revision:
                    yield conn, quote
                    return
        raise CapacityUnavailable("wallet changed repeatedly while checking the balance")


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
        f"""SELECT total(actual_cost) FILTER (WHERE device_released), total(CASE
        WHEN device_released AND (actual_cost IS NOT NULL OR creation_state='NEVER_CREATED') THEN 0
        ELSE max(CASE WHEN NOT device_released OR backend_ref IS NULL OR spec_actual_json IS NULL
                 THEN worst_case_cost ELSE 0 END,
                 rate_per_hour/3600 * (coalesce(CASE WHEN device_released THEN released_at END,?)-created_at)) END)
        FROM device_leases WHERE billing_unit=? AND (? IS NULL OR grant_id=?)
        AND (? IS NULL OR {_ACCOUNT}=?)""",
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
    try:
        validate_number("rate_per_hour", offer.rate_per_hour, allow_zero=True)
    except ValueError as exc:
        raise BudgetExceeded("invalid rate_per_hour") from exc
    if unit == "NONE" and offer.rate_per_hour > 0:
        raise BudgetExceeded("positive rates require a billing unit")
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
        settled, reserved = costs(conn, None, *wallet(offer), now=now)
        # Live observations already include settled charges. A static opening
        # balance needs all wallet debits, including siblings under other grants.
        balance = offer.account_balance
        opening = offer.wallet_opening_balance
        if opening is None and not offer.balance_refreshable:
            opening = balance
        if opening is not None:
            balance = balance_bound(balance, opening - settled)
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
    task: TaskSpec | None,
    quotes: WalletQuotes,
    revisions: dict[Wallet, int],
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
    catalogs: dict[str, list[Offer]] = {}
    for provider in providers:
        adapter = compute[provider]
        select = partial(eligible, provider)
        if not _matches_catalog(adapter, select):
            continue
        raw_choices = quotes.catalog(adapter, needs, revisions, select)
        if isinstance(adapter, AutoDLAdapter) and not raw_choices:
            continue
        catalogs[provider] = raw_choices
        choices = (
            raw_choices
            if isinstance(adapter, AutoDLAdapter)
            else [o for o in raw_choices if eligible(provider, o)]
        )
        offers.extend(ranked(o, needs) for o in choices)
    if not offers and image_error:
        raise image_error

    _wallet_siblings(compute, providers, offers, catalogs, quotes, needs, revisions)
    offers = _merge_wallets(offers, catalogs)
    offers.sort(key=lambda o: (prefs.index(o.hardware) if prefs else 0, -o.speed_rank))
    return _by_cost(offers) if prefer == "cost" else offers


def _wallet_siblings(
    compute: dict[str, ComputeAdapter],
    providers: list[str],
    offers: list[Offer],
    catalogs: dict[str, list[Offer]],
    quotes: WalletQuotes,
    needs: HardwareNeeds,
    revisions: dict[Wallet, int],
) -> None:
    # Grants and storage constrain hardware choices. Any configured target
    # may report a live balance, even if we cannot run the task there.
    wallets = {wallet(o) for o in offers if o.billing_unit != "NONE"}
    if not wallets:
        return
    for name, sibling in compute.items():
        if name in catalogs or type(sibling) is LocalProcessCompute:
            continue

        contributes = _wallet_filter(wallets, name in providers)
        if _matches_catalog(sibling, contributes):
            rows = quotes.catalog(sibling, needs, revisions, contributes)
            catalogs[name] = [o for o in rows if contributes(o)]


def _merge_wallets(offers: list[Offer], catalogs: dict[str, list[Offer]]) -> list[Offer]:
    wallet_bounds: dict[Wallet, float | None] = {}
    openings: dict[Wallet, float] = {}
    live_sources: dict[Wallet, set[str]] = {}
    for provider, catalog in catalogs.items():
        for o in catalog:
            if o.provider_id != provider:
                continue
            key = wallet(o)
            prior = wallet_bounds.get(key, o.account_balance)
            wallet_bounds[key] = balance_bound(prior, o.account_balance)
            if o.balance_refreshable and o.billing_unit != "NONE":
                live_sources.setdefault(key, set()).add(provider)
            elif not o.balance_refreshable and o.account_balance is not None:
                openings[key] = min(openings.get(key, math.inf), o.account_balance)
    return [
        replace(
            o,
            account_balance=wallet_bounds[wallet(o)],
            wallet_opening_balance=openings.get(wallet(o)),
            wallet_live_providers=tuple(sorted(live_sources.get(wallet(o), ()))),
        )
        for o in offers
    ]


def _by_cost(offers: list[Offer]) -> list[Offer]:
    # Keep incomparable billing units in their original positions.
    groups = {
        unit: iter(sorted((o for o in offers if o.billing_unit == unit), key=lambda o: o.rate_per_hour))
        for unit in {o.billing_unit for o in offers}
    }
    return [next(groups[o.billing_unit]) for o in offers]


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


def warm_quote(offer: Offer, lease: sqlite3.Row, compute: dict[str, ComputeAdapter]) -> Offer:
    previous = reserved_offer(lease["spec_requested_json"], compute, lease["spec_actual_json"])
    return _committed_quote(offer, previous, lease["rate_per_hour"], compute)


def unavailable_wallets(
    c: sqlite3.Connection,
    grant_id: str,
    now: float,
    candidates: list[Candidate],
    compute: dict[str, ComputeAdapter],
    *,
    explicit: str | None = None,
    selected: Offer | None = None,
) -> dict[Wallet, WalletUnavailable]:
    """Check all inspected warm generations before ranking, then the selected wallet under lock."""
    warm = {
        (device, generation): offer
        for offer, device, generation in candidates
        if device is not None and (selected is None or wallet(offer) == wallet(selected))
    }
    unavailable: dict[Wallet, WalletUnavailable] = {}
    if not warm:
        return unavailable
    # An explicit request probes only one device. Its siblings still contribute
    # required sources to the same wallet without any extra provider calls.
    requested = next(iter(warm.values())) if explicit else None
    if target := selected or requested:
        rows = c.execute(
            WARM + f" AND d.billing_unit=? AND {_ACCOUNT}=?",
            (grant_id, now, now, *wallet(target)),
        )
    else:
        rows = c.execute(WARM, (grant_id, now, now))
    for row in rows:
        offer = warm.get((row["device_lease_id"], row["generation"]), requested)
        if offer is None:
            continue
        required = json.loads(row["spec_requested_json"]).get("wallet_live_providers", ())
        if error := _missing_source(selected or offer, set(required), compute):
            unavailable[wallet(offer)] = error
    return unavailable


def warm_delta(grant: sqlite3.Row, lease: sqlite3.Row, target: float, can_extend: bool) -> float | None:
    """Return the additional billable seconds, or None if extension is forbidden."""
    if target <= lease["stop_by"]:
        return 0.0
    if not can_extend or (grant["expires_at"] is not None and target > grant["expires_at"]):
        return None
    try:
        policy(grant).check_duration(target - lease["created_at"])
    except OrchError:
        return None
    return float(target - lease["stop_by"])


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
    unavailable = unavailable_wallets(c, grant_id, now, candidates, compute)
    for offer, device, generation in candidates:
        if wallet(offer) in unavailable:
            continue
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
                extra = warm_delta(live, warm_row, now + spec.duration_s, can_ext)
                if extra is None:
                    continue
                offer = warm_quote(offer, warm_row, compute)
                delta = extra
            admit(c, live, offer, delta, now=clock())
        except BudgetExceeded as exc:
            rejected = exc
        else:
            eligible.append(offer)
    if not eligible and unavailable:
        raise next(iter(unavailable.values()))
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
