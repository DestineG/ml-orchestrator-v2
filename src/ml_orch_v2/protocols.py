import builtins
import hashlib
import http.client
import posixpath
import re
import time
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from functools import wraps
from pathlib import Path
from typing import BinaryIO, Protocol
from urllib.parse import quote, unquote, urlsplit
from urllib.request import url2pathname

from . import acquisition
from .agent.node_agent import limit_response, resolve_path, transfer_deadline
from .types import (
    ComputeCapabilities,
    EnsureResult,
    EnsureSpec,
    HardwareNeeds,
    HealthResult,
    InspectResult,
    Json,
    ListPage,
    NoCompatibleAccess,
    ObjectMeta,
    Offer,
    ReadOnlyViolationError,
    ReleaseResult,
)

SMALL = 1 << 20


def retry_api[**P, R](
    fn: Callable[P, R], *, idempotent: bool = True, deadline: float | None = None
) -> Callable[P, R]:
    """Retry explicit service errors. Only replay reads after an ambiguous transport failure."""

    @wraps(fn)
    def call(*args: P.args, **kwargs: P.kwargs) -> R:
        for attempt in range(3):
            try:
                return fn(*args, **kwargs)
            except (OSError, http.client.HTTPException) as exc:
                status = (exc.errno or 0) if isinstance(exc, OSError) else 0
                transient = idempotent and acquisition.transient(exc)
                delay = 0.2 * 2**attempt
                if (
                    attempt == 2
                    or not (transient or status == 429 or 500 <= status < 600)
                    or (deadline is not None and time.monotonic() + delay >= deadline)
                ):
                    raise
                time.sleep(delay)
        raise AssertionError("unreachable")

    return call


def retry_write[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    return retry_api(fn, idempotent=False)


def small(data: bytes) -> bytes:
    if len(data) >= SMALL:
        raise ValueError("control object must be smaller than 1 MiB")
    return data


def stream_to(
    source: BinaryIO,
    dest: Path,
    *,
    stall_timeout_s: float | None = None,
    total_timeout_s: float | None = None,
) -> str:
    digest = hashlib.sha256()
    started = time.monotonic()
    deadline = started + total_timeout_s if total_timeout_s is not None else None
    stall_by = started + stall_timeout_s if stall_timeout_s is not None else None
    received = 0

    def check(now: float) -> None:
        if deadline is not None and now >= deadline:
            raise TimeoutError(f"transfer exceeded total_timeout_s after {received} bytes")
        if stall_by is not None and now >= stall_by:
            raise TimeoutError(f"transfer stalled after {received} bytes")

    # HTTPResponse.read(n) can refill its buffer indefinitely on a trickling
    # connection. read1 returns available bytes after at most one data read.
    read = getattr(source, "read1", source.read)
    length = getattr(source, "length", None)
    if isinstance(source, http.client.HTTPResponse) and (deadline is not None or stall_by is not None):
        check(started)
        if limit_response(source, deadline or float("inf"), stall_timeout_s or float("inf")):
            # HTTP read1 can consume many chunk framing or trailer bytes before
            # returning. The socket reader sees that progress, this loop cannot.
            stall_timeout_s = stall_by = None
    with dest.open("wb") as output:
        while True:
            now = time.monotonic()
            check(now)
            # CPython exposes the HTTP(S) socket through the live response's
            # buffered reader. The last read may close it and clear fp.
            raw = getattr(getattr(source, "fp", None), "raw", None)
            sock = getattr(raw, "_sock", None)
            if sock is not None and (stall_by is not None or deadline is not None):
                sock.settimeout(max(0.05, min(t for t in (stall_by, deadline) if t is not None) - now))
            block = read(256 * 1024)
            now = time.monotonic()
            check(now)
            if not block:
                if length is not None and received != length:
                    raise ConnectionError(f"incomplete transfer after {received} bytes")
                break
            received += len(block)
            if stall_timeout_s is not None:
                stall_by = now + stall_timeout_s
            digest.update(block)
            output.write(block)
    return digest.hexdigest()


def download_stream(
    connect: Callable[[float], AbstractContextManager[BinaryIO]], dest: Path, timeout: float
) -> str:
    """Share the transfer budget across connection setup, body reads and retries."""
    deadline = time.monotonic() + timeout

    def remaining() -> float:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("transfer exceeded total_timeout_s")
        return left

    def attempt() -> str:
        with connect(min(60.0, remaining())) as source:
            return stream_to(source, dest, stall_timeout_s=60.0, total_timeout_s=remaining())

    with transfer_deadline(deadline):
        return retry_api(attempt, deadline=deadline)()


class ComputeAdapter(Protocol):
    capabilities: ComputeCapabilities

    def health_check(
        self,
        device_lease_id: str,
        *,
        hardware: str = "",
        min_free_disk_gb: float = 1.0,
        deadline: float | None = None,
        deep: bool = False,
    ) -> HealthResult: ...
    def abort_unstarted(self, device_lease_id: str, generation: int) -> bool: ...
    def send_control(self, did: str, gen: int, payload: Json) -> None: ...
    def offers(self, needs: HardwareNeeds) -> list[Offer]: ...
    def ensure(
        self,
        device_lease_id: str,
        spec: EnsureSpec,
        create_by: float,
        stop_by: float,
        reuse_device: str | None = None,
    ) -> EnsureResult: ...
    def inspect(self, device_lease_id: str | None = None) -> list[InspectResult]: ...
    def release(self, device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult: ...


class StorageService(Protocol):
    storage_id: str
    root: str
    protocols: frozenset[str]
    reachable_from: frozenset[str]
    driver: str

    def compatible(self, caps: ComputeCapabilities) -> bool: ...
    def exists(self, uri: str) -> bool: ...
    def stat(self, uri: str) -> ObjectMeta: ...
    def seal(self, uri: str) -> ObjectMeta: ...
    def bind(
        self,
        task_lease_id: str,
        read_items: list[Json],
        write_namespace: str | None,
        expires_at: float,
        compute_caps: ComputeCapabilities,
    ) -> Json: ...
    def delete(self, uri: str) -> None: ...
    def read_small(self, uri: str) -> bytes: ...
    def download_to(self, uri: str, dest: Path) -> str: ...
    def put_small(self, uri: str, data: bytes) -> None: ...
    def list_tree(self, root_uri: str) -> list[ObjectMeta]: ...
    def prune(self, namespace: str, keep_uris: frozenset[str]) -> int: ...
    def list(
        self, namespace: str, kind: str | None = None, cursor: str | None = None, limit: int = 100
    ) -> ListPage: ...


class Service:
    """Shared offer and namespace checks. Concrete drivers supply metadata and authorization."""

    driver: str

    def __init__(
        self,
        storage_id: str,
        root: str,
        reachable_from: Iterable[str],
        readonly_roots: Iterable[str] = (),
    ):
        self.storage_id = component(storage_id)
        self.root = str(canonical(root)) if root else ""
        self.protocols = frozenset({self.driver})
        self.reachable_from = frozenset(reachable_from)
        self.readonly = tuple(map(canonical, readonly_roots))

    def compatible(self, caps: ComputeCapabilities) -> bool:
        return self.driver in caps.protocols and bool(self.reachable_from & caps.network_zones)

    def check(self, uri: str, write: bool = False) -> str:
        path = canonical(uri)
        if (self.root and not within(path, canonical(self.root))) or (
            write and any(overlaps(path, r) for r in self.readonly)
        ):
            raise ReadOnlyViolationError(uri)
        return str(path)

    def bind(
        self,
        task_lease_id: str,
        read_items: list[Json],
        write_namespace: str | None,
        expires_at: float,
        compute_caps: ComputeCapabilities,
    ) -> Json:
        if not self.compatible(compute_caps):
            raise NoCompatibleAccess(self.storage_id)
        for item in read_items:
            self.check(item["uri"])
        ns = self.check(write_namespace, True) if write_namespace else None
        return {
            "driver": self.driver,
            "storage_id": self.storage_id,
            "task_lease_id": task_lease_id,
            "reads": read_items,
            "namespace": ns,
            "expires_at": expires_at,
        }

    def stat(self, uri: str) -> ObjectMeta:
        raise NotImplementedError

    def exists(self, uri: str) -> bool:
        try:
            self.stat(uri)
            return True
        except FileNotFoundError:
            return False

    def seal(self, uri: str) -> ObjectMeta:
        meta = self.stat(uri)
        verify_metadata(meta)
        return meta

    def list_tree(self, root_uri: str) -> list[ObjectMeta]:
        raise NotImplementedError

    def delete(self, uri: str) -> None:
        raise NotImplementedError

    def prune(self, namespace: str, keep_uris: frozenset[str]) -> int:
        root = self.check(namespace, True)
        keep = {canonical(u) for u in keep_uris}
        removed = 0
        for obj in self.list_tree(root):
            if not within(canonical(obj.uri), canonical(root)):
                raise ReadOnlyViolationError(obj.uri)
            if canonical(obj.uri) not in keep:
                self.delete(self.check(obj.uri, True))
                removed += 1
        return removed

    def list(
        self, namespace: str, kind: str | None = None, cursor: str | None = None, limit: int = 100
    ) -> ListPage:
        objs = self.list_tree(join_uri(namespace, component(kind)) if kind else namespace)
        start = int(cursor or 0)
        return ListPage(
            objs[start : start + limit], str(start + limit) if start + limit < len(objs) else None
        )


def canonical(uri: str) -> Path | str:
    if not re.match(r"^[a-zA-Z][\w+.-]+://", uri):
        return resolve_path(Path(uri))
    parts = urlsplit(uri)
    authority = parts.netloc.lower()
    if parts.scheme == "file":
        host = "" if authority in ("", "localhost") else "//" + authority
        return resolve_path(Path(url2pathname(host + parts.path)))
    if parts.username is not None or parts.query or parts.fragment or "\\" in parts.netloc:
        raise ReadOnlyViolationError(uri)
    path = posixpath.normpath("/" + unquote(parts.path).replace("\\", "/").lstrip("/"))
    return f"{parts.scheme}://{authority}{quote(path, safe='/@:+=,')}"


def local_path(uri: str) -> Path:
    path = canonical(uri)
    if not isinstance(path, Path):
        raise ReadOnlyViolationError(uri)
    return path


def within(path: Path | str, root: Path | str) -> bool:
    if isinstance(path, Path) and isinstance(root, Path):
        return path.is_relative_to(root)
    return (
        isinstance(path, str)
        and isinstance(root, str)
        and (path == root or path.startswith(root.removesuffix("/") + "/"))
    )


def overlaps(path: Path | str, root: Path | str) -> bool:
    # Deny aliases conservatively without expanding positive grants to other paths.
    if isinstance(path, str) and isinstance(root, str):
        path, root = unquote(path).casefold(), unquote(root).casefold()
    return within(path, root) or within(root, path)


def join_uri(prefix: str, *parts: str) -> str:
    root = canonical(prefix)
    if isinstance(root, Path):
        return str(root.joinpath(*parts))
    return root.removesuffix("/") + "/" + "/".join(quote(component(p), safe="") for p in parts)


def verify_metadata(meta: ObjectMeta) -> None:
    if meta.size_bytes < 0 or not (meta.sha256 or meta.md5 or meta.etag):
        raise ValueError("object has no verifiable metadata")


def tree_parts(root: str, uri: str) -> tuple[str, ...]:
    """Check the original listing before canonicalization can hide unsafe segments."""
    base = canonical(root)
    if isinstance(base, Path):
        prefix = str(base).rstrip("/\\")
        raw = uri[len(prefix) + 1 :]
        if not uri.startswith((prefix + "/", prefix + "\\")):
            raise ReadOnlyViolationError(uri)
        parts = raw.replace("\\", "/").split("/") if base.drive else raw.split("/")
    else:
        prefix = base.rstrip("/") + "/"
        if not uri.startswith(prefix):
            raise ReadOnlyViolationError(uri)
        parts = [unquote(p) for p in uri[len(prefix) :].split("/")]
    if not within(canonical(uri), base):
        raise ReadOnlyViolationError(uri)
    return tuple(component(p) for p in parts)


def component(name: str) -> str:
    if not name or name in (".", "..") or any(x in name for x in ("/", "\\", ":", "\0")):
        raise ReadOnlyViolationError(name)
    return name


class GuardedStorage:
    def __init__(
        self, adapter: StorageService, managed_output_prefix: str, readonly_roots: Iterable[str] = ()
    ):
        self.adapter = adapter
        self.root = canonical(managed_output_prefix)
        self.readonly = tuple(map(canonical, readonly_roots))

    def writable(self, namespace: str) -> str:
        path = canonical(namespace)
        if not within(path, self.root) or any(overlaps(path, r) for r in self.readonly):
            raise ReadOnlyViolationError(namespace)
        return str(path)

    def put_small(self, uri: str, data: bytes) -> None:
        self.adapter.put_small(self.writable(uri), small(data))

    def bind(
        self,
        tid: str,
        items: list[Json],
        namespace: str | None,
        expires_at: float,
        caps: ComputeCapabilities,
    ) -> Json:
        return self.adapter.bind(
            tid, items, self.writable(namespace) if namespace else None, expires_at, caps
        )

    def prune(self, namespace: str, keep_uris: frozenset[str]) -> int:
        return self.adapter.prune(self.writable(namespace), keep_uris)


class TreeSource(Protocol):
    def list_tree(self, root_uri: str) -> list[ObjectMeta]: ...


class TreeCache:
    def __init__(self, storage: TreeSource):
        self.storage = storage
        self.cache: dict[str, list[ObjectMeta]] = {}

    def list_tree(self, root_uri: str) -> builtins.list[ObjectMeta]:
        root_uri = str(canonical(root_uri))
        if root_uri not in self.cache:
            self.cache[root_uri] = self.storage.list_tree(root_uri)
        return self.cache[root_uri]
