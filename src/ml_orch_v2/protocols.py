import builtins
import posixpath
import re
import threading
from collections.abc import Callable, Iterable, Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import Protocol
from urllib.parse import quote, unquote, urlsplit
from urllib.request import url2pathname

from .types import (
    EnsureResult,
    EnsureSpec,
    HardwareNeeds,
    InspectResult,
    ListPage,
    ObjectMeta,
    Offer,
    PutResult,
    ReadOnlyViolationError,
    ReleaseResult,
)

type Ack = Callable[[int], None]


class UploadGuard:
    """One transfer's progress callback, publication fence and cancellation signal."""

    def __init__(self, ack: Ack, check: Callable[[], None]):
        self.ack, self.check = ack, check
        self.cancel = threading.Event()
        self.install: Callable[[], None] | None = None
        self.discard: Callable[[], None] | None = None
        self.publish: Callable[[], None] | None = None
        self.committed = threading.Event()
        self.published = threading.Event()

    def __call__(self, count: int) -> None:
        self.ack(count)
        self.check()


# Scoped to the proxy transfer thread. Storage wrappers may decorate on_ack.
staging: ContextVar[UploadGuard | None] = ContextVar("staging", default=None)


class ComputeAdapter(Protocol):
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


class StorageAdapter(Protocol):
    def get(self, uri: str) -> Iterator[bytes]: ...
    def put(
        self,
        namespace: str,
        kind: str,
        seq: int,
        name: str,
        stream: Iterable[bytes],
        size_bytes: int | None = None,
        on_ack: Ack | None = None,
    ) -> PutResult: ...
    def list(
        self, namespace: str, kind: str | None = None, cursor: str | None = None, limit: int = 100
    ) -> ListPage: ...
    def list_tree(self, root_uri: str) -> builtins.list[ObjectMeta]: ...
    def prune(self, namespace: str, keep_uris: frozenset[str]) -> int: ...


def canonical(uri: str) -> Path | str:
    if not re.match(r"^[a-zA-Z][\w+.-]+://", uri):
        return Path(uri).resolve()
    parts = urlsplit(uri)
    authority = parts.netloc.lower()
    if parts.scheme == "file":
        host = "" if authority in ("", "localhost") else "//" + authority
        return Path(url2pathname(host + parts.path)).resolve()
    if parts.query or parts.fragment or "\\" in parts.netloc:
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


def component(name: str) -> str:
    if not name or name in (".", "..") or any(x in name for x in ("/", "\\", ":", "\0")):
        raise ReadOnlyViolationError(name)
    return name


class GuardedStorage:
    def __init__(
        self, adapter: StorageAdapter, managed_output_prefix: str, readonly_roots: Iterable[str] = ()
    ):
        self.adapter = adapter
        self.root = canonical(managed_output_prefix)
        self.readonly = tuple(map(canonical, readonly_roots))

    def writable(self, namespace: str) -> str:
        path = canonical(namespace)
        if not within(path, self.root) or any(overlaps(path, r) for r in self.readonly):
            raise ReadOnlyViolationError(namespace)
        return str(path)

    def put(
        self,
        namespace: str,
        kind: str,
        seq: int,
        name: str,
        stream: Iterable[bytes],
        size_bytes: int | None = None,
        on_ack: Ack | None = None,
    ) -> PutResult:
        ns = self.writable(namespace)
        self.writable(join_uri(ns, component(kind), str(seq), component(name)))
        return self.adapter.put(ns, kind, seq, name, stream, size_bytes, on_ack)

    def prune(self, namespace: str, keep_uris: frozenset[str]) -> int:
        return self.adapter.prune(self.writable(namespace), keep_uris)

    def get(self, uri: str) -> Iterator[bytes]:
        return self.adapter.get(uri)

    def list_tree(self, root_uri: str) -> builtins.list[ObjectMeta]:
        return self.adapter.list_tree(root_uri)

    def list(
        self, namespace: str, kind: str | None = None, cursor: str | None = None, limit: int = 100
    ) -> ListPage:
        return self.adapter.list(namespace, kind, cursor, limit)


class TreeCache:
    def __init__(self, storage: StorageAdapter):
        self.storage = storage
        self.cache: dict[str, list[ObjectMeta]] = {}

    def list_tree(self, root_uri: str) -> builtins.list[ObjectMeta]:
        root_uri = str(canonical(root_uri))
        if root_uri not in self.cache:
            self.cache[root_uri] = self.storage.list_tree(root_uri)
        return self.cache[root_uri]
