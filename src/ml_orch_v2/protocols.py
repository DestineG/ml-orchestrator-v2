import builtins
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Protocol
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


def canonical(uri: str) -> Path:
    return Path(url2pathname(uri[7:]) if uri.startswith("file://") else uri).resolve()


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
        if not path.is_relative_to(self.root) or any(
            path.is_relative_to(r) or r.is_relative_to(path) for r in self.readonly
        ):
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
        self.writable(str(Path(ns, component(kind), str(seq), component(name))))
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
        if root_uri not in self.cache:
            self.cache[root_uri] = self.storage.list_tree(root_uri)
        return self.cache[root_uri]
