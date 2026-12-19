import hashlib
import json
import os
import tempfile
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path

from ..protocols import Ack, component, local_path, staging
from ..types import ListPage, ObjectMeta, PutResult, ReadOnlyViolationError

CHUNK = 256 * 1024


def checkpoint_pointer(root: Path) -> Path:
    path = root / "latest.json"
    if path.resolve() != path:
        raise ReadOnlyViolationError(str(path))
    return path


class LocalFSStorage:
    storage_id = "local"
    # One proxy owns each task namespace. Never hold the lock during streaming.
    commit = threading.Lock()

    def get(self, uri: str) -> Iterator[bytes]:
        with local_path(uri).open("rb") as f:
            while block := f.read(CHUNK):
                yield block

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
        if seq < 1:
            raise ValueError("invalid sequence")
        root = local_path(namespace)
        target = root / component(kind) / str(seq) / component(name)
        if target.resolve() != target:
            raise ReadOnlyViolationError(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        total = 0
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, prefix=".part-") as f:
            temp = Path(f.name)
        staged = False
        try:
            with temp.open("wb") as out:
                for data in stream:
                    total += out.write(data)
                    digest.update(data)
                    if on_ack and total != size_bytes:
                        on_ack(total)
                out.flush()
                os.fsync(out.fileno())
            if size_bytes is not None and total != size_bytes:
                raise ValueError("length mismatch")
            result = PutResult(str(target), total, digest.hexdigest())
            if on_ack and size_bytes is not None:
                # Acknowledge the final block only once it is durable.
                on_ack(total)
            guard = staging.get() if kind == "checkpoint" else None

            def install() -> None:
                with self.commit:
                    if target.resolve() != target:
                        raise ReadOnlyViolationError(name)
                    if target.exists():
                        with target.open("rb") as existing:
                            if hashlib.file_digest(existing, "sha256").digest() != digest.digest():
                                raise ValueError("immutable object")
                    else:
                        temp.replace(target)

            def publish() -> None:
                with self.commit:
                    path = checkpoint_pointer(root)
                    if path.exists() and json.loads(path.read_bytes())["seq"] >= seq:
                        return
                    temp.unlink(missing_ok=True)
                    with temp.open("x", encoding="utf8") as pointer:
                        json.dump(result.ref(kind) | {"seq": seq}, pointer)
                        pointer.flush()
                        os.fsync(pointer.fileno())
                    if guard:
                        guard.check()
                    temp.replace(path)

            if kind == "checkpoint":
                checkpoint_pointer(root)
            if guard:
                guard.install, guard.publish = install, publish
                guard.discard = lambda: temp.unlink(missing_ok=True)
                staged = True
            else:
                install()
                if kind == "checkpoint":
                    publish()
            return result
        finally:
            if not staged:
                temp.unlink(missing_ok=True)

    def list_tree(self, root_uri: str) -> list[ObjectMeta]:
        root = local_path(root_uri)
        return [
            ObjectMeta(str(p), p.stat().st_size)
            for p in sorted(root.rglob("*"))
            if p.is_file() and not p.name.startswith(".part-") and p.resolve().is_relative_to(root)
        ]

    def list(
        self, namespace: str, kind: str | None = None, cursor: str | None = None, limit: int = 100
    ) -> ListPage:
        root = local_path(namespace)
        items = [
            m
            for m in self.list_tree(str(root / component(kind) if kind else root))
            if m.uri > (cursor or "") and Path(m.uri) != root / "latest.json"
        ]
        return ListPage(items[:limit], items[limit - 1].uri if 0 < limit < len(items) else None)

    def prune(self, namespace: str, keep_uris: frozenset[str]) -> int:
        root = local_path(namespace)
        with self.commit:
            latest = checkpoint_pointer(root)
            keep = {latest, *map(local_path, keep_uris)}
            if latest.exists():
                keep.add(Path(json.loads(latest.read_bytes())["uri"]))
            remove = [Path(m.uri) for m in self.list_tree(namespace) if Path(m.uri) not in keep]
            for path in remove:
                path.unlink()
            return len(remove)
