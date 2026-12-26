import hashlib
import os
import time
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path

from ..agent.node_agent import atomic_copy
from ..protocols import SMALL, Service, local_path, small, stream_to
from ..types import ComputeCapabilities, ObjectMeta


class LocalFSStorage(Service):
    driver = "posix"

    def __init__(
        self,
        storage_id: str = "local",
        root: str = "",
        reachable_from: Iterable[str] = ("local",),
        volume_id: str = "local",
        readonly_roots: Iterable[str] = (),
    ):
        super().__init__(storage_id, root, reachable_from, readonly_roots)
        self.volume_id = volume_id

    def compatible(self, caps: ComputeCapabilities) -> bool:
        return super().compatible(caps) and self.volume_id in caps.mounted_volumes

    def exists(self, uri: str) -> bool:
        return local_path(self.check(uri)).is_file()

    def stat(self, uri: str) -> ObjectMeta:
        return self._metadata(local_path(self.check(uri)))

    @staticmethod
    def _metadata(path: Path) -> ObjectMeta:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        return ObjectMeta(str(path), path.stat().st_size, digest)

    def download_to(self, uri: str, dest: Path) -> str:
        with local_path(self.check(uri)).open("rb") as source:
            return stream_to(source, dest)

    def read_small(self, uri: str) -> bytes:
        path = local_path(self.check(uri))
        for attempt in range(5):
            try:
                with path.open("rb") as f:
                    return small(f.read(SMALL))
            except PermissionError:
                if os.name != "nt" or attempt == 4:
                    raise
                time.sleep(0.01)
        raise AssertionError("unreachable")

    def put_small(self, uri: str, data: bytes) -> None:
        atomic_copy(local_path(self.check(uri, True)), BytesIO(small(data)))

    def list_tree(self, root_uri: str) -> list[ObjectMeta]:
        root = local_path(self.check(root_uri))

        def fail(error: OSError) -> None:
            raise error

        # rglob silently skips inaccessible directories, yielding a partial seal.
        paths = []
        for directory, dirs, files in root.walk(on_error=fail):
            dirs[:] = [name for name in dirs if not (directory / name).is_junction()]
            for name in files:
                path = directory / name
                if path.resolve() == path and path.is_file():
                    paths.append(path)
        return [self._metadata(p) for p in sorted(paths)]

    def checkpoint_names(self, namespace: str) -> list[str]:
        root = local_path(self.check(namespace, True))
        return [p.name for p in root.glob("ckpt-*") if p.is_file() and p.resolve() == p]

    def delete(self, uri: str) -> None:
        local_path(self.check(uri, True)).unlink(missing_ok=True)
