"""Drive transport lives on the master. Each task namespace has a single proxy writer."""

import hashlib
import json
import re
import secrets
import subprocess
import threading
from collections.abc import Iterable, Iterator
from contextlib import suppress
from typing import Protocol
from urllib.parse import unquote, urlsplit

from ..protocols import Ack, canonical, component, join_uri, overlaps, within
from ..types import ListPage, ObjectMeta, PutResult, ReadOnlyViolationError
from .storage_local import CHUNK, LocalFSStorage


class DriveTransport(Protocol):
    def read(self, uri: str) -> Iterator[bytes]: ...
    def write(self, uri: str, stream: Iterable[bytes], ack: Ack | None) -> None:
        """Commit one complete Drive revision on success."""
        ...

    def move(self, src: str, dst: str) -> None: ...
    def delete(self, uri: str) -> None: ...
    def tree(self, root: str) -> list[ObjectMeta]: ...


class RcloneTransport:
    """gdrive://remote/path references a preconfigured local rclone remote."""

    def path(self, uri: str) -> str:
        u = urlsplit(str(canonical(uri)))
        if u.scheme != "gdrive" or not re.fullmatch(r"[\w][\w.-]*", u.netloc):
            raise ReadOnlyViolationError(uri)
        return u.netloc + ":" + unquote(u.path).lstrip("/")

    def call(self, *args: str) -> bytes:
        p = subprocess.run(
            ["rclone", "--drive-skip-shortcuts", *args], capture_output=True, timeout=120, check=False
        )
        if p.returncode in (3, 4):
            raise FileNotFoundError(args[-1])
        if p.returncode:
            raise OSError(p.stderr.decode(errors="replace"))
        return p.stdout

    def read(self, uri: str) -> Iterator[bytes]:
        with subprocess.Popen(
            ["rclone", "--drive-skip-shortcuts", "cat", self.path(uri)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as p:
            assert p.stdout
            with p.stdout:
                while data := p.stdout.read(CHUNK):
                    yield data
            if p.wait() in (3, 4):
                raise FileNotFoundError(uri)
            if p.returncode:
                raise OSError("rclone cat failed")

    def write(self, uri: str, stream: Iterable[bytes], ack: Ack | None) -> None:
        # Read transfer counters concurrently so neither pipe can block the other.
        cmd = [
            "rclone",
            "--drive-skip-shortcuts",
            "rcat",
            self.path(uri),
            "--use-json-log",
            "--stats=1s",
            "--stats-log-level=NOTICE",
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as p:
            assert p.stdin and p.stderr
            errors: list[Exception] = []
            high = 0

            def progress() -> None:
                nonlocal high
                assert p.stderr
                try:
                    for line in p.stderr:
                        count = json.loads(line).get("stats", {}).get("bytes", 0)
                        if ack and count > high:
                            ack(count)
                            high = count
                except Exception as exc:  # noqa: BLE001 - relay cancellation to the upload thread
                    errors.append(exc)
                    p.kill()

            reader = threading.Thread(target=progress, daemon=True)
            reader.start()
            total = 0
            try:
                with p.stdin as pipe:
                    for data in stream:
                        total += pipe.write(data)
                p.wait()
            finally:
                if p.poll() is None:
                    p.kill()
                reader.join()
                if errors:
                    raise errors[0]
            if p.returncode:
                raise OSError("rclone upload failed")
            if ack and total > high:
                ack(total)

    def move(self, src: str, dst: str) -> None:
        self.call("moveto", "--immutable", self.path(src), self.path(dst))

    def delete(self, uri: str) -> None:
        self.call("deletefile", self.path(uri))

    def tree(self, root: str) -> list[ObjectMeta]:
        rows = json.loads(self.call("lsjson", "-R", "--files-only", self.path(root)))
        return [ObjectMeta(join_uri(root, *row["Path"].split("/")), row["Size"]) for row in rows]


class GDriveAdapter:
    storage_id = "gdrive"
    _publish = threading.Lock()

    def __init__(self, transport: DriveTransport | None = None, readonly_roots: Iterable[str] = ()):
        self.transport = transport or RcloneTransport()
        self.readonly = tuple(map(canonical, readonly_roots))

    def guard(self, ns: str) -> str:
        path = canonical(ns)
        if (
            not isinstance(path, str)
            or not path.startswith("gdrive://")
            or any(overlaps(path, r) for r in self.readonly)
        ):
            raise ReadOnlyViolationError(ns)
        return path

    def get(self, uri: str) -> Iterator[bytes]:
        path = canonical(uri)
        if isinstance(path, str):
            return self.transport.read(path)
        return LocalFSStorage().get(str(path))

    def latest(self, namespace: str) -> dict[str, str | int]:
        try:
            return dict(json.loads(b"".join(self.get(join_uri(namespace, "latest.json")))))
        except FileNotFoundError:
            return {}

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
        ns = self.guard(namespace)
        dst = join_uri(ns, component(kind), str(seq), component(name))
        tmp = join_uri(ns, ".part-" + secrets.token_hex(12))
        digest = hashlib.sha256()
        size = 0

        def chunks() -> Iterator[bytes]:
            nonlocal size
            for block in stream:
                digest.update(block)
                size += len(block)
                yield block

        moved = False
        try:
            self.transport.write(tmp, chunks(), on_ack)
            if size_bytes is not None and size != size_bytes:
                raise ValueError("length mismatch")
            result = PutResult(dst, size, digest.hexdigest())
            # Do not queue receipts behind checkpoint publication.
            if kind == "checkpoint":
                with self._publish:
                    moved = self.install(tmp, result)
                    if int(self.latest(ns).get("seq", 0)) < seq:
                        payload = json.dumps(result.ref(kind) | {"seq": seq}).encode()
                        self.transport.write(join_uri(ns, "latest.json"), [payload], None)
            else:
                moved = self.install(tmp, result)
            return result
        finally:
            if not moved:
                with suppress(OSError):
                    self.transport.delete(tmp)

    def install(self, tmp: str, result: PutResult) -> bool:
        existing = hashlib.sha256()
        try:
            for block in self.get(result.uri):
                existing.update(block)
        except FileNotFoundError:
            self.transport.move(tmp, result.uri)
            return True
        if existing.hexdigest() != result.sha256:
            raise ValueError("immutable object")
        return False

    def list_tree(self, root_uri: str) -> list[ObjectMeta]:
        root = canonical(root_uri)
        if not isinstance(root, str):
            return LocalFSStorage().list_tree(str(root))
        return sorted(
            (
                m
                for m in self.transport.tree(root)
                if "/.part-" not in m.uri and within(canonical(m.uri), root)
            ),
            key=lambda m: m.uri,
        )

    def list(
        self, namespace: str, kind: str | None = None, cursor: str | None = None, limit: int = 100
    ) -> ListPage:
        items = [
            m
            for m in self.list_tree(join_uri(namespace, kind) if kind else namespace)
            if m.uri > (cursor or "") and m.uri != join_uri(namespace, "latest.json")
        ]
        return ListPage(items[:limit], items[limit - 1].uri if 0 < limit < len(items) else None)

    def prune(self, namespace: str, keep_uris: frozenset[str]) -> int:
        ns = self.guard(namespace)
        with self._publish:
            keep = {*keep_uris, join_uri(ns, "latest.json"), self.latest(ns).get("uri")}
            remove = [m.uri for m in self.list_tree(ns) if m.uri not in keep]
            for uri in remove:
                self.transport.delete(self.guard(uri))
            return len(remove)
