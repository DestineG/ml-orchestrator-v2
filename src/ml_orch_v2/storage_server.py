"""Independent HTTP object service. Bind loopback by default. Terminate TLS upstream."""

import argparse
import hashlib
import json
import os
import re
import shutil
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import BinaryIO, cast
from urllib.parse import parse_qs, unquote, urlsplit

from .adapters.storage_local import LocalFSStorage
from .agent.node_agent import CHUNK, atomic_copy, replace_file, resolve_path
from .http_scope import authorized
from .protocols import SMALL, component
from .types import ReadOnlyViolationError


def server(
    root: Path, host: str = "127.0.0.1", port: int = 0, token: str = "", *, partial_ttl_s: float = 86400
) -> ThreadingHTTPServer:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    storage = LocalFSStorage(root=str(root))

    partials = root / ".orch-uploads"
    locks = [threading.Lock() for _ in range(64)]

    class ObjectServer(ThreadingHTTPServer):
        next_sweep = 0.0

        def service_actions(self) -> None:
            super().service_actions()
            if time.monotonic() < self.next_sweep:
                return
            self.next_sweep = time.monotonic() + min(60, partial_ttl_s)
            with suppress(OSError):
                if not partials.is_dir() or partials.resolve() != partials:
                    return
                for temp in partials.iterdir():
                    key = temp.name.removesuffix(".part")
                    if not re.fullmatch("[0-9a-f]{64}", key):
                        continue
                    lock = locks[hash(key) % len(locks)]
                    if not lock.acquire(blocking=False):
                        continue
                    try:
                        with suppress(OSError):
                            if (
                                temp.is_file()
                                and not temp.is_symlink()
                                and time.time() - temp.stat().st_mtime > partial_ttl_s
                            ):
                                temp.unlink()
                    finally:
                        lock.release()

    class Handler(BaseHTTPRequestHandler):
        def listing(self, path: Path, cursor: int, checkpoints: bool) -> None:
            if cursor < 0 or not path.is_dir():
                raise ValueError()
            files = sorted(
                p
                for p in (path.glob("ckpt-*") if checkpoints else path.rglob("*"))
                if partials not in p.parents and p.is_file() and p.resolve() == p
            )
            rows: list[bytes] = []
            length = 2
            for p in files[cursor:]:
                meta = None if checkpoints else storage.stat(str(p))
                row = json.dumps(
                    {
                        "path": p.relative_to(path).as_posix(),
                        "size": meta.size_bytes if meta else p.stat().st_size,
                        "sha256": meta.sha256 if meta else "",
                    }
                ).encode()
                if length + len(row) + 1 >= SMALL:
                    if not rows:
                        raise ValueError()
                    break
                rows.append(row)
                length += len(row) + 1
            body = b"[" + b",".join(rows) + b"]"
            self.send_response(200)
            if cursor + len(rows) < len(files):
                self.send_header("X-Next-Cursor", str(cursor + len(rows)))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def chunk(self, path: Path, length: int) -> None:
            sha = self.headers.get("X-Checksum-Sha256", "")
            span = re.fullmatch(r"bytes (?:(\d+)-(\d+)|\*)/(\d+)", self.headers["Content-Range"])
            if not span or not re.fullmatch("[0-9a-f]{64}", sha) or length > CHUNK:
                raise ValueError()
            total = int(span[3])
            if (span[1] is None and length) or (
                span[1] is not None
                and (not length or int(span[2]) >= total or int(span[2]) + 1 != int(span[1]) + length)
            ):
                raise ValueError()
            key = hashlib.sha256(f"{path}/{sha}/{total}".encode()).hexdigest()
            partials.mkdir(mode=0o700, exist_ok=True)
            temp = partials / (key + ".part")
            data = self.rfile.read(length)
            if len(data) != length or temp.resolve() != temp:
                raise ValueError()
            with locks[hash(key) % len(locks)]:
                offset = temp.stat().st_size if temp.exists() else 0
                if (
                    not length
                    and not offset
                    and path.is_file()
                    and path.stat().st_size == total
                    and storage.stat(str(path)).sha256 == sha
                ):
                    offset = total
                elif length:
                    if int(span[1]) != offset:
                        self.send_error(409)
                        return
                    with temp.open("ab") as dest:
                        dest.write(data)
                        dest.flush()
                        os.fsync(dest.fileno())
                    offset += length
                if offset == total:
                    if temp.exists():
                        if storage.stat(str(temp)).sha256 != sha:
                            temp.unlink()
                            raise ValueError()
                        path.parent.mkdir(parents=True, exist_ok=True)
                        replace_file(temp, path)
                    self.send_response(201)
                    self.send_header("X-Checksum-Sha256", sha)
                else:
                    self.send_response(308)
                    self.send_header("Upload-Offset", str(offset))
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            pass

        def send_object(self, path: Path) -> None:
            # Writers atomically replace paths. Keep the snapshot open through
            # the body so a concurrent PUT cannot change what the headers mean.
            with path.open("rb") as source:
                size = os.fstat(source.fileno()).st_size
                offset = 0
                if value := self.headers.get("Range"):
                    match = re.fullmatch(r"bytes=(\d+)-", value)
                    if not match or (offset := int(match[1])) >= size:
                        self.send_error(416)
                        return
                digest = hashlib.file_digest(source, "sha256").hexdigest()
                self.send_response(206 if offset else 200)
                if offset:
                    self.send_header("Content-Range", f"bytes {offset}-{size - 1}/{size}")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(size - offset))
                self.send_header("X-Checksum-Sha256", digest)
                self.send_header("ETag", f'"{digest}"')
                self.end_headers()
                if self.command == "GET":
                    source.seek(offset)
                    shutil.copyfileobj(source, self.wfile)

        def handle_object(self) -> None:
            try:
                url = urlsplit(self.path)
                parts = [component(p) for p in unquote(url.path).split("/") if p]
                relative = "/" + "/".join(parts)
                params = parse_qs(url.query)
                listing = params.get("list") == ["1"]
                if parts and parts[0].casefold() == partials.name:
                    raise ReadOnlyViolationError()
                if not authorized(
                    token,
                    self.headers.get("Authorization", ""),
                    relative,
                    self.command,
                    listing,
                ):
                    self.send_error(403)
                    return
                path = root.joinpath(*parts)
                # A first heartbeat can create this namespace during a receipt lookup.
                if resolve_path(path) != path:
                    raise ReadOnlyViolationError()
                if self.command == "OPTIONS":
                    self.send_response(204)
                    self.send_header("X-Orch-Upload", "range-v1")
                elif self.command == "PUT":
                    n = int(self.headers["Content-Length"])
                    if n < 0:
                        raise ValueError()
                    if "Content-Range" in self.headers:
                        self.chunk(path, n)
                        return
                    atomic_copy(path, cast(BinaryIO, self.rfile), n)
                    self.send_response(201)
                elif self.command == "DELETE":
                    storage.delete(str(path))
                    self.send_response(204)
                elif listing:
                    self.listing(
                        path, int(params.get("cursor", ["0"])[0]), params.get("checkpoints") == ["1"]
                    )
                    return
                else:
                    self.send_object(path)
                    return
                self.end_headers()
            except FileNotFoundError:
                self.send_error(404)
            except (ValueError, TypeError, ReadOnlyViolationError, PermissionError, IsADirectoryError):
                self.send_error(400)
            except ConnectionError:
                return

        do_GET = do_HEAD = do_PUT = do_DELETE = do_OPTIONS = handle_object

    return ObjectServer((host, port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8080, type=int)
    args = parser.parse_args()
    with server(args.root, args.host, args.port, os.getenv("ML_ORCH_STORAGE_TOKEN", "")) as httpd:
        httpd.serve_forever()
