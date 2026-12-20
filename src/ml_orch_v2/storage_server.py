"""Independent HTTP object service. Bind loopback by default. Terminate TLS upstream."""

import argparse
import json
import os
import re
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import BinaryIO, cast
from urllib.parse import unquote, urlsplit

from .adapters.storage_local import LocalFSStorage
from .agent.node_agent import atomic_copy
from .http_scope import authorized
from .protocols import component
from .types import ReadOnlyViolationError


def server(root: Path, host: str = "127.0.0.1", port: int = 0, token: str = "") -> ThreadingHTTPServer:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    storage = LocalFSStorage(root=str(root))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def handle_object(self) -> None:
            try:
                url = urlsplit(self.path)
                parts = [component(p) for p in unquote(url.path).split("/") if p]
                relative = "/" + "/".join(parts)
                if not authorized(
                    token,
                    self.headers.get("Authorization", ""),
                    relative,
                    self.command,
                    url.query == "list=1",
                ):
                    self.send_error(403)
                    return
                path = root.joinpath(*parts)
                if path.resolve() != path:
                    raise ReadOnlyViolationError()
                if self.command == "PUT":
                    n = int(self.headers["Content-Length"])
                    if n < 0:
                        raise ValueError()
                    atomic_copy(path, cast(BinaryIO, self.rfile), n)
                    self.send_response(201)
                elif self.command == "DELETE":
                    storage.delete(str(path))
                    self.send_response(204)
                elif url.query == "list=1":
                    data = json.dumps(
                        [
                            {
                                "path": Path(m.uri).relative_to(path).as_posix(),
                                "size": m.size_bytes,
                                "sha256": m.sha256,
                            }
                            for m in storage.list_tree(str(path))
                        ]
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                else:
                    meta = storage.stat(str(path))
                    offset = 0
                    if value := self.headers.get("Range"):
                        match = re.fullmatch(r"bytes=(\d+)-", value)
                        if not match or (offset := int(match[1])) >= meta.size_bytes:
                            self.send_error(416)
                            return
                    self.send_response(206 if offset else 200)
                    if offset:
                        self.send_header(
                            "Content-Range", f"bytes {offset}-{meta.size_bytes - 1}/{meta.size_bytes}"
                        )
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(meta.size_bytes - offset))
                    self.send_header("X-Checksum-Sha256", meta.sha256)
                    self.send_header("ETag", f'"{meta.sha256}"')
                    self.end_headers()
                    if self.command == "GET":
                        with path.open("rb") as f:
                            f.seek(offset)
                            shutil.copyfileobj(f, self.wfile)
                    return
                self.end_headers()
            except FileNotFoundError:
                self.send_error(404)
            except (ValueError, TypeError, ReadOnlyViolationError, PermissionError, IsADirectoryError):
                self.send_error(400)
            except ConnectionError:
                return

        do_GET = do_HEAD = do_PUT = do_DELETE = handle_object

    return ThreadingHTTPServer((host, port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8080, type=int)
    args = parser.parse_args()
    with server(args.root, args.host, args.port, os.getenv("ML_ORCH_STORAGE_TOKEN", "")) as httpd:
        httpd.serve_forever()
