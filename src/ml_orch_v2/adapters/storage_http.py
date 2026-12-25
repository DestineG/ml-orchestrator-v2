"""Generic object endpoint. Signed request URLs stay in memory."""

import base64
import http.client
import json
import math
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from ..agent.node_agent import request
from ..http_scope import sign_scope
from ..protocols import SMALL, Service, join_uri, retry_api, small, stream_to, tree_parts
from ..types import ComputeCapabilities, Json, NoCompatibleAccess, ObjectMeta


def checked_token(token: str) -> str:
    if len(f"Authorization: Bearer {token}\r\n".encode()) > 32 * 1024:
        raise NoCompatibleAccess("HTTP Authorization exceeds 32 KiB; use input_roots or code_root")
    return token


class HTTPStorageAdapter(Service):
    driver = "http"

    def __init__(
        self,
        base_url: str,
        storage_id: str = "http",
        *,
        reachable_from: Iterable[str] = ("internet",),
        token_env: str | None = None,
        bearer_token: str = "",
        presigned_urls: dict[str, str] | None = None,
        readonly_roots: Iterable[str] = (),
        timeout: float | None = None,
        api_timeout_s: float | None = None,
        transfer_timeout_s: float | None = None,
        auth_mode: str | None = None,
        proxy: str = "auto",
    ):
        super().__init__(storage_id, base_url, reachable_from, readonly_roots)
        if urlsplit(self.root).scheme not in ("http", "https"):
            raise ValueError("expected HTTP storage endpoint")
        if proxy not in ("auto", "direct"):
            raise ValueError("proxy must be 'auto' or 'direct'")
        self.proxy = proxy
        self.token_env, self.bearer_token = token_env, bearer_token
        self.urls = presigned_urls or {}
        self.timeout = 15.0 if timeout is None else timeout
        self.api_timeout_s = self.timeout if api_timeout_s is None else api_timeout_s
        self.transfer_timeout_s = (
            (120.0 if timeout is None else timeout) if transfer_timeout_s is None else transfer_timeout_s
        )
        if not all(math.isfinite(t) and t > 0 for t in (self.api_timeout_s, self.transfer_timeout_s)):
            raise ValueError("invalid HTTP timeout")
        has_key = bool(token_env or bearer_token)
        self.auth_mode = (
            auth_mode
            if auth_mode is not None
            else ("presigned" if self.urls else "scoped" if has_key else "anonymous")
        )
        if (
            self.auth_mode not in ("anonymous", "scoped", "bearer", "presigned")
            or has_key != (self.auth_mode in ("scoped", "bearer"))
            or bool(self.urls) != (self.auth_mode == "presigned")
            or (token_env and bearer_token)
        ):
            raise ValueError("inconsistent HTTP authentication settings")

    def require_read(self, uri: str) -> None:
        self.endpoint("GET", uri)

    def require_write(self) -> None:
        if self.auth_mode == "presigned":
            raise NoCompatibleAccess("static presigned URLs are read-only")
        _ = self.token

    @property
    def token(self) -> str:
        token = os.environ[self.token_env] if self.token_env else self.bearer_token
        if not token and self.auth_mode in ("scoped", "bearer"):
            raise NoCompatibleAccess("missing HTTP credential")
        return checked_token(token)

    def scoped_token(self, items: list[Json], namespace: str | None, expires_at: float) -> str:
        reads: set[str] = set()
        prefixes: set[str] = set()
        for item in items:
            if prefix := item.get("read_prefix"):
                prefix = self.check(prefix)
                tree_parts(prefix, item["uri"])
                prefixes.add(prefix)
            else:
                reads.add(item["uri"])
        return checked_token(
            sign_scope(self.token, reads, namespace, expires_at, read_prefixes=prefixes)
        )

    def preflight(self, items: list[Json], namespace: str | None) -> None:
        if self.auth_mode == "scoped":
            # Reserve enough space for a full precision JSON timestamp.
            self.scoped_token(items, namespace, sys.float_info.max)

    def bind(
        self,
        task_lease_id: str,
        read_items: list[Json],
        write_namespace: str | None,
        expires_at: float,
        compute_caps: ComputeCapabilities,
    ) -> Json:
        if write_namespace:
            self.require_write()
        plan = super().bind(task_lease_id, read_items, write_namespace, expires_at, compute_caps)
        reads = {i["uri"] for i in read_items}
        urls: dict[str, str] = {}
        if self.auth_mode == "presigned":
            for uri in reads:
                urls["GET " + uri] = self.endpoint("GET", uri)[0]
        scoped = self.auth_mode == "scoped"
        token = self.scoped_token(read_items, plan["namespace"], expires_at) if scoped else self.token
        return plan | {
            "access_token": token,
            "auth_mode": self.auth_mode,
            "urls": urls,
            "api_timeout_s": self.api_timeout_s,
            "transfer_timeout_s": self.transfer_timeout_s,
            "token_expires_at": expires_at if scoped else None,
            "proxy": self.proxy,
        }

    def endpoint(self, method: str, uri: str) -> tuple[str, str]:
        path = self.check(uri, method in ("DELETE", "PUT"))
        if self.auth_mode == "presigned":
            url = self.urls.get(method + " " + path, self.urls.get(path, ""))
            if method not in ("GET", "HEAD") or urlsplit(url).scheme not in ("http", "https"):
                raise NoCompatibleAccess("missing presigned read URL")
            return url, ""
        return path, self.token

    @retry_api
    def download_to(self, uri: str, dest: Path) -> str:
        url, token = self.endpoint("GET", uri)
        chunk_timeout = min(self.transfer_timeout_s, 60.0)
        try:
            with request("GET", url, token, chunk_timeout, proxy_mode=self.proxy) as response:
                return stream_to(response, dest, stall_timeout_s=chunk_timeout)
        except http.client.HTTPException as exc:
            raise OSError("HTTP download failed") from exc

    @retry_api
    def call(
        self, method: str, uri: str, data: bytes | None = None, query: str = ""
    ) -> tuple[Json, bytes]:
        url, token = self.endpoint(method, uri)
        if query and self.auth_mode == "presigned":
            raise NoCompatibleAccess("presigned directory listings are unsupported")
        url += query
        try:
            with request(
                method, url, token, self.api_timeout_s, data, proxy_mode=self.proxy
            ) as response:
                return {k.lower(): v for k, v in response.getheaders()}, small(response.read(SMALL))
        except http.client.HTTPException as exc:
            raise OSError("HTTP storage unavailable") from exc

    def stat(self, uri: str) -> ObjectMeta:
        h, _ = self.call("HEAD", uri)
        sha = h.get("x-checksum-sha256", "")
        digest = h.get("digest", "")
        if encoded := h.get("x-amz-checksum-sha256") or (
            digest[8:] if digest.lower().startswith("sha-256=") else ""
        ):
            sha = base64.b64decode(encoded).hex()
        etag = h.get("etag", "")
        md5 = base64.b64decode(h["content-md5"]).hex() if "content-md5" in h else ""
        return ObjectMeta(uri, int(h["content-length"]), sha, md5, etag=etag)

    def read_small(self, uri: str) -> bytes:
        return self.call("GET", uri)[1]

    def put_small(self, uri: str, data: bytes) -> None:
        self.call("PUT", uri, small(data))

    def delete(self, uri: str) -> None:
        self.call("DELETE", uri)

    def checkpoint_names(self, namespace: str) -> list[str]:
        return [row["path"] for row in self._listing(namespace, "&checkpoints=1")]

    def _listing(self, root_uri: str, extra: str = "") -> list[Json]:
        rows = []
        seen = set()
        cursor = ""
        while True:
            query = "?list=1" + extra + ("&" + urlencode({"cursor": cursor}) if cursor else "")
            headers, body = self.call("GET", root_uri, query=query)
            page = json.loads(body)
            if not isinstance(page, list):
                raise TypeError("invalid HTTP listing")
            rows.extend(page)
            cursor = headers.get("x-next-cursor", "")
            if not cursor:
                break
            if cursor in seen or not page:
                raise ValueError("invalid listing cursor")
            seen.add(cursor)
        return rows

    def list_tree(self, root_uri: str) -> list[ObjectMeta]:
        return [
            ObjectMeta(
                join_uri(root_uri, *row["path"].split("/")),
                int(row["size"]),
                (row.get("sha256") or "").lower(),
                (row.get("md5") or "").lower(),
                etag=row.get("etag") or "",
            )
            for row in self._listing(root_uri)
        ]
