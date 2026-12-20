"""Generic object endpoint. Signed request URLs stay in memory."""

import base64
import http.client
import json
import os
from collections.abc import Iterable
from urllib.parse import urlsplit

from ..agent.node_agent import request
from ..protocols import SMALL, Service, join_uri, small
from ..types import ComputeCapabilities, Json, ObjectMeta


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
        timeout: float = 15,
    ):
        super().__init__(storage_id, base_url, reachable_from, readonly_roots)
        if urlsplit(self.root).scheme not in ("http", "https"):
            raise ValueError("expected HTTP storage endpoint")
        self.token = os.environ[token_env] if token_env else bearer_token
        self.urls = presigned_urls or {}
        self.timeout = timeout

    def bind(
        self,
        task_lease_id: str,
        read_items: list[Json],
        write_namespace: str | None,
        expires_at: float,
        compute_caps: ComputeCapabilities,
    ) -> Json:
        plan = super().bind(task_lease_id, read_items, write_namespace, expires_at, compute_caps)
        reads = {i["uri"] for i in read_items}
        urls = {
            k: v
            for k, v in self.urls.items()
            if k.removeprefix("GET ") in reads
            or (write_namespace and k.removeprefix("PUT ").startswith(write_namespace + "/"))
        }
        return plan | {"access_token": self.token, "urls": urls}

    def call(
        self, method: str, uri: str, data: bytes | None = None, query: str = ""
    ) -> tuple[Json, bytes]:
        path = self.check(uri, method in ("DELETE", "PUT"))
        url = self.urls.get(method + " " + path, self.urls.get(path, path)) + query
        token = self.token if urlsplit(url).netloc == urlsplit(self.root).netloc else ""
        try:
            with request(method, url, token, self.timeout, data) as response:
                return {k.lower(): v for k, v in response.getheaders()}, small(response.read(SMALL))
        except http.client.HTTPException as exc:
            raise OSError("HTTP storage unavailable") from exc

    def stat(self, uri: str) -> ObjectMeta:
        h, _ = self.call("HEAD", uri)
        sha = h.get("x-checksum-sha256", "")
        if encoded := h.get("x-amz-checksum-sha256") or h.get("digest", "").removeprefix("sha-256="):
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

    def list_tree(self, root_uri: str) -> list[ObjectMeta]:
        rows = json.loads(self.call("GET", root_uri, query="?list=1")[1])
        return [
            ObjectMeta(join_uri(root_uri, *row["path"].split("/")), int(row["size"])) for row in rows
        ]
