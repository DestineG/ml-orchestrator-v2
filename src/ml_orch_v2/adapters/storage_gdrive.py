"""Drive control plane. rclone stays on the operator machine."""

import getpass
import hashlib
import http.client
import json
import math
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from copy import copy
from datetime import datetime
from io import BytesIO
from pathlib import Path
from tempfile import gettempdir
from urllib.parse import unquote, urlencode, urlsplit

from ..agent.node_agent import DRIVE, drive_find, drive_put, drive_url, request
from ..diagnostics import span
from ..protocols import (
    SMALL,
    Service,
    canonical,
    download_stream,
    join_uri,
    retry_api,
    retry_write,
    small,
)
from ..types import ComputeCapabilities, Json, ObjectMeta, ReadOnlyViolationError
from .remote import slot_lock

type PendingBindings = Callable[[], frozenset[str]]
_pending_credentials = ContextVar[PendingBindings | None]("pending_drive_credentials", default=None)


@contextmanager
def drive_observation(pending: PendingBindings) -> Iterator[None]:
    """Check live binding reservations, including renewals started during metadata I/O."""
    token = _pending_credentials.set(pending)
    try:
        yield
    finally:
        _pending_credentials.reset(token)


def _folder_lock_dir(remote: str) -> Path:
    # Controllers may share folder ancestors despite different state and temp roots.
    getuid = getattr(os, "getuid", None)
    user = str(getuid()) if getuid else getpass.getuser()
    key = hashlib.sha256(f"{user}\0{remote}".encode()).hexdigest()
    try:
        directory = Path.home() / ".ml-orch-v2" / "drive-locks" / key
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.access(directory, os.W_OK):
            return directory
    except OSError:
        pass
    return Path(gettempdir()) / f"ml-orch-v2-drive-{key}"


class RemoteObjectNotFoundError(FileNotFoundError):
    """The storage service confirmed that the requested Drive object is absent."""


class RcloneTransport:
    proxy = "auto"

    def __init__(
        self,
        command: tuple[str, ...] = ("rclone",),
        metadata_timeout_s: float = 300,
        extra_args: tuple[str, ...] = (),
        api_timeout_s: float = 15,
        proxy: str = "auto",
    ):
        if proxy not in ("auto", "direct"):
            raise ValueError("proxy must be 'auto' or 'direct'")
        self.proxy = proxy
        self.command = [*command, *extra_args, "--drive-skip-shortcuts"]
        self.metadata_timeout_s = metadata_timeout_s
        self.api_timeout_s = api_timeout_s
        self.root_ids: dict[str, str] = {}

    @staticmethod
    def path(uri: str) -> str:
        u = urlsplit(str(canonical(uri)))
        if u.scheme != "gdrive" or not re.fullmatch(r"[\w][\w.-]+", u.netloc):
            raise ReadOnlyViolationError(uri)
        return u.netloc + ":" + unquote(u.path).lstrip("/")

    @property
    def control_timeout_s(self) -> float:
        return min(self.metadata_timeout_s, max(self.api_timeout_s * 2, 30.0))

    def call(self, *args: str) -> bytes:
        timeout = self.metadata_timeout_s if "-R" in args else self.control_timeout_s
        try:
            with span("rclone") as fields:
                p = subprocess.run(
                    [*self.command, *args],
                    check=False,
                    capture_output=True,
                    timeout=timeout,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                fields["rc"] = p.returncode
        except subprocess.TimeoutExpired:
            raise TimeoutError("Drive metadata timed out") from None
        if p.returncode in (3, 4) and args[0] == "lsjson":
            raise RemoteObjectNotFoundError(args[-1])
        if p.returncode:
            if status := re.search(rb"\b(429|5\d\d)\b", p.stderr):
                raise OSError(int(status[1]), "Drive metadata request failed")
            if re.search(
                rb"(?i)(unexpected eof|eof|ssl|tls|timed?\s*out|connection\s+reset|broken\s+pipe|network\s+is\s+unreachable|temporary\s+failure)",
                p.stderr,
            ):
                raise ConnectionError("Drive metadata request failed")
            raise OSError("Drive metadata request failed")
        return p.stdout

    def token(self, remote: str, min_ttl_s: float = 1800) -> tuple[str, float]:
        for attempt in range(2):
            entry = json.loads(self.call("config", "dump"))[remote]
            if not hasattr(self, "root_ids"):
                self.root_ids = {}
            self.root_ids[remote] = entry.get("root_folder_id") or entry.get("team_drive") or "root"
            raw = entry["token"]
            token = json.loads(raw) if isinstance(raw, str) else raw
            expiry = datetime.fromisoformat(token["expiry"]).timestamp()
            now = time.time()
            if expiry - now >= min_ttl_s or (attempt and expiry > now):
                return str(token["access_token"]), expiry
            if attempt:
                break
            if entry.get("client_id") and entry.get("client_secret") and token.get("refresh_token"):
                form = urlencode(
                    {
                        "client_id": entry["client_id"],
                        "client_secret": entry["client_secret"],
                        "refresh_token": token["refresh_token"],
                        "grant_type": "refresh_token",
                    }
                ).encode()
                with (
                    span("oauth") as fields,
                    request(
                        "POST",
                        "https://oauth2.googleapis.com/token",
                        "",
                        getattr(self, "api_timeout_s", 15),
                        form,
                        {"Content-Type": "application/x-www-form-urlencoded"},
                        **({"proxy_mode": self.proxy} if self.proxy != "auto" else {}),
                    ) as response,
                ):
                    fields["rc"] = 0
                    fresh = json.load(response)
                return str(fresh["access_token"]), now + int(fresh["expires_in"])
            self.call("about", remote + ":", "--json")
        raise OSError("Drive authorization expired")

    root_id = "root"


class GDriveAdapter(Service):
    driver = "gdrive"
    _pending: PendingBindings | None = None

    def __init__(
        self,
        transport: RcloneTransport | None = None,
        readonly_roots: Iterable[str] = (),
        *,
        storage_id: str = "gdrive",
        root: str = "",
        remote: str = "",
        reachable_from: Iterable[str] = ("internet",),
        command: tuple[str, ...] = ("rclone",),
        metadata_timeout_s: float = 300,
        extra_args: tuple[str, ...] = (),
        api_base: str = DRIVE,
        api_timeout_s: float = 15,
        transfer_timeout_s: float = 120,
        proxy: str = "auto",
        state_root: Path | None = None,
    ):
        if proxy not in ("auto", "direct"):
            raise ValueError("proxy must be 'auto' or 'direct'")
        self.proxy = proxy
        self.state_root = state_root if state_root is not None else Path.home() / ".ml-orch-v2"
        super().__init__(
            storage_id,
            root or ("gdrive://" + remote + "/" if remote else ""),
            reachable_from,
            readonly_roots,
        )
        if not all(math.isfinite(t) and t > 0 for t in (api_timeout_s, transfer_timeout_s)):
            raise ValueError("invalid Drive timeout")
        self.api_timeout_s, self.transfer_timeout_s = api_timeout_s, transfer_timeout_s
        if transport is None:
            transport = RcloneTransport(command, metadata_timeout_s, extra_args, api_timeout_s, proxy)
        elif proxy == "direct" and transport.proxy != proxy:
            # A transport may also be used by another adapter with automatic proxy discovery.
            transport = copy(transport)
            transport.proxy = proxy
        self.transport = transport
        self.remote = urlsplit(self.root).netloc
        self.api = api_base.rstrip("/")
        self._tokens: dict[str, tuple[str, float]] = {}
        self._lock = threading.RLock()

    def path(self, uri: str, write: bool = False) -> str:
        path = self.transport.path(self.check(uri, write))
        remote = path.partition(":")[0]
        if self.remote and remote != self.remote:
            raise ReadOnlyViolationError(uri)
        return path

    def refresh_token(self, remote: str = "") -> str:
        return self.refresh_credentials(remote)[0]

    def refresh_credentials(self, remote: str) -> tuple[str, float]:
        remote = remote or self.remote
        if not remote or (self.remote and remote != self.remote):
            raise ValueError("missing or inconsistent Drive remote")
        token, expiry = retry_write(self.transport.token)(remote)
        with self._lock:
            if expiry >= self.expiry(remote):
                self._tokens[remote] = token, expiry
            return self._tokens[remote]

    def expiry(self, remote: str) -> float:
        with self._lock:
            return self._tokens.get(remote, ("", 0.0))[1]

    @property
    def token_expires_at(self) -> float:
        return self.expiry(self.remote)

    def for_observation(self) -> "GDriveAdapter":
        # Deadline recovery passes this service to a detached reader. Carry
        # the lookup across that thread boundary while sharing the token cache.
        pending = _pending_credentials.get()
        if pending is None:
            return self
        reader = copy(self)
        reader._pending = pending
        return reader

    def _cached_token(self, remote: str, min_ttl: float) -> str | None:
        with self._lock:
            if self.expiry(remote) > time.time() + min_ttl:
                return self._tokens[remote][0]
        if current := self._pending or _pending_credentials.get():
            pending = current()
            if self.storage_id in pending or f"{self.storage_id}:{remote}" in pending:
                raise TimeoutError("Drive credential renewal pending")
        return None

    def token(self, remote: str = "", min_ttl: float = 60) -> str:
        remote = remote or self.remote
        return self._cached_token(remote, min_ttl) or self.refresh_token(remote)

    def _metadata_read(self, uri: str, *flags: str) -> bytes:
        # rclone may initiate OAuth on any metadata read, including retries.
        path = self.path(uri)
        if self._pending or _pending_credentials.get():
            self._cached_token(urlsplit(uri).netloc, 60)
        return self.transport.call("lsjson", *flags, path)

    @retry_api
    def exists(self, uri: str) -> bool:
        try:
            row = json.loads(self._metadata_read(uri, "--stat"))
            return not bool(row.get("IsDir"))
        except RemoteObjectNotFoundError:
            return False

    @retry_api
    def stat(self, uri: str) -> ObjectMeta:
        row = json.loads(self._metadata_read(uri, "--stat", "--hash"))
        return self.metadata(uri, row)

    @staticmethod
    def metadata(uri: str, row: Json) -> ObjectMeta:
        hashes = {
            k.lower().replace("-", ""): v.lower() for k, v in (row.get("Hashes") or {}).items() if v
        }
        return ObjectMeta(
            uri, int(row["Size"]), hashes.get("sha256", ""), hashes.get("md5", ""), row.get("ID") or ""
        )

    @retry_api
    def list_tree(self, root_uri: str) -> list[ObjectMeta]:
        rows = json.loads(self._metadata_read(root_uri, "-R", "--files-only", "--hash"))
        return [self.metadata(join_uri(root_uri, *r["Path"].split("/")), r) for r in rows]

    @retry_write
    def folder(self, ns: str) -> str:
        remote, _, path = self.path(ns, True).partition(":")
        token = self.token(remote)
        with slot_lock(_folder_lock_dir(remote)):
            parent: str = getattr(self.transport, "root_ids", {}).get(remote, self.transport.root_id)
            for name in filter(None, path.split("/")):
                existing = drive_find(
                    self.api,
                    token,
                    parent,
                    name,
                    self.api_timeout_s,
                    folder=True,
                    proxy_mode=self.proxy,
                )
                if existing:
                    parent = existing
                    continue
                data = json.dumps(
                    {"name": name, "parents": [parent], "mimeType": "application/vnd.google-apps.folder"}
                ).encode()
                url = drive_url(self.api, "/drive/v3/files")
                with request(
                    "POST",
                    url,
                    token,
                    self.api_timeout_s,
                    data,
                    {"Content-Type": "application/json"},
                    proxy_mode=self.proxy,
                ) as r:
                    parent = json.load(r)["id"]
        return parent

    def bind(
        self,
        task_lease_id: str,
        read_items: list[Json],
        write_namespace: str | None,
        expires_at: float,
        compute_caps: ComputeCapabilities,
    ) -> Json:
        plan = super().bind(task_lease_id, read_items, write_namespace, expires_at, compute_caps)
        remotes = {self.path(i["uri"]).partition(":")[0] for i in read_items}
        if write_namespace:
            remotes.add(self.path(write_namespace, True).partition(":")[0])
        if len(remotes) > 1:
            raise ValueError("each Drive binding must use one remote")
        remote = next(iter(remotes), self.remote)
        for item in read_items:
            if not item.get("file_id"):
                item["file_id"] = self.stat(item["uri"]).file_id
        folder = self.folder(write_namespace) if write_namespace else None
        self.token(remote, 1800)
        with self._lock:
            token, expiry = self._tokens[remote]
        return plan | {
            "access_token": token,
            "token_expires_at": expiry,
            "api_timeout_s": self.api_timeout_s,
            "transfer_timeout_s": self.transfer_timeout_s,
            "api_base": self.api,
            "write_folder_id": folder,
            "proxy": self.proxy,
        }

    @contextmanager
    def _object_request(
        self, method: str, url: str, token: str, timeout: float
    ) -> Iterator[http.client.HTTPResponse]:
        # Only translate a 404 while opening a media request. A missing local
        # rclone binary or destination directory must remain an operational error.
        with ExitStack() as stack:
            try:
                response = stack.enter_context(
                    request(method, url, token, timeout, proxy_mode=self.proxy)
                )
            except FileNotFoundError as exc:
                raise RemoteObjectNotFoundError("Drive object not found") from exc
            yield response

    def download_to(self, uri: str, dest: Path) -> str:
        meta = self.stat(uri)
        url = drive_url(self.api, "/drive/v3/files/" + meta.file_id, alt="media")
        token = self.token(urlsplit(uri).netloc)
        return download_stream(
            lambda timeout: self._object_request("GET", url, token, timeout),
            dest,
            self.transfer_timeout_s,
        )

    def read_small(self, uri: str) -> bytes:
        # Defer before entering stat's retry loop if renewal is already pending.
        remote = urlsplit(uri).netloc
        if self._pending or _pending_credentials.get():
            self._cached_token(remote, 60)
        m = self.stat(uri)
        if m.size_bytes >= SMALL:
            raise ValueError("oversized control object")
        url = drive_url(self.api, "/drive/v3/files/" + m.file_id, alt="media")
        token = self.token(remote)

        @retry_api
        def read() -> bytes:
            with self._object_request("GET", url, token, self.api_timeout_s) as response:
                body = small(response.read(SMALL))
                if getattr(response, "length", None):
                    raise ConnectionError("incomplete Drive response")
                return body

        return read()

    @retry_write
    def put_small(self, uri: str, data: bytes) -> None:
        self.path(uri, True)
        parent, _, name = uri.rpartition("/")
        plan = {
            "api_base": self.api,
            "write_folder_id": self.folder(parent),
            "access_token": self.token(urlsplit(uri).netloc),
            "proxy": self.proxy,
        }
        drive_put(plan, unquote(name), BytesIO(small(data)), len(data), self.api_timeout_s)

    @retry_write
    def delete(self, uri: str) -> None:
        self.path(uri, True)
        with self._object_request(
            "DELETE",
            drive_url(self.api, "/drive/v3/files/" + self.stat(uri).file_id),
            self.token(urlsplit(uri).netloc),
            self.api_timeout_s,
        ):
            pass
