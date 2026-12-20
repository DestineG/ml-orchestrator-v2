"""Drive control plane. rclone stays on the operator machine."""

import json
import re
import subprocess
import time
from collections.abc import Iterable
from datetime import datetime
from io import BytesIO
from pathlib import Path
from tempfile import gettempdir
from urllib.parse import unquote, urlencode, urlsplit

from ..agent.node_agent import DRIVE, drive_find, drive_put, drive_url, request
from ..diagnostics import span
from ..protocols import SMALL, Service, canonical, join_uri, small, stream_to
from ..types import ComputeCapabilities, Json, ObjectMeta, ReadOnlyViolationError
from .remote import slot_lock


class RcloneTransport:
    def __init__(
        self,
        command: tuple[str, ...] = ("rclone",),
        metadata_timeout_s: float = 300,
        extra_args: tuple[str, ...] = (),
    ):
        self.command = [*command, *extra_args, "--drive-skip-shortcuts"]
        self.metadata_timeout_s = metadata_timeout_s

    @staticmethod
    def path(uri: str) -> str:
        u = urlsplit(str(canonical(uri)))
        if u.scheme != "gdrive" or not re.fullmatch(r"[\w][\w.-]+", u.netloc):
            raise ReadOnlyViolationError(uri)
        return u.netloc + ":" + unquote(u.path).lstrip("/")

    def call(self, *args: str) -> bytes:
        try:
            with span("rclone") as fields:
                p = subprocess.run(
                    [*self.command, *args],
                    check=False,
                    capture_output=True,
                    timeout=self.metadata_timeout_s,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                fields["rc"] = p.returncode
        except subprocess.TimeoutExpired:
            raise TimeoutError("Drive metadata timed out") from None
        if p.returncode in (3, 4):
            raise FileNotFoundError(args[-1])
        if p.returncode:
            raise OSError("Drive metadata request failed")
        return p.stdout

    def token(self, remote: str, min_ttl_s: float = 1800) -> tuple[str, float]:
        for attempt in range(2):
            entry = json.loads(self.call("config", "dump"))[remote]
            if entry.get("root_folder_id") or entry.get("team_drive"):
                self.root_id = entry.get("root_folder_id") or entry["team_drive"]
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
                        15,
                        form,
                        {"Content-Type": "application/x-www-form-urlencoded"},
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
    ):
        super().__init__(
            storage_id,
            root or ("gdrive://" + remote + "/" if remote else ""),
            reachable_from,
            readonly_roots,
        )
        self.transport = transport or RcloneTransport(command, metadata_timeout_s, extra_args)
        self.remote = urlsplit(self.root).netloc
        self.api = api_base.rstrip("/")
        self._token = ""
        self.token_expires_at = 0.0

    def path(self, uri: str, write: bool = False) -> str:
        path = self.transport.path(self.check(uri, write))
        remote = path.partition(":")[0]
        if self.remote and remote != self.remote:
            raise ReadOnlyViolationError(uri)
        self.remote = remote
        return path

    def refresh_token(self, remote: str = "") -> str:
        remote = remote or self.remote
        if not remote or (self.remote and remote != self.remote):
            raise ValueError("missing or inconsistent Drive remote")
        self.remote = remote
        token, expiry = self.transport.token(remote)
        if expiry >= self.token_expires_at:
            self._token, self.token_expires_at = token, expiry
        return self._token

    def token(self) -> str:
        return self._token if self.token_expires_at > time.time() + 60 else self.refresh_token()

    def stat(self, uri: str) -> ObjectMeta:
        row = json.loads(self.transport.call("lsjson", "--stat", "--hash", self.path(uri)))
        return self.metadata(uri, row)

    @staticmethod
    def metadata(uri: str, row: Json) -> ObjectMeta:
        hashes = {k.lower().replace("-", ""): v.lower() for k, v in row.get("Hashes", {}).items()}
        return ObjectMeta(
            uri, int(row["Size"]), hashes.get("sha256", ""), hashes.get("md5", ""), row["ID"]
        )

    def list_tree(self, root_uri: str) -> list[ObjectMeta]:
        rows = json.loads(
            self.transport.call("lsjson", "-R", "--files-only", "--hash", self.path(root_uri))
        )
        return [self.metadata(join_uri(root_uri, *r["Path"].split("/")), r) for r in rows]

    def folder(self, ns: str) -> str:
        path = self.path(ns, True).partition(":")[2]
        token = self.token()
        # All paths on this remote may share an as-yet uncreated ancestor.
        with slot_lock(Path(gettempdir()) / "ml-orch-v2-drive" / self.remote):
            parent = self.transport.root_id
            for name in filter(None, path.split("/")):
                existing = drive_find(self.api, token, parent, name, 15, folder=True)
                if existing:
                    parent = existing
                    continue
                data = json.dumps(
                    {"name": name, "parents": [parent], "mimeType": "application/vnd.google-apps.folder"}
                ).encode()
                url = drive_url(self.api, "/drive/v3/files")
                with request("POST", url, token, 15, data, {"Content-Type": "application/json"}) as r:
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
        for item in read_items:
            self.path(item["uri"])
            if not item.get("file_id"):
                item["file_id"] = self.stat(item["uri"]).file_id
        folder = self.folder(write_namespace) if write_namespace else None
        if self.token_expires_at < time.time() + 1800:
            self.refresh_token()
        return plan | {
            "access_token": self.token(),
            "token_expires_at": self.token_expires_at,
            "api_base": self.api,
            "write_folder_id": folder,
        }

    def download_to(self, uri: str, dest: Path) -> str:
        meta = self.stat(uri)
        with request(
            "GET", drive_url(self.api, "/drive/v3/files/" + meta.file_id, alt="media"), self.token(), 120
        ) as response:
            return stream_to(response, dest)

    def read_small(self, uri: str) -> bytes:
        m = self.stat(uri)
        if m.size_bytes >= SMALL:
            raise ValueError("oversized control object")
        with request(
            "GET", drive_url(self.api, "/drive/v3/files/" + m.file_id, alt="media"), self.token(), 15
        ) as response:
            return small(response.read(SMALL))

    def put_small(self, uri: str, data: bytes) -> None:
        self.path(uri, True)
        parent, _, name = uri.rpartition("/")
        plan = {
            "api_base": self.api,
            "write_folder_id": self.folder(parent),
            "access_token": self.token(),
        }
        drive_put(plan, unquote(name), BytesIO(small(data)), len(data), 15)

    def delete(self, uri: str) -> None:
        self.path(uri, True)
        with request(
            "DELETE", drive_url(self.api, "/drive/v3/files/" + self.stat(uri).file_id), self.token(), 15
        ):
            pass
