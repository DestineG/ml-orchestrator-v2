"""Read optional per-state-directory targets. Importing never contacts a provider."""

import hashlib
import ipaddress
import re
import tomllib
from dataclasses import replace
from pathlib import Path
from urllib.parse import unquote, urlsplit

from ..protocols import (
    ComputeAdapter,
    StorageService,
    canonical,
    component,
    join_uri,
    tree_parts,
    within,
)
from ..types import Json, ObjectMeta, ReadOnlyViolationError
from ._transport import ssh_options
from .compute_autodl import AutoDLAdapter
from .compute_colab import ColabAdapter
from .compute_local import LocalProcessCompute
from .compute_mock import MockCloudCompute
from .compute_slurm import SlurmAdapter
from .compute_ssh import SSHAdapter
from .storage_gdrive import GDriveAdapter
from .storage_http import HTTPStorageAdapter
from .storage_local import LocalFSStorage


def settings(root: Path) -> Json:
    path = root / "targets.toml"
    return tomllib.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def _resolve_target_paths(params: Json, state_root: Path | None, provider: str, *keys: str) -> None:
    for key in keys:
        value = params.get(key)
        if not isinstance(value, str) or not value:
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            if state_root is None:
                raise ValueError(f"relative {provider} {key} requires state_root")
            path = (state_root / path).resolve()
        params[key] = str(path)


def targets(
    root: Path, config: Json | None = None, *, state_root: Path | None = None
) -> dict[str, ComputeAdapter]:
    result: dict[str, ComputeAdapter] = {
        "mock": MockCloudCompute(root / "mock"),
    }
    config = config or {}
    kinds = ("local", "colab", "ssh", "slurm", "autodl")
    entries = {kind: {**config[kind], "type": kind} for kind in kinds if kind in config}
    for name, options in [*config.get("targets", {}).items(), *config.get("compute", {}).items()]:
        if name in entries or name in result:
            raise ValueError(f"duplicate target {name}")
        entries[name] = {"type": "local", **options} if name == "local" else options
    if not any(e.get("type") == "local" for e in entries.values()):
        result["local"] = LocalProcessCompute(root / "local")
    for name, options in entries.items():
        params = dict(options)
        kind = params.pop("type", None)
        params.pop("forward_timeout_s", None)  # Legacy transport settings.
        if kind == "slurm":
            params.pop("submit_host", None)
            params.pop("proxy_url", None)
        if kind not in kinds or (name == "local" and kind != "local"):
            raise ValueError(f"unknown target type {kind}")
        slot = root / component(name)
        match kind:
            case "local":
                result[name] = LocalProcessCompute(slot, provider_id=name, **params)
            case "ssh":
                _resolve_target_paths(params, state_root, "SSH", "ssh_identity")
                result[name] = SSHAdapter(root=slot, provider_id=name, **params)
            case "slurm":
                result[name] = SlurmAdapter(root=slot, provider_id=name, **params)
            case "autodl":
                _resolve_target_paths(params, state_root, "AutoDL", "token_file", "ssh_identity")
                result[name] = AutoDLAdapter(root=slot, provider_id=name, **params)
            case "colab":
                result[name] = ColabAdapter(root=slot, provider_id=name, **params)
    protect_pinned_instances(result, autodl_root=root / "autodl")
    return result


def _ssh_destination(destination: str) -> tuple[str, int]:
    if "://" not in destination:
        return destination.rsplit("@", 1)[-1], 22
    try:
        uri = urlsplit(destination)
        host, port = uri.hostname, uri.port
    except ValueError:
        raise ValueError("invalid SSH destination URI") from None
    if (
        not destination.startswith("ssh://")
        or not host
        or "%" in host
        or uri.password is not None
        or uri.netloc.count("@") > 1
        or uri.path not in ("", "/")
        or uri.query
        or uri.fragment
        or port == 0
    ):
        raise ValueError("invalid SSH destination URI")
    return host, port or 22


def _ssh_endpoint(target: SSHAdapter) -> tuple[str, int]:
    """Compare endpoints without resolving aliases or contacting an SSH client."""
    destination, default_port = _ssh_destination(target.host)
    # Match OpenSSH's first value wins rule. The generated -p for target.port
    # follows ssh_args. Both take precedence over the destination URI's port.
    settings: dict[str, str] = {}
    for key, value in ssh_options(target.ssh[1:]):
        if key == "-p":
            settings.setdefault("port", value)
        elif key == "-o":
            fields = value.replace("=", " ", 1).split(maxsplit=1)
            if not fields or fields[0].casefold() not in ("hostname", "port"):
                continue
            # Accept one unescaped word, optionally quoted, and a trailing comment.
            # Never compare an ambiguous spelling as if it were a distinct host.
            word = re.fullmatch(r"""(['"]?)([^\s'"#=\\]+)\1(?:\s+#.*)?\s*""", fields[-1])
            if len(fields) != 2 or not word:
                raise ValueError("ambiguous SSH HostName or Port option")
            settings.setdefault(fields[0].casefold(), word[2])
    template = settings.get("hostname", "%h")
    if "%" in template.replace("%h", ""):
        raise ValueError("unsupported SSH HostName token")
    host = template.replace("%h", destination)
    host = host.casefold().rstrip(".").removeprefix("[").removesuffix("]")
    if not host:
        raise ValueError("invalid SSH HostName")
    try:
        host = str(ipaddress.ip_address(host))
    except ValueError:
        pass
    try:
        port = int(settings.get("port", default_port))
    except ValueError:
        raise ValueError("invalid SSH port") from None
    if not 1 <= port <= 65535:
        raise ValueError("invalid SSH port")
    return host, port


def _protect_ssh_hosts(compute: dict[str, ComputeAdapter]) -> None:
    seen: dict[tuple[str, int] | str, tuple[str, bool]] = {}
    for name, target in compute.items():
        if not isinstance(target, SSHAdapter):
            continue
        managed = bool(target.power_on_command or target.stop_command or target.release_mode == "stop")
        keys: list[tuple[str, int] | str] = [_ssh_endpoint(target)]
        if target.physical_host_id:
            keys.append(target.physical_host_id)
        for key in keys:
            other = seen.get(key)
            if other and (managed or other[1]):
                raise ValueError(
                    f"SSH targets {name} and {other[0]} share a physical host with power controls"
                )
            seen[key] = name, managed


def protect_pinned_instances(
    compute: dict[str, ComputeAdapter], *, autodl_root: Path | None = None
) -> None:
    _protect_ssh_hosts(compute)
    # A retained instance can still be named orch-<old lease>. Protect it across
    # targets, irrespective of configuration order or the provider's display name.
    autodl = [adapter for adapter in compute.values() if isinstance(adapter, AutoDLAdapter)]
    pinned = [adapter.pinned_instance_uuid for adapter in autodl if adapter.pinned_instance_uuid]
    if len(pinned) != len(set(pinned)):
        raise ValueError("duplicate AutoDL pinned_instance_uuid")
    for adapter in autodl:
        # Named targets have separate lease folders but can see the same private images.
        if autodl_root is not None:
            adapter.image_lock_root = autodl_root
        if not adapter.pinned_instance_uuid:
            adapter.ignore_instance_uuids = adapter.ignore_instance_uuids.union(pinned)


def storages(config: Json, root: Path = Path(".")) -> dict[str, StorageService]:
    result: dict[str, StorageService] = {"local": LocalFSStorage()}
    entries = dict(config.get("storage", {}))
    if "gdrive" in config:
        if "gdrive" in entries:
            raise ValueError("duplicate storage gdrive")
        entries["gdrive"] = config["gdrive"] | {"type": "gdrive"}
    for name, entry in entries.items():
        params = dict(entry)
        kind = params.pop("type", params.pop("driver", ""))
        if (name in result and kind not in ("posix", "local")) or name != name.lower():
            raise ValueError(f"invalid or duplicate storage {name}")
        if kind in ("posix", "local"):
            params["root"] = str((root / params["root"]).resolve())
            result[name] = LocalFSStorage(storage_id=name, **params)
        elif kind == "http":
            if "root" in params:
                params["base_url"] = params.pop("root")
            result[name] = HTTPStorageAdapter(storage_id=name, **params)
        elif kind == "gdrive":
            result[name] = GDriveAdapter(storage_id=name, state_root=root, **params)
        else:
            raise ValueError(f"unknown storage type {kind}")
    return result


class StorageRegistry:
    def __init__(self, services: dict[str, StorageService], root: Path):
        self.services, self.root = services, root

    def locate(self, uri: str) -> tuple[StorageService, str]:
        service, path = self._locate(uri)
        if isinstance(service, GDriveAdapter):
            service = service.for_observation()
        return service, path

    def _locate(self, uri: str) -> tuple[StorageService, str]:
        path = canonical(uri)
        if isinstance(path, str) and path.startswith("store://"):
            u = urlsplit(path)
            service = self.services[u.netloc]
            base = service.root or (str(self.root) if service.driver == "posix" else "")
            if not base:
                raise ValueError("named storage requires an explicit root")
            parts = [component(p) for p in unquote(u.path).split("/") if p]
            resolved = canonical(join_uri(base, *parts)) if parts else canonical(base)
            if not within(resolved, canonical(base)):
                raise ReadOnlyViolationError(uri)
            return service, str(resolved)
        for service in sorted(self.services.values(), key=lambda s: -len(s.root)):
            if service.root and within(path, canonical(service.root)):
                return service, str(path)
        if isinstance(path, Path):
            return self.services["local"], str(path)
        u = urlsplit(path)
        if u.scheme in ("http", "https"):
            origin = f"{u.scheme}://{u.netloc}"
            key = "http-" + hashlib.sha256(origin.encode()).hexdigest()[:20]
            if key not in self.services:
                self.services[key] = HTTPStorageAdapter(origin, key)
            return self.services[key], path
        if u.scheme == "gdrive":
            if "gdrive" in self.services and not self.services["gdrive"].root:
                return self.services["gdrive"], path
            key = "gdrive-" + component(u.netloc)
            if key not in self.services:
                self.services[key] = GDriveAdapter(storage_id=key, remote=u.netloc, state_root=self.root)
            return self.services[key], path
        raise ReadOnlyViolationError(uri)

    def bindings(self, prefix: str, files: tuple[Json, ...]) -> list[tuple[str, StorageService, str]]:
        """Keep stable IDs for single-remote plans. Split credentials on mixed Drive plans."""
        locations = [self.locate(prefix), *(self.locate(item["uri"]) for item in files)]
        remotes: dict[str, set[str]] = {}
        for service, uri in locations:
            if service.driver == "gdrive":
                remotes.setdefault(service.storage_id, set()).add(urlsplit(uri).netloc)
        result = []
        for service, uri in locations:
            key = service.storage_id
            if len(remotes.get(key, ())) > 1:
                key += ":" + urlsplit(uri).netloc
            result.append((key, service, uri))
        return result

    def resolve(self, uri: str) -> Path | str:
        return canonical(self.locate(uri)[1])

    def list_tree(self, root_uri: str) -> list[ObjectMeta]:
        service, base = self.locate(root_uri)
        result = []
        for obj in service.list_tree(base):
            parts = tree_parts(base, obj.uri)
            if root_uri.startswith("store://"):
                obj = replace(obj, uri=join_uri(root_uri, *parts))
            result.append(obj)
        return result
