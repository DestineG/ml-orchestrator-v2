"""Read optional per-state-directory targets. Importing never contacts a provider."""

import tomllib
from pathlib import Path

from ..protocols import ComputeAdapter, StorageAdapter, component
from ..types import Json
from .compute_colab import ColabAdapter
from .compute_local import LocalProcessCompute
from .compute_mock import MockCloudCompute
from .compute_slurm import SlurmAdapter
from .compute_ssh import SSHAdapter
from .storage_gdrive import GDriveAdapter
from .storage_local import LocalFSStorage


def settings(root: Path) -> Json:
    path = root / "targets.toml"
    return tomllib.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def targets(root: Path, config: Json | None = None) -> dict[str, ComputeAdapter]:
    result: dict[str, ComputeAdapter] = {
        "local": LocalProcessCompute(root / "local"),
        "mock": MockCloudCompute(root / "mock"),
    }
    config = config or {}
    kinds = ("colab", "ssh", "slurm")
    entries = {kind: {**config[kind], "type": kind} for kind in kinds if kind in config}
    for name, options in config.get("targets", {}).items():
        if name in entries or name in result:
            raise ValueError(f"duplicate target {name}")
        entries[name] = options
    for name, options in entries.items():
        params = dict(options)
        kind = params.pop("type", None)
        if kind not in kinds:
            raise ValueError(f"unknown target type {kind}")
        slot = root / component(name)
        if kind == "ssh":
            result[name] = SSHAdapter(root=slot, provider_id=name, **params)
        elif kind == "slurm":
            result[name] = SlurmAdapter(root=slot, provider_id=name, **params)
        else:
            result[name] = ColabAdapter(root=slot, provider_id=name, **params)
    return result


def storage_backend(config: Json) -> StorageAdapter:
    if "gdrive" in config:
        return GDriveAdapter(**config["gdrive"])
    return LocalFSStorage()
