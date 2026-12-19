"""Read optional per-state-directory targets. Importing never contacts a provider."""

import tomllib
from pathlib import Path

from ..protocols import ComputeAdapter, StorageAdapter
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
    if "colab" in config:
        result["colab"] = ColabAdapter(root=root / "colab", **config["colab"])
    if "ssh" in config:
        result["ssh"] = SSHAdapter(root=root / "ssh", **config["ssh"])
    if "slurm" in config:
        result["slurm"] = SlurmAdapter(root=root / "slurm", **config["slurm"])
    return result


def storage_backend(config: Json) -> StorageAdapter:
    if "gdrive" in config:
        return GDriveAdapter(**config["gdrive"])
    return LocalFSStorage()
