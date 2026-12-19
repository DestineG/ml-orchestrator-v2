from pathlib import Path

from ..protocols import ComputeAdapter
from .compute_local import LocalProcessCompute
from .compute_mock import MockCloudCompute


def targets(root: Path) -> dict[str, ComputeAdapter]:
    return {"local": LocalProcessCompute(root / "local"), "mock": MockCloudCompute(root / "mock")}
