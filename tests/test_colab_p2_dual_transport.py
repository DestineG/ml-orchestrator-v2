"""Tests for Colab P2 dual-transport (`transport = 'auto' | 'sdk' | 'cli'`)."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from ml_orch_v2.adapters.compute_colab import ColabAdapter, _deterministic_nbh
from ml_orch_v2.types import CapacityBusy, EnsureSpec, HardwareNeeds, Offer, TaskSpec


class _FakeSDKError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class _FakeSDKClient:
    def __init__(self) -> None:
        self.active: dict[str, str] = {}
        self.assign_calls: list[dict[str, object]] = []
        self.stop_calls: list[str] = []
        self.fail_next: Exception | None = None
        self.eligible_gpus = ["G4", "A100", "L4"]

    def ccu_info(self) -> dict[str, object]:
        return {
            "currentBalance": 250.25,
            "eligibleGpus": self.eligible_gpus,
            "eligibleTpus": [],
            "assignmentsCount": len(self.active),
        }

    def list_sessions(self) -> list[dict[str, str]]:
        return [{"name": k, "endpoint": v} for k, v in self.active.items()]

    def assign(
        self,
        *,
        name: str,
        hardware: str,
        high_mem: bool,
        timeout: float,
        nbh: str,
    ) -> dict[str, str]:
        self.assign_calls.append(
            {"name": name, "hardware": hardware, "high_mem": high_mem, "timeout": timeout, "nbh": nbh}
        )
        if self.fail_next is not None:
            exc = self.fail_next
            self.fail_next = None
            raise exc
        ep = f"m-s-{name}"
        self.active[name] = ep
        return {"endpoint": ep}

    def stop_session(self, name: str) -> None:
        self.stop_calls.append(name)
        self.active.pop(name, None)


def _spec(offer: Offer, did: str = "d1") -> EnsureSpec:
    return EnsureSpec(
        offer=offer,
        task=TaskSpec(command=("python", "-c", "pass"), duration_s=300),
        fence=f"{did}:1:t1",
        access_plan={"stores": []},
    )


def test_transport_mode_validation_and_auto_fallback(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="transport"):
        ColabAdapter(root=tmp_path, transport="invalid")

    # Auto falls back cleanly to CLI when colab_cli is unavailable.
    with patch("ml_orch_v2.adapters.compute_colab._load_sdk_client", side_effect=ImportError("no sdk")):
        a = ColabAdapter(root=tmp_path, transport="auto")
        assert a.active_transport == "cli"

    # Explicit transport='cli' ignores sdk_client.
    sdk = _FakeSDKClient()
    a_cli = ColabAdapter(root=tmp_path, transport="cli", sdk_client=sdk)
    assert a_cli.active_transport == "cli"

    # Explicit transport='sdk' with missing package raises ImportError.
    with (
        patch("ml_orch_v2.adapters.compute_colab._load_sdk_client", side_effect=ImportError("no sdk")),
        pytest.raises(ImportError),
    ):
        ColabAdapter(root=tmp_path, transport="sdk")


def test_sdk_transport_ccu_info_eligible_filter_nbh_and_503_fast_path(tmp_path: Path) -> None:
    sdk = _FakeSDKClient()

    def forbidden_runner(*args, **kwargs):
        raise AssertionError("CLI runner must not be called in SDK transport mode")

    adapter = ColabAdapter(
        root=tmp_path,
        runner=forbidden_runner,
        transport="sdk",
        sdk_client=sdk,
        breaker_cooldown_s=0,
    )
    assert adapter.active_transport == "sdk"

    # offers() calls sdk.ccu_info(), gets 250.25 balance, and filters out ineligible H100!
    offers = adapter.offers(HardwareNeeds())
    hw_names = {o.hardware for o in offers}
    assert all(o.account_balance == 250.25 for o in offers)
    assert {"G4", "A100", "L4", "CPU"} <= hw_names
    assert "H100" not in hw_names

    # SDK 503 maps to CapacityBusy with deterministic nbh and clean fast-path release (no stop).
    g4 = next(o for o in offers if o.hardware == "G4")
    sdk.fail_next = _FakeSDKError(503, "capacity unavailable")
    with pytest.raises(CapacityBusy):
        adapter.ensure("d1", _spec(g4, "d1"), time.time() + 60, time.time() + 300)

    assert len(sdk.assign_calls) == 1
    assert sdk.assign_calls[0]["nbh"] == _deterministic_nbh("d1")
    rel = adapter.release("d1")
    assert rel.clean is True
    assert rel.never_created is True
    assert sdk.stop_calls == []


def test_sdk_transport_sessions_and_stop(tmp_path: Path) -> None:
    sdk = _FakeSDKClient()
    sdk.active["orch-d2"] = "m-s-orch-d2"
    sdk.active["?"] = "m-s-usercpu"

    adapter = ColabAdapter(
        root=tmp_path,
        runner=lambda *a, **kw: subprocess.CompletedProcess([], 0, "", ""),
        transport="auto",
        sdk_client=sdk,
    )
    assert adapter.active_transport == "sdk"
    # Create slot marker so endpoint is attributed to d2.
    (tmp_path / "d2" / "1").mkdir(parents=True)
    assert adapter.sessions() == {"d2", "?m-s-usercpu"}
    assert (tmp_path / "d2" / "1" / "endpoint").read_text() == "m-s-orch-d2"

    # Releasing an active session uses sdk.stop_session cleanly.
    rel = adapter.release("d2")
    assert rel.clean is True
    assert sdk.stop_calls == ["orch-d2"]
    assert "orch-d2" not in sdk.active
