"""Colab CLI transport and non-creating SSH preflight contracts."""

import subprocess
import time
from pathlib import Path

import pytest
from test_m2_backends_wf_mcp import Commands, assignment

from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.types import HardwareNeeds


@pytest.mark.parametrize("transport", ["auto", "cli"])
def test_transport_uses_cli(tmp_path: Path, transport: str) -> None:
    calls = Commands()
    adapter = ColabAdapter(root=tmp_path, runner=calls, transport=transport)
    assert ColabAdapter(root=tmp_path, transport=transport).active_transport == "cli"
    assert adapter.active_transport == "cli"
    offer = adapter.offers(HardwareNeeds())[0]
    assert offer.account_balance == 1234.5
    now = time.time()
    assert adapter.ensure("d1", assignment(offer), now + 60, now + 300).backend_ref == "orch-d1"
    assert adapter.sessions() == {"d1"}
    assert adapter.release("d1").clean
    assert {"usage", "new", "sessions", "stop"} <= {cmd[1] for cmd, _, _ in calls.calls_for("colab")}


def test_unavailable_transport_fails_at_configuration(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="transport"):
        ColabAdapter(root=tmp_path, transport="invalid")
    with pytest.raises(ValueError, match=r"disabled.*colab_cli\.client\.Client"):
        ColabAdapter(root=tmp_path, transport="sdk")


@pytest.mark.parametrize(
    "operation", ["start", "state", "send_control", "abort_unstarted", "health_check"]
)
@pytest.mark.parametrize("report", ["", "[?] anonymous", "[ERROR] unreachable", "new version available"])
def test_no_ssh_even_if_just_pruned(tmp_path: Path, operation: str, report: str) -> None:
    inventory = "[orch-d1] endpoint"
    calls: list[list[str]] = []

    def runner(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, inventory, "")

    adapter = ColabAdapter(root=tmp_path, runner=runner)
    slot = tmp_path / "d1" / "1"
    slot.mkdir(parents=True)
    spec = assignment(adapter.offers(HardwareNeeds())[0])
    assert adapter.sessions() == {"d1"}
    inventory = report
    calls.clear()
    if operation == "health_check":
        assert not adapter.health_check("d1").healthy
    elif operation == "abort_unstarted":
        assert not adapter.abort_unstarted("d1", 2)
    else:
        with pytest.raises(OSError):
            if operation == "start":
                adapter.start(slot, spec, time.time() + 60)
            elif operation == "state":
                adapter.state(slot)
            else:
                adapter.send_control("d1", 1, {"stop": True})
    assert calls == [["colab", "sessions"]]


@pytest.mark.parametrize("operation", ["start", "state"])
def test_retry_rechecks_session_after_backoff(tmp_path: Path, monkeypatch, operation: str) -> None:
    monkeypatch.setattr(time, "sleep", lambda delay: None)
    calls: list[str] = []

    def runner(argv, **kwargs):
        if argv[0] == "ssh":
            calls.append("ssh")
            return subprocess.CompletedProcess(argv, 255, "", "disconnected")
        calls.append(argv[1])
        return subprocess.CompletedProcess(argv, 0, "" if "ssh" in calls else "orch-d1", "")

    adapter = ColabAdapter(root=tmp_path, runner=runner)
    spec = assignment(adapter.offers(HardwareNeeds())[0])
    slot = tmp_path / "d1" / "1"
    slot.mkdir(parents=True)
    with pytest.raises(OSError, match="refusing SSH proxy-mode"):
        if operation == "start":
            adapter.start(slot, spec, time.time() + 60)
        else:
            adapter.state(slot)
    assert calls == ["usage", "sessions", "ssh", "sessions"]
