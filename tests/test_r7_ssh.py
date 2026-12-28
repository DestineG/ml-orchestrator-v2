"""SSH ownership across interruptions, callbacks and controller restarts."""

from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_unified_ssh_lifecycle import Host, adapter, launch

from ml_orch_v2.master import LocalMaster
from ml_orch_v2.types import BootstrapFailed, CapacityBusy, Grant, TaskSpec

STOP_ONLY = {"billing_unit": "CU", "stop_command": ("stop",), "startup_timeout_s": 0}


def test_lost_owner_cannot_transfer_host_after_dispatch(tmp_path: Path) -> None:
    first = adapter(tmp_path, Mock(side_effect=SystemExit), **STOP_ONLY)
    with pytest.raises(SystemExit):
        launch(first, "a")
    assert (tmp_path / "a/1/bootstrap_dispatched").exists()
    (tmp_path / "owner").unlink()
    host = Host()
    peer = adapter(tmp_path, host, **STOP_ONLY)
    assert not peer.release("a").clean
    with pytest.raises(CapacityBusy):
        launch(peer, "b")
    assert peer.release("b").clean
    assert not host.calls and not (tmp_path / "owner").exists()
    assert not (tmp_path / "a/released").exists()


@pytest.mark.parametrize("marker", ["2/active", "1/powering_on", "tunnel.json", "tunnel_pending.json"])
def test_unresolved_lease_blocks_fresh_owner_until_released(tmp_path: Path, marker: str) -> None:
    evidence = tmp_path / "old" / marker
    evidence.parent.mkdir(parents=True)
    evidence.touch()
    host = Host()
    ssh = adapter(tmp_path, host, **STOP_ONLY)
    with pytest.raises(CapacityBusy):
        launch(ssh, "contender")
    assert ssh.release("contender").clean and not host.calls
    (tmp_path / "old/released").touch()
    launch(ssh, "next")
    assert host.calls == ["launch"]
    assert ssh.release("next").clean


def test_claim_cannot_miss_tunnel_promoted_between_marker_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = tmp_path / "old"
    old.mkdir()
    pending, live = old / "tunnel_pending.json", old / "tunnel.json"
    pending.touch()
    exists = Path.exists

    def promote(path: Path) -> bool:
        found = exists(path)
        if path in (pending, live) and exists(pending):
            live.touch()
            pending.unlink()
        return found

    monkeypatch.setattr(Path, "exists", promote)
    host = Host()
    with pytest.raises(CapacityBusy):
        launch(adapter(tmp_path, host, **STOP_ONLY), "contender")
    assert exists(live) and not host.calls


@pytest.mark.parametrize("change", ["missing", "generation", "task", "policy", "policy_removed"])
def test_ssh_bootstrap_rechecks_ownership_after_binding(tmp_path: Path, change: str) -> None:
    host = Host()
    ssh = adapter(tmp_path, host) if change == "policy_removed" else adapter(tmp_path, host, **STOP_ONLY)

    def bind() -> dict:
        owner = tmp_path / "owner"
        assert owner.read_text() == "d:1:t"
        if change == "missing":
            owner.unlink()
        elif change == "generation":
            owner.write_text("d:2:t")
        elif change == "task":
            (tmp_path / "d/1/task").write_text("d:1:other")
        elif change == "policy_removed":
            (tmp_path / "d/policy.json").unlink()
        else:
            (tmp_path / "d/policy.json").write_text("{}")
        return {}

    with pytest.raises(BootstrapFailed):
        launch(ssh, bind_access=bind)
    assert not host.calls
    assert not (tmp_path / "d/1/bootstrap_dispatched").exists()
    assert not (tmp_path / "d/1/active").exists()


def test_ssh_slot_excluded_by_ledger_before_second_claim(tmp_path: Path) -> None:
    host = Host()
    ssh = adapter(tmp_path / "ssh", host, mounted_volumes=("local",), network_zones=("local",))
    with closing(LocalMaster(tmp_path, {"ssh": ssh})) as master:
        master.create_grant(Grant("g", ("ssh",), max_concurrent_devices=2))
        first = master.submit("g", TaskSpec(("train",), duration_s=60))
        with pytest.raises(CapacityBusy):
            master.submit("g", TaskSpec(("other",), duration_s=60))
        assert len(master.db.rows("SELECT * FROM device_leases")) == 1
        assert host.calls == ["launch"]
        assert master.release(first["device_lease"])
