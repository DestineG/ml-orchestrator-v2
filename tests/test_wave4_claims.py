"""Offline release races and controller-wide Drive lock identity."""

import subprocess
import tempfile
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from ml_orch_v2.adapters import compute_ssh, remote, storage_gdrive
from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.compute_ssh import SSHAdapter
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter
from ml_orch_v2.types import CapacityUnavailable, EnsureSpec, Offer, PendingVerify, TaskSpec


@pytest.mark.parametrize(("named", "stop_rc"), [(True, 0), (True, 1), (False, 0)])
def test_release_during_new_remembers_evidence_after_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: bool, stop_rc: int
) -> None:
    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    device = tmp_path / "d1"
    calls: list[str] = []
    visible = False

    def runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal now, visible
        calls.append(argv[1])
        if argv[1] == "new":
            # The provider may assign the VM before the caller receives any response.
            visible = named
            now += 121
            assert not remote.pending(device / "1") and remote.pending(device / "1", "starting")
            assert not (device / "1/uncertain").exists()
            assert not ColabAdapter(root=tmp_path, runner=runner).release("d1").clean
            assert calls[-3:] == ["sessions", "stop", "sessions"]
            assert not visible and (device / "observed").is_file()
            raise TimeoutError
        if argv[1] == "stop":
            assert argv[2:] == ["-s", "orch-d1"]
            visible = False
            return subprocess.CompletedProcess(argv, stop_rc if calls.count("stop") == 1 else 1, "", "")
        report = "orch-d1" if argv[1] == "sessions" and visible else ""
        return subprocess.CompletedProcess(argv, 0, report, "")

    spec = EnsureSpec(Offer("colab", "L4", 32, 100), TaskSpec(("train",)), "d1:1:t")
    with pytest.raises(PendingVerify):
        ColabAdapter(root=tmp_path, runner=runner).ensure("d1", spec, now + 480, now + 600)
    assert (device / "1/uncertain").is_file()
    result = ColabAdapter(root=tmp_path, runner=runner).release("d1")
    assert result.clean and not result.never_created


@pytest.mark.parametrize("marker", ["baseline", "baseline_unknowns"])
@pytest.mark.parametrize("early_stop_rc", [0, 1])
def test_crashed_creator_can_clear_only_preexisting_anonymous_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marker: str, early_stop_rc: int
) -> None:
    now = 1121.0
    monkeypatch.setattr(time, "time", lambda: now)
    slot = tmp_path / "d1/1"
    slot.mkdir(parents=True)
    (slot / "pending").write_text("1120")
    (slot / "starting").write_text("1480")
    (slot / marker).write_text("old")
    report = "[?] old"

    def runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        out = report if argv[1] == "sessions" else ""
        rc = (early_stop_rc if now < 1480 else 1) if argv[1] == "stop" else 0
        return subprocess.CompletedProcess(argv, rc, out, "")

    adapter = ColabAdapter(root=tmp_path, runner=runner)
    assert not adapter.release("d1").clean
    now = 1481.0
    report = "[?] old\n[?] new"
    assert not adapter.release("d1").clean
    report = "[?] old"
    result = adapter.release("d1")
    assert result.clean and result.never_created is (early_stop_rc != 0)
    assert (slot.parent / "released").is_file()


def test_ssh_release_between_claim_and_owner_does_not_block_lost_ack_adoption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    runner = Mock(return_value=subprocess.CompletedProcess([], 0, "running", ""))
    adapter = SSHAdapter("lab", (0,), "L4", 32, 100, root=tmp_path, runner=runner)

    def claim_then_release(
        root: Path, did: str, spec: EnsureSpec, create_by: float, stop_by: float
    ) -> tuple[Path, bool]:
        slot, new = remote.claim(root, did, spec, create_by, stop_by)
        assert not (root / "owner").exists()
        assert adapter.release(did).clean
        return slot, new

    task = TaskSpec(("train",))
    with monkeypatch.context() as patch:
        patch.setattr(compute_ssh, "claim", claim_then_release)
        with pytest.raises(CapacityUnavailable, match="released"):
            adapter.ensure("d1", EnsureSpec(adapter.offer, task, "d1:1:t"), now + 60, now + 600)
    assert (tmp_path / "d1/released").is_file()
    runner.assert_not_called()

    # An older abandoned claim can have the release fence alone.
    stale = tmp_path / "stale/1"
    stale.mkdir(parents=True)
    (stale.parent / "release").touch()
    monkeypatch.setattr(adapter, "start", Mock(side_effect=TimeoutError))
    with pytest.raises(TimeoutError):
        adapter.ensure("d2", EnsureSpec(adapter.offer, task, "d2:1:t"), now + 60, now + 600)
    now += 181
    assert not remote.pending(tmp_path / "d1/1")
    (row,) = adapter.inspect()
    assert row.device_lease_id == "d2" and row.state == "running"
    assert (tmp_path / "d2/1/active").read_text() == "d2"
    runner.assert_called_once()


def test_drive_adapters_share_a_lock_across_temp_and_state_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(GDriveAdapter, "token", Mock(return_value="test"))
    monkeypatch.setattr(storage_gdrive, "drive_find", Mock(return_value="folder"))
    lock = Mock(wraps=remote.slot_lock)
    monkeypatch.setattr(storage_gdrive, "slot_lock", lock)
    for name in ("first", "second"):
        temp = tmp_path / name
        temp.mkdir()
        for var in ("TMPDIR", "TEMP", "TMP"):
            monkeypatch.setenv(var, str(temp))
        monkeypatch.setattr(tempfile, "tempdir", None)
        assert Path(tempfile.gettempdir()) == temp
        store = GDriveAdapter(remote="team", state_root=temp / "state")
        assert store.folder("gdrive://team/runs") == "folder"
    first, second = [call.args[0] for call in lock.call_args_list]
    assert first == second and first.parent == home / ".ml-orch-v2/drive-locks"
    assert (first / ".lock").is_file()


def test_drive_lock_falls_back_when_home_location_is_unwritable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".ml-orch-v2").touch()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(storage_gdrive, "gettempdir", lambda: str(tmp_path / "temp"))
    assert storage_gdrive._folder_lock_dir("team").parent == tmp_path / "temp"
