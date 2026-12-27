"""No synthetic PID may reach an OS process operation."""

import json
import subprocess
import sys
import threading
import time

import pytest
from test_compute_autodl import _FakeProc

from ml_orch_v2.adapters import compute_autodl as autodl
from ml_orch_v2.types import HardwareNeeds


@pytest.mark.parametrize("birth", [None, 0, -1, False, "12", 11])
def test_persisted_tunnel_requires_positive_matching_birth(tmp_path, birth, monkeypatch):
    calls = []
    adapter = autodl.AutoDLAdapter(
        root=tmp_path,
        process_birth=lambda pid: 12,
        terminate_pid=lambda *args: calls.append(args),
    )
    marker = tmp_path / "tunnel.json"
    raw = json.dumps({"pid": 51515, "birth": birth})
    marker.write_text(raw)
    if birth == 11:  # Recycled PID, confirmed by a different positive birth timestamp.
        adapter._stop_tunnel_locked(tmp_path)
        assert not marker.exists()
    else:
        with pytest.raises(OSError, match="identity"):
            adapter._stop_tunnel_locked(tmp_path)
        assert marker.read_text() == raw
    assert not calls
    if birth != 11:

        def forbidden(*args):
            pytest.fail("unverified PID reached OS")

        monkeypatch.setattr(autodl, "_win_kernel32", forbidden)
        monkeypatch.setattr(autodl, "_process_birth", forbidden)
        monkeypatch.setattr(autodl.os, "kill", forbidden)
        autodl._terminate_pid(51515, birth)


def test_fake_launcher_requires_isolated_process_ops(tmp_path):
    with pytest.raises(ValueError, match="process_birth"):
        autodl.AutoDLAdapter(root=tmp_path, tunnel_launcher=lambda cmd: _FakeProc())


def test_tunnel_failed_reconnect_does_not_erase_plan(tmp_path, caplog):
    launched = []
    live = {}

    def launch(cmd):
        launched.append(cmd)
        if len(launched) == 2:
            raise OSError("sensitive-error-text")
        proc = _FakeProc(50000 + len(launched))
        live[proc.pid] = len(launched)
        return proc

    adapter = autodl.AutoDLAdapter(
        root=tmp_path,
        tunnel_launcher=launch,
        process_birth=live.get,
        terminate_pid=lambda pid, birth: live.pop(pid),
    )
    d = tmp_path / "d1"
    adapter._ensure_tunnel(d, "example.org", 1234, (9001, 9002))
    live.clear()
    adapter._maybe_heal_tunnel(d)
    assert not (d / "tunnel.json").exists()
    assert "will retry" in caplog.text and "sensitive-error-text" not in caplog.text
    # A different controller can retry from disk.
    other = autodl.AutoDLAdapter(
        root=tmp_path,
        tunnel_launcher=launch,
        process_birth=live.get,
        terminate_pid=lambda pid, birth: live.pop(pid),
    )
    other._maybe_heal_tunnel(d)
    other._maybe_heal_tunnel(d)
    assert len(launched) == 3 and launched[0] == launched[-1]
    assert json.loads((d / "tunnel.json").read_text())["ports"] == [9001, 9002]
    other._stop_tunnel_locked(d)
    assert not live


@pytest.mark.parametrize("mode", ["ready", "wrong", "silent", "missing_birth"])
def test_real_child_pipes_and_reap(tmp_path, mode):
    children = []

    def launch(cmd):
        line = (
            ""
            if mode == "silent"
            else (
                "print('NOT_TUNNEL_READY',flush=True);"
                if mode == "wrong"
                else "print('TUNNEL_READY',flush=True);"
            )
        )
        child = subprocess.Popen(
            [sys.executable, "-c", "import time;" + line + "time.sleep(20)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        children.append(child)
        return child

    ad = autodl.AutoDLAdapter(
        root=tmp_path,
        tunnel_launcher=launch,
        connect_timeout_s=1,
        process_birth=lambda pid: 0 if mode == "missing_birth" else autodl._process_birth(pid),
        terminate_pid=lambda *_: pytest.fail("no persisted child should survive wait"),
    )
    d = tmp_path / "d1"
    try:
        if mode == "ready":
            ad._ensure_tunnel(d, "example.org", 1234, (9001,))
            assert children[0].poll() is None
            ad._stop_tunnel_locked(d)
        else:
            with pytest.raises(OSError):
                ad._ensure_tunnel(d, "example.org", 1234, (9001,))
        child = children[0]
        assert child.returncode is not None
        assert child.stdout.closed and child.stderr.closed
        assert not any(t.name == "autodl-tunnel-ready" for t in threading.enumerate())
        assert not (d / "tunnel.json").exists()
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()
            child.stdout.close()
            child.stderr.close()


def test_tunnel_timeout_escalates_to_kill_and_reap(tmp_path):
    calls = []

    class Stubborn(_FakeProc):
        def terminate(self):
            calls.append("terminate")

        def kill(self):
            calls.append("kill")
            super().kill()

        def wait(self, timeout=None):
            calls.append("wait")
            if self.returncode is None:
                raise subprocess.TimeoutExpired("fake", timeout)
            return self.returncode

    ad = autodl.AutoDLAdapter(
        root=tmp_path,
        tunnel_launcher=lambda cmd: Stubborn(),
        process_birth=lambda pid: None,
        terminate_pid=lambda *_: pytest.fail("unexpected persisted PID"),
    )
    with pytest.raises(OSError, match="birth"):
        ad._ensure_tunnel(tmp_path / "d1", "example.org", 1234, (9001,))
    assert calls == ["terminate", "wait", "kill", "wait"]


def test_autodl_stale_balance_fails_closed(tmp_path):
    def offline(*args, **kwargs):
        raise OSError("offline")

    ad = autodl.AutoDLAdapter(root=tmp_path, api_client=offline)
    ad._balance_cache = (50.0, time.monotonic() - 50)
    assert ad.snapshot() == 50.0
    ad._balance_cache = (50.0, time.monotonic() - 121)
    assert ad.snapshot() is None
    assert all(o.account_balance is None for o in ad.offers(HardwareNeeds()))
