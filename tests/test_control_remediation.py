"""Regressions for concurrent controller delivery and ambiguous trainer startup."""

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import MagicMock

import pytest

from ml_orch_v2.adapters.compute_local import LocalProcessCompute
from ml_orch_v2.adapters.compute_ssh import SSHAdapter
from ml_orch_v2.adapters.remote import control_source
from ml_orch_v2.agent import node_agent
from ml_orch_v2.master import DEV, LocalMaster
from ml_orch_v2.types import Grant, TaskSpec


@pytest.mark.parametrize("remote", [False, True])
def test_out_of_order_control_preserves_stop_and_longest_deadline(tmp_path: Path, remote: bool) -> None:
    backend = LocalProcessCompute(tmp_path)
    slot = tmp_path / "d/1"
    slot.mkdir(parents=True)
    barrier = Barrier(3, timeout=10)
    newer_delivered = Event()

    def deliver(deadline: int, stop: bool, *, delayed: bool = False) -> None:
        payload = {"fence": "d:1:t", "stop": stop, "stop_by": deadline}
        barrier.wait()
        if delayed:
            assert newer_delivered.wait(10)
        if remote:
            # Execute the standalone SSH/Slurm payload in separate local processes.
            subprocess.run(
                [sys.executable, "-I", "-"],
                input=control_source(str(slot), payload),
                text=True,
                check=True,
                timeout=8,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            backend.send_control("d", 1, payload)

    with ThreadPoolExecutor(3) as pool:
        old = pool.submit(deliver, 10, False, delayed=True)
        extension = pool.submit(deliver, 30, False)
        stop = pool.submit(deliver, 20, True)
        try:
            extension.result()
            stop.result()
        finally:
            newer_delivered.set()
        old.result()
    expected = {"fence": "d:1:t", "stop": True, "stop_by": 30}
    assert json.loads((slot / "control.json").read_bytes()) == expected
    with pytest.raises(OSError, match="fence"):
        backend.send_control("d", 1, {"fence": "d:1:other", "stop_by": 100})
    assert json.loads((slot / "control.json").read_bytes()) == expected


def test_reconcile_adopts_first_ssh_generation_after_lost_ack(tmp_path: Path) -> None:
    calls = []

    def runner(
        argv: list[str], *, input: str | None = None, timeout: float | None
    ) -> subprocess.CompletedProcess[str]:
        assert input
        if "start_new_session=True" in input:
            calls.append("bootstrap")
            raise TimeoutError("lost ACK")
        assert ".boot.lock" in input and "print('running')" in input
        calls.append("probe")
        return subprocess.CompletedProcess(argv, 0, "running")

    backend = SSHAdapter(
        "node",
        (),
        "cpu",
        8,
        20,
        root=tmp_path / "slots",
        runner=runner,
        startup_timeout_s=0,
        mounted_volumes=("local",),
        network_zones=("local",),
    )
    now = time.time()
    with closing(LocalMaster(tmp_path, {"ssh": backend}, clock=lambda: now)) as master:
        master.create_grant(Grant("g", ("ssh",)))
        task = master.submit("g", TaskSpec(("train",)))
        assert task["generation"] == 1 and task["acquisition_state"] == "pending_verify"
        did = task["device_lease"]
        slot = backend.root / did / "1"
        lease = master.db.one(DEV, did)
        assert (slot / "uncertain").exists() and not (slot / "active").exists()
        now = lease["create_by"] + lease["visibility_grace_s"] + 1
        master.reconcile()
        status = master.status(task["run"])
        assert status["phase"] == "running" and status["reason"] != "CREATE_EXPIRED"
        assert master.db.one(DEV, did)["backend_ref"] == did
        assert (slot / "active").read_text() == did and not (slot / "pending").exists()
        assert calls == ["bootstrap", "probe"]


def test_ssh_inspection_respects_pending_rejected_and_release(tmp_path: Path) -> None:
    probes = []

    def runner(
        argv: list[str], *, input: str | None = None, timeout: float | None
    ) -> subprocess.CompletedProcess[str]:
        probes.append("probe")
        if len(probes) == 2:
            (tmp_path / "racing/release").touch()
        return subprocess.CompletedProcess(argv, 0, "finished")

    backend = SSHAdapter("node", (), "cpu", 8, 20, root=tmp_path, runner=runner)
    for did in ("pending", "rejected", "expired", "racing"):
        slot = tmp_path / did / "1"
        slot.mkdir(parents=True)
        (slot.parent / "policy.json").write_text(backend._policy)
        (slot / "pending").write_text(str(time.time() + 60 if did == "pending" else 0))
    (tmp_path / "rejected/1/rejected").touch()
    owner = tmp_path / "owner"
    for did in ("pending", "rejected"):
        owner.write_text(f"{did}:1:t")
        assert not backend.inspect(did)
    assert not probes
    owner.write_text("expired:1:t")
    assert backend.inspect("expired")[0].state == "finished"
    assert (tmp_path / "expired/1/active").read_text() == "expired"
    owner.write_text("racing:1:t")
    backend.inspect("racing")
    assert len(probes) == 2 and not (tmp_path / "racing/1/active").exists()


def supervisor(tmp_path: Path, grace: float) -> node_agent.Agent:
    return node_agent.Agent(
        {
            "task": {"command": ["train"], "graceful_stop_s": grace, "required_outputs": []},
            "stop_by": time.time() + 600,
            "fence": "d:1:t",
            "access_plan": {
                "stores": [{"driver": "posix", "namespace": str(tmp_path / "out"), "reads": []}]
            },
        },
        tmp_path / "d/1",
    )


def test_guard_keeps_extension_and_stop_across_legacy_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = supervisor(tmp_path, grace=1)
    initial = agent.stop_by
    extended = initial + 300
    clock = MagicMock()
    clock.time.return_value = initial - 60
    monkeypatch.setattr(node_agent, "time", clock)

    def legacy_write(deadline: float, stop: bool) -> None:
        message = {"fence": agent.fence, "stop_by": deadline, "stop": stop}
        replacement = agent.slot / "legacy"
        replacement.write_text(json.dumps(message))
        replacement.replace(agent.slot / "control.json")

    def after_extension(timeout: float) -> bool:
        assert agent.stop_by == extended and not agent.stop.is_set()
        assert wait.call_count == 1
        legacy_write(initial, True)
        return False

    def during_grace(delay: float) -> None:
        assert agent.stop.is_set() and clock.sleep.call_count == 1
        legacy_write(initial, False)
        clock.time.return_value += 1

    class TrainerKilled(Exception):
        pass

    legacy_write(extended, False)
    wait = MagicMock(side_effect=after_extension)
    monkeypatch.setattr(agent.stop, "wait", wait)
    clock.sleep.side_effect = during_grace
    agent.kill = MagicMock(side_effect=TrainerKilled)
    # Interrupt the guard at the trainer kill, before the supervisor exit path.
    with pytest.raises(TrainerKilled):
        agent.guard()
    assert clock.sleep.call_count == 1
    assert agent.stop_by == extended and agent.stop.is_set()
    assert Path(agent.env["ML_STOP_FILE"]).exists()


@pytest.mark.parametrize("during_launch", [True, False])
def test_zero_grace_stop_rechecked_after_launch_and_while_polling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, during_launch: bool
) -> None:
    agent = supervisor(tmp_path, grace=0)
    monkeypatch.setattr(node_agent._local, "agent", agent, raising=False)
    monkeypatch.setattr(agent, "guard", lambda: None)
    monkeypatch.setattr(agent, "monitor", lambda: None)
    killed = Event()
    proc = MagicMock()

    def launch(*args: object) -> tuple[MagicMock, Callable[[], None]]:
        if during_launch:
            assert agent.kill is None
            agent.stop.set()
        return proc, killed.set

    def poll() -> int | None:
        if not agent.stop.is_set():
            agent.stop.set()
            return None
        assert killed.is_set()
        return 1

    proc.poll.side_effect = poll
    proc.wait.return_value = 1
    monkeypatch.setattr(node_agent, "launch", launch)
    with Path(os.devnull).open("rb") as stdout:
        proc.stdout = stdout
        agent.run()
    receipt = json.loads((tmp_path / "out/terminal.json").read_bytes())
    assert receipt["trainer_started"] and receipt["exit_code"] == 1
