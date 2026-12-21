"""Blocking regression gates for recovery, transport fencing and dataset reuse."""

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Barrier, Event
from types import SimpleNamespace

import pytest
from test_e2e_chaos_stress import publish, until
from test_milestone_b import cache, item_for
from test_milestone_c import SPEC, end, setup
from test_parity_m1 import Sessions

from ml_orch_v2 import acquisition, mcp
from ml_orch_v2.adapters import health, remote
from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.compute_ssh import SSHAdapter
from ml_orch_v2.agent import node_agent as agent
from ml_orch_v2.master import DEV, TASK, LocalMaster
from ml_orch_v2.types import (
    Grant,
    HealthResult,
    OrchError,
    ReleaseResult,
    TaskSpec,
    WarmHandoffUnstarted,
)
from ml_orch_v2.workflow import WorkflowEngine

COLD = replace(SPEC, keep_warm_s=0, reuse_policy="never")


@pytest.mark.parametrize("kind", ["cold", "warm", "waiting"])
def test_stop_ancestor_follows_two_links(tmp_path, kind):
    m, c = setup(tmp_path, max_retries_per_run=5)
    first = m.submit("g", replace(SPEC if kind == "warm" else COLD, acquire_timeout_s=120))
    end(m, c, seq=1)
    second = m.evaluate_auto_resume(first["run"])
    end(m, c, seq=2)
    if kind == "waiting":
        c.faults.update(G4="503", H100="503")
    last = m.evaluate_auto_resume(second["run"])
    if kind == "waiting":
        assert last["phase"] == "waiting_capacity"
    else:
        assert last["generation"] == (3 if kind == "warm" else 1)
    assert m.stop(first["run"])
    assert m.status(last["run"])["task_result"] == "stopped"
    assert all(m.db.one(acquisition.RUN, r["run"])["cancel_requested"] for r in (first, second, last))
    c.faults.update(G4="running", H100="running")
    m.clock.now += 30
    m.reconcile(dispatch_due=True)
    assert not c.allocations and not m.leases()


def test_stop_parent_spares_unrelated_generation(tmp_path):
    m, c = setup(tmp_path, max_concurrent_devices=3)
    parent = m.submit("g", replace(SPEC, reuse_policy="never"))
    end(m, c, seq=1)
    child = m.evaluate_auto_resume(parent["run"])
    assert c.assignment.task.reuse_policy == "never" and child["device_lease"] != parent["device_lease"]
    other = m.submit("g", TaskSpec(("other",)), reuse_device=parent["device_lease"])
    assert m.stop(parent["run"])
    assert list(c.allocations) == [other["device_lease"]]
    assert m.status(other["run"])["phase"] == "running"
    m.revoke("g")


def test_late_parent_freezes_and_reaps_descendants(tmp_path):
    m, c = setup(tmp_path)
    first = m.submit("g", COLD)
    end(m, c, seq=1)
    second = m.evaluate_auto_resume(first["run"])
    end(m, c, seq=2)
    last = m.evaluate_auto_resume(second["run"])
    m.clock.now += 1
    c.late_create(first["device_lease"])
    m.reconcile(dispatch_due=True)
    assert not c.allocations and not m.leases()
    for r in (first, second, last):
        assert m.db.one(acquisition.RUN, r["run"])["cancel_requested"]
    assert m.status(last["run"])["reason"] == "LATE_CREATE"


def test_unstarted_waits_for_clean_proof(tmp_path, monkeypatch):
    m, c = setup(tmp_path)
    old = m.submit("g", SPEC)
    did = old["device_lease"]
    end(m, c, code=0)
    calls = []

    def abort(*args):
        calls.append(args[0])
        c.allocations[did] = "unstarted"
        c.unhealthy.add(did)
        raise WarmHandoffUnstarted()

    with monkeypatch.context() as patch:
        patch.setattr(c, "ensure", abort)
        patch.setattr(c, "release", lambda *a: ReleaseResult(False))
        run = m.submit("g", replace(SPEC, duration_s=20))["run"]
        m.clock.now += 5
        m.reconcile(dispatch_due=True)
        assert calls == [did] and m.status(run)["phase"] == "acquiring"
        assert m.db.one(acquisition.RUN, run)["last_reason"] == "CLEARING"
        with m.db.transaction() as conn:
            conn.execute("SAVEPOINT test")
            assert not acquisition.safe_history(conn, run)
            conn.execute("ROLLBACK TO test")
    m.reconcile()
    assert m.status(run)["phase"] == "waiting_capacity"
    assert m.db.one(DEV, did)["device_released"]
    m.clock.now += 2
    assert m.advance_acquisition(run)["device_lease"] != did
    m.revoke("g")


@pytest.mark.parametrize("point", ["submit", "reservation", "ensure"])
def test_racing_release_blocks_child(tmp_path, monkeypatch, point):
    m, c = setup(tmp_path, max_concurrent_devices=3)
    t = m.submit("g", replace(SPEC, reuse_policy="never"))
    end(m, c, seq=1)
    peer = LocalMaster(tmp_path, m.compute, clock=m.clock)
    stage = {"submit": "files", "reservation": "_offers", "ensure": "access"}[point]
    original = getattr(m, stage)

    def race(*a, **kw):
        peer.request_release(t["device_lease"])
        return original(*a, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(m, stage, race)
        patch.setattr(c, "release", lambda *a: ReleaseResult(False))
        patch.setattr(c, "ensure", lambda *a: pytest.fail("overlapping replacement"))
        m.evaluate_auto_resume(t["run"])
        assert list(c.allocations) == [t["device_lease"]]
        assert m.db.one(DEV, t["device_lease"])["release_requested"]
    m.reconcile()
    m.clock.now += 20
    m.reconcile(dispatch_due=True)
    assert len(c.allocations) == 1 and t["device_lease"] not in c.allocations
    m.revoke("g")


def test_manual_and_automatic_share_failed_task_claim(tmp_path):
    m, c = setup(tmp_path, max_retries_per_run=8, max_concurrent_devices=8)
    parent = m.submit("g", COLD)
    end(m, c, seq=1)
    gate = Barrier(2)

    def launch(auto):
        peer = LocalMaster(tmp_path, m.compute, clock=m.clock)
        gate.wait(5)
        if auto:
            return peer.evaluate_auto_resume(parent["run"])
        try:
            return peer.resume(parent["run"], request_key="manual")
        except OrchError as exc:
            assert "already claimed" in str(exc)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(launch, [False, True]))
    children = m.db.rows("SELECT run_id FROM run_acquisitions WHERE parent_run_id=?", parent["run"])
    assert len(children) == len(c.allocations) == 1
    assert (
        m.db.one("SELECT * FROM recovery_claims WHERE task_lease_id=?", parent["task_lease"])[
            "successor"
        ]
        == children[0]["run_id"]
    )
    m.revoke("g")


@pytest.mark.parametrize("unbound", [True, False])
def test_workflow_recovers_stale_binding_across_restart(tmp_path, unbound):
    m, c = setup(tmp_path)
    wf = WorkflowEngine(m)
    wf.create("flow", "g", {"a": asdict(COLD)})
    parent = wf.tick("flow")["nodes"]["a"]
    end(m, c, seq=1)
    child = m.evaluate_auto_resume(parent["run"])
    with m.db.transaction() as conn:
        conn.execute(
            "UPDATE workflow_nodes SET active_run_id=?,active_task_lease_id=?",
            (None, None) if unbound else (parent["run"], parent["task_lease"]),
        )
    peer = WorkflowEngine(LocalMaster(tmp_path, m.compute, clock=m.clock))
    bound = peer.refresh("flow")["nodes"]["a"]
    assert (bound["run"], bound["task_lease"]) == (child["run"], child["task_lease"])
    end(m, c, code=0)
    assert peer.tick("flow")["status"] == "succeeded"
    assert len(m.db.rows("SELECT * FROM task_leases")) == 2


def test_workflow_defers_concurrency_limit(tmp_path):
    m, c = setup(tmp_path, max_concurrent_devices=1)
    wf = WorkflowEngine(m)
    wf.create("flow", "g", {"a": asdict(COLD)})
    parent = wf.tick("flow")["nodes"]["a"]["run"]
    end(m, c, seq=1)
    blocker = m.submit("g", COLD)
    assert m.evaluate_auto_resume(parent) == {"deferred": True}
    assert wf.tick("flow")["nodes"]["a"]["status"] == "running"
    m.stop(blocker["run"])
    child = wf.tick("flow")["nodes"]["a"]["run"]
    assert child == m.status(parent)["auto_resumed_to"] and child != parent
    m.revoke("g")


@pytest.mark.parametrize("fault", ["deadline", "lost", "probe"])
def test_infrastructure_attribution(tmp_path, monkeypatch, fault):
    m, c = setup(tmp_path, hardware_demote_threshold=1)
    t = m.submit("g", replace(SPEC, auto_resume="infra"))
    if fault == "deadline":
        m.clock.now += 301
    elif fault == "lost":
        c.allocations[t["device_lease"]] = "lost"
    else:

        def unreachable(*args, **kwargs):
            raise TimeoutError

        monkeypatch.setattr(c, "health_check", unreachable)
        end(m, c, tail="TypeError: bad user argument")
    m.reconcile(dispatch_due=True)
    current = m.status(t["run"])
    assert not current["demoted_hardware"]
    if fault == "lost":
        assert current["auto_resumed_to"]
    else:
        assert current["reason"] == ("EXIT_NONZERO" if fault == "probe" else "DEADLINE")
        assert not current["auto_resumed_to"] and not m.leases()
    m.revoke("g")


def test_unknown_after_receipt_has_durable_cleanup_deadline(tmp_path):
    m, c = setup(tmp_path)
    t = m.submit("g", SPEC)
    did = t["device_lease"]
    c.allocations[did] = "unknown"
    publish(c.assignment, "terminal", exit_code=0)
    m.reconcile()
    until_ts = m.db.one(TASK, t["run"])["verify_until"]
    assert 0 < m.poll_delay(300) <= until_ts - m.clock() <= 20
    m.clock.now = until_ts + 1
    peer = LocalMaster(tmp_path, m.compute, clock=m.clock)
    peer.reconcile()
    assert not c.allocations and peer.status(t["run"])["task_result"] == "succeeded"


def test_health_does_not_block_sibling_deadline(tmp_path, monkeypatch):
    (tmp_path / "targets.toml").write_text("[master]\nmin_free_disk_gb=1.5")
    m, c = setup(tmp_path, max_concurrent_devices=2)
    sibling = m.submit("g", replace(COLD, duration_s=2))["device_lease"]
    t = m.submit("g", replace(SPEC, duration_s=9))
    checks = []

    def probe(did, **kwargs):
        checks.append((kwargs["deadline"] - m.clock(), kwargs["min_free_disk_gb"]))
        m.clock.now += 3
        until(lambda: m.db.one(DEV, sibling)["device_released"], timeout=3)
        return HealthResult(True)

    monkeypatch.setattr(c, "health_check", probe)
    end(m, c, code=0)
    assert checks == [(9, 1.5)]
    assert list(c.allocations) == [t["device_lease"]]
    m.revoke("g")


def test_remote_budget_across_colab_and_ssh(tmp_path, monkeypatch):
    now = time.time()
    calls = []

    def runner(argv, *, input=None, timeout):
        nonlocal now
        calls.append(timeout)
        now += 7
        return subprocess.CompletedProcess(argv, 0, "orch-d" if argv[0] == "colab" else "[0,true]")

    backend = ColabAdapter(root=tmp_path, runner=runner)
    monkeypatch.setattr(remote.time, "time", lambda: now)
    h = backend.health_check("d", hardware="V100", deadline=now + 12)
    assert h.reason == "DISK" and not h.healthy
    assert calls == [12, 5]


@pytest.mark.parametrize("explicit", [False, True])
def test_both_paths_check_current_inventory_and_disk(tmp_path, explicit):
    m, c = setup(tmp_path)
    t = m.submit("g", SPEC)
    end(m, c, code=0)
    did = t["device_lease"]
    for c.allocations[did] in ("unknown", "finished"):
        if c.allocations[did] == "finished":
            c.unhealthy.add(did)
        with pytest.raises(OrchError):
            m.submit(
                "g",
                replace(SPEC, reuse_policy="require", duration_s=10),
                reuse_device=did if explicit else None,
            )
        assert m.db.one(DEV, did)["generation"] == 1
    m.revoke("g")


def test_v100_gpu_probe_and_tpu_exclusions(tmp_path, monkeypatch):
    calls = []

    def probe(cmd, **opts):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "0, V100")

    monkeypatch.setattr(subprocess, "run", probe)
    for model in ("cpu", "v2-8", "v3-8", "v4-8", "v5e1", "v5p-8", "v6e1", "TPU"):
        assert health.probe(str(tmp_path), model, (0,), False)[1] is None
    assert health.probe(str(tmp_path), "V100", (0,), False)[1]
    assert len(calls) == 1 and calls[0][0] == "nvidia-smi"


def test_ssh_revoked_before_retry_without_cleanup_marker(tmp_path, monkeypatch):
    calls = []
    entered, proceed, cleaning, drain = Event(), Event(), Event(), Event()

    def runner(argv, *, input, timeout):
        if "start_new_session=True" in input:
            calls.append(input)
            entered.set()
            assert proceed.wait(6)
            return subprocess.CompletedProcess(argv, 255)
        return subprocess.CompletedProcess(argv, 0, "")

    backend = SSHAdapter(
        "node",
        (),
        "cpu",
        8,
        20,
        root=tmp_path / "slots",
        runner=runner,
        mounted_volumes=("local",),
        network_zones=("local",),
    )
    m = LocalMaster(tmp_path, {"ssh": backend})
    m.create_grant(Grant("g", ("ssh",)))
    original = backend.release

    def blocked(*args):
        cleaning.set()
        assert drain.wait(8)
        return original(*args)

    monkeypatch.setattr(backend, "release", blocked)
    peer = LocalMaster(tmp_path, m.compute)
    with ThreadPoolExecutor(2) as pool:
        future = pool.submit(m.submit, "g", TaskSpec(("train",)))
        try:
            assert entered.wait(4)
            revoke = pool.submit(peer.revoke, "g")
            assert cleaning.wait(4)
            proceed.set()
            # The submitting controller can also pick up the pending cleanup.
            # Synchronize on exit from start(), before either release can proceed.
            device = backend.root / m.leases()[0]["device_lease_id"]
            until(lambda: (device / "1" / "uncertain").exists(), timeout=4)
            assert len(calls) == 1 and not (device / "release").exists()
        finally:
            proceed.set()
            drain.set()
        revoke.result()
        assert future.result()["reason"] == "GRANT_REVOKED" and len(calls) == 1
    assert not m.leases()


def test_real_flock_hides_incomplete_launch(tmp_path):
    python = [sys.executable] if os.name != "nt" else ["wsl.exe", "-d", "Ubuntu", "--", "python3"]
    if not shutil.which(python[0]):
        pytest.skip("requires POSIX or WSL")

    def runner(argv, *, input, timeout):
        return subprocess.run(
            [*python, "-I", "-"],
            input=input,
            text=True,
            cwd=tmp_path,
            timeout=timeout,
            capture_output=True,
            errors="replace",
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    backend = SSHAdapter(
        "node", (), "cpu", 8, 20, root=tmp_path / "local", remote_root="remote", runner=runner
    )
    local = backend.root / "d" / "2"
    local.mkdir(parents=True)
    (local / "active").touch()
    source = """import fcntl,sys,pathlib
slot=pathlib.Path('remote/d/2')
slot.mkdir(parents=True)
lock=(slot/'.boot.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX)
(slot/'launching').touch()
print('locked',flush=True)
sys.stdin.readline()
"""
    with subprocess.Popen(
        [*python, "-I", "-c", source],
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as p:
        try:
            assert p.stdout.readline().strip() == "locked"
            assert backend.inspect("d")[0].state == "unknown"
        finally:
            p.stdin.close()
            p.wait(10)
    assert backend.inspect("d")[0].state == "lost"


def test_pending_marker_masks_incomplete_generation(tmp_path):
    commands = Sessions()
    commands.state = "lost"
    commands.sessions.add("orch-d")
    slot = tmp_path / "d" / "2"
    slot.mkdir(parents=True)
    (slot / "pending").write_text(str(time.time() + 60))
    for backend in (
        SSHAdapter("node", (), "cpu", 8, 20, root=tmp_path, runner=commands),
        ColabAdapter(root=tmp_path, runner=commands),
    ):
        assert backend.inspect("d")[0].state == "unknown"


def test_extend_response_inflight(tmp_path, monkeypatch):
    m, c = setup(tmp_path)
    started, go = Event(), Event()
    ensure = c.ensure

    def block(*args):
        started.set()
        assert go.wait(5)
        return ensure(*args)

    monkeypatch.setattr(c, "ensure", block)
    with ThreadPoolExecutor(1) as pool:
        launch = pool.submit(m.submit, "g", replace(COLD, acquire_timeout_s=100))
        try:
            assert started.wait(4)
            q = m.db.one("SELECT * FROM run_acquisitions")
            info = mcp.call(m, "run_extend", {"run": q["run_id"], "acquire_timeout_s": 30})[
                "structuredContent"
            ]["data"]
            assert (
                info["acquisition_state"] == "acquiring" and info["acquire_by"] == q["acquire_by"] + 30
            )
        finally:
            go.set()
        assert launch.result()["acquisition_state"] == "running"
    m.revoke("g")


@pytest.mark.parametrize("restore_mode", [True, False])
def test_mutation_before_final_seal_with_restored_mtime(tmp_path, restore_mode):
    src = tmp_path / "src"
    data = b"original"
    src.write_bytes(data)
    item = item_for(src, data)
    first = cache(tmp_path)
    link = tmp_path / "stage"
    first.stage({"driver": "posix"}, item, link, 3)
    before = link.stat()
    time.sleep(0.01)
    link.chmod(0o600)
    link.write_bytes(b"tampered")
    os.utime(link, ns=(before.st_atime_ns, before.st_mtime_ns))
    if restore_mode:
        link.chmod(0o444)
    first.before_cleanup()
    agent.discard(link)
    first.prune(final=True)
    assert item["sha256"] not in json.loads(first.sidecar.read_text())
    cache(tmp_path).stage({"driver": "posix"}, item, link, 3)
    assert link.read_bytes() == data


def test_duplicate_content_fast_path_within_generation(tmp_path, monkeypatch):
    src = tmp_path / "src"
    data = b"same bytes"
    src.write_bytes(data)
    item = item_for(src, data)
    current = cache(tmp_path)
    current.stage({"driver": "posix"}, item, tmp_path / "one", 3)
    monkeypatch.setattr(agent, "hash_file", lambda *a: pytest.fail("duplicate rehashed"))
    monkeypatch.setattr(agent, "download", lambda *a: pytest.fail("duplicate downloaded"))
    stats = SimpleNamespace(transfer=Counter())
    monkeypatch.setattr(agent._local, "agent", stats, raising=False)
    for name in ("two", "three"):
        current.stage({"driver": "posix"}, item | {"uri": name}, tmp_path / name, 3)
        assert (tmp_path / name).samefile(tmp_path / "one")
    assert stats.transfer["cache_fast_hits"] == 2


@pytest.mark.parametrize("mode", ["auto", "verify"])
def test_mutated_etag_hint_cannot_redirect_inputs(tmp_path, mode):
    first = cache(tmp_path)
    items = []
    for value in (b"original", b"unwanted"):
        src = tmp_path / value.decode()
        src.write_bytes(value)
        item = {"dir": "inputs", "uri": str(src), "size_bytes": len(value), "etag": value.decode()}
        items.append(item)
        stage = tmp_path / "stage"
        first.stage({"driver": "posix"}, item, stage, 3)
        agent.discard(stage)
    first.prune(final=True)
    keys = json.loads(first.index.read_text())
    assert len(keys) == 2
    first.index.write_text(json.dumps(dict.fromkeys(keys, hashlib.sha256(b"unwanted").hexdigest())))
    cache(tmp_path, mode).stage({"driver": "posix"}, items[0], stage, 3)
    assert stage.read_bytes() == b"original"


def test_sparse_44gb_metadata_fast_path(tmp_path, monkeypatch):
    current = cache(tmp_path)
    current.root.mkdir()
    records = {}
    items = []
    # Synthetic sealed metadata isolates the cost of reopening and hardlinking 234 files.
    for n in range(234):
        digest = f"{n:064x}"
        path = current.root / digest
        with path.open("wb") as f:
            if sys.platform == "win32":
                import msvcrt

                handle = ctypes.c_void_p(msvcrt.get_osfhandle(f.fileno()))
                assert ctypes.windll.kernel32.DeviceIoControl(
                    handle, 0x900C4, None, 0, None, 0, ctypes.byref(ctypes.c_uint32()), None
                )
            f.seek(44 * 1024**3 // 234)
            f.write(b"\0")
        path.chmod(0o444)
        st = path.stat()
        records[digest] = current._stamp(st) | {
            "ctime_ns": st.st_ctime_ns,
            "change_ns": agent.change_time(path, st),
            "md5": "0" * 32,
        }
        items.append({"dir": "inputs", "sha256": digest, "size_bytes": st.st_size})
    current.sidecar.write_text(json.dumps(records))
    monkeypatch.setattr(agent, "hash_file", lambda *a: pytest.fail("unexpected rehash"))
    monkeypatch.setattr(agent, "download", lambda *a: pytest.fail("unexpected download"))
    stats = SimpleNamespace(transfer=Counter())
    monkeypatch.setattr(agent._local, "agent", stats, raising=False)
    start = time.monotonic()
    second = cache(tmp_path)
    for n, item in enumerate(items):
        second.stage({}, item, tmp_path / str(n), 3)
    assert time.monotonic() - start < 5
    assert stats.transfer["cache_fast_hits"] == 234 and stats.transfer["cache_hit_bytes"] >= 44 * 1024**3
    assert all(
        (tmp_path / str(n)).samefile(current.root / item["sha256"]) for n, item in enumerate(items)
    )


def test_posix_cache_pre_cleanup_rejects_restored_mode_and_mtime(tmp_path):
    python = [sys.executable] if os.name != "nt" else ["wsl.exe", "-d", "Ubuntu", "--", "python3"]
    if not shutil.which(python[0]):
        pytest.skip("requires POSIX or WSL")
    # Run the actual standalone module under Linux so that chmod and unlink update ctime.
    from pathlib import Path

    source = Path(agent.__file__).read_text(encoding="utf8")
    program = (
        f"__name__='cache_test'\n{source}"
        + """
import tempfile
with tempfile.TemporaryDirectory() as name:
    root=Path(name)
    config={"task":{},"offer":{"reusable":True}}
    obj=InputCache(root/"1",config)
    data=b"original"
    src=root/"source"
    src.write_bytes(data)
    key=hashlib.sha256(data).hexdigest()
    item={"sha256":key,"size_bytes":8,"dir":"inputs","uri":str(src)}
    out=root/"link"
    obj.stage({"driver":"posix"},item,out,1)
    saved=out.stat()
    time.sleep(.01)
    out.chmod(0o600)
    out.write_bytes(b"tampered")
    os.utime(out,ns=(saved.st_atime_ns,saved.st_mtime_ns))
    out.chmod(0o444)
    obj.before_cleanup()
    out.unlink()
    obj.prune(final=True)
    assert key not in json.loads(obj.sidecar.read_text())
    InputCache(root/"2",config).stage({"driver":"posix"},item,out,1)
    assert out.read_bytes()==data
"""
    )
    result = subprocess.run(
        [*python, "-I", "-"],
        cwd=tmp_path,
        input=program,
        check=False,
        text=True,
        capture_output=True,
        errors="replace",
        timeout=15,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert result.returncode == 0, result.stderr


def test_blocked_inventory_cannot_outlive_verification(tmp_path, monkeypatch):
    m, c = setup(tmp_path)
    t = m.submit("g", SPEC)
    did = t["device_lease"]
    c.allocations[did] = "unknown"
    publish(c.assignment, "terminal", exit_code=1)
    m.reconcile()
    m.clock.now = m.db.one(TASK, t["run"])["verify_until"] - 0.15
    done = Event()
    inspect = c.inspect

    def hung(*args):
        done.wait(4)
        return inspect(*args)

    monkeypatch.setattr(c, "inspect", hung)
    try:
        start = time.monotonic()
        m.reconcile()
        assert time.monotonic() - start < 2
        assert not c.allocations and m.status(t["run"])["reason"] == "EXIT_NONZERO"
    finally:
        done.set()


def test_guard_rechecks_after_sleep_even_without_deadline(tmp_path, monkeypatch):
    calls = []

    def runner(argv, **kw):
        calls.append(argv[0])
        return subprocess.CompletedProcess(argv, 255, "", "")

    cancelled = Event()
    monkeypatch.setattr(remote.time, "sleep", lambda delay: cancelled.set())
    ssh = SSHAdapter("node", (), "cpu", 8, 20, root=tmp_path, runner=runner)
    with pytest.raises(OSError):
        ssh.execute("d", "pass", retry=True, cancelled=cancelled.is_set)
    cancelled.clear()
    with pytest.raises(OSError):
        ColabAdapter(root=tmp_path, runner=runner).warm_sessions("d", cancelled=cancelled.is_set)
    assert calls == ["ssh", "colab"]


def test_health_bound_even_if_adapter_ignores_timeout(tmp_path, monkeypatch):
    m, c = setup(tmp_path)
    task = m.submit("g", SPEC)
    d = m.db.one(DEV, task["device_lease"])
    d["stop_by"] = m.clock() + 0.1
    drain = Event()

    def hung(*a, **kw):
        drain.wait(4)
        return HealthResult(True)

    monkeypatch.setattr(c, "health_check", hung)
    try:
        start = time.monotonic()
        assert m._health(d).reason == "PROBE_UNCERTAIN"
        assert time.monotonic() - start < 2
    finally:
        drain.set()
        m.revoke("g")
