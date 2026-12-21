"""Acquisition window extensions and metadata-only cache hits."""

import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Event
from types import SimpleNamespace

import pytest
from test_acquire_backoff import SPEC, setup_cloud
from test_e2e_chaos_stress import until

from ml_orch_v2 import acquisition, mcp
from ml_orch_v2.agent import node_agent as agent
from ml_orch_v2.master import LocalMaster
from ml_orch_v2.types import Grant, IdempotencyConflict, OrchError, StaleLease, TaskSpec
from ml_orch_v2.workflow import WorkflowEngine


def test_extend_during_slow_refusal_restart(tmp_path, monkeypatch):
    m, cloud, clock = setup_cloud(tmp_path)
    entered, release = Event(), Event()
    ensure = cloud.ensure

    def blocked(*args):
        entered.set()
        assert release.wait(6)
        clock.now += 41
        return ensure(*args)

    monkeypatch.setattr(cloud, "ensure", blocked)
    spec = replace(SPEC, acquire_timeout_s=40)
    with ThreadPoolExecutor(1) as pool:
        f = pool.submit(m.submit, "g", spec, "task-key")
        try:
            assert entered.wait(4)
            peer = LocalMaster(tmp_path, m.compute, clock=clock)
            q = m.db.one("SELECT * FROM run_acquisitions")
            run = q["run_id"]
            peer.extend(run, acquire_timeout_s=90, request_key="extra")
        finally:
            release.set()
        new = f.result()
    assert new["phase"] == "waiting_capacity" and new["acquire_by"] == q["acquire_by"] + 90
    restarted = LocalMaster(tmp_path, m.compute, clock=clock)
    restarted.extend(run, acquire_timeout_s=90, request_key="extra")
    assert restarted.submit("g", spec, "task-key") == new
    with pytest.raises(IdempotencyConflict):
        restarted.extend(run, acquire_timeout_s=80, request_key="extra")
    after = m.db.one(acquisition.RUN, run)
    for name in ("spec_json", "request_hash", "request_key", "round_no"):
        assert after[name] == q[name]
    assert len(m.db.rows("SELECT * FROM events WHERE event_type='acquire_extended'")) == 1
    clock.now = new["acquire_by"]
    with pytest.raises(StaleLease):
        m.extend(run, acquire_timeout_s=10)
    assert m.status(run)["reason"] == "ACQUIRE_TIMEOUT"


def test_extend_cli_mcp_and_policy(tmp_path, monkeypatch):
    m, c, _ = setup_cloud(tmp_path)
    t = m.submit("g", SPEC)

    def unexpected(*args):
        pytest.fail("provider IO")

    monkeypatch.setattr(c, "offers", unexpected)
    run = t["run"]
    args = {"run": run, "acquire_timeout_s": 20, "request_key": "cli"}
    p = subprocess.run(
        [
            "ml-orch-v2",
            "--root",
            str(tmp_path),
            "--json",
            "run",
            "extend",
            run,
            "--acquire-timeout",
            "+20",
            "--key",
            "cli",
        ],
        capture_output=True,
        text=True,
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert json.loads(p.stdout)["data"]["acquire_by"] == t["acquire_by"] + 20
    assert (
        mcp.call(m, "run_extend", args)["structuredContent"]["data"]["acquire_by"]
        == t["acquire_by"] + 20
    )
    assert mcp.call(m, "run_extend", args | {"seconds": 1})["isError"]
    for kwargs in ({}, {"acquire_timeout_s": -1}, {"acquire_timeout_s": float("inf")}):
        with pytest.raises(OrchError):
            m.extend(run, **kwargs)
    with m.db.transaction() as conn:
        conn.execute("UPDATE grants SET expires_at=?", (t["acquire_by"] + SPEC.duration_s + 21,))
    with pytest.raises(OrchError, match="expires"):
        m.extend(run, acquire_timeout_s=2)
    with m.db.transaction() as conn:
        conn.execute("UPDATE grants SET policy_json=?", (json.dumps({"allow_extension": False}),))
    with pytest.raises(OrchError, match="forbids"):
        m.extend(run, acquire_timeout_s=1)


def cache(root, mode="auto"):
    return agent.InputCache(root / "1", {"offer": {"reusable": True}, "task": {"input_cache": mode}})


def item_for(src, data, algo="sha256"):
    return {
        "dir": "inputs",
        "uri": str(src),
        "size_bytes": len(data),
        algo: hashlib.new(algo, data).hexdigest(),
    }


@pytest.mark.parametrize("algo", ["sha256", "md5"])
@pytest.mark.parametrize(
    "fault", ["none", "verify", "overwrite", "truncate", "corrupt", "missing", "writable"]
)
def test_sealed_cache(tmp_path, monkeypatch, algo, fault):
    data = b"original"
    src = tmp_path / "src"
    src.write_bytes(data)
    item = item_for(src, data, algo)
    first = cache(tmp_path)
    path = tmp_path / "stage"
    plan = {"driver": "posix"}
    first.stage(plan, item, path, 3)
    agent.discard(path)
    first.prune(final=True)
    stored = first.root / hashlib.sha256(data).hexdigest()
    if fault in ("overwrite", "truncate", "writable"):
        stored.chmod(0o600)
        if fault != "writable":
            stored.write_bytes(b"tampered" if fault == "overwrite" else b"x")
            stored.chmod(0o444)
    elif fault == "corrupt":
        first.sidecar.write_bytes(b"{")
    elif fault == "missing":
        first.sidecar.unlink()
    a = SimpleNamespace(
        release=tmp_path / "release",
        transfer=Counter(),
        phases=Counter(),
        verified=time.monotonic(),
        spec={},
        stop_by=time.time() + 100,
    )
    monkeypatch.setattr(agent._local, "agent", a, raising=False)
    second = cache(tmp_path, "verify" if fault == "verify" else "auto")
    if fault == "none":
        monkeypatch.setattr(agent, "hash_file", lambda *args: pytest.fail("unexpected rehash"))
    second.stage(plan, item, path, 3)
    assert path.samefile(stored) and path.read_bytes() == data
    assert a.transfer["cache_fast_hits"] == int(fault == "none")
    if fault in ("overwrite", "truncate"):
        assert a.transfer["cache_invalidations"] == 1 and a.transfer["download_bytes"] == len(data)
    elif fault != "none":
        assert a.transfer["cache_rehash_bytes"] == len(data) and a.transfer["download_bytes"] == 0


def test_parallel_verification_outside_commit(tmp_path, monkeypatch):
    first = cache(tmp_path)
    items = []
    for i in range(4):
        path = tmp_path / str(i)
        data = bytes([i])
        path.write_bytes(data)
        items.append(item_for(path, data))
        first.stage({"driver": "posix"}, items[-1], tmp_path / f"d{i}", 3)
    barrier = Barrier(4)
    second = cache(tmp_path, "verify")
    real = agent.hash_file

    def hash_file(*args):
        assert not second.commit.locked()
        barrier.wait(3)
        return real(*args)

    monkeypatch.setattr(agent, "hash_file", hash_file)
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                lambda i: second.stage({"driver": "posix"}, items[i], tmp_path / f"e{i}", 3), range(4)
            )
        )


def test_mcp_extension_overtakes_watch(tmp_path):
    m = LocalMaster(tmp_path)
    m.create_grant(Grant("g", max_concurrent_devices=1))
    warm = m.submit("g", TaskSpec((sys.executable, "-c", "pass"), keep_warm_s=90))
    assert not m.wait(warm["run"])["device_released"]
    WorkflowEngine(m).create("w", "g", {"train": {"command": ["unused"], "acquire_timeout_s": 300}})
    with subprocess.Popen(
        ["ml-orch-v2-mcp", "--root", str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as p:

        def send(i, name, **args):
            p.stdin.write(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": i,
                        "method": "tools/call" if i else "initialize",
                        "params": {"name": name, "arguments": args},
                    }
                )
                + "\n"
            )
            p.stdin.flush()

        try:
            send(0, "")
            assert json.loads(p.stdout.readline())["id"] == 0
            send(1, "wf_watch", workflow_id="w", interval=0.1)
            q = until(
                lambda: m.db.rows(
                    "SELECT * FROM run_acquisitions WHERE state='waiting_capacity' AND round_no>0"
                )
            )[0]
            send(2, "run_extend", run=q["run_id"], acquire_timeout_s=40, request_key="ext")
            until(
                lambda: m.db.one(acquisition.RUN, q["run_id"])["acquire_by"] == q["acquire_by"] + 40,
                timeout=4,
            )
            assert json.loads(p.stdout.readline())["id"] == 2
            send(3, "run_stop", run=q["run_id"])
            p.stdin.close()
            assert p.wait(timeout=6) == 0
        finally:
            if p.poll() is None:
                p.kill()
            m.release(warm["device_lease"])
