"""Process-boundary and adversarial tests. Commands target only private tmp_path state."""

import ast
import http.client
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from graphlib import CycleError
from pathlib import Path
from queue import Queue
from urllib.parse import urlsplit

import pytest
from test_m2_backends_wf_mcp import Commands, Drive, assignment

from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.compute_slurm import SlurmAdapter
from ml_orch_v2.adapters.compute_ssh import SSHAdapter
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter
from ml_orch_v2.adapters.storage_local import LocalFSStorage
from ml_orch_v2.master import TASK, LocalMaster
from ml_orch_v2.protocols import GuardedStorage
from ml_orch_v2.types import (
    Budget,
    CapacityUnavailable,
    Grant,
    HardwareNeeds,
    OrchError,
    ReadOnlyViolationError,
    StaleLease,
    TaskSpec,
)
from ml_orch_v2.workflow import WorkflowEngine

PY = sys.executable
CKPT = "import os,pathlib; (pathlib.Path(os.environ['ML_CKPT_DIR'])/'ready/7').write_bytes(b'state')"
LOAD = "import os,pathlib; assert (pathlib.Path(os.environ['ML_RESUME_DIR'])/'7').read_bytes()==b'state'"
ROUNDS = int(os.environ.get("ML_ORCH_STRESS_ROUNDS", "12"))


def job(script="pass", **kw):
    return {"command": [PY, "-c", script], "duration_s": 25, **kw}


def until(probe, timeout=8):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = probe()
        if result:
            return result
        time.sleep(0.03)
    pytest.fail(f"condition not met in {timeout}s")


def integrity(m):
    assert m.db.rows("PRAGMA integrity_check") == [{"integrity_check": "ok"}]
    assert not m.db.rows("PRAGMA foreign_key_check")
    assert not m.db.rows("""SELECT * FROM task_leases t JOIN device_leases d USING(device_lease_id)
        WHERE (d.device_released AND (NOT d.release_requested OR d.phase!='released'))
        OR (t.phase='ended' AND NOT t.token_revoked) OR (t.phase!='ended' AND d.release_requested)""")


def test_cli_real_lifecycle(tmp_path):
    state = tmp_path / "state"
    prefix = ["ml-orch-v2", "--json", "--root", str(state)]

    def cli(*args):
        p = subprocess.run([*prefix, *args], capture_output=True, timeout=40, check=False)
        assert p.returncode == 0, (p.stdout, p.stderr)
        response = json.loads(p.stdout)
        assert response["v"] == 1 and response["ok"] and not response["error"]
        return response["data"]

    code = tmp_path / "source files"
    code.mkdir()
    (code / "train.py").write_text(CKPT + "; print('v1')")
    hotfix = code / "hotfix.py"
    hotfix.write_text(LOAD + "; print('v2')")
    cli("grant", "create", "g", json.dumps({"readonly_roots": [str(code)]}))
    assert cli("grant", "show", "g")["status"] == "active"
    assert cli("plan", "g")[0]["provider_id"] == "local"
    spec = job(
        "import os,runpy,pathlib;runpy.run_path(str(next(pathlib.Path(os.environ['ML_CODE_DIR']).iterdir())))",
        code=str(code / "train.py"),
        keep_warm_s=18,
    )
    first = cli("run", "submit", "g", json.dumps(spec), "--key", "one")
    assert first["task_result"] == "succeeded" and first["checkpoint"]
    assert cli("run", "logs", first["run"])["tail"].strip() == "v1"
    assert cli("run", "status", first["run"]) == first
    device = first["device_lease"]
    assert cli("lease", "list")[0]["generation"] == 1
    assert cli("lease", "handoff", device, "--window", "15")["keep_warm_until"]
    second = cli("run", "submit", "g", json.dumps(job()), "--reuse-device", device)
    assert second["device_lease"] == device and second["generation"] == 2 and second["device_released"]
    resumed = cli(
        "run",
        "resume",
        first["run"],
        '{"keep_warm_s":0}',
        "--from",
        first["checkpoint"],
        "--code",
        str(hotfix),
    )
    assert resumed["task_result"] == "succeeded" and resumed["device_released"]
    assert cli("run", "logs", resumed["run"])["tail"].strip() == "v2"
    out = tmp_path / "fetched"
    assert cli("run", "fetch", first["run"], first["checkpoint"], str(out)) == 5
    assert out.read_bytes() == b"state"
    graph = {"build": job(), "train": job("raise SystemExit(1)", deps=["build"])}
    assert cli("wf", "plan", "g", json.dumps(graph))["train"]["deps"] == ["build"]
    cli("wf", "create", "w", "g", json.dumps(graph))
    cli("wf", "patch", "w", "train", json.dumps(job()))
    assert cli("wf", "tick", "w")["nodes"]["train"]["status"] == "pending"
    assert cli("wf", "watch", "w", "--interval", "0.05")["status"] == "succeeded"
    assert cli("wf", "show", "w")["status"] == "succeeded"
    assert cli("reconcile") == []
    assert sum(e["event_type"] == "dispatch" for e in cli("events")) == 5
    assert cli("events", "--after", str(cli("events")[-1]["event_id"])) == []
    # Keep the proxy owner alive while sibling CLIs extend and stop its running task.
    spec = job("import time; print('active',flush=True); time.sleep(20)")
    with subprocess.Popen(
        [*prefix, "run", "submit", "g", json.dumps(spec)], stdout=subprocess.PIPE
    ) as owner:
        try:

            def active_run():
                rows = cli("lease", "list")
                if rows:
                    return next(
                        (
                            e["run_id"]
                            for e in reversed(cli("events"))
                            if e["device_lease_id"] == rows[0]["device_lease_id"]
                            and e["event_type"] == "dispatch"
                        ),
                        None,
                    )
                return None

            active = until(active_run)
            until(lambda: "active" in cli("run", "logs", active)["tail"])
            assert cli("run", "extend", active, "5")["phase"] == "running"
            stopped = cli("run", "stop", active)
            assert stopped["task_result"] == "stopped"
            output, _ = owner.communicate(timeout=10)
            assert owner.returncode == 0 and json.loads(output)["data"]["task_result"] == "stopped"
            until(lambda: cli("lease", "release", stopped["device_lease"])["device_released"])
        finally:
            if owner.poll() is None:
                owner.kill()
                owner.wait(timeout=5)
    cli("grant", "revoke", "g")
    assert cli("grant", "show", "g")["status"] == "revoked"


@pytest.fixture
def rpc(tmp_path):
    """Keep one real MCP server alive, bound every request and drain stderr on teardown."""
    replies = Queue()
    with subprocess.Popen(
        ["ml-orch-v2-mcp", "--root", str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf8",
    ) as p:

        def read():
            for line in p.stdout:
                replies.put(line)
            replies.put(None)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        seq = 0

        def send(method=None, raw=None, notification=False, **params):
            nonlocal seq
            seq += 1
            message = {"jsonrpc": "2.0", "method": method, "params": params}
            if not notification:
                message["id"] = seq
            p.stdin.write((raw if raw is not None else json.dumps(message)) + "\n")
            p.stdin.flush()
            if notification:
                return None
            line = replies.get(timeout=25)
            assert line is not None, "MCP closed stdout"
            response = json.loads(line)
            assert response["jsonrpc"] == "2.0" and response["id"] == (seq if raw is None else None)
            return response

        try:
            yield send
        finally:
            p.stdin.close()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=5)
            reader.join(timeout=3)
            assert p.returncode == 0, p.stderr.read()


def test_mcp_pipe_lifecycle_and_error_recovery(rpc, tmp_path):
    assert rpc("initialize", protocolVersion="2025-06-18")["result"]["capabilities"] == {"tools": {}}
    rpc("notifications/initialized", notification=True)
    tools = {t["name"] for t in rpc("tools/list")["result"]["tools"]}

    called = set()

    def call(name, ok=True, **kw):
        called.add(name)
        assert name in tools
        result = rpc("tools/call", name=name, arguments=kw)["result"]
        data = json.loads(result["content"][0]["text"])
        assert data == result["structuredContent"] and data["ok"] == ok and result["isError"] != ok
        if not ok:
            assert data["error"]["hint"] and isinstance(data["error"]["retryable"], bool)
            return data["error"]["code"]
        return data["data"]

    call("grant_create", grant_id="g")
    assert call("grant_show", grant_id="g")["status"] == "active"
    assert call("plan", grant_id="g")[0]["hardware"] == "cpu"
    t = call(
        "run_submit",
        grant_id="g",
        spec=job(CKPT + ";print('pipe')", keep_warm_s=15),
        key="first",
        wait=True,
    )
    assert call("run_logs", run=t["run"])["tail"].strip() == "pipe"
    assert call("run_submit", False, grant_id="g", spec=job(), key="first") == "IDEMPOTENCY_CONFLICT"
    target = tmp_path / "exports" / "fetched"
    assert call("run_fetch", run=t["run"], ref=t["checkpoint"], destination=str(target)) == 5
    assert target.read_bytes() == b"state"
    did = t["device_lease"]
    assert call("lease_list")[0]["device_lease_id"] == did
    call("lease_handoff", device=did, window=10)
    nxt = call("run_submit", grant_id="g", spec=job("import time;time.sleep(8)"), reuse_device=did)
    assert call("run_stop", False, run=t["run"]) == "TOKEN_REVOKED_OR_STALE_GEN"
    assert call("run_status", run=nxt["run"])["generation"] == 2
    call("run_extend", run=nxt["run"], seconds=2)
    assert call("run_stop", run=nxt["run"])["task_result"] == "stopped"
    assert call("lease_release", device=did)["device_released"]
    assert (
        call("run_resume", run=t["run"], spec=job(LOAD, keep_warm_s=0), wait=True)["task_result"]
        == "succeeded"
    )
    for raw, code in [("{", -32700), ("[]", -32600), ("null", -32600), ('{"jsonrpc":"1.0"}', -32600)]:
        assert rpc(raw=raw)["error"]["code"] == code
    assert rpc("tools/call", name="unknown")["error"]["code"] == -32602
    assert rpc("unknown")["error"]["code"] == -32601
    graph = {"a": job(), "b": job("raise SystemExit(1)", deps=["a"])}
    call("wf_plan", grant_id="g", spec=graph)
    call("wf_create", workflow_id="w", grant_id="g", spec=graph)
    call("wf_patch", workflow_id="w", node_id="b", spec=job())
    assert call("wf_tick", workflow_id="w", wait=True)["nodes"]["a"]["status"] == "succeeded"
    assert call("wf_watch", workflow_id="w", interval=0.05)["status"] == "succeeded"
    assert call("wf_show", workflow_id="w")["status"] == "succeeded"
    assert not call("reconcile") and call("events")
    call("grant_revoke", grant_id="g")
    assert called == tools
    assert rpc("ping")["result"] == {}


def test_mcp_invalid_nested_input_does_not_kill_server(rpc):
    rpc("initialize")
    rpc("notifications/initialized", notification=True)
    rpc("tools/call", name="grant_create", arguments={"grant_id": "g"})
    for value in [{"inputs": [False]}, {"command": "pass"}, {"needs": []}, {"env": ["bad"]}]:
        result = rpc("tools/call", name="run_submit", arguments={"grant_id": "g", "spec": job() | value})
        assert result["result"]["isError"]
        assert rpc("ping")["result"] == {}
    for name, args in [
        ("grant_create", {"grant_id": "bad", "spec": {"budgets": []}}),
        ("wf_plan", {"grant_id": "g", "spec": {"a": job(env=42)}}),
        ("wf_create", {"grant_id": "g", "workflow_id": "bad", "spec": {"a": job(inputs=[True])}}),
        ("events", {"after": 2**70}),
    ]:
        assert rpc("tools/call", name=name, arguments=args)["result"]["isError"]
        assert rpc("ping")["result"] == {}
    assert rpc("tools/call", name="lease_list")["result"]["structuredContent"]["data"] == []


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    backend = MockCloudCompute(tmp_path / "backend", {"H100": "running"})
    assignments = {}
    ensure = backend.ensure

    def capture(did, spec, *args):
        assignments[spec.fence] = spec
        return ensure(did, spec, *args)

    monkeypatch.setattr(backend, "ensure", capture)
    with closing(LocalMaster(tmp_path, {"mock": backend})) as m:
        m.create_grant(
            Grant("g", ("mock",), budgets={"CU": Budget()}, max_concurrent_devices=9 * ROUNDS + 32)
        )
        yield m, assignments
        integrity(m)


def request(s, route, data=b"", method="POST"):
    headers = {"X-Lease-Fence": s.fence, "Authorization": "Bearer " + s.token}
    with closing(http.client.HTTPConnection(urlsplit(s.proxy_url).netloc, timeout=10)) as conn:
        conn.request(method, "/v1/" + route, data, headers)
        response = conn.getresponse()
        return response.status, json.loads(response.read())


def test_eight_masters_wal_duplicate_distinct_and_parallel_reap(cloud):
    m, _ = cloud
    start = threading.Barrier(8, timeout=25)

    def hammer(worker):
        with closing(LocalMaster(m.root, m.compute)) as peer:
            result = []
            for i in range(ROUNDS):
                start.wait()
                for key in ("global", f"dup-{i}", f"private-{worker}-{i}"):
                    t = peer.submit("g", TaskSpec(("noop",)), key)
                    result.append((key, t["run"]))
            return result

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(hammer, range(8)))
        pairs = {pair for worker in results for pair in worker}
        assert len(pairs) == len({run for key, run in pairs}) == len(m.leases()) == 1 + 9 * ROUNDS
        assert m.db.one("SELECT count(*) n FROM task_leases")["n"] == len(pairs)
        assert m.db.one("SELECT count(*) n FROM events WHERE event_type='dispatch'")["n"] == len(pairs)
        assert all(pool.map(m.stop, [r for _, r in pairs]))
    assert not m.leases()
    assert m.db.one("PRAGMA journal_mode")["journal_mode"] == "wal"


def test_race_release_stop_heartbeat_upload_receipt(cloud, monkeypatch):
    m, issued = cloud
    backend = m.compute["mock"]
    release = backend.release
    gate = threading.Barrier(2, timeout=10)

    def overlap(did, ref):
        gate.wait()
        return release(did, ref)

    monkeypatch.setattr(backend, "release", overlap)
    with ThreadPoolExecutor(8) as pool:
        for _ in range(ROUNDS):
            t = m.submit("g", TaskSpec(("noop",)))
            did = t["device_lease"]
            s = issued[f"{did}:1:{t['task_lease']}"]
            start = threading.Barrier(8, timeout=15)

            def race(i, start=start, t=t, did=did, s=s):
                start.wait()
                if i == 0:
                    return m.stop(t["run"])
                if i == 1:
                    return m.release(did)
                if i == 2:
                    return request(s, "receipt", b'{"exit_code":0,"tail":"done"}')[0]
                if i < 5:
                    return request(s, "heartbeat", b'{"oom":0}')[0]
                return request(s, f"out/checkpoint/{i}?seq={i}", b"X" * 1024, "PUT")[0]

            statuses = list(pool.map(race, range(8)))
            assert statuses[:2] == [True, True] and set(statuses[2:]) <= {200, 403}
            assert request(s, "heartbeat", b"{}")[0] == 403
            result = m.status(t["run"])
            assert result["device_released"] and result["task_result"] == "stopped"
            assert m.db.one(TASK, t["run"])["token_revoked"]
    assert m.db.one("SELECT count(*) n FROM events WHERE event_type='released'")["n"] == ROUNDS


def test_eight_way_handoff_and_stale_requests(cloud):
    m, issued = cloud
    t = m.submit("g", TaskSpec(("noop",), keep_warm_s=120))
    did = t["device_lease"]
    with ThreadPoolExecutor(8) as pool:
        for gen in range(1, ROUNDS + 1):
            old = issued[f"{did}:{gen}:{t['task_lease']}"]
            assert request(old, "receipt", b'{"exit_code":0}')[0] == 200
            m.compute["mock"].allocations[did] = "finished"
            m.reconcile()
            assert m.status(t["run"])["task_result"] == "succeeded"
            start = threading.Barrier(8, timeout=10)

            def handoff(_, start=start):
                start.wait()
                try:
                    return m.submit("g", TaskSpec(("noop",), keep_warm_s=120), reuse_device=did)
                except StaleLease:
                    return None

            latest = [r for r in pool.map(handoff, range(8)) if r]
            assert len(latest) == 1 and latest[0]["generation"] == gen + 1
            with pytest.raises(StaleLease):
                m.stop(t["run"])
            t = latest[0]

            def stale(i, old=old):
                if i % 2:
                    return request(old, "out/checkpoint/1?seq=1", b"stale", "PUT")
                return request(old, "heartbeat", b"{}")

            assert all(
                code == 403 and body["error"] == StaleLease.code
                for code, body in pool.map(stale, range(8))
            )
            assert m.status(t["run"])["phase"] == "running" and not m.status(t["run"])["checkpoint"]
    assert m.stop(t["run"])


def test_reverse_sequence_concurrent_retention(cloud):
    m, issued = cloud
    t = m.submit("g", TaskSpec(("noop",)))
    s = next(iter(issued.values()))

    def upload(i):
        status, data = request(s, f"out/checkpoint/{i}?seq={i}", str(i).encode(), "PUT")
        assert status == 200 and (data.get("ref") or data.get("superseded"))

    highest = 8 * ROUNDS
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(upload, range(highest, 0, -1)))
    assert request(s, "out/checkpoint/1?seq=1", b"1", "PUT") == (200, {"superseded": True})
    pointer = json.loads(next(m.root.rglob("latest.json")).read_bytes())
    assert pointer["seq"] == highest
    assert (
        Path(pointer["uri"]).read_bytes()
        == m.fetch(t["run"], m.status(t["run"])["checkpoint"])
        == str(highest).encode()
    )
    rows = m.db.rows("SELECT seq,uri FROM artifacts ORDER BY seq DESC")
    assert [r["seq"] for r in rows] == [highest, highest - 1, highest - 2]
    assert all(Path(r["uri"]).exists() for r in rows)
    m.stop(t["run"])


def crash(tmp_path, program, expected):
    # No finally blocks, connection shutdown or explicit checkpointing on these exits.
    setup = """import os,sys
from pathlib import Path
from ml_orch_v2.master import LocalMaster,TASK,DEV
from ml_orch_v2.types import Grant,TaskSpec
from ml_orch_v2.workflow import WorkflowEngine
m=LocalMaster(Path(sys.argv[1]))
m.create_grant(Grant("g"))
local=m.compute["local"]
spec=TaskSpec((sys.executable,"-c","pass"))
"""
    p = subprocess.run(
        [PY, "-c", setup + program, str(tmp_path)], capture_output=True, check=False, timeout=25
    )
    assert p.returncode == expected, p.stderr


def test_crash_device_ensure_intent_and_replay(tmp_path):
    crash(
        tmp_path,
        """
def die(did,*args):
    assert m.db.one(DEV,did)["phase"]=="acquiring"
    assert m.db.one("SELECT request_key FROM task_leases")["request_key"]=="intent"
    os._exit(83)
local.ensure=die
m.submit("g",spec,"intent")
""",
        83,
    )
    with closing(LocalMaster(tmp_path)) as m:
        (d,) = m.leases()
        expiry = d["create_by"] + d["visibility_grace_s"]
        m.reconcile(now=expiry - 0.01)
        assert m.leases()
        m.reconcile(now=expiry + 0.01)
        t = m.submit("g", TaskSpec((PY, "-c", "pass")), "intent")
        assert t["reason"] == "CREATE_EXPIRED" and t["log_gap"] and t["device_released"]
        assert len(m.db.rows("SELECT * FROM task_leases")) == 1 and not m.leases()
        integrity(m)


def test_crash_release_intent_reaped_by_fresh_master(tmp_path):
    crash(
        tmp_path,
        """
t=m.submit("g",spec)
next(iter(local.children.values())).wait(timeout=10)
def die(did,ref):
    assert m.db.one(DEV,did)["release_requested"]
    assert m.db.one(TASK,t["run"])["token_revoked"]
    os._exit(84)
local.release=die
m.stop(t["run"])
""",
        84,
    )
    with closing(LocalMaster(tmp_path)) as m:
        (d,) = m.leases()
        assert d["release_requested"] and not d["device_released"]
        m.reconcile()
        m.reconcile()
        assert not m.leases()
        assert len([e for e in m.db.events() if e["event_type"] == "released"]) == 1
        assert m.db.one("SELECT task_result FROM task_leases")["task_result"] == "stopped"
        integrity(m)


def test_crash_workflow_after_submit_before_binding(tmp_path):
    crash(
        tmp_path,
        """
wf=WorkflowEngine(m)
node={"command":spec.command}
wf.create("w","g",{"a":node,"b":dict(node,deps=["a"])})
assert wf.tick("w",wait=True)["nodes"]["a"]["status"]=="succeeded"
submit=m.submit
def die(*args,**kwargs):
    t=submit(*args,**kwargs)
    assert m.wait(t["run"])["task_result"]=="succeeded"
    os._exit(85)
m.submit=die
wf.tick("w")
""",
        85,
    )
    with closing(LocalMaster(tmp_path)) as m:
        wf = WorkflowEngine(m)
        b = wf.show("w")["nodes"]["b"]
        assert b["status"] == "running" and b["task_lease"] is None
        assert wf.tick("w", wait=True)["status"] == "succeeded"
        assert wf.tick("w")["status"] == "succeeded"
        assert len(m.db.rows("SELECT * FROM task_leases")) == 2 and not m.leases()
        integrity(m)


def test_hard_kill_agent_and_reap_from_peer(tmp_path):
    with (
        closing(LocalMaster(tmp_path)) as m,
        closing(LocalMaster(tmp_path, heartbeat_timeout_s=1)) as peer,
    ):
        m.create_grant(Grant("g"))
        pulse = tmp_path / "training-pulse"
        script = f"""import time,pathlib
p=pathlib.Path({pulse.as_posix()!r})
print('alive',flush=True)
for i in range(120):
    p.write_text(str(i))
    time.sleep(.05)
"""
        t = m.submit("g", TaskSpec.parse(job(script)))
        run = t["run"]
        slot, agent = next(iter(m.compute["local"].children.items()))
        until(lambda: "alive" in m.logs(run)["tail"])
        heartbeat = m.db.one(TASK, run)["last_heartbeat_at"]
        assert heartbeat and peer.compute["local"].inspect()[0].state == "running"
        agent.kill()
        agent.wait(timeout=5)
        peer.reconcile(now=heartbeat + 2)
        ended = peer.status(run)
        assert ended["task_result"] == "lost" and ended["reason"] == "AGENT_LOST"
        assert peer.logs(run)["log_gap"] and not ended["receipt"]
        assert ended["device_released"] and (slot.parent / "released").exists()
        time.sleep(0.25)
        stopped = pulse.read_bytes()
        time.sleep(0.25)
        assert stopped and pulse.read_bytes() == stopped
        integrity(peer)


def test_missed_heartbeat_without_provider_exit(cloud):
    m, issued = cloud
    t = m.submit("g", TaskSpec(("noop",), heartbeat_timeout_s=5))
    s = next(iter(issued.values()))
    assert request(s, "heartbeat", b"{}")[0] == 200
    ts = m.db.one(TASK, t["run"])["last_heartbeat_at"]
    m.reconcile(ts + 4.9)
    assert m.leases()
    m.reconcile(ts + 5.1)
    assert not m.leases() and m.logs(t["run"])["log_gap"]
    assert request(s, "heartbeat", b"{}")[0] == 403


@pytest.mark.parametrize("stall", [False, True], ids=["long-progress", "zero-byte-stall"])
def test_checkpoint_watchdog_in_real_agent(tmp_path, stall):
    timeout = 0.5
    attempts = []
    acks = []
    retried = threading.Event()
    drained = threading.Event()

    class Delayed(LocalFSStorage):
        def put(self, ns, kind, seq, name, stream, size_bytes=None, on_ack=None):
            if kind != "checkpoint":
                return super().put(ns, kind, seq, name, stream, size_bytes, on_ack)
            attempts.append(time.monotonic())
            if len(attempts) > 1:
                retried.set()
            if stall and len(attempts) == 1:
                # No reads or ACKs until the client has actually started another PUT.
                try:
                    retried.wait(4)
                    return super().put(ns, kind, seq, name, stream, size_bytes, on_ack)
                finally:
                    drained.set()

            def blocks():
                for b in b"".join(stream):
                    if not stall:
                        time.sleep(0.17)
                    yield bytes([b])

            def ack(n):
                on_ack(n)
                acks.append(n)

            return super().put(ns, kind, seq, name, blocks(), size_bytes, ack)

    with closing(LocalMaster(tmp_path, storage=Delayed())) as m:
        m.create_grant(Grant("g"))
        payload = b"0123456789ab"
        cmd = CKPT.replace("b'state'", repr(payload))
        if not stall:
            cmd += "; import time;time.sleep(2.5);assert not pathlib.Path(os.environ['ML_STOP_FILE']).exists()"
        t = m.submit("g", TaskSpec.parse(job(cmd, stall_timeout_s=timeout)))
        result = m.wait(t["run"])
        if stall:
            assert drained.wait(5) and len(attempts) == 2
            assert attempts[1] - attempts[0] >= timeout
        else:
            assert time.monotonic() - attempts[0] > 3 * timeout and len(attempts) == 1
        assert acks == list(range(1, len(payload) + 1))
        assert result["task_result"] == "succeeded" and result["checkpoint"]
        assert m.fetch(t["run"], result["checkpoint"]) == payload
        assert not list(tmp_path.rglob(".part-*"))
        warnings = next(tmp_path.rglob("warnings.log")).read_text()
        assert warnings.count("checkpoint warning") == int(stall)


def test_redaction_stream_receipt_and_events(tmp_path):
    lines = [
        "AWS_SECRET_ACCESS_KEY=superprivate1",
        '{"password": "superprivate2"}',
        "Authorization: Basic superprivate3",
        "api-key: superprivate4",
        "token=superprivate5",
    ]
    script = f"""import time
print("ready",flush=True)
print("to",end="",flush=True)
time.sleep(1.2)
print("ken=superprivate6",flush=True)
print({chr(10).join(lines)!r},flush=True)
time.sleep(1.4)
"""
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g"))
        run = m.submit("g", TaskSpec.parse(job(script)))["run"]
        until(lambda: "ready" in m.logs(run)["tail"])
        result = m.wait(run)
        assert result["task_result"] == "succeeded"
        events = m.db.events(run=run)
        live = "".join(
            json.loads(e["payload_json"])["entry"]["text"] for e in events if e["event_type"] == "logs"
        )
        receipt = m.fetch(run, result["receipt"]).decode()
        for data in [live, receipt, m.logs(run)["tail"], json.dumps(events)]:
            assert "ready" in data and "superprivate" not in data
            assert data.count("[REDACTED]") >= 6


def test_proxy_redacts_untrusted_diagnostics(cloud, monkeypatch):
    m, issued = cloud
    t = m.submit("g", TaskSpec(("noop",)))
    s = next(iter(issued.values()))
    message = f"warning api_key=superprivate {s.token}"
    assert request(s, "logs", json.dumps({"text": message}).encode())[0] == 200
    code, data = request(s, "receipt", json.dumps({"exit_code": 1, "tail": message}).encode())
    assert code == 200

    def fail(did):
        raise OSError("provider secret=superprivate")

    monkeypatch.setattr(m.compute["mock"], "inspect", fail)
    m.reconcile()
    for content in [
        m.logs(t["run"])["tail"],
        m.fetch(t["run"], data["ref"]).decode(),
        json.dumps(m.db.events()),
    ]:
        assert "warning" in content and "superprivate" not in content and s.token not in content
    assert m.stop(t["run"])


@pytest.mark.parametrize("drive", [False, True], ids=["local", "drive"])
def test_write_and_prune_canonical_boundaries(tmp_path, drive):
    transport = Drive()
    base = "gdrive://test" if drive else str(tmp_path)
    managed, ro = base + "/runs", base + "/runs/Frozen"
    store = GDriveAdapter(transport) if drive else LocalFSStorage()
    guard = GuardedStorage(store, managed, [ro])
    bad = [
        base + "/runs-other",
        managed + "/../escaped",
        managed + "/safe/../../escaped",
        ro + "/x",
        managed,
        managed + "/safe/../Frozen",
        "s3://test/runs/x",
        "gdrive://test2/runs/x",
    ]
    if drive:
        bad.extend(
            [
                managed + "/safe/%2e%2e%2FFrozen",
                managed + "/safe%5c..%5cFrozen",
                "GDRIVE://test/runs/%46rozen",
                managed + "/%2E%2E/out",
                managed + "/x?path=y",
                (tmp_path / "runs").as_uri(),
                managed + "/fRoZeN/child",
            ]
        )
    else:
        Path(ro).mkdir(parents=True)
        bad.append(Path(ro).as_uri() + "/child")
        if os.name == "nt":
            bad.append(managed + "/fRoZeN/child")
    for ns in bad:
        with pytest.raises(ReadOnlyViolationError):
            guard.put(ns, "checkpoint", 1, "weights", [b"bad"])
        with pytest.raises(ReadOnlyViolationError):
            guard.prune(ns, frozenset())
    for name in ("", "..", "/absolute", r"..\file", "sub/../file", "C:alt", "file:extra", "null\x00"):
        with pytest.raises(ReadOnlyViolationError):
            guard.put(managed + "/safe", "output", 1, name, [b"bad"])
    assert not transport.objects and not transport.listings
    safe = guard.put(managed + "/Frozen2", "output", 1, "ok", [b"ok"])
    assert b"".join(guard.get(safe.uri)) == b"ok"


def test_local_symlink_namespace_file_and_pointer(tmp_path):
    ro = tmp_path / "immutable"
    ro.mkdir()
    blob = ro / "original"
    blob.write_bytes(b"untouched")
    managed = tmp_path / "managed"
    managed.mkdir()
    guard = GuardedStorage(LocalFSStorage(), str(managed), [str(ro)])
    link = managed / "link"
    try:
        link.symlink_to(ro, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink privilege unavailable")
        raise
    with pytest.raises(ReadOnlyViolationError):
        guard.prune(str(link), frozenset())
    with pytest.raises(ReadOnlyViolationError):
        guard.put(str(link / "deeper"), "output", 1, "escape", [b"bad"])
    path = managed / "output/1"
    path.mkdir(parents=True)
    (path / "name").symlink_to(blob)
    with pytest.raises(ReadOnlyViolationError):
        guard.put(str(managed), "output", 1, "name", [b"bad"])
    (managed / "latest.json").symlink_to(blob)
    with pytest.raises(ReadOnlyViolationError):
        guard.put(str(managed), "checkpoint", 1, "weights", [b"bad"])
    with pytest.raises(ReadOnlyViolationError):
        guard.prune(str(managed), frozenset())
    assert blob.read_bytes() == b"untouched" and list(ro.iterdir()) == [blob]


def test_drive_transport_traversal_and_late_checkpoint():
    from ml_orch_v2.types import ObjectMeta

    class Shortcuts(Drive):
        def tree(self, root):
            return super().tree(root) + [ObjectMeta(root + "/%2e%2e/Frozen/secret", 5)]

    drive = Shortcuts()
    ns = "gdrive://test/data/runs"
    ro = "gdrive://test/data/Frozen"
    drive.objects[ro + "/secret"] = b"never"
    adapter = GDriveAdapter(drive, [ro])
    with pytest.raises(ReadOnlyViolationError):
        adapter.put("GDRIVE://test/data/frozen", "output", 1, "test", [b"X"])
    started, finish = threading.Event(), threading.Event()

    def late():
        started.set()
        assert finish.wait(5)
        yield b"old"

    with ThreadPoolExecutor(2) as pool:
        future = pool.submit(adapter.put, ns, "checkpoint", 1, "a", late())
        assert started.wait(3)
        newest = adapter.put(ns, "checkpoint", 5, "a", [b"current"])
        finish.set()
        old = future.result()
    assert adapter.latest(ns)["seq"] == 5
    assert adapter.prune(ns, frozenset()) == 1
    assert old.uri not in drive.objects and drive.objects[newest.uri] == b"current"
    assert drive.objects[ro + "/secret"] == b"never"
    assert all(".part-" not in name for name in drive.objects)


def assignment_from_stdin(source):
    # Parse, never execute the remote program. Values must be literal JSON data.
    tree = ast.parse(source)
    writes = [
        n for n in tree.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "sys.stdin"
    ]
    (stmt,) = writes
    assert ast.unparse(stmt.value.func) == "io.StringIO"
    return json.loads(ast.literal_eval(stmt.value.args[0]))


def test_colab_failure_then_l4_quoted_literal(tmp_path):
    cmds = Commands()
    adapter = ColabAdapter(root=tmp_path, runner=cmds, high_mem=True, timeout=1)
    offer = next(o for o in adapter.offers(HardwareNeeds()) if o.hardware == "L4")
    assert offer.account_balance == 1234.5 and offer.ram_gb == 53 and offer.rate_per_hour == 4.82
    payload = "a ' \"\nML_ORCH_AGENT\n$(echo not-a-command) ; echo * & %PATH% \\"
    spec = replace(assignment(offer), task=TaskSpec(("trainer", payload)))
    now = time.time()
    with pytest.raises(ValueError):
        adapter.ensure("d1; echo bad", spec, now + 5, now + 30)
    cmds.reject = "L4"
    with pytest.raises(CapacityUnavailable, match="503"):
        adapter.ensure("d1", spec, now + 5, now + 30)
    assert not adapter.sessions() and not cmds.calls_for("ssh")
    assert adapter.release("d1").clean
    cmds.reject = ""
    try:
        adapter.ensure("d2", replace(spec, fence="d2:1:t2"), now + 5, now + 30)
        assert cmds.tunnel.wait(3)
        create = [c for c in cmds.calls if c[0][:2] == ["colab", "new"]]
        assert len(create) == 2 and all(0 < c[2] <= 30 and "--high-mem" not in c[0] for c in create)
        assert all(payload not in str(argv) and spec.token not in str(argv) for argv, _, _ in cmds.calls)
        script = cmds.calls_for("ssh")[0][1]
        assert assignment_from_stdin(script)["task"]["command"] == ["trainer", payload]
    finally:
        assert adapter.release("d2").clean
        cmds.done.set()
    assert cmds.sessions == {"other"}


def test_ssh_competing_slots_and_reacquire(tmp_path):
    cmds = Commands()
    adapter = SSHAdapter("user@host", (1, 3), "L4", 64, 100, root=tmp_path, runner=cmds)
    spec = replace(
        assignment(adapter.offer), task=TaskSpec(("train",), env={"CUDA_VISIBLE_DEVICES": "all"})
    )
    now = time.time()
    gate = threading.Barrier(8, timeout=5)

    def enter(did):
        gate.wait()
        try:
            adapter.ensure(did, replace(spec, fence=f"{did}:1:t"), now + 30, now + 60)
            return did
        except CapacityUnavailable:
            assert adapter.release(did).clean
            return None

    try:
        with ThreadPoolExecutor(8) as pool:
            owners = list(filter(None, pool.map(enter, [f"s{i}" for i in range(8)])))
        (did,) = owners
        assert cmds.tunnel.wait(3)
        ((argv, source, _),) = cmds.calls_for("ssh")
        assert argv[argv.index("-R") + 1] == "127.0.0.1:0:127.0.0.1:8765"
        assert "ExitOnForwardFailure=yes" in argv and argv[argv.index("--") + 1] == "user@host"
        assert assignment_from_stdin(source)["task"]["env"]["CUDA_VISIBLE_DEVICES"] == "1,3"
        assert adapter.release(did).clean and adapter.release(did).clean
        assert not (tmp_path / "owner").exists()
        cleanup = cmds.calls_for("ssh")[-1][1]
        assert "killpg" in cleanup and "rmtree" in cleanup and "shutdown" not in cleanup
        assert did in cleanup and spec.token not in cleanup
        with pytest.raises(CapacityUnavailable):
            adapter.ensure(did, replace(spec, fence=f"{did}:1:t"), now + 30, now + 60)
        adapter.ensure("d1", spec, now + 30, now + 60)
        assert adapter.release("d1").clean
    finally:
        cmds.done.set()


def test_slurm_single_generation_job_fence_and_reap(tmp_path, monkeypatch):
    cmds = Commands()
    adapter = SlurmAdapter("A100", 64, 200, root=tmp_path, runner=cmds)
    spec = assignment(adapter.offer)
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)

    def ensure(s):
        return adapter.ensure("d1", s, now + 40, now + 3700.9)

    first = ensure(spec)
    assert first == ensure(spec) and first.backend_ref == "901" and not first.offer.reusable
    assert adapter.inspect("d1")[0].state == "queued"
    cmds.jobs["901"] = ("orch-d1", "RUNNING")
    assert adapter.inspect("d1")[0].state == "running"
    with pytest.raises(CapacityUnavailable):
        ensure(replace(spec, fence="d1:2:t2"))
    ((argv, script, _),) = cmds.calls_for("sbatch")
    assert "--time=61:40" in argv and "--no-requeue" in argv and "--export=NONE" in argv
    assert spec.token not in str(argv) and script.count("d1:1:t1") == 1
    cmds.jobs["999"] = ("orch-unrelated", "RUNNING")
    cmds.linger = True
    assert not adapter.release("d1", "901").clean
    cmds.linger = False
    assert adapter.release("d1", "901").clean
    assert [c[0] for c in cmds.calls_for("scancel")] == [["scancel", "--clusters=cluster", "901"]] * 2
    assert set(cmds.jobs) == {"999"}


@pytest.mark.parametrize("resume", [False, True], ids=["retry", "resume"])
def test_workflow_cycle_rejection_then_hotfix_only_failed_node(tmp_path, resume):
    code = tmp_path / "src"
    code.mkdir()
    bad = code / "initial.py"
    bad.write_text(CKPT + ";raise SystemExit(9)")
    fixed = code / "fix.py"
    fixed.write_text((LOAD + ";" if resume else "") + "print('patched')")
    launcher = "import os,runpy,pathlib;runpy.run_path(str(next(pathlib.Path(os.environ['ML_CODE_DIR']).iterdir())))"
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g", readonly_roots=(str(code),)))
        wf = WorkflowEngine(m)
        graph = {"a": job(), "b": job(launcher, deps=["a"], code=str(bad))}
        with pytest.raises(CycleError):
            wf.create("bad", "g", graph | {"a": job(deps=["b"])})
        wf.create("w", "g", graph)
        with pytest.raises(CycleError):
            wf.patch("w", "a", {"deps": ["b"]})
        before = wf.watch("w", interval=0.05)
        assert before["status"] == "failed"
        original = before["nodes"]["b"]["run"]
        assert m.status(original)["checkpoint"] and m.status(original)["exit_code"] == 9
        with pytest.raises(OrchError):
            wf.patch("w", "a", {}, retry=True)
        wf.patch("w", "b", {"code": str(fixed)}, resume=resume, retry=not resume)
        after = wf.tick("w", wait=True)
        assert after["status"] == "succeeded" and before["nodes"]["a"] == after["nodes"]["a"]
        child = after["nodes"]["b"]["run"]
        assert m.db.one(TASK, child)["parent_run_id"] == original and "patched" in m.logs(child)["tail"]
        assert len(m.db.rows("SELECT * FROM task_leases")) == 3
        integrity(m)


def test_remote_missing_output_preserves_later_files_and_clean_agent_exit(tmp_path):
    from ml_orch_v2.adapters.compute_local import AGENT

    slot = tmp_path / "remote"
    slot.mkdir()
    agents = []

    def run_ssh(argv, *, input, timeout):
        if "-R" not in argv:
            return subprocess.CompletedProcess(argv, 0, "", "")
        # Run the standalone supervisor with the real tunnel assignment and loopback proxy.
        proc = subprocess.run(
            [PY, "-I", AGENT],
            check=False,
            cwd=slot,
            input=json.dumps(assignment_from_stdin(input)),
            capture_output=True,
            text=True,
            timeout=10,
        )
        agents.append(proc)
        return proc

    backend = SSHAdapter("host", (0,), "cpu", 16, 100, root=tmp_path / "slots", runner=run_ssh)
    script = """import os
from pathlib import Path
out = Path(os.environ['ML_OUTPUT_DIR'])
(out/'directory').mkdir()
(out/'answer').write_bytes(b'42')
"""
    spec = TaskSpec.parse(job(script, required_outputs=["missing", "directory", "answer"]))
    with closing(LocalMaster(tmp_path, {"ssh": backend}, poll_interval_s=0.1)) as master:
        master.create_grant(Grant("g", ("ssh",)))
        result = master.wait(master.submit("g", spec)["run"])
        assert (result["task_result"], result["reason"]) == ("failed", "MISSING_OUTPUT")
        assert agents[0].returncode == 0, agents[0].stderr
        assert json.loads(master.fetch(result["run"], result["receipt"]))["exit_code"] == 0
        assert set(result["outputs"]) == {"answer"}
        assert master.fetch(result["run"], result["outputs"]["answer"]) == b"42"


@pytest.mark.parametrize("failures", [5, 100])
def test_output_transient_retry_limit_and_continuation(tmp_path, failures):
    attempts = []

    class Unavailable(LocalFSStorage):
        def put(self, namespace, kind, seq, name, *args):
            if kind == "output" and name == "first":
                attempts.append(seq)
                if len(attempts) <= failures:
                    raise OSError("temporary storage outage")
            return super().put(namespace, kind, seq, name, *args)

    script = """import os
from pathlib import Path
for name in ('first','last'):
    (Path(os.environ['ML_OUTPUT_DIR'])/name).write_text(name)
"""
    with closing(LocalMaster(tmp_path, storage=Unavailable())) as master:
        master.create_grant(Grant("g"))
        spec = TaskSpec.parse(job(script, duration_s=60, required_outputs=["first", "last"]))
        result = master.wait(master.submit("g", spec)["run"])
        assert attempts == [1] * 6
        assert master.fetch(result["run"], result["outputs"]["last"]) == b"last"
        if failures == 5:
            assert result["task_result"] == "succeeded"
            assert master.fetch(result["run"], result["outputs"]["first"]) == b"first"
        else:
            assert result["reason"] == "MISSING_OUTPUT"


def test_release_guard_uses_only_receipt_grace(tmp_path):
    slot = tmp_path / "generation"
    slot.mkdir()
    (tmp_path / "release").touch()
    script = """import sys,time
from pathlib import Path
from ml_orch_v2.agent.node_agent import Agent
Agent({'task':{'receipt_grace_s':0.15},'stop_by':time.time()+600},Path(sys.argv[1])).guard()
"""
    proc = subprocess.run([PY, "-c", script, str(slot)], check=False, timeout=4)
    assert proc.returncode == 1 and (slot / "lost").is_file()
    assert (slot / "sandbox/control/STOP").is_file()


def test_cli_attribute_error_is_json(tmp_path):
    (tmp_path / "targets.toml").write_text(
        '[ssh]\nhost=123\ngpus=[0]\nhardware="cpu"\nram_gb=8\ndisk_gb=20\n'
    )
    proc = subprocess.run(
        ["ml-orch-v2", "--root", str(tmp_path), "--json", "events"],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert proc.returncode == 1 and "Traceback" not in proc.stderr
    result = json.loads(proc.stdout)
    assert not result["ok"] and result["error"]["code"]
