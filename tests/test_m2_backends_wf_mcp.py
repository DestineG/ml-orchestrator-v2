"""Offline contracts. No backend executable, account, SSH host or scheduler is needed."""

import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from graphlib import CycleError

import pytest

from ml_orch_v2.adapters.compute_colab import SHAPES, ColabAdapter
from ml_orch_v2.adapters.compute_local import LocalProcessCompute
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.compute_slurm import SlurmAdapter
from ml_orch_v2.adapters.compute_ssh import SSHAdapter
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter
from ml_orch_v2.adapters.storage_local import LocalFSStorage
from ml_orch_v2.master import TASK, LocalMaster
from ml_orch_v2.mcp import handle
from ml_orch_v2.protocols import TreeCache
from ml_orch_v2.types import (
    Budget,
    CapacityUnavailable,
    EnsureSpec,
    Grant,
    HardwareNeeds,
    ObjectMeta,
    OrchError,
    PendingVerify,
    ReadOnlyViolationError,
    TaskSpec,
)
from ml_orch_v2.workflow import WorkflowEngine


class Commands:
    def __init__(self):
        self.calls = []
        self.sessions = {"other"}
        self.jobs = {}
        self.tunnel = threading.Event()
        self.done = threading.Event()
        self.reject = ""
        self.uncertain = False
        self.linger = False

    def __call__(self, argv, *, input=None, timeout):
        self.calls.append((argv, input, timeout))
        out = ""
        if argv[:2] == ["colab", "usage"]:
            out = "Update available: 503.0\nUsage rate: 3.4 CU/hr\nBalance: 1,234.5 CU"
        elif argv[:2] == ["colab", "sessions"]:
            out = "New version available orch-phantom\n" + "\n".join(
                f"[{s}] endpoint" for s in self.sessions
            )
        elif argv[:2] == ["colab", "new"]:
            if self.uncertain:
                raise TimeoutError()
            if self.reject and self.reject in argv:
                return subprocess.CompletedProcess(argv, 1, "", "503 capacity unavailable")
            self.sessions.add(argv[3])
        elif argv[:2] == ["colab", "stop"]:
            if not self.linger:
                self.sessions.discard(argv[3])
            self.done.set()
        elif argv[0] == "ssh":
            if "-R" in argv:
                self.tunnel.set()
                self.done.wait(10)
            else:
                self.done.set()
        elif argv[0] == "sbatch":
            name = next(x.split("=")[1] for x in argv if x.startswith("--job-name="))
            self.jobs["901"] = (name, "PENDING")
            out = "901;cluster\n"
        elif argv[0] == "squeue":
            out = "\n".join(f"{jid}|{name}|{phase}" for jid, (name, phase) in self.jobs.items())
        elif argv[0] == "scancel":
            if not self.linger:
                del self.jobs[argv[-1]]
        else:
            raise AssertionError(argv)
        return subprocess.CompletedProcess(argv, 0, out, "")

    def calls_for(self, cmd):
        return [c for c in self.calls if c[0][0] == cmd]


def assignment(offer):
    cmd = (sys.executable, "-c", "import time;time.sleep(10)")
    return EnsureSpec(offer, TaskSpec(cmd), "d1:1:t1", "private-token", "http://127.0.0.1:8765")


@pytest.mark.parametrize("kind", ["local", "mock", "ssh", "colab", "slurm"])
def test_compute_contract(tmp_path, kind, monkeypatch):
    commands = Commands()
    adapter = {
        "local": lambda: LocalProcessCompute(tmp_path),
        "mock": lambda: MockCloudCompute(tmp_path, {"H100": "running"}),
        "ssh": lambda: SSHAdapter("user@host", (0, 2), "L4", 32, 100, root=tmp_path, runner=commands),
        "colab": lambda: ColabAdapter(root=tmp_path, runner=commands),
        "slurm": lambda: SlurmAdapter("A100", 64, 200, root=tmp_path, runner=commands),
    }[kind]()
    offer = adapter.offers(HardwareNeeds())[0]
    assert offer.provider_id == kind
    spec = assignment(offer)
    now = time.time()
    if kind == "slurm":
        monkeypatch.setattr(time, "time", lambda: now + 0.25)
    try:
        first = adapter.ensure("d1", spec, now + 30, now + 600)
        assert adapter.ensure("d1", spec, now + 30, now + 600) == first
        rows = adapter.inspect()
        assert len(rows) == 1 and rows == adapter.inspect("d1")
        assert rows[0].backend_ref == first.backend_ref and rows[0].device_lease_id == "d1"
        if kind in {"ssh", "colab"}:
            assert commands.tunnel.wait(2)
            [(argv, script, _)] = commands.calls_for("ssh")
            assert "127.0.0.1:0:127.0.0.1:8765" in argv
            assert "private-token" not in str(argv) and "private-token" in script
            compile(script, "remote", "exec")
            if kind == "ssh":
                assert "CUDA_VISIBLE_DEVICES" in script and "0,2" in script
                with pytest.raises(CapacityUnavailable):
                    adapter.ensure("d2", replace(spec, fence="d2:1:t2"), now + 30, now + 600)
                assert adapter.release("d2").clean and not commands.done.is_set()
        if kind == "slurm":
            [(argv, script, _)] = commands.calls_for("sbatch")
            assert first.backend_ref == "901" and not offer.reusable and "--time=9:59" in argv
            assert "d1:1:t1" in script and "private-token" not in str(argv)
            compile(script.split("\n", 2)[2].rsplit("ML_ORCH_AGENT", 1)[0], "job", "exec")
            with pytest.raises(CapacityUnavailable):
                adapter.ensure("d1", spec, now + 30, now + 600, reuse_device="d1")
    finally:
        assert adapter.release("d1").clean
        commands.done.set()
    assert adapter.release("d1").clean and not adapter.inspect()
    if kind == "ssh":
        cleanup = commands.calls_for("ssh")[-1][1]
        assert "killpg" in cleanup and "rmtree" in cleanup and "shutdown" not in cleanup
        compile(cleanup, "cleanup", "exec")
    elif kind == "slurm":
        assert commands.calls_for("scancel")[0][0] == ["scancel", "--clusters=cluster", "901"]
    assert commands.sessions == {"other"}


@pytest.mark.parametrize("model", ["L4", "v5e1", "v6e1"])
def test_colab_fixed_shapes_banner_and_timeout(tmp_path, model):
    commands = Commands()
    adapter = ColabAdapter(root=tmp_path, runner=commands, high_mem=True, timeout=10)
    offer = next(o for o in adapter.offers(HardwareNeeds()) if o.hardware == model)
    assert (offer.ram_gb, offer.disk_gb, offer.rate_per_hour) == SHAPES[model]
    assert offer.account_balance == 1234.5 and adapter.sessions() == set()
    adapter.ensure("d1", assignment(offer), time.time() + 30, time.time() + 600)
    cmd, _, timeout = commands.calls[2]
    assert timeout >= 240 and "--high-mem" not in cmd
    assert ("--gpu" if model == "L4" else "--tpu") in cmd
    commands.linger = True
    assert not adapter.release("d1").clean
    commands.linger = False
    assert adapter.release("d1").clean


def test_colab_503_fallback_and_late_release(tmp_path):
    commands = Commands()
    commands.reject = "A100"
    adapter = ColabAdapter(root=tmp_path / "slots", runner=commands)
    with closing(LocalMaster(tmp_path, {"colab": adapter})) as m:
        m.create_grant(Grant("g", ("colab",), budgets={"CU": Budget(10)}))
        run = m.submit("g", TaskSpec(("python", "test.py"), needs=HardwareNeeds(("A100", "L4"))))
        assert run["phase"] == "running" and m.leases()[0]["rate_per_hour"] == SHAPES["L4"][2]
        assert m.leases()[0]["balance_before"] == 1234.5
        assert m.stop(run["run"])
    commands.uncertain = True
    with pytest.raises(PendingVerify):
        adapter.ensure(
            "d1", assignment(adapter.offers(HardwareNeeds())[0]), time.time() + 30, time.time() + 600
        )
    assert not adapter.release("d1").clean
    commands.sessions.add("orch-d1")
    adapter.inspect("d1")
    assert adapter.release("d1").clean and commands.sessions == {"other"}


def test_slurm_queue_skips_heartbeat_and_verifies_cancel(tmp_path):
    commands = Commands()
    backend = SlurmAdapter("A100", 64, 100, root=tmp_path / "jobs", runner=commands, partition="gpu")
    with closing(LocalMaster(tmp_path, {"slurm": backend})) as m:
        m.create_grant(Grant("g", ("slurm",)))
        task = m.submit("g", TaskSpec(("train",)))
        m.reconcile(time.time() + 300)
        assert m.status(task["run"])["phase"] == "queued"
        commands.jobs["901"] = ("orch-" + task["device_lease"], "RUNNING")
        m.reconcile(time.time() + 310)
        assert m.status(task["run"])["phase"] == "running"
        commands.linger = True
        assert not m.stop(task["run"])
        commands.linger = False
        m.reconcile()
        assert m.status(task["run"])["device_released"]


class Drive:
    def __init__(self):
        self.objects = {}
        self.listings = []
        self.fail = False

    def read(self, key):
        if key not in self.objects:
            raise FileNotFoundError(key)
        yield self.objects[key]

    def write(self, key, blocks, ack, cancel=None):
        buf = bytearray()
        for block in blocks:
            buf.extend(block)
            if ack:
                ack(len(buf))
        if self.fail and key.endswith("latest.json"):
            raise OSError("interrupt")
        self.objects[key] = bytes(buf)

    def move(self, src, dst):
        self.objects[dst] = self.objects.pop(src)

    def delete(self, key):
        self.objects.pop(key, None)

    def tree(self, root):
        self.listings.append(root)
        return [ObjectMeta(k, len(v)) for k, v in self.objects.items() if k.startswith(root + "/")]


@pytest.mark.parametrize("remote", [False, True])
def test_storage_contract(tmp_path, remote):
    store = GDriveAdapter(Drive()) if remote else LocalFSStorage()
    ns = "gdrive://test/runs/a" if remote else str(tmp_path)
    ack = []
    refs = [store.put(ns, "checkpoint", n, "ckpt", [b"a", b"bc"], 3, ack.append) for n in (1, 4, 2)]
    assert ack == [1, 3] * 3
    assert b"".join(store.get(refs[1].uri)) == b"abc"
    with pytest.raises(ValueError):
        store.put(ns, "checkpoint", 4, "ckpt", [b"evil"])
    with pytest.raises(ValueError):
        store.put(ns, "checkpoint", 5, "ckpt", [b"truncated"], 30)
    assert json.loads(b"".join(store.get(ns + "/latest.json")))["seq"] == 4
    page = store.list(ns, limit=2)
    assert len(page.objects) == 2 and len(store.list(ns, cursor=page.cursor).objects) == 1
    assert store.prune(ns, frozenset({refs[0].uri})) == 1
    assert len(store.list(ns).objects) == 2


def test_drive_pointer_interruption_cache_and_readonly():
    transport = Drive()
    s = GDriveAdapter(transport, ["gdrive://test/data"])
    ns = "gdrive://test/runs/task"
    s.put(ns, "checkpoint", 1, "model", [b"ok"])
    transport.fail = True
    with pytest.raises(OSError):
        s.put(ns, "checkpoint", 2, "model", [b"new"])
    assert s.latest(ns)["seq"] == 1
    assert not any(".part-" in uri for uri in transport.objects)
    transport.fail = False
    s.put(ns, "checkpoint", 2, "model", [b"new"])
    assert s.latest(ns)["seq"] == 2
    cache = TreeCache(s)
    assert cache.list_tree(ns + "/") == cache.list_tree(ns) and len(transport.listings) == 1
    with pytest.raises(ReadOnlyViolationError):
        s.prune("gdrive://test/runs/../data", frozenset())
    with pytest.raises(ReadOnlyViolationError):
        s.put("gdrive://test/data", "output", 1, "x", [b"x"])


def job(code, **kw):
    return {"command": [sys.executable, "-c", code], "duration_s": 10, **kw}


@pytest.fixture
def engine(tmp_path):
    with closing(LocalMaster(tmp_path)) as master:
        master.create_grant(Grant("g"))
        yield WorkflowEngine(master)
        for d in master.leases():
            master.release(d["device_lease_id"])


def test_workflow_dispatch_patch_and_resume(engine):
    a = job(
        "import pathlib,os;(pathlib.Path(os.environ['ML_OUTPUT_DIR'])/'data').write_text('value')",
        required_outputs=["data"],
    )
    b = job("raise SystemExit(99)", deps=["a"], inputs=["@a/data"])
    engine.create("w", "g", {"a": a, "b": b})
    first = engine.tick("w")
    assert first["nodes"]["b"]["status"] == "pending"
    with pytest.raises(OrchError):
        engine.patch("w", "a", {"duration_s": 99})
    engine.patch(
        "w",
        "b",
        job("""
import pathlib,os
assert (pathlib.Path(os.environ['ML_INPUT_DIR'])/'data').read_text()=='value'
(pathlib.Path(os.environ['ML_CKPT_DIR'])/'ready/1').write_bytes(b'good')
raise SystemExit(2)
"""),
    )
    failed = engine.watch("w", interval=0.05)
    assert failed["status"] == "failed"
    run = failed["nodes"]["b"]["run"]
    task = engine.db.one(TASK, run)
    assert json.loads(task["spec_json"])["inputs"] == [failed["nodes"]["a"]["outputs"]["data"]]
    assert task["latest_ckpt_ref"]
    engine.patch(
        "w",
        "b",
        job(
            "import os,pathlib;assert (pathlib.Path(os.environ['ML_RESUME_DIR'])/'1').read_bytes()==b'good'"
        ),
        resume=True,
    )
    result = engine.watch("w", interval=0.05)
    assert result["status"] == "succeeded"
    assert result["nodes"]["a"]["run"] == first["nodes"]["a"]["run"]
    assert engine.db.one(TASK, result["nodes"]["b"]["run"])["parent_run_id"] == run
    assert len(engine.db.rows("SELECT * FROM task_leases")) == 3


def test_graph_validation_patch_and_retry(engine):
    with pytest.raises(CycleError):
        engine.create("cycle", "g", {"x": job("pass", deps=["x"])})
    with pytest.raises(OrchError):
        engine.create("bad", "g", {"x": job("pass", inputs=["@other/key"])})
    engine.create("w", "g", {"x": job("raise SystemExit(2)"), "y": job("pass")})
    engine.patch("w", "y", {"deps": ["x"]})
    with pytest.raises(CycleError):
        engine.patch("w", "x", {"deps": ["y"]})
    assert engine.tick("w", wait=True)["status"] == "failed"
    engine.patch("w", "x", {"command": [sys.executable, "-c", "pass"]}, retry=True)
    assert engine.watch("w", interval=0.05)["status"] == "succeeded"


def test_tree_single_pass_each_operation_and_drive_agent(tmp_path):
    transport = Drive()
    transport.objects["gdrive://test/data/train.txt"] = b"input"
    store = GDriveAdapter(transport)
    with closing(LocalMaster(tmp_path, storage=store)) as m:
        m.create_grant(
            Grant(
                "g", readonly_roots=("gdrive://test/data",), managed_output_prefix="gdrive://test/runs"
            )
        )
        e = WorkflowEngine(m)
        spec = job(
            "import os,pathlib; print((pathlib.Path(os.environ['ML_INPUT_DIR'])/'train.txt').read_text())",
            input_roots=["gdrive://test/data"],
        )
        nodes = {"a": spec, "b": spec}
        e.plan("g", nodes)
        e.create("w", "g", nodes)
        assert transport.listings == ["gdrive://test/data"] * 2
        wf = e.watch("w", interval=0.05)
        assert wf["status"] == "succeeded"
        assert m.logs(wf["nodes"]["a"]["run"])["tail"].strip() == "input"
        assert len(transport.listings) == 2


def test_reconnect_backoff_and_permanent_error(engine, monkeypatch):
    outcomes = iter(
        [
            OSError(10061, "refused"),
            ConnectionResetError(),
            TimeoutError(),
            {"status": "active"},
            ConnectionRefusedError(),
            {"status": "succeeded"},
            PermissionError(),
        ]
    )

    def tick(_):
        item = next(outcomes)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(engine, "tick", tick)
    sleeps = []
    assert engine.watch("w", interval=0.25, sleep=sleeps.append)["status"] == "succeeded"
    assert sleeps == [1, 2, 4, 0.25, 1]
    with pytest.raises(PermissionError):
        engine.watch("w", sleep=sleeps.append)


def test_cli_workflow(tmp_path):
    def cli(*args):
        p = subprocess.run(
            ["ml-orch-v2", "--json", "--root", str(tmp_path), *args],
            capture_output=True,
            timeout=20,
            check=True,
        )
        return json.loads(p.stdout)["data"]

    cli("grant", "create", "g")
    spec = json.dumps({"one": job("pass")})
    assert cli("wf", "plan", "g", spec)["one"]["inputs"] == []
    cli("wf", "create", "w", "g", spec)
    cli("wf", "patch", "w", "one", '{"duration_s":5}')
    assert cli("wf", "tick", "w")["status"] == "succeeded"
    assert cli("wf", "show", "w") == cli("wf", "watch", "w")


def test_mcp_stdio(tmp_path):
    def msg(i, method, **params):
        return json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params})

    messages = [
        msg(1, "initialize", protocolVersion="2025-06-18"),
        '{"jsonrpc":"2.0","method":"notifications/initialized"}',
        msg(2, "tools/list"),
        msg(3, "tools/call", name="grant_create", arguments={"grant_id": "g"}),
        msg(
            4,
            "tools/call",
            name="wf_create",
            arguments={"workflow_id": "w", "grant_id": "g", "spec": {"one": job("pass")}},
        ),
        msg(5, "tools/call", name="wf_watch", arguments={"workflow_id": "w", "interval": 0.1}),
        msg(6, "tools/call", name="run_status", arguments={"run": "missing"}),
        msg(7, "tools/call", name="unknown"),
        msg(8, "not-a-method"),
        "{",
    ]
    proc = subprocess.run(
        ["ml-orch-v2-mcp", "--root", str(tmp_path)],
        input="\n".join(messages) + "\n",
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    responses = list(map(json.loads, proc.stdout.splitlines()))
    assert [r["id"] for r in responses] == [1, 2, 3, 4, 5, 6, 7, 8, None]
    assert responses[0]["result"]["protocolVersion"] == "2025-06-18"
    assert {"run_submit", "wf_patch", "grant_create"} <= {
        t["name"] for t in responses[1]["result"]["tools"]
    }
    assert responses[4]["result"]["structuredContent"]["data"]["status"] == "succeeded"
    assert responses[5]["result"]["isError"]
    assert [r["error"]["code"] for r in responses[-3:]] == [-32602, -32601, -32700]


def test_mcp_rejects_bad_arguments(engine):
    req = {
        "jsonrpc": "2.0",
        "id": 0,
        "method": "tools/call",
        "params": {"name": "run_submit", "arguments": {"grant_id": "g", "spec": "not JSON"}},
    }
    assert "result" in handle(engine.master, {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert handle(engine.master, req)["error"]["code"] == -32602
    assert not engine.master.leases()


def test_registry_and_slurm_callback_route(tmp_path):
    (tmp_path / "targets.toml").write_text("""
[colab]
timeout=180
[ssh]
host="lab"
hardware="A100"
gpus=[1,3]
ram_gb=80
disk_gb=200
[slurm]
hardware="A100"
ram_gb=80
disk_gb=200
submit_host="login"
[gdrive]
readonly_roots=["gdrive://test/inputs"]
""")
    with closing(LocalMaster(tmp_path)) as m:
        assert set(m.compute) == {"local", "mock", "ssh", "slurm", "colab"}
        assert isinstance(m.storage, GDriveAdapter)
        adapter = m.compute["slurm"]
        commands = Commands()
        adapter.runner = commands
        adapter.ensure("d1", assignment(adapter.offer), time.time() + 30, time.time() + 600)
        script = commands.calls_for("sbatch")[0][1]
        assert "ssh -NT" in script and "127.0.0.1:$ML_FORWARD_PORT:127.0.0.1:8765" in script
        assert 'kill "$SSH_PID"' in script and "-- login" in script
        assert adapter.release("d1").clean


def test_late_slurm_submission_is_cancelled_by_lease_name(tmp_path):
    commands = Commands()

    def timeout(argv, **kwargs):
        if argv[0] == "sbatch":
            raise TimeoutError()
        return commands(argv, **kwargs)

    s = SlurmAdapter("A100", 64, 100, runner=timeout, root=tmp_path)
    with pytest.raises(PendingVerify):
        s.ensure("d1", assignment(s.offer), time.time() + 5, time.time() + 60)
    assert not s.release("d1").clean
    commands.jobs = {"777": ("orch-d1", "PENDING"), "778": ("orch-d10", "RUNNING")}
    assert s.release("d1").clean
    assert set(commands.jobs) == {"778"}


def test_cross_master_workflow_dispatch_is_idempotent(engine, monkeypatch):
    engine.create("concurrent", "g", {"one": job("import time;time.sleep(.3)")})
    barrier = threading.Barrier(2)
    with closing(LocalMaster(engine.master.root)) as peer:
        other = WorkflowEngine(peer)
        for master in (engine.master, peer):
            submit = master.submit

            def simultaneous(*args, dispatch=submit, **kwargs):
                barrier.wait(3)
                return dispatch(*args, **kwargs)

            monkeypatch.setattr(master, "submit", simultaneous)
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda e: e.tick("concurrent"), [engine, other]))
        assert len({r["nodes"]["one"]["run"] for r in results}) == 1
        assert engine.watch("concurrent", interval=0.05)["status"] == "succeeded"
        assert len(engine.db.rows("SELECT * FROM task_leases")) == 1


def test_retry_limit_is_per_failed_node(engine):
    engine.master.create_grant(Grant("limited", max_retries_per_run=1))
    engine.create("fails", "limited", {"one": job("raise SystemExit(2)")})
    assert engine.watch("fails", interval=0.05)["status"] == "failed"
    with pytest.raises(OrchError, match="checkpoint"):
        engine.patch("fails", "one", {}, resume=True)
    engine.patch("fails", "one", {}, retry=True)
    assert engine.watch("fails", interval=0.05)["status"] == "failed"
    with pytest.raises(OrchError, match="retry limit"):
        engine.patch("fails", "one", {}, retry=True)


def test_colab_update_banner_is_not_a_503(tmp_path):
    commands = Commands()

    def runner(argv, **kwargs):
        if argv[:2] == ["colab", "new"]:
            return subprocess.CompletedProcess(argv, 1, "Update available: 503.0", "Connection reset")
        return commands(argv, **kwargs)

    adapter = ColabAdapter(root=tmp_path, runner=runner)
    with pytest.raises(PendingVerify):
        adapter.ensure(
            "d1", assignment(adapter.offers(HardwareNeeds())[0]), time.time() + 30, time.time() + 600
        )
    assert not adapter.release("d1").clean
