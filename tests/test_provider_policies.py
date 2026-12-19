"""Offline policy tests for named targets, provider evidence and agent deadlines."""

import hashlib
import json
import os
import shlex
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_astra_regressions import CapturingCloud, cloud
from test_e2e_chaos_stress import job, request
from test_m2_backends_wf_mcp import Commands, Drive, assignment

from ml_orch_v2.adapters.compute_colab import FIXED, SHAPES, ColabAdapter
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.registry import targets
from ml_orch_v2.adapters.remote import RemoteConfig, run_forward
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter
from ml_orch_v2.agent import node_agent
from ml_orch_v2.db import Database
from ml_orch_v2.master import DEV, TASK, LocalMaster
from ml_orch_v2.types import (
    Budget,
    Grant,
    HardwareNeeds,
    IdempotencyConflict,
    Offer,
    OrchError,
    TaskSpec,
)
from ml_orch_v2.workflow import WorkflowEngine


def test_colab_requires_continuous_absence(tmp_path):
    commands = Commands()
    adapter = ColabAdapter(root=tmp_path, runner=commands, absence_grace_s=60)
    (slot := tmp_path / "d1/1").mkdir(parents=True)
    (slot / "active").write_text("orch-d1")
    absent = slot / "absent"
    assert adapter.inspect()[0].state == "running"
    os.utime(absent, (time.time() - 61,) * 2)
    commands.sessions.add("orch-d1")
    assert adapter.inspect()[0].state == "running" and not absent.exists()
    commands.sessions.remove("orch-d1")
    assert adapter.inspect()[0].state == "running"
    os.utime(absent, (time.time() - 31,) * 2)
    assert adapter.inspect()[0].state == "running"
    os.utime(absent, (time.time() - 61,) * 2)
    assert adapter.inspect()[0].state == "lost"


@pytest.mark.parametrize(
    "after,clean",
    [
        ("", True),
        ("\nNo active sessions.\n", True),
        ("[orch-d1] endpoint", False),
        ("[?] endpoint", False),
        ("login required", False),
        ("[ERROR] cannot reach server", False),
    ],
)
def test_failed_stop_needs_independent_evidence(tmp_path, after, clean):
    sessions = iter(["[orch-d1] endpoint", after])

    def runner(argv, **kw):
        text = next(sessions) if argv[1] == "sessions" else ""
        return subprocess.CompletedProcess(argv, int(argv[1] == "stop"), text, "")

    adapter = ColabAdapter(root=tmp_path, runner=runner)
    assert adapter.release("d1").clean is clean
    assert (tmp_path / "d1/released").exists() is clean


def test_503_anonymous_endpoint_blocks_paid_fallback(tmp_path):
    cmd = Commands()
    cmd.reject = "H100"
    cmd.sessions.add("?")
    adapter = ColabAdapter(root=tmp_path / "slots", runner=cmd)
    with closing(LocalMaster(tmp_path, {"colab": adapter})) as m:
        m.create_grant(Grant("g", ("colab",), budgets={"CU": Budget(50)}))
        t = m.submit("g", TaskSpec(("train",), needs=HardwareNeeds(("H100", "L4"))))
        assert t["reason"] == "CAPACITY_UNAVAILABLE" and not t["device_released"]
        assert m.leases()[0]["release_requested"]
        assert len([c for c, _, _ in cmd.calls if c[:2] == ["colab", "new"]]) == 1
        cmd.sessions.remove("?")
        m.reconcile()
        assert not m.leases()


def test_colab_catalog_and_empty_override(tmp_path):
    assert SHAPES == {
        "H100": (167.1, 235, 11.8),
        "G4": (48, 235, 3.6),
        "A100": (83.5, 170, 11.77),
        "L4": (53, 170, 4.82),
        "T4": (12.7, 170, 1.07),
        "CPU": (12.7, 107, 0.08),
        "v5e1": (47.1, 170, 2.92),
        "v6e1": (173, 170, 4.08),
    }
    assert FIXED == {"h100", "g4", "l4", "cpu", "v5e1", "v6e1"}
    assert (
        ColabAdapter(root=tmp_path, runner=Commands(), shapes={}, high_mem=True).offers(HardwareNeeds())
        == []
    )


@pytest.mark.parametrize("model", ["CPU", "G4", "H100", "T4"])
def test_colab_command_and_fixed_ram(tmp_path, model):
    commands = Commands()
    prefix = ("custom colab", "--profile", "account a")

    def runner(argv, **kwargs):
        if argv[0] == "ssh":
            return commands(argv, **kwargs)
        assert tuple(argv[:3]) == prefix
        return commands(["colab", *argv[3:]], **kwargs)

    adapter = ColabAdapter(
        root=tmp_path,
        runner=runner,
        command=prefix,
        control_timeout_s=9,
        high_mem=True,
        fixed_ram=("T4",) if model == "T4" else None,
        remote_root="~/jobs",
        python="/app/python3",
    )
    offer = next(o for o in adapter.offers(HardwareNeeds()) if o.hardware == model)
    assert offer.rate_per_hour == SHAPES[model][2]
    try:
        adapter.ensure("d1", assignment(offer), time.time() + 30, time.time() + 600)
        assert commands.tunnel.wait(2)
        cmd, source, _ = commands.calls_for("ssh")[0]
        assert f"ProxyCommand={shlex.join(prefix)} ssh --proxy-mode --rm -s orch-d1" in cmd
        assert "/app/python3" in cmd and "~/jobs" in source
        new = next(c for c, _, _ in commands.calls if c[:2] == ["colab", "new"])
        assert "--high-mem" not in new
        assert new[4:] == ([] if model == "CPU" else ["--gpu", model])
    finally:
        assert adapter.release("d1").clean
    assert all(timeout == 9 for c, _, timeout in commands.calls if c[0] == "colab" and c[1] != "new")


def test_named_colab_inventory_and_sibling_identity(tmp_path):
    (tmp_path / "targets.toml").write_text(
        "[colab]\n[targets.lab]\ntype='colab'\n[master]\npoll_interval_s=7.5"
    )
    with closing(LocalMaster(tmp_path)) as m:
        a, b = Commands(), Commands()
        m.compute["lab"].runner = a
        m.compute["colab"].runner = b
        m.create_grant(Grant("g", ("lab",), budgets={"CU": Budget(10)}))
        local = m.poll_delay()
        try:
            tasks = [m.submit("g", TaskSpec(("train",), duration_s=60)) for _ in range(2)]
            assert local == 0.1 and m.poll_delay() == 7.5 and m.poll_delay(0.25) == 0.25
            for t in tasks:
                assert m.compute["lab"].is_active(t["device_lease"])
                assert not m.compute["colab"].is_active(t["device_lease"])
            a.calls.clear()
            for n in (1, 2):
                m.reconcile()
                for verb in ("sessions", "usage"):
                    assert sum(c[:2] == ["colab", verb] for c, _, _ in a.calls) == n
        finally:
            for d in m.leases():
                m.release(d["device_lease_id"])
    with closing(LocalMaster(tmp_path, poll_interval_s=2)) as override:
        assert override.poll_interval_s == 2


@pytest.mark.parametrize("kind", ["ssh", "slurm"])
def test_named_remote_target_and_billing(tmp_path, kind):
    config = {
        "type": kind,
        "hardware": "L4",
        "ram_gb": 64,
        "disk_gb": 100,
        "remote_root": "~/scratch space",
        "python": "/opt/my python",
        "billing_unit": "USD",
        "rate_per_hour": 2.5,
        "connect_timeout_s": 17,
        "forward_timeout_s": 14,
        "keepalive_interval_s": 11,
        "keepalive_count": 8,
        "control_timeout_s": 31,
    }
    if kind == "ssh":
        config.update(host="node", gpus=[1, 2], ssh_args=["-p", "2201"])
    else:
        config.update(submit_host="login", sbatch_args=["--account=lab"], gpu_count=2)
    backend = targets(tmp_path, {"targets": {"lab": config}})["lab"]
    cmd = Commands()
    backend.runner = cmd
    offer = backend.offers(HardwareNeeds())[0]
    assert (offer.provider_id, offer.billing_unit, offer.rate_per_hour) == ("lab", "USD", 2.5)
    try:
        backend.ensure("d1", assignment(offer), time.time() + 60, time.time() + 100)
        if kind == "ssh":
            assert cmd.tunnel.wait(2)
            args, source, _ = cmd.calls_for("ssh")[0]
            assert "-p" in args and "2201" in args and "127.0.0.1:0:127.0.0.1:8765" in args
            assert "Path.home()/'.ml-orch-v2'" in source
            command = " ".join(args)
        else:
            args, source, _ = cmd.calls_for("sbatch")[0]
            assert "--account=lab" in args and "--gres=gpu:L4:2" in args
            assert "time.monotonic()+14" in source
            command = source
        assert "~/scratch space" in source and "'/opt/my python'" in command
        for flag in ("ConnectTimeout=17", "ServerAliveInterval=11", "ServerAliveCountMax=8"):
            assert flag in command
    finally:
        assert backend.release("d1").clean
    if kind == "ssh":
        cleanup, script, timeout = cmd.calls_for("ssh")[-1]
        assert "~/scratch space" in script and "'/opt/my python'" in cleanup and "2201" in cleanup
        assert timeout == 31
    else:
        assert all(timeout == 31 for c, _, timeout in cmd.calls if c[0] in {"scancel", "squeue"})


@pytest.mark.parametrize("workflow", [False, True])
@pytest.mark.parametrize(
    "remote,interval,expected", [(False, None, 0.1), (True, None, 5.0), (True, 0.25, 0.25)]
)
def test_wait_and_tick_choose_interval(tmp_path, monkeypatch, workflow, remote, interval, expected):
    name = "lab" if remote else "mock"
    backend = MockCloudCompute(tmp_path / "slots", {"H100": "running"})
    backend.catalog = [replace(o, provider_id=name) for o in backend.catalog]
    delays = []
    with closing(LocalMaster(tmp_path, {name: backend})) as m:
        m.create_grant(Grant("g", (name,), budgets={"CU": Budget()}))

        def pause(delay):
            delays.append(delay)
            m.stop(m.db.one("SELECT run_id FROM task_leases")["run_id"])

        module = "workflow" if workflow else "master"
        monkeypatch.setattr(f"ml_orch_v2.{module}.time", SimpleNamespace(sleep=pause, time=time.time))
        if workflow:
            wf = WorkflowEngine(m)
            wf.create("w", "g", {"one": job()})
            wf.tick("w", wait=True, interval=interval)
        else:
            t = m.submit("g", TaskSpec(("train",)))
            m.wait(t["run"], interval=interval)
        assert delays == [expected]


def test_drive_transport_options_and_independent_publication(tmp_path):
    (tmp_path / "targets.toml").write_text(
        "[gdrive]\ncommand=['custom','rc']\nextra_args=['--config','profile']\nmetadata_timeout_s=42.0"
    )
    with closing(LocalMaster(tmp_path)) as m:
        t = m.storage.transport
        assert t.command == ["custom", "rc", "--config", "profile", "--drive-skip-shortcuts"]
        assert t.metadata_timeout_s == 42
    slow = "gdrive://test/slow"
    entered = threading.Event()
    resume = threading.Event()

    class Blocked(Drive):
        def move(self, src, dst):
            if dst == slow + "/latest.json":
                entered.set()
                assert resume.wait(5)
            super().move(src, dst)

    adapter = GDriveAdapter(Blocked())
    fast = next(p for i in range(100) if hash(p := f"gdrive://test/{i}") % 64 != hash(slow) % 64)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(adapter.put, slow, "checkpoint", 1, "a", [b"old"])
        try:
            assert entered.wait(2)
            pool.submit(adapter.put, fast, "checkpoint", 3, "b", [b"new"]).result(timeout=2)
            assert adapter.latest(fast)["seq"] == 3
        finally:
            resume.set()
        first.result()


@pytest.mark.parametrize(
    "config",
    [
        {"checkpoint_keep": 0},
        {"checkpoint_keep": 1.5},
        {"checkpoint_keep": True},
        {"heartbeat_interval_s": 0},
        {"input_stall_s": -1},
    ],
)
def test_bad_task_controls(config):
    with pytest.raises(OrchError):
        TaskSpec(("train",), **config)


@pytest.mark.parametrize("keep", [1, 2, 4])
def test_task_checkpoint_retention(tmp_path, keep):
    provider = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    with cloud(tmp_path, provider) as m:
        t = m.submit("g", TaskSpec(("train",), checkpoint_keep=keep))
        for n in (2, 3, 4, 5, 6, 1):
            assert (
                request(provider.assignment, f"out/checkpoint/{n}?seq={n}", str(n).encode(), "PUT")[0]
                == 200
            )
        rows = m.db.rows("SELECT seq,uri FROM artifacts WHERE kind='checkpoint' ORDER BY seq")
        assert [r["seq"] for r in rows] == list(range(7 - keep, 7))
        assert all(Path(r["uri"]).exists() for r in rows)
        assert m.fetch(t["run"], m.status(t["run"])["checkpoint"]) == b"6"
        m.stop(t["run"])


@pytest.mark.parametrize(
    "grace,age,expected", [(70, 55, 200), (45, 51, 403), (200, 110, 200), (200, 121, 403)]
)
def test_grace_authorizes_only_receipts_and_never_extends_paid_deadline(tmp_path, grace, age, expected):
    provider = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    with cloud(tmp_path, provider) as m:
        task = m.submit("g", TaskSpec(("train",), receipt_grace_s=grace))
        now = time.time()
        with m.db.transaction() as c:
            c.execute("UPDATE device_leases SET create_by=?,stop_by=?", (now - 300, now - age))
        assert request(provider.assignment, "heartbeat", b"{}")[0] == 403
        assert request(provider.assignment, "receipt", b'{"exit_code":0}')[0] == expected
        m.reconcile()
        assert m.status(task["run"])["device_released"]


def test_local_supervisor_gets_capped_receipt_window(tmp_path):
    provider = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    provider.catalog = [
        replace(o, provider_id="local", billing_unit="NONE", rate_per_hour=0) for o in provider.catalog
    ]
    with closing(LocalMaster(tmp_path, {"local": provider})) as m:
        m.create_grant(Grant("g"))
        task = m.submit("g", TaskSpec(("train",), duration_s=15, receipt_grace_s=200))
        stop_by = m.db.one(DEV, task["device_lease"])["stop_by"]
        m.reconcile(stop_by + 115)
        assert m.leases()
        m.reconcile(stop_by + 120)
        assert not m.leases()


@pytest.mark.parametrize(
    "first,last,expected", [(4, 4, "EXIT_NONZERO"), (4, 3, "EXIT_NONZERO"), (4, 5, "OOM"), (0, 1, "OOM")]
)
def test_oom_counter_delta_survives_reopen(tmp_path, first, last, expected):
    provider = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    with cloud(tmp_path, provider) as m:
        task = m.submit("g", TaskSpec(("train",)))
        for kills in (first, last):
            assert (
                request(provider.assignment, "heartbeat", json.dumps({"oom_kill": kills}).encode())[0]
                == 200
            )
        data = json.dumps({"exit_code": 137, "memory": {"oom_kill": last}}).encode()
        assert request(provider.assignment, "receipt", data)[0] == 200
    provider.allocations[task["device_lease"]] = "finished"
    with closing(LocalMaster(tmp_path, {"mock": provider})) as peer:
        peer.reconcile()
        assert peer.status(task["run"])["reason"] == expected
        assert peer.db.one(TASK, task["run"])["oom_kill_baseline"] == first


def test_database_upgrades_existing_state(tmp_path):
    with closing(LocalMaster(tmp_path)) as master:
        master.create_grant(Grant("prior"))
    path = tmp_path / "state.db"
    with closing(sqlite3.connect(path)) as c:
        c.execute("ALTER TABLE task_leases DROP COLUMN oom_kill_baseline")
    db = Database(path)
    assert db.one("SELECT grant_id FROM grants")["grant_id"] == "prior"
    assert "oom_kill_baseline" in {r["name"] for r in db.rows("PRAGMA table_info(task_leases)")}


def test_input_transfer_retries_truncation_and_digest_then_fenced_heartbeat(tmp_path):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    attempts = []

    class Flaky(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            attempts.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "5")
            self.end_headers()
            self.wfile.write([b"pa", b"wrong", b"right"][len(attempts) - 1])

        def do_POST(self):
            attempts.append(self.path)
            body = json.dumps({"generation": 1, "stop": False, "stop_by": time.time() + 10}).encode()
            self.send_response(503 if len(attempts) < 6 else 200)
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Flaky) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            config = {
                "task": {"input_stall_s": 7},
                "proxy_url": f"http://127.0.0.1:{server.server_port}",
                "token": "test",
                "fence": "d:1:t",
                "stop_by": time.time() + 60,
            }
            agent = node_agent.Agent(config, tmp_path)
            agent.prepare(
                {
                    "dir": "inputs",
                    "name": "x",
                    "ref": "abc",
                    "sha256": hashlib.sha256(b"right").hexdigest(),
                }
            )
            path = agent.root / "inputs/x"
            try:
                assert path.read_bytes() == b"right" and not path.stat().st_mode & 0o222
                agent.prepare(None)
                assert attempts == ["/v1/in/abc"] * 3 + ["/v1/heartbeat"] * 3
            finally:
                path.chmod(0o600)
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("status", [503, 403])
def test_input_failure_cleanup_and_permanent_fence(tmp_path, status):
    calls = []

    class Failure(node_agent.Agent):
        def request(self, route, data, timeout=3):
            calls.append(timeout)
            if isinstance(data, Path):
                assert not data.exists()
                data.write_bytes(b"partial")
            raise OSError(status, route)

    a = Failure({"task": {"input_stall_s": 19}, "stop_by": time.time() + 10}, tmp_path)
    with pytest.raises(OSError):
        a.prepare({"dir": "inputs", "name": "x", "ref": "ref:1"})
    assert not (a.root / "inputs/x").exists()
    assert calls == [19] * (3 if status == 503 else 1)
    calls.clear()
    with pytest.raises(OSError):
        a.prepare(None)
    assert len(calls) == (3 if status == 503 else 1)


def test_agent_environment_and_heartbeat_period(tmp_path, monkeypatch):
    safe = {
        "HF_HOME": "/cache",
        "HF_HUB_OFFLINE": "1",
        "WANDB_MODE": "offline",
        "TOKENIZERS_PARALLELISM": "false",
    }
    secrets = {
        "HF_TOKEN": "private",
        "WANDB_API_KEY": "private",
        "HF_HOME_SECRET": "private",
        "AWS_REGION": "private",
    }
    visible = {"ROCR_VISIBLE_DEVICES": "2", "PJRT_DEVICE": "TPU", "LD_LIBRARY_PATH": "/cuda"}
    for name, value in (visible | secrets).items():
        monkeypatch.setenv(name, value)
    expected = safe | visible
    script = f"""import os,time
for k,v in {expected!r}.items():
    assert os.environ[k]==v
assert not set({list(secrets)!r}) & os.environ.keys()
time.sleep(.8)
"""
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g"))
        task = m.submit("g", TaskSpec.parse(job(script, env=safe | secrets, heartbeat_interval_s=0.08)))
        result = m.wait(task["run"])
        row = m.db.one(TASK, task["run"])
        assert result["task_result"] == "succeeded"
        assert json.loads(row["spec_json"])["env"] == safe
        assert row["last_heartbeat_at"] - row["started_at"] > 0.4


def test_output_retry_schedule_and_receipt_timeout(tmp_path, monkeypatch):
    waits, attempts = [], []
    now = 100.0

    def sleep(delay):
        nonlocal now
        waits.append(delay)
        now += delay

    class Agent(node_agent.Agent):
        def request(self, route, data, timeout):
            attempts.append(timeout)
            if route != "receipt":
                raise ConnectionResetError()
            return {}

    monkeypatch.setattr(
        node_agent, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now, sleep=sleep)
    )
    a = Agent({"task": {"receipt_grace_s": 180}, "stop_by": now + 100}, tmp_path)
    a.deliver("out/output/file?seq=1", tmp_path / "file")
    assert waits == [1, 2, 4, 8, 16] and len(attempts) == 6
    a.deliver("receipt", {})
    assert attempts[-1] == 120


def test_old_request_key_preserves_identity_with_default_controls(tmp_path):
    provider = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    spec = TaskSpec(("train",))
    old = asdict(spec)
    for name in ("checkpoint_keep", "heartbeat_interval_s", "input_stall_s"):
        del old[name]
    raw = json.dumps(old, sort_keys=True)
    legacy = hashlib.sha256(json.dumps([raw, None, None]).encode()).hexdigest()
    with cloud(tmp_path, provider) as m:
        t = m.submit("g", spec, "original")
        with m.db.transaction() as c:
            c.execute("UPDATE task_leases SET spec_json=?, request_hash=?", (raw, legacy))
        assert m.submit("g", spec, "original")["run"] == t["run"]
        with pytest.raises(IdempotencyConflict):
            m.submit("g", replace(spec, checkpoint_keep=6), "original")
        m.stop(t["run"])


def test_remote_poll_never_sleeps_past_deadline(tmp_path):
    cmd = Commands()
    a = ColabAdapter(root=tmp_path / "slots", runner=cmd)
    with closing(LocalMaster(tmp_path, {"colab": a}, poll_interval_s=600)) as m:
        m.create_grant(Grant("g", ("colab",), budgets={"CU": Budget(10)}))
        task = m.submit("g", TaskSpec(("train",), duration_s=30))
        try:
            assert 0 < m.poll_delay() <= 30
        finally:
            m.stop(task["run"])


def test_rclone_metadata_deadline_kills_slow_command(tmp_path):
    script = tmp_path / "slow.py"
    script.write_text("import time; time.sleep(5)")
    storage = GDriveAdapter(command=(sys.executable, str(script)), metadata_timeout_s=0.2)
    with pytest.raises(TimeoutError, match="timed out"):
        storage.list_tree("gdrive://test/input")


def test_forward_setup_uses_configured_timeout(tmp_path):
    options = RemoteConfig(forward_timeout_s=1)
    spec = assignment(Offer("ssh", "cpu", 8, 10))
    now = time.monotonic()
    with pytest.raises(TimeoutError, match="port allocation"):
        run_forward(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            tmp_path,
            spec,
            time.time() + 10,
            (),
            options,
        )
    assert time.monotonic() - now < 4
