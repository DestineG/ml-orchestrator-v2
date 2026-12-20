"""Release-time recovery, transfer integrity and scheduling boundaries."""

import base64
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler
from threading import Event
from types import SimpleNamespace

import pytest
from test_astra_regressions import CapturingCloud
from test_detached_storage import endpoint
from test_e2e_chaos_stress import job
from test_p0p1_recovery import Device, cloud
from test_parity_m3 import write_terminal

from ml_orch_v2.adapters.storage_http import HTTPStorageAdapter
from ml_orch_v2.adapters.storage_local import LocalFSStorage
from ml_orch_v2.agent.node_agent import Agent
from ml_orch_v2.master import DEV, TASK, LocalMaster
from ml_orch_v2.types import Budget, Grant, OrchError, ReleaseResult, TaskSpec
from ml_orch_v2.workflow import WorkflowEngine


def clock_at(monkeypatch, now):
    clock = SimpleNamespace(now=now, monotonic=time.monotonic)
    clock.time = lambda: clock.now
    monkeypatch.setattr("ml_orch_v2.master.time", clock)
    monkeypatch.setattr("ml_orch_v2.observations.time", clock)
    return clock


def probe(m, task):
    return json.loads(m.db.one(TASK, task["run"])["status_json"] or "{}")


def test_unconfirmed_release_outlives_window_without_workflow_retry(tmp_path, monkeypatch):
    class Delayed(Device):
        confirmed = False

        def release(self, did, backend_ref=None):
            if not self.confirmed:
                return ReleaseResult(False)
            return super().release(did, backend_ref)

    dev = Delayed(tmp_path / "slots")
    with cloud(tmp_path, dev) as m:
        wf = WorkflowEngine(m)
        wf.create(
            "w", "g", {"a": job(required_outputs=["result"]), "b": job(deps=["a"], inputs=["@a/result"])}
        )
        task = m.status(wf.tick("w")["nodes"]["a"]["run"])
        write_terminal(tmp_path, task)
        clock = clock_at(monkeypatch, m.leases()[0]["stop_by"] + 1)
        wf.tick("w")
        clock.now += 62
        assert wf.tick("w")["nodes"]["a"]["status"] == "running"
        assert m.status(task["run"])["recovery_pending"]
        assert "probe_expires" not in probe(m, task)
        with pytest.raises(OrchError, match="failed"):
            wf.patch("w", "a", {}, retry=True)
        assert len(m.db.rows("SELECT * FROM task_leases")) == 1
        dev.confirmed = True
        nodes = wf.tick("w")["nodes"]
        assert nodes["a"]["status"] == "succeeded" and nodes["b"]["status"] == "running"
        assert probe(m, task)["probe_state"] == "verified"
        assert probe(m, task)["probe_expires"] == pytest.approx(clock.now + 60, abs=0.001)
        assert wf.tick("w")["nodes"]["b"]["run"] == nodes["b"]["run"]
        assert len(m.db.rows("SELECT * FROM task_leases")) == 2


def test_400_mib_md5_only_recovery_never_downloads_checkpoint(tmp_path):
    size = 400 * 1024**2
    metadata, documents = {}, {}
    reads = []

    class Store(BaseHTTPRequestHandler):
        def do_OPTIONS(self):
            self.send_response(204)
            self.end_headers()

        def do_PUT(self):
            n = int(self.headers["Content-Length"])
            if self.path.endswith(".json"):
                documents[self.path] = self.rfile.read(n)
            else:
                digest = hashlib.md5(usedforsecurity=False)
                left = n
                while left:
                    block = self.rfile.read(min(1024**2, left))
                    assert block
                    digest.update(block)
                    left -= len(block)
                metadata[self.path] = (n, digest.digest())
            self.send_response(201)
            self.end_headers()

        def do_HEAD(self):
            n, digest = metadata[self.path]
            self.send_response(200)
            self.send_header("Content-Length", str(n))
            self.send_header("Content-MD5", base64.b64encode(digest).decode())
            self.end_headers()

        def do_GET(self):
            reads.append(self.path)
            if self.path not in documents:
                self.send_error(403)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(documents[self.path])

    dev = CapturingCloud(tmp_path / "slots", {"H100": "running"})
    with (
        endpoint(Store) as base,
        closing(LocalMaster(tmp_path, {"mock": dev}, storage=HTTPStorageAdapter(base))) as m,
    ):
        m.create_grant(
            Grant("g", ("mock",), managed_output_prefix=base + "/runs", budgets={"CU": Budget()})
        )
        t = m.submit("g", TaskSpec(("train",), duration_s=180, required_outputs=("result",)))
        agent = Agent(
            asdict(dev.assignment) | {"stop_by": m.leases()[0]["stop_by"]}, tmp_path / "node/1"
        )
        path = agent.root / "ckpt/ready/1"
        with path.open("wb") as f:
            f.truncate(size)
        (agent.root / "out/result").write_bytes(b"ok")
        with ThreadPoolExecutor(1) as pool:
            pool.submit(agent.checkpoint, 1, path).result()
        agent.publish("terminal", exit_code=0, outputs=agent.outputs())
        prefix = "/runs/" + t["task_lease"]
        pointer = json.loads(documents[prefix + "/latest.json"])
        assert metadata[prefix + "/ckpt-1"] == (size, bytes.fromhex(pointer["md5"]))
        assert len(pointer["sha256"]) == 64
        m.reconcile(time.time() + 181)
        result = m.status(t["run"])
        assert (
            result["task_result"] == "succeeded" and result["checkpoint"] and result["outputs"]["result"]
        )
        assert reads == [prefix + "/terminal.json", prefix + "/latest.json"]


def test_watch_long_interval_retries_inside_release_window(tmp_path, monkeypatch):
    class TimeoutOnce(LocalFSStorage):
        attempts = 0

        def read_small(self, uri):
            if uri.endswith("terminal.json"):
                self.attempts += 1
                if self.attempts == 1:
                    raise TimeoutError()
            return super().read_small(uri)

    store = TimeoutOnce()
    with cloud(tmp_path, Device(tmp_path / "slots"), storage=store) as m:
        wf = WorkflowEngine(m)
        wf.create("w", "g", {"a": job(required_outputs=["result"])})
        task = m.status(wf.tick("w")["nodes"]["a"]["run"])
        write_terminal(tmp_path, task)
        clock = clock_at(monkeypatch, m.leases()[0]["stop_by"] + 1)
        sleeps = []

        def sleep(seconds):
            assert not sleeps and 0 < seconds <= 1
            state = probe(m, task)
            assert state["probe_state"] == "pending" and clock.now + seconds < state["probe_expires"]
            sleeps.append(seconds)
            clock.now += seconds

        assert wf.watch("w", interval=300, sleep=sleep)["status"] == "succeeded"
        assert len(sleeps) == 1 and store.attempts == 2 and probe(m, task)["probe_state"] == "verified"


def test_slow_first_release_crosses_second_deadline_before_storage(tmp_path, monkeypatch):
    order = []

    class Slow(Device):
        def release(self, did, backend_ref=None):
            if not order:
                clock.now += 10
            order.append(did)
            return super().release(did, backend_ref)

    class Recording(LocalFSStorage):
        def read_small(self, uri):
            order.append(uri)
            return super().read_small(uri)

    with cloud(tmp_path, Slow(tmp_path / "slots"), storage=Recording()) as m:
        tasks = [
            m.submit("g", TaskSpec(("train",), duration_s=seconds, required_outputs=("result",)))
            for seconds in (60, 65)
        ]
        write_terminal(tmp_path, tasks[1], "fence")
        clock = clock_at(monkeypatch, m.db.one(DEV, tasks[0]["device_lease"])["stop_by"] + 1)
        m.reconcile()
        assert order[:2] == [task["device_lease"] for task in tasks]
        assert [probe(m, t)["probe_state"] for t in tasks] == ["missing", "invalid"]
        for t in tasks:
            write_terminal(tmp_path, t)
        count = len(order)
        m.reconcile()
        assert len(order) == count and all(not m.status(t["run"])["recovery_pending"] for t in tasks)


def test_extend_sibling_during_slow_release_fences_stale_deadline(tmp_path, monkeypatch):
    entered, resume = Event(), Event()

    class Slow(Device):
        def release(self, did, backend_ref=None):
            if did == first["device_lease"]:
                entered.set()
                assert resume.wait(5)
            return super().release(did, backend_ref)

    dev = Slow(tmp_path / "slots")
    with cloud(tmp_path, dev) as m, ThreadPoolExecutor(1) as pool:
        first, second = [m.submit("g", TaskSpec(("train",), duration_s=s)) for s in (60, 65)]
        did = second["device_lease"]
        old = m.db.one(DEV, did)
        clock = clock_at(monkeypatch, old["stop_by"] - 2)
        work = pool.submit(m.reconcile)
        try:
            assert entered.wait(5)
            m.extend(second["run"], 120)
            clock.now += 10
        finally:
            resume.set()
        work.result(timeout=5)
        current = m.db.one(DEV, did)
        assert current["generation"] == old["generation"] and current["stop_by"] == old["stop_by"] + 120
        assert not current["release_requested"] and dev.reaped == [first["device_lease"]]
        assert m.status(second["run"])["phase"] == "running"
        assert m.release(did)


def test_paid_sibling_blocks_io_without_spending_first_probe_window(tmp_path, monkeypatch):
    reads = []

    class Recording(LocalFSStorage):
        def read_small(self, uri):
            reads.append(uri)
            return super().read_small(uri)

    class Delayed(Device):
        confirmed = False

        def release(self, did, backend_ref=None):
            if did == second["device_lease"] and not self.confirmed:
                return ReleaseResult(False)
            return super().release(did, backend_ref)

    dev = Delayed(tmp_path / "slots")
    with cloud(tmp_path, dev, storage=Recording()) as m:
        clock = clock_at(monkeypatch, time.time())
        first, second = [
            m.submit("g", TaskSpec(("train",), duration_s=60, required_outputs=("result",)))
            for _ in range(2)
        ]
        for task in (first, second):
            write_terminal(tmp_path, task)
        clock.now += 61
        m.reconcile()
        assert (
            m.status(first["run"])["device_released"] and not m.status(second["run"])["device_released"]
        )
        clock.now += 62
        m.reconcile()
        assert not reads and m.status(first["run"])["recovery_pending"]
        assert "probe_expires" not in probe(m, first) and 0 < m.poll_delay(300) <= 1
        dev.confirmed = True
        m.reconcile()
        for task in (first, second):
            result = m.status(task["run"])
            assert result["task_result"] == "succeeded" and result["outputs"]["result"]
            assert probe(m, task)["probe_count"] == 1
            assert probe(m, task)["probe_expires"] == pytest.approx(clock.now + 60, abs=0.001)
