"""Batch A regression tests for release accounting and detached evidence races."""

import base64
import hashlib
import json
import os
import threading
import time
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from http.server import BaseHTTPRequestHandler

import pytest
from test_detached_storage import endpoint
from test_e2e_chaos_stress import job
from test_m2_backends_wf_mcp import Commands
from test_p0p1_recovery import Device, cloud
from test_parity_m3 import Remotes, serving, write_terminal

from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.compute_ssh import SSHAdapter
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter
from ml_orch_v2.adapters.storage_http import HTTPStorageAdapter
from ml_orch_v2.adapters.storage_local import LocalFSStorage
from ml_orch_v2.agent import node_agent as agent
from ml_orch_v2.cli import execute
from ml_orch_v2.master import DEV, LocalMaster, costs
from ml_orch_v2.protocols import SMALL
from ml_orch_v2.storage_server import server
from ml_orch_v2.types import Budget, Grant, OrchError, ReleaseResult, TaskSpec
from ml_orch_v2.workflow import WorkflowEngine

TRAIN = TaskSpec(("train",), duration_s=60, required_outputs=("result",))


def test_visible_releasing_device_preserves_deadline_and_unblocks_workflow_once(tmp_path):
    class Delayed(Device):
        attempts = 0

        def release(self, did, backend_ref=None):
            self.attempts += 1
            if self.attempts == 1:
                return ReleaseResult(False)
            return super().release(did, backend_ref)

    dev = Delayed(tmp_path / "slots")
    with cloud(tmp_path, dev) as m:
        wf = WorkflowEngine(m)
        wf.create(
            "w", "g", {"a": job(required_outputs=["result"]), "b": job(deps=["a"], inputs=["@a/result"])}
        )
        task = m.status(wf.tick("w")["nodes"]["a"]["run"])
        did = task["device_lease"]
        write_terminal(tmp_path, task)
        # Keep the Windows file timestamp strictly before the simulated cutoff.
        deadline = time.time() + 1
        with m.db.transaction() as c:
            c.execute(
                "UPDATE device_leases SET create_by=created_at, stop_by=? WHERE device_lease_id=?",
                (deadline, did),
            )
        m.clock = lambda: deadline + 1
        first = wf.tick("w")
        assert first["nodes"]["a"]["status"] == "running" and first["status"] == "active"
        assert dev.attempts == 1 and dev.inspect()[0].device_lease_id == did
        assert m.db.one(DEV, did)["release_reason"] == "DEADLINE"
        second = wf.tick("w")["nodes"]
        assert second["a"]["status"] == "succeeded" and second["a"]["outputs"]["result"]
        assert second["b"]["status"] == "running"
        assert dev.attempts == 2 and m.db.one(DEV, did)["release_reason"] == "DEADLINE"
        assert wf.tick("w")["nodes"]["b"]["run"] == second["b"]["run"]
        assert len(m.db.rows("SELECT * FROM task_leases")) == 2


@pytest.mark.parametrize("evidence", ["terminal", "status", "latest"])
def test_lost_ensure_ack_with_observed_node_never_returns_budget(tmp_path, evidence):
    dev = Device(tmp_path / "slots")
    dev.faults["H100"] = "pending"
    with cloud(tmp_path, dev) as m:
        task = m.submit("g", TRAIN)
        did = task["device_lease"]
        assert did in dev.pending
        dev.pending[did] = 0
        write_terminal(tmp_path, task)
        ns = tmp_path / "runs" / task["task_lease"]
        if evidence != "terminal":
            receipt = ns / "terminal.json"
            doc = json.loads(receipt.read_bytes())
            receipt.unlink()
            (ns / (evidence + ".json")).write_text(
                json.dumps(
                    {
                        "fence": doc["fence"],
                        "ts": doc["ts"],
                        "seq": 1,
                        "name": "1",
                        "sha256": "a" * 64,
                        "size_bytes": 2,
                    }
                )
            )
        m.reconcile()
        if evidence != "terminal":
            m.stop(task["run"])
        else:
            assert m.status(task["run"])["task_result"] == "succeeded"
        d = m.db.one(DEV, did)
        assert d["device_released"] and d["backend_ref"] is None and d["creation_state"] == "OBSERVED"
        with m.db.transaction() as c:
            assert costs(c, "g", "CU")[1] == d["worst_case_cost"] > 0


@pytest.mark.parametrize("deadline", [True, False])
def test_wait_retries_transient_deadline_probe_and_classifies_oom(tmp_path, deadline):
    class TimeoutOnce(LocalFSStorage):
        attempts = 0

        def read_small(self, uri):
            if uri.endswith("terminal.json"):
                self.attempts += 1
                if deadline and self.attempts == 1:
                    raise TimeoutError()
            return super().read_small(uri)

    store = TimeoutOnce()
    with cloud(tmp_path, Device(tmp_path / "slots"), storage=store) as m:
        t = m.submit("g", TRAIN)
        write_terminal(tmp_path, t)
        path = tmp_path / "runs" / t["task_lease"] / "terminal.json"
        doc = json.loads(path.read_bytes())
        path.write_text(
            json.dumps(doc | {"exit_code": 137, "oom_kill_baseline": 2, "memory": {"oom_kill": 3}})
        )
        if deadline:
            assert m.release(t["device_lease"], "DEADLINE")
        result = m.wait(t["run"], 0)
        assert (result["task_result"], result["reason"]) == ("failed", "OOM")
        assert store.attempts == 1 + deadline


@pytest.mark.parametrize("size", [SMALL, SMALL + 1])
def test_remote_recovery_skips_restat_and_bounds_digest_fallback(tmp_path, size):
    downloads = []
    stats = []

    class Metadata(LocalFSStorage):
        def stat(self, uri):
            stats.append(uri)
            return replace(super().stat(uri), sha256="")

        def download_to(self, uri, dest):
            downloads.append(uri)
            return super().download_to(uri, dest)

    store = Metadata()
    with cloud(tmp_path, Device(tmp_path / "slots"), storage=store) as m:
        t = m.submit("g", TRAIN)
        write_terminal(tmp_path, t)
        ns = tmp_path / "runs" / t["task_lease"]
        data = b"x" * size
        (ns / "out-result").write_bytes(data)
        path = ns / "terminal.json"
        doc = json.loads(path.read_bytes())
        doc["outputs"][0].update(size_bytes=size, sha256=hashlib.sha256(data).hexdigest())
        path.write_text(json.dumps(doc))
        store.driver = "http"
        m.reconcile(time.time() + 61)
        assert len(stats) == 1 and stats[0].endswith("out-result")
        assert len(downloads) == int(size <= SMALL)
        assert m.status(t["run"])["task_result"] == ("succeeded" if size <= SMALL else "lost")


@pytest.mark.parametrize("deadline", [False, True])
def test_newer_fenced_latest_alongside_terminal(tmp_path, deadline):
    with cloud(tmp_path, Device(tmp_path / "slots")) as m:
        t = m.submit("g", TRAIN)
        write_terminal(tmp_path, t)
        ns = tmp_path / "runs" / t["task_lease"]
        path = ns / "terminal.json"
        doc = json.loads(path.read_bytes())
        meta = {"seq": 1, "name": "1", "size_bytes": 1, "sha256": hashlib.sha256(b"x").hexdigest()}
        path.write_text(json.dumps(doc | {"latest_ckpt": meta}))
        (ns / "ckpt-2").write_bytes(b"x")
        (ns / "latest.json").write_text(
            json.dumps(meta | {"seq": 2, "name": "2", "fence": doc["fence"]})
        )
        m.reconcile(time.time() + 61 if deadline else None)
        result = m.status(t["run"])
        assert result["task_result"] == "succeeded"
        assert (
            m.db.one("SELECT seq FROM artifacts WHERE artifact_ref=?", result["checkpoint"])["seq"] == 2
        )


def supervisor(tmp_path):
    return agent.Agent(
        {
            "task": job(required_outputs=[]),
            "stop_by": time.time() + 60,
            "fence": "d:1:t",
            "access_plan": {
                "stores": [
                    {
                        "storage_id": "s",
                        "driver": "posix",
                        "namespace": str(tmp_path / "out"),
                        "reads": [],
                    }
                ]
            },
        },
        tmp_path / "d" / "1",
    )


@pytest.mark.parametrize("cancel", ["deadline", "release"])
def test_checkpoint_cancellation_blocks_pending_and_latest(tmp_path, monkeypatch, cancel):
    a = supervisor(tmp_path)
    ready = a.root / "ckpt/ready"
    entered, unblock = threading.Event(), threading.Event()
    names = []

    def send(plan, name, data, timeout):
        names.append(name)
        entered.set()
        assert unblock.wait(4)
        return {}

    monkeypatch.setattr(agent, "upload", send)
    q = agent.Checkpoints(a.checkpoint, a.release)
    q.offer(1, ready / "1")
    assert entered.wait(2)
    q.offer(2, ready / "2")
    if cancel == "release":
        a.release.touch()
    q.finish(time.time() + (1 if cancel == "release" else 0.03))
    unblock.set()
    q.worker.join(2)
    assert q.cancelled.is_set() and not q.worker.is_alive()
    assert names == ["ckpt-1"] and not a.latest


def test_chunk_upload_stops_before_next_request(tmp_path, monkeypatch):
    names = []
    release = tmp_path / "release"

    class Sink(BaseHTTPRequestHandler):
        def do_OPTIONS(self):
            self.send_response(200)
            self.send_header("X-Orch-Upload", "range-v1")
            self.end_headers()

        def do_PUT(self):
            names.append(self.headers["Content-Range"])
            n = len(self.rfile.read(int(self.headers["Content-Length"])))
            if n:
                release.touch()
            self.send_response(308)
            self.send_header("Upload-Offset", str(n))
            self.end_headers()

    monkeypatch.setattr(agent, "CHUNK", 3)
    src = tmp_path / "1"
    src.write_bytes(b"abcdef")
    with endpoint(Sink) as base:

        def send(seq, path):
            agent.upload({"driver": "http", "namespace": base}, "ckpt-1", path, 3)

        q = agent.Checkpoints(send, release)
        q.offer(1, src)
        q.finish(time.time() + 3)
        q.worker.join(1)
        assert names == ["bytes */6", "bytes 0-2/6"] and q.cancelled.is_set()


def test_drive_binding_refresh_does_not_wait_for_sibling_and_rejects_rollback(tmp_path):
    delivered = threading.Event()
    blocked = threading.Event()
    concurrent = []

    class Transport(Remotes):
        refreshing = False

        def token(self, remote, min_ttl_s=1800):
            if self.refreshing and remote == "alpha":
                blocked.set()
                concurrent.append(delivered.wait(5))
                raise TimeoutError()
            return super().token(remote)

    class Receiver(Device):
        def send_control(self, did, gen, payload):
            if payload.get("storage_id") == "gdrive:beta":
                assert blocked.wait(2)
                delivered.set()
            super().send_control(did, gen, payload)

    dev = Receiver(tmp_path / "slots")
    tr = Transport()
    inputs = ("gdrive://alpha/data/x", "gdrive://beta/data/y")
    with closing(LocalMaster(tmp_path, {"mock": dev}, storage=GDriveAdapter(tr))) as m:
        m.create_grant(Grant("g", ("mock",), inputs, budgets={"CU": Budget()}))
        t = m.submit("g", TaskSpec(("train",), inputs=inputs, duration_s=7000))
        d = m.db.one(DEV, t["device_lease"])
        tr.refreshing = True
        m.refresh(d, time.time() + 3500)
        assert concurrent and all(concurrent)
        ((_, _, msg),) = dev.messages
        assert msg["storage_id"] == "gdrive:beta" and msg["expires_at"] > time.time()
        a = supervisor(tmp_path)
        a.target.update(storage_id="gdrive:beta", access_token="old")
        a.apply_refresh(msg)
        for expiry in (msg["expires_at"] - 1, msg["expires_at"], float("nan")):
            a.apply_refresh(msg | {"access_token": "stale", "expires_at": expiry})
        a.apply_refresh({"storage_id": "gdrive:beta", "access_token": "legacy"})
        assert a.target["access_token"] == "beta-access"


def test_md5_aliases_race_to_link_one_readonly_digest(tmp_path, monkeypatch):
    cache = agent.InputCache(tmp_path / "1", {"task": {}, "offer": {"reusable": True}})
    data = b"same bytes"
    digest = hashlib.sha256(data).hexdigest()
    barrier = threading.Barrier(8)
    download = agent.download

    def overlap(*args):
        download(*args)
        barrier.wait(5)

    monkeypatch.setattr(agent, "download", overlap)

    def stage(i):
        src = tmp_path / f"in{i}"
        src.write_bytes(data)
        dst = tmp_path / f"out{i}"
        cache.stage(
            {"driver": "posix"},
            {
                "dir": "inputs",
                "uri": str(src),
                "md5": hashlib.md5(data).hexdigest(),
                "size_bytes": len(data),
            },
            dst,
            3,
        )
        return dst

    with ThreadPoolExecutor(8) as pool:
        paths = list(pool.map(stage, range(8)))
    cached = cache.root / digest
    assert all(p.samefile(cached) and not p.stat().st_mode & 0o222 for p in paths)
    assert list(cache.root.iterdir()) == [cached] and list(cache.keys.values()) == [digest] * 8


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_invalid_intervals_precede_any_dispatch(tmp_path, value):
    with cloud(tmp_path, Device(tmp_path / "slots")) as m:
        for cmd in ("wf_watch", "wf_tick", "submit", "resume"):
            with pytest.raises(OrchError, match="interval"):
                execute(m, Namespace(cmd=cmd, id="w", interval=value))
        wf = WorkflowEngine(m)
        wf.create("w", "g", {"a": job()})
        for method in (wf.watch, wf.tick):
            with pytest.raises(OrchError, match="interval"):
                method("w", interval=value)
        assert not m.leases() and not m.db.rows("SELECT * FROM task_leases")


def test_poll_and_watch_clamp_to_stop_and_warm_deadline(tmp_path, monkeypatch):
    with cloud(tmp_path, Device(tmp_path / "slots")) as m:
        t = m.submit("g", TRAIN)
        assert 0 < m.poll_delay(900) <= 60
        with m.db.transaction() as c:
            c.execute(
                "UPDATE device_leases SET keep_warm_until=? WHERE device_lease_id=?",
                (time.time() + 0.7, t["device_lease"]),
            )
        wf = WorkflowEngine(m)
        steps = iter([ConnectionRefusedError(), {"status": "active"}, {"status": "succeeded"}])

        def step(_):
            item = next(steps)
            if isinstance(item, Exception):
                raise item
            return item

        monkeypatch.setattr(wf, "tick", step)
        sleeps = []
        wf.watch("w", interval=300, sleep=sleeps.append)
        assert len(sleeps) == 2 and all(0 <= d <= 0.7 for d in sleeps)


def test_colab_single_bad_probe_keeps_other_sessions_visible(tmp_path):
    cmd = Commands()
    adapter = ColabAdapter(root=tmp_path, runner=cmd)
    for name in ("bad", "good"):
        slot = tmp_path / name / "1"
        slot.mkdir(parents=True)
        (slot / "active").touch()
        cmd.sessions.add("orch-" + name)

    def state(slot):
        if slot.parent.name == "bad":
            raise TimeoutError()
        return "finished"

    adapter.state = state
    assert {r.device_lease_id: r.state for r in adapter.inspect()} == {
        "bad": "unknown",
        "good": "finished",
    }
    dev = Device(tmp_path / "mock")
    with cloud(tmp_path, dev) as m:
        t = m.submit("g", TRAIN)
        dev.allocations[t["device_lease"]] = "unknown"
        m.reconcile()
        assert m.status(t["run"])["phase"] == "running" and not dev.reaped


def test_ssh_release_script_does_not_follow_cache_link(tmp_path):
    remote = tmp_path / "remote"
    slot = remote / "d"
    slot.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").touch()
    cache = slot / "_cache"
    try:
        cache.symlink_to(outside, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import _winapi

        _winapi.CreateJunction(str(outside), str(cache))
    cmd = Commands()
    root = tmp_path / "local"
    root.mkdir()
    (root / "owner").write_text("d:1")
    ssh = SSHAdapter("user@host", (), "cpu", 16, 32, root=root, runner=cmd, remote_root=str(remote))
    assert ssh.release("d").clean
    script = cmd.calls_for("ssh")[0][1]
    exec(script, {})  # noqa: S102 - run our generated cleanup against a temporary slot
    assert (slot / "release").exists() and (cache / "keep").exists()
    assert (outside / "keep").exists()


def test_chunk_commit_retries_windows_sharing_violation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    attempts = []
    real = os.replace

    def replace_once(src, dest):
        attempts.append(dest)
        if len(attempts) == 1:
            raise PermissionError()
        real(src, dest)

    monkeypatch.setattr(agent, "os", SimpleNamespace(name="nt", replace=replace_once))
    with server(tmp_path) as srv, serving(srv) as base:
        sha = hashlib.sha256(b"abc").hexdigest()
        headers = {"Content-Range": "bytes 0-2/3", "X-Checksum-Sha256": sha}
        with agent.request("PUT", base + "/result", "", 3, b"abc", headers) as response:
            assert response.status == 201
    assert attempts == [tmp_path / "result"] * 2 and (tmp_path / "result").read_bytes() == b"abc"


def test_http_digest_header_ignores_non_sha_algorithms(tmp_path):
    sha = hashlib.sha256(b"abc").digest()

    class Digest(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", "3")
            self.send_header(
                "Digest",
                "SHA-256=" + base64.b64encode(sha).decode() if self.path == "/sha" else "md5=AAAA",
            )
            self.end_headers()

    with endpoint(Digest) as base:
        http = HTTPStorageAdapter(base)
        assert http.stat(base + "/sha").sha256 == sha.hex()
        assert not http.stat(base + "/other").sha256


def test_terminal_failure_stops_retries_on_release(tmp_path, monkeypatch):
    a = supervisor(tmp_path)
    monkeypatch.setattr(a, "guard", lambda: None)
    monkeypatch.setattr(a, "monitor", lambda: None)
    attempts = []

    def fail(name, **kw):
        attempts.append(name)
        a.release.touch()
        if len(attempts) == 1:
            raise ConnectionError()

    monkeypatch.setattr(a, "publish", fail)
    # Keep the supervisor's worker-local state off the pytest thread.
    with ThreadPoolExecutor(1) as pool:
        pool.submit(a.run).result(timeout=6)
    assert attempts == ["terminal"]


def test_inventory_only_evidence_during_pending_release_preserves_reservation(tmp_path):
    dev = Device(tmp_path / "slots")
    dev.faults["H100"] = "pending"
    with cloud(tmp_path, dev) as m:
        task = m.submit("g", TRAIN)
        did = task["device_lease"]
        dev.allocations[did] = "running"
        m.reconcile(time.time() + 61)
        assert m.db.one(DEV, did)["creation_state"] == "OBSERVED"
        assert dev.reaped == [did]
        dev.allocations.clear()
        dev.pending[did] = 0
        m.reconcile(time.time() + 62)
        d = m.db.one(DEV, did)
        assert d["device_released"] and d["release_reason"] == "DEADLINE"
        with m.db.transaction() as c:
            assert costs(c, "g", "CU")[1] == d["worst_case_cost"] > 0


def test_exhausted_probe_retries_do_not_block_wait_or_restart(tmp_path):
    class Unavailable(LocalFSStorage):
        calls = 0

        def read_small(self, uri):
            self.calls += 1
            raise TimeoutError()

    storage = Unavailable()
    device = Device(tmp_path / "slots")
    with cloud(tmp_path, device, storage=storage) as m:
        t = m.submit("g", TRAIN)
        m.release(t["device_lease"], "DEADLINE")
        for _ in range(5):
            m.reconcile()
        assert storage.calls == 3
        assert not m.status(t["run"])["recovery_pending"]
    with closing(LocalMaster(tmp_path, {"mock": device}, storage=storage)) as peer:
        assert peer.wait(t["run"], 0)["task_result"] == "lost"
        assert storage.calls == 3


def test_upgrade_preserves_receipt_evidence_even_without_backend_ref(tmp_path):
    dev = Device(tmp_path / "slots")
    dev.faults["H100"] = "pending"
    with cloud(tmp_path, dev) as m:
        t = m.submit("g", TRAIN)
        dev.pending[t["device_lease"]] = 0
        write_terminal(tmp_path, t)
        m.reconcile()
        with m.db.transaction() as c:
            c.execute("ALTER TABLE device_leases DROP COLUMN creation_state")
    with closing(LocalMaster(tmp_path, {"mock": dev})) as peer:
        d = peer.db.one(DEV, t["device_lease"])
        assert d["backend_ref"] is None and d["creation_state"] == "OBSERVED"
        with peer.db.transaction() as c:
            assert costs(c, "g", "CU")[1] == d["worst_case_cost"] > 0


def test_paid_release_confirmation_precedes_sibling_storage_probe(tmp_path):
    class Delayed(Device):
        held = None

        def release(self, did, backend_ref=None):
            if did == self.held:
                return ReleaseResult(False)
            return super().release(did, backend_ref)

    class Evidence(LocalFSStorage):
        reads = 0

        def read_small(self, uri):
            self.reads += 1
            return super().read_small(uri)

    store = Evidence()
    dev = Delayed(tmp_path / "slots")
    with cloud(tmp_path, dev, storage=store) as m:
        jobs = [m.submit("g", TRAIN) for _ in range(2)]
        for t in jobs:
            write_terminal(tmp_path, t)
        dev.held = jobs[1]["device_lease"]
        m.reconcile(time.time() + 61)
        assert store.reads == 0 and len(m.leases()) == 1
        dev.held = None
        m.reconcile(time.time() + 62)
        assert all(m.status(t["run"])["task_result"] == "succeeded" for t in jobs)
