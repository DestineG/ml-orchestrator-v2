"""Offline interleavings against real lease files and a shared SQLite journal."""

import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from test_compute_autodl import _FakeAutoDLAPI, _FakeProc

from ml_orch_v2.adapters import compute_autodl, compute_colab, remote
from ml_orch_v2.db import Database
from ml_orch_v2.master import DEV, LocalMaster
from ml_orch_v2.types import BootstrapFailed, Budget, Grant, TaskSpec


class Cloud:
    def __init__(self, provider, root, clock):
        self.provider = provider
        self.root = root
        self.clock = clock
        self.api = _FakeAutoDLAPI()
        self.sessions = set()
        self.stops = []
        self.tunnels = {}
        self.on_create = lambda: None
        self.reject = False

    def runner(self, cmd, *, input=None, timeout=None, env=None):
        if cmd[0] == "ssh":
            return subprocess.CompletedProcess(cmd, 0, "STARTED", "")
        if cmd[1] == "new":
            self.on_create()
            if self.reject:
                return subprocess.CompletedProcess(cmd, 1, "", "HTTP 503 Service Unavailable")
            self.sessions.add(cmd[3])
        elif cmd[1] == "stop":
            self.stops.append(cmd[3])
            if cmd[3] not in self.sessions:
                return subprocess.CompletedProcess(cmd, 1, "", "session not found")
            self.sessions.remove(cmd[3])
        elif cmd[1] == "sessions":
            return subprocess.CompletedProcess(cmd, 0, "\n".join(self.sessions), "")
        elif cmd[1] == "usage":
            return subprocess.CompletedProcess(cmd, 0, "Balance: 100", "")
        else:
            pytest.fail("unexpected command")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def request(self, method, path, body, timeout):
        if path.endswith("/create"):
            self.on_create()
            if self.reject:
                self.api.create_error = {"code": "OutOfStock", "msg": "out of stock"}
        return self.api(method, path, body, timeout)

    def controller(self):
        slots = self.root / "slots" / self.provider
        if self.provider == "autodl":

            def launch_tunnel(cmd):
                proc = _FakeProc()
                self.tunnels[proc.pid] = 100
                return proc

            adapter = compute_autodl.AutoDLAdapter(
                root=slots,
                runner=self.runner,
                api_client=self.request,
                shapes={"4090D": ("4090D", 1, 60, 50, 2.2)},
                tunnel_launcher=launch_tunnel,
                process_birth=self.tunnels.get,
                terminate_pid=lambda pid, birth: self.tunnels.pop(pid),
            )
        else:
            adapter = compute_colab.ColabAdapter(
                root=slots,
                runner=self.runner,
                shapes={"T4": (12.7, 170, 1.07)},
            )
        return LocalMaster(self.root, {self.provider: adapter}, clock=self.clock.time)


def setup_cloud(tmp_path, http_root, monkeypatch, provider):
    clock = Mock(wraps=time)
    clock.time.return_value = time.time()
    for module in (remote, compute_colab, compute_autodl):
        monkeypatch.setattr(module, "time", clock)
    cloud = Cloud(provider, tmp_path, clock)
    master = cloud.controller()
    unit = "CU" if provider == "colab" else "CNY"
    master.create_grant(
        Grant("g", (provider,), managed_output_prefix=http_root + "/jobs", budgets={unit: Budget(50)})
    )
    return cloud, master


@pytest.mark.parametrize("provider", ["colab", "autodl"])
def test_second_controller_does_not_expire_live_startup(tmp_path, http_root, monkeypatch, provider):
    cloud, master = setup_cloud(tmp_path, http_root, monkeypatch, provider)
    second = cloud.controller()
    adapter = master.compute[provider]

    def slow_create():
        (d,) = second.leases()
        assert d["pending_verify_since"] is None
        cloud.clock.time.return_value += adapter.pending_verify_timeout_s + 1
        assert cloud.clock.time() < d["create_by"] + d["visibility_grace_s"]
        second.reconcile(now=cloud.clock.time())
        assert not second.db.one(DEV, d["device_lease_id"])["release_requested"]

    cloud.on_create = slow_create
    task = master.submit("g", TaskSpec(("train",), create_timeout_s=480, acquire_timeout_s=1000))
    assert task["phase"] == "running"
    assert master.stop(task["run"])


@pytest.mark.parametrize("provider", ["colab", "autodl"])
@pytest.mark.parametrize("expired", [False, True])
def test_pending_timeout_from_failure_immediately_releases_and_settles(
    tmp_path, http_root, monkeypatch, provider, expired
):
    cloud, master = setup_cloud(tmp_path, http_root, monkeypatch, provider)

    def ambiguous_create():
        cloud.clock.time.return_value += 21
        raise TimeoutError("response lost")

    cloud.on_create = ambiguous_create
    task = master.submit("g", TaskSpec(("train",), acquire_timeout_s=60 if expired else 1000))
    assert task["acquisition_state"] == "pending_verify"
    did = task["device_lease"]
    d = master.db.one(DEV, did)
    assert d["pending_verify_since"] == cloud.clock.time() == d["created_at"] + 21
    adapter = master.compute[provider]
    deadline = min(
        d["create_by"] + d["visibility_grace_s"],
        d["pending_verify_since"] + adapter.pending_verify_timeout_s,
    )
    assert float((adapter.root / did / "1" / "pending").read_text()) <= deadline
    second = cloud.controller()
    cloud.clock.time.return_value = deadline - 1
    second.reconcile(now=cloud.clock.time())
    assert not second.db.one(DEV, did)["release_requested"]
    cloud.clock.time.return_value = deadline
    second.reconcile(now=deadline)
    assert second.db.one(DEV, did)["creation_state"] == "NEVER_CREATED"
    status = master.status(task["run"])
    assert status["device_released"]
    assert status["phase"] == ("ended" if expired else "waiting_capacity")
    if not expired:
        assert status["device_lease"] is None
        cloud.on_create = lambda: None
        second.reconcile(now=deadline, dispatch_due=True)
        resumed = master.status(task["run"])
        assert resumed["phase"] == "running" and resumed["device_lease"] != did
        assert second.stop(task["run"])


@pytest.mark.parametrize("provider", ["colab", "autodl"])
def test_confirmed_allocation_on_expiry_is_terminal(tmp_path, http_root, monkeypatch, provider):
    cloud, master = setup_cloud(tmp_path, http_root, monkeypatch, provider)

    def unknown():
        raise TimeoutError

    cloud.on_create = unknown
    task = master.submit("g", TaskSpec(("train",), acquire_timeout_s=1000))
    did = task["device_lease"]
    cloud.sessions.add("orch-" + did)
    if provider == "autodl":
        cloud.api("POST", "/api/v1/dev/instance/pro/create", {"instance_name": "orch-" + did}, 10)
    cloud.clock.time.return_value += master.compute[provider].pending_verify_timeout_s + 1
    master._expire_unknown(did, 1, cloud.clock.time())
    assert master.status(task["run"])["phase"] == "ended"
    d = master.db.one(DEV, did)
    assert d["device_released"] and d["creation_state"] != "NEVER_CREATED"


@pytest.mark.parametrize("provider", ["colab", "autodl"])
def test_rejection_late_inventory_freezes_then_destroys(tmp_path, http_root, monkeypatch, provider):
    cloud, master = setup_cloud(tmp_path, http_root, monkeypatch, provider)
    cloud.reject = True
    task = master.submit("g", TaskSpec(("train",), acquire_timeout_s=1000))
    assert task["phase"] == "waiting_capacity"
    d = master.db.one("SELECT * FROM device_leases")
    did = d["device_lease_id"]
    rejected = master.compute[provider].root / did / "1" / "rejected"
    assert d["device_released"] and rejected.exists()
    if provider == "autodl":
        cloud.api("POST", "/api/v1/dev/instance/pro/create", {"instance_name": "orch-" + did}, 10)
    else:
        cloud.sessions.add("orch-" + did)
    second = cloud.controller()
    second.reconcile()
    assert master.status(task["run"])["reason"] == "LATE_CREATE"
    d = master.db.one(DEV, did)
    assert d["backend_ref"] and d["device_released"] and d["creation_state"] == "OBSERVED"
    assert not rejected.exists()
    assert not cloud.api.instances and not cloud.sessions
    if provider == "colab":
        assert "orch-" + did in cloud.stops


@pytest.mark.parametrize("provider", ["colab", "autodl"])
def test_failed_bootstrap_only_master_releases(tmp_path, http_root, monkeypatch, provider):
    cloud, master = setup_cloud(tmp_path, http_root, monkeypatch, provider)
    adapter = master.compute[provider]

    def failed(*args, **kwargs):
        raise OSError("bootstrap failed")

    monkeypatch.setattr(adapter, "start", failed)
    monkeypatch.setattr(adapter, "state", lambda *args, **kwargs: "lost")
    monkeypatch.setattr(cloud.clock, "sleep", lambda seconds: None)
    original = adapter.release
    calls = []

    def release(did, *args, **kwargs):
        calls.append(master.db.one(DEV, did)["release_reason"])
        return original(did, *args, **kwargs)

    monkeypatch.setattr(adapter, "release", release)
    with pytest.raises(BootstrapFailed):
        master.submit("g", TaskSpec(("train",), acquire_timeout_s=1000))
    assert calls == ["BOOTSTRAP_FAILED"]
    assert not master.leases() and not cloud.sessions and not cloud.api.instances
    assert (
        master.db.one("SELECT pending_verify_since FROM device_leases")["pending_verify_since"] is None
    )


def record_success(master, task):
    with master.db.transaction() as c:
        c.execute(
            """INSERT INTO artifacts(artifact_ref,storage_id,uri,kind,sha256,size_bytes,format,
            producer_task_lease_id,seq,created_at)
            VALUES('receipt','http','result','receipt','hash',1,'json',?,1,?)""",
            (task["task_lease"], master.clock()),
        )
        c.execute(
            "UPDATE task_leases SET receipt_ref='receipt',exit_code=0 WHERE task_lease_id=?",
            (task["task_lease"],),
        )


@pytest.mark.parametrize("failed", [False, True])
def test_image_intent_blocks_concurrent_destroy_even_before_marker(
    tmp_path, http_root, monkeypatch, failed
):
    cloud, master = setup_cloud(tmp_path, http_root, monkeypatch, "autodl")
    task = master.submit("g", TaskSpec(("train",), save_image_name="checkpoint"))
    record_success(master, task)
    did = task["device_lease"]
    d = master.db.one(DEV, did)
    second = cloud.controller()
    entered, proceed = threading.Event(), threading.Event()
    adapter = master.compute["autodl"]
    save = adapter.save_image

    def pause_before_marker(did, name, *, backend_ref):
        assert backend_ref == d["backend_ref"]
        entered.set()
        if not proceed.wait(10):
            raise TimeoutError("worker stalled")
        if failed:
            raise OSError("image save failed")
        return save(did, name, backend_ref=backend_ref)

    monkeypatch.setattr(adapter, "save_image", pause_before_marker)
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(master.finish, d, "finished", master.clock())
        try:
            assert entered.wait(5)
            current = second.db.one(DEV, did)
            assert current["release_requested"] and current["save_image_pending"]
            assert current["save_image_name"] == "checkpoint"
            assert not (adapter.root / did / "saving_image.json").exists()
            second.reconcile()
            assert cloud.api.instances[d["backend_ref"]]["status"] == "shutdown"
            assert not any(path.endswith("/release") for _, path, _ in cloud.api.calls)
            assert not second.db.one(DEV, did)["device_released"]
        finally:
            proceed.set()
        worker.result()
    assert not cloud.api.instances and not master.leases()
    assert not master.db.one(DEV, did)["save_image_pending"]
    event = "image_save_failed" if failed else "image_saved"
    assert master.db.one("SELECT count(*) n FROM events WHERE event_type=?", event)["n"] == 1


def test_image_recovery_polls_without_reissuing_save_and_requires_done(tmp_path, monkeypatch):
    api = _FakeAutoDLAPI()
    ad = compute_autodl.AutoDLAdapter(root=tmp_path, api_client=api)
    marker = tmp_path / "d1" / "saving_image.json"
    marker.parent.mkdir()
    marker.write_text(
        json.dumps(
            {
                "instance_uuid": "u1",
                "image_name": "env",
                "image_uuid": "",
                "before_uuids": ["old"],
                "deadline": time.time() + 60,
            }
        )
    )
    api.instances["u1"] = {"status": "shutdown"}
    api.images.extend(
        [
            {"name": "env", "status": "finished", "image_uuid": "old"},
            {"name": "env", "status": "", "image_uuid": "new", "image_size": 1024, "create_at": 1},
        ]
    )
    waits = []

    def finish(delay):
        waits.append(delay)
        api.images[-1]["status"] = "finished"

    monkeypatch.setattr(time, "sleep", finish)
    assert ad.resume_image_save("d1", "env") == "new"
    assert len(waits) == 1
    assert not any(path.endswith("/image/save") for _, path, _ in api.calls)
    assert not marker.exists()


def test_lease_migration_idempotent(tmp_path):
    path = tmp_path / "db.sqlite"
    db = Database(path)
    columns = ("pending_verify_since", "save_image_pending", "save_image_name", "save_image_started")
    with db.transaction() as c:
        for column in columns:
            c.execute(f"ALTER TABLE device_leases DROP COLUMN {column}")
    Database(path)
    migrated = Database(path)
    assert set(columns) <= {r["name"] for r in migrated.rows("PRAGMA table_info(device_leases)")}
