import http.client
import json
import os
import threading
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.storage_local import LocalFSStorage
from ml_orch_v2.agent import node_agent
from ml_orch_v2.master import LocalMaster
from ml_orch_v2.protocols import GuardedStorage, TreeCache, canonical
from ml_orch_v2.proxy import BLOCK, Progress
from ml_orch_v2.types import Budget, Grant, ReadOnlyViolationError, TaskSpec


@pytest.fixture
def scoped(tmp_path, monkeypatch):
    cloud = MockCloudCompute(tmp_path / "cloud", {"H100": "running"})
    captured = []
    ensure = cloud.ensure

    def capture(d, s, *args):
        captured.append(s)
        return ensure(d, s, *args)

    monkeypatch.setattr(cloud, "ensure", capture)
    with closing(LocalMaster(tmp_path, {"mock": cloud})) as m:
        data = tmp_path / "data"
        data.mkdir()
        (data / "x").write_bytes(b"input")
        m.create_grant(Grant("g", ("mock",), (str(data),), budgets={"CU": Budget()}))
        ref = m.seal(data / "x", "dataset")
        t = m.submit("g", TaskSpec(("test",), inputs=(ref,), stall_timeout_s=0.6))
        s = captured[0]
        headers = {"Authorization": "Bearer " + s.token, "X-Lease-Fence": s.fence}
        yield m, t, headers, ref


def request(m, headers, method, path, data=None):
    with closing(http.client.HTTPConnection(urlsplit(m.proxy.url).netloc, timeout=4)) as conn:
        conn.request(method, "/v1/" + path, data, headers)
        response = conn.getresponse()
        return response.status, response.read()


def test_scoped_endpoints_and_revocation(scoped):
    m, t, h, ref = scoped
    assert request(m, h, "GET", "health")[0] == 200
    assert request(m, h, "GET", "in/" + ref) == (200, b"input")
    assert request(m, h, "GET", "in/unknown")[0] == 403
    assert request(m, h, "PUT", "out/output/other?seq=1", b"no")[0] == 403
    assert request(m, h, "POST", "logs", b'{"text":"one"}')[0] == 200
    assert not json.loads(request(m, h, "POST", "heartbeat", b'{"oom":1}')[1])["stop"]
    assert request(m, h, "POST", "receipt", b"a" * 131073)[0] == 413
    assert request(m, h | {"Authorization": "Bearer bad"}, "GET", "health")[0] == 403
    assert request(m, {}, "GET", "health")[0] == 403
    m.stop(t["run"])
    status, body = request(m, h, "GET", "health")
    assert status == 403 and json.loads(body)["error"] == "TOKEN_REVOKED_OR_STALE_GEN"


def test_revalidate_every_block(scoped, monkeypatch):
    m, t, h, _ = scoped
    started = threading.Event()
    put = m.storage.put

    def wrap(ns, k, s, n, stream, *args):
        def blocks():
            for data in stream:
                yield data
                started.set()

        return put(ns, k, s, n, blocks(), *args)

    monkeypatch.setattr(m.storage, "put", wrap)
    with closing(http.client.HTTPConnection(urlsplit(m.proxy.url).netloc, timeout=4)) as c:
        c.request(
            "PUT", "/v1/out/checkpoint/5?seq=5", b"x" * BLOCK, h | {"Content-Length": str(BLOCK + 1)}
        )
        assert started.wait(2)
        m.stop(t["run"])
        c.send(b"z")
        assert c.getresponse().status == 403
    assert not list(m.root.rglob("latest.json"))


def test_latest_and_db_monotonic(scoped):
    m, t, h, _ = scoped
    for seq in (8, 3, 8):
        status, body = request(m, h, "PUT", f"out/checkpoint/{seq}?seq={seq}", str(seq).encode())
        assert status == 200
        if seq == 8:
            assert m.status(t["run"])["checkpoint"] == json.loads(body)["ref"]
    latest = json.loads(next(m.root.rglob("latest.json")).read_bytes())
    assert latest["seq"] == 8 and Path(latest["uri"]).read_bytes() == b"8"
    assert request(m, h, "PUT", "out/checkpoint/8?seq=8", b"changed")[0] == 400
    assert len(m.db.rows("SELECT * FROM artifacts WHERE kind='checkpoint'")) == 2


def test_rolling_retention_keeps_referenced_versions(scoped):
    m, t, h, _ = scoped
    for seq in range(1, 7):
        status, body = request(m, h, "PUT", f"out/checkpoint/{seq}?seq={seq}", b"data")
        assert status == 200
        if seq == 1:
            with m.db.transaction() as c:
                c.execute(
                    "UPDATE artifacts SET pinned=1 WHERE artifact_ref=?", (json.loads(body)["ref"],)
                )
    rows = m.db.rows("SELECT seq,uri FROM artifacts WHERE kind='checkpoint' ORDER BY seq")
    assert [r["seq"] for r in rows] == [1, 4, 5, 6]
    assert all(Path(r["uri"]).exists() for r in rows)
    assert not list(m.root.rglob("checkpoint/2/2"))
    m.create_grant(Grant("other", ("mock",), budgets={"CU": Budget()}))
    with pytest.raises(ReadOnlyViolationError):
        m.submit("other", TaskSpec(("test",), resume_from=m.status(t["run"])["checkpoint"]))


def test_mlo11_progress_no_total_wall(monkeypatch):
    now = 0
    monkeypatch.setattr("ml_orch_v2.proxy.time.monotonic", lambda: now)
    p = Progress(120)
    for i in range(1, 11):
        now += 100
        p.on_ack(i)
    now += 90
    p.on_ack(10)
    p.on_ack(1)
    now += 31
    with pytest.raises(TimeoutError):
        p.on_ack(11)


def test_mlo11_latest_pending_only(tmp_path):
    calls = []
    started = threading.Event()
    unblock = threading.Event()

    def upload(seq, path):
        calls.append(seq)
        started.set()
        assert unblock.wait(3)

    queue = node_agent.Checkpoints(upload)
    queue.offer(1, tmp_path)
    assert started.wait(1)
    for seq in (2, 3, 9, 4):
        queue.offer(seq, tmp_path)
    assert calls == [1] and queue.pending == (9, tmp_path)
    unblock.set()
    queue.finish()
    assert calls == [1, 9]


def test_mlo02_09_fadvise(monkeypatch):
    calls = []
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    monkeypatch.setattr(os, "posix_fadvise", lambda *a: calls.append(a), raising=False)
    node_agent.evict(10, 16 * 1024**2)
    node_agent.evict(11, 16 * 1024**2 + 1)
    assert calls == [(11, 0, 0, 4)]


def test_mlo02_09_cgroup(tmp_path):
    assert node_agent.telemetry(tmp_path) == {}
    (tmp_path / "memory.current").write_text("4096")
    (tmp_path / "memory.stat").write_text("anon 1\nshmem 2\nfile 3\nfile_dirty 4\ninactive_file 5")
    (tmp_path / "memory.events").write_text("high 1\noom 2\noom_kill 3")
    assert node_agent.telemetry(tmp_path) == {
        "current": 4096,
        "anon": 1,
        "shmem": 2,
        "file": 3,
        "file_dirty": 4,
        "oom": 2,
        "oom_kill": 3,
    }


def test_guard_prune_put_canonicalization(tmp_path):
    root = tmp_path / "managed"
    data = root / "dataset"
    data.mkdir(parents=True)
    (data / "only").write_bytes(b"precious")
    storage = GuardedStorage(LocalFSStorage(), str(root), [data.as_uri()])
    for path in [
        data.as_uri(),
        str(data / "child"),
        str(root / "ok/../dataset"),
        str(tmp_path / "elsewhere"),
        str(root),
    ]:
        with pytest.raises(ReadOnlyViolationError):
            storage.put(path, "output", 1, "file", [b"bad"])
        with pytest.raises(ReadOnlyViolationError):
            storage.prune(path, frozenset())
    for name in ("../dataset", "a/b", "..", "x:y"):
        with pytest.raises(ReadOnlyViolationError):
            storage.put(str(root / "run"), "output", 1, name, [b"x"])
    assert (data / "only").read_bytes() == b"precious"


def test_atomic_storage_pagination_pin_and_cache(tmp_path):
    s = LocalFSStorage()
    ns = str(tmp_path)
    with pytest.raises(ValueError, match="length mismatch"):
        s.put(ns, "checkpoint", 1, "ckpt", [b"short"], 10)
    assert not s.list_tree(ns)
    acks = []
    refs = [s.put(ns, "checkpoint", seq, "ckpt", [b"a", b"bc"], 3, acks.append) for seq in (1, 2, 3)]
    assert acks == [1, 3] * 3
    cache = TreeCache(s)
    assert cache.list_tree(ns) is cache.list_tree(ns)
    page = s.list(ns, limit=1)
    assert page.cursor and len(s.list(ns, cursor=page.cursor).objects) == 2
    assert s.prune(ns, frozenset([refs[0].uri])) == 1
    assert [Path(r.uri).exists() for r in refs] == [True, False, True]


def test_receipt_only_grace_and_telemetry(scoped):
    m, t, h, _ = scoped

    def move_deadline(age):
        now = time.time()
        with m.db.transaction() as c:
            c.execute("UPDATE device_leases SET create_by=?,stop_by=?", (now - 60, now - age))

    receipt = b'{"exit_code":5,"memory":{"oom_kill":2}}'
    move_deadline(10)
    for verb, path, data in (
        ("GET", "health", None),
        ("POST", "logs", b"{}"),
        ("POST", "heartbeat", b"{}"),
        ("PUT", "out/checkpoint/1?seq=1", b"x"),
    ):
        assert request(m, h, verb, path, data)[0] == 403
    assert request(m, h, "POST", "receipt", receipt)[0] == 200
    row = m.db.one("SELECT * FROM task_leases")
    assert json.loads(row["telemetry_json"]) == {"oom_kill": 2}
    move_deadline(31)
    assert request(m, h, "POST", "receipt", receipt)[0] == 403
    move_deadline(1)
    m.stop(t["run"])
    assert request(m, h, "POST", "receipt", receipt)[0] == 403


def test_receipt_preserves_heartbeat_when_memory_missing(scoped):
    m, _t, h, _ = scoped
    assert request(m, h, "POST", "heartbeat", b'{"oom":1}')[0] == 200
    assert request(m, h, "POST", "receipt", b'{"exit_code":0}')[0] == 200
    assert request(m, h, "POST", "heartbeat", b'{"oom":0}')[0] == 200
    assert json.loads(m.db.one("SELECT telemetry_json FROM task_leases")["telemetry_json"]) == {"oom": 1}


def test_superseded_checkpoint_never_returns_dangling_ref(scoped):
    m, t, h, _ = scoped
    for seq in (8, 9, 10, 2):
        status, body = request(m, h, "PUT", f"out/checkpoint/{seq}?seq={seq}", b"data")
        assert status == 200
        result = json.loads(body)
        if seq == 2:
            assert result == {"superseded": True}
        else:
            assert m.fetch(t["run"], result["ref"]) == b"data"
    assert json.loads(next(m.root.rglob("latest.json")).read_bytes())["seq"] == 10


@pytest.mark.parametrize("scheme", ["gdrive", "s3", "r2"])
def test_remote_storage_paths_and_guards(scheme):
    base = f"{scheme}://bucket"
    assert canonical(base + "/a//b/../c/") == base + "/a/c"
    s = GuardedStorage(LocalFSStorage(), base + "/runs", [base + "/runs/ro"])
    assert s.writable(base + "/runs/a/../ok") == base + "/runs/ok"
    for path in (
        base + "/runs/ro/data",
        base + "/runs/%2E%2e/inputs",
        base + "/runs-old",
        base + "2/runs",
    ):
        with pytest.raises(ReadOnlyViolationError):
            s.prune(path, frozenset())


def test_storage_id_and_remote_namespace(scoped, monkeypatch):
    m, t, h, _ = scoped
    monkeypatch.setattr(m.storage, "storage_id", "test-cloud")
    m.seal(m.root / "data/x", "code")
    with m.db.transaction() as c:
        c.execute("UPDATE grants SET managed_output_prefix='s3://bucket/runs'")
    put = m.storage.put

    def capture(ns, *args):
        assert ns == "s3://bucket/runs/" + t["task_lease"]
        return put(str(m.root / "managed"), *args)

    monkeypatch.setattr(m.storage, "put", capture)
    assert request(m, h, "POST", "receipt", b'{"exit_code":0}')[0] == 200
    assert {
        r["kind"] for r in m.db.rows("SELECT kind FROM artifacts WHERE storage_id='test-cloud'")
    } == {"code", "receipt"}


def test_latest_fsynced(tmp_path, monkeypatch):
    synced = []
    original = os.fsync

    def record(fd):
        synced.append(os.fstat(fd).st_size)
        original(fd)

    monkeypatch.setattr(os, "fsync", record)
    LocalFSStorage().put(str(tmp_path), "checkpoint", 1, "ckpt", [b"x"])
    assert synced == [1, (tmp_path / "latest.json").stat().st_size]


def test_output_retry_does_not_cross_stop_by(tmp_path, monkeypatch):
    from types import SimpleNamespace

    attempts = []
    now = 100.0

    def sleep(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(
        node_agent, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now, sleep=sleep)
    )

    class Disconnected(node_agent.Agent):
        def request(self, route, data, timeout):
            attempts.append(timeout)
            raise ConnectionResetError()

    agent = Disconnected({"task": {}, "stop_by": now + 0.05}, tmp_path)
    agent.deliver("out/output/answer?seq=1", tmp_path / "answer")
    assert attempts == pytest.approx([0.05]) and now <= agent.stop_by


def test_environment_preserves_ld_library_path_for_cuda(tmp_path, monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib64-nvidia")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/secret/key.json")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    env = node_agent.environment(tmp_path / "sb", {"MY_TOKEN": "nope", "SAFE_FLAG": "1"})
    assert env["LD_LIBRARY_PATH"] == "/usr/lib64-nvidia"
    assert env["SAFE_FLAG"] == "1"
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "MY_TOKEN" not in env
