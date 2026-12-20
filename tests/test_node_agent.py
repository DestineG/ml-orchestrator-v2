import os
import threading

import pytest

from ml_orch_v2.adapters.storage_local import LocalFSStorage
from ml_orch_v2.agent import node_agent
from ml_orch_v2.protocols import GuardedStorage, canonical, component
from ml_orch_v2.types import ReadOnlyViolationError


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
            storage.put_small(path, b"bad")
        with pytest.raises(ReadOnlyViolationError):
            storage.prune(path, frozenset())
    for name in ("../dataset", "a/b", "..", "x:y"):
        with pytest.raises(ReadOnlyViolationError):
            component(name)
    assert (data / "only").read_bytes() == b"precious"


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
