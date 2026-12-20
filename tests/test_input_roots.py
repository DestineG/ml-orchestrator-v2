"""Batch metadata and real detached input staging, without cloud credentials."""

import hashlib
import json
import os
from http.server import BaseHTTPRequestHandler

import pytest
from test_detached_storage import endpoint
from test_e2e_chaos_stress import job, until

from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter, RcloneTransport
from ml_orch_v2.adapters.storage_http import HTTPStorageAdapter
from ml_orch_v2.adapters.storage_local import LocalFSStorage
from ml_orch_v2.agent.node_agent import input_modes, input_path
from ml_orch_v2.master import GRANT, LocalMaster
from ml_orch_v2.protocols import GuardedStorage
from ml_orch_v2.types import Grant, ObjectMeta, OrchError, ReadOnlyViolationError, TaskSpec
from ml_orch_v2.workflow import WorkflowEngine


class DriveListing(RcloneTransport):
    def __init__(self, count):
        self.calls = []
        self.rows = [
            {
                "Path": f"{name}/manifest.json",
                "Size": len(name),
                "ID": name,
                "Hashes": {
                    "MD5": hashlib.md5(name.encode()).hexdigest(),
                    "SHA-256": hashlib.sha256(name.encode()).hexdigest(),
                },
            }
            for name in ("a", "b", *(str(i) for i in range(2, count)))
        ]

    def call(self, *args):
        self.calls.append(args)
        assert args == ("lsjson", "-R", "--files-only", "--hash", "research:dataset")
        return json.dumps(self.rows).encode()

    def token(self, remote, min_ttl_s=1800):
        assert remote == "research"
        return "temporary", 4102444800


def test_243_files_one_listing_one_transaction(tmp_path, monkeypatch):
    transport = DriveListing(243)
    drive = GDriveAdapter(transport, root="gdrive://research/")
    m = LocalMaster(tmp_path, storage=drive)
    root = "gdrive://research/dataset"
    m.create_grant(Grant("g", readonly_roots=(root,)))
    statements = []
    connect = m.db.connect

    def traced():
        conn = connect()
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(m.db, "connect", traced)
    data = job(input_roots=[root, root + "/"])
    spec = TaskSpec.parse(m.prepare(data, "g"))
    assert statements.count("BEGIN IMMEDIATE") == statements.count("COMMIT") == 1
    assert len(spec.inputs) == len(set(spec.inputs)) == 243
    files = m.files(m.db.one(GRANT, "g"), spec)
    assert len(files) == 243 and len(transport.calls) == 1
    for item in files:
        name = item["file_id"]
        assert item["relpath"] == f"dataset/{name}/manifest.json"
        assert item["sha256"] == hashlib.sha256(name.encode()).hexdigest()
        assert item["md5"] == hashlib.md5(name.encode()).hexdigest()
    transport.rows.reverse()
    assert m.prepare(data, "g")["inputs"] == spec.inputs
    assert m.db.one("SELECT count(*) AS n FROM artifacts")["n"] == 243


SCRIPT = """import os
from pathlib import Path
root=Path(os.environ['ML_INPUT_DIR'])
for name in ('a','b'):
    p=root/'dataset'/name/'manifest.json'
    assert p.read_text()==name
    assert not (p.stat().st_mode & 0o222)
    if os.name!='nt':
        for d in (root,root/'dataset',p.parent):
            assert d.stat().st_mode & 0o777 == 0o555
assert not (root/'manifest.json').exists()
"""


@pytest.mark.parametrize("driver", ["posix", "http", "gdrive"])
def test_shared_workflow_tree_staged_and_removed(tmp_path, http_root, driver, monkeypatch):
    reads = []

    class Drive(BaseHTTPRequestHandler):
        def do_GET(self):
            name = self.path.split("?")[0].split("/")[-1]
            reads.append(name)
            self.send_response(200)
            self.send_header("Content-Length", str(len(name)))
            self.end_headers()
            self.wfile.write(name.encode())

    for name in ("a", "b"):
        folder = tmp_path / "bucket/dataset" / name
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(name)
    transport = DriveListing(2)
    with endpoint(Drive) as base:
        storage = {
            "posix": LocalFSStorage("data", str(tmp_path / "bucket")),
            "http": HTTPStorageAdapter(http_root, "data"),
            "gdrive": GDriveAdapter(
                transport, storage_id="data", root="gdrive://research/", api_base=base
            ),
        }[driver]
        calls = []
        listing = storage.list_tree

        def counted(root):
            calls.append(root)
            return listing(root)

        monkeypatch.setattr(storage, "list_tree", counted)
        monkeypatch.setattr(storage, "seal", lambda *_: pytest.fail("per-file seal"))
        monkeypatch.setattr(storage, "stat", lambda *_: pytest.fail("per-file stat"))
        m = LocalMaster(tmp_path, storage=storage, poll_interval_s=0.03)
        root = "store://data/dataset"
        m.create_grant(Grant("g", readonly_roots=(root,)))
        engine = WorkflowEngine(m)
        spec = job(SCRIPT, input_roots=[root])
        wf = engine.create("tree", "g", {"first": spec, "second": spec | {"deps": ["first"]}})
        assert wf["nodes"]["first"]["spec"]["input_roots"] == [root]
        assert wf["nodes"]["first"]["spec"]["inputs"] == []
        engine.patch("tree", "second", {"duration_s": 28})
        assert len(calls) == 1 and not reads
        rows = m.db.rows("SELECT * FROM artifacts WHERE kind='dataset'")
        assert len(rows) == 2 and all(row["sha256"] for row in rows)
        done = engine.watch("tree", interval=0.04)
        assert done["status"] == "succeeded"
        assert len(calls) == 1
        if driver == "gdrive":
            assert len(transport.calls) == 1 and sorted(reads) == ["a", "a", "b", "b"]
        slots = m.compute["local"].root
        until(lambda: len(list(slots.glob("*/*/clean"))) == 2)
        assert not list(slots.rglob("sandbox"))
        assert m.db.one("SELECT count(*) n FROM artifacts WHERE pinned=1 AND kind='dataset'")["n"] == 2


def test_direct_task_and_legacy_single_input(tmp_path):
    root = tmp_path / "dataset"
    for name in ("a", "b"):
        (root / name).mkdir(parents=True)
        (root / name / "manifest.json").write_text(name)
    m = LocalMaster(tmp_path, poll_interval_s=0.03)
    m.create_grant(Grant("g", readonly_roots=(str(root),)))
    ref = m.seal(root / "a/manifest.json", "dataset")
    script = SCRIPT.replace(
        "assert not (root/'manifest.json').exists()", "assert (root/'manifest.json').read_text()=='a'"
    )
    spec = TaskSpec.parse(job(script, inputs=[ref], input_roots=[str(root)]))
    assert spec.input_roots == (str(root),)
    run = m.submit("g", spec)
    assert m.wait(run["run"])["task_result"] == "succeeded"


def test_validate_all_roots_before_io(tmp_path, monkeypatch):
    m = LocalMaster(tmp_path)
    root = tmp_path / "allowed"
    m.create_grant(Grant("g", readonly_roots=(str(root),)))
    monkeypatch.setattr(m.storage, "list_tree", lambda *_: pytest.fail("unexpected listing"))
    spec = job(input_roots=[str(root), str(root / "../allowed-elsewhere")])
    with pytest.raises(ReadOnlyViolationError):
        m.prepare(spec, "g")
    with pytest.raises(ReadOnlyViolationError):
        WorkflowEngine(m).create("tree", "g", {"n": spec})
    with pytest.raises(ReadOnlyViolationError):
        m.submit("g", TaskSpec.parse(spec))


@pytest.mark.parametrize(
    "bad", ["../x", "a/../../x", "/x", "a//x", "a/./x", r"..\x", "C:/x", "x:stream", "x/", ""]
)
def test_untrusted_listing_and_agent_reject_traversal(tmp_path, bad):
    t = DriveListing(2)
    t.rows[-1]["Path"] = bad
    m = LocalMaster(tmp_path, storage=GDriveAdapter(t, root="gdrive://research/"))
    root = "gdrive://research/dataset"
    m.create_grant(Grant("g", readonly_roots=(root,)))
    with pytest.raises(ReadOnlyViolationError):
        m.prepare(job(input_roots=[root]), "g")
    assert not m.db.rows("SELECT * FROM artifacts")
    with pytest.raises(ValueError):
        input_path(tmp_path, {"dir": "inputs", "relpath": bad})
    assert not (tmp_path / "inputs").exists()


def test_untrusted_metadata_and_casefold_collision(tmp_path, monkeypatch):
    m = LocalMaster(tmp_path)
    root = tmp_path / "data"
    m.create_grant(Grant("g", readonly_roots=(str(root),)))
    rows = [ObjectMeta(str(root / "a/x"), 1, "aa"), ObjectMeta(str(root / "A/X"), 1)]
    monkeypatch.setattr(m.storages["local"], "list_tree", lambda _: rows)
    with pytest.raises(ValueError, match="verifiable"):
        m.prepare(job(input_roots=[str(root)]), "g")
    assert not m.db.rows("SELECT * FROM artifacts")
    rows[-1] = ObjectMeta(str(root / "A/X"), 1, "bb")
    spec = TaskSpec.parse(m.prepare(job(input_roots=[str(root)]), "g"))
    with pytest.raises(OrchError, match="duplicate input path"):
        m.submit("g", spec)
    rows[-1] = ObjectMeta(str(tmp_path / "outside"), 1, "aa")
    with pytest.raises(ReadOnlyViolationError):
        m.prepare(job(input_roots=[str(root)]), "g")


def test_agent_directory_permissions_and_link_boundary(tmp_path):
    path = input_path(tmp_path, {"dir": "inputs", "relpath": "data/a/b/c"})
    for mode in (0o555, 0o755):
        input_modes(tmp_path, mode)
        for folder in (tmp_path / "inputs", path.parent.parent, path.parent):
            assert bool(folder.stat().st_mode & 0o200) == bool(mode & 0o200)
    outside = tmp_path / "outside"
    outside.mkdir()
    link = tmp_path / "inputs/link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        return
    with pytest.raises(ValueError):
        input_path(tmp_path, {"dir": "inputs", "relpath": "link/sub/file"})
    assert not (outside / "sub").exists()


@pytest.mark.skipif(os.name != "nt", reason="NTFS path resolution")
def test_parent_created_during_windows_path_resolution(tmp_path, monkeypatch):
    import ntpath

    get_final = getattr(ntpath, "_getfinalpathname", None)
    if get_final is None:
        pytest.skip("requires CPython's Windows realpath implementation")
    guard = GuardedStorage(LocalFSStorage(), str(tmp_path))
    path = tmp_path / "just-created/terminal.json"

    def resolving(value):
        try:
            return get_final(value)
        except FileNotFoundError:
            if value == str(path) and not path.parent.exists():
                path.parent.mkdir()
            raise

    monkeypatch.setattr(ntpath, "_getfinalpathname", resolving)
    assert guard.writable(str(path)) == str(path)
    assert path.parent.exists()
    with pytest.raises(ReadOnlyViolationError):
        guard.writable(str(tmp_path.parent / "outside"))


def test_patch_refreshes_only_explicit_roots(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "one").write_bytes(b"a")
    m = LocalMaster(tmp_path)
    m.create_grant(Grant("g", readonly_roots=(str(root),)))
    wf = WorkflowEngine(m)
    spec = job(input_roots=[str(root)])
    wf.create("wf", "g", {"a": spec, "b": spec})
    (root / "two").write_bytes(b"b")
    nodes = wf.patch("wf", "a", {"input_roots": [str(root)]})["nodes"]
    assert len(nodes["a"]["spec"]["tree_refs"]) == 2
    assert len(nodes["b"]["spec"]["tree_refs"]) == 1
    with pytest.raises(ReadOnlyViolationError):
        wf.patch("wf", "a", {"input_roots": [str(tmp_path)]})
    assert wf.show("wf")["nodes"] == nodes
