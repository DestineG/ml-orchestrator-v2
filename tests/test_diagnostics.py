"""Exercise process boundaries and real storage receipts without provider accounts."""

import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler
from io import BytesIO
from threading import Barrier

import pytest
from test_detached_storage import endpoint
from test_e2e_chaos_stress import job, publish
from test_p0p1_recovery import Device

from ml_orch_v2 import diagnostics, mcp
from ml_orch_v2.adapters import storage_gdrive
from ml_orch_v2.adapters.remote import invoke, run
from ml_orch_v2.adapters.storage_gdrive import RcloneTransport
from ml_orch_v2.agent import node_agent
from ml_orch_v2.diagnostics import LEVELS, Diagnostics
from ml_orch_v2.master import DEV, TASK, LocalMaster
from ml_orch_v2.observations import sync
from ml_orch_v2.types import Budget, Grant, TaskSpec

FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SECRET = "private-sentinel-123"


def process(argv, stdin=None):
    result = subprocess.run(
        argv, input=stdin, text=True, capture_output=True, timeout=25, check=True, creationflags=FLAGS
    )
    assert not result.stderr
    return result.stdout


@pytest.mark.parametrize("capture", LEVELS)
def test_capture_levels(tmp_path, capture):
    d = Diagnostics(tmp_path, {}, capture.lower())
    for severity in LEVELS:
        d.emit("plan", severity)
    assert [r["level"] for r in d.records()] == list(LEVELS[1 : LEVELS.index(capture) + 1])
    assert d.directory.exists() == (capture != "OFF")
    if os.name != "nt" and capture != "OFF":
        assert d.directory.stat().st_mode & 0o777 == 0o700
        assert d.file(0).stat().st_mode & 0o777 == 0o600


def test_precedence_concurrent_mcp_and_hash(tmp_path, monkeypatch):
    monkeypatch.delenv("ML_ORCH_DIAG_LEVEL", raising=False)
    assert LocalMaster(tmp_path).diag.capture_level == "INFO"
    (tmp_path / "targets.toml").write_text('[diagnostics]\nlevel="warn"\nmax_file_mib=1\nbackup_count=2')
    base = LocalMaster(tmp_path).diag
    assert (base.capture_level, base.max_bytes, base.backups) == ("WARN", 1 << 20, 2)
    monkeypatch.setenv("ML_ORCH_DIAG_LEVEL", "error")
    backend = Device(tmp_path / "slots")
    m = LocalMaster(tmp_path, {"mock": backend})
    assert m.diag.capture_level == "ERROR"
    assert LocalMaster(tmp_path, diag_level="off").diag.capture_level == "OFF"
    m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
    seen = {}
    ensure = backend.ensure
    barrier = Barrier(2, timeout=8)

    def record(did, spec, *args):
        barrier.wait()
        seen[spec.task.command[0]] = (spec.diag_level, m.diag.capture_level)
        return ensure(did, spec, *args)

    monkeypatch.setattr(backend, "ensure", record)

    def submit(key, capture):
        response = mcp.call(
            m,
            "run_submit",
            {"grant_id": "g", "spec": {"command": [key]}, "key": key, "diag_level": capture},
        )
        return response["structuredContent"]["data"]["run"]

    with ThreadPoolExecutor(2) as workers:
        first, second = workers.map(submit, ["a", "b"], ["debug", "off"])
    assert seen == {"a": ("debug", "DEBUG"), "b": ("off", "OFF")}
    assert m.diag.capture_level == "ERROR"
    for key, r, capture in [("a", first, "DEBUG"), ("b", second, "OFF")]:
        original = m.db.one(TASK, r)
        assert submit(key, "warn") == r
        assert m.db.one(TASK, r)["request_hash"] == original["request_hash"]
        assert "diag_level" not in original["spec_json"]
        assert m.diagnose(r)["capture_level"] == capture
        m.stop(r)
    assert "diag_level" in mcp.schema("wf_create")["properties"]


def test_source_whitelist_and_external_process_boundaries(tmp_path):
    d = Diagnostics(tmp_path, {}, "debug")
    url = "https://example.invalid/upload?token=" + SECRET
    d.emit(url)
    d.emit(
        "seal",
        argv=[SECRET],
        stdin=SECRET,
        env={"TOKEN": SECRET},
        stdout=SECRET,
        stderr=SECRET,
        access_plan={"Authorization": SECRET},
        url=url,
        cookie=SECRET,
        trace_id=url,
        run=SECRET,
        error_code=SECRET,
        action=url,
        duration_ms=SECRET,
        files=2,
        transfer={"retry_bytes": 3, "bytes": SECRET},
        checkpoint={"committed": url},
        http={url: 4},
        black_box=[{"op": url, "rc": SECRET, "argv": SECRET}],
    )
    with d.scope():
        for op in ("colab", "ssh", "sbatch", "squeue", "scancel"):
            completed = invoke(
                op,
                run,
                [sys.executable, "-c", f"import sys; print('{SECRET}',file=sys.stderr);sys.exit(2)"],
                input=SECRET,
                timeout=5,
            )
            assert SECRET in completed.stderr
        with pytest.raises(OSError):
            RcloneTransport((sys.executable, "-c", f"raise SystemExit('{SECRET}')")).call("about", url)
        with pytest.raises(OSError), diagnostics.span("oauth"):
            raise OSError(SECRET)
    raw = d.file(0).read_text()
    assert SECRET not in raw and "https:" not in raw and "Authorization" not in raw
    rows = [json.loads(line) for line in raw.splitlines()]
    assert rows[0]["files"] == 2 and rows[0]["transfer"] == {"retry_bytes": 3}
    assert rows[1]["rc"] == 2 and rows[1]["error_code"] == "EXIT"
    assert [r["op"] for r in rows[1:]] == [
        "colab",
        "ssh",
        "sbatch",
        "squeue",
        "scancel",
        "rclone",
        "oauth",
    ]
    assert all(r["duration_ms"] >= 0 and r["level"] == "ERROR" for r in rows[1:])


def test_cross_process_rollover(tmp_path):
    code = """from ml_orch_v2.diagnostics import Diagnostics
from pathlib import Path
import sys,time
root=Path(sys.argv[1])
d=Diagnostics(root,{"max_file_mib":0.001,"backup_count":3},"INFO")
(root/sys.argv[2]).touch()
while not (root/"go").exists(): time.sleep(.005)
for i in range(150):
    d.emit("dispatch",seq=i,attempt=int(sys.argv[2]))
    time.sleep(.001)
print(d.dropped_events)
"""
    with ThreadPoolExecutor(4) as pool:
        jobs = [
            pool.submit(process, [sys.executable, "-c", code, str(tmp_path), str(i)]) for i in range(4)
        ]
        end = time.monotonic() + 8
        while time.monotonic() < end and not all((tmp_path / str(i)).exists() for i in range(4)):
            time.sleep(0.01)
        (tmp_path / "go").touch()
        assert sum(int(f.result()) for f in jobs) < 600
    logs = list((tmp_path / "diag").glob("orch.jsonl*"))
    assert len(logs) == 4
    for path in logs:
        assert 0 < path.stat().st_size <= 1048
        assert all(json.loads(line)["op"] == "dispatch" for line in path.read_bytes().splitlines())


def test_fail_open_busy_lock_serialization_and_release(tmp_path, monkeypatch):
    backend = Device(tmp_path / "slots")
    m = LocalMaster(tmp_path, {"mock": backend}, diag_level="debug")
    m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
    t = m.submit("g", TaskSpec(("train",)))
    d = m.diag
    with (d.directory / ".lock").open("r+b") as f:
        node_agent.lock_agent(f.fileno())
        start = time.monotonic()
        assert m.release(t["device_lease"])
        assert time.monotonic() - start < 1
    assert d.dropped_events >= 1
    count = d.dropped_events
    with monkeypatch.context() as patch:

        def broken(*args, **kwargs):
            raise ValueError(SECRET)

        patch.setattr(diagnostics.json, "dumps", broken)
        d.emit("seal")
    assert d.dropped_events == count + 1
    d.directory = tmp_path / "state.db"
    d.emit("dispatch")
    assert d.dropped_events == count + 2
    assert m.diagnose(t["run"])["dropped_events"] >= 2


def test_node_budget_black_box_and_tail_priority(tmp_path, monkeypatch):
    dest = tmp_path / "destination"
    a = node_agent.Agent(
        {
            "task": {},
            "stop_by": time.time() + 30,
            "fence": "d:1:t",
            "access_plan": {"stores": [{"driver": "posix", "namespace": str(dest)}]},
        },
        tmp_path,
    )
    a.tail = b"training" * 9000
    for i in range(50):
        a.box.append({"op": "download", "rc": i})

    def document(name):
        a.publish(name, exit_code=1)
        return json.loads((dest / (name + ".json")).read_bytes())

    status = document("status")
    terminal = document("terminal")
    assert "black_box" not in status["diag"]
    assert [row["rc"] for row in terminal["diag"]["black_box"]] == list(range(34, 50))
    assert terminal["diag"]["diag_seq"] > status["diag"]["diag_seq"]
    for name, body, budget in [("status", status, 1024), ("terminal", terminal, 4096)]:
        assert len(json.dumps(body["diag"]).encode()) <= budget
        for bad in ("x" * 5000, object()):
            with monkeypatch.context() as patch:
                patch.setattr(a, "summary", lambda *_, bad=bad: {"bad": bad})
                unadorned = document(name)
                assert "diag" not in unadorned and unadorned["tail"] == body["tail"]
    a.level = "off"
    assert "diag" not in document("terminal")


def test_real_failure_black_box_and_transfer(tmp_path, http_root):
    (tmp_path / "bucket/input").write_bytes(b"abc")
    m = LocalMaster(tmp_path, diag_level="info", poll_interval_s=0.03)
    m.create_grant(Grant("g", readonly_roots=(http_root + "/input",)))
    raw = job(f"print('{SECRET}');raise SystemExit(19)", inputs=[http_root + "/input"])
    task = m.submit("g", TaskSpec.parse(m.prepare(raw, "g")))
    run = task["run"]
    assert m.wait(run)["exit_code"] == 19
    data = m.diagnose(run, min_level="error")
    assert not data["diagnostic_gap"] and data["transfer"]["download_bytes"] == 3
    assert data["http"]["success"] == 1 and data["phases_ms"]["run"] > 0
    assert data["records"][-1]["black_box"][-1]["rc"] == 19
    assert SECRET not in m.diag.file(0).read_text()
    assert m.diagnose(run, limit=1)["truncated"]


def test_fence_sequence_freshness_and_untrusted_metrics(tmp_path):
    class Capture(Device):
        def ensure(self, did, spec, *args):
            self.assignment = spec
            return super().ensure(did, spec, *args)

    backend = Capture(tmp_path / "slots")
    m = LocalMaster(tmp_path, {"mock": backend}, diag_level="info")
    m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}))
    t = m.submit("g", TaskSpec(("train",)))
    s = backend.assignment
    d = m.db.one(DEV, t["device_lease"])
    sample = {
        "diag_seq": 2,
        "run": SECRET,
        "transfer": {"retries": 4, "url": SECRET},
        "black_box": [{"op": "http", "error_code": SECRET, "bytes": SECRET, "stderr": SECRET}],
    }

    def write(seq, ts, fence=s.fence):
        publish(s, "status", ts=ts, fence=fence, diag=sample | {"diag_seq": seq})
        sync(m.db, m.storage, d, m.diag)

    write(1, 1, s.fence.replace(":1:", ":0:"))
    write(2, 10)
    write(3, 9)
    write(2, 11)
    write(1, 12)
    publish(s, "status", ts=13, diag=sample | {"diag_seq": 3})
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: sync(m.db, m.storage, d, m.diag), range(4)))
    failed = sample | {"diag_seq": 4}
    publish(s, "terminal", ts=15, exit_code=1, diag=failed, outputs=[{"name": "invalid"}])
    with pytest.raises(ValueError):
        sync(m.db, m.storage, d, m.diag)
    assert [r["diag_seq"] for r in m.diagnose(t["run"], op="status")["records"]] == [2, 3]
    assert m.diagnose(t["run"], op="terminal")["records"] == []
    assert SECRET not in m.diag.file(0).read_text()
    assert m.diagnose(t["run"])["retries"] == 4
    m.stop(t["run"])


def test_cli_mcp_json_local_only_and_gap(tmp_path, monkeypatch):
    monkeypatch.setenv("ML_ORCH_DIAG_LEVEL", "off")
    prefix = ["ml-orch-v2", "--root", str(tmp_path), "--json", "--diag-level", "DEBUG"]

    def cli(*args):
        out = process([*prefix, *args])
        assert len(out.splitlines()) == 1
        return json.loads(out)["data"]

    cli("grant", "create", "g")
    run = cli("run", "submit", "g", json.dumps(job()))["run"]
    info = cli("diagnose", run, "--op", "release", "--limit", "1")
    assert info["capture_level"] == "DEBUG" and not info["diagnostic_gap"]
    assert info["records"][0]["release_confirm_ms"] >= 0
    backend = Device(tmp_path / "mock")
    m = LocalMaster(tmp_path, {"mock": backend}, diag_level="info")
    m.create_grant(Grant("mock", ("mock",), budgets={"CU": Budget()}))
    task = m.submit("mock", TaskSpec(("train",)))
    did = task["device_lease"]
    before = m.db.one(DEV, did)
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "diagnose",
                "arguments": {"run": task["run"], "min_level": "INFO", "op": "dispatch", "limit": 1},
            },
        },
    ]
    out = process(
        ["ml-orch-v2-mcp", "--root", str(tmp_path)], "".join(json.dumps(r) + "\n" for r in lines)
    )
    assert len(out.splitlines()) == 2
    result = json.loads(out.splitlines()[1])["result"]["structuredContent"]["data"]
    assert result["diagnostic_gap"] and result["records"][0]["op"] == "dispatch"
    assert cli("diagnose", task["run"], "--min-level", "error")["diagnostic_gap"]
    assert m.db.one(DEV, did) == before
    m.stop(task["run"])


def test_retry_tallies_without_extra_requests(tmp_path):
    calls = []

    class Dataset(BaseHTTPRequestHandler):
        def do_HEAD(self):
            calls.append(self.command)
            self.send_response(200)
            self.send_header("Content-Length", "3")
            self.send_header("X-Checksum-Sha256", hashlib.sha256(b"abc").hexdigest())
            self.end_headers()

        def do_GET(self):
            calls.append(self.command)
            if calls.count("GET") == 1:
                self.send_error(503)
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"abc")

    with endpoint(Dataset) as base:
        m = LocalMaster(tmp_path, diag_level="debug", poll_interval_s=0.04)
        m.create_grant(Grant("g", readonly_roots=(base,)))
        code = """import os,pathlib
p=pathlib.Path(os.environ['ML_INPUT_DIR'])/'data'
assert p.read_bytes()==b'abc'
(pathlib.Path(os.environ['ML_CKPT_DIR'])/'ready/1').write_bytes(b'state')
(pathlib.Path(os.environ['ML_OUTPUT_DIR'])/'answer').write_bytes(b'42')
"""
        raw = job(code, inputs=[base + "/data"], required_outputs=["answer"])
        with m.diag.scope():
            task = m.submit("g", TaskSpec.parse(m.prepare(raw, "g")))
        done = m.wait(task["run"])
    assert calls == ["HEAD", "GET", "GET"]
    assert done["task_result"] == "succeeded"
    report = m.diagnose(task["run"])
    assert report["transfer"]["upload_bytes"] == 7
    assert report["http"] == {"server": 1, "success": 1}
    assert report["retries"] == 1
    assert report["checkpoint"]["committed"] == 1
    assert report["transfer"]["goodput_mib_s"] >= 0
    assert {r["op"] for r in report["records"]} >= {
        "seal",
        "plan",
        "admit",
        "dispatch",
        "reconcile",
        "terminal",
        "release",
    }
    assert not m.diagnose(task["run"], limit=0)["records"]


def test_oauth_telemetry_contains_no_request_or_response(tmp_path, monkeypatch):
    d = Diagnostics(tmp_path, {}, "INFO")
    transport = RcloneTransport()
    config = {
        "client_id": SECRET,
        "client_secret": SECRET,
        "token": {"expiry": "2001-01-01T00:00:00Z", "refresh_token": SECRET},
    }
    monkeypatch.setattr(transport, "call", lambda *_: json.dumps({"lab": config}).encode())

    def exchange(*args):
        assert SECRET.encode() in args[4]
        return BytesIO(json.dumps({"access_token": SECRET, "expires_in": 3600}).encode())

    monkeypatch.setattr(storage_gdrive, "request", exchange)
    with d.scope():
        assert transport.token("lab")[0] == SECRET
    (row,) = d.records()
    assert row["op"] == "oauth" and row["rc"] == 0 and row["duration_ms"] >= 0
    assert SECRET not in d.file(0).read_text() and "https://" not in d.file(0).read_text()


def test_full_disk_and_malformed_records(tmp_path, monkeypatch):
    d = Diagnostics(tmp_path, {}, "INFO")
    d.emit("plan")
    original = os.open

    def full(path, *args):
        if path == d.file(0):
            raise OSError(28, SECRET)
        return original(path, *args)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", full)
        d.emit("admit")
    assert d.dropped_events == 1
    with d.file(0).open("ab") as f:
        f.write(b"{invalid\n\xff\n")
    d.emit("dispatch")
    assert [r["op"] for r in d.records()] == ["plan", "dispatch"]
    assert SECRET not in d.file(0).read_text(errors="ignore")
