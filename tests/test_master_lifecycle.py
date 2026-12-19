import http.client
import json
import subprocess
import sys
import time
from contextlib import closing
from urllib.parse import urlsplit

import pytest

from ml_orch_v2.master import DEV, TASK, LocalMaster
from ml_orch_v2.types import Grant, OrchError, ReadOnlyViolationError, StaleLease, TaskSpec


def task(script, **kw):
    return TaskSpec((sys.executable, "-c", script), duration_s=15, **kw)


@pytest.fixture
def master(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g", readonly_roots=(str(data),)))
        yield m
        for device in m.leases():
            m.release(device["device_lease_id"])


def run(m, spec):
    return m.wait(m.submit("g", spec)["run"])


def test_environment_readonly_and_required_output(master, monkeypatch):
    monkeypatch.setenv("STORAGE_SECRET", "never-copy")
    monkeypatch.setenv("ML_TOKEN", "no")
    path = master.root / "data/input.bin"
    path.write_bytes(b"file")
    result = run(
        master,
        task(
            """
import os,pathlib
env=os.environ
assert 'STORAGE_SECRET' not in env
assert len([k for k in env if k.startswith("ML_")])==7
assert env["ML_WORK_DIR"]==env["TMPDIR"]==os.getcwd()
for key in ("CODE","INPUT","RESUME"):
    p=pathlib.Path(env["ML_"+key+"_DIR"])
    assert p.is_dir()
    if os.name!="nt": assert p.stat().st_mode&0o777==0o555
x=pathlib.Path(env["ML_INPUT_DIR"])/"input.bin"
assert not x.stat().st_mode&0o222
(pathlib.Path(env["ML_OUTPUT_DIR"])/"answer").write_bytes(x.read_bytes())
print("password=private")
""",
            inputs=(master.seal(path, "dataset"),),
            required_outputs=("answer",),
        ),
    )
    assert result["task_result"] == "succeeded" and result["device_released"]
    assert master.fetch(result["run"], result["outputs"]["answer"]) == b"file"
    receipt = json.loads(master.fetch(result["run"], result["receipt"]))
    assert "private" not in receipt["tail"] and "[REDACTED]" in receipt["tail"]
    assert not list(master.root.rglob("sandbox"))


def test_no_warm_slot_with_missing_output(master):
    result = run(master, task("pass", required_outputs=("missing",), keep_warm_s=10))
    assert result["reason"] == "MISSING_OUTPUT" and result["device_released"]


def test_hotfix_resume_different_code(master):
    script = master.root / "data/train.py"
    script.write_text(
        "import os,pathlib; (pathlib.Path(os.environ['ML_CKPT_DIR'])/'ready/7').write_bytes(b'saved'); raise SystemExit(2)"
    )
    code = "import os,runpy;runpy.run_path(os.path.join(os.environ['ML_CODE_DIR'],'train.py'))"
    first = run(master, task(code, code=master.seal(script, "code")))
    assert first["task_result"] == "failed" and first["checkpoint"]
    script.write_text(
        "import os,pathlib; print((pathlib.Path(os.environ['ML_RESUME_DIR'])/'7').read_text())"
    )
    new = master.resume(first["run"], code=master.seal(script, "code"))
    second = master.wait(new["run"])
    assert second["task_result"] == "succeeded"
    assert json.loads(master.fetch(second["run"], second["receipt"]))["tail"].strip() == "saved"
    assert master.db.one(TASK, second["run"])["parent_run_id"] == first["run"]
    assert master.db.one("SELECT pinned FROM artifacts WHERE artifact_ref=?", first["checkpoint"])[
        "pinned"
    ]


def test_warm_handoff_generation_and_stale_http_403(master, monkeypatch):
    provider = master.compute["local"]
    ensure = provider.ensure
    assignments = []

    def capture(d, s, *args):
        if assignments:
            # Another master can see generation 1's clean slot before gen 2 starts.
            with closing(LocalMaster(master.root)) as peer:
                peer.reconcile()
                assert peer.leases()[0]["phase"] == "acquiring"
        assignments.append(s)
        return ensure(d, s, *args)

    monkeypatch.setattr(provider, "ensure", capture)
    first = run(master, task("pass", keep_warm_s=12))
    did = first["device_lease"]
    assert not first["device_released"]
    before = master.db.one(DEV, did)
    master.create_grant(Grant("other"))
    with pytest.raises(StaleLease):
        master.submit("other", task("pass"), reuse_device=did)
    second = master.submit("g", task("import time;time.sleep(0.7)"), reuse_device=did)
    assert second["generation"] == 2 and len(master.leases()) == 1
    assert master.db.one(DEV, did)["stop_by"] == before["stop_by"]
    with pytest.raises(StaleLease):
        master.stop(first["run"])
    old = assignments[0]
    conn = http.client.HTTPConnection(urlsplit(old.proxy_url).netloc, timeout=3)
    conn.request(
        "PUT",
        "/v1/out/checkpoint/1?seq=1",
        b"stale",
        {"Authorization": "Bearer " + old.token, "X-Lease-Fence": old.fence},
    )
    assert conn.getresponse().status == 403
    conn.close()
    assert master.wait(second["run"])["task_result"] == "succeeded"


def test_expire_warm_and_invalid_inputs(master):
    with pytest.raises(OrchError):
        master.submit("g", task("pass", keep_warm_s=901))
    with pytest.raises(ReadOnlyViolationError):
        master.submit("g", task("pass", inputs=(master.seal(master.root / "state.db", "dataset"),)))
    first = run(master, task("pass", keep_warm_s=1))
    master.reconcile(time.time() + 2)
    assert master.status(first["run"])["device_released"]


def test_cli_json(tmp_path):
    cli = ["ml-orch-v2", "--root", str(tmp_path), "--json"]

    def call(*args):
        p = subprocess.run([*cli, *args], capture_output=True, timeout=15, check=False)
        result = json.loads(p.stdout)
        assert result["v"] == 1 and result["ok"] == (p.returncode == 0)
        return result

    assert call("grant", "create", "g")["ok"]
    assert call("plan", "g")["data"][0]["hardware"] == "cpu"
    spec = json.dumps({"command": [sys.executable, "-c", "print('done')"]})
    result = call("run", "submit", "g", spec)["data"]
    assert result["task_result"] == "succeeded"
    assert call("run", "logs", result["run"])["data"]["tail"].strip() == "done"
    assert call("run", "status", "unknown")["error"]["code"] == "INVALID_REQUEST"
