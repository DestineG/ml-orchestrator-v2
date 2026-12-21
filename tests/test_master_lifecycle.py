import json
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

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
    assert result["reason"] == "MISSING_OUTPUT" and not result["device_released"]
    assert master.release(result["device_lease"])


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


def test_warm_handoff_generation_and_stale_status(master, monkeypatch):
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
    ns = Path(assignments[1].access_plan["stores"][0]["namespace"])
    ns.mkdir(parents=True, exist_ok=True)
    (ns / "terminal.json").write_text(
        json.dumps({"fence": assignments[0].fence, "exit_code": 42, "ts": time.time()})
    )
    master.reconcile()
    assert master.status(second["run"])["phase"] == "running"
    assert master.wait(second["run"])["task_result"] == "succeeded"


def test_expire_warm_and_invalid_inputs(master):
    with pytest.raises(OrchError):
        master.submit("g", task("pass", keep_warm_s=901))
    with pytest.raises(ReadOnlyViolationError):
        master.submit("g", task("pass", inputs=(master.seal(master.root / "state.db", "dataset"),)))
    first = run(master, task("pass", keep_warm_s=1))
    master.reconcile(time.time() + 2)
    assert master.status(first["run"])["device_released"]


def cli_at(tmp_path):
    cli = ["ml-orch-v2", "--root", str(tmp_path), "--json"]

    def call(*args):
        p = subprocess.run(
            [*cli, *args],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            capture_output=True,
            timeout=15,
            check=False,
        )
        result = json.loads(p.stdout)
        assert result["v"] == 1 and result["ok"] == (p.returncode == 0)
        return result

    return call


def test_cli_json(tmp_path):
    call = cli_at(tmp_path)
    assert call("grant", "create", "g")["ok"]
    assert call("plan", "g")["data"][0]["hardware"] == "cpu"
    spec = json.dumps({"command": [sys.executable, "-c", "print('done')"]})
    result = call("run", "submit", "g", spec)["data"]
    assert result["task_result"] == "succeeded"
    assert call("run", "logs", result["run"])["data"]["tail"].strip() == "done"
    assert call("run", "status", "unknown")["error"]["code"] == "INVALID_REQUEST"


def test_live_redacted_logs_and_training_env(master, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "5")
    secret_env = {
        k: "bad" for k in ["AWS_REGION", "google_TEST", "COLAB_X", "RCLONE_X", "ML_ORCH_X", "MY_API_KEY"]
    }
    script = f"""
import sys,time,os
assert os.environ["CUDA_VISIBLE_DEVICES"]=="4" and os.environ["NVIDIA_VISIBLE_DEVICES"]=="5"
assert os.environ["BATCH_SIZE"]=="9"
assert not set({list(secret_env)!r}) & set(os.environ)
print("password=classified",flush=True)
print("live",file=sys.stderr,flush=True)
time.sleep(6)
"""
    t = master.submit("g", task(script, env={"BATCH_SIZE": "9", **secret_env}))
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline and "live" not in master.logs(t["run"])["tail"]:
        time.sleep(0.05)
    assert json.loads(master.db.one(TASK, t["run"])["spec_json"])["env"] == {"BATCH_SIZE": "9"}
    data = master.logs(t["run"])
    assert master.status(t["run"])["phase"] == "running"
    assert "[REDACTED]" in data["tail"] and "classified" not in data["tail"]
    call = cli_at(master.root)
    assert call("run", "logs", t["run"], "--tail-bytes", "3")["data"]["tail"] == data["tail"][-3:]
    master.stop(t["run"])
    lost = call("run", "logs", t["run"], "--tail-bytes", "0")["data"]
    assert lost["log_gap"] and lost["tail"] == ""


def test_cli_dynamic_handoff_after_task_only_stop(master):
    call = cli_at(master.root)
    t = master.submit("g", task("import time;time.sleep(30)"))
    did = t["device_lease"]
    assert not call("lease", "handoff", did, "--window", "901")["ok"]
    assert call("lease", "handoff", did, "--window", "12")["data"]["keep_warm_until"] is None
    assert json.loads(master.db.one(TASK, t["run"])["spec_json"])["keep_warm_s"] == 12
    with pytest.raises(StaleLease):
        master.submit("g", task("pass"), reuse_device=did)
    assert call("run", "stop", t["run"], "--keep-device")["ok"]
    result = master.wait(t["run"])
    assert result["task_result"] == "stopped" and not result["device_released"]
    assert master.db.one(TASK, t["run"])["token_revoked"]
    spec = json.dumps({"command": [sys.executable, "-c", "print('second')"], "keep_warm_s": 4})
    second = call("run", "submit", "g", spec, "--reuse-device", did)["data"]
    assert second["generation"] == 2 and second["task_result"] == "succeeded"
    assert call("lease", "handoff", did, "--cancel")["ok"]
    assert not master.leases()


def test_cancel_handoff_during_active_task(master):
    t = master.submit("g", task("import time; time.sleep(.3)", keep_warm_s=10))
    did = t["device_lease"]
    master.set_handoff(did, 5)
    master.set_handoff(did, None)
    result = master.wait(t["run"])
    assert result["device_released"] and result["task_result"] == "succeeded"


def test_exact_cli_error_codes(master):
    call = cli_at(master.root)

    def error(code, *args):
        failure = call(*args)["error"]
        assert failure["code"] == code and failure["hint"]
        assert failure["retryable"] == (code == "CONCURRENCY_LIMIT")

    first = master.submit("g", task("pass"), "key")
    spec = json.dumps({"command": [sys.executable, "-c", "print(2)"]})
    error("IDEMPOTENCY_CONFLICT", "run", "submit", "g", spec, "--key", "key")
    master.wait(first["run"])
    for key, budget, code in [
        ("cap", {"max_total": 0}, "BUDGET_EXCEEDED"),
        ("floor", {"min_balance": 101}, "BALANCE_BELOW_FLOOR"),
    ]:
        config = {"allowed_compute": ["mock"], "budgets": {"CU": budget}}
        assert call("grant", "create", key, json.dumps(config))["ok"]
        error(code, "run", "submit", key, spec)
    master.create_grant(Grant("one", max_concurrent_devices=1))
    run = master.submit("one", task("import time; time.sleep(10)"))
    error("CONCURRENCY_LIMIT", "run", "submit", "one", spec)
    master.stop(run["run"])
