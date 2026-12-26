"""Unattended recovery never widens a grant or launches from a read."""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Barrier

import pytest
from test_acquire_backoff import Clock
from test_astra_regressions import CapturingCloud
from test_e2e_chaos_stress import checkpoint, publish

from ml_orch_v2 import acquisition, recovery
from ml_orch_v2.agent.node_agent import upload
from ml_orch_v2.master import TASK, LocalMaster
from ml_orch_v2.types import Budget, Grant, HardwareNeeds, OrchError, ReleaseResult, TaskSpec
from ml_orch_v2.workflow import WorkflowEngine

SPEC = TaskSpec(
    ("train",),
    duration_s=300,
    keep_warm_s=90,
    auto_resume="progress",
    reuse_policy="prefer",
    needs=HardwareNeeds(("G4", "H100")),
)
CUDA = "RuntimeError: CUDA error: an illegal memory access was encountered"


def setup(root, budget=None, **kw):
    cloud = CapturingCloud(root / "slots", {"H100": "running", "G4": "running"})
    cloud.catalog[1] = replace(cloud.catalog[1], hardware="G4")
    m = LocalMaster(root, {"mock": cloud}, clock=Clock())
    m.create_grant(Grant("g", ("mock",), budgets={"CU": budget or Budget()}, **kw))
    return m, cloud


def end(m, c, code=1, seq=None, tail="", data=None):
    did = c.assignment.fence.split(":")[0]
    if seq and data is None:
        checkpoint(c.assignment, seq)
    if data:
        upload(c.assignment.access_plan["stores"][0], f"ckpt-{seq}", data, 3)
        publish(
            c.assignment,
            "latest",
            seq=seq,
            name=str(seq),
            size_bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
        )
    publish(c.assignment, "terminal", exit_code=code, tail=tail)
    c.allocations[did] = "finished"
    m.reconcile()


@pytest.mark.parametrize("seq,data", [(1, b"different"), (2, b"1"), (None, None)])
def test_progress_requires_both_new_sequence_and_content(tmp_path, seq, data):
    m, c = setup(tmp_path, max_concurrent_devices=1)
    first = m.submit("g", SPEC)
    end(m, c, seq=1)
    m.clock.now += 1
    assert (
        not m.status(first["run"])["auto_resumed_to"]
        and len(m.db.rows("SELECT * FROM task_leases")) == 1
    )
    m.reconcile(dispatch_due=True)
    child = m.status(first["run"])["auto_resumed_to"]
    assert child and m.status(child)["generation"] == 2
    assert c.assignment.task.resume_from == m.status(first["run"])["checkpoint"]
    end(m, c, seq=seq, data=data)
    assert m.wait(child)["reason"] == "EXIT_NONZERO"
    assert not m.status(child)["auto_resumed_to"]
    m.revoke("g")


def test_wait_real_local_training_and_cache(tmp_path):
    src = tmp_path / "data"
    src.mkdir()
    (src / "x").write_text("x")
    m = LocalMaster(tmp_path)
    m.create_grant(Grant("g", readonly_roots=(str(src),), max_concurrent_devices=1))
    script = """import os,pathlib
p=pathlib.Path
if not list(p(os.environ['ML_RESUME_DIR']).iterdir()):
    (p(os.environ['ML_CKPT_DIR'])/'ready/1').write_bytes(b'first')
    raise SystemExit(9)
"""
    task = TaskSpec(
        (sys.executable, "-c", script),
        inputs=(str(src / "x"),),
        duration_s=45,
        keep_warm_s=10,
        auto_resume="progress",
        reuse_policy="prefer",
    )
    parent = m.submit("g", task)
    try:
        result = m.wait(parent["run"], 0.05)
        assert result["task_result"] == "succeeded" and result["generation"] == 2
        assert result["run"] == m.status(parent["run"])["auto_resumed_to"]
        assert m.diagnose(result["run"])["transfer"]["cache_fast_hits"] == 1
    finally:
        m.revoke("g")


@pytest.mark.parametrize("cap", [0, 1, 5])
def test_infra_zero_progress_limit(tmp_path, cap):
    m, c = setup(tmp_path, max_retries_per_run=cap)
    t = m.submit("g", replace(SPEC, auto_resume="infra"))
    for n in range(min(cap, 1) + 1):
        c.allocations[t["device_lease"]] = "lost"
        m.reconcile(dispatch_due=True)
        old = m.status(t["run"])
        assert old["reason"] == "AGENT_LOST"
        if n == min(cap, 1):
            assert not old["auto_resumed_to"]
        else:
            t = m.status(old["auto_resumed_to"])
    assert not m.leases()


def test_two_watchers_single_child_and_workflow_cas(tmp_path):
    m, c = setup(tmp_path)
    wf = WorkflowEngine(m)
    wf.create("w", "g", {"a": asdict(SPEC), "b": {"deps": ["a"], "command": ["train"]}})
    first = wf.tick("w")["nodes"]["a"]["run"]
    end(m, c, seq=1)
    assert wf.refresh("w")["nodes"]["a"]["status"] == "running"
    assert not m.status(first)["auto_resumed_to"]
    gate = Barrier(2)

    def tick(_):
        peer = LocalMaster(tmp_path, m.compute, clock=m.clock)
        gate.wait(3)
        WorkflowEngine(peer).refresh("w", dispatch_due=True)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(tick, range(2)))
    child = m.status(first)["auto_resumed_to"]
    assert child and wf.show("w")["nodes"]["a"]["run"] == child
    assert m.db.one(acquisition.RUN, child)["request_key"] == f"auto-resume:{first}"
    assert len(m.db.rows("SELECT * FROM task_leases")) == 2
    end(m, c, code=0)
    assert wf.tick("w")["nodes"]["b"]["status"] == "running"
    end(m, c, code=0)
    assert wf.tick("w")["status"] == "succeeded"
    m.revoke("g")


@pytest.mark.parametrize(
    "reason",
    [
        "STOP",
        "GRANT_REVOKED",
        "LATE_CREATE",
        "OOM",
        "MISSING_OUTPUT",
        "BUDGET_EXCEEDED",
        "BALANCE_BELOW_FLOOR",
        "CREATE_EXPIRED",
        "ACQUIRE_TIMEOUT",
    ],
)
def test_never_restart_permanent_reason(tmp_path, reason):
    m, c = setup(tmp_path)
    run = m.submit("g", SPEC)["run"]
    end(m, c, seq=1)
    with m.db.transaction() as conn:
        conn.execute("UPDATE task_leases SET reason_code=?", (reason,))
    m.reconcile(dispatch_due=True)
    assert not m.status(run)["auto_resumed_to"]
    m.revoke("g")


@pytest.mark.parametrize(
    "tail",
    [
        CUDA,
        "NVRM: Xid (PCI:0000:00:02): 79",
        "Failed to initialize NVML: Unknown Error",
        "CUDNN_STATUS_INTERNAL_ERROR",
        "ncclUnhandledCudaError",
    ],
)
def test_demote_warm_below_cold_after_two_faults(tmp_path, tail):
    m, c = setup(tmp_path)
    first = m.submit("g", SPEC)
    end(m, c, seq=1, tail=tail)
    second = m.evaluate_auto_resume(first["run"])
    assert second["generation"] == 2 and not second["demoted_hardware"]
    end(m, c, seq=2, tail=tail)
    assert m.status(second["run"])["demoted_hardware"] == ["G4"]
    third = m.evaluate_auto_resume(second["run"])
    assert third["device_lease"] != second["device_lease"] and c.assignment.offer.hardware == "H100"
    assert third["demoted_hardware"] == ["G4"]
    end(m, c, code=0)
    assert not m.status(third["run"])["demoted_hardware"]
    m.revoke("g")


@pytest.mark.parametrize(
    "tail",
    [
        "TypeError: user bug",
        "CUDA error: device-side assert triggered",
        CUDA + "\nCUDA out of memory",
        "NCCL version 2.0",
    ],
)
def test_user_errors_never_demote_or_loop(tmp_path, tail):
    m, c = setup(tmp_path, hardware_demote_threshold=1)
    run = m.submit("g", SPEC)["run"]
    end(m, c, tail=tail)
    assert not m.status(run)["demoted_hardware"] and not m.evaluate_auto_resume(run)
    m.revoke("g")


def test_grant_closed_mapping_ttl_require_and_retry_cap(tmp_path):
    denied = Grant("d", allowed_hardware={"ssh": ["G4"], "local": []})
    assert not denied.permits("mock", "G4") and not denied.permits("local", "cpu")
    assert Grant("g", allowed_hardware={}).permits("mock", "L4")
    assert not recovery.demoted('{"mock":{"G4":[5,1]}}', Grant("g", hardware_demote_threshold=0), 2)
    m, c = setup(
        tmp_path,
        max_retries_per_run=1,
        hardware_demote_threshold=1,
        hardware_demote_ttl_s=10,
        allowed_hardware={"mock": ["G4"]},
    )
    t = m.submit("g", SPEC)
    end(m, c, seq=1, tail=CUDA)
    assert m.status(t["run"])["demoted_hardware"] == ["G4"]
    new = m.resume(t["run"], reuse_policy="require", duration_s=30)
    assert c.assignment.offer.hardware == "G4" and new["generation"] == 2
    m.clock.now += 11
    assert not m.status(new["run"])["demoted_hardware"]
    end(m, c, seq=2)
    assert not m.evaluate_auto_resume(new["run"])
    m.revoke("g")


def test_grant_auto_policy_budget_and_hash(tmp_path):
    m, c = setup(tmp_path, allow_auto_resume=False)
    with pytest.raises(OrchError, match="auto_resume"):
        m.submit("g", SPEC)
    t = m.submit("g", replace(SPEC, auto_resume="off"), request_key="old")
    assert "auto_resume" in json.loads(m.db.one(TASK, t["run"])["spec_json"])
    with pytest.raises(OrchError):
        m.submit("g", replace(SPEC, auto_resume="bad"))
    m.revoke("g")
    peer, c = setup(tmp_path / "limited", budget=Budget(max_total=0.26))
    first = peer.submit("g", replace(SPEC, auto_resume="infra"))
    c.actual_cost = 0.25
    c.allocations[first["device_lease"]] = "lost"
    peer.reconcile(dispatch_due=True)
    assert not c.allocations and len(peer.db.rows("SELECT * FROM task_leases")) == 1


def test_demoted_device_remains_fallback_when_cold_would_exceed_concurrency(tmp_path):
    m, c = setup(tmp_path, max_concurrent_devices=1, hardware_demote_threshold=1)
    t = m.submit("g", SPEC)
    end(m, c, seq=1, tail=CUDA)
    new = m.evaluate_auto_resume(t["run"])
    assert new["device_lease"] == t["device_lease"] and new["generation"] == 2
    assert len(m.leases()) == 1
    m.revoke("g")


def test_stop_between_failure_and_due_dispatch(tmp_path):
    m, c = setup(tmp_path)
    t = m.submit("g", SPEC)
    end(m, c, seq=1)
    m.stop(t["run"])
    m.reconcile(dispatch_due=True)
    assert not m.status(t["run"])["auto_resumed_to"] and not m.leases()


def test_workflow_waits_for_cleanup_before_infra_retry(tmp_path, monkeypatch):
    m, c = setup(tmp_path)
    wf = WorkflowEngine(m)
    wf.create("w", "g", {"a": asdict(SPEC)})
    parent = wf.tick("w")["nodes"]["a"]["run"]
    c.allocations[m.status(parent)["device_lease"]] = "lost"
    release = c.release
    monkeypatch.setattr(c, "release", lambda *args: ReleaseResult(False))
    assert wf.tick("w")["status"] == "active"
    assert not m.status(parent)["auto_resumed_to"]
    monkeypatch.setattr(c, "release", release)
    assert wf.tick("w")["nodes"]["a"]["run"] != parent
    m.revoke("g")


def test_deadline_and_unhealthy_have_distinct_fault_accounting(tmp_path):
    m, c = setup(tmp_path, hardware_demote_threshold=1)
    t = m.submit("g", replace(SPEC, auto_resume="infra"))
    checkpoint(c.assignment, 1)
    m.reconcile()
    m.clock.now += 301
    m.reconcile(dispatch_due=True)
    first = m.status(t["run"])
    assert first["reason"] == "DEADLINE" and first["auto_resumed_to"] and not first["demoted_hardware"]
    child = m.status(first["auto_resumed_to"])
    c.unhealthy.add(child["device_lease"])
    end(m, c)
    assert m.status(child["run"])["reason"] == "DEVICE_UNHEALTHY"
    grandchild = m.evaluate_auto_resume(child["run"])
    assert grandchild["demoted_hardware"] == ["G4"] and c.assignment.offer.hardware == "H100"
    m.revoke("g")


def test_auto_off_hash_matches_previous_default(tmp_path):
    m, _c = setup(tmp_path)
    spec = TaskSpec(("train",))
    run = m.submit("g", spec, "legacy")["run"]
    row = m.db.one(TASK, run)
    fields = json.loads(row["spec_json"])
    for name in (
        "input_stall_s",
        "final_ckpt_grace_s",
        "download_workers",
        "retry_backoff_s",
        "heartbeat_interval_s",
        "checkpoint_keep",
        "input_roots",
        "prefer",
        "reuse_policy",
        "input_cache",
        "input_cache_max_bytes",
        "code_root",
        "code_refs",
        "acquire_timeout_s",
        "auto_resume",
        "auto_extend_s",
        "auto_extend_max_s",
        "auto_extend_lead_s",
        "image_uuid",
        "save_image_name",
        "cuda_v_from",
    ):
        fields.pop(name)
    fields["needs"].pop("fallback_stages", None)
    expected = hashlib.sha256(
        json.dumps([json.dumps(fields, sort_keys=True), None, None]).encode()
    ).hexdigest()
    assert row["request_hash"] == expected
    assert m.submit("g", replace(spec, auto_resume="off"), "legacy")["run"] == run
    m.revoke("g")
