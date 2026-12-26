"""Offline controller interleavings, using the real dispatcher and SQLite snapshots."""

import json
import os
import sys
from dataclasses import replace
from http.client import HTTPException, InvalidURL
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from test_acquire_backoff import SPEC, setup_cloud
from test_milestone_c import SPEC as WARM_SPEC
from test_milestone_c import end, setup
from test_wave1_lifecycle import setup_cloud as setup_remote

from ml_orch_v2 import acquisition, cli, mcp, planning, staging
from ml_orch_v2.adapters.registry import targets
from ml_orch_v2.master import DEV, GRANT, TASK, LocalMaster
from ml_orch_v2.types import (
    ComputeCapabilities,
    Grant,
    HardwareNeeds,
    HardwareStage,
    NoCompatibleAccess,
    OrchError,
    ProviderRateLimited,
    ReadOnlyViolationError,
    TaskSpec,
)
from ml_orch_v2.workflow import WorkflowEngine


def test_hard_cooldown_survives_fallback_wakeup_and_restart(tmp_path, monkeypatch):
    m, cloud, clock = setup_cloud(tmp_path)
    needs = HardwareNeeds(("G4",), fallback_stages=(HardwareStage(5, ("H100",)),))
    spec = replace(SPEC, needs=needs)
    calls = []

    def limited(did, *_):
        calls.append(did)
        cloud.rejected.add(did)
        raise ProviderRateLimited(retry_after_s=90)

    monkeypatch.setattr(cloud, "ensure", limited)
    result = m.submit("g", spec)
    run, due = result["run"], clock.now + 90
    assert result["next_attempt_at"] == due
    assert m.poll_delay(120, runs=(run,)) == 90
    assert result["provider_capacity_state"] == [
        {
            "provider_id": "mock",
            "hardware": "G4",
            "consecutive_failures": 1,
            "cooldown_until": due,
            "cooldown_remaining_s": 90,
            "last_subcode": "RATE_LIMITED",
        }
    ]
    q = m.db.one(acquisition.RUN, run)
    assert (
        acquisition.next_attempt(q | {"retry_not_before": 0}, clock(), min, min_retry_after_s=90) == due
    )
    clock.now += 6
    peer = LocalMaster(tmp_path, m.compute, clock=clock)
    with peer.db.transaction() as c:
        acquisition.wake_waiting(c, "g", clock())
    assert peer.advance_acquisition(run)["next_attempt_at"] == due
    assert len(calls) == 1
    clock.now = due
    peer.advance_acquisition(run)
    assert len(calls) == 2  # Same-account fallback also respects the rejection.


def test_autodl_queue_includes_offer_and_rejection_diagnostics(tmp_path, http_root, monkeypatch):
    cloud, master = setup_remote(tmp_path, http_root, monkeypatch, "autodl")
    cloud.reject = True
    task = master.submit("g", TaskSpec(("train",), acquire_timeout_s=900))
    assert task["phase"] == "waiting_capacity"
    records = master.diagnose(task["run"], op="autodl")["records"]
    assert any("device" not in row and row["rc"] == 0 for row in records)
    assert any(row.get("error_code") == "CAPACITY_UNAVAILABLE" for row in records)
    # Cleanup calls carry the device fence even when release runs independently.
    attempt = master.db.one(TASK, task["run"])
    fence = (attempt["device_lease_id"], attempt["generation"])
    for row in records:
        assert row["duration_ms"] >= 0
        assert row.get("run") == task["run"] or (row.get("device"), row.get("generation")) == fence


@pytest.mark.parametrize("state", ["waiting_capacity", "acquiring", "pending_verify"])
def test_capacity_snapshot_scopes_and_sanitizes_rows(tmp_path, state):
    m, _, clock = setup_cloud(tmp_path, allowed_hardware={"mock": ["G4", "H100"]})
    run = m.submit("g", SPEC)["run"]
    with m.db.transaction() as c:
        c.execute("UPDATE run_acquisitions SET state=? WHERE run_id=?", (state, run))
        acquisition.record_capacity_failure(
            c, "mock", "default", "H100", clock(), subcode="token=private"
        )
        acquisition.record_capacity_failure(c, "mock", "default", "L4", clock())
        acquisition.record_capacity_failure(c, "mock", "private", "G4", clock())
        acquisition.record_capacity_failure(c, "other", "default", "G4", clock())
    rows = m.status(run)["provider_capacity_state"]
    assert [row["hardware"] for row in rows] == ["G4", "H100"]
    assert rows[0]["last_subcode"] == "POOL_EMPTY"
    assert "account_key" not in str(rows) and "private" not in str(rows)
    m.stop(run)
    assert "provider_capacity_state" not in m.status(run)


@pytest.mark.parametrize("cause", [HTTPException(), TimeoutError(), ConnectionError()])
def test_chained_read_errors_are_transient_without_masking_permanent_errors(cause):
    outer = OSError("read failed")
    outer.__cause__ = cause
    assert acquisition.transient(outer)
    assert cli.failure(outer)["error"]["code"] == "TRANSIENT_IO"
    outer.__cause__ = InvalidURL()
    assert not acquisition.transient(outer)
    outer.__cause__ = outer
    assert not acquisition.transient(outer)
    permanent = FileNotFoundError("missing")
    permanent.__cause__ = cause
    assert not acquisition.transient(permanent)


def test_delivery_acknowledges_only_the_same_generation_and_deadline(tmp_path, monkeypatch):
    m, cloud, _ = setup_cloud(tmp_path)
    cloud.faults["G4"] = "running"
    result = m.submit("g", SPEC)
    did, run = result["device_lease"], result["run"]
    sent = []

    def deliver(_did, _gen, payload):
        sent.append(payload["stop_by"])
        if len(sent) == 1:
            raise TimeoutError
        if len(sent) == 2:
            # A second controller has committed another extension during delivery.
            with m.db.transaction() as c:
                c.execute("UPDATE device_leases SET stop_by=stop_by+15 WHERE device_lease_id=?", (did,))

    monkeypatch.setattr(cloud, "send_control", deliver)
    m.extend(run, 30)
    assert m.db.one(TASK, run)["deadline_changed"]
    m._control(did, 1)
    assert m.db.one(TASK, run)["deadline_changed"]
    m._control(did, 1)
    assert not m.db.one(TASK, run)["deadline_changed"]
    m.reconcile()
    assert sent == [result["stop_by"] + n for n in (30, 30, 45)]
    assert any(e["event_type"] == "control_pending" for e in m.db.events(run=run))

    def handoff(*_):
        with m.db.transaction() as c:
            c.execute("UPDATE device_leases SET generation=2 WHERE device_lease_id=?", (did,))

    monkeypatch.setattr(cloud, "send_control", handoff)
    m.extend(run, 10)
    assert m.db.one(TASK, run)["deadline_changed"]


def test_failed_auto_extension_reports_remaining_allowance_without_credentials(tmp_path, monkeypatch):
    m, cloud, clock = setup_cloud(tmp_path)
    cloud.faults["G4"] = "running"
    spec = replace(SPEC, duration_s=300, auto_extend_s=30, auto_extend_max_s=90)
    status = m.submit("g", spec)
    run = status["run"]
    clock.now += 60
    with m.db.transaction() as c:
        c.execute("UPDATE task_leases SET last_heartbeat_at=? WHERE run_id=?", (clock(), run))
    m._check_deadline_warning(m.db.one(DEV, status["device_lease"]), clock(), auto_extend=True)

    def fail(*_):
        raise HTTPException("token=private")

    monkeypatch.setattr(cloud, "offers", fail)
    m._check_deadline_warning(m.db.one(DEV, status["device_lease"]), clock(), auto_extend=True)
    (event,) = [e for e in m.db.events(run=run) if e["event_type"] == "auto_extend_failed"]
    payload = json.loads(event["payload_json"])
    assert payload["remaining_allowance_s"] == 60
    assert payload["reason"] == "HTTPException" and "private" not in str(event)


def test_warm_rollback_allows_explicit_successor_without_borrowing_old_lease(tmp_path, monkeypatch):
    m, cloud = setup(tmp_path, max_concurrent_devices=1)
    first = m.submit("g", WARM_SPEC)
    end(m, cloud, code=0)

    def fail(*_):
        raise PermissionError("no bind")

    with monkeypatch.context() as scope:
        scope.setattr(m, "access", fail)
        with pytest.raises(PermissionError):
            m.submit("g", WARM_SPEC, request_key="failed")
    failed = m.submit("g", WARM_SPEC, request_key="failed")
    assert failed["reason"] == "BIND_FAILED" and failed["device_lease"] is None
    assert m.db.one(TASK, failed["run"])["device_lease_id"] is None
    m.diag.emit("autodl", run=first["run"])
    assert not m.diagnose(failed["run"], op="autodl")["records"]
    successor = m.submit("g", WARM_SPEC, parent=failed["run"])
    assert successor["phase"] == "running" and successor["generation"] == 2
    assert successor["device_lease"] == first["device_lease"]
    assert not m.db.one(DEV, first["device_lease"])["release_requested"]


def test_staging_preflight_for_submit_and_patch_is_atomic(tmp_path):
    m = LocalMaster(tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    (root / "train.py").write_text("pass")
    m.create_grant(Grant("g", readonly_roots=(str(root),)))
    good = {"command": ["python", "../code/repo/train.py"], "code_root": str(root)}
    bad = {"command": ["python", "../code/repo/absent.py"]}
    wf = WorkflowEngine(m)
    before = wf.create("w", "g", {"n": good})
    with pytest.raises(OrchError, match="not present"):
        m.submit("g", TaskSpec.parse(good | bad))
    with pytest.raises(OrchError, match="not present"):
        wf.patch("w", "n", bad)
    with pytest.raises(FileNotFoundError):
        wf.patch("w", "n", {"code_root": str(root / "missing")})
    with pytest.raises(FileNotFoundError):
        m.plan("g", TaskSpec(("train",), input_roots=(str(root / "missing"),)))
    assert wf.show("w") == before
    assert not m.db.rows("SELECT * FROM run_acquisitions")
    assert staging.artifact_name(str(root)) == "repo"


def test_preflight_checks_mount_and_output_guard_without_binding(tmp_path):
    m = LocalMaster(tmp_path)
    m.create_grant(Grant("g"))
    grant = m.db.one(GRANT, "g")
    with pytest.raises(NoCompatibleAccess):
        m.preflight_access(grant, (), ComputeCapabilities(network_zones=frozenset({"local"})))
    grant["readonly_roots_json"] = json.dumps([grant["managed_output_prefix"]])
    with pytest.raises(ReadOnlyViolationError):
        m.preflight_access(grant, (), m.compute["local"].capabilities)


def test_unreadable_subdirectory_never_seals_partial_tree(tmp_path, monkeypatch):
    root = tmp_path / "source"
    blocked = root / "blocked"
    blocked.mkdir(parents=True)
    (root / "visible").write_text("public")
    m = LocalMaster(tmp_path)
    m.create_grant(Grant("g", readonly_roots=(str(root),)))
    scan = os.scandir

    def denied(path):
        if Path(path) == blocked:
            raise PermissionError
        return scan(path)

    monkeypatch.setattr(os, "scandir", denied)
    with pytest.raises(PermissionError):
        m.seal_trees([str(root)], "g")
    assert not m.db.rows("SELECT * FROM artifacts")


def test_planning_never_commits_the_callers_budget_transaction(tmp_path):
    m, cloud, clock = setup_cloud(tmp_path)
    with m.db.transaction() as c:
        grant = c.execute(GRANT, ("g",)).fetchone()
        assert planning.admit(c, grant, cloud.catalog[0], 3600, now=clock()) == 5
        assert c.in_transaction and planning.costs(c, "g", "CU") == (0, 0)


def test_registry_uses_explicit_state_directory(tmp_path):
    config = {"autodl": {"ssh_identity": "identity", "token_file": "placeholder"}}
    with pytest.raises(ValueError, match="state_root"):
        targets(tmp_path / "slots", config)
    state = tmp_path / "state"
    adapter = targets(tmp_path / "elsewhere" / "slots", config, state_root=state)["autodl"]
    assert adapter.ssh_identity == str(state / "identity")
    assert adapter.token_file == str(state / "placeholder")


def test_cli_workflow_reuse_and_both_extension_spellings(tmp_path, monkeypatch, capsys):
    m, _, _ = setup_cloud(tmp_path)
    queued = m.submit("g", SPEC)

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["ml-orch-v2", "--json", "--root", str(tmp_path), *args])
        assert cli.main() == 0
        return json.loads(capsys.readouterr().out)["data"]

    flow = json.dumps({"n": {"command": ["train"]}})
    wf = invoke("wf", "create", "w", "g", flow, "--reuse-policy", "prefer")
    assert wf["nodes"]["n"]["spec"]["reuse_policy"] == "prefer"
    wf = invoke("wf", "patch", "w", "n", "--reuse-policy", "require")
    assert wf["nodes"]["n"]["spec"]["reuse_policy"] == "require"
    for index, alias in enumerate(("--acquire-timeout", "--acquire-timeout-s"), 1):
        updated = invoke("run", "extend", queued["run"], alias, "60")
        assert updated["acquire_by"] == queued["acquire_by"] + 60 * index


@pytest.mark.parametrize("error", [HTTPException, TypeError, AttributeError, OverflowError])
@pytest.mark.parametrize("stage", ["prepare", "finish"])
def test_mcp_deferred_errors_match_invoke(tmp_path, monkeypatch, error, stage):
    m = LocalMaster(tmp_path)
    mcp.handle(m, {"id": 1, "jsonrpc": "2.0", "method": "initialize"})

    def fail(*_):
        raise error("bad control")

    monkeypatch.setattr(mcp, "prepare_control", fail if stage == "prepare" else lambda *_: fail)
    deferred = []
    request = {
        "id": 2,
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {"name": "run_stop", "arguments": {"run": "r"}},
    }
    reply = mcp.handle(m, request, deferred.append)
    if deferred:
        reply = deferred[0]()
    assert reply["result"]["structuredContent"] == cli.failure(error("bad control"))


@pytest.mark.parametrize("extension", ["seconds", "acquire_timeout_s"])
def test_mcp_extensions_pass_a_blocked_watch(tmp_path, monkeypatch, capsys, extension):
    m, cloud, _ = setup_cloud(tmp_path)
    if extension == "seconds":
        cloud.faults["G4"] = "running"
    result = m.submit("g", SPEC)
    entered, delivered = Event(), Event()
    execute = mcp.execute

    def blocked(master, args):
        if args.cmd == "wf_watch":
            entered.set()
            assert delivered.wait(5)
            return {}
        answer = execute(master, args)
        delivered.set()
        return answer

    def messages():
        yield b'{"id":1,"jsonrpc":"2.0","method":"initialize"}'
        yield b'{"id":2,"jsonrpc":"2.0","method":"tools/call","params":{"name":"wf_watch","arguments":{"workflow_id":"w"}}}'
        assert entered.wait(5)
        yield json.dumps(
            {
                "id": 3,
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"name": "run_extend", "arguments": {"run": result["run"], extension: 60}},
            }
        ).encode()

    monkeypatch.setattr(mcp, "execute", blocked)
    monkeypatch.setattr(mcp, "LocalMaster", lambda _: m)
    monkeypatch.setattr(sys, "argv", ["mcp"])
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=messages()))
    mcp.main()
    replies = {row["id"]: row for row in map(json.loads, capsys.readouterr().out.splitlines())}
    assert not replies[2]["result"]["isError"]
    field = "stop_by" if extension == "seconds" else "acquire_by"
    assert replies[3]["result"]["structuredContent"]["data"][field] == result[field] + 60
