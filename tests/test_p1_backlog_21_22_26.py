"""Tests for BACKLOG #21 (code_root command precheck), #22 (--exit-on-deadline-warning), #26 (SKILL.md)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml_orch_v2.adapters.compute_local import LocalProcessCompute
from ml_orch_v2.adapters.storage_local import LocalFSStorage
from ml_orch_v2.master import DEV, LocalMaster, validate_code_root_command
from ml_orch_v2.types import Budget, Grant, OrchError, TaskSpec
from ml_orch_v2.workflow import WorkflowEngine


def test_21_validate_code_root_command_and_plan_wf_plan(tmp_path: Path) -> None:
    store_root = tmp_path / "store"
    code_dir = store_root / "repo_src"
    (code_dir / "scripts").mkdir(parents=True)
    (code_dir / "scripts" / "train.py").write_text("print('ok')\n")
    (store_root / "out").mkdir(parents=True)

    # Direct helper checks missing `<code_name>/` prefix and nonexistent subpath.
    with pytest.raises(OrchError, match="stages files under '../code/repo_src/"):
        validate_code_root_command(["python", "../code/scripts/train.py"], str(code_dir))

    with pytest.raises(OrchError, match="not present under code_root"):
        validate_code_root_command(
            ["python", "../code/repo_src/scripts/missing.py"],
            str(code_dir),
            {"repo_src/scripts/train.py"},
        )

    # Valid path passes (including shell PYTHONPATH, redirects, subshells, and variables).
    validate_code_root_command(
        ["python", "../code/repo_src/scripts/train.py"],
        str(code_dir),
        {"repo_src/scripts/train.py"},
    )
    validate_code_root_command(
        [
            "sh",
            "-c",
            "PYTHONPATH=../code/repo_src:$PYTHONPATH (python ../code/repo_src/scripts/train.py>out.log)",
        ],
        str(code_dir),
        {"repo_src/scripts/train.py"},
    )
    validate_code_root_command(
        ["sh", "-c", "python ../code/$REPO/scripts/train.py"],
        str(code_dir),
        {"repo_src/scripts/train.py"},
    )

    # Master.plan() and WorkflowEngine.plan() enforce #21.
    store = LocalFSStorage(storage_id="local", root=str(store_root))
    local = LocalProcessCompute(root=tmp_path / "slots")
    master = LocalMaster(tmp_path / "state", compute={"local": local}, storage={"local": store})
    master.create_grant(
        Grant(
            grant_id="g1",
            allowed_compute=("local",),
            budgets={"NONE": Budget(max_total=None)},
            readonly_roots=(str(code_dir),),
            managed_output_prefix=str(store_root / "out"),
        )
    )

    bad_spec = TaskSpec(
        command=("python", "../code/scripts/train.py"),
        code_root=str(code_dir),
        duration_s=120,
    )
    with pytest.raises(OrchError, match="stages files under '../code/repo_src/"):
        master.plan("g1", bad_spec)

    good_spec = TaskSpec(
        command=("python", "../code/repo_src/scripts/train.py"),
        code_root=str(code_dir),
        duration_s=120,
    )
    offers = master.plan("g1", good_spec)
    assert len(offers) >= 1

    wf = WorkflowEngine(master)
    with pytest.raises(OrchError, match="stages files under '../code/repo_src/"):
        wf.plan(
            "g1",
            {
                "n1": {
                    "command": ["python", "../code/scripts/train.py"],
                    "code_root": str(code_dir),
                    "duration_s": 120,
                }
            },
        )
    planned = wf.plan(
        "g1",
        {
            "n1": {
                "command": ["python", "../code/repo_src/scripts/train.py"],
                "code_root": str(code_dir),
                "duration_s": 120,
            }
        },
    )
    assert "n1" in planned


def test_22_wait_exit_on_deadline_warning_does_not_stop_vm(tmp_path: Path) -> None:
    store_root = tmp_path / "store"
    (store_root / "in").mkdir(parents=True)
    (store_root / "out").mkdir(parents=True)
    store = LocalFSStorage(storage_id="local", root=str(store_root))
    local = LocalProcessCompute(root=tmp_path / "slots")
    now_box = [1000.0]
    master = LocalMaster(
        tmp_path / "state",
        compute={"local": local},
        storage={"local": store},
        clock=lambda: now_box[0],
    )
    master.create_grant(
        Grant(
            grant_id="g1",
            allowed_compute=("local",),
            budgets={"NONE": Budget(max_total=None)},
            readonly_roots=(str(store_root / "in"),),
            managed_output_prefix=str(store_root / "out"),
        )
    )
    # Seed a running task/device approaching stop_by (duration=1000s, lead=150s, remaining=100s)
    # with auto_extend disabled (or exhausted).
    with master.db.transaction() as c:
        c.execute(
            """INSERT INTO device_leases(
                device_lease_id,grant_id,provider_id,ownership,reusable,generation,phase,
                spec_requested_json,create_by,stop_by,created_at
            ) VALUES('d1','g1','local','attached',1,1,'active','{"hardware":"CPU"}',?,?,?)""",
            (1060.0, 2000.0, 1000.0),
        )
        c.execute(
            """INSERT INTO task_leases(
                task_lease_id,run_id,root_run_id,attempt_no,grant_id,device_lease_id,generation,
                phase,spec_json,created_at,started_at,last_heartbeat_at
            ) VALUES('t1','r1','r1',1,'g1','d1',1,'running',?,?,?,?)""",
            (
                json.dumps({"command": ["python", "-c", "pass"], "duration_s": 1000}),
                1000.0,
                1000.0,
                1890.0,
            ),
        )
        c.execute(
            """INSERT INTO run_acquisitions(
                run_id,grant_id,request_hash,spec_json,root_run_id,state,started_at,acquire_by,active_task_lease_id
            ) VALUES('r1','g1','h1',?,'r1','running',?,?,?)""",
            (
                json.dumps({"command": ["python", "-c", "pass"], "duration_s": 1000}),
                1000.0,
                1000.0,
                "t1",
            ),
        )

    # Advance clock to 100s before stop_by (within 150s lead window).
    now_box[0] = 1900.0
    master.reconcile = lambda *a, **kw: None  # type: ignore[method-assign]
    res = master.wait("r1", interval=0.05, exit_on_deadline_warning=True)
    assert res["phase"] == "running"
    assert res["deadline_warning"] is True
    assert res["remaining_s"] == pytest.approx(100.0)
    assert res["next"] == "extend"
    # Critical: remote VM was NOT stopped or released!
    drow = master.db.one(DEV, "d1")
    assert drow["release_requested"] == 0
    assert drow["device_released"] == 0


def test_26_skill_doc_mirrored_and_contains_auto_extend_guidance() -> None:
    repo_skill = Path(__file__).resolve().parents[1] / "docs" / "SKILL.md"
    installed_skill = Path(r"D:\Projects\tools\skills\ml-orch-v2\SKILL.md")
    text = repo_skill.read_text(encoding="utf-8")
    assert "auto_extend_s" in text
    assert "auto_extend_max_s" in text
    assert "--exit-on-deadline-warning" in text
    if installed_skill.exists():
        assert installed_skill.read_text(encoding="utf-8") == text
