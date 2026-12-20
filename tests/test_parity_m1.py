"""Provider parity and grant enforcement, without external accounts or a scheduler."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from threading import Barrier, Event

import pytest
from test_e2e_chaos_stress import assignment_from_stdin, job, publish, until
from test_m2_backends_wf_mcp import Commands, assignment

from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.compute_slurm import SlurmAdapter
from ml_orch_v2.adapters.compute_ssh import SSHAdapter
from ml_orch_v2.master import DEV, LocalMaster
from ml_orch_v2.mcp import call
from ml_orch_v2.types import (
    BalanceBelowFloor,
    Budget,
    BudgetExceeded,
    CapacityUnavailable,
    Grant,
    HardwareNeeds,
    NoCompatibleAccess,
    Offer,
    OrchError,
    TaskSpec,
)

FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Sessions(Commands):
    state = "running"

    def __call__(self, argv, *, input=None, timeout):
        result = super().__call__(argv, input=input, timeout=timeout)
        if argv[0] == "ssh" and "print('running')" in input:
            result.stdout = self.state
        return result

    def count(self, cmd):
        return sum(argv[1] == cmd for argv, _, _ in self.calls_for("colab"))


def test_colab_warm_generations_and_immediate_final_release(tmp_path):
    commands = Sessions()
    backend = ColabAdapter(
        root=tmp_path / "slots",
        runner=commands,
        mounted_volumes=("local",),
        network_zones=("local",),
        billing_account_id="account",
        timeout=9,
        high_mem=True,
        shapes={"T4": (13, 201, 3), "L4": (27, 197, 1)},
    )
    with closing(LocalMaster(tmp_path, {"colab": backend})) as m:
        m.create_grant(Grant("g", ("colab",), budgets={"CU": Budget()}))
        l4, t4 = m.plan("g")
        assert t4.reusable and t4.billing_account_id == "account"
        assert (t4.ram_gb, t4.disk_gb, t4.rate_per_hour) == (51, 201, 3)
        assert l4.ram_gb == 27
        task = TaskSpec(("train",), needs=HardwareNeeds(("T4",)))
        first = m.submit("g", replace(task, keep_warm_s=60))
        did = first["device_lease"]
        assert backend.inspect(did)[0].state == "running"
        assert any("--high-mem" in argv and t == 9 for argv, _, t in commands.calls_for("colab"))

        def finish():
            launches = [s for _, s, _ in commands.calls_for("ssh") if "start_new_session=True" in s]
            data = assignment_from_stdin(launches[-1])
            spec = replace(assignment(t4), fence=data["fence"], access_plan=data["access_plan"])
            publish(spec, "terminal", exit_code=0, log_gap=False)
            commands.state = "finished"
            assert backend.inspect(did)[0].state == "finished"
            m.reconcile()
            return len(launches)

        assert finish() == 1
        assert m.status(first["run"])["task_result"] == "succeeded"
        assert m.leases() and not commands.count("stop")
        second = m.submit("g", task, reuse_device=did)
        assert second["device_lease"] == did and second["generation"] == 2
        assert finish() == 2 and commands.count("new") == 1
        assert not m.leases() and commands.count("stop") == 1


def test_colab_inventory_does_not_lose_pending_bootstrap(tmp_path):
    started, proceed = Event(), Event()
    commands = Sessions()
    commands.state = "lost"

    def runner(argv, *, input=None, timeout):
        if argv[0] == "ssh" and "start_new_session=True" in input:
            started.set()
            assert proceed.wait(5)
            commands.state = "running"
        return commands(argv, input=input, timeout=timeout)

    backend = ColabAdapter(root=tmp_path, runner=runner)
    spec = assignment(backend.offers(HardwareNeeds())[0])
    with ThreadPoolExecutor(1) as pool:
        now = time.time()
        launch = pool.submit(backend.ensure, "d1", spec, now + 30, now + 60)
        try:
            assert started.wait(5)
            assert not backend.inspect("d1")
        finally:
            proceed.set()
        launch.result()
    assert backend.inspect("d1")[0].state == "running"
    assert backend.release("d1").clean


@pytest.mark.parametrize("state", ["running", "lost", "absent", "disabled", "replaced"])
def test_colab_never_recreates_on_invalid_handoff(tmp_path, state):
    runner = Sessions()
    backend = ColabAdapter(root=tmp_path, runner=runner, reusable=state != "disabled")
    spec = assignment(backend.offers(HardwareNeeds())[0])
    now = time.time()
    backend.ensure("d1", spec, now + 20, now + 60)
    if state == "replaced":
        runner.state = "finished"
        (tmp_path / "d1/1/endpoint").write_text("original")
    elif state == "absent":
        runner.sessions.remove("orch-d1")
    else:
        runner.state = "finished" if state == "disabled" else state
        assert backend.inspect("d1")[0].state == runner.state
    with pytest.raises(CapacityUnavailable):
        backend.ensure("d1", replace(spec, fence="d1:2:t2"), now + 20, now + 60, "d1")
    assert runner.count("new") == 1


def test_named_local_compute_and_storage_real_cuda_mask(tmp_path):
    (tmp_path / "targets.toml").write_text("""
[compute.workstation]
type="local"
hardware="L4"
gpus=[3,1]
ram_gb=96
disk_gb=123
network_zones=["lab"]
mounted_volumes=["shared"]
reusable=false
billing_unit="USD"
rate_per_hour=2.5
billing_account_id="lab-account"
account_balance=10
[storage.results]
type="local"
root="objects"
reachable_from=["lab"]
volume_id="shared"
""")
    with closing(LocalMaster(tmp_path)) as m:
        assert "local" not in m.compute
        m.create_grant(
            Grant(
                "g",
                ("workstation",),
                managed_output_prefix="store://results/out",
                budgets={"USD": Budget(min_balance=1)},
            )
        )
        task = TaskSpec.parse(
            job("import os;print(os.environ['CUDA_VISIBLE_DEVICES'])", env={"CUDA_VISIBLE_DEVICES": "7"})
        )
        (offer,) = m.plan("g", task)
        assert (offer.hardware, offer.ram_gb, offer.disk_gb, offer.reusable) == ("L4", 96, 123, False)
        assert (offer.billing_account_id, offer.rate_per_hour, offer.account_balance) == (
            "lab-account",
            2.5,
            10,
        )
        run = m.submit("g", task)["run"]
        assert m.wait(run)["task_result"] == "succeeded"
        assert m.logs(run)["tail"].strip() == "3,1"
        assert task.env["CUDA_VISIBLE_DEVICES"] == "7"
        assert list((tmp_path / "objects/out").glob("*/terminal.json"))


def test_ssh_cpu_mask_and_account(tmp_path):
    runner = Commands()
    backend = SSHAdapter(
        "lab",
        (),
        "CPU",
        8,
        32,
        root=tmp_path,
        runner=runner,
        reusable=False,
        billing_account_id="lab",
        account_balance=4,
    )
    assert not backend.offer.reusable
    assert (backend.offer.billing_account_id, backend.offer.account_balance) == ("lab", 4)
    now = time.time()
    backend.ensure("d1", assignment(backend.offer), now + 10, now + 30)
    config = assignment_from_stdin(runner.calls_for("ssh")[0][1])
    assert config["task"]["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert backend.release("d1").clean


@pytest.mark.parametrize("count,args", [(0, ()), (2, ("--gres=gpu:a100:2",)), (2, ("--gpus", "2"))])
def test_slurm_no_implicit_gres(tmp_path, count, args):
    runner = Commands()
    backend = SlurmAdapter(
        "A100",
        32,
        128,
        gpu_count=count,
        sbatch_args=args,
        root=tmp_path,
        runner=runner,
        bootstrap_output="boot-%j.log",
        billing_account_id="lab",
    )
    now = time.time()
    backend.ensure("d1", assignment(backend.offer), now + 10, now + 30)
    argv = runner.calls_for("sbatch")[0][0]
    assert [a for a in argv if a.startswith(("--gres", "--gpus"))] == list(args[:1])
    assert "--output=boot-%j.log" in argv and "--output=/dev/null" not in argv
    assert backend.offer.billing_account_id == "lab" and backend.release("d1").clean


def test_slurm_reusable_one_real_batch_two_agents(tmp_path):
    runner = Commands()
    proc = None

    def execute(argv, *, input=None, timeout):
        nonlocal proc
        if argv[0] == "srun":
            assert "--jobid=901" in argv and "--overlap" in argv
            return subprocess.run(
                [sys.executable, "-I", "-"],
                input=input,
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
                creationflags=FLAGS,
            )
        result = runner(argv, input=input, timeout=timeout)
        if argv[0] == "sbatch":
            assert not any(a.startswith("--output") for a in argv)
            source = input.split("\n", 2)[2].rsplit("ML_ORCH_AGENT", 1)[0]
            proc = subprocess.Popen(
                [sys.executable, "-I", "-"],
                stdin=subprocess.PIPE,
                env=os.environ | {"ORCH_INIT": input.assignment},
                creationflags=FLAGS,
            )
            with proc.stdin:
                proc.stdin.write(source.encode())
            runner.jobs["901"] = ("orch-d1", "RUNNING")
        return result

    backend = SlurmAdapter("CPU", 8, 32, root=tmp_path, runner=execute, reusable=True, gpu_count=0)
    now = time.time()
    try:
        for gen in (1, 2):
            out = tmp_path / f"results-{gen}"
            spec = replace(
                assignment(backend.offer),
                fence=f"d1:{gen}:t{gen}",
                task=TaskSpec.parse(job("print('ok')")),
                access_plan={"stores": [{"driver": "posix", "namespace": str(out), "reads": []}]},
            )
            backend.ensure("d1", spec, now + 25, now + 60, "d1" if gen == 2 else None)
            until((tmp_path / "d1" / str(gen) / "clean").exists)
            (row,) = backend.inspect("d1")
            assert (row.generation, row.state) == (gen, "finished")
            receipt = json.loads((out / "terminal.json").read_bytes())
            assert receipt["fence"] == spec.fence and receipt["exit_code"] == 0
        assert len(runner.calls_for("sbatch")) == 1
        assert backend.release("d1", "901").clean
    finally:
        if proc:
            proc.kill()
            proc.wait(timeout=10)


def catalog(root, name="mock", account=None):
    prices = {"T4": 1, "H100": 8, "G4": 4, "A100": 6, "L4": 2, "CPU": 0.1}
    backend = MockCloudCompute(root / name, dict.fromkeys(prices, "running"))
    backend.catalog = [
        Offer(name, model, 64, 100, "CU", price, 10, billing_account_id=account)
        for model, price in prices.items()
    ]
    return backend


@pytest.mark.parametrize(
    "prefer,preferences,expected",
    [
        ("speed", (), ["H100", "G4", "A100", "L4", "T4", "CPU"]),
        ("speed", ("L4", "H100"), ["L4", "H100"]),
        (None, ("H100", "L4"), ["L4", "H100"]),
        ("cost", (), ["CPU", "T4", "L4", "G4", "A100", "H100"]),
    ],
)
def test_plan_submit_same_order(tmp_path, prefer, preferences, expected):
    with closing(LocalMaster(tmp_path, {"mock": catalog(tmp_path)})) as m:
        m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget()}, default_prefer="cost"))
        task = TaskSpec(("train",), needs=HardwareNeeds(preferences), prefer=prefer)
        offers = m.plan("g", spec=task)
        assert [o.hardware for o in offers] == expected
        result = m.submit("g", task)
        actual = json.loads(m.db.one(DEV, result["device_lease"])["spec_actual_json"])
        assert actual["hardware"] == expected[0]
        assert m.stop(result["run"])


def test_cost_order_preserves_currency_slots_and_filters_unaffordable_offers(tmp_path):
    backend = catalog(tmp_path)
    backend.catalog = [
        Offer("mock", "H100", 64, 100, "CU", 8),
        Offer("mock", "G4", 64, 100, "USD", 0.01),
        Offer("mock", "L4", 64, 100, "CU", 2),
    ]
    with closing(LocalMaster(tmp_path, {"mock": backend})) as m:
        m.create_grant(Grant("g", ("mock",), budgets={"CU": Budget(max_total=3), "USD": Budget()}))
        task = TaskSpec(("train",), prefer="cost")
        assert [o.hardware for o in m.plan("g", task)] == ["L4", "G4"]
        run = m.submit("g", task)
        assert m.db.one(DEV, run["device_lease"])["billing_unit"] == "CU"
        assert m.stop(run["run"])
        speed = replace(task, prefer="speed")
        assert m.plan("g", speed)[0].hardware == "G4"
        run = m.submit("g", speed)
        assert m.db.one(DEV, run["device_lease"])["billing_unit"] == "USD"
        assert m.stop(run["run"])


@pytest.mark.parametrize("allowed", [["L4"], {"mock": ["L4"]}])
def test_grant_policy_enforced_on_all_entry_points(tmp_path, allowed):
    with closing(LocalMaster(tmp_path, {"mock": catalog(tmp_path)})) as m:
        m.create_grant(
            Grant(
                "g",
                ("mock",),
                budgets={"CU": Budget()},
                allowed_hardware=allowed,
                max_duration_s=60,
                max_handoff_s=7,
                allow_extension=False,
            )
        )
        task = TaskSpec(("train",), duration_s=30)
        assert [o.hardware for o in m.plan("g", task)] == ["L4"]
        with pytest.raises(CapacityUnavailable):
            m.submit("g", replace(task, needs=HardwareNeeds(("H100",))))
        for invalid in (replace(task, duration_s=61), replace(task, keep_warm_s=8)):
            for op in (m.plan, m.submit):
                with pytest.raises(OrchError, match="grant policy"):
                    op("g", invalid)
        result = m.submit("g", task)
        with pytest.raises(OrchError, match="handoff"):
            m.set_handoff(result["device_lease"], 8)
        with pytest.raises(OrchError, match="extension"):
            m.extend(result["run"], 1)
        assert m.stop(result["run"])
        m.create_grant(
            Grant("locked", ("mock",), budgets={"CU": Budget()}, allow_reuse=False, max_duration_s=35)
        )
        result = m.submit("locked", task)
        with pytest.raises(OrchError, match="duration"):
            m.extend(result["run"], 6)
        with pytest.raises(OrchError, match="reuse"):
            m.submit("locked", task, reuse_device=result["device_lease"])
        with pytest.raises(OrchError, match="handoff"):
            m.set_handoff(result["device_lease"], 1)
        with pytest.raises(OrchError, match="handoff"):
            m.submit("locked", replace(task, keep_warm_s=1))
        assert m.stop(result["run"])


def test_shared_account_reservations_serialized_across_targets_and_grants(tmp_path):
    providers = {name: catalog(tmp_path, name, "shared") for name in ("east", "west")}
    barrier = Barrier(2)
    task = TaskSpec(("train",), needs=HardwareNeeds(("G4",)))
    with closing(LocalMaster(tmp_path, providers)) as m:
        for name in providers:
            m.create_grant(Grant(name, (name,), budgets={"CU": Budget(min_balance=4)}))

        def reserve(name):
            with closing(LocalMaster(tmp_path, providers)) as other:
                assert other.plan(name, task)
                barrier.wait(timeout=8)
                try:
                    return other.submit(name, task)
                except BalanceBelowFloor:
                    return name

        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(reserve, providers))
        (winner,) = [r for r in results if isinstance(r, dict)]
        (loser,) = [r for r in results if isinstance(r, str)]
        with pytest.raises(BalanceBelowFloor):
            m.plan(loser, task)
        assert m.stop(winner["run"])
        assert m.plan(loser, task)


@pytest.mark.parametrize("field", ["code", "inputs", "input_roots"])
def test_task_plan_checks_sources_and_budget(tmp_path, field):
    source = tmp_path / "source"
    source.mkdir()
    path = source / "train.py"
    path.write_text("pass")
    (tmp_path / "targets.toml").write_text("""
[storage.private]
type="local"
root="source"
volume_id="offline"
""")
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g", ("mock",), (str(source),), budgets={"CU": Budget(max_total=0)}))
        task = TaskSpec(("train",))
        with pytest.raises(BudgetExceeded):
            m.plan("g", task)
        value = {"code": str(path), "inputs": (str(path),), "input_roots": (str(source),)}[field]
        for op in (m.plan, m.submit):
            with pytest.raises(NoCompatibleAccess):
                op("g", replace(task, **{field: value}))
        assert not m.leases()


def test_old_grant_migration_and_longer_authorized_window(tmp_path):
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("old"))
        with m.db.transaction() as c:
            c.execute("ALTER TABLE grants DROP COLUMN policy_json")
    (tmp_path / "targets.toml").write_text('[compute.local]\nhardware="T4"\ngpus=[]\n')
    with closing(LocalMaster(tmp_path)) as m:
        legacy = call(m, "grant_show", {"grant_id": "old"})["structuredContent"]["data"]
        assert legacy["max_handoff_s"] == 900 and legacy["allow_reuse"]
        task = TaskSpec(("train",), duration_s=1800, keep_warm_s=901)
        with pytest.raises(OrchError, match="handoff"):
            m.plan("old", task)
        m.create_grant(Grant("new", max_handoff_s=1200))
        assert m.plan("new", task)[0].hardware == "T4"


def test_cli_mcp_policy_defaults_and_overrides(tmp_path):
    def cli(*args):
        result = subprocess.run(
            ["ml-orch-v2", "--json", "--root", str(tmp_path), *args],
            capture_output=True,
            timeout=15,
            check=True,
            creationflags=FLAGS,
        )
        return json.loads(result.stdout)["data"]

    grant = {
        "allowed_compute": ["mock"],
        "allowed_hardware": ["H100", "L4"],
        "budgets": {"CU": {}},
        "default_prefer": "cost",
    }
    assert cli("grant", "create", "g", json.dumps(grant))["default_prefer"] == "cost"
    task = job()
    assert cli("plan", "g", json.dumps(task))[0]["hardware"] == "L4"
    assert cli("plan", "g", json.dumps(task), "--prefer", "speed")[0]["hardware"] == "H100"
    with closing(LocalMaster(tmp_path)) as m:
        args = {"grant_id": "g", "spec": task}
        assert call(m, "plan", args)["structuredContent"]["data"][0]["hardware"] == "L4"
        res = call(m, "run_submit", args | {"prefer": "speed", "wait": True})["structuredContent"][
            "data"
        ]
        assert res["task_result"] == "succeeded"
        assert json.loads(m.db.one(DEV, res["device_lease"])["spec_actual_json"])["hardware"] == "H100"
