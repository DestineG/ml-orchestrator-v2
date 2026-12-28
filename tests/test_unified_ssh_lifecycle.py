"""Offline contract tests for attached SSH, strict deadlines and shared wallets."""

import io
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
from unittest.mock import Mock

import pytest

from ml_orch_v2.adapters import _transport, compute_autodl, compute_ssh, remote
from ml_orch_v2.adapters.compute_mock import MockCloudCompute
from ml_orch_v2.adapters.compute_ssh import SSHAdapter
from ml_orch_v2.adapters.registry import settings, targets
from ml_orch_v2.master import DEV, LocalMaster, costs
from ml_orch_v2.types import (
    STRICT_DEADLINE_SQL,
    BalanceBelowFloor,
    BootstrapFailed,
    Budget,
    CapacityUnavailable,
    EnsureSpec,
    Grant,
    HardwareNeeds,
    PendingVerify,
    TaskSpec,
    classify_lifecycle,
    is_strict_deadline,
)

MANAGED = {
    "billing_unit": "CU",
    "rate_per_hour": 3.0,
    "power_on_command": ("start", "private-argument"),
    "stop_command": ("stop", "gpu"),
    "status_command": ("state",),
}


class Host:
    def __init__(self):
        self.calls = []
        self.state = "stopped"
        self.fail = set()

    def __call__(self, argv, *, input=None, timeout):
        assert isinstance(argv, list) and 0 < timeout <= 60
        op = argv[0]
        if op == "ssh":
            assert argv[argv.index("--") + 1] in ("alice@545server4", "lab")
            if "start_new_session=True" in input:
                op = "launch"
            elif "killpg" in input:
                op = "cleanup"
            elif "sys.version_info" in input:
                op = "probe"
            else:
                op = "inspect"
        self.calls.append(op)
        if op in self.fail:
            raise TimeoutError("private-argument")
        if op == "start":
            self.state = "running"
        elif op == "stop":
            self.state = "stopped"
        output = {"state": self.state, "probe": "3.11", "inspect": "running"}.get(op, "")
        return subprocess.CompletedProcess(argv, 0, output, "")


def adapter(root, runner, *, host="alice@545server4", **kwargs):
    return SSHAdapter(host, (0,), "L4", 32, 128, root=root, runner=runner, **kwargs)


def launch(ssh, did="d", **kwargs):
    spec = EnsureSpec(ssh.offer, TaskSpec(("train",)), f"{did}:1:t", **kwargs)
    return ssh.ensure(did, spec, time.time() + 10, time.time() + 100)


@pytest.mark.parametrize("unit,rate,strict", [("NONE", 0, False), ("CU", 0, True), ("CU", 1, True)])
def test_lifecycle_and_sql_agree_at_stop_by(tmp_path, unit, rate, strict):
    runner = Host()
    ssh = adapter(
        tmp_path / "ssh",
        runner,
        billing_unit=unit,
        rate_per_hour=rate,
        release_mode="cleanup",
        mounted_volumes=("local",),
        network_zones=("local",),
    )
    assert "lifecycle" not in asdict(ssh.offer)
    assert not ssh.offer.balance_refreshable
    assert ssh.offer.lifecycle == ("paid_attached" if strict else "free_attached")
    assert classify_lifecycle("ephemeral", unit, rate) == "paid_ephemeral"
    with closing(LocalMaster(tmp_path, {"ssh": ssh})) as master:
        master.create_grant(Grant("g", ("ssh",), budgets={"CU": Budget()}))
        did = master.submit("g", TaskSpec(("train",), duration_s=30, receipt_grace_s=17))["device_lease"]
        row = master.db.one(DEV, did)
        assert row["ownership"] == "attached" and is_strict_deadline(row) is strict
        assert bool(master.db.rows(f"SELECT 1 FROM device_leases WHERE {STRICT_DEADLINE_SQL}")) is strict
        master.reconcile(row["stop_by"])
        assert bool(master.db.one(DEV, did)["device_released"]) is strict
        if not strict:
            assert "cleanup" not in runner.calls
            master.reconcile(row["stop_by"] + 17)
        assert runner.calls.count("cleanup") == 1 and not master.leases()


@pytest.mark.parametrize(
    "options",
    [
        {"lifecycle": "paid_ephemeral"},
        {"lifecycle": "free_attached", "billing_unit": "USD"},
        {"lifecycle": "free_attached", "rate_per_hour": 1},
        {"lifecycle": "free_attached", "stop_command": ("stop",)},
        {"lifecycle": "free_attached", "power_on_command": ("start",)},
        {"lifecycle": "paid_attached"},
        {"lifecycle": "paid_attached", "rate_per_hour": 2},
        {"rate_per_hour": 1, "release_mode": "cleanup"},
        {"billing_unit": "NONE", "rate_per_hour": 1, "stop_command": ("stop",)},
        {"billing_unit": "USD"},
        {"billing_unit": "USD", "lifecycle": "paid_attached"},
        {"billing_unit": "USD", "power_on_command": ("start",)},
        MANAGED | {"release_mode": "cleanup"},
        MANAGED | {"billing_unit": "NONE"},
        MANAGED | {"physical_host_id": " "},
        {"power_on_command": ("start",)},
        {"stop_command": ("stop",)},
        {"release_mode": "stop"},
        {"release_mode": "stop", "billing_unit": "USD"},
        {"release_mode": "destroy"},
        {"rate_per_hour": float("nan")},
        {"billing_unit": "USD", "rate_per_hour": float("inf")},
        {"billing_unit": "USD", "rate_per_hour": -1},
        {"port": 0},
        {"port": 65536},
        {"port": True},
        {"usage_cache_ttl_s": -1},
        {"ready_timeout_s": 0},
        {"reverse_tunnel": "false"},
        {"tunnel_launcher": Mock()},
        {"balance_command": [False]},
    ],
)
def test_invalid_settings_fail_before_io(tmp_path, options):
    with pytest.raises(ValueError):
        adapter(tmp_path, Host(), **options)


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize(
    "field",
    [
        "ram_gb",
        "disk_gb",
        "rate_per_hour",
        "account_balance",
        "ready_timeout_s",
        "startup_timeout_s",
        "control_timeout_s",
        "usage_cache_ttl_s",
    ],
)
def test_ssh_rejects_nonfinite_and_boolean_numbers(tmp_path, field, value):
    runner = Mock()
    opts = {"ram_gb": 16, "disk_gb": 100, **MANAGED, field: value}
    with pytest.raises(ValueError, match=field):
        SSHAdapter("lab", (), "cpu", root=tmp_path, runner=runner, **opts)
    runner.assert_not_called()


def test_legacy_positive_rate_remains_strict_even_without_billing_unit():
    row = {"ownership": "attached", "billing_unit": "NONE", "rate_per_hour": 1.0}
    assert classify_lifecycle(**row) == "paid_attached" and is_strict_deadline(row)


@pytest.mark.parametrize(
    "key", ["power_on_command", "stop_command", "status_command", "balance_command"]
)
def test_argv_only(tmp_path, key):
    with pytest.raises(ValueError, match=key):
        adapter(tmp_path, Host(), **(MANAGED | {key: "vmctl off gpu"}))


@pytest.mark.parametrize("pin,mode", [(None, "paid_ephemeral"), ("pinned", "paid_attached")])
def test_autodl_policy_matches_pin(tmp_path, pin, mode):
    config = {
        "root": tmp_path,
        "pinned_instance_uuid": pin,
        "api_client": Mock(return_value={"data": {}}),
    }
    for lifecycle in ("auto", mode):
        ad = compute_autodl.AutoDLAdapter(**config, lifecycle=lifecycle)
        assert ad.lifecycle == mode
        assert {o.lifecycle for o in ad.offers(HardwareNeeds())} == {mode}
    for other in {"free_attached", "paid_attached", "paid_ephemeral"} - {mode}:
        with pytest.raises(ValueError, match="lifecycle"):
            compute_autodl.AutoDLAdapter(**config, lifecycle=other)


def test_targets_toml_identity_and_explicit_zones(tmp_path):
    common = """
host = "lab"
gpus = [0]
hardware = "L4"
ram_gb = 32
disk_gb = 100
ssh_identity = "key files/lab"
reverse_tunnel = true
port = 2222
"""
    (tmp_path / "targets.toml").write_text(f"""
[ssh]
{common}
[compute.rental]
type = "ssh"
{common.replace('host = "lab"', 'host = "rental"')}
billing_unit = "USD"
network_zones = ["vpn"]
power_on_command = ["on", "rental"]
stop_command = ["off", "rental"]
status_command = ["state"]
balance_command = ["wallet"]
ready_timeout_s = 5
usage_cache_ttl_s = 2
""")
    config = settings(tmp_path)
    registry = targets(tmp_path / "slots", config, state_root=tmp_path)
    rental = registry["rental"]
    for ssh in (registry["ssh"], rental):
        assert ssh.ssh[-4:] == ["-p", "2222", "-i", str(tmp_path / "key files/lab")]
    assert registry["ssh"].capabilities.network_zones == {"internet", "ssh_tunnel"}
    assert rental.capabilities.network_zones == {"vpn"}
    assert rental.power_on_command == ("on", "rental") and rental.release_mode == "stop"
    assert (rental.ready_timeout_s, rental.usage_cache_ttl_s) == (5, 2)
    config["compute"]["rental"]["stop_command"] = "shutdown"
    with pytest.raises(ValueError, match="stop_command"):
        targets(tmp_path / "slots", config, state_root=tmp_path)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "control,other",
    [
        (MANAGED, {"port": 22}),
        (MANAGED, MANAGED),
        (MANAGED, {"billing_unit": "USD", "release_mode": "cleanup"}),
        ({"billing_unit": "USD", "stop_command": ("stop",)}, {}),
        ({"billing_unit": "USD", "stop_command": ("stop",), "release_mode": "cleanup"}, {}),
        (MANAGED | {"port": 2203}, {"ssh_args": ["-p", "2203"]}),
        (MANAGED | {"port": 2203}, {"ssh_args": ["-oPort=2203"]}),
        (
            MANAGED | {"host": "lab.invalid"},
            {"host": "alias", "ssh_args": ["-o", "HostName='lab.invalid'"]},
        ),
        (
            MANAGED | {"host": "lab.invalid"},
            {"host": "alias", "ssh_args": ["-o", "HostName=lab.invalid # training host"]},
        ),
        (
            MANAGED | {"host": "lab.invalid", "port": 2203},
            {"host": "alias", "ssh_args": ["-o", 'HostName "lab.invalid"', "-oPort='2203' # lab"]},
        ),
        (
            MANAGED | {"host": "alice@LAB.invalid.", "port": 2203},
            {"host": "ssh://bob@lab.invalid:2203"},
        ),
        (
            MANAGED | {"host": "alice@LAB.invalid.", "port": 2203},
            {"host": "bob@lab.invalid", "ssh_args": ["-oHostName=%h", "-p2203"]},
        ),
        (
            MANAGED | {"host": "lab.invalid", "port": 2203},
            {"host": "ssh://lab:2222", "ssh_args": ["-oHostName=%h.invalid", "-p2203"]},
        ),
        (MANAGED | {"host": "2001:db8::1"}, {"host": "ssh://bob@[2001:0db8::1]"}),
        (MANAGED | {"physical_host_id": "A"}, {"physical_host_id": "B"}),
        (
            MANAGED | {"physical_host_id": "node-1"},
            {"host": "other", "port": 2222, "physical_host_id": "NODE-1"},
        ),
    ],
)
def test_power_controls_require_exclusive_ssh_host(tmp_path, reverse, control, other):
    options = {"type": "ssh", "hardware": "L4", "ram_gb": 16, "disk_gb": 100}
    first = options | {"host": "alice@LAB.", "gpus": [0]} | control
    second = options | {"host": "bob@lab", "gpus": [1]} | other
    pair = (first, second) if not reverse else (second, first)
    with pytest.raises(ValueError, match="physical host"):
        targets(tmp_path, {"targets": {"first": pair[0], "second": pair[1]}})


@pytest.mark.parametrize(
    "host,args",
    [
        ("ssh://lab.invalid:99999", []),
        ("ssh://lab.invalid/path", []),
        ("ssh://bob@:2203", []),
        ("lab.invalid", ["-oHostName=%n"]),
        ("alias", ["-oHostName='lab.invalid"]),
        ("alias", ["-oHostName=lab.invalid extra"]),
        ("alias", ["-oPort=22#ambiguous"]),
    ],
)
def test_uncomparable_ssh_destination_fails_at_registration(tmp_path, host, args):
    options = {
        "host": host,
        "ssh_args": args,
        "gpus": [0],
        "hardware": "L4",
        "ram_gb": 16,
        "disk_gb": 100,
    }
    with pytest.raises(ValueError, match="SSH"):
        targets(tmp_path, {"ssh": options})


def test_injected_ssh_targets_protect_power_hosts_and_allow_unmanaged_sharing(tmp_path):
    runner = Host()
    first = adapter(tmp_path / "first", runner)
    other = adapter(tmp_path / "second", runner, billing_unit="CU", release_mode="cleanup")
    with closing(LocalMaster(tmp_path, {"first": first, "second": other})):
        pass
    managed = adapter(tmp_path / "managed", runner, **MANAGED)
    with pytest.raises(ValueError, match="physical host"):
        LocalMaster(tmp_path, {"first": first, "managed": managed})
    distinct = adapter(tmp_path / "distinct", runner, port=2202)
    uri = adapter(tmp_path / "uri", runner, host="ssh://bob@545server4:2203")
    with closing(LocalMaster(tmp_path, {"managed": managed, "distinct": distinct, "uri": uri})):
        pass
    assert not runner.calls


def test_transport_exports_and_python_deadline():
    assert compute_ssh.cleanup_lease is compute_autodl.cleanup_lease is _transport.cleanup_lease
    assert compute_autodl.ReverseTunnelManager is _transport.ReverseTunnelManager
    assert compute_autodl._extract_loopback_ports is _transport.extract_loopback_ports
    assert compute_autodl.HOST_RE is _transport.HOST_RE
    config = remote.RemoteConfig(python="/env with spaces/python")
    argv = _transport.build_ssh_args(config, ssh_args=("-4",), accept_new=True)
    assert "-4" in argv and "StrictHostKeyChecking=accept-new" in argv
    runner = Mock(return_value=subprocess.CompletedProcess([], 0, "3.8\n"))
    assert _transport.probe_python(runner, argv, "lab", config, deadline=time.time() + 5) == (3, 8)
    assert 0 < runner.call_args.kwargs["timeout"] <= 5
    assert runner.call_args.args[0][-4:] == ["lab", "'/env with spaces/python'", "-I", "-"]
    for response in ("3.7", "2.13", "version unknown"):
        runner.return_value = subprocess.CompletedProcess([], 0, response)
        with pytest.raises(OSError):
            _transport.probe_python(runner, argv, "lab", config)
    with pytest.raises(TimeoutError):
        _transport.probe_python(runner, argv, "lab", config, deadline=time.time() - 1)
    assert runner.call_count == 4


@pytest.mark.parametrize("host", ["alice@545server4", "lab"])
def test_forward_heal_and_release_without_os_signals(tmp_path, host):
    runner, processes, live = Host(), [], {}

    def spawn(argv):
        assert argv[argv.index("--") + 1] == host
        assert argv[argv.index("-p") + 1] == "2200"
        assert [argv[i + 1] for i, arg in enumerate(argv) if arg == "-R"] == [
            "[::1]:7100:[::1]:7100",
            "127.0.0.1:7200:127.0.0.1:7200",
        ]
        proc = Mock(pid=99 + len(processes), stdout=io.BytesIO(b"TUNNEL_READY\n"), stderr=io.BytesIO())
        proc.poll.return_value = None
        processes.append(proc)
        live[proc.pid] = 42
        runner.calls.append("tunnel")
        return proc

    def terminate(pid, birth):
        assert live.pop(pid) == birth
        runner.calls.append("tunnel_stop")

    def bind():
        runner.calls.append("bind")
        return {
            "stores": [
                {
                    "driver": "http",
                    "namespace": "http://localhost:7200/jobs",
                    "reads": [{"uri": "http://[::1]:7100/item"}, {"uri": "http://example.org:7300"}],
                }
            ]
        }

    config = dict(
        MANAGED,
        host=host,
        port=2200,
        reverse_tunnel=True,
        tunnel_launcher=spawn,
        process_birth=live.get,
        terminate_pid=terminate,
    )
    ssh = adapter(tmp_path, runner, **config)
    assert ssh.capabilities.lazy_storage_bind and ssh.lazy_storage_bind
    launch(ssh, bind_access=bind)
    assert runner.calls == ["start", "state", "probe", "bind", "tunnel", "launch"]
    assert json.loads((tmp_path / "d/tunnel_desired.json").read_text())["ports"] == [7100, 7200]
    live[99] = 43  # PID recycled. Recover from disk in a new controller.
    peer = adapter(tmp_path, runner, **config)
    assert peer.inspect("d")[0].state == "running"
    assert len(processes) == 2 and all(p.stdout.closed and p.stderr.closed for p in processes)
    assert "tunnel_stop" not in runner.calls
    runner.fail.add("cleanup")
    proof = peer.release("d")
    assert proof.clean and "cleanup" in proof.warning and "private-argument" not in proof.warning
    assert runner.calls[-4:] == ["tunnel_stop", "cleanup", "stop", "state"]
    assert live == {99: 43} and not (tmp_path / "d/tunnel.json").exists()
    assert not peer.inspect() and not (tmp_path / "owner").exists()
    assert ssh.release("d").clean and runner.calls.count("stop") == 1


@pytest.mark.parametrize("failure", ["start", "probe", "bind", "launch"])
def test_power_on_uncertainty_recovers_from_policy(tmp_path, failure):
    runner = Host()
    runner.fail.add(failure)

    def checked_run(argv, **kwargs):
        if argv[0] == "start":
            assert (tmp_path / "owner").read_text() == "d:1:t"
            assert float((tmp_path / "d/1/powering_on").read_text()) > time.time()
            policy = (tmp_path / "d/policy.json").read_text()
            assert json.loads(policy)["host"] == "alice@545server4"
            assert "private-argument" not in policy
            if failure == "start":
                runner.state = "running"  # The provider accepted the operation but lost the ACK.
        if argv[0] == "ssh" and failure == "probe" and "sys.version_info" in kwargs["input"]:
            return subprocess.CompletedProcess(argv, 0, "3.7")
        return runner(argv, **kwargs)

    def bind():
        if failure == "bind":
            raise RuntimeError("private-argument")
        return {}

    ssh = adapter(tmp_path, checked_run, startup_timeout_s=0, **MANAGED)
    ambiguous = failure in {"start", "launch"}
    with pytest.raises(PendingVerify if ambiguous else BootstrapFailed) as error:
        launch(ssh, bind_access=bind)
    assert "private-argument" not in getattr(error.value, "detail", str(error.value))
    assert (tmp_path / "d/1/uncertain").exists() is ambiguous
    assert not (tmp_path / "d/1/active").exists()
    with pytest.raises(PendingVerify):
        launch(ssh)
    assert runner.calls.count("start") == 1
    runner.fail.clear()
    for drift in (
        {"host": "lab"},
        {"port": 2222},
        {"stop_command": ("stop", "other")},
        {"physical_host_id": "other-host"},
    ):
        assert not adapter(tmp_path, runner, **(MANAGED | drift)).release("d").clean
    assert "stop" not in runner.calls
    proof = adapter(tmp_path, runner, **MANAGED).release("d")
    assert proof.clean and runner.state == "stopped"
    assert (tmp_path / "d/released").exists() and not (tmp_path / "owner").exists()


def test_crash_after_power_intent_does_not_release_on_stale_stopped(tmp_path):
    def crash(argv, **kwargs):
        assert argv[0] == "start" and (tmp_path / "d/1/powering_on").exists()
        raise SystemExit

    with pytest.raises(SystemExit):
        launch(adapter(tmp_path, crash, **MANAGED))
    runner = Host()
    peer = adapter(tmp_path, runner, **MANAGED)
    assert peer.inspect("d")[0].state == "unknown"
    assert not peer.release("d").clean
    assert (tmp_path / "owner").exists() and not (tmp_path / "d/released").exists()
    (tmp_path / "d/1/powering_on").write_text("0")
    assert peer.release("d").clean and not (tmp_path / "owner").exists()


def test_async_stop_retries_confirm_status_even_after_boot_intent_removed(tmp_path):
    runner = Host()
    marker = tmp_path / "d/1/powering_on"

    def slow_stop(argv, **kwargs):
        if argv[0] == "start":
            runner(argv, **kwargs)
            raise TimeoutError("start ACK lost")
        if argv[0] == "stop":
            runner.calls.append("stop")
            return subprocess.CompletedProcess(argv, 0, "")
        if argv[0] == "state" and "stop" in runner.calls:
            assert not marker.exists()
        return runner(argv, **kwargs)

    ssh = adapter(tmp_path, slow_stop, **MANAGED)
    with pytest.raises(PendingVerify):
        launch(ssh)
    assert marker.exists()
    assert not ssh.release("d").clean
    assert not marker.exists() and (tmp_path / "owner").is_file()
    assert not (tmp_path / "d/released").exists()
    runner.state = "stopped"
    result = adapter(tmp_path, slow_stop, **MANAGED).release("d")
    assert result.clean and not result.never_created
    assert runner.calls[-1] == "state" and runner.calls.count("stop") == 1
    assert not (tmp_path / "owner").exists()


@pytest.mark.parametrize("state", ["stopped", "running"])
def test_uncertain_start_requires_stop_ack_even_after_ready_deadline(tmp_path, state):
    runner = Host()
    runner.fail.update({"start", "stop"})
    runner.state = state
    ssh = adapter(tmp_path, runner, **MANAGED)
    with pytest.raises(PendingVerify):
        launch(ssh)
    marker = tmp_path / "d/1/powering_on"
    marker.write_text("0")
    assert not ssh.release("d").clean
    assert marker.exists() and (tmp_path / "owner").is_file()
    runner.state = "stopped"
    assert not adapter(tmp_path, runner, **MANAGED).release("d").clean
    assert not (tmp_path / "d/released").exists()
    runner.fail.clear()
    assert ssh.release("d").clean
    assert runner.calls[-2:] == ["stop", "state"]
    assert not (tmp_path / "owner").exists()


@pytest.mark.parametrize("phase", ["start", "bind", "active"])
def test_without_status_only_confirmed_start_can_trust_a_successful_stop(tmp_path, phase):
    runner = Host()
    config = MANAGED | {"status_command": ()}
    ssh = adapter(tmp_path, runner, **config)
    if phase == "start":
        runner.fail.add("start")
        with pytest.raises(PendingVerify):
            launch(ssh)
        (tmp_path / "d/1/powering_on").write_text("0")
    elif phase == "bind":
        with pytest.raises(BootstrapFailed):
            launch(ssh, bind_access=Mock(side_effect=RuntimeError))
    else:
        launch(ssh)
    peer = adapter(tmp_path, runner, **config)
    runner.fail.add("stop")
    assert not peer.release("d").clean
    runner.fail.clear()
    assert peer.release("d").clean is (phase != "start")
    assert (tmp_path / "owner").exists() is (phase == "start")
    assert runner.calls.count("stop") == 2


@pytest.mark.parametrize("owner", [None, "real:1:t"])
def test_unowned_expired_contender_does_not_poison_paid_inspection(tmp_path, owner):
    runner = Host()
    ssh = adapter(tmp_path, runner, **MANAGED)
    contender = tmp_path / "stale/1"
    contender.mkdir(parents=True)
    (contender / "pending").write_text("0")
    if owner:
        launch(ssh, "real")
        assert (tmp_path / "owner").read_text() == owner
    before = list(runner.calls)
    assert not ssh.inspect("stale") and runner.calls == before
    found = ssh.inspect()
    assert [r.device_lease_id for r in found] == (["real"] if owner else [])
    assert runner.calls == before + (["state", "inspect"] if owner else [])
    if owner:
        assert ssh.release("real").clean


@pytest.mark.parametrize("owner", [None, "real:1:t"])
def test_crash_writing_owner_skips_policy_only_contender(tmp_path, monkeypatch, owner):
    def fail_owner_write(path, value):
        if path == tmp_path / "owner":
            raise OSError("owner write failed")
        remote.write_marker(path, value)

    runner = Host()
    runner.fail.add("state")
    ssh = adapter(tmp_path, runner, **MANAGED)
    monkeypatch.setattr(compute_ssh, "write_marker", fail_owner_write)
    with pytest.raises(OSError, match="owner write failed"):
        launch(ssh, "stale")
    assert (tmp_path / "stale/policy.json").is_file()
    assert not (tmp_path / "stale/1/powering_on").exists()
    (tmp_path / "stale/1/pending").write_text("0")
    if owner:
        (tmp_path / "owner").write_text(owner)
    peer = adapter(tmp_path, runner, **MANAGED)
    assert not peer.inspect("stale") and not peer.inspect()
    assert not runner.calls


def test_power_intent_remains_visible_without_owner(tmp_path):
    runner = Host()
    runner.fail.add("start")
    ssh = adapter(tmp_path, runner, **MANAGED)
    with pytest.raises(PendingVerify):
        launch(ssh)
    (tmp_path / "owner").unlink()
    assert ssh.inspect("d")[0].state == "unknown"
    assert runner.calls == ["start", "state"]


@pytest.mark.parametrize("phase", ["ready", "bind", "tunnel"])
@pytest.mark.parametrize("fence", ["release", "cancel"])
def test_cancelled_ssh_setup_does_no_later_work(tmp_path, phase, fence):
    runner = Host()
    cancelled = threading.Event()

    def cancel():
        if fence == "release":
            (tmp_path / "d/release").touch()
        else:
            cancelled.set()

    def with_probe(argv, **kwargs):
        reply = runner(argv, **kwargs)
        if runner.calls[-1] == "probe" and phase == "ready":
            cancel()
        return reply

    def bind():
        runner.calls.append("bind")
        if phase == "bind":
            cancel()
        return {"stores": [{"driver": "http", "namespace": "http://localhost:7100"}]}

    def tunnel(*args, deadline):
        assert time.time() < deadline <= time.time() + 10
        runner.calls.append("tunnel")
        cancel()

    ssh = adapter(tmp_path, with_probe, reverse_tunnel=True, **MANAGED)
    ssh._tunnels.ensure = tunnel
    with remote.transport_guard(cancelled.is_set), pytest.raises(BootstrapFailed):
        launch(ssh, bind_access=bind)
    extra = {"ready": [], "bind": ["bind"], "tunnel": ["bind", "tunnel"]}
    assert runner.calls == ["start", "state", "probe", *extra[phase]]
    assert ssh.release("d").clean and runner.state == "stopped"


@pytest.mark.parametrize("failure", ["python", "bind", "tunnel"])
def test_master_releases_paid_host_immediately_on_prelaunch_failure(tmp_path, failure):
    runner = Host()

    def probe(argv, **kwargs):
        reply = runner(argv, **kwargs)
        if runner.calls[-1] == "probe" and failure == "python":
            reply.stdout = "3.7"
        return reply

    ssh = adapter(
        tmp_path / "ssh",
        probe,
        network_zones=("local",),
        mounted_volumes=("local",),
        reverse_tunnel=True,
        **MANAGED,
    )
    if failure == "tunnel":
        ssh._tunnels.ensure = Mock(side_effect=OSError("private-argument"))
    with closing(LocalMaster(tmp_path, {"ssh": ssh})) as master:
        master.create_grant(Grant("g", ("ssh",), budgets={"CU": Budget()}))
        if failure == "bind":
            master._bind_and_record_expiries = Mock(side_effect=RuntimeError("private-argument"))
        with pytest.raises(BootstrapFailed) as err:
            master.submit("g", TaskSpec(("train",), duration_s=120))
        assert "private-argument" not in str(err.value)
        assert not master.leases() and not (ssh.root / "owner").exists()
    assert runner.state == "stopped" and "launch" not in runner.calls
    assert "cleanup" in runner.calls and runner.calls[-2:] == ["stop", "state"]


def test_power_cli_cannot_start_is_definitive(tmp_path, monkeypatch):
    spawn = Mock(side_effect=FileNotFoundError("private-argument"))
    monkeypatch.setattr(subprocess, "Popen", spawn)
    ssh = adapter(tmp_path, remote.run, **MANAGED)
    with pytest.raises(BootstrapFailed, match="could not start"):
        launch(ssh)
    assert not (tmp_path / "d/1/powering_on").exists()
    proof = ssh.release("d")
    assert proof.clean and proof.never_created and not (tmp_path / "owner").exists()
    spawn.assert_called_once()


def test_stubborn_tunnel_does_not_block_cleanup_or_paid_shutdown(tmp_path):
    runner = Host()
    live = {55: 80}

    def terminate(pid, birth):
        assert (pid, birth) == (55, 80)
        raise RuntimeError("private-argument")

    ssh = adapter(tmp_path, runner, process_birth=live.get, terminate_pid=terminate, **MANAGED)
    launch(ssh)
    tunnel = tmp_path / "d/tunnel.json"
    tunnel.write_text(json.dumps({"pid": 55, "birth": 80}))
    result = ssh.release("d")
    assert not result.clean and "tunnel" in result.warning and "private-argument" not in result.warning
    assert runner.calls[-3:] == ["cleanup", "stop", "state"] and runner.state == "stopped"
    assert tunnel.exists() and (tmp_path / "owner").exists()
    live.clear()
    assert ssh.release("d").clean
    assert not tunnel.exists() and not (tmp_path / "owner").exists()
    assert runner.calls.count("stop") == 1


def test_release_interrupts_an_inflight_tunnel_holding_the_device_lock(tmp_path):
    runner = Host()
    reading, unblock = threading.Event(), threading.Event()

    def delayed_read(size):
        reading.set()
        unblock.wait(6)
        return b""

    proc = Mock(pid=77, stderr=io.BytesIO())
    proc.poll.return_value = None
    proc.stdout.readline.side_effect = delayed_read
    proc.terminate.side_effect = unblock.set
    ssh = adapter(
        tmp_path,
        runner,
        reverse_tunnel=True,
        tunnel_launcher=lambda argv: proc,
        process_birth=lambda pid: 33,
        terminate_pid=Mock(),
        **MANAGED,
    )
    plan = {"stores": [{"driver": "http", "namespace": "http://localhost:7100"}]}
    with ThreadPoolExecutor(2) as pool:
        started = pool.submit(launch, ssh, access_plan=plan)
        try:
            assert reading.wait(3)
            released = pool.submit(ssh.release, "d")
            assert released.result(timeout=3).clean
            with pytest.raises(BootstrapFailed):
                started.result(timeout=3)
        finally:
            unblock.set()
    proc.terminate.assert_called_once()
    assert runner.state == "stopped" and "launch" not in runner.calls
    assert not (tmp_path / "d/tunnel.json").exists() and not (tmp_path / "owner").exists()


def test_stop_must_be_verified_and_retry_accepts_lost_ack(tmp_path):
    runner = Host()
    ssh = adapter(tmp_path, runner, **MANAGED)
    launch(ssh)
    runner.fail.add("stop")
    assert not ssh.release("d").clean
    assert (tmp_path / "owner").exists() and not (tmp_path / "d/released").exists()
    runner.state = "stopped"
    assert ssh.release("d").clean
    assert not (tmp_path / "owner").exists()


def test_paid_cleanup_warns_and_never_stops_host(tmp_path):
    runner = Host()
    ssh = adapter(
        tmp_path, runner, billing_unit="USD", lifecycle="paid_attached", release_mode="cleanup"
    )
    assert ssh.release_mode == "cleanup" and not ssh.capabilities.lazy_storage_bind
    launch(ssh)
    proof = ssh.release("d")
    assert proof.clean and "unmanaged" in proof.warning
    assert runner.calls == ["launch", "cleanup"] and not (tmp_path / "owner").exists()


def test_booting_then_retryable_probe_and_warm_handoff(tmp_path, monkeypatch):
    runner = Host()
    delays = []
    monkeypatch.setattr(time, "sleep", delays.append)

    def boot(argv, **kwargs):
        reply = runner(argv, **kwargs)
        if runner.calls == ["start", "state"]:
            reply.stdout = "booting"
        elif runner.calls[-1] == "probe" and runner.calls.count("probe") == 1:
            reply.returncode = 255
        elif runner.calls[-1] == "inspect":
            reply.stdout = "finished"
        return reply

    ssh = adapter(tmp_path, boot, **MANAGED)
    launch(ssh)
    assert runner.calls == ["start", "state", "state", "probe", "state", "probe", "launch"]
    assert len(delays) == 2
    second = EnsureSpec(ssh.offer, TaskSpec(("train",)), "d:2:t2")
    ssh.ensure("d", second, time.time() + 10, time.time() + 100, reuse_device="d")
    assert runner.calls[-2:] == ["inspect", "launch"] and runner.calls.count("start") == 1
    assert ssh.release("d").clean and runner.calls.count("stop") == 1


def test_stop_only_missing_owner_never_authorizes_host_shutdown(tmp_path):
    runner = Host()
    ssh = adapter(tmp_path, runner, billing_unit="CU", stop_command=("stop",))
    launch(ssh)
    (tmp_path / "owner").unlink()
    assert not ssh.release("d").clean
    assert runner.calls == ["launch"] and not (tmp_path / "d/released").exists()


@pytest.mark.parametrize("stale", ["NaN", "inf", "oops", TimeoutError()])
def test_balance_ttl_does_not_fall_back_to_old_or_static_quote(tmp_path, monkeypatch, stale):
    now = 100
    replies = iter(["10.5", stale])

    def balance(argv, *, timeout):
        assert argv == ["wallet", "name with spaces"]
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return subprocess.CompletedProcess(argv, 0, reply)

    ssh = adapter(tmp_path, balance, account_balance=99, balance_command=("wallet", "name with spaces"))
    assert ssh.offer.balance_refreshable
    monkeypatch.setattr(time, "monotonic", lambda: now)
    assert ssh.offers(HardwareNeeds())[0].account_balance == 10.5
    now += 19
    assert ssh.offers(HardwareNeeds())[0].account_balance == 10.5
    now += 1
    assert ssh.offers(HardwareNeeds())[0].account_balance is None


def test_device_then_root_and_late_cleanup_cannot_stop_successor(tmp_path, monkeypatch):
    stack = threading.local()
    real_lock = remote.slot_lock

    @contextmanager
    def ordered(path, **kwargs):
        held = getattr(stack, "held", ())
        assert tmp_path not in held
        if path == tmp_path:
            assert len(held) == 1 and held[0].parent == tmp_path
        with real_lock(path, timeout=3):
            stack.held = (*held, path)
            try:
                yield
            finally:
                stack.held = held

    monkeypatch.setattr(remote, "slot_lock", ordered)
    monkeypatch.setattr(compute_ssh, "slot_lock", ordered)
    runner, paused, resume = Host(), threading.Event(), threading.Event()

    def slow(argv, **kwargs):
        if "killpg" in (kwargs.get("input") or "") and "start_new_session=True" not in kwargs["input"]:
            paused.set()
            if not resume.wait(5):
                raise TimeoutError("stalled cleanup")
        return runner(argv, **kwargs)

    old = adapter(tmp_path, slow, **MANAGED)
    peer = adapter(tmp_path, runner, **MANAGED)
    launch(old)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(old.release, "d")
        try:
            assert paused.wait(3)
            assert peer.release("d").clean
            launch(peer, "next")
        finally:
            resume.set()
        assert future.result(timeout=3).clean
    assert runner.calls.count("stop") == 1 and runner.state == "running"
    assert (tmp_path / "owner").read_text() == "next:1:t"
    assert peer.release("next").clean


@pytest.mark.parametrize("operation", ["admission", "extension", "cached"])
def test_a2_counterexample_7_refresh_after_shared_wallet_settlement(tmp_path, operation):
    """A reads 10. B settles 3 and clears its reservation. A must see 7 before spending 3."""
    balances = []
    cloud = MockCloudCompute(tmp_path / "cloud", {"A100": "running"})
    cloud.catalog = [replace(cloud.catalog[1], account_balance=10, billing_account_id="shared")]
    cloud.actual_cost = 3
    runner = Host()

    def quote(argv, **kwargs):
        if argv[0] != "balance":
            return runner(argv, **kwargs)
        # A second writer must be able to commit during every provider call.
        with peer.db.transaction() as conn:
            actual, reserved = costs(conn, None, "CU", "shared")
        balances.append(10 - actual)
        if len(balances) == 1:
            assert reserved >= 3
            if operation != "cached":
                peer.stop(other["run"])
        return subprocess.CompletedProcess(argv, 0, str(balances[-1]))

    ssh = adapter(
        tmp_path / "ssh",
        quote,
        billing_unit="CU",
        billing_account_id="shared",
        rate_per_hour=3,
        release_mode="cleanup",
        balance_command=("balance",),
        usage_cache_ttl_s=600,
        network_zones=("local",),
        mounted_volumes=("local",),
    )
    providers = {"mock": cloud, "ssh": ssh}
    with (
        # Register the SSH balance command only on the controller racing settlement.
        closing(LocalMaster(tmp_path, {"mock": cloud})) as peer,
        closing(LocalMaster(tmp_path, providers)) as master,
    ):
        peer.create_grant(Grant("B", ("mock",), budgets={"CU": Budget()}))
        master.create_grant(Grant("A", ("ssh",), budgets={"CU": Budget(min_balance=6)}))
        other = peer.submit("B", TaskSpec(("train",)))
        if operation == "extension":
            # Reserve 1 first. Adding 2 would pass using 10, but must fail using 7.
            ssh._balance_cache = (10, time.monotonic())
            active = master.submit("A", TaskSpec(("train",), duration_s=1200))
            ssh._balance_cache = None
            before = master.db.one(DEV, active["device_lease"])
            with pytest.raises(BalanceBelowFloor):
                master.extend(active["run"], 2400)
            after = master.db.one(DEV, active["device_lease"])
            assert after["stop_by"] == before["stop_by"] and after["worst_case_cost"] == 1
            master.stop(active["run"])
        else:
            if operation == "cached":
                ssh.offers(HardwareNeeds())
                peer.stop(other["run"])
            with pytest.raises(BalanceBelowFloor):
                master.submit("A", TaskSpec(("train",)))
            assert not master.db.rows("SELECT * FROM device_leases WHERE grant_id='A'")
        row = peer.db.one(DEV, other["device_lease"])
        assert row["release_rev"] > 0 and row["device_released"] and row["actual_cost"] == 3
        assert balances == [10, 7]


@pytest.mark.parametrize("same_wallet", [True, False])
def test_wallet_retry_bound_and_unrelated_settlements(tmp_path, same_wallet):
    backend = MockCloudCompute(tmp_path / "slots", {"A100": "running"})
    backend.catalog = [replace(backend.catalog[1], billing_account_id="shared")]
    backend.actual_cost = 1
    with closing(LocalMaster(tmp_path, {"mock": backend})) as peer:
        peer.create_grant(Grant("B", ("mock",), max_concurrent_devices=3, budgets={"CU": Budget()}))
        runs = [peer.submit("B", TaskSpec(("train",)))["run"] for _ in range(3)]
        other = MockCloudCompute(tmp_path / "a", {"A100": "running"})
        offer = replace(backend.catalog[0], billing_account_id="shared" if same_wallet else "other")

        def settle_during_read(needs):
            peer.stop(runs.pop())
            return [offer]

        other.offers = settle_during_read
        with closing(LocalMaster(tmp_path, {"mock": other})) as master:
            master.create_grant(Grant("A", ("mock",), budgets={"CU": Budget(min_balance=6)}))
            if same_wallet:
                with pytest.raises(CapacityUnavailable, match="wallet changed repeatedly"):
                    master.submit("A", TaskSpec(("train",)))
                assert not runs and not master.leases()
            else:
                task = master.submit("A", TaskSpec(("train",)))
                assert len(runs) == 2
                master.stop(task["run"])
