"""Cold-start regressions. Subprocess fixtures keep their state under tmp_path."""

import http.client
import json
import os
import ssl
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace

import pytest
from test_e2e_chaos_stress import CKPT, PY, job, until

from ml_orch_v2.adapters.compute_local import LocalProcessCompute
from ml_orch_v2.adapters.storage_gdrive import GDriveAdapter, RcloneTransport
from ml_orch_v2.agent.node_agent import lock_agent
from ml_orch_v2.master import DEV, TASK, LocalMaster, costs
from ml_orch_v2.protocols import canonical
from ml_orch_v2.types import (
    BalanceBelowFloor,
    Budget,
    Grant,
    OrchError,
    ReadOnlyViolationError,
    TaskSpec,
)
from ml_orch_v2.workflow import WorkflowEngine


class MeteredCPU(LocalProcessCompute):
    """Runs the actual supervisor. Read a mutable local account on each quote."""

    def offers(self, needs):
        amount = json.loads((self.root / "balance").read_text())
        return [
            replace(
                super().offers(needs)[0], billing_unit="CU", rate_per_hour=3600, account_balance=amount
            )
        ]


def test_account_floor_across_grants_and_live_extension(tmp_path):
    provider = MeteredCPU(tmp_path / "cpu")
    balance = provider.root / "balance"
    balance.write_text("100")
    with closing(LocalMaster(tmp_path, {"local": provider})) as master:
        for g in ["a", "b"]:
            master.create_grant(Grant(g, budgets={"CU": Budget(min_balance=55)}))
        spec = TaskSpec.parse(job("import time; time.sleep(20)"))
        t = master.submit("a", spec)
        try:
            with pytest.raises(BalanceBelowFloor):
                master.submit("b", spec)
            master.extend(t["run"], 2)
            before = master.leases()[0]["stop_by"]
            for value in ("83", "null"):
                balance.write_text(value)
                with pytest.raises(BalanceBelowFloor):
                    master.extend(t["run"], 2)
            assert master.leases()[0]["stop_by"] == before
            until(lambda: master.db.one(TASK, t["run"])["last_heartbeat_at"])
            seen = master.db.one(DEV, t["device_lease"])["last_seen_at"]
            time.sleep(0.1)
        finally:
            master.stop(t["run"])
        final = master.db.one(DEV, t["device_lease"])
        assert final["last_seen_at"] >= seen + 0.09
        with master.db.transaction() as c:
            assert costs(c, "a", "CU")[1] >= 0.1


# Minimal CLI implementation backed by files. A kernel lock proves the child
# really exited, including on Windows, without probing an unrelated PID.
RCLONE = r"""
import json,os,sys,time
from pathlib import Path
from ml_orch_v2.agent.node_agent import lock_agent
root=Path(__file__).parent
flag,cmd,*args=sys.argv[1:]
assert flag=="--drive-skip-shortcuts"
def path(s):
    assert s.startswith("test:")
    p=root/"objects"/s[5:]
    assert p.resolve().is_relative_to(root)
    p.parent.mkdir(parents=True,exist_ok=True)
    return p
if cmd=="rcat":
    p=path(args[0])
    data=sys.stdin.buffer.read()
    print("notice: no JSON prefix",file=sys.stderr,flush=True)
    if data==b"state":
        with (root/"locked").open("w+b") as f:
            lock_agent(f.fileno())
            attempt=len(list(root.glob("attempt-*")))+1
            (root/f"attempt-{attempt}").write_text(str(os.getpid()))
            mode=(root/"mode").read_text()
            if mode=="stall" or mode=="retry" and attempt<=2:
                time.sleep(20)
            for n in range(1,6):
                if mode=="progress": time.sleep(.24)
                print(json.dumps({"stats":{"bytes":n}}),file=sys.stderr,flush=True)
    p.write_bytes(data)
elif cmd=="cat":
    p=path(args[0])
    if not p.exists(): sys.exit(4)
    if (root/"mode").read_text()=="partial":
        sys.stdout.buffer.write(b"x")
        sys.exit(1)
    sys.stdout.buffer.write(p.read_bytes())
elif cmd=="moveto":
    src,dst=map(path,args[-2:])
    if "--immutable" in args: assert not dst.exists()
    if dst.name=="latest.json" and (root/"mode").read_text()=="move":
        with (root/"moving").open("w+b") as f:
            lock_agent(f.fileno())
            (root/"renaming").touch()
            time.sleep(20)
    src.replace(dst)
elif cmd=="deletefile":
    path(args[0]).unlink(missing_ok=True)
elif cmd=="lsjson":
    base=path(args[-1])
    print(json.dumps([{"Path":p.relative_to(base).as_posix(),"Size":p.stat().st_size}
                      for p in base.rglob("*") if p.is_file()]))
else:
    raise AssertionError(cmd)
"""


def drive_at(root, mode):
    script = root / "rclone.py"
    script.write_text(RCLONE)
    (root / "mode").write_text(mode)
    return GDriveAdapter(RcloneTransport((PY, str(script))))


def unlocked(path):
    try:
        with path.open("r+b") as f:
            lock_agent(f.fileno())
        return True
    except OSError:
        return False


@pytest.mark.parametrize("mode", ["progress", "retry", "stall", "move"])
def test_rclone_real_pipes_stderr_final_retries_and_revocation(tmp_path, mode):
    drive = drive_at(tmp_path, mode)
    with closing(LocalMaster(tmp_path, storage=drive)) as master:
        master.create_grant(Grant("g", managed_output_prefix="gdrive://test/runs"))
        spec = TaskSpec.parse(job(CKPT, stall_timeout_s=0.85, duration_s=14))
        t = master.submit("g", spec)
        try:
            until((tmp_path / "attempt-1").exists)
            if mode in ("stall", "move"):
                marker = tmp_path / "locked"
                if mode == "move":
                    until((tmp_path / "renaming").exists)
                    marker = tmp_path / "moving"
                assert not unlocked(marker)
                master.stop(t["run"])
                until(lambda: unlocked(marker), timeout=3)
                until(lambda: not list(tmp_path.rglob(".part-*")), timeout=3)
                assert not list(tmp_path.rglob("latest.json"))
                assert not master.status(t["run"])["checkpoint"]
            else:
                result = master.wait(t["run"])
                assert result["task_result"] == "succeeded"
                assert master.fetch(t["run"], result["checkpoint"]) == b"state"
                assert len(list(tmp_path.glob("attempt-*"))) == (3 if mode == "retry" else 1)
                assert drive.latest("gdrive://test/runs/" + t["task_lease"])["seq"] == 7
                assert unlocked(tmp_path / "locked")
        finally:
            master.stop(t["run"])


def test_real_drive_quoted_names_and_canonical_prune(tmp_path):
    drive = drive_at(tmp_path, "normal")
    ns = "gdrive://test/outputs"
    keep = drive.put(ns, "output", 1, "file a", [b"ok"])
    drive.put(ns, "output", 2, "file b", [b"remove"])
    assert drive.prune(ns, frozenset({"GDRIVE://TEST/outputs/output/1/file a"})) == 1
    assert b"".join(drive.get(keep.uri)) == b"ok"
    with pytest.raises(ReadOnlyViolationError):
        drive.transport.path("gdrive://C/windows")
    assert canonical("s3://BUCKET/key") == "s3://bucket/key"
    assert canonical(tmp_path.as_uri().replace("file://", "file://LOCALHOST")) == tmp_path.resolve()
    with closing(LocalMaster(tmp_path, storage=drive)) as master:
        with pytest.raises(ReadOnlyViolationError):
            master.create_grant(Grant("bad", managed_output_prefix="."))
        master.create_grant(Grant("g", readonly_roots=(ns,), managed_output_prefix="gdrive://test/runs"))
        source = master.seal(keep.uri, "dataset")
        duplicate = master.seal(drive.put(ns, "output", 3, "file a", [b"x"]).uri, "dataset")
        with pytest.raises(OrchError, match="duplicate"):
            master.submit("g", TaskSpec(("bad",), inputs=(source, duplicate)))
        script = """import pathlib,os
assert (pathlib.Path(os.environ["ML_INPUT_DIR"])/"file a").read_bytes()==b"ok"
(pathlib.Path(os.environ["ML_OUTPUT_DIR"])/"sum #1").write_bytes(b"ok")
"""
        run = master.submit(
            "g", TaskSpec.parse(job(script, inputs=[source], required_outputs=["sum #1"]))
        )
        result = master.wait(run["run"])
        assert result["task_result"] == "succeeded" and set(result["outputs"]) == {"sum #1"}


def reap(root, did):
    script = """from pathlib import Path
import sys
from ml_orch_v2.adapters.compute_local import LocalProcessCompute
p=LocalProcessCompute(Path(sys.argv[1]))
assert not p.children and p.inspect(sys.argv[2])[0].state=="running"
assert p.release(sys.argv[2]).clean
assert not p.inspect(sys.argv[2])
"""
    subprocess.run([PY, "-c", script, str(root), did], check=True, timeout=8)


def test_cross_process_reap_real_agent_and_wedged_startup(tmp_path):
    from ml_orch_v2.adapters.compute_local import AGENT, windows_identity

    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g"))
        provider = m.compute["local"]
        t = m.submit("g", TaskSpec.parse(job("import time;print('alive',flush=True);time.sleep(20)")))
        slot, child = next(iter(provider.children.items()))
        try:
            until(lambda: "alive" in m.logs(t["run"])["tail"])
            assert int((slot / "pid").read_text()) == child.pid
            reap(provider.root, t["device_lease"])
            child.wait(timeout=3)
            m.reconcile()
            assert not m.leases()
        finally:
            m.stop(t["run"])
    # Supervisor holds its lock but is still blocked on the configuration pipe.
    slot = tmp_path / "stuck/1"
    slot.mkdir(parents=True)
    with subprocess.Popen(
        [getattr(sys, "_base_executable", PY), "-I", "-B", str(AGENT)], cwd=slot, stdin=subprocess.PIPE
    ) as p:
        try:
            (slot / "pid").write_text(str(p.pid))
            if sys.platform == "win32":
                (slot / "birth").write_text(str(windows_identity(p.pid)))
            until(lambda: (slot / "alive").exists() and (slot / "alive").stat().st_size > 1)
            reap(tmp_path, "stuck")
            assert p.wait(timeout=2) != 0 and (slot / "lost").exists()
        finally:
            if p.poll() is None:
                p.kill()


@pytest.mark.parametrize("dynamic", [False, True])
def test_collaborative_stop_warm_window_and_readonly_cleanup(tmp_path, dynamic):
    script = """import os,time,pathlib
for key in ("ML_WORK_DIR","ML_CKPT_DIR","ML_OUTPUT_DIR"):
    f=pathlib.Path(os.environ[key])/"protected"
    f.write_text("data")
    f.chmod(0o444)
print("ready",flush=True)
while not pathlib.Path(os.environ['ML_STOP_FILE']).exists(): time.sleep(.02)
time.sleep(.6)
print("drained")
"""
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g"))
        spec = TaskSpec.parse(
            job(script, graceful_stop_s=2, keep_warm_s=0 if dynamic else 2, required_outputs=["missing"])
        )
        t = m.submit("g", spec)
        did = t["device_lease"]
        if dynamic:
            m.set_handoff(did, 2)
            assert m.db.one(DEV, did)["keep_warm_until"] is None
        until(lambda: "ready" in m.logs(t["run"])["tail"])
        assert not m.stop(t["run"], keep_device=True)
        result = m.wait(t["run"])
        assert result["task_result"] == "stopped" and not result["device_released"]
        assert "drained" in m.logs(t["run"])["tail"] and not list(tmp_path.rglob("sandbox"))
        assert m.db.one(DEV, did)["keep_warm_until"] == m.db.one(TASK, t["run"])["ended_at"] + 2
        assert m.release(did)


def test_resume_obeys_limit(tmp_path):
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g", max_retries_per_run=1))
        first = m.submit("g", TaskSpec.parse(job(CKPT)))
        assert m.wait(first["run"])["checkpoint"]
        second = m.resume(first["run"])
        assert m.wait(second["run"])["checkpoint"]
        with pytest.raises(OrchError, match="retry limit"):
            m.resume(second["run"])


def test_no_wait_keeps_real_proxy_until_receipt(tmp_path):
    def cli(*args):
        output = subprocess.run(
            ["ml-orch-v2", "--root", str(tmp_path), "--json", *args],
            check=True,
            capture_output=True,
            timeout=12,
        )
        return json.loads(output.stdout)["data"]

    cli("grant", "create", "g")
    spec = job(CKPT + ";import time;time.sleep(1.2)")
    first = cli("run", "submit", "g", json.dumps(spec), "--no-wait")
    assert first["phase"] == "running"

    def completed(t):
        status = cli("run", "status", t["run"])
        if status["phase"] == "ended":
            assert status["task_result"] == "succeeded" and status["receipt"]
            return status

    assert until(lambda: completed(first))["checkpoint"]
    second = cli("run", "resume", first["run"], "--no-wait")
    assert second["phase"] == "running" and until(lambda: completed(second))["checkpoint"]
    cli("wf", "create", "w", "g", json.dumps({"a": spec}))
    node = cli("wf", "tick", "w", "--no-wait")["nodes"]["a"]
    assert node["status"] == "running" and until(lambda: completed(node))["checkpoint"]
    assert cli("wf", "tick", "w")["status"] == "succeeded"


def test_mcp_subprocess_export_root_and_no_overwrite(tmp_path):
    state = tmp_path / "state"
    with closing(LocalMaster(state)) as m:
        m.create_grant(Grant("g"))
        run = m.wait(m.submit("g", TaskSpec.parse(job(CKPT)))["run"])
    exports = state / "exports"
    exports.mkdir()
    existing = exports / "existing"
    existing.write_bytes(b"intact")
    outside = tmp_path / "outside"
    blocked = [
        str(state / "state.db"),
        str(outside),
        str(exports / ".." / "targets.toml"),
        "../file",
        str(existing),
    ]
    if os.name == "nt":
        blocked.append("existing:stream")
    try:
        (exports / "link").symlink_to(outside)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
    else:
        blocked.append("link")
    args = {"run": run["run"], "ref": run["checkpoint"]}
    calls = [
        ("lease_list", None),
        *(("run_fetch", args | {"destination": f}) for f in blocked + ["ok.ckpt"]),
        ("events", {}),
    ]
    payload = "\n\n".join(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": i,
                "method": "tools/call",
                "params": {"name": name, "arguments": kw},
            }
        )
        for i, (name, kw) in enumerate(calls)
    )
    p = subprocess.run(
        ["ml-orch-v2-mcp", "--root", str(state)],
        input='{"jsonrpc":"2.0","id":"init","method":"initialize"}\n' + payload + "\n\n",
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    rows = [json.loads(line) for line in p.stdout.splitlines()]
    assert rows.pop(0)["result"]["capabilities"]["tools"] == {}
    assert [r["id"] for r in rows] == list(range(len(calls)))
    assert [r["result"]["isError"] for r in rows] == [False, *([True] * len(blocked)), False, False]
    assert existing.read_bytes() == b"intact" and (exports / "ok.ckpt").read_bytes() == b"state"
    assert not outside.exists() and not (state / "targets.toml").exists()
    with closing(LocalMaster(state)) as m:
        assert m.db.one("PRAGMA integrity_check")["integrity_check"] == "ok"


def test_watch_real_tls_eof_and_reconnect(tmp_path):
    from ml_orch_v2.adapters.storage_local import LocalFSStorage

    source = tmp_path / "inputs"
    source.mkdir()
    item = source / "file"
    item.write_text("ok")
    failures = []

    class TLSInputs(LocalFSStorage):
        def get(self, uri):
            if not failures:
                # Feed OpenSSL an actual EOF during its handshake.
                incoming = ssl.MemoryBIO()
                tls = ssl.create_default_context().wrap_bio(
                    incoming, ssl.MemoryBIO(), server_hostname="localhost"
                )
                incoming.write_eof()
                try:
                    tls.do_handshake()
                except ssl.SSLEOFError as exc:
                    failures.append(exc)
                    raise
            yield from super().get(uri)

    with closing(LocalMaster(tmp_path, storage=TLSInputs())) as master:
        master.create_grant(Grant("g", readonly_roots=(str(source),)))
        engine = WorkflowEngine(master)
        engine.create("tls", "g", {"n": job(inputs=[str(item)])})
        delays = []

        def sleep(seconds):
            delays.append(seconds)
            time.sleep(seconds)

        assert engine.watch("tls", interval=0.04, sleep=sleep)["status"] == "succeeded"
        assert len(failures) == 1 and delays[0] == 1


def test_dag_independent_ready_nodes_and_reference_validation(tmp_path):
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g", max_concurrent_devices=1))
        wf = WorkflowEngine(m)
        with pytest.raises(OrchError, match="undeclared output"):
            wf.create("typo", "g", {"a": job(), "b": job(deps=["a"], inputs=["@a/no-such-output"])})
        wf.create("steps", "g", {"a": job("raise SystemExit(2)"), "b": job(), "c": job(deps=["b"])})
        first = wf.tick("steps", wait=True)
        assert first["status"] == "active" and first["nodes"]["a"]["status"] == "failed"
        assert wf.watch("steps", interval=0.05)["nodes"]["c"]["status"] == "succeeded"
        wf.create("capacity", "g", {"a": job(needs={"preferences": ["missing"]}), "b": job()})
        nodes = wf.tick("capacity", wait=True)["nodes"]
        assert nodes["a"]["status"] == "pending" and nodes["b"]["status"] == "succeeded"


def test_simultaneous_dispatch_real_masters(tmp_path):
    with closing(LocalMaster(tmp_path)) as m:
        m.create_grant(Grant("g"))
        engine = WorkflowEngine(m)
        engine.create("w", "g", {"one": job("import time; time.sleep(.4)")})
        start = threading.Barrier(8, timeout=10)

        def compete(_):
            with closing(LocalMaster(tmp_path)) as peer:
                wf = WorkflowEngine(peer)
                start.wait()
                return wf.tick("w", wait=True)["nodes"]["one"]

        with ThreadPoolExecutor(8) as pool:
            nodes = list(pool.map(compete, range(8)))
        assert len({node["run"] for node in nodes}) == 1
        assert {node["status"] for node in nodes} == {"succeeded"}
        assert len(m.db.rows("SELECT * FROM task_leases")) == 1


PROVIDER_CLI = r"""
import json,sys,time
from pathlib import Path
root=Path(__file__).parent
cmd,*args=sys.argv[1:]
if cmd=="colab":
    if args[0]=="usage":
        print("Balance:",(root/"balance").read_text(),"CU")
    elif args[0]=="sessions":
        for file in root.glob("orch-*"):
            print(f"[{file.name}] {file.read_text()}")
        if (root/"anonymous").exists():
            print("[?] mystery-endpoint")
    elif args[0]=="new":
        if (root/"uncertain").exists():
            print("lost contact",file=sys.stderr)
            sys.exit(1)
        (root/args[2]).write_text("endpoint-"+args[2])
    elif args[0]=="stop":
        (root/args[2]).unlink(missing_ok=True)
elif cmd=="ssh":
    session=root/sys.argv[sys.argv.index("--")+1].split("@")[1]
    while session.exists(): time.sleep(.03)
elif cmd=="sbatch":
    if (root/"error").exists():
        print((root/"error").read_text(),file=sys.stderr)
        sys.exit(1)
    name=next(x.split("=")[1] for x in args if x.startswith("--job-name="))
    (root/"job").write_text("901|"+name+"|RUNNING")
    print("901")
elif cmd=="squeue":
    if (root/"job").exists(): print((root/"job").read_text())
elif cmd=="scancel":
    assert args==["901"]
    (root/"job").unlink()
else: sys.exit(9)
"""


def subprocess_provider(tmp_path):
    from ml_orch_v2.adapters.remote import run

    script = tmp_path / "provider.py"
    script.write_text(PROVIDER_CLI)

    def invoke(argv, *, input=None, timeout):
        return run([PY, str(script), *argv], input=input, timeout=timeout)

    return invoke


def test_colab_anonymous_and_late_named_recovery_real_cli(tmp_path):
    from ml_orch_v2.adapters.compute_colab import ColabAdapter

    backend = ColabAdapter(root=tmp_path / "slots", runner=subprocess_provider(tmp_path))
    balance = tmp_path / "balance"
    balance.write_text("100")
    with closing(LocalMaster(tmp_path, {"colab": backend})) as m:
        m.create_grant(Grant("g", ("colab",), budgets={"CU": Budget()}))
        spec = TaskSpec(("trainer",), duration_s=60)
        a = m.submit("g", spec)
        b = m.submit("g", spec)
        did = a["device_lease"]
        sibling = tmp_path / ("orch-" + b["device_lease"])
        try:
            balance.write_text("98.25")
            m.reconcile()
            assert m.db.one(DEV, did)["balance_after"] == 98.25
            m.extend(b["run"], 10)
            assert (
                float((backend.root / b["device_lease"] / "1/stop_by").read_text())
                == m.db.one(DEV, b["device_lease"])["stop_by"]
            )
            balance.write_text("97")
            assert m.stop(a["run"])
            assert m.db.one(DEV, did)["balance_after"] == 97
            assert json.loads(m.db.events()[-1]["payload_json"])["balance_delta"] == 3
            orphan = tmp_path / ("orch-" + did)
            orphan.write_text("late")
            m.reconcile()
            assert sibling.exists() and not orphan.exists() and not m.status(b["run"])["device_released"]
            assert m.db.one(DEV, did)["release_reason"] == "LATE_CREATE"
            (tmp_path / "uncertain").touch()
            (tmp_path / "anonymous").touch()
            pending = m.submit("g", spec)
            d = pending["device_lease"]
            # Simulate visibility grace already over. Anonymous evidence must still veto release.
            (backend.root / d / "1/pending").write_text("0")
            assert not m.release(d)
            assert any("mystery-endpoint" in row["payload_json"] for row in m.db.events())
            assert sibling.exists() and (tmp_path / "anonymous").exists()
            (tmp_path / "anonymous").unlink()
            assert m.release(d)
        finally:
            for lease in m.leases():
                m.release(lease["device_lease_id"])


def test_real_sbatch_failures_and_extension_refusal(tmp_path):
    from test_m2_backends_wf_mcp import assignment

    from ml_orch_v2.adapters.compute_slurm import SlurmAdapter
    from ml_orch_v2.types import CapacityUnavailable

    backend = SlurmAdapter("cpu", 16, 100, root=tmp_path / "slots", runner=subprocess_provider(tmp_path))
    for i, error in enumerate(
        ["QOSMaxJobsPerUserLimit", "Requested node configuration is not available"]
    ):
        (tmp_path / "error").write_text(error)
        with pytest.raises(CapacityUnavailable, match=error):
            backend.ensure(
                f"d{i}",
                replace(assignment(backend.offer), fence=f"d{i}:1:t"),
                time.time() + 20,
                time.time() + 60,
            )
        assert backend.release(f"d{i}").clean
    (tmp_path / "error").unlink()
    with closing(LocalMaster(tmp_path, {"slurm": backend})) as m:
        m.create_grant(Grant("g", ("slurm",)))
        t = m.submit("g", TaskSpec(("trainer",)))
        d = m.leases()[0]
        with pytest.raises(OrchError, match="wall time"):
            m.extend(t["run"], 5)
        assert m.leases()[0]["stop_by"] == d["stop_by"]
        assert m.stop(t["run"]) and not (tmp_path / "job").exists()


def test_ssh_popen_ephemeral_port_and_live_deadline(tmp_path):
    from test_m2_backends_wf_mcp import assignment

    from ml_orch_v2.adapters.compute_ssh import SSHAdapter
    from ml_orch_v2.adapters.remote import run, tunnel

    script = tmp_path / "ssh.py"
    script.write_text("""import sys,socket,time
from pathlib import Path
s=socket.socket()
s.bind(("127.0.0.1",0))
port=s.getsockname()[1]
assert "127.0.0.1:0:127.0.0.1:8765" in sys.argv
assert "ServerAliveInterval=15" in sys.argv and "ServerAliveCountMax=3" in sys.argv
print(f"Allocated port {port} for remote forward to 127.0.0.1:8765",file=sys.stderr,flush=True)
data=sys.stdin.read()
assert f"http://127.0.0.1:{port}" in data
Path(__file__).with_suffix(".ready").touch()
time.sleep(10)
""")
    backend = SSHAdapter("target", (0,), "cpu", 16, 100, root=tmp_path)
    slot = tmp_path / "d1/1"
    slot.mkdir(parents=True)
    tunnel(run, [PY, str(script)], "target", slot, assignment(backend.offer), time.time() + 8)
    try:
        until(script.with_suffix(".ready").exists)
        backend.set_deadline("d1", 1, time.time() + 60)
        time.sleep(0.3)
        assert not (slot / "lost").exists()
    finally:
        backend.set_deadline("d1", 1, time.time() - 31)
    until((slot / "lost").exists, timeout=3)


def test_finalizing_active_upload_survives_heartbeat_cutoff(tmp_path):
    drive = drive_at(tmp_path, "progress")
    with closing(LocalMaster(tmp_path, storage=drive)) as m:
        m.create_grant(Grant("g", managed_output_prefix="gdrive://test/runs"))
        t = m.submit("g", TaskSpec.parse(job(CKPT, stall_timeout_s=8, heartbeat_timeout_s=2)))
        until(
            lambda: (
                m.status(t["run"])["phase"] == "finalizing" and m.db.rows("SELECT * FROM active_uploads")
            )
        )
        m.reconcile(now=time.time() + 4)
        assert m.status(t["run"])["phase"] == "finalizing"
        assert m.wait(t["run"])["checkpoint"] and not m.db.rows("SELECT * FROM active_uploads")


class LocalClient(LocalProcessCompute):
    def ensure(self, did, spec, *args):
        self.issued = spec
        return super().ensure(did, spec, *args)


def test_real_http_read_failure_and_midbody_abort(tmp_path):
    from urllib.parse import urlsplit

    backend = LocalClient(tmp_path / "slots")
    drive = drive_at(tmp_path, "normal")
    data = "gdrive://test/data"
    src = drive.put(data, "output", 1, "input", [b"initial"]).uri
    with closing(LocalMaster(tmp_path, {"local": backend}, storage=drive)) as master:
        master.create_grant(
            Grant("g", readonly_roots=(data,), managed_output_prefix="gdrive://test/runs")
        )
        ref = master.seal(src, "dataset")
        t = master.submit(
            "g",
            TaskSpec.parse(job("import time;print('running',flush=True);time.sleep(15)", inputs=[ref])),
        )
        spec = backend.issued
        headers = {"X-Lease-Fence": spec.fence, "Authorization": "Bearer " + spec.token}
        try:
            until(lambda: "running" in master.logs(t["run"])["tail"])
            drive.transport.delete(src)
            with closing(http.client.HTTPConnection(urlsplit(spec.proxy_url).netloc, timeout=3)) as conn:
                conn.request("GET", "/v1/in/" + ref, headers=headers)
                assert conn.getresponse().status == 503
            drive.put(data, "output", 1, "input", [b"initial"])
            (tmp_path / "mode").write_text("partial")
            with closing(http.client.HTTPConnection(urlsplit(spec.proxy_url).netloc, timeout=3)) as conn:
                conn.request("GET", "/v1/in/" + ref, headers=headers)
                response = conn.getresponse()
                assert response.status == 200
                with pytest.raises(http.client.IncompleteRead) as error:
                    response.read()
                assert error.value.partial == b"x"
        finally:
            master.stop(t["run"])


@pytest.mark.parametrize("revoke", [True, False])
def test_proxy_returns_exact_status_and_reaps_rcat(tmp_path, revoke):
    from test_e2e_chaos_stress import request

    backend = LocalClient(tmp_path / "slots")
    drive = drive_at(tmp_path, "stall")
    with closing(LocalMaster(tmp_path, {"local": backend}, storage=drive)) as m:
        m.create_grant(Grant("g", managed_output_prefix="gdrive://test/runs"))
        t = m.submit("g", TaskSpec.parse(job("import time;time.sleep(15)", stall_timeout_s=1.5)))
        try:
            with ThreadPoolExecutor(1) as pool:
                future = pool.submit(request, backend.issued, "out/checkpoint/7?seq=7", b"state", "PUT")
                until((tmp_path / "attempt-1").exists)
                if revoke:
                    m.stop(t["run"])
                status, _ = future.result(timeout=5)
                assert status == (403 if revoke else 504)
                until(lambda: unlocked(tmp_path / "locked"), timeout=2)
                assert not m.db.rows("SELECT * FROM active_uploads")
                assert not list(tmp_path.rglob("latest.json"))
        finally:
            m.stop(t["run"])


def test_agent_https_starts_tls_before_sending_credentials(tmp_path):
    import socket

    from ml_orch_v2.agent.node_agent import Agent

    with socket.socket() as server, ThreadPoolExecutor(1) as pool:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        server.settimeout(4)
        url = f"https://127.0.0.1:{server.getsockname()[1]}"
        agent = Agent(
            {
                "task": job(),
                "token": "local-only",
                "fence": "d:1:t",
                "proxy_url": url,
                "stop_by": time.time() + 10,
            },
            tmp_path,
        )
        future = pool.submit(agent.request, "heartbeat", {})
        link, _ = server.accept()
        with link:
            hello = link.recv(4096)
            assert hello.startswith(b"\x16\x03") and b"local-only" not in hello
        with pytest.raises((ssl.SSLError, ConnectionError)):
            future.result(timeout=5)
