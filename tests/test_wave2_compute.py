"""Offline checks for process identity, AutoDL control and remote health probes."""

import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ml_orch_v2.adapters import _process, compute_local, health
from ml_orch_v2.adapters.compute_autodl import AutoDLAdapter, ReverseTunnelManager
from ml_orch_v2.adapters.remote import RemoteConfig
from ml_orch_v2.diagnostics import Diagnostics
from ml_orch_v2.types import (
    BootstrapFailed,
    CapacityBusy,
    EnsureSpec,
    Json,
    Offer,
    PendingVerify,
    TaskSpec,
)


def test_local_peer_and_tunnel_verify_birth_on_a_pidfd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pidops = Mock()
    pidops.pidfd_open.return_value = 9
    signals = Mock()
    monkeypatch.setattr(_process, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(_process, "os", pidops)
    monkeypatch.setattr(_process, "signal", signals)
    stat = b"25 (a ) b) S " + b"0 " * 18 + b"101 0"
    monkeypatch.setattr(Path, "read_bytes", Mock(return_value=stat))
    (tmp_path / "pid").write_text("25")
    (tmp_path / "alive").write_bytes(b"\x0025")
    (tmp_path / "birth").write_text("100")
    compute_local.terminate_peer(tmp_path)
    signals.pidfd_send_signal.assert_not_called()
    pidops.close.assert_called_once_with(9)

    (tmp_path / "birth").write_text("101")
    compute_local.terminate_peer(tmp_path)
    signals.pidfd_send_signal.assert_called_once_with(9, signals.SIGKILL)
    poller = Mock()
    poller.poll.return_value = [(9, 1)]
    monkeypatch.setattr(_process, "select", SimpleNamespace(poll=lambda: poller, POLLIN=1))
    _process.terminate_pid(25, 101)
    signals.pidfd_send_signal.assert_called_with(9, signals.SIGTERM)
    poller.poll.assert_called_once_with(2000)
    assert pidops.close.call_count == 3


def test_tunnel_extends_ports_but_respects_release(tmp_path: Path) -> None:
    proc = Mock(pid=25, stdout=None, stderr=None)
    proc.poll.return_value = None
    live: dict[int, int] = {}

    def spawn(cmd: list[str]) -> Mock:
        live[proc.pid] = 101
        return proc

    launch, stop = Mock(side_effect=spawn), Mock(side_effect=lambda pid, birth: live.pop(pid))
    manager = ReverseTunnelManager(
        RemoteConfig(),
        lambda *args: ["ssh"],
        "IGNORED",
        launcher=launch,
        process_birth=live.get,
        terminate_pid=stop,
    )
    manager.ensure(tmp_path, "example.org", 22, (9001,))
    manager.ensure(tmp_path, "example.org", 22, (9002,))
    manager.ensure(tmp_path, "example.org", 22, (9001,))
    stop.assert_called_once_with(25, 101)
    assert json.loads((tmp_path / "tunnel.json").read_text())["ports"] == [9001, 9002]
    (tmp_path / "release").touch()
    manager.stop_locked(tmp_path)
    manager.maybe_heal(tmp_path)
    assert not live
    assert launch.call_count == 2 and not (tmp_path / "tunnel.json").exists()


@pytest.mark.parametrize("key", ["instance_uuid", "uuid", "image_uuid"])
def test_inventory_handles_multiple_pages(tmp_path: Path, key: str) -> None:
    rows = [{key: "a"}, {key: "b"}]
    api = Mock(
        side_effect=[
            {
                "code": "Success",
                "data": {"list": [row], "page_index": str(i), "result_total": 2, "max_page": 2},
            }
            for i, row in enumerate(rows, 1)
        ]
    )
    adapter = AutoDLAdapter(root=tmp_path, api_client=api)
    inventory = adapter.list_private_images if key == "image_uuid" else adapter.list_instances
    assert inventory() == rows
    assert [call.args[2]["page_index"] for call in api.call_args_list] == [1, 2]


@pytest.mark.parametrize(
    "last",
    [
        {"list": []},
        {"list": [{"image_uuid": "a"}]},
        {"list": [{"image_uuid": True}]},
        {"list": [{"image_uuid": " "}]},
        {"list": [{"image_uuid": "b"}], "max_page": 1},
        {"list": [{"image_uuid": "b"}], "page_index": 2.5},
        {"list": [{"image_uuid": "b"}], "result_total": False},
    ],
)
def test_bad_image_page_never_returns_a_partial_inventory(tmp_path: Path, last: Json) -> None:
    api = Mock(
        side_effect=[
            {"code": "Success", "data": {"list": [{"image_uuid": "a"}], "max_page": 2}},
            {"code": "Success", "data": last},
        ]
    )
    with pytest.raises(OSError, match="inventory"):
        AutoDLAdapter(root=tmp_path, api_client=api).list_private_images()


def test_release_uses_backend_ref_but_rejects_conflicting_evidence(tmp_path: Path) -> None:
    slot = tmp_path / "d" / "1"
    slot.mkdir(parents=True)
    (slot / "active").write_text("orch-d")
    api = Mock(
        side_effect=[
            {"code": "Success", "data": {"list": []}},
            {"code": "Success", "data": {"status": "stopped", "name": "orch-d"}},
            {"code": "Success", "data": {"assets": 5000}},
        ]
    )
    adapter = AutoDLAdapter(root=tmp_path, api_client=api, release_mode="stop")
    assert adapter.release("d", "actual").clean
    assert (slot / "instance_uuid").read_text() == "actual"
    assert api.call_args_list[1].args[1].endswith("instance_uuid=actual")
    assert not adapter.release("d", "different").clean
    assert api.call_count == 3


@pytest.mark.parametrize("state", ["running", "unstarted", "unreachable"])
def test_bootstrap_reconciles_once_without_restarting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    slot = tmp_path / "d" / "1"
    slot.mkdir(parents=True)
    adapter = AutoDLAdapter(root=tmp_path, api_client=Mock())
    start = Mock(side_effect=TimeoutError())
    status = Mock(side_effect=OSError()) if state == "unreachable" else Mock(return_value=state)
    monkeypatch.setattr(adapter, "start", start)
    monkeypatch.setattr(adapter, "state", status)
    spec = EnsureSpec(Offer("autodl", "4090D", 60, 50), TaskSpec(("train",)), "d:1:t")
    (slot / "task").write_text(spec.fence)
    args = slot, spec, "actual", "example.org", 22, time.time() + 60, time.time() + 120
    if state == "running":
        adapter._bootstrap(*args)
        assert (slot / "active").read_text() == "actual"
    else:
        with pytest.raises(PendingVerify if state == "unreachable" else BootstrapFailed):
            adapter._bootstrap(*args)
        assert (slot / "uncertain").exists()
    start.assert_called_once()
    status.assert_called_once_with(
        slot, deadline=min(args[-2:]), cancelled=start.call_args.kwargs["cancelled"]
    )


def test_api_latency_and_error_codes_exclude_payloads(tmp_path: Path) -> None:
    diag = Diagnostics(tmp_path, {}, override="INFO")
    api = Mock(
        side_effect=[
            {"code": "Success", "data": {"assets": 1000}},
            {"code": "NoGPU", "msg": "private-message"},
            TimeoutError("private-timeout"),
        ]
    )
    adapter = AutoDLAdapter(root=tmp_path, api_client=api)
    with diag.scope():
        assert adapter.balance() == 1
        with pytest.raises(CapacityBusy):
            adapter._api("POST", "/private-path", {"private-body": "test"})
        with pytest.raises(TimeoutError):
            adapter.balance()
    records = list(diag.records())
    assert [r.get("error_code") for r in records] == [None, "CAPACITY_UNAVAILABLE", "TIMEOUT"]
    assert all(r["op"] == "autodl" and r["duration_ms"] >= 0 for r in records)
    assert "private-" not in diag.file(0).read_text()


@pytest.mark.parametrize(
    ("model", "name", "ok"),
    [
        ("Pro6000", "NVIDIA RTX PRO 6000 Blackwell Server Edition", True),
        ("RTX-PRO-6000", "NVIDIA RTX Pro6000 Blackwell Workstation Edition", True),
        ("Pro6000", "NVIDIA RTX 6000 Ada Generation", False),
        ("Pro6000", "NVIDIA RTX PRO 60000", False),
        ("5090-32G", "NVIDIA GeForce RTX 5090", True),
        ("RTX5090", "NVIDIA GeForce RTX 5090 D", False),
        ("4090D", "NVIDIA GeForce RTX 4090 D", True),
        ("4090-48G", "NVIDIA GeForce RTX 4090", True),
        ("4080S-32G", "NVIDIA GeForce RTX 4080 SUPER", True),
        ("4080S-32G", "NVIDIA GeForce RTX 4080", False),
        ("3090-48G", "NVIDIA GeForce RTX 3090", True),
    ],
)
def test_local_and_embedded_health_match_the_same_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    model: str,
    name: str,
    ok: bool,
) -> None:
    monkeypatch.setattr(subprocess, "run", Mock(return_value=SimpleNamespace(stdout="0, " + name)))
    assert health.probe(str(tmp_path), model, (0,), False)[1] is ok
    script = health.source(str(tmp_path), model, (0,), False)
    exec(script, {})  # noqa: S102 - exercise our generated probe with a mocked nvidia-smi
    assert json.loads(capsys.readouterr().out)[1] is ok


@pytest.mark.parametrize(("spec", "model"), [("pro6000-p", "Pro6000"), ("custom", "gpu")])
def test_health_requests_known_model_and_all_allocated_gpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spec: str, model: str
) -> None:
    adapter = AutoDLAdapter(root=tmp_path, shapes={"pair": (spec, 2, 120, 100, 4.4)}, api_client=Mock())
    monkeypatch.setattr(adapter, "_find_instances_for_did", Mock(return_value=[{"status": "running"}]))
    monkeypatch.setattr(adapter, "execute", Mock(return_value="[100, true]"))
    source = Mock(return_value="probe")
    monkeypatch.setattr(health, "source", source)
    assert adapter.health_check("d", hardware="pair").healthy
    assert source.call_args.args[1:] == (model, (0, 1), False)
