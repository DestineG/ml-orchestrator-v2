"""Offline AutoDL dispatch, ownership and absence races across controllers."""

import http.client
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest
from test_autodl_ownership import API
from test_r6_autodl import SPEC

from ml_orch_v2.adapters import compute_autodl, remote
from ml_orch_v2.adapters.compute_autodl import AutoDLAdapter
from ml_orch_v2.master import DEV, LocalMaster
from ml_orch_v2.types import (
    BootstrapFailed,
    Budget,
    CapacityUnavailable,
    Grant,
    Json,
    PendingVerify,
    TaskSpec,
)


@pytest.fixture
def connection(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    conn = MagicMock(host="127.0.0.1")
    conn.request.side_effect = AssertionError("unexpected POST")
    monkeypatch.setattr(http.client, "HTTPConnection", Mock(return_value=conn))
    return conn


def paid_adapter(root: Path, pin: str | None, monkeypatch: pytest.MonkeyPatch) -> AutoDLAdapter:
    ad = AutoDLAdapter(
        root=root,
        pinned_instance_uuid=pin,
        api_base="http://127.0.0.1",
        runner=Mock(side_effect=AssertionError("unexpected SSH")),
        shapes={"4090D": ("4090D", 1, 60, 50, 2.2)},
        mounted_volumes=("local",),
        network_zones=("local",),
    )
    monkeypatch.setattr(ad, "balance", lambda: 50.0)
    monkeypatch.setattr(ad._client, "token", lambda: "test-token")
    monkeypatch.setattr(ad._client, "instance_snapshot", lambda uid: {"status": "shutdown"})
    return ad


@pytest.mark.parametrize("pin", [None, "vm"])
def test_release_during_last_task_read_blocks_post(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, connection: MagicMock, pin: str | None
) -> None:
    ad = paid_adapter(tmp_path, pin, monkeypatch)
    reading, resume = Event(), Event()
    task = tmp_path / "d/1/task"
    original = Path.read_text

    def read(path: Path, *args: Any, **kwargs: Any) -> str:
        if path == task and connection.connect.called:
            reading.set()
            assert resume.wait(5)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    now = time.time()
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(ad.ensure, "d", SPEC, now + 60, now + 90)
        try:
            assert reading.wait(5)
            (tmp_path / "d/release").touch()
        finally:
            resume.set()
        with pytest.raises(CapacityUnavailable):
            job.result(timeout=5)
    connection.request.assert_not_called()
    assert not (tmp_path / "owner").exists()


@pytest.mark.parametrize("stage", ["connect", "socket"])
def test_pre_dispatch_timeout_cannot_own_a_later_external_boot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, connection: MagicMock, stage: str
) -> None:
    ad = paid_adapter(tmp_path, "vm", monkeypatch)
    failing = connection.connect if stage == "connect" else connection.sock.settimeout
    failing.side_effect = TimeoutError("before POST")
    now = time.time()
    with pytest.raises(CapacityUnavailable):
        ad.ensure("d", SPEC, now + 60, now + 90)
    connection.request.assert_not_called()
    connection.close.assert_called_once()
    assert not (tmp_path / "owner").exists()
    for name in ("pending", "powering_on", "instance_uuid", "uncertain", "active"):
        assert not (tmp_path / "d/1" / name).exists()
    api = API()
    api.add("vm", "manual", "running")
    peer = AutoDLAdapter(root=tmp_path, pinned_instance_uuid="vm", api_client=api)
    result = peer.release("d")
    assert result.clean and result.never_created
    assert not api.events and api.instances["vm"]["status"] == "running"


@pytest.mark.parametrize("pin", [None, "vm"])
def test_failed_intent_write_is_not_an_ambiguous_post(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pin: str | None
) -> None:
    api = API()
    if pin:
        api.add(pin, "manual", "shutdown")
    ad = AutoDLAdapter(root=tmp_path, pinned_instance_uuid=pin, api_client=api)

    def fail_at_dispatch(path: Path, value: str) -> None:
        if path.name == "pending" or (path.name == "powering_on" and path.exists()):
            raise OSError("failed publication")
        remote.write_marker(path, value)

    monkeypatch.setattr(compute_autodl, "write_marker", fail_at_dispatch)
    now = time.time()
    with pytest.raises(CapacityUnavailable):
        ad.ensure("d", SPEC, now + 60, now + 90)
    assert not api.events and not (tmp_path / "owner").exists()
    assert ad.release("d").never_created


@pytest.mark.parametrize("outcome", ["cancel_during_connect", "out_of_stock"])
def test_concurrent_inventory_cannot_commit_provisional_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, connection: MagicMock, outcome: str
) -> None:
    root = tmp_path / "slots/autodl"
    ad = paid_adapter(root, "vm", monkeypatch)
    api = API()
    api.add("vm", "manual", "shutdown")
    observer = AutoDLAdapter(root=root, pinned_instance_uuid="vm", api_client=api)
    with (
        closing(LocalMaster(tmp_path, {"autodl": ad})) as master,
        closing(LocalMaster(tmp_path, {"autodl": observer})) as peer,
    ):
        master.create_grant(Grant("g", ("autodl",), budgets={"CNY": Budget(50)}))

        def inspect(*args: object) -> None:
            did = (root / "owner").read_text().partition(":")[0]
            assert (root / did / "1/instance_uuid").read_text() == "vm"
            inventory, _ = peer._inventory("autodl", did)
            row = peer.db.one(DEV, did)
            assert not inventory
            assert row["creation_state"] == "UNKNOWN" and row["backend_ref"] is None
            if outcome == "cancel_during_connect":
                (root / did / "release").touch()

        if outcome == "cancel_during_connect":
            connection.connect.side_effect = inspect
        else:
            connection.request.side_effect = inspect
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = b'{"code":"OutOfStock"}'
        master.submit("g", TaskSpec(("train",), duration_s=60, acquire_timeout_s=1000))
        connection.connect.assert_called_once()
        assert connection.request.call_count == int(outcome == "out_of_stock")
        row = peer.db.one("SELECT * FROM device_leases")
        assert row["creation_state"] == "NEVER_CREATED" and row["backend_ref"] is None
        assert row["device_released"] and not row["cleanup_pending"]
        assert not (root / "owner").exists() and not api.events


@pytest.mark.parametrize("terminal", ["deleted", "released", None])
def test_known_create_requires_visibility_before_not_found_can_prove_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal: str | None
) -> None:
    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    api = API()
    api.overrides.update(create={"code": "Success", "data": "vm"}, snapshot={"code": "InstanceNotFound"})
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    with pytest.raises(BootstrapFailed):
        ad.ensure("d", SPEC, 1060, 1090)
    slot = tmp_path / "d/1"
    assert (slot / "instance_uuid").read_text() == "vm"
    assert float((slot / "pending").read_text()) == 1180
    assert not ad.release("d", "vm").clean
    assert not (tmp_path / "d/released").exists()

    def observe(method: str, path: str, body: Json | None, timeout: float) -> Json:
        nonlocal now
        if terminal is None and "/snapshot?" in path:
            now = 1180.0
        return api(method, path, body, timeout)

    peer = AutoDLAdapter(root=tmp_path, api_client=observe)
    if terminal == "deleted":
        api.add("vm", "orch-d", terminal)
    elif terminal == "released":
        api.overrides["snapshot"] = {"code": "Success", "data": {"status": terminal}}
    else:
        now = 1179.0
        assert not peer.release("d").clean and now == 1180.0
    proof = peer.release("d")
    assert proof.clean and not proof.never_created and api.events == ["create"]
    assert not (slot / "pending").exists()


@pytest.mark.parametrize("stage", ["power_off", "release", "snapshot"])
def test_pending_create_rejects_transient_absence_during_shutdown(tmp_path: Path, stage: str) -> None:
    slot = tmp_path / "d/1"
    slot.mkdir(parents=True)
    (slot / "instance_uuid").write_text("vm")
    (slot / "pending").write_text(str(time.time() + 120))
    api = API()
    api.add("vm", "orch-d", "running" if stage == "power_off" else "shutdown")
    api.overrides[stage] = {"code": "InstanceNotFound"}
    ad = AutoDLAdapter(root=tmp_path, api_client=api)
    assert not ad.release("d").clean
    assert (slot / "pending").exists() and not (tmp_path / "d/released").exists()


@pytest.mark.parametrize(("pin", "create_by"), [(None, 2000), ("vm", 2000), (None, 1060)])
def test_slow_marker_still_covers_dispatch_relative_visibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    connection: MagicMock,
    pin: str | None,
    create_by: float,
) -> None:
    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    ad = paid_adapter(tmp_path, pin, monkeypatch)
    marker = tmp_path / "d/1" / ("powering_on" if pin else "pending")

    def slow_write(path: Path, value: str) -> None:
        nonlocal now
        remote.write_marker(path, value)
        if connection.connect.called and path == marker:
            now += 20.0

    def lost_ack(*args: object) -> None:
        assert now >= 1020
        expected = now + ad.pending_verify_timeout_s
        assert float(marker.read_text()) >= min(expected, create_by + 120)
        if not pin:
            assert float(marker.read_text()) <= create_by + 120
        raise TimeoutError("lost POST response")

    monkeypatch.setattr(compute_autodl, "write_marker", slow_write)
    connection.request.side_effect = lost_ack
    with pytest.raises(PendingVerify):
        ad.ensure("d", SPEC, create_by, 2100)
    connection.request.assert_called_once()
    api = API()
    if pin:
        api.add(pin, "manual", "shutdown")
    peer = AutoDLAdapter(root=tmp_path, pinned_instance_uuid=pin, api_client=api)
    now = min(now + ad.pending_verify_timeout_s, create_by + 120) - 1
    assert not peer.release("d").clean
    now = float(marker.read_text())
    assert peer.release("d").clean
