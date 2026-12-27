"""Offline provider hook, tunnel shutdown and numeric configuration regressions."""

import json
import subprocess
import time
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from ml_orch_v2.adapters import _transport, remote
from ml_orch_v2.adapters.compute_autodl import AutoDLAdapter, _extract_loopback_ports
from ml_orch_v2.adapters.compute_colab import ColabAdapter
from ml_orch_v2.types import BootstrapFailed, EnsureSpec, HardwareNeeds, Json, Offer, TaskSpec


@pytest.mark.parametrize("hook", ["balance", "_api"])
def test_cached_and_forced_quotes_use_current_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hook: str
) -> None:
    api = Mock(side_effect=AssertionError("override bypassed"))
    adapter = AutoDLAdapter(root=tmp_path, api_client=api)
    quote = Mock(
        side_effect=[
            12 if hook == "balance" else {"data": {"assets": 12000}},
            4 if hook == "balance" else {"data": {"assets": 4000}},
            OSError("wallet unavailable"),
        ]
    )
    monkeypatch.setattr(adapter, hook, quote)
    needs = HardwareNeeds()
    assert not adapter.offers(needs, eligible=lambda _: False)
    assert not adapter.fresh_offers(needs, eligible=lambda _: False)
    quote.assert_not_called()
    assert adapter.offers(needs)[0].account_balance == 12
    assert adapter.offers(needs)[0].account_balance == 12
    assert adapter.fresh_offers(needs)[0].account_balance == 4
    assert adapter.offers(needs)[0].account_balance == 4
    assert adapter.fresh_offers(needs)[0].account_balance is None
    assert adapter.offers(needs)[0].account_balance is None
    expected = call() if hook == "balance" else call("POST", "/api/v1/dev/wallet/balance", {})
    assert quote.call_args_list == [expected] * 3
    api.assert_not_called()


def test_loopback_access_plan_keyword() -> None:
    plan = {"stores": [{"driver": "http", "namespace": "http://127.0.0.1:9000/jobs"}]}
    assert _extract_loopback_ports(access_plan=plan) == (9000,)
    assert _transport.extract_loopback_ports(access_plan=plan) == (9000,)


class _ShutdownAPI:
    def __init__(self) -> None:
        self.operations: list[str] = []
        self.vm: Json = {"instance_uuid": "vm", "name": "orch-d", "status": "running"}

    def __call__(self, method: str, path: str, body: Json | None, timeout: float) -> Json:
        operation = path.partition("?")[0].rpartition("/")[2]
        self.operations.append(operation)
        if operation == "list":
            rows = [] if self.vm["status"] == "released" else [self.vm]
            return {"code": "Success", "data": {"list": rows}}
        if operation == "snapshot":
            return {"code": "Success", "data": dict(self.vm)}
        if operation == "balance":
            return {"code": "Success", "data": {"assets": 1000}}
        assert method == "POST" and body == {"instance_uuid": "vm"}
        if operation == "power_off":
            self.vm["status"] = "shutdown"
        else:
            assert operation == "release" and self.vm["status"] == "shutdown"
            self.vm["status"] = "released"
        return {"code": "Success"}


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("failure", ["raises", "still_alive"])
def test_unconfirmed_tunnel_does_not_block_paid_shutdown(
    tmp_path: Path, pinned: bool, failure: str
) -> None:
    api = _ShutdownAPI()
    slot = tmp_path / "d/1"
    slot.mkdir(parents=True)
    if pinned:
        (tmp_path / "owner").write_text("d:1:t")
    (slot / "instance_uuid").write_text("vm")
    (slot / "endpoint").write_text(
        json.dumps({"host": "host.invalid", "port": 22, "instance_uuid": "vm"})
    )
    marker = slot.parent / "tunnel.json"
    metadata = {"pid": 4242, "birth": 7}
    marker.write_text(json.dumps(metadata))
    live = {4242: 7}
    cleanups: list[str] = []

    def terminate(pid: int, birth: int) -> None:
        assert live[pid] == birth
        if failure == "raises":
            raise RuntimeError("private details")

    def runner(
        argv: list[str], *, input: str | None = None, timeout: float | None
    ) -> subprocess.CompletedProcess[str]:
        assert input and "killpg" in input
        assert api.vm["status"] == "running"
        cleanups.append(argv[0])
        return subprocess.CompletedProcess(argv, 0, "")

    adapter = AutoDLAdapter(
        root=tmp_path,
        api_client=api,
        runner=runner,
        pinned_instance_uuid="vm" if pinned else None,
        process_birth=live.get,
        terminate_pid=terminate,
    )
    result = adapter.release("d", "vm")
    assert not result.clean and result.warning and "tunnel" in result.warning
    assert "private details" not in result.warning
    assert json.loads(marker.read_text()) == metadata
    if pinned:
        assert cleanups == ["ssh"] and api.vm["status"] == "shutdown"
        assert (tmp_path / "owner").exists()
    else:
        assert api.vm["status"] == "released"
    live.clear()
    assert adapter.release("d", "vm").clean
    assert not marker.exists() and not (tmp_path / "owner").exists()
    assert api.operations.count("power_off") == 1
    assert api.operations.count("release") == int(not pinned)


@pytest.mark.parametrize("reason", ["deadline", "task", "cancelled", "aborted"])
def test_bootstrap_fences_tunnel_before_launch(tmp_path: Path, reason: str) -> None:
    launch = Mock(side_effect=AssertionError("late launch"))
    adapter = AutoDLAdapter(
        root=tmp_path, tunnel_launcher=launch, process_birth=Mock(), terminate_pid=Mock()
    )
    slot = tmp_path / "d/1"
    slot.mkdir(parents=True)
    (slot / "task").write_text("d:1:other" if reason == "task" else "d:1:t")
    if reason == "aborted":
        (slot / "aborted").touch()
    plan: Json = {"stores": [{"driver": "http", "namespace": "http://127.0.0.1:9000/jobs"}]}
    spec = EnsureSpec(Offer("autodl", "4090D", 60, 50), TaskSpec(("train",)), "d:1:t", plan)
    now = time.time()
    create_by = now - 1 if reason == "deadline" else now + 60
    with remote.transport_guard(lambda: reason == "cancelled"), pytest.raises(BootstrapFailed):
        adapter._bootstrap(slot, spec, "vm", "host.invalid", 22, create_by, now + 90)
    launch.assert_not_called()
    assert (slot / "uncertain").exists()


BAD_NUMBERS = [True, False, float("nan"), float("inf"), float("-inf"), -1]


@pytest.mark.parametrize("value", BAD_NUMBERS)
@pytest.mark.parametrize(
    "field",
    [
        "ready_timeout_s",
        "save_image_timeout_s",
        "usage_cache_ttl_s",
        "control_timeout_s",
        "startup_timeout_s",
    ],
)
def test_autodl_invalid_timeouts(tmp_path: Path, field: str, value: float) -> None:
    options: Json = {field: value}
    with pytest.raises(ValueError):
        AutoDLAdapter(root=tmp_path, **options)


@pytest.mark.parametrize("value", BAD_NUMBERS)
@pytest.mark.parametrize(
    "field",
    [
        "timeout",
        "usage_cache_ttl_s",
        "assign_request_timeout_s",
        "absence_grace_s",
        "breaker_cooldown_s",
    ],
)
def test_colab_invalid_timeouts(tmp_path: Path, field: str, value: float) -> None:
    options: Json = {field: value}
    with pytest.raises(ValueError):
        ColabAdapter(root=tmp_path, **options)


@pytest.mark.parametrize("value", BAD_NUMBERS)
@pytest.mark.parametrize("index", [0, 1, 2])
def test_invalid_shape_numbers(tmp_path: Path, index: int, value: float) -> None:
    shape = [12.0, 50.0, 1.0]
    shape[index] = value
    with pytest.raises(ValueError):
        AutoDLAdapter(root=tmp_path, shapes={"model": ("gpu", 1, *shape)})
    with pytest.raises(ValueError):
        ColabAdapter(root=tmp_path, shapes={"model": (shape[0], shape[1], shape[2])})


def test_zero_bounds(tmp_path: Path) -> None:
    for field in ("ready_timeout_s", "save_image_timeout_s"):
        options: Json = {field: 0}
        with pytest.raises(ValueError):
            AutoDLAdapter(root=tmp_path, **options)
    for field in ("timeout", "assign_request_timeout_s"):
        options = {field: 0}
        with pytest.raises(ValueError):
            ColabAdapter(root=tmp_path, **options)
    AutoDLAdapter(root=tmp_path, usage_cache_ttl_s=0, startup_timeout_s=0)
    ColabAdapter(root=tmp_path, usage_cache_ttl_s=0, absence_grace_s=0, breaker_cooldown_s=0)
