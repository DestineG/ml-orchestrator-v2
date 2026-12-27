"""Public API and runtime dependency contracts for the split controller and AutoDL adapter."""

import ast
import hashlib
import inspect
import os
import time
from collections import Counter
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path
from textwrap import dedent

import pytest

from ml_orch_v2 import (
    _master_context,
    master,
    observations,
    planning,
    reconciler,
    scheduler,
    staging,
    teardown,
)
from ml_orch_v2.adapters import (
    _process,
    _transport,
    autodl_client,
    autodl_images,
    compute_autodl,
    compute_ssh,
    remote,
)

CONTROLLER = (master, scheduler, reconciler, teardown)


def test_local_master_signatures() -> None:
    # getmembers resolves mixins in MRO order and returns the effective methods sorted by name.
    signatures = []
    for name, method in inspect.getmembers(master.LocalMaster, inspect.isfunction):
        if name.startswith("_") and name != "__init__":
            continue
        implementation = inspect.unwrap(method)
        assert implementation.__module__ != _master_context.__name__, name
        assert not getattr(implementation, "__isabstractmethod__", False), name
        node = ast.parse(dedent(inspect.getsource(implementation))).body[0]
        assert isinstance(node, ast.FunctionDef)
        body = node.body[1:] if ast.get_docstring(node) is not None else node.body
        assert body and not (
            len(body) == 1
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and body[0].value.value is Ellipsis
        ), name
        returns = "" if node.returns is None else f" -> {ast.unparse(node.returns)}"
        signatures.append(f"{name}({ast.unparse(node.args)}){returns}")
    assert len(signatures) == 34
    digest = hashlib.sha256("\n".join(signatures).encode()).hexdigest()
    assert digest == "ce353075c91436205590cb12d401193fb6abb3875810d6ce4337bc8afd13b277"


def test_controller_transactions() -> None:
    writers: Counter[str] = Counter()
    readers = []
    for module in CONTROLLER:
        tree = ast.parse(inspect.getsource(module))
        methods = (item for cls in tree.body if isinstance(cls, ast.ClassDef) for item in cls.body)
        for method in methods:
            if not isinstance(method, ast.FunctionDef):
                continue
            for node in ast.walk(method):
                match node:
                    case ast.withitem(ast.Call(ast.Attribute(owner, "transaction"))):
                        writers[ast.unparse(owner)] += 1
                    case ast.Call(ast.Attribute(_, "execute"), [ast.Constant("BEGIN")]):
                        readers.append(method.name)
    assert writers == {"self.db": 32, "self._wallets": 2}
    assert sorted(readers) == ["evaluate_auto_resume", "plan", "status"]


def test_orchestration_function_limits() -> None:
    def depth(node: ast.AST) -> int:
        branch = isinstance(node, (ast.If, ast.For, ast.While, ast.With, ast.Try, ast.Match))
        return int(branch) + max((depth(child) for child in ast.iter_child_nodes(node)), default=0)

    for method in (
        scheduler.SchedulerMixin._attempt_round,
        scheduler.SchedulerMixin._try_candidates,
        scheduler.SchedulerMixin._dispatch,
        scheduler.SchedulerMixin._reserve_candidate,
        scheduler.SchedulerMixin._reserve_warm,
        scheduler.SchedulerMixin._reserve_cold,
        reconciler.ReconcilerMixin._reconcile,
        reconciler.ReconcilerMixin._reconcile_device,
        reconciler.ReconcilerMixin._check_inventory,
        reconciler.ReconcilerMixin._apply_inventory,
        compute_ssh.SSHAdapter.__init__,
        compute_ssh.SSHAdapter.ensure,
        compute_ssh.SSHAdapter.release,
        compute_autodl.AutoDLAdapter.__init__,
        compute_autodl.AutoDLAdapter._start_generation,
        compute_autodl.AutoDLAdapter.inspect,
        autodl_images.AutoDLImageManager.save_image,
        _transport.ReverseTunnelManager._bind,
        teardown.TeardownMixin._maintenance,
    ):
        node = ast.parse(dedent(inspect.getsource(inspect.unwrap(method)))).body[0]
        assert isinstance(node, ast.FunctionDef) and node.end_lineno
        assert node.end_lineno - node.lineno + 1 <= 90, method.__qualname__
        assert depth(node) <= 4, method.__qualname__


class _RuntimeImports(ast.NodeVisitor):
    def __init__(self, package: str) -> None:
        self.package = package
        self.names: set[str] = set()

    def visit_If(self, node: ast.If) -> None:
        if ast.unparse(node.test) in {"TYPE_CHECKING", "typing.TYPE_CHECKING"}:
            for statement in node.orelse:
                self.visit(statement)
        else:
            self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        self.names.update(alias.name for alias in node.names)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        origin = resolve_name("." * node.level + (node.module or ""), self.package)
        self.names.add(origin)
        self.names.update(f"{origin}.{alias.name}" for alias in node.names)


def test_runtime_imports_are_acyclic() -> None:
    root = Path(master.__file__).parent
    modules = {}
    for path in root.rglob("*.py"):
        relative = path.relative_to(root.parent).with_suffix("")
        name = relative.parent if path.stem == "__init__" else relative
        modules[".".join(name.parts)] = path
    assert len(modules) >= 38
    graph = {}
    for name, path in modules.items():
        package = name if path.stem == "__init__" else name.rpartition(".")[0]
        imports = _RuntimeImports(package)
        imports.visit(ast.parse(path.read_text(encoding="utf-8")))
        graph[name] = imports.names & modules.keys()
    TopologicalSorter(graph).prepare()  # Raises CycleError with the offending import path.


def test_master_exports() -> None:
    assert master.DEV is teardown.DEV
    assert master.TASK is teardown.TASK
    assert master.GRANT is teardown.GRANT
    assert master.costs is planning.costs
    assert master.ranked is planning.ranked
    assert master.validate_code_root_command is staging.validate_code_root_command
    assert master.retry_root is scheduler.retry_root
    assert master.retry_usage is scheduler.retry_usage
    assert master.ProbeExpired is teardown.ProbeExpired
    assert master.bounded_probe is teardown.bounded_probe
    assert master.retirement is teardown.retirement
    assert master.settle_expired_create is teardown.settle_expired_create
    assert master.retire_unstarted is teardown.retire_unstarted
    assert master._balance_bound is scheduler._balance_bound is planning.balance_bound
    assert master.sync is observations.sync
    assert master.time is time


def test_reconcile_reads_current_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    controller = master.LocalMaster(tmp_path, compute={})
    calls = []
    monkeypatch.setattr(
        controller, "_reconcile", lambda now, dispatch_due, *, sync_fn: calls.append(sync_fn)
    )
    controller.reconcile(now=1)
    replacement = object()
    monkeypatch.setattr(master, "sync", replacement)
    controller.reconcile(now=2)
    assert calls == [observations.sync, replacement]


def test_autodl_exports() -> None:
    assert compute_autodl.SHAPES is autodl_client.SHAPES
    assert compute_autodl.DEFAULT_IMAGE_UUID is autodl_images.DEFAULT_IMAGE_UUID
    assert compute_autodl.KNOWN_DATA_CENTERS is autodl_client.KNOWN_DATA_CENTERS
    assert compute_autodl.ImageProfile is autodl_images.ImageProfile
    assert compute_autodl.ReverseTunnelManager is _transport.ReverseTunnelManager
    assert compute_autodl._extract_loopback_ports is _transport.extract_loopback_ports
    assert compute_autodl._parse_ssh_endpoint is autodl_client.parse_ssh_endpoint
    assert compute_autodl._win_kernel32 is _process.win_kernel32
    assert compute_autodl._process_birth is _process.process_birth
    assert compute_autodl._terminate_pid is _process.terminate_pid
    assert compute_autodl.write_marker is remote.write_marker
    assert compute_autodl.os is os


def test_autodl_shared_state(tmp_path: Path) -> None:
    adapter = compute_autodl.AutoDLAdapter(root=tmp_path)
    adapter._api_client = lambda *_: {"code": "Success", "data": {"assets": 1234}}
    assert adapter.snapshot() == 1.234
    assert adapter._balance_cache is adapter._client._balance_cache
    adapter._balance_cache = None
    assert adapter._client._balance_cache is None

    # The registry assigns a common image lock directory after constructing the target.
    adapter.image_lock_root = tmp_path / "shared"
    assert adapter._image_name_lock("model").parent == adapter.image_lock_root / "image_name_locks"
