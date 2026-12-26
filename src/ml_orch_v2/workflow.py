"""Persist templates and dependency edges. Only dispatch resolves upstream artifacts."""

import json
import time
from collections.abc import Callable
from graphlib import TopologicalSorter
from http.client import HTTPException

from . import acquisition
from .acquisition import transient
from .agent.node_agent import redact, training_env
from .master import GRANT, LocalMaster, retry_root
from .planning import policy
from .protocols import canonical, component, within
from .staging import validate_code_root_command
from .types import (
    CapacityUnavailable,
    ConcurrencyLimit,
    Json,
    OrchError,
    ReadOnlyViolationError,
    TaskSpec,
    WarmDeviceUnavailable,
)

COMPLETE = {"succeeded", "skipped"}
WF = "SELECT * FROM workflows WHERE workflow_id=?"
NODES = "SELECT * FROM workflow_nodes WHERE workflow_id=? ORDER BY node_id"
DISPATCH = """SELECT q.run_id FROM workflow_dispatches w
    JOIN workflows f USING(workflow_id)
    JOIN run_acquisitions q ON q.grant_id=f.grant_id AND q.request_key=w.request_key
    WHERE w.workflow_id=? AND w.node_id=?"""


class SkippedDependency(OrchError):
    code = "SKIPPED_DEPENDENCY"
    hint = "Patch the consumer to remove the reference or skip it too."


class DependencyError(OrchError):
    code = "DEPENDENCY_FAILED"


def check_kind(field: str, kind: str) -> None:
    expected = {"code": "code", "resume_from": "checkpoint"}.get(field)
    if expected and kind != expected:
        raise DependencyError(f"{field} requires {expected}, got {kind}")


def validate(nodes: Json) -> None:
    if not nodes:
        raise OrchError("empty workflow")
    graph = {}
    for name, node in nodes.items():
        component(name)
        deps = node.get("deps", [])
        if not isinstance(deps, list) or set(deps) - nodes.keys() or not node.get("command"):
            raise OrchError(f"invalid node {name}")
        if "checkpoint" in node.get("required_outputs", ()):
            raise OrchError("checkpoint is reserved for the workflow checkpoint reference")
        graph[name] = deps
        refs = [("inputs", value) for value in node.get("inputs", [])]
        for field, value in [
            *refs,
            ("code", node.get("code")),
            ("resume_from", node.get("resume_from")),
        ]:
            if value and value.startswith("@"):
                source, sep, artifact = value[1:].partition("/")
                if source not in deps or not sep or not artifact:
                    raise OrchError(f"undeclared dependency {value}")
                if artifact != "checkpoint" and artifact not in nodes[source].get(
                    "required_outputs", ()
                ):
                    raise OrchError(f"undeclared output {value}")
                check_kind(field, "checkpoint" if artifact == "checkpoint" else "output")
    tuple(TopologicalSorter(graph).static_order())


class WorkflowEngine:
    def __init__(self, master: LocalMaster):
        self.master, self.db = master, master.db

    def plan(self, grant_id: str, nodes: Json) -> Json:
        result = self._templates(nodes)
        self._check_static_inputs(grant_id, result)
        self._check_fallback_stages(grant_id, result)
        self._freeze_trees(grant_id, result)
        self._check_code_root_commands(result)
        return result

    def _check_code_root_commands(self, result: Json) -> None:
        for node in result.values():
            code_root = node.get("code_root")
            if not code_root:
                continue
            code_refs = node.get("code_refs")
            staged: set[str] = set()
            if code_refs:
                rows = self.db.rows(
                    "SELECT meta_json FROM artifacts WHERE artifact_ref IN (SELECT value FROM json_each(?))",
                    json.dumps(list(code_refs)),
                )
                for row in rows:
                    meta = json.loads(row["meta_json"] or "{}")
                    if rp := meta.get("relpath"):
                        staged.add(str(rp))
            validate_code_root_command(node.get("command", ()), code_root, staged)

    def _check_fallback_stages(self, grant_id: str, result: Json) -> None:
        grant = self.db.one(GRANT, grant_id)
        limits = policy(grant)
        allowed_compute = json.loads(grant["allowed_compute_json"])
        for name, node in result.items():
            raw_needs = node.get("needs")
            if not raw_needs or not raw_needs.get("fallback_stages"):
                continue
            needs = TaskSpec.parse({"command": node.get("command", ("_",)), "needs": raw_needs}).needs
            for stage in needs.fallback_stages:
                for hw in stage.preferences:
                    if not any(limits.permits(pid, hw) for pid in allowed_compute):
                        raise OrchError(
                            f"node {name} fallback stage hardware not permitted by grant: {hw}"
                        )

    def _check_static_inputs(self, grant_id: str, result: Json, changed: Json | None = None) -> None:
        grant = self.db.one(GRANT, grant_id)
        if changed is not None and not any(k in changed for k in ("inputs", "code", "resume_from")):
            return
        roots = [self.master.storage.resolve(r) for r in json.loads(grant["readonly_roots_json"])]
        checked: set[str] = set()
        for name, node in result.items():
            uris: list[str] = []
            for key in ("code", "resume_from"):
                val = node.get(key)
                if val and not val.startswith(("@", "ref:")):
                    uris.append(val)
            for item in node.get("inputs", ()):
                if item and not item.startswith(("@", "ref:")):
                    uris.append(item)
            for uri in uris:
                if uri in checked:
                    continue
                resolved_path = self.master.storage.resolve(uri)
                if not any(within(resolved_path, r) for r in roots):
                    raise ReadOnlyViolationError(f"node {name}: {uri}")
                service, resolved = self.master.storage.locate(uri)
                if not service.exists(resolved):
                    raise FileNotFoundError(f"missing input for node {name}: {uri}")
                checked.add(uri)

    def _templates(self, nodes: Json) -> Json:
        result = {}
        for name, template in nodes.items():
            if not isinstance(template, dict):
                raise OrchError("expected node template")
            TaskSpec.validate_fields(template)
            spec = template.copy()
            for field in ("code", "resume_from"):
                if (ref := spec.get(field)) and ref.startswith("ref:"):
                    check_kind(
                        field,
                        self.db.one("SELECT kind FROM artifacts WHERE artifact_ref=?", ref)["kind"],
                    )
            if spec.get("code_root"):
                spec["code_root"] = str(canonical(spec["code_root"]))
            if spec.get("reuse_policy", "never") not in ("never", "prefer", "require"):
                raise OrchError("invalid reuse_policy")
            if "env" in spec:
                spec["env"] = training_env(spec["env"])
            spec["inputs"] = list(dict.fromkeys(spec.get("inputs", ())))
            if "input_roots" in spec:
                spec["input_roots"] = list(dict.fromkeys(str(canonical(r)) for r in spec["input_roots"]))
            result[name] = spec
        validate(result)
        return result

    def _freeze_trees(self, grant_id: str, result: Json, changed: Json | None = None) -> None:
        # A single shared listing per root, including roots used for both code and inputs.
        inputs = changed is None or "input_roots" in changed
        code = changed is None or "code_root" in changed
        paths = [r for n in result.values() for r in n.get("input_roots", ())] if inputs else []
        if code:
            paths.extend(n["code_root"] for n in result.values() if n.get("code_root"))
        trees = self.master.seal_trees(paths, grant_id) if paths else {}
        for node in result.values():
            if inputs:
                node.pop("tree_refs", None)
                if node.get("input_roots"):
                    node["tree_refs"] = [ref for r in node["input_roots"] for ref in trees[r]]
            if code:
                node.pop("code_refs", None)
                if node.get("code_root"):
                    node["code_refs"] = trees[node["code_root"]]

    def create(self, workflow_id: str, grant_id: str, nodes: Json) -> Json:
        nodes = self.plan(grant_id, nodes)
        now = time.time()
        with self.db.transaction() as c:
            c.execute(
                "INSERT INTO workflows VALUES(?,?,?,'active',?,?)",
                (workflow_id, grant_id, workflow_id, now, now),
            )
            for name, spec in nodes.items():
                deps = spec.pop("deps", [])
                c.execute(
                    """INSERT INTO workflow_nodes(workflow_id,node_id,deps_json,spec_template_json,updated_at)
                              VALUES(?,?,?,?,?)""",
                    (workflow_id, name, json.dumps(deps), json.dumps(spec), now),
                )
        return self.show(workflow_id)

    def show(self, workflow_id: str) -> Json:
        wf = self.db.one(WF, workflow_id)
        wf["nodes"] = {
            n["node_id"]: {
                "status": n["status"],
                "run": n["active_run_id"],
                "task_lease": n["active_task_lease_id"],
                "outputs": json.loads(n["resolved_outputs_json"] or "{}"),
                "spec": json.loads(n["spec_template_json"]) | {"deps": json.loads(n["deps_json"])},
            }
            for n in self.db.rows(NODES, workflow_id)
        }
        return wf

    def patch(
        self,
        workflow_id: str,
        node_id: str,
        changes: Json,
        *,
        retry: bool = False,
        resume: bool = False,
        skip: bool = False,
    ) -> Json:
        if sum((retry, resume, skip)) > 1 or (skip and changes):
            raise OrchError("choose retry, resume or skip without edits")
        wf = self.show(workflow_id)
        node = wf["nodes"][node_id]
        if skip and node["status"] not in ("pending", "failed"):
            raise OrchError("only pending or failed nodes can be skipped")
        expected = node["status"] if skip else "failed" if retry or resume else "pending"
        if node["status"] != expected:
            raise OrchError(f"node must be {expected}")
        update = node["spec"] | changes
        if resume:
            update["resume_from"] = self.master.status(node["run"])["checkpoint"]
            if not update["resume_from"]:
                raise OrchError("missing checkpoint")
        plans = self._templates(
            {k: update if k == node_id else v["spec"] for k, v in wf["nodes"].items()}
        )
        spec = plans[node_id]
        if "tree_refs" in changes or "code_refs" in changes:
            raise OrchError("tree references are generated from the specified roots")
        self._check_static_inputs(wf["grant_id"], {node_id: spec}, changes)
        self._check_fallback_stages(wf["grant_id"], {node_id: spec})
        self._freeze_trees(wf["grant_id"], {node_id: spec}, changes)
        self._check_code_root_commands({node_id: spec})
        now = time.time()
        with self.db.transaction() as c:
            if c.execute(WF, (workflow_id,)).fetchone()["updated_at"] != wf["updated_at"]:
                raise OrchError("workflow changed")
            if (retry or resume) and node["run"]:
                retry_root(c, c.execute(GRANT, (wf["grant_id"],)).fetchone(), node["run"])
            changed = c.execute(
                """UPDATE workflow_nodes SET deps_json=?,spec_template_json=?,status=?,
                active_task_lease_id=NULL,resolved_outputs_json=NULL,updated_at=?
                WHERE workflow_id=? AND node_id=? AND status=?""",
                (
                    json.dumps(spec.pop("deps", [])),
                    json.dumps(spec),
                    "skipped" if skip else "pending",
                    now,
                    workflow_id,
                    node_id,
                    expected,
                ),
            )
            if not changed.rowcount:
                raise OrchError("node already dispatched")
            c.execute(
                "DELETE FROM workflow_dispatches WHERE workflow_id=? AND node_id=?",
                (workflow_id, node_id),
            )
            c.execute(
                "UPDATE workflows SET status='active',updated_at=? WHERE workflow_id=?",
                (now, workflow_id),
            )
        return self.show(workflow_id)

    def dispatch(self, wf: Json, name: str, node: Json) -> None:
        workflow_id = wf["workflow_id"]
        template = node["spec"].copy()
        if any(wf["nodes"][dep]["status"] not in COMPLETE for dep in template.pop("deps")):
            return

        def resolve(ref: str, field: str = "inputs") -> str:
            if not ref.startswith("@"):
                return ref
            dep, key = ref[1:].split("/", 1)
            if wf["nodes"][dep]["status"] == "skipped":
                raise SkippedDependency(f"cannot resolve {ref} from skipped node {dep}")
            if not (resolved := wf["nodes"][dep]["outputs"].get(key)):
                raise DependencyError(f"missing upstream artifact {ref}")
            rows = self.db.rows("SELECT kind FROM artifacts WHERE artifact_ref=?", resolved)
            if not rows:
                raise DependencyError(f"missing upstream artifact {ref}")
            check_kind(field, rows[0]["kind"])
            return str(resolved)

        saved = "SELECT request_key,resolved_spec_json FROM workflow_dispatches WHERE workflow_id=? AND node_id=?"
        if not self.db.rows(saved, workflow_id, name):
            for field in ("code", "resume_from"):
                if template.get(field):
                    template[field] = resolve(template[field], field)
            template["inputs"] = [resolve(r) for r in template["inputs"]]
            template = self.master.prepare(template, wf["grant_id"])
            TaskSpec.parse(template)
        with self.db.transaction() as c:
            if c.execute(WF, (workflow_id,)).fetchone()["updated_at"] != wf["updated_at"]:
                return
            # An unbound claim can be replayed after a disconnect using the same request key.
            claim = c.execute(
                """UPDATE workflow_nodes SET status='running' WHERE workflow_id=? AND node_id=?
                AND active_task_lease_id IS NULL AND status IN ('pending','running') RETURNING updated_at""",
                (workflow_id, name),
            ).fetchone()
            if not claim:
                return
            # Concurrent tickers can seal different bytes. The first claim freezes
            # the references and the request key together, before any allocation.
            key = json.dumps([workflow_id, name, claim[0], node["run"]])
            c.execute(
                """INSERT OR IGNORE INTO workflow_dispatches VALUES(?,?,?,?)""",
                (workflow_id, name, key, json.dumps(template)),
            )
            key, raw = c.execute(saved, (workflow_id, name)).fetchone()
        spec = TaskSpec.parse(json.loads(raw))
        try:
            run = self.master.submit(wf["grant_id"], spec, request_key=key, parent=node["run"])
        except (OrchError, OSError, HTTPException, KeyError, ValueError, TypeError) as exc:
            deferred = isinstance(exc, (CapacityUnavailable, ConcurrencyLimit)) or transient(exc)
            with self.db.transaction() as c:
                row = c.execute(
                    """SELECT run_id,task_lease_id,reason_code FROM task_leases
                    WHERE grant_id=? AND request_key=? ORDER BY attempt_no DESC LIMIT 1""",
                    (wf["grant_id"], key),
                ).fetchone()
                if row is None:
                    c.execute(
                        """UPDATE workflow_nodes SET status=? WHERE workflow_id=? AND node_id=?
                        AND active_task_lease_id IS NULL AND updated_at=? AND status='running'""",
                        ("pending" if deferred else "failed", workflow_id, name, claim[0]),
                    )
                elif row["reason_code"] == "BIND_FAILED" and (
                    not deferred
                    or not c.execute(
                        "SELECT 1 FROM run_acquisitions WHERE run_id=? AND state!='ended'",
                        (row["run_id"],),
                    ).fetchone()
                ):
                    c.execute(
                        """UPDATE workflow_nodes SET status='failed',active_run_id=?,active_task_lease_id=?
                        WHERE workflow_id=? AND node_id=? AND updated_at=? AND status='running'
                        AND active_task_lease_id IS NULL""",
                        (row["run_id"], row["task_lease_id"], workflow_id, name, claim[0]),
                    )
                    return
            if row is None:
                raise
            # A concurrent submit (or this one before a disconnect) committed the lease.
            run = {"run": row["run_id"], "task_lease": row["task_lease_id"]}
        with self.db.transaction() as c:
            c.execute(
                """UPDATE workflow_nodes SET status='running',active_run_id=?,active_task_lease_id=?
                WHERE workflow_id=? AND node_id=? AND updated_at=? AND status IN ('pending','running')
                AND active_task_lease_id IS NULL""",
                (run["run"], run["task_lease"], workflow_id, name, claim[0]),
            )

    def refresh(self, workflow_id: str, *, dispatch_due: bool = False) -> Json:
        self.master.reconcile()
        if dispatch_due:
            now_wf = self.master.clock()
            for n in self.db.rows(NODES, workflow_id):
                if n["status"] == "running" and n["active_task_lease_id"]:
                    trow = self.db.rows(
                        "SELECT device_lease_id FROM task_leases WHERE task_lease_id=? AND phase='running'",
                        n["active_task_lease_id"],
                    )
                    if trow and trow[0]["device_lease_id"]:
                        drow = self.db.rows(
                            "SELECT * FROM device_leases WHERE device_lease_id=? AND NOT release_requested",
                            trow[0]["device_lease_id"],
                        )
                        if drow and now_wf < drow[0]["stop_by"]:
                            self.master._check_deadline_warning(drow[0], now_wf, auto_extend=True)
        for n in self.db.rows(NODES, workflow_id):
            if n["status"] != "running":
                continue
            # A controller may have died after accepting a child but before binding
            # the original dispatch. Repair both IDs, even on a read-only refresh.
            with self.db.transaction() as c:
                # After patch --retry the old run is only a parent pointer.
                # The current dispatch key identifies the accepted attempt.
                dispatch = c.execute(DISPATCH, (workflow_id, n["node_id"])).fetchone()
                if not dispatch:
                    if not n["active_task_lease_id"] or not n["active_run_id"]:
                        continue
                    # Legacy workflows predate the acquisition journal.
                    original = n["active_run_id"]
                else:
                    original = dispatch[0]
                chain = acquisition.chain(c, original)
                if chain[-1] != n["active_run_id"]:
                    moved = c.execute(
                        """UPDATE workflow_nodes SET active_run_id=?1,
                        active_task_lease_id=(SELECT active_task_lease_id FROM run_acquisitions WHERE run_id=?1),
                        updated_at=?2 WHERE workflow_id=?3 AND node_id=?4 AND status='running'
                        AND active_run_id IS ?5 AND active_task_lease_id IS ?6 RETURNING active_run_id,active_task_lease_id""",
                        (
                            chain[-1],
                            time.time(),
                            workflow_id,
                            n["node_id"],
                            n["active_run_id"],
                            n["active_task_lease_id"],
                        ),
                    ).fetchone()
                    if not moved:
                        continue
                    n.update(dict(moved))
            if not n["active_task_lease_id"] and not self._bound(
                workflow_id, n["node_id"], n["active_run_id"]
            ):
                continue
            inspect = self.master.advance_acquisition if dispatch_due else self.master.status
            run = inspect(n["active_run_id"])
            if run["task_lease"] != n["active_task_lease_id"]:
                with self.db.transaction() as c:
                    c.execute(
                        """UPDATE workflow_nodes SET active_task_lease_id=?
                        WHERE workflow_id=? AND node_id=? AND status='running' AND active_run_id=?
                        AND active_task_lease_id IS ?""",
                        (
                            run["task_lease"],
                            workflow_id,
                            n["node_id"],
                            run["run"],
                            n["active_task_lease_id"],
                        ),
                    )
            # The lease can end before the release and evidence verdict are durable.
            if run["phase"] != "ended" or run["recovery_pending"]:
                continue
            child = self.master.evaluate_auto_resume(run["run"], dispatch=dispatch_due)
            if child:
                if dispatch_due and child.get("run"):
                    # The Run binding moved with the child reservation, before ensure().
                    with self.db.transaction() as c:
                        c.execute(
                            """UPDATE workflow_nodes SET active_task_lease_id=?
                            WHERE workflow_id=? AND node_id=? AND active_run_id=? AND status='running'
                            AND active_task_lease_id IS NULL""",
                            (child["task_lease"], workflow_id, n["node_id"], child["run"]),
                        )
                continue
            outputs = run["outputs"].copy()
            if run["checkpoint"]:
                outputs["checkpoint"] = run["checkpoint"]
            with self.db.transaction() as c:
                c.execute(
                    """UPDATE workflow_nodes SET status=?,resolved_outputs_json=?,updated_at=?
                    WHERE workflow_id=? AND node_id=? AND status='running' AND active_run_id=?""",
                    (
                        "succeeded" if run["task_result"] == "succeeded" else "failed",
                        json.dumps(outputs),
                        time.time(),
                        workflow_id,
                        n["node_id"],
                        run["run"],
                    ),
                )
        return self._summarize(workflow_id)

    def _bound(self, workflow_id: str, name: str, run: str | None) -> bool:
        if not run:
            return False
        return bool(
            self.db.rows(
                f"""WITH RECURSIVE lineage(id) AS ({DISPATCH}
                UNION SELECT q.auto_resumed_to FROM lineage JOIN run_acquisitions q ON q.run_id=lineage.id
                WHERE q.auto_resumed_to IS NOT NULL)
            SELECT 1 FROM lineage WHERE id=?""",
                workflow_id,
                name,
                run,
            )
        )

    def _summarize(self, workflow_id: str) -> Json:
        with self.db.transaction() as c:
            rows = c.execute(NODES, (workflow_id,)).fetchall()
            states = {n["status"] for n in rows}
            complete = {n["node_id"] for n in rows if n["status"] in COMPLETE}
            ready = any(
                n["status"] == "pending" and set(json.loads(n["deps_json"])) <= complete for n in rows
            )
            status = "active"
            if states <= COMPLETE:
                status = "succeeded"
            elif "failed" in states and "running" not in states and not ready:
                status = "failed"
            c.execute(
                "UPDATE workflows SET status=?,updated_at=? WHERE workflow_id=? AND status!=?",
                (status, time.time(), workflow_id, status),
            )
        return self.show(workflow_id)

    def _delay(self, workflow_id: str, interval: float | None) -> float:
        runs = tuple(
            n["active_run_id"]
            for n in self.db.rows(NODES, workflow_id)
            if n["status"] == "running" and n["active_run_id"]
        )
        return self.master.poll_delay(interval, runs=runs)

    def tick(self, workflow_id: str, *, wait: bool = False, interval: float | None = None) -> Json:
        if interval is not None:
            self.master.poll_delay(interval)
        wf = self.refresh(workflow_id, dispatch_due=True)
        blocked: OrchError | None = None
        if wf["status"] == "active":
            for name, node in wf["nodes"].items():
                if node["status"] == "pending" or (
                    node["status"] == "running"
                    and not node["task_lease"]
                    and not self._bound(workflow_id, name, node["run"])
                ):
                    try:
                        self.dispatch(wf, name, node)
                    except DependencyError as exc:
                        with self.db.transaction() as c:
                            changed = c.execute(
                                """UPDATE workflow_nodes SET status='failed',updated_at=?
                                WHERE workflow_id=? AND node_id=? AND status='pending'
                                AND EXISTS(SELECT 1 FROM workflows WHERE workflow_id=? AND updated_at=?)""",
                                (time.time(), workflow_id, name, workflow_id, wf["updated_at"]),
                            )
                        if changed.rowcount:
                            self.db.event(
                                "dependency_failed", wf, workflow=workflow_id, node=name, reason=str(exc)
                            )
                    except (WarmDeviceUnavailable, SkippedDependency) as exc:
                        # A bad reference must not starve independent ready siblings.
                        blocked = blocked or exc
                    except (ConcurrencyLimit, CapacityUnavailable) as exc:
                        self.db.event(
                            "dispatch_deferred",
                            wf,
                            workflow=workflow_id,
                            node=name,
                            reason=type(exc).__name__,
                            detail=redact(str(exc))[:512],
                        )
                        continue
                    except (
                        KeyError,
                        ValueError,
                        TypeError,
                        OrchError,
                        FileNotFoundError,
                        PermissionError,
                    ) as exc:
                        # Preparation can fail before dispatch obtains its claim.
                        with self.db.transaction() as c:
                            c.execute(
                                """UPDATE workflow_nodes SET status='failed',updated_at=?
                                WHERE workflow_id=? AND node_id=? AND status='pending'
                                AND EXISTS(SELECT 1 FROM workflows WHERE workflow_id=? AND updated_at=?)""",
                                (time.time(), workflow_id, name, workflow_id, wf["updated_at"]),
                            )
                        self.db.event(
                            "dispatch_failed",
                            wf,
                            workflow=workflow_id,
                            node=name,
                            reason=type(exc).__name__,
                            detail=redact(str(exc))[:512],
                        )
        result = self._summarize(workflow_id)
        while wait and any(n["status"] == "running" for n in result["nodes"].values()):
            time.sleep(self._delay(workflow_id, interval))
            result = self.refresh(workflow_id, dispatch_due=True)
        if blocked:
            raise blocked
        return result

    def watch(
        self, workflow_id: str, *, interval: float = 1, sleep: Callable[[float], None] = time.sleep
    ) -> Json:
        self.master.poll_delay(interval)
        delay = 1.0
        while True:
            try:
                wf = self.tick(workflow_id)
            except (OSError, HTTPException) as exc:
                if not transient(exc):
                    raise
                sleep(self._delay(workflow_id, delay))
                delay = min(delay * 2, 30)
                continue
            if wf["status"] != "active":
                return wf
            delay = 1
            sleep(self._delay(workflow_id, interval))
