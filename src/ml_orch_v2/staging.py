"""Seal immutable input metadata and validate grant-scoped staging paths.

The caller publishes a complete batch of artifact rows in one transaction.
"""

import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .adapters.registry import StorageRegistry
from .db import Database
from .protocols import (
    GuardedStorage,
    StorageService,
    canonical,
    component,
    tree_parts,
    verify_metadata,
    within,
)
from .types import Json, ObjectMeta, OrchError, ReadOnlyViolationError, TaskSpec

type ArtifactRow = tuple[str, str, str, str, str, int, str, float]


def artifact_name(uri: str) -> str:
    path = canonical(uri)
    return path.name if isinstance(path, Path) else unquote(path.rsplit("/", 1)[-1])


def validate_code_root_command(
    command: tuple[str, ...] | list[str],
    code_root: str | None,
    staged_code_relpaths: set[str] | None = None,
) -> None:
    """Precheck `../code/...` relative paths in `command` against `code_root` staging layout."""
    if not code_root:
        return
    if staged_code_relpaths is not None and not staged_code_relpaths:
        raise OrchError(f"no readable files under code_root: {code_root}")
    code_name = component(artifact_name(code_root) or urlsplit(code_root).netloc)
    code_dirs: set[str] = {code_name}
    if staged_code_relpaths is not None:
        for rp in staged_code_relpaths:
            parts = rp.split("/")
            for i in range(1, len(parts)):
                code_dirs.add("/".join(parts[:i]))
    pattern = re.compile(r"""(?<![\w/.-])\.\./code/([^\s"'`;&|():<>,]+)""")
    for token in command:
        for match in pattern.finditer(token):
            rel = match.group(1).rstrip("/")
            if not rel or any(ch in rel for ch in "$*?[]{}"):
                continue
            first = rel.split("/", 1)[0]
            if first != code_name:
                raise OrchError(
                    f"command references '../code/{rel}', but code_root '{code_root}' "
                    f"stages files under '../code/{code_name}/...'"
                )
            if (
                staged_code_relpaths is not None
                and rel not in staged_code_relpaths
                and rel not in code_dirs
            ):
                raise OrchError(
                    f"command references '../code/{rel}', which is not present under code_root '{code_root}'"
                )


def prepare_inputs(
    data: Json,
    grant: Json,
    storage: StorageRegistry,
    seal: Callable[[str, str], str],
    seal_trees: Callable[[list[str], str], dict[str, list[str]]],
) -> Json:
    roots = [storage.resolve(r) for r in json.loads(grant["readonly_roots_json"])]

    TaskSpec.validate_fields(data)

    def resolve(value: str, kind: str) -> str:
        if value.startswith("ref:"):
            return value
        if not any(within(storage.resolve(value), r) for r in roots):
            raise ReadOnlyViolationError(value)
        return seal(value, kind)

    spec = data.copy()
    tree_roots = spec.pop("input_roots", ())
    tree_refs = spec.pop("tree_refs", None)
    pending = list(tree_roots) if tree_refs is None else []
    code_root = spec.get("code_root")
    if code_root:
        code_root = spec["code_root"] = str(canonical(code_root))
        if spec.get("code_refs") is None:
            pending.append(code_root)
        elif not any(within(storage.resolve(code_root), r) for r in roots):
            raise ReadOnlyViolationError(code_root)
    trees = seal_trees(pending, grant["grant_id"]) if pending else {}
    if code_root and spec.get("code_refs") is None:
        spec["code_refs"] = trees[code_root]
    if tree_refs is None:
        tree_refs = [
            r for root in dict.fromkeys(str(canonical(p)) for p in tree_roots) for r in trees[root]
        ]
    elif (
        not tree_roots
        or not isinstance(tree_refs, list)
        or not tree_refs
        or not all(isinstance(r, str) and r.startswith("ref:") for r in tree_refs)
    ):
        raise OrchError("invalid tree references")
    elif any(not any(within(storage.resolve(p), r) for r in roots) for p in tree_roots):
        raise ReadOnlyViolationError("input_roots")
    for key, kind in (("code", "code"), ("resume_from", "checkpoint")):
        if spec.get(key) is not None:
            spec[key] = resolve(spec[key], kind)
    if "inputs" in spec or tree_roots:
        spec["inputs"] = [resolve(r, "dataset") for r in spec.get("inputs", ())]
        spec["inputs"].extend(tree_refs)
    return spec


def artifact_row(
    storage_id: str, uri: str, kind: str, meta: ObjectMeta, relpath: str = ""
) -> ArtifactRow:
    verify_metadata(meta)
    if kind not in ("code", "dataset", "env", "checkpoint", "receipt", "output"):
        raise OrchError("invalid artifact kind")
    details = asdict(meta)
    if relpath:
        details["relpath"] = relpath
    info = json.dumps(details, sort_keys=True)
    identity = json.dumps([storage_id, uri, kind, info]).encode()
    ref = "ref:" + hashlib.sha256(identity).hexdigest()
    return ref, storage_id, uri, kind, meta.sha256, meta.size_bytes, info, time.time()


def collect_trees(
    paths: list[str] | tuple[str, ...], grant: Json, storage: StorageRegistry
) -> tuple[dict[str, list[str]], list[ArtifactRow]]:
    allowed = [storage.resolve(r) for r in json.loads(grant["readonly_roots_json"])]
    roots = dict.fromkeys(str(canonical(path)) for path in paths)
    for root in roots:
        resolved = storage.resolve(root)
        if not any(within(resolved, r) for r in allowed):
            raise ReadOnlyViolationError(root)

    rows: list[ArtifactRow] = []
    result: dict[str, list[str]] = {}
    for root in roots:
        service, _ = storage.locate(root)
        name = component(artifact_name(root) or urlsplit(root).netloc)
        refs = result[root] = []
        for meta in sorted(storage.list_tree(root), key=lambda m: m.uri):
            relpath = "/".join((name, *tree_parts(root, meta.uri)))
            row = artifact_row(service.storage_id, meta.uri, "dataset", meta, relpath)
            rows.append(row)
            refs.append(row[0])
        if not refs:
            raise OrchError(f"no readable files under root: {root}")
    return result, rows


def staged_files(
    storage: StorageRegistry, db: Database, grant: Json, spec: TaskSpec
) -> tuple[Json, ...]:
    roots = [storage.resolve(r) for r in json.loads(grant["readonly_roots_json"])]
    managed = storage.resolve(grant["managed_output_prefix"])
    code_name = ""
    if spec.code_root:
        code_path = storage.resolve(spec.code_root)
        if not any(within(code_path, root) for root in roots):
            raise ReadOnlyViolationError(spec.code_root)
        code_name = component(artifact_name(spec.code_root) or urlsplit(spec.code_root).netloc)
    files = []
    names: set[tuple[str, str]] = set()
    directories: set[tuple[str, str]] = set()
    destinations = [
        ("code", spec.code),
        *(("code", r) for r in spec.code_refs or ()),
        ("resume", spec.resume_from),
        *(("inputs", r) for r in spec.inputs),
    ]
    refs = [ref for _, ref in destinations if ref]
    query = "SELECT * FROM artifacts WHERE artifact_ref IN (SELECT value FROM json_each(?))"
    rows = db.rows(query, json.dumps(refs)) if refs else []
    artifacts = {row["artifact_ref"]: row for row in rows}
    for folder, ref in destinations:
        if not ref:
            continue
        if ref not in artifacts:
            raise OrchError("Unknown id")
        item = artifacts[ref]
        path = storage.resolve(item["uri"])
        own = within(path, managed) and db.rows(
            "SELECT 1 FROM task_leases WHERE task_lease_id=? AND grant_id=?",
            item["producer_task_lease_id"],
            grant["grant_id"],
        )
        if not own and not any(within(path, root) for root in roots):
            raise ReadOnlyViolationError(str(path))
        if folder == "resume" and item["kind"] != "checkpoint":
            raise OrchError("expected checkpoint")
        meta = json.loads(item["meta_json"] or "{}")
        name = component(meta.get("name") or artifact_name(item["uri"]))
        relpath = "/".join(component(p) for p in meta.get("relpath", name).split("/"))
        if folder == "code":
            if spec.code_root:
                expected = "/".join((code_name, *tree_parts(spec.code_root, item["uri"])))
                if item["kind"] != "dataset" or relpath != expected:
                    raise ReadOnlyViolationError(item["uri"])
            elif item["kind"] != "code":
                raise OrchError("expected code")
        # Derive a prefix only from a sealed tree, never from common ancestors
        # of individually granted objects. Check the entire subtree against this grant.
        if "relpath" in meta and isinstance(path, str) and path.startswith(("http://", "https://")):
            prefix = str(canonical(path.rsplit("/", relpath.count("/"))[0]))
            if any(within(prefix, root) for root in roots) and tree_parts(prefix, path) == tuple(
                relpath.split("/")[1:]
            ):
                meta["read_prefix"] = prefix
        key = folder, relpath.casefold()
        if key in names or key in directories:
            raise OrchError(f"duplicate input path: {relpath}")
        names.add(key)
        parent = key[1].rpartition("/")[0]
        while parent:
            if (folder, parent) in names:
                raise OrchError(f"input file shadows directory: {parent}")
            directories.add((folder, parent))
            parent = parent.rpartition("/")[0]
        files.append(
            {
                **meta,
                "uri": item["uri"],
                "storage_id": item["storage_id"],
                "size_bytes": item["size_bytes"],
                "dir": folder,
                "name": name,
                "relpath": relpath,
                "ref": ref,
                "sha256": item["sha256"],
            }
        )
    if spec.code_root:
        validate_code_root_command(
            spec.command, spec.code_root, {f["relpath"] for f in files if f["dir"] == "code"}
        )
    return tuple(files)


def access_groups(
    storage: StorageRegistry, grant: Json, files: tuple[Json, ...]
) -> tuple[str, str, GuardedStorage, dict[str, StorageService], dict[str, list[Json]]]:
    (target_id, target, base), *locations = storage.bindings(grant["managed_output_prefix"], files)
    groups: dict[str, list[Json]] = {target_id: []}
    services = {target_id: target}
    for item, (key, service, uri) in zip(files, locations, strict=True):
        if service.storage_id != item["storage_id"]:
            raise ReadOnlyViolationError(uri)
        services[key] = service
        groups.setdefault(key, []).append(item | {"uri": uri})
    roots = [str(storage.resolve(r)) for r in json.loads(grant["readonly_roots_json"])]
    guard = GuardedStorage(target, base, roots)
    return target_id, base, guard, services, groups
