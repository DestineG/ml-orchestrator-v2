---
name: ml-orch-v2
description: Plan, submit, monitor, resume and release grant-scoped ML jobs and small DAGs via ml-orch-v2 or its stdio MCP server.
---

# Operate ml-orch-v2

Use Python 3.12+ and run from the same working directory. Pass `--root PATH` before the command to share a state directory (default `.ml-orch-v2`). Keep this directory private. Never put cloud credentials into a command, task environment, or workflow. On Windows, JSON arguments can also be `@path.json` strings.

## Authorization before paid work

Effective execution scope is always **`user authorization ∩ Grant hard limits ∩ task constraints`**. Set `allowed_hardware` globally or per compute (empty or omitted entries add no restriction), `max_duration_s` including extensions, `max_handoff_s` (default 900), `allow_reuse` and `allow_extension`. Budgets and balance floors default to unlimited. Give targets sharing a balance the same `billing_account_id` and unit.

- **Align once BEFORE creating a paid Grant or dispatching paid work**: establish any unresolved (1) experiment scope, data version, entrypoint and success criteria; (2) total budget per billing unit, `min_balance` safety floor, max concurrent devices and expected `duration_s`; (3) approved `allowed_compute` targets, ordered `needs.preferences` (e.g. `["H100","A100","L4"]`), and speed-vs-cost preference; (4) `readonly_roots` vs disjoint `managed_output_prefix`; and (5) failure/fallback/resume policy (`503` tier fallback, hot-fix + `run resume`). Reuse explicit user instructions and existing Grants; combine remaining questions into one brief prompt. Never infer unlimited spending or unrestricted storage access.
- **Autonomous within an approved Grant (do not interrupt mid-run)**: plan, select/fall back across authorized hardware, dispatch detached runs (`--no-wait`), reconcile & refresh Drive tokens, inspect logs/status, hot-fix + `run resume` within `max_retries_per_run`, extend within remaining budget/floor, fetch artifacts, and unconditionally stop/release owned devices.
- **Re-ask the user ONLY when**: budget/floor would be exceeded, new compute/storage roots are needed, experiment design/hyperparameters must change, or `release_unconfirmed` reports an unattributed cloud session requiring manual cleanup.
- **Scope**: paid smoke tests, `run resume`, `run extend`, `wf tick`/`wf watch` (both dispatch paid work), and equivalent MCP calls follow the same authorization. Never reset limits by creating another Grant or `--root`.
- **Mandatory 5-step pre-flight before first paid `run submit`**:
  1. Verify `ROOT/targets.toml` hardware capacities and billing rates against current provider pricing (built-in shapes are estimates only).
  2. Run `reconcile` and `lease list` to confirm zero stale leases.
  3. Check provider & storage health (e.g. `colab usage` + `colab sessions`, `rclone lsd <remote>:` + proxy reachability, or non-interactive `ssh` / `squeue --me`).
  4. Confirm `code` or `code_root`, `inputs`, and `input_roots` reside on storage directly reachable by the target compute (cloud targets cannot read local-only paths).
  5. Run `plan GRANT @task.json` to check input access, budget and disk headroom. A hardware-only plan skips budget checks. Plan and submit take `--prefer speed|cost` over task `prefer` and Grant `default_prefer`. Speed follows `needs.preferences` then hardware and RAM. Cost compares rates within each billing unit.

## Start locally & core CLI lifecycle

```sh
uv run --project . ml-orch-v2 --json grant create demo
uv run --project . ml-orch-v2 --json plan demo
uv run --project . ml-orch-v2 --json run submit demo '{"command":["python","-c","print(42)"],"duration_s":60}' --key smoke-1
```

- Read `ok`, then `data.task_result`, `reason`, `log_gap`, and `device_released` independently. Reuse `--key` only for an identical submission. Reconcile any uncertain creation outcome before retrying another machine.
- Compute and storage are independent. Use `--no-wait` to return after detached dispatch or `--interval SECONDS` to set the polling interval on `run submit`, `run resume` and `wf tick`. Reconcile regularly for status, billing cleanup, and **Drive 1h access-token refresh (every 10–15 min for Colab + Drive runs >45 min)**; an offline controller cannot renew expired Drive tokens or confirm cloud release.
- Inspect via `lease list`, `events --run RUN --limit 50`, `run status RUN`, and `run logs RUN --tail-bytes 8192`. Use `run stop RUN` or `lease release D` for unconditional cleanup; repeat `reconcile` until `device_released` is confirmed.
- Resume via `run resume RUN [--from REF] [--code REF] [@changes.json]` to launch a related run from its latest (or specified) checkpoint with updated command/code. Stream artifacts of any size via `run fetch RUN REF DESTINATION` (SHA-256 verified before publish).
- Set task `acquire_timeout_s` or `--acquire-timeout-s` on submit/resume to wait for confirmed temporary capacity shortages. It inherits Grant `default_acquire_timeout_s` (0 means one round).
- A detached Run in `waiting_capacity` holds no device. Use `reconcile --dispatch-due` to authorize new allocations when due. Ordinary reconcile and status never dispatch. Workflow tick/watch and synchronous waits advance their own Runs.
- For handoff, set `keep_warm_s` or use `lease handoff D --window 300` before exit. Cancel with `lease handoff D --cancel`. Both `run submit` and `run resume` accept `--key`, `--reuse-device D` and `--reuse-policy never|prefer|require`. An explicit device takes priority and retains its deadline.
- Tasks and workflow nodes default to `reuse_policy="never"`. `prefer` tries a healthy compatible warm device in this Grant before allocating. `require` refuses a new allocation. Budget enough time on the first lease to cover the next node's full `duration_s` plus setup and handoff.

## Sandbox & task contract

```text
sandbox/
├── code/       ML_CODE_DIR     (0555 read-only; single file or code_root tree, NEVER auto-extracted)
├── inputs/     ML_INPUT_DIR    (0555 read-only; single files keep basenames, input_roots preserve subpaths)
├── resume/     ML_RESUME_DIR   (0555 read-only; always created & set; empty when fresh)
├── work/       ML_WORK_DIR     (writable; default cwd of command)
├── ckpt/ready/ ML_CKPT_DIR/ready/<positive-sequence>
├── out/        ML_OUTPUT_DIR   (place all required_outputs here before exit 0)
└── control/    ML_STOP_FILE    (created on stop / stop_by)
```

- `command` is an argv array executed directly in `ML_WORK_DIR` without shell expansion. Use either `code` for one file or `code_root` for a read-only tree inside `readonly_roots`. For `code_root="store://src/project"`, launch `["python","../code/project/train.py"]`. Archives are never auto-extracted.
- On reusable devices, `input_cache="auto"` shares verified datasets across generations using read-only hard links. Use `"off"` to bypass or `input_cache_max_bytes` to evict the oldest unreferenced files. Release clears the cache. Inspect `transfer.cache_hits` and `transfer.cache_hit_bytes` via `diagnose RUN`.
- **`input_roots` (read-only directory trees)**: each directory must lie inside `readonly_roots`. For `"input_roots": ["store://src/datasets/tc_wp_1a"]`, files stage under `ML_INPUT_DIR/tc_wp_1a/<relpath>`. Paths must be unique ignoring case; empty directories are omitted. Controller seals each tree in one batch metadata query (0-byte download; Drive uses a single recursive listing; HTTP requires size + SHA-256/MD5/ETag). Keep source files immutable until agent verification completes.
- **`ML_RESUME_DIR` contract**: always set and created. When fresh, it is empty. When resuming via `run resume`, the checkpoint lands as its numeric sequence name (`ML_RESUME_DIR/<seq>`, e.g. `7`, not `ckpt-7`); external `resume_from` files keep their basename. Always scan `ML_RESUME_DIR` for files rather than hardcoding a filename.
- **Checkpoints & `ML_STOP_FILE` graceful stop (critical for cloud storage)**: write temporary files under `ML_WORK_DIR`, then atomically rename each complete checkpoint file to `ML_CKPT_DIR/ready/<positive-sequence>`. On `gdrive`/`http`, `node_agent` uploads queued checkpoints asynchronously and **unlinks `ready/<seq>` once committed to `latest.json`**; all drivers drain pending checkpoints on non-zero exit for up to `final_ckpt_grace_s=30`, bounded by `stop_by` and cancelled by release. When `ML_STOP_FILE` appears: write & rename `ready/<seq>` → **poll until `ready/<seq>` is unlinked by `node_agent`** → then exit (`0` if `required_outputs` are ready or `run stop --keep-device`; non-zero such as `75` if stopped mid-training before `required_outputs` exist).
- Task defaults include `download_workers=4` (1–16), `input_stall_s=120`, `retry_backoff_s=[1,2,4,8,16]`, `heartbeat_interval_s=15` and `checkpoint_keep=3`. Paid devices release at `stop_by` before one bounded check for a pre-deadline receipt and verified outputs.
- `[master]` defaults to `heartbeat_timeout_s=180`, `drive_refresh_lead_s=600` and `drive_refresh_interval_s=2100`. Keep reconciling during long jobs and while queued. A download can wait for a refreshed token after HTTP 401.

## Workflows (`wf`)

Save a DAG as `flow.json` (`@node/name` and `@node/checkpoint` resolve on dispatch):

```json
{
  "prepare": {
    "command": ["python", "-c", "import os,pathlib; (pathlib.Path(os.environ['ML_OUTPUT_DIR'])/'data').write_text('ready')"],
    "required_outputs": ["data"]
  },
  "train": {
    "deps": ["prepare"],
    "inputs": ["@prepare/data"],
    "command": ["python", "-c", "import os,pathlib; print((pathlib.Path(os.environ['ML_INPUT_DIR'])/'data').read_text())"]
  }
}
```

1. Run `wf plan demo @flow.json`, then `wf create experiment demo @flow.json` (each distinct `code_root` or `input_roots` directory is listed once).
2. Inspect with `wf show experiment`; update pending nodes with `wf patch experiment train @changes.json` (replaces supplied top-level fields; re-supply `input_roots` or `code_root` to refresh its snapshot).
3. `wf tick experiment` dispatches and runs one ready wave; `wf watch experiment` advances the full DAG with backoff on transient disconnects.
4. After failure, run `wf patch experiment train @changes.json --resume` (from failed node's checkpoint) or `--retry`, then watch again. Upstream outputs are preserved.
5. `wf patch experiment train --skip` skips a pending or failed step. Ordering dependencies can proceed. Remove any `@train/...` references from consumers or skip those consumers too.

## Canonical `targets.toml` & backends

Use named `[compute.<name>]` and `[storage.<name>]` tables with `store://<storage>/<path>` URIs (legacy `[colab]`/`[gdrive]`/`[targets.*]` shorthands remain compatible aliases — do not mix under the same name; storage names must be lowercase). Remote agents require Linux + Python 3.12+ on `PATH`.

### Example: Colab + readonly Drive + disjoint writable Drive

`ROOT/targets.toml`:
```toml
[master]
poll_interval_s = 5.0

[compute.colab]
type = "colab"
command = ["colab"]
absence_grace_s = 30.0
timeout = 300
high_mem = false
# shapes = { L4 = [53, 170, 4.82], A100 = [83.5, 170, 11.77] }  # Verify real rates!

[storage.data]
type = "gdrive"
root = "gdrive://research/project"
command = ["rclone"]
metadata_timeout_s = 300.0

[storage.runs]
type = "gdrive"
root = "gdrive://research/ml-runs"
command = ["rclone"]
metadata_timeout_s = 300.0
```

Matching `grant.json` and `task.json`:
```json
{
  "allowed_compute": ["colab"],
  "readonly_roots": ["store://data/code", "store://data/datasets/tc_wp_1a"],
  "managed_output_prefix": "store://runs/exp-001",
  "budgets": {"CU": {"max_total": 30, "min_balance": 20}},
  "max_concurrent_devices": 1,
  "max_retries_per_run": 3
}
```
```json
{
  "code": "store://data/code/train.py",
  "input_roots": ["store://data/datasets/tc_wp_1a"],
  "command": ["python3", "../code/train.py"],
  "needs": {"preferences": ["L4"], "ram_gb": 24, "disk_gb": 60},
  "duration_s": 3600,
  "required_outputs": ["metrics.json"]
}
```

- **Colab**: named sessions (`reusable=true` by default, released immediately unless `keep_warm_s` or handoff is set), local `colab usage`, OpenSSH via `colab ssh --proxy-mode` (configure a recognized SSH key). H100/G4/L4/CPU/v5e1/v6e1 ignore `high_mem` by default (override via `fixed_ram`). A 503 allows fallback only after release is confirmed. `ram_gb` is host RAM, not VRAM.
- **Google Drive**: requires an authorized local `rclone` remote (on Windows behind a proxy, set `HTTP_PROXY`/`HTTPS_PROXY`). Node reads/writes Drive directly with short-lived access tokens (`refresh_token` stays local). Keep a single writer per task namespace and never mutate storage config while leases/refs are active.
- **Local**. Set `[compute.workstation]` with `type="local"`, `hardware`, `gpus`, `ram_gb`, `disk_gb`, `network_zones` and `mounted_volumes`. Configured local targets replace the built-in local slot. Use `type="local"` and `root` for named filesystem storage.
- **SSH (`type = "ssh"`)**: configure `host`, `gpus = [0]` (or `[]` for CPU only), `hardware`, `ram_gb`, `disk_gb`, optional `remote_root`, `python`, `ssh_args`, `network_zones`, `billing_unit`, `rate_per_hour`. Reserves configured GPUs together; verify non-interactive login and direct storage access.
- **Slurm (`type = "slurm"`)**: run on a trusted Linux submit host (`sbatch`/`squeue`/`scancel`) with `partition`, `gpu_count`, `sbatch_args`, and shared slot directory visible at the same path on submit and worker hosts. Use `gpu_count=0` for CPU jobs and `bootstrap_output` for an optional output path. The wall time is fixed. Drive token refresh and opt-in `reusable=true` handoff require `srun --overlap` on the batch node.
- **Self-hosted HTTP & shared POSIX storage**: run `python -m ml_orch_v2.storage_server --root ./objects` (binds loopback by default; set `ML_ORCH_STORAGE_TOKEN` and matching client `token_env` for scoped expiring HMAC tokens; use TLS for external endpoints). Configure `[storage.<name>]` with `type = "http"`, `base_url`, `reachable_from`, `token_env`; or shared POSIX with matching absolute path and `volume_id` on compute and storage. Missing capability intersection returns `NO_COMPATIBLE_ACCESS`.
- HTTP and Drive accept `api_timeout_s` and `transfer_timeout_s`. HTTP `auth_mode` supports `anonymous`, `scoped` (task token), `bearer` (only pass a credential safe to share with the worker) and read-only `presigned`. The built-in HTTP server pages listings and resumes large uploads in 16 MiB chunks.
- **Controller outage recovery**: run `ml-orch-v2 --root PATH reconcile` with the same targets, then check `run logs` and `run status`. Task objects are `ckpt-SEQ` and `out-NAME`; treat `latest.json` and `terminal.json` as commit markers.

## Troubleshooting

Use `ml-orch-v2 --diag-level DEBUG run submit ...` for one invocation, or set MCP `diag_level`. Defaults come from `ML_ORCH_DIAG_LEVEL`, then `[diagnostics].level` in `targets.toml`, then `INFO`.
Run `ml-orch-v2 diagnose RUN --min-level WARN --limit 20` or filter by `--op dispatch`. This reads local records only. A true `diagnostic_gap` means the controller has no terminal receipt.

## MCP

Launch `uv run --project . ml-orch-v2-mcp --root PATH` from a trusted local client. Use newline-delimited JSON-RPC over stdio (`initialize`, `notifications/initialized`, `tools/list`). Pass object-valued `spec` to `run_submit`, `wf_create`, `wf_watch`; read envelopes from `structuredContent` or text content. For MCP `run_fetch`, pass a new bare filename under the state directory's `exports/` folder (existing files and subdirectories are refused). Submission and tick default to non-blocking (`wait: true` to block); reconcile after reconnects.
