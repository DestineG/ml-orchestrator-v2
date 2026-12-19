---
name: ml-orch-v2
description: Plan, submit, monitor, resume and release grant-scoped ML jobs and small DAGs via ml-orch-v2 or its stdio MCP server.
---

# Operate ml-orch-v2

Use Python 3.12+ and run from the same working directory. Pass `--root PATH` before the command to share a specific state directory (default `.ml-orch-v2`). Keep this directory private. Never put cloud credentials into a command, task environment or workflow.

## Start locally

The following commands use shell quoting. On Windows, JSON arguments can also be `@path.json` strings. Use a fresh grant ID for a new authorization.

```sh
uv run --project . ml-orch-v2 --json grant create demo
uv run --project . ml-orch-v2 --json plan demo
uv run --project . ml-orch-v2 --json run submit demo '{"command":["python","-c","print(42)"],"duration_s":60}' --key smoke-1
```

- Read `ok`, then `data.task_result`, `reason`, `log_gap` and `device_released` independently. Reuse a request key only for an identical submission. A pending creation requires reconciliation before trying another machine.
- CLI submission keeps the transfer proxy alive in the foreground by default. Add `--no-wait` to `run submit`, `run resume` or `wf tick` to return after dispatch. A background worker serves transfers for the dispatched runs. Tick again to dispatch the next workflow wave. From a second shell use `lease list`, `events`, `run status RUN` and `run logs RUN --tail-bytes 8192`. Use `run stop RUN` or `lease release D` for unconditional cleanup. Repeat `reconcile` until the device is confirmed released.
- For an explicitly reusable slot, set `lease handoff D --window 300` before exit. The countdown starts when the task ends. Request `run stop RUN --keep-device` while the handoff is configured to allow a graceful stop. Wait for cleanup, then `run submit GRANT @task.json --reuse-device D`. Cancel with `lease handoff D --cancel`. A handoff does not extend the absolute deadline. Keep reconciling idle slots.
- Use `run resume RUN @changes.json` to start a related run from its latest checkpoint with a changed command or code. Use `run fetch RUN REF DESTINATION` to verify and save an artifact.

## Task and workflow files

A task needs an argv array in `command`. Optional `code`, `inputs` and `resume_from` take sealed refs or files inside the grant's `readonly_roots`. Stage distinct basenames. Read from `ML_CODE_DIR`, `ML_INPUT_DIR` and `ML_RESUME_DIR`. Write temporary files under `ML_WORK_DIR`, rename complete checkpoint files to `ML_CKPT_DIR/ready/<positive-sequence>`, poll `ML_STOP_FILE`, and place every `required_outputs` file under `ML_OUTPUT_DIR` before exiting 0.

The input stall timeout defaults to 120 seconds (`input_stall_s`), with two retries and a fresh digest check on each download. Heartbeats default to every 2 seconds (`heartbeat_interval_s`). Keep `heartbeat_timeout_s` comfortably above that interval. Set `checkpoint_keep` to a positive integer to retain the newest checkpoints (default 3). Pinned inputs are preserved. Receipt grace is capped at 120 seconds. Paid leases still end at `stop_by`.

Save this example as `flow.json`.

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

1. Run `wf plan demo @flow.json`, then `wf create experiment demo @flow.json`. Each operation lists each distinct node `input_roots` directory once. Output bindings `@node/name` and `@node/checkpoint` resolve on dispatch.
2. Use `wf show experiment` and `wf patch experiment train @changes.json` for pending nodes. Patches replace supplied top-level fields including `deps` or `needs`.
3. `wf tick experiment` runs one ready wave to completion. `wf watch experiment` advances the DAG and backs off on transient disconnects. Keep the proxy process running.
4. After failure, use `wf patch experiment train @changes.json --resume` for the failed node's checkpoint or `--retry` to rerun its template. Watch again. Successful upstream nodes retain their outputs.

## Optional backends

Enable only needed tables in `ROOT/targets.toml`. Install and authenticate the relevant provider commands separately. Remote agents require Linux and Python 3.12+ on PATH. The sample hardware capacities and CU rates are planning inputs. Verify them against the target before authorizing paid work.

```toml
[master]
poll_interval_s = 5.0

[colab]
command = ["colab"]
absence_grace_s = 30.0
timeout = 300
high_mem = false
# shapes = { L4 = [53, 170, 4.82] }  # Overrides the full catalog

[ssh]
host = "lab-alias"
gpus = [0, 1]
hardware = "A100"
ram_gb = 128
disk_gb = 500

[slurm]
hardware = "A100"
ram_gb = 64
disk_gb = 250
partition = "gpu"
submit_host = "login-alias"

[targets.lab]
type = "ssh"
host = "lab-alias"
gpus = [2]
hardware = "L4"
ram_gb = 53
disk_gb = 170
remote_root = "~/scratch/ml-orch"
python = "/opt/ml/bin/python3"
ssh_args = ["-p", "2222"]

[gdrive]
command = ["rclone"]
metadata_timeout_s = 300.0
extra_args = []
readonly_roots = ["gdrive://research/datasets"]
```

- Named targets use `[targets.NAME]` with `type` set to `ssh`, `slurm` or `colab`. Use the name as the provider ID. Remote waits default to 5 seconds between checks. Local and mock waits use 0.1 seconds.
- Remote settings include `connect_timeout_s`, `forward_timeout_s`, `keepalive_interval_s`, `keepalive_count` and `control_timeout_s`. SSH and Slurm also accept `billing_unit` and `rate_per_hour`. Use `sbatch_args` and `gpu_count` for Slurm.
- Set grant `allowed_compute` to approved provider IDs. Example paid grant settings are `{"allowed_compute":["colab"],"budgets":{"CU":{"max_total":5,"min_balance":10}}}`. Set `needs.preferences` to ordered hardware names. Inspect `plan GRANT --prefer cost` first.
- Colab uses named disposable sessions, local `colab usage`, and OpenSSH through `colab ssh --proxy-mode`. Configure a recognized SSH key. Each shape tuple is RAM, disk and CU/hour. By default H100, G4, L4, CPU, v5e1 and v6e1 ignore high memory. Use `fixed_ram` to override that list. A 503 permits fallback only after release is confirmed. Account balance changes may include sibling jobs.
- SSH reserves the configured GPU set together. Verify noninteractive login, host keys and reverse loopback forwarding. Release removes only that lease's processes and generation directories.
- Run Slurm on the submit host with `sbatch`, `squeue` and `scancel`. For distinct compute nodes configure `submit_host` for site-approved noninteractive loopback forwarding back to the submit host, or set `proxy_url` to an existing trusted tunnel endpoint. One job owns one task. Set the full duration on submission. Slurm rejects extensions and handoff.
- Enabling Drive selects the local rclone bridge for the state directory. Configure a Drive remote named `research` locally, then use a grant with `readonly_roots` such as `["gdrive://research/datasets"]` and a disjoint `managed_output_prefix` such as `"gdrive://research/runs"`. Keep a single writer per task namespace. Do not switch storage settings while leases or refs are in use.

## MCP

Launch `uv run --project . ml-orch-v2-mcp --root PATH` from a trusted local client. Use newline-delimited JSON-RPC over stdio, send `initialize` and `notifications/initialized`, then discover schemas via `tools/list`. Call `run_submit`, `wf_create`, `wf_watch` and other tools with object-valued `spec`. Read the envelope from `structuredContent` or the text content. For MCP `run_fetch`, give a new filename under the state directory's `exports/` folder. A bare filename works. Existing files and subdirectories are refused. Submission and tick default to nonblocking in MCP. Keep the session open and poll status or reconcile, or set `wait: true` to wait.
