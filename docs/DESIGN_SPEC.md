# `ml-orchestrator-v2` 详细设计书（`DESIGN_SPEC.md`）

> 基于 `docs/ARCHITECTURE.md` 编写，可直接指导 M1/M2 编码实现。  
> **工程约束**：Python `>=3.12`；核心零重型第三方依赖（纯标准库 `sqlite3 / http.server / urllib / subprocess / hashlib / tarfile / argparse`）；核心总代码量目标 **~2,500 行**；CLI 入口为 `ml-orch-v2`（绝不覆盖现有 `ml-orch`）。

---

## 一、包与目录结构

```text
ml-orchestrator-v2/
├── pyproject.toml                  # scripts: ml-orch-v2, ml-orch-v2-mcp; zero runtime deps
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DESIGN_SPEC.md
│   └── SKILL.md                    # [M2] AI Agent 操作手册
├── src/ml_orch_v2/
│   ├── __init__.py
│   ├── types.py                    # (~220行) 不可变 DTO、枚举、稳定错误码、版本化 JSON 信封
│   ├── db.py                       # (~260行) SQLite WAL 建表、BEGIN IMMEDIATE 事务、幂等检查、events 写查
│   ├── protocols.py                # (~150行) ComputeAdapter / StorageAdapter Protocol + GuardedStorage 只读守卫
│   ├── proxy.py                    # (~240行) ScopedTransferProxy（HTTP/1.1, (D,gen,T) 令牌围栏, 快通道回执）
│   ├── master.py                   # (~520行) LocalMaster（预算不等式、D/T 派发、gen++热机复用、独立清场 Reconciler）
│   ├── workflow.py                 # (~220行) [M2] 轻 DAG 胶水（wf create/patch/tick/watch + 单次只读树缓存）
│   ├── cli.py                      # (~280行) Agent CLI (`ml-orch-v2 --json`)
│   ├── mcp.py                      # (~160行) [M2] 同构薄 MCP stdio JSON-RPC Server
│   ├── agent/
│   │   └── node_agent.py           # (<400行) 单文件零依赖远端代理（沙箱/6目录/fadvise/cgroup/进展上传/小回执/stop_by）
│   └── adapters/
│       ├── __init__.py
│       ├── registry.py             # (~60行)  适配器加载与 targets 配置解析
│       ├── compute_local.py        # (~180行) [M1] LocalProcessCompute（跨 Win/Linux 本机进程组槽位）
│       ├── compute_mock.py         # (~220行) [M1] MockCloudCompute（可注入 503/迟到创建/失联/OOM/断电/上传停滞）
│       ├── storage_local.py        # (~180行) [M1] LocalFSStorage（原子写 + latest.json + 校验）
│       ├── compute_colab.py        # (~260行) [M2] ColabAdapter（>=240s 对齐退避, L4 不叠 --high-mem）
│       ├── compute_ssh.py          # (~220行) [M2] SSHAdapter（实验室 attached 槽位 + 反向隧道）
│       ├── compute_slurm.py        # (~180行) [M2] SlurmAdapter（sbatch/squeue/scancel, D/T 1:1 原子提交）
│       └── storage_gdrive.py       # (~220行) [M2] GDriveAdapter（本地零凭据桥 + 单次 list_tree 缓存）
└── tests/
    ├── test_db_and_budget.py       # [M1] DDL 约束、(D,gen) 唯一、预算不等式、并发兄弟识别
    ├── test_proxy_and_agent.py     # [M1] 令牌吊销 403、目录只读、fadvise、terminal.json、on_ack 看门狗
    ├── test_master_lifecycle.py    # [M1] 全生命周期、热修续跑、热机接力递增代次防误杀
    ├── test_fault_injection.py     # [M1] MLO-01/02/08/09/11 + Colab Issue 1/2/3 红队故障注入
    └── test_m2_backends_wf_mcp.py  # [M2] Colab/SSH/Slurm/GDrive(含 mock)、Workflow patch/tick/watch、MCP
```

---

## 二、SQLite WAL 完整 DDL（6 张核心逻辑表）

每次打开连接强制执行：
```sql
PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 10000;
PRAGMA foreign_keys = ON;
PRAGMA synchronous = NORMAL;
```
所有写事务统一使用 `BEGIN IMMEDIATE`，保证同机多 Agent 共享 `state.db` 时写串行化且可即时看到活跃兄弟租约。

```sql
CREATE TABLE IF NOT EXISTS grants (
    grant_id               TEXT PRIMARY KEY,
    name                   TEXT NOT NULL,
    status                 TEXT NOT NULL DEFAULT 'active'
                           CHECK (status IN ('active', 'exhausted', 'revoked')),
    budgets_json           TEXT NOT NULL,
    allowed_compute_json   TEXT NOT NULL,
    readonly_roots_json    TEXT NOT NULL,
    managed_output_prefix  TEXT NOT NULL,
    max_concurrent_devices INTEGER NOT NULL DEFAULT 2 CHECK (max_concurrent_devices >= 1),
    max_retries_per_run    INTEGER NOT NULL DEFAULT 3 CHECK (max_retries_per_run >= 0),
    created_at             REAL NOT NULL,
    expires_at             REAL
);

CREATE TABLE IF NOT EXISTS device_leases (
    device_lease_id     TEXT PRIMARY KEY,
    grant_id            TEXT NOT NULL REFERENCES grants(grant_id),
    idempotency_key     TEXT UNIQUE,
    provider_id         TEXT NOT NULL,
    backend_ref         TEXT,
    ownership           TEXT NOT NULL CHECK (ownership IN ('ephemeral', 'attached')),
    reusable            INTEGER NOT NULL DEFAULT 0 CHECK (reusable IN (0, 1)),
    generation          INTEGER NOT NULL DEFAULT 0 CHECK (generation >= 0),
    phase               TEXT NOT NULL CHECK (phase IN ('acquiring', 'active', 'releasing', 'released')),
    release_requested   INTEGER NOT NULL DEFAULT 0 CHECK (release_requested IN (0, 1)),
    device_released     INTEGER NOT NULL DEFAULT 0 CHECK (device_released IN (0, 1)),
    spec_requested_json TEXT NOT NULL,
    spec_actual_json    TEXT,
    billing_unit        TEXT NOT NULL DEFAULT 'NONE',
    rate_per_hour       REAL NOT NULL DEFAULT 0.0 CHECK (rate_per_hour >= 0.0),
    worst_case_cost     REAL NOT NULL DEFAULT 0.0 CHECK (worst_case_cost >= 0.0),
    actual_cost         REAL CHECK (actual_cost IS NULL OR actual_cost >= 0.0),
    balance_before      REAL,
    balance_after       REAL,
    create_by           REAL NOT NULL,
    stop_by             REAL NOT NULL,
    visibility_grace_s  REAL NOT NULL DEFAULT 120.0,
    keep_warm_until     REAL,
    last_seen_at        REAL,
    created_at          REAL NOT NULL,
    released_at         REAL,
    release_reason      TEXT,
    CHECK (stop_by >= create_by),
    CHECK (device_released = 0 OR release_requested = 1)
);

CREATE INDEX IF NOT EXISTS idx_dl_grant_active
    ON device_leases(grant_id, device_released, phase);
CREATE INDEX IF NOT EXISTS idx_dl_provider_ref
    ON device_leases(provider_id, backend_ref);
CREATE INDEX IF NOT EXISTS idx_dl_reconcile
    ON device_leases(device_released, release_requested, stop_by);

CREATE TABLE IF NOT EXISTS task_leases (
    task_lease_id       TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL,
    parent_run_id       TEXT,
    attempt_no          INTEGER NOT NULL DEFAULT 1 CHECK (attempt_no >= 1),
    grant_id            TEXT NOT NULL REFERENCES grants(grant_id),
    request_key         TEXT,
    request_hash        TEXT,
    device_lease_id     TEXT REFERENCES device_leases(device_lease_id),
    generation          INTEGER,
    phase               TEXT NOT NULL CHECK (phase IN ('queued', 'acquiring', 'running', 'finalizing', 'ended')),
    task_result         TEXT CHECK (task_result IS NULL OR task_result IN ('succeeded', 'failed', 'stopped', 'lost')),
    reason_code         TEXT,
    error_message       TEXT,
    stop_requested      INTEGER NOT NULL DEFAULT 0 CHECK (stop_requested IN (0, 1)),
    spec_json           TEXT NOT NULL,
    token_hash          TEXT,
    token_revoked       INTEGER NOT NULL DEFAULT 0 CHECK (token_revoked IN (0, 1)),
    latest_ckpt_ref     TEXT REFERENCES artifacts(artifact_ref),
    receipt_ref         TEXT REFERENCES artifacts(artifact_ref),
    outputs_json        TEXT,
    exit_code           INTEGER,
    log_gap             INTEGER NOT NULL DEFAULT 0 CHECK (log_gap IN (0, 1)),
    telemetry_json      TEXT,
    last_heartbeat_at   REAL,
    created_at          REAL NOT NULL,
    started_at          REAL,
    ended_at            REAL,
    UNIQUE (run_id, attempt_no),
    CHECK ((device_lease_id IS NULL AND generation IS NULL)
        OR (device_lease_id IS NOT NULL AND generation >= 1)),
    CHECK ((phase = 'ended' AND task_result IS NOT NULL)
        OR (phase != 'ended' AND task_result IS NULL))
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_tl_device_gen
    ON task_leases(device_lease_id, generation)
    WHERE device_lease_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS uq_tl_request_key
    ON task_leases(grant_id, request_key)
    WHERE request_key IS NOT NULL AND attempt_no = 1;
CREATE INDEX IF NOT EXISTS idx_tl_run ON task_leases(run_id, attempt_no);
CREATE INDEX IF NOT EXISTS idx_tl_active ON task_leases(phase, last_heartbeat_at);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_ref            TEXT PRIMARY KEY,
    storage_id              TEXT NOT NULL,
    uri                     TEXT NOT NULL,
    kind                    TEXT NOT NULL CHECK (kind IN ('code', 'dataset', 'env', 'checkpoint', 'receipt', 'output')),
    sha256                  TEXT NOT NULL,
    size_bytes              INTEGER NOT NULL CHECK (size_bytes >= 0),
    format                  TEXT NOT NULL DEFAULT 'file',
    producer_task_lease_id  TEXT REFERENCES task_leases(task_lease_id),
    seq                     INTEGER CHECK (seq IS NULL OR seq >= 1),
    pinned                  INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0, 1)),
    meta_json               TEXT,
    created_at              REAL NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_art_task_kind_seq
    ON artifacts(producer_task_lease_id, kind, seq)
    WHERE producer_task_lease_id IS NOT NULL AND seq IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_art_storage_uri ON artifacts(storage_id, uri);

CREATE TABLE IF NOT EXISTS workflows (
    workflow_id TEXT PRIMARY KEY,
    grant_id    TEXT NOT NULL REFERENCES grants(grant_id),
    name        TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'succeeded', 'failed', 'stopped')),
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS workflow_nodes (
    workflow_id           TEXT NOT NULL REFERENCES workflows(workflow_id) ON DELETE CASCADE,
    node_id               TEXT NOT NULL,
    deps_json             TEXT NOT NULL DEFAULT '[]',
    spec_template_json    TEXT NOT NULL,
    status                TEXT NOT NULL DEFAULT 'pending'
                          CHECK (status IN ('pending', 'running', 'succeeded', 'failed', 'skipped')),
    active_run_id         TEXT,
    active_task_lease_id  TEXT REFERENCES task_leases(task_lease_id),
    resolved_outputs_json TEXT,
    updated_at            REAL NOT NULL,
    PRIMARY KEY (workflow_id, node_id)
);

CREATE TABLE IF NOT EXISTS events (
    event_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL NOT NULL,
    grant_id        TEXT,
    run_id          TEXT,
    device_lease_id TEXT,
    task_lease_id   TEXT,
    generation      INTEGER,
    event_type      TEXT NOT NULL,
    billing_unit    TEXT,
    cost_delta      REAL,
    payload_json    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ev_ts ON events(ts);
CREATE INDEX IF NOT EXISTS idx_ev_run ON events(run_id, event_id);
CREATE INDEX IF NOT EXISTS idx_ev_device ON events(device_lease_id, event_id);
```

### 预算准入计算法则（`master.py`，按计价单位独立核对）
对某 `(grant_id, billing_unit)` 在时刻 `now`：
1. `known_actual` = 所有 `actual_cost IS NOT NULL` 的 `device_leases.actual_cost` 之和。
2. `unsettled_upper` = 所有 `actual_cost IS NULL` 的 `device_leases` 的上界之和：
   - 若 `device_released = 1` 且 `backend_ref IS NULL`（明确拒配或过 `create_by + visibility_grace_s` 核实未创建）→ `0.0`；
   - 若 `device_released = 1` 且 `backend_ref IS NOT NULL` → `max(0.0, min(last_seen_at or released_at, stop_by) - created_at) / 3600 * rate_per_hour`；
   - 若 `device_released = 0` → `max(0.0, stop_by - created_at) / 3600 * rate_per_hour`。
3. `new_worst`：新建设备时为 `(stop_by - now) / 3600 * offer.rate_per_hour`；热机复用（不延长 `stop_by`）为 `0.0`；延长 `stop_by` 时仅计增量时间。
4. **准入不等式**：`known_actual + unsettled_upper + new_worst <= max_total`（`max_total is None` 时放行并优先按速度选卡）且 `account_balance - unsettled_upper - new_worst >= min_balance`。

---

## 三、两条极薄适配器精确 Python Protocol

### 1. `ComputeAdapter`（`protocols.py`）
- `offers(needs: HardwareNeeds) -> list[Offer]`
- `ensure(device_lease_id: str, spec: EnsureSpec, create_by: float, stop_by: float, reuse_device: str | None = None) -> EnsureResult`
- `inspect(device_lease_id: str | None = None) -> list[InspectResult]`
- `release(device_lease_id: str, backend_ref: str | None = None) -> ReleaseResult`

### 2. `StorageAdapter` + 结构性 `GuardedStorage`（`protocols.py`）
- `get(uri: str) -> Iterator[bytes]`
- `put(namespace, kind, seq, name, stream, size_bytes=None, on_ack=None) -> PutResult`
- `list(namespace, kind=None, cursor=None, limit=100) -> ListPage`
- `list_tree(root_uri: str) -> list[ObjectMeta]`
- `prune(namespace, keep_uris: frozenset[str]) -> int`
- `GuardedStorage`：规范化 URI 硬拒绝 `readonly_roots` 写入/删除（抛 `ReadOnlyViolationError`）；`checkpoint` 两阶段提交 + 原子更新 `latest.json`（禁止旧 `seq` 回退）；`TreeCache` 单次操作内缓存 `list_tree()`。

---

## 四、Scoped Transfer Proxy 与 `node_agent.py`（`<400` 行）

### 1. Scoped Transfer Proxy（`proxy.py`）
- 一次性随机令牌（SQLite 存 `SHA-256`）+ `X-Lease-Fence: <D>:<gen>:<T>`；每次请求及流式上传每 256 KiB 块校验令牌未吊销、未过期、代次匹配、`release_requested == 0`，否则立刻返回 **`HTTP 403 TOKEN_REVOKED_OR_STALE_GEN`**。
- 6 个端点：`GET /v1/in/<artifact_ref>`、`PUT /v1/out/<kind>/<name>?seq=<int>`、`POST /v1/receipt`（<=128 KiB 独立快通道）、`POST /v1/heartbeat`（下发 `stop`/`stop_by`/`generation`）、`POST /v1/logs`、`GET /v1/health`。

### 2. `node_agent.py`（单文件零依赖，`<400` 行）
- 7 个 `ML_*` 环境变量：`ML_CODE_DIR`、`ML_INPUT_DIR`、`ML_RESUME_DIR`（均 `0555` 只读）、`ML_WORK_DIR`（`TMPDIR`）、`ML_CKPT_DIR`（写临时名原子改名 `ckpt/ready/<seq>`）、`ML_OUTPUT_DIR`（`exit 0` 收集 `required_outputs`）、`ML_STOP_FILE`。
- 零凭据白名单环境启动独立进程组；大文件（`>16 MiB`）落盘后即调 `os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)`；Linux 采 `memory.current` + `memory.stat` (`anon/shmem/file/file_dirty`) + `memory.events` (`oom/oom_kill`)；独立上传线程维护 **1 在传 + 1 待传** 断点队列与 `on_ack` 单调进展看门狗（默认 `stall_timeout_s=120s`，无固定总时长墙，中间失败绝不写 `ML_STOP_FILE`）；进程退出 3s 排空管道并脱敏打包 `<=64 KiB` `terminal.json` 直传 `/v1/receipt`；本地 `stop_by` 独立自毁兜底。

---

## 五、Agent CLI（`ml-orch-v2 --json`）与同构薄 MCP

- 统一版本化 JSON 信封：`{"v":1,"ok":true,"data":{...},"error":null,"truncated":false}`；
- 核心命令：`grant create/show/revoke`、`plan`、`run submit/resume/status/logs/stop/extend/fetch`、`lease list/handoff/release`、`reconcile`、`events`、`wf create/show/patch/tick/watch` [M2]；
- `mcp.py` [M2]：纯 stdlib `stdin/stdout` JSON-RPC 2.0，直接复用 `LocalMaster` / `WorkflowEngine`。

---

## 六、两期里程碑

- **M1（纯内核 MVP）**：`pyproject.toml` + `types.py` + `db.py` + `protocols.py` + `proxy.py` + `agent/node_agent.py` (`<400` 行) + `master.py` + `LocalProcessCompute` + `MockCloudCompute` + `LocalFSStorage` + `cli.py` + 完整单测与故障注入测试（`MLO-01/02/08/09/11` + 热机 `gen++` 围栏 + 热修续跑 + `ReadOnlyViolationError`）。
- **M2（真实后端 + Workflow + MCP + Skill）**：`ColabAdapter` + `GDriveAdapter` + `SSHAdapter` + `SlurmAdapter` + `workflow.py`（`watch` 瞬断退避重连）+ `mcp.py` + `docs/SKILL.md` + 适配器契约测试与全栈集成测试。
