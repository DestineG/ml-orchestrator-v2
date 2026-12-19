# `ml-orchestrator` v2 架构蓝图（已定稿）

> **定位**：面向 **AI Agent**、支持**尽可能广的算力与存储后端**的极简 ML 编排底座（目标核心代码 **~2,500 行**，替代旧版 ~16,000 行）。  
> **核心铁律**：策略/授权与执行分离；**设备租约 `D` 管钱和机器（零数据权限），任务租约 `T` 管进程和数据（用完即吊销）**；任何故障下都守住三底线——**停得掉机器、留得住报错日志、保得住最近断点**。

---

## 一、五模块总体架构（本地单进程 + 远端薄代理）

```mermaid
flowchart TD
    CLI["Agent Interface (CLI --json + 同构薄 MCP)"]
    subgraph Local["本地单一进程 · 共享单个 SQLite WAL"]
        LOG["使用日志记录 (Audit/Usage Events · 只记事实不反锁)"]
        MASTER["本地总管理 (Local Master: Grant 预算护栏 · 统筹 D/T 租约 · 签发/吊销存储权限 · 独立清场 · 轻 Workflow)"]
        DEV["设备管理 (Device Manager · 4 方法插件: Colab / SSH / RunPod / Slurm)"]
        STO["存储管理 (Storage Manager · 3+1 方法插件: GDrive / S3 / R2 / LocalFS)"]
    end
    AGENT["机器总管理代理 (Machine Agent · 单文件 <400 行 · 零凭据沙箱 · 6 目录契约)"]

    CLI --> MASTER
    MASTER -->|只追加事件/用量| LOG
    MASTER -->|设备租约 D: offers/ensure/inspect/release| DEV
    MASTER -->|存储操作: get/put/list/prune| STO
    DEV -->|启停实例/槽位/批作业| AGENT
    STO -->|受限代理隧道/预签名/只读挂| AGENT
```

### 3 条防写重红线
1. **本地 4 模块同进程共享单个 SQLite（WAL）**：绝不拆多进程/微服务，彻底避免跨服务互等锁死；同机多 Agent 共享 `state.db` 天然识别活跃兄弟租约，消灭并发抢卡 `ORPHAN_SUSPECTED` 误判。
2. **使用日志只记事实，绝不反锁控制流**：日志用于追踪、计费解释与排障，任何日志或对账异常都绝不能否决停机止损。
3. **机器总管理代理只做薄执行官（`<400` 行）**：无权自行续租机器、无权拒绝停机（彻底删除 `POLICY_FROZEN`）。

---

## 二、核心领域模型（5 个一等概念）

| 概念 | 最小职责与核心不变量 |
|---|---|
| **1. `Grant`（顶层总预算与权限护栏）** | 用户开工前一次性签发：允许的算力与输入/输出范围、按计价单位（CU/USD/GPU-h）设定的总预算与账户最低保底余额、并发与重试上限。**创建即自带本次资源的无条件回收权**（取消额外 `allow_destructive` 自锁）；支持 Agent 在总额内用 `run extend` 上调单任务软线。 |
| **2. `Device Lease (D)`（设备租约）** | 管**钱和机器**，**零数据权限**：绑定 `device_lease_id`、后端真实句柄、归属（`ephemeral` 销毁/撤单 vs `attached` 共享机仅还槽）、费用上界、`create_by`（最迟创建）与绝对 `stop_by`（最迟停费，离线亦由平台/独立倒计时兜底）、清场证明 `device_released`。算力费按 `D` 只计一次。 |
| **3. `Task Lease (T)`（任务租约）** | 管**进程和数据**，用完即吊销：将单次执行尝试绑定到 **`(D, 代次)`**，含命令、代码 `Ref`、只读输入 `Ref[]`、可选解耦断点 `resume_from: Ref`、有序硬件偏好（如 `["H100","A100","L4"]`）、本次最小只读/隔离写存储权限与退出小回执。**断点与代码哈希解耦**，改代码可直接从任意已有断点新建关联任务续跑。 |
| **4. `Artifact Ref`（不可变对象引用）** | 统一表达已封存版本（位置、大小、摘要、类型：`code / dataset / env / checkpoint / receipt / output`）。半包不可见、迟到旧序号不可覆盖新断点；每个任务维护 `O(1)` 原子指针 `latest.json`（滚动保留最近 K 个有效版本及被引用版本）。 |
| **5. `Workflow`（极轻 DAG 胶水）** | 仅存任务模板与依赖边；派发节点时才将上游产物解析为具体 `Ref`。所有未派发节点随时可 `wf patch` 换卡、改参、改代码或改依赖，单步失败只重做该步。 |

---

## 三、双租约协作铁律与 4 类算力映射

### 1. 三条协作铁律（零死锁、零串权）
1. **停设备永远优先（单向支配）**：`release(D)` 先在 SQLite 落盘不可逆释放意图、禁止再绑定，直接走设备管理停机/撤单——**不等任务确认、不等存储回执、不等费用结算**；即使迟到创建回包到达也立刻回收，直至后端证实无待生效请求且无残留才置 `device_released=true`。
2. **`(D, 代次)` 围栏防热机误杀**：同一 `D` 同时只跑一个 `T`；默认用完即放。仅当同一 `Grant` 内支持安全复用的后端（如 Colab/SSH/RunPod）显式开启热机交接（硬上限 ≤15 分钟）且前序任务进程已退、必交产物已提交、写权已吊销、工作区已清理时，Master 在同一事务内递增代次（`gen: 1 → 2`）再绑定新任务 `T_B`。`T_A` 的迟到 `stop` 或旧写入因代次过期被机器代理和存储管理直接拒收。
3. **默认 `D + 首个 T` 一起提交**：首版将 `D` 和首个 `T` 的规格一步提交，天然适配 Slurm 单次批作业（无需先租空机再派任务）。

### 2. 四类算力统一映射

| 算力类型 | 设备租约 `D` | 任务租约 `T` 与复用 | 释放 `D` 的动作 |
|---|---|---|---|
| **Colab 自建会话** | 一个受管会话 | 一次脚本执行，可按条件串行接力（递增代次） | 终止本次会话 |
| **实验室 SSH / 本机** | 获准使用的 GPU 槽位 | 一个隔离进程组，可重新派发 | 杀进程组、还槽位（保留主机） |
| **RunPod / AutoDL 租卡云** | 一个受管实例及附属计费资源 | 一次沙箱执行，可串行复用 | 销毁实例并核实附属资源费用 |
| **Slurm / HPC 批作业** | 单个 Job ID 对应的排队与分配 | **`D` 与 `T` 1:1 同生共死**（一步提交） | `scancel` 撤单，调度器收回资源 |

---

## 四、适配器契约与机器总管理代理（Node Agent）

### 1. 两条极薄插件接口（接新后端不改核心）
- **设备管理 `ComputeAdapter`（4 方法）**：
  1. `offers(needs)`：报可用规格、真实固定 RAM/盘容量、费率、隔离能力与余额（消除 Colab `L4` 误乘 `--high-mem` 2×）。
  2. `ensure(device_lease_id, spec, create_by, stop_by, reuse_device=None)`：幂等申请并启动代理；底层重试期限由适配器统一管理，清晰区分明确拒配 `CapacityUnavailable`（如 503，0 残留）与 `PendingVerify`。
  3. `inspect(device_lease_id=None)`：按 ID 核实创建结果、运行态与可归因实耗费用；传 `None` 列举活跃实例供清扫与兄弟核对。
  4. `release(device_lease_id)`：无条件幂等停机/撤单/清进程组，证实无待生效请求且无残留才返回 `clean=true`。
- **存储管理 `StorageAdapter`（3+1 方法）**：
  1. `get(ref)`：只读拉取（小盘默认单份直拉 `cache_mode=none`；同批次 `plan` 仅单次枚举只读目录树）。
  2. `put(namespace, kind, seq, stream, on_ack)`：限本次任务命名空间写入，带字节确认回调 `on_ack`，校验后原子切换 `latest.json` 返回 `Ref`（旧序号禁止覆盖新指针）。
  3. `list(namespace, kind, cursor, limit)`（含 `list_tree(root)`）：游标增量列举。
  4. `prune(namespace, keep_refs)`：仅限托管输出区滚动清理，引擎层硬拒绝触碰任何只读数据集根路径。

### 2. 机器总管理代理（`<400` 行，零凭据沙箱）
- **零凭据传输**：主存储密钥永久留在本地，仅授予监管进程单任务受限传输权（本地 Scoped HTTP 代理隧道 / S3·R2·OSS 短时单路径预签名 URL / HPC 只读挂）；训练进程在独立进程组（PGID/cgroup v2）内以白名单环境变量运行，只见 6 个本地目录：`code/`、`inputs/`、`resume/`（全只读）｜`work/`（临时盘）｜`ckpt/`（原子改名 `ckpt/ready/<seq>` 触发接管）｜`out/`（`exit 0` 收集必交产物）+ 协作停止哨兵 `ML_STOP_FILE`。
- **4 项内建工程护栏**：
  1. **页缓存驱逐**：大输入文件（`>16 MiB`）落盘/解压后即调 `os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)`。
  2. **细分 cgroup 遥测**：独立心跳上报 `memory.current`、`memory.stat`（`anon/shmem/file/file_dirty`）与 `memory.events`（`oom/oom_kill`）。
  3. **退出小回执快通道**：退出瞬间限时排空管道，将最后 **32–64 KiB 日志 + 退出码 + OOM 证据** 打包为 `terminal.json` **绕过大文件队列直传**，短宽限等确认再放机；突断电显式标注日志缺口而非误导性 `0 B`。
  4. **单调进展上传看门狗 + 有界队列**：删掉固定 60s 上传总时长墙；仅当同一对象 `on_ack` 字节连续窗口无新高才判停滞；中间断点上限 **1 份在传 + 1 份最新待传**，失败仅告警重试永不触发 `ML_STOP_FILE`。

---

## 五、轻量预算公式与刻意删减清单

- **无人值守付费准入（同计价单位单不等式）**：
  $$\text{已知实耗} + \text{未结在途上界} + \text{本次最坏费用} \le \text{授权总额} \quad (\text{且实测余额} \ge \text{保底红线})$$
  结算后立即用后端实耗替换估算；过 `create_by` + 可见窗口未见资源即归零；过 `stop_by` 即封顶在途上界，永不永久锁额。
- **对外正交返回**：`{"v":1,"run":"r7","device_lease":"d2","task_lease":"t2","phase":"ended","task_result":"lost","reason":"AGENT_LOST","device_released":false,"next":"status","retry_after_s":10,"checkpoint":"ref:92"}`。
- **彻底砍掉的旧复杂度**：手写复式 WAL 金融账本与预占额、9×11 交叉双状态机与 `POLICY_FROZEN`、`allow_destructive` 运维自锁、重型远端状态机与默认双份输入缓存、全图哈希锁与同代码续跑限制、全历史 manifest 轮询与逐节点重复定钉、冗余内嵌文件服务与独立 `broker/advisor`。
