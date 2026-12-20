# ml-orchestrator-v2 实盘改进清单（Backlog）

> 来源：2026-12-20 真实 Colab RTX PRO 6000（`G4`）44.65 GB / 237+ 文件长跑实测（`tc-omnipolar-repro-v3` `M2 → E3`）。

## P0 · 架构级改进

### 1. 彻底解耦 `D`（设备租约）与 `T`（任务租约）的生死判定，引入设备级健康检验
- **现场现象**：`M2` 在 Pro6000 上完成 44.65 GB 拉取（240s，0 重试）并稳定训练 30.2 分钟、提交 457.8 MB 断点（15.95s）后，训练子进程因偶发 `CUDA error: an illegal memory access` 退出 `exit_code = 1`。`master.py` 因 `task_result == "failed"` 直接跳过 `keep_warm_s` 杀掉整个 VM，导致盘内 44.65 GB `D/_cache/` 被连带销毁，续跑被迫重新抢卡并重下 44.65 GB。
- **架构根因**：违背 D/T 双租约分离原则——把“进程报错（`T` 失败）”直接等同于“机器死亡（`D` 故障）”。
- **目标设计**：
  1. `T` 结束（无论 `succeeded` / `failed` / `stopped`）仅结束当前代次 `T`、清理工作区并落账回执与断点；
  2. `D` 的去留由 `D` 自己的策略（`keep_warm_s`、`stop_by`、预算、是否显式释放）与**设备级健康检验**决定：
     - 独立健康探测：主机连通性 + GPU/驱动状态（如 `nvidia-smi` / 轻量 CUDA 探针）+ 磁盘余量；
     - **健康** → `D` 保持存活并保留 `D/_cache/`，等待同 Grant 下一代 `T`（自动续跑或代码热修续跑）0 秒命中缓存接管；
     - **不健康 / 超过保温窗 / 到 `stop_by` / 显式释放** → 立即无条件 `release(D)` 换新机。

## P1 · 无人值守容错与效率改进

### 2. 带「进度守卫」的自动续跑策略（`auto_resume`）
- **需求**：面对云端抢占（`LOST`）或偶发硬件/CUDA 异常（`EXIT_NONZERO`），支持任务/Workflow 级可选 `auto_resume` 策略（受 `Grant.max_retries_per_run` 硬封顶）。
- **防死循环守卫**：仅当本轮产出更高序号的新断点（或故障属于可恢复基础设施类）时自动从最新断点续跑；若无新进度且连续复现同类非零错误，立即终止上报，绝不空烧预算。

### 3. 故障卡型临时降权（Grant 白名单内）
- **需求**：若某硬件型号（如特定批次 Blackwell `G4`）在同一 Run 内连续多次触发同类硬件/CUDA 故障，在 Grant 允许的 `allowed_hardware` 白名单内自动临时将其排到次选型号（如 `H100`）之后重试。

### 4. 大卡场景下缩短默认断点发布间隔（业务/模板建议）
- **实测数据**：457.8 MB 断点直传 Drive 仅需 **15.95 秒**（0 重试），而 `repro_v3_mlorch_wrapper.py` 默认 `MLR_CKPT_MIN_INTERVAL_S = 900`（15 分钟）。在高速卡上可将业务断点间隔调至 **5–8 分钟**，大幅降低突发故障回退损失。

### 5. `compute_colab.py` 在 503 后核验 `sessions()` 遇瞬时网络抖动无重试，误将干净 503 升级为 `CREATE_EXPIRED` 并消耗重试额度
- **现场现象**：第 3 轮抢 `G4` 返回干净 503 后，紧随其后的 `colab sessions` 核验遭遇一次 4.3 秒的瞬时网络/代理抖动（`rc=1`），`ensure()` 直接抛出 `IO` → 进入 `PendingVerify` → 420 秒后 `CREATE_EXPIRED`（0 CU），白白消耗了 1 次 `max_retries_per_run` 额度并导致整条工作流撞 `retry limit` 停机。
- **目标修复**：503 拒配后调用 `self.sessions()` 做残留核验时，增加有界短重试（如 2–3 次、间隔 2s），过滤瞬时网络/代理抖动，避免将干净 503 误升级为 `PendingVerify / CREATE_EXPIRED`。

### 6. `run extend` 支持在线延长 `waiting_capacity` 任务的等待窗口
- **现场现象**：排队抢卡期间用户要求扩大剩余等待窗口时，`run extend` 目前仅支持已绑定活跃设备的 `stop_by`，对 `waiting_capacity` 排队 Run 报 `StaleLease`，被迫先 `run stop` 等在途建机收尾后再 `wf patch --retry`。
- **目标修复**：`run extend RUN --acquire-timeout +S`（或扩展 `acquire_by`）允许在排队态直接原子延长等待窗口，不中断在途抢卡。

### 7. 实盘已现场修复记录（2026-12-20）
- **`bd4c31f`**：修复 `compute_colab.py:255` 使用整段 `re.fullmatch` 导致真实多行 `[colab]` 503 拒配输出被误判为 `PendingVerify → CREATE_EXPIRED` 的问题（保留对混合输出与 `"503 ms"` 的严格拦截）。
- **`56e0737`**：为 `compute_colab.py` 503 拒配后的 `self.sessions()` 残留核验增加 3 次短重试（2s 间隔），避免瞬时网络/代理抖动将干净 503 误升级为 `CREATE_EXPIRED`。
