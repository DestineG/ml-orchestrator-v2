# ml-orchestrator-v2 实盘改进清单（Backlog）

> 来源：2026-12-20 真实 Colab RTX PRO 6000（`G4`）44.65 GB / 237+ 文件长跑实测（`tc-omnipolar-repro-v3` `M2 → E3`）。

## P0 · 架构级改进

### [x] 1. 彻底解耦 `D`（设备租约）与 `T`（任务租约）的生死判定，引入设备级健康检验
- **现场现象**：`M2` 在 Pro6000 上完成 44.65 GB 拉取（240s，0 重试）并稳定训练 30.2 分钟、提交 457.8 MB 断点（15.95s）后，训练子进程因偶发 `CUDA error: an illegal memory access` 退出 `exit_code = 1`。`master.py` 因 `task_result == "failed"` 直接跳过 `keep_warm_s` 杀掉整个 VM，导致盘内 44.65 GB `D/_cache/` 被连带销毁，续跑被迫重新抢卡并重下 44.65 GB。
- **架构根因**：违背 D/T 双租约分离原则——把“进程报错（`T` 失败）”直接等同于“机器死亡（`D` 故障）”。
- **目标设计**：
  1. `T` 结束（无论 `succeeded` / `failed` / `stopped`）仅结束当前代次 `T`、清理工作区并落账回执与断点；
  2. `D` 的去留由 `D` 自己的策略（`keep_warm_s`、`stop_by`、预算、是否显式释放）与**设备级健康检验**决定：
     - 独立健康探测：主机连通性 + GPU/驱动状态（如 `nvidia-smi` / 轻量 CUDA 探针）+ 磁盘余量；
     - **健康** → `D` 保持存活并保留 `D/_cache/`，等待同 Grant 下一代 `T`（自动续跑或代码热修续跑）0 秒命中缓存接管；
     - **不健康 / 超过保温窗 / 到 `stop_by` / 显式释放** → 立即无条件 `release(D)` 换新机。

## P1 · 无人值守容错与效率改进

### [x] 2. 带「进度守卫」的自动续跑策略（`auto_resume`）
- **需求**：面对云端抢占（`LOST`）或偶发硬件/CUDA 异常（`EXIT_NONZERO`），支持任务/Workflow 级可选 `auto_resume` 策略（受 `Grant.max_retries_per_run` 硬封顶）。
- **防死循环守卫**：仅当本轮产出更高序号的新断点（或故障属于可恢复基础设施类）时自动从最新断点续跑；若无新进度且连续复现同类非零错误，立即终止上报，绝不空烧预算。

### [x] 3. 故障卡型临时降权（Grant 白名单内）
- **需求**：若某硬件型号（如特定批次 Blackwell `G4`）在同一 Run 内连续多次触发同类硬件/CUDA 故障，在 Grant 允许的 `allowed_hardware` 白名单内自动临时将其排到次选型号（如 `H100`）之后重试。

### 4. 大卡场景下缩短默认断点发布间隔（业务/模板建议）
- **实测数据**：457.8 MB 断点直传 Drive 仅需 **15.95 秒**（0 重试），而 `repro_v3_mlorch_wrapper.py` 默认 `MLR_CKPT_MIN_INTERVAL_S = 900`（15 分钟）。在高速卡上可将业务断点间隔调至 **5–8 分钟**，大幅降低突发故障回退损失。

### [x] 5. `compute_colab.py` 在 503 后核验 `sessions()` 遇瞬时网络抖动无重试，误将干净 503 升级为 `CREATE_EXPIRED` 并消耗重试额度
- **现场现象**：第 3 轮抢 `G4` 返回干净 503 后，紧随其后的 `colab sessions` 核验遭遇一次 4.3 秒的瞬时网络/代理抖动（`rc=1`），`ensure()` 直接抛出 `IO` → 进入 `PendingVerify` → 420 秒后 `CREATE_EXPIRED`（0 CU），白白消耗了 1 次 `max_retries_per_run` 额度并导致整条工作流撞 `retry limit` 停机。
- **目标修复**：503 拒配后调用 `self.sessions()` 做残留核验时，增加有界短重试（如 2–3 次、间隔 2s），过滤瞬时网络/代理抖动，避免将干净 503 误升级为 `PendingVerify / CREATE_EXPIRED`。

### [x] 6. `run extend` 支持在线延长 `waiting_capacity` 任务的等待窗口
- **现场现象**：排队抢卡期间用户要求扩大剩余等待窗口时，`run extend` 目前仅支持已绑定活跃设备的 `stop_by`，对 `waiting_capacity` 排队 Run 报 `StaleLease`，被迫先 `run stop` 等在途建机收尾后再 `wf patch --retry`。
- **目标修复**：`run extend RUN --acquire-timeout +S`（或扩展 `acquire_by`）允许在排队态直接原子延长等待窗口，不中断在途抢卡。

### [x] 7. 热复用交接（`generation >= 2`）期间瞬态 SSH 抖动（`rc=255`）直接触发 `AGENT_LOST` 并杀机，未自动重试
- **现场现象**：2026-12-21 `15:03:56`，`M3` 在 `L4`（`dfdb2df32d4a26cce9f34`，已稳跑 9.5 小时）上成功后，紧接着 `E2` 热交接（`generation=3`）在 `ssh` 拉起 `node.py` 的瞬间遇到 1 次 20 秒 Colab SSH 隧道抖动（`rc=255`），`dispatch` 进入 `PENDING_VERIFY`；尽管随后 1 分钟 `reconcile` 探测 `ssh rc=0` 证明 VM 仍然存活，但因 `gen=3` 未启动且无自动重试，`reconcile` 直接判 `AGENT_LOST` 并释放整台 VM（销毁 44 GB `D/_cache/`）且终止工作流，需人工 `wf patch --retry` 才续跑 `E2 → E3`。
- **目标修复**：
  1. 在 `dispatch` 的 SSH 上传/启动步骤增加 2–3 次幂等短重试（检查远端同代 `pid`/状态避免重复拉起）；
  2. 若 `generation >= 2` 在 `PENDING_VERIFY` 未启动成功且远端未产生任何执行副作用，优先在同一健康 `D`（或退回重新申卡）受 `max_retries_per_run` 约束自动重试，而不是直接终结整个工作流。

### [x] 8. `D/_cache/` 硬链接缓存全命中后的 `download` 阶段复算耗时优化（实测 234 文件 / 43.86 GB 耗时 157s）
- **现场现象**：`M3` 热复用 `M2` 同机 `L4` 时，234 个文件 / 43.86 GB 全部零流量命中本地硬链接（`cache_hits=234, cache_hit_bytes=43.86 GB`，新下载仅 1.00 GB），但 `phases_ms.download` 仍耗时 `157.5s`（2.6 分钟），疑似命中缓存后对 43.86 GB 逐文件重新读盘算 SHA-256 所致（对比 `verify` 仅 3.13s）。
- **目标修复**：对 `D/_cache/` 内已由本机 `node.py` 校验写入的只读不可变对象（`chmod 0444`），结合 `(inode, size, mtime_ns)` 快速信任校验或并行哈希，把 44 GB 热复用准备时间从 ~157s 压到 `< 15s`。

### 9. 实盘已现场修复记录（2026-12-20）
- **`bd4c31f`**：修复 `compute_colab.py:255` 使用整段 `re.fullmatch` 导致真实多行 `[colab]` 503 拒配输出被误判为 `PendingVerify → CREATE_EXPIRED` 的问题（保留对混合输出与 `"503 ms"` 的严格拦截）。
- **`56e0737`**：为 `compute_colab.py` 503 拒配后的 `self.sessions()` 残留核验增加 3 次短重试（2s 间隔），避免瞬时网络/代理抖动将干净 503 误升级为 `CREATE_EXPIRED`。

## P2 · 二轮全量实盘新发现（2026-12-22）

### 10. Colab 冷启动（`gen=1`）SSH 隧道延迟就绪超过首次 `dispatch` 重试窗，误将已抢到的健康卡 `CREATE_EXPIRED` 释放
- **现场现象**：2026-12-22 `01:33:16` `M1_BASE` 在 `repro-v3-full-v2-r1` 中成功向 Colab 申请到 `L4`（`d8a1f105fb24d520bf35d`，`01:35:26` `colab new rc=0`）。随后 `01:35:46–01:36:13` 连续 6 次 SSH 均返回 `rc=255`，约 47 秒后 `dispatch` 放弃进入 `PENDING_VERIFY`；但 **`01:38:03`（建机返回后 2 分 37 秒）SSH 才真正打通（`rc=0`）**，此时 `reconcile` 按只查不派发原则不再补推，拖至 `01:40:28` 过期释放（损失 0.21 CU 且白白放走已抢到的卡）。同一时间 `colab` API 均 1.6s 正常返回，证实为 Colab 后端新容器 SSH 代理冷启动慢半拍。
- **目标修复**：
  1. 对新建容器（`gen=1`）在 `colab new` 返回成功后的首次 SSH 就绪等待，支持可配置/更宽裕的冷启动退避窗（例如总计 180s、指数退避 `2s/4s/8s/15s...`，同时每轮遵守 Grant 撤销/释放取消回调与 `create_by`/`stop_by` 上限）；
  2. 或在 `reconcile` 确认 `gen=1` 处于 `unstarted` 且 SSH 已通、尚在 `create_by` 内时，允许与 `gen>=2` 对等触发一次幂等补推（带 `slot/.boot.lock` 防双启）。

### 11. 抢卡排队支持原生「分阶段放宽候选卡型」（Staged Hardware Fallback）
- **需求来源**：用户实盘提出“前 2 小时只抢 `G4`/`H100`，2 小时后仍无容量再自动加入 `A100`/`L4`”，目前需由外部定时执行 `wf patch` 实现。
- **目标设计**：在 `needs` / `acquisition` 中支持可选分阶段策略（全部受 `Grant.allowed_hardware` 硬白名单约束），按已等待时长自动解锁下一档候选卡型，无需人工干预或中断排队。

### 12. 热复用交接时若旧机剩余 `stop_by` 不足下个节点的 `duration_s`，不会延长机器寿命，被迫弃机重抢重下
- **现场现象**：2026-12-22 `06:49`，`M1_BASE` 在 `L4`（`dc637b6d6d8e7faa65669`）跑完时，该机健康且盘内已有 34.79 GB 缓存、`Grant.allow_extension = true`、预算充足，但因剩余租约（~2 小时）小于 `M1` 的 `duration_s`（4 小时），`_candidates()` 静态过滤掉了该热机，导致旧机释放、下游重新抢卡并重新下载 35.12 GB 数据。

### 13. `wf create` 阶段未预校验节点 `inputs` 中静态 `store://` 文件是否存在
- **现场现象**：2026-12-22 `08:09`，`repro-v3-full-v2-r1` 在 `wf create` 封装时顺利通过，直到运行约 8 小时后真正派发 `E1` 节点时，才发现静态输入 `store://v1_artifacts/.../smoke.json` 在远端不存在并报 `FileNotFoundError`。

### 14. `dispatch_failed` 事件仅记录异常类名，未记录具体缺失的文件路径/URI
- **现场现象**：上述 `E1` 派发失败时，`events` 表中 `dispatch_failed` 仅记录 `{"workflow": "repro-v3-full-v2-r1", "node": "E1", "reason": "FileNotFoundError"}`，未包含缺失的 URI 或异常详情，排查时需人工逐个检查输入路径。

### 15. `M2` 配置 `auto_resume="progress"` 且已落盘 19 个断点，遇 Colab 抢占（`AGENT_LOST` + 多次 `release_unconfirmed` 后确认释放）时未触发自动续跑，节点被直接标为 `failed`
- **现场现象**：2026-12-22 `13:30–13:34`，`repro-v3-full-v2-r1` 中 `M2`（`r02c2b8557dd2ce269d2c`，`auto_resume="progress"`，`max_retries_per_run=10`，已落盘 19 个断点 `ref:604cc1e9...`）在末尾评估阶段遇 `AGENT_LOST`，经历 7 次 `release_unconfirmed` 后于 `13:34:53` 确认释放；但未生成 `recovery_claims` 自动续跑记录，`M2` 直接落入 `failed`（同工作流内并行的 `E1` 随即占用单机槽位开始抢卡），需人工 `wf patch M2 --retry` 才从 `seq=19` 续排。

### 16. `SKILL.md` 发车前对齐清单未包含“是否记录运行过程中的问题到 `.md`（路径与记录口径）”
- **现场现象**：当前 `docs/SKILL.md` 的发车前对齐 5 项仅覆盖实验目标、预算/时长、算力/卡型、存储路径与容错策略，未提示 Agent 事前与用户商讨是否开启运行问题记录 `.md` 及记录格式（例如仅记问题现象、不写方案）。

### 17. `colab new` 非 503 异常退出进入 `PENDING_VERIFY → CREATE_EXPIRED` 时，诊断日志与事件未记录 `stderr` 摘要
- **现场现象**：2026-12-22 `17:39:22`，`M3` 申 `G4`（`d5006911f96b3dfea68d8`）在 65.7 秒后以 `rc=1` 提前退出并转入 `PENDING_VERIFY`（6 分钟后 `CREATE_EXPIRED`）。`orch.jsonl` 仅记 `op="colab", rc=1, error_code="EXIT"`，`events` 仅记 `pending_verify {}`，均未保留脱敏后的 `stderr`/输出摘要，事后无法判断具体触发了何种错误（超时、502 或其他 CLI 报错）。

### 18. `run submit` 阻塞等待期间，任务临近 `stop_by` 时既无临期预警输出/事件，也不会在 `allow_extension=true` 且预算无上限时自动续期
- **现场现象**：2026-12-22 `17:16` 与 `18:38`，在 `tc-omnipolar-mm-runs` 的 `phase0` Grant（`allow_extension=true`、`max_total=null`）下，Colab High-RAM CPU（`d2e56696e11786b7a6924`）上通过 `run submit` 阻塞执行的两个长计算任务 `rfd60130c99b0fab480b2`（Phase 0-B）与 `r471c97bda883916b1112`（Phase 0-A）在远端进程持续活跃、心跳正常的情况下，先后推进至距离 `stop_by` 仅剩 **3 分钟**（180s）与 **10.7 分钟**（643s）。期间 `run submit` 既未输出任何临近到期预警、也未写入临期事件，亦未自动续期；若非外部人工查询 `lease list` 后手动执行 `run extend`，两个无中间断点的任务均会直接撞 `stop_by` 被强制终止并释放机器。

### 19. 主控端本地 `rclone` 同步因网络/代理抖动阻塞超时（300s）后，直接将健康运行中的远端节点误判为 `AGENT_LOST` 并尝试强杀机器，且 `auto_resume="progress"` 未生效、工作流直接退出为 `failed`
- **现场现象**：2026-12-22 `22:08–22:15`，`repro-v3-full-v2-r1` 中 `M3`（`r56be3d36b5574386f2e3`，L4 `d3535dc0c1be62a1f4c1f`，`auto_resume="progress"`）在 `22:08:01` 心跳完全正常（`diag_seq=862`, `checkpoint.committed=1`, `ssh rc=0`）。`22:08:53–22:13:53` 本地主控端一次 `rclone` 读状态调用因网络/代理抖动阻塞达 `300.015s`（`error_code="TIMEOUT"`），随后本地检测到 `now - last_seen_at = 352s` 超限，直接将该任务判为 `AGENT_LOST` 并下发 `release`（`colab stop`）。本次 `colab stop` 因同样的代理超时/`SSLEOFError` 未确认（`release_unconfirmed`），实测远端 `orch-d3535dc0c1be62a1f4c1f` 实际上并未宕机或被抢占，GPU 仍 100% 满载正常运行 `scripts/repro_v3_ml.py M3`。同时与 `#15` 一致，`M3` 已落盘 `checkpoint seq=1`（`ref:d35d98d8...`），但未触发 `auto_resume`，`wf watch` 直接以 `status="failed"` 退出。

### 20. 抢卡 `dispatch` 阶段遇瞬时网络/代理 I/O 异常（`SSLEOFError`）时直接落入 `BIND_FAILED` 并终止工作流，未在 `acquire_timeout_s` 窗口内继续重试
- **现场现象**：2026-12-22 `22:57:06–22:57:44`，`repro-v3-full-v2-r1` 中 `M3`（`re854dfdd666904cf3df7`，`acquire_timeout_s=43200`，`auto_resume="progress"`）在 `plan` 与 `admit` 成功后，`dispatch` 仅首次尝试遇本地代理 `SSLEOFError`（`orch.jsonl` 记 `op="dispatch", error_code="IO"`），随后节点直接以 `reason="BIND_FAILED"` 结束并导致 `wf watch` 退出为 `failed`，未继续在 `acquire_timeout_s` 窗口内重试或触发自动恢复。
