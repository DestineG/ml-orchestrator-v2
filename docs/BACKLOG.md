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

## P2 · 二轮全量实盘新发现（2026-12-22，已完成 M1–M3 修复与双架构师红队验收）

### [x] 10. Colab 冷启动（`gen=1`）SSH 隧道延迟就绪超过首次 `dispatch` 重试窗，误将已抢到的健康卡 `CREATE_EXPIRED` 释放
- **现场现象**：2026-12-22 `01:33:16` `M1_BASE` 在 `repro-v3-full-v2-r1` 中成功向 Colab 申请到 `L4`（`d8a1f105fb24d520bf35d`，`01:35:26` `colab new rc=0`）。随后 `01:35:46–01:36:13` 连续 6 次 SSH 均返回 `rc=255`，约 47 秒后 `dispatch` 放弃进入 `PENDING_VERIFY`；但 **`01:38:03`（建机返回后 2 分 37 秒）SSH 才真正打通（`rc=0`）**，此时 `reconcile` 按只查不派发原则不再补推，拖至 `01:40:28` 过期释放（损失 0.21 CU 且白白放走已抢到的卡）。同一时间 `colab` API 均 1.6s 正常返回，证实为 Colab 后端新容器 SSH 代理冷启动慢半拍。

### [x] 11. 抢卡排队支持原生「分阶段放宽候选卡型」（Staged Hardware Fallback）
- **需求来源**：用户实盘提出“前 2 小时只抢 `G4`/`H100`，2 小时后仍无容量再自动加入 `A100`/`L4`”，目前需由外部定时执行 `wf patch` 实现。

### [x] 12. 热复用交接时若旧机剩余 `stop_by` 不足下个节点的 `duration_s`，不会延长机器寿命，被迫弃机重抢重下
- **现场现象**：2026-12-22 `06:49`，`M1_BASE` 在 `L4`（`dc637b6d6d8e7faa65669`）跑完时，该机健康且盘内已有 34.79 GB 缓存、`Grant.allow_extension = true`、预算充足，但因剩余租约（~2 小时）小于 `M1` 的 `duration_s`（4 小时），`_candidates()` 静态过滤掉了该热机，导致旧机释放、下游重新抢卡并重新下载 35.12 GB 数据。

### [x] 13. `wf create` 阶段未预校验节点 `inputs` 中静态 `store://` 文件是否存在
- **现场现象**：2026-12-22 `08:09`，`repro-v3-full-v2-r1` 在 `wf create` 封装时顺利通过，直到运行约 8 小时后真正派发 `E1` 节点时，才发现静态输入 `store://v1_artifacts/.../smoke.json` 在远端不存在并报 `FileNotFoundError`。

### [x] 14. `dispatch_failed` 事件仅记录异常类名，未记录具体缺失的文件路径/URI
- **现场现象**：上述 `E1` 派发失败时，`events` 表中 `dispatch_failed` 仅记录 `{"workflow": "repro-v3-full-v2-r1", "node": "E1", "reason": "FileNotFoundError"}`，未包含缺失的 URI 或异常详情，排查时需人工逐个检查输入路径。

### [x] 15. `M2` 配置 `auto_resume="progress"` 且已落盘 19 个断点，遇 Colab 抢占（`AGENT_LOST` + 多次 `release_unconfirmed` 后确认释放）时未触发自动续跑，节点被直接标为 `failed`
- **现场现象**：2026-12-22 `13:30–13:34`，`repro-v3-full-v2-r1` 中 `M2`（`r02c2b8557dd2ce269d2c`，`auto_resume="progress"`，`max_retries_per_run=10`，已落盘 19 个断点 `ref:604cc1e9...`）在末尾评估阶段遇 `AGENT_LOST`，经历 7 次 `release_unconfirmed` 后于 `13:34:53` 确认释放；但未生成 `recovery_claims` 自动续跑记录，`M2` 直接落入 `failed`（同工作流内并行的 `E1` 随即占用单机槽位开始抢卡），需人工 `wf patch M2 --retry` 才从 `seq=19` 续排。

### [x] 16. `SKILL.md` 发车前对齐清单未包含“是否记录运行过程中的问题到 `.md`（路径与记录口径）”
- **现场现象**：当前 `docs/SKILL.md` 的发车前对齐 5 项仅覆盖实验目标、预算/时长、算力/卡型、存储路径与容错策略，未提示 Agent 事前与用户商讨是否开启运行问题记录 `.md` 及记录格式（例如仅记问题现象、不写方案）。

### [x] 17. `colab new` 非 503 异常退出进入 `PENDING_VERIFY → CREATE_EXPIRED` 时，诊断日志与事件未记录 `stderr` 摘要
- **现场现象**：2026-12-22 `17:39:22`，`M3` 申 `G4`（`d5006911f96b3dfea68d8`）在 65.7 秒后以 `rc=1` 提前退出并转入 `PENDING_VERIFY`（6 分钟后 `CREATE_EXPIRED`）。`orch.jsonl` 仅记 `op="colab", rc=1, error_code="EXIT"`，`events` 仅记 `pending_verify {}`，均未保留脱敏后的 `stderr`/输出摘要，事后无法判断具体触发了何种错误（超时、502 或其他 CLI 报错）。

### [x] 18. `run submit` 阻塞等待期间，任务临近 `stop_by` 时既无临期预警输出/事件，也不会在 `allow_extension=true` 且预算无上限时自动续期
- **现场现象**：2026-12-22 `17:16` 与 `18:38`，在 `tc-omnipolar-mm-runs` 的 `phase0` Grant（`allow_extension=true`、`max_total=null`）下，Colab High-RAM CPU（`d2e56696e11786b7a6924`）上通过 `run submit` 阻塞执行的两个长计算任务 `rfd60130c99b0fab480b2`（Phase 0-B）与 `r471c97bda883916b1112`（Phase 0-A）在远端进程持续活跃、心跳正常的情况下，先后推进至距离 `stop_by` 仅剩 **3 分钟**（180s）与 **10.7 分钟**（643s）。期间 `run submit` 既未输出任何临近到期预警、也未写入临期事件，亦未自动续期；若非外部人工查询 `lease list` 后手动执行 `run extend`，两个无中间断点的任务均会直接撞 `stop_by` 被强制终止并释放机器。

### [x] 19. 本地网络/代理瞬断或 `rclone` 读状态阻塞超时（300s）后，直接将云端健康运行中的任务误判为 `AGENT_LOST` 并触发强杀，且 `auto_resume="progress"` 未生效
- **现场现象（CPU + GPU 双会话同发）**：2026-12-22 `22:08–22:15`，本地代理 `127.0.0.1:7890` 对 Google/Colab 发生断流与 `rclone` 300.015s 超时，同时导致：
  1. `tc-omnipolar-mm-runs` 中 Colab High-RAM CPU（`d848accefecb6fde7b733`）上正常运行 18 分钟的 `r80e4d780c5978c36acb9` 被误判 `AGENT_LOST` 并强杀；
  2. `repro-v3-full-v2-r1` 中 L4（`d3535dc0c1be62a1f4c1f`）上 GPU 100% 满载运行的 `M3`（`r56be3d36b5574386f2e3`，已落盘 `checkpoint seq=1`）被误判 `AGENT_LOST` 并尝试强杀，且未触发 `auto_resume`。

### [x] 20. 抢卡 `dispatch` 阶段遇瞬时网络/代理 I/O 异常（`SSLEOFError`）时直接落入 `BIND_FAILED` 并终止工作流，未在 `acquire_timeout_s` 窗口内继续重试
- **现场现象**：2026-12-22 `22:57:06–22:57:44`，`repro-v3-full-v2-r1` 中 `M3`（`re854dfdd666904cf3df7`，`acquire_timeout_s=43200`，`auto_resume="progress"`）在 `plan` 与 `admit` 成功后，`dispatch` 仅首次尝试遇本地代理 `SSLEOFError`（`orch.jsonl` 记 `op="dispatch", error_code="IO"`），随后节点直接以 `reason="BIND_FAILED"` 结束并导致 `wf watch` 退出为 `failed`，未继续在 `acquire_timeout_s` 窗口内重试或触发自动恢复。

## P3 · 三轮实盘新发现（2026-12-23，已完成 2026-12-25）

### [x] 21. `plan` 阶段未校验 `command` 中引用的 `../code/...` 相对路径与 `code_root` 实际落盘层级是否匹配
- **现场现象**：2026-12-23 `09:44`，在 `tc-omnipolar-v3-runs` 的 `v3_rain` Grant 下提交 `v3-gfs-6h-r1`（`rd2d13cb8e58fdc61f1f9`），配置 `"code_root": "store://v3_inputs/code/stage_gfs_6h"` 与 `"command": ["python3", "../code/run_v3_gfs_fetch.py"]`。本地 `plan` 校验 `ok: true` 通过；但云端实际将 `code_root` 保留最末层目录名落盘至 `sandbox/code/stage_gfs_6h/run_v3_gfs_fetch.py`，导致 Colab 开机并拉完 276 MB 环境包后执行阶段才报 `can't open file '.../sandbox/work/../code/run_v3_gfs_fetch.py': [Errno 2] No such file or directory`（`exit_code=2`）失败并释放节点。

### [x] 22. 达到 `auto_extend_max_s` 自动续期上限且任务临近 `stop_by` 仍未完成时，阻塞式 `run submit` 仅打印 stdout 预警，无法主动唤醒/通知上层 Agent 介入决策
- **现场现象**：在 `ml-orch-v2`（`e5e95a1`）中，阻塞运行的 `run submit` 在临近 `stop_by` 时仅向标准输出写入 `[ml-orch-v2] WARNING: run ... approaching stop_by (...)`；一旦任务耗尽 `auto_extend_max_s` 自动续期上限且仍在运行，CLI 进程仍持续阻塞不返回，后台挂起的上层 Agent 无法收到临期通知以判断是否手动 `run extend`，只能被动等到 `stop_by` 到点强停并释放设备后才被进程退出唤醒。

### [x] 23. `run fetch` 下载 Google Drive 大文件（~434 MB）时持续阻塞超过 10 分钟且无进度/超时退出
- **现场现象**：2026-12-24 `11:22–11:33`，在 `tc-omnipolar-v3-runs` 中执行 `ml-orch-v2 --root ... run fetch r04500d5f37bcb3d756e6 ref:8c266da4... obs_aeqd_2021.h5`（已配置 `HTTP_PROXY`/`HTTPS_PROXY=http://127.0.0.1:7890`，目标文件 433.7 MB，`targets.toml` 中 `transfer_timeout_s = 300.0`）。命令在目标目录创建 0 字节临时文件 `tmpc2o854yw` 后静默挂起超过 608 秒，未产生任何字节写入、进度日志或超时报错退出，直至被外部手动终止。

### [x] 24. Windows 系统代理开启时，`type="http"` 局域网存储（`172.27.87.34:18765`）在 `NO_PROXY=172.27.87.34` 或清空 `HTTP_PROXY` 下仍触发 `reconcile` `IO` 错误，导致已成功完成的 SSH 任务被误判为 `AGENT_LOST`
- **现场现象**：2026-12-24 `16:24–16:31`，在 `545server4` 启动内置 `ml_orch_v2.storage_server`（`172.27.87.34:18765`，HMAC 鉴权）并提交两次 SSH 冒烟任务（`s4-http-smoke-1` / `reae3733ae056d305591a` 与 `s4-http-smoke-2` / `ddbf5f5f60fea808e2fbd`）。远端节点均在 6.5 秒内执行成功并向存储写入 `out-smoke.txt` 与 `terminal.json`（`exit_code: 0`）；但 Windows 控制器在设置 `NO_PROXY=172.27.87.34,localhost,127.0.0.1` 或清空 `HTTP_PROXY`/`HTTPS_PROXY` 环境变量时，仍持续在 `orch.jsonl` 报 `op="reconcile", error_code="IO"`，直至 `stop_by` 到点释放槽位并将任务判定为 `task_result="lost", reason="AGENT_LOST"`。

### [x] 25. `run submit` 提交阶段遇本地代理瞬时 `SSL: UNEXPECTED_EOF_WHILE_READING` 时，被归类为 `INVALID_REQUEST`（`retryable: false`）
- **现场现象**：2026-12-24 `16:38`，在 `tc-omnipolar-v3-runs` 执行 `ml-orch-v2 --root ... --json run submit phase3_colab_v2 '@task_ms_wp_topo_aeqd_2000km.json' --key p3-wp-topo-push-1`。命令在 21 秒后返回 `ok: false, error.code: "INVALID_REQUEST", error.retryable: false, error.message: "[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol (_ssl.c:1010)"`。

### [x] 26. `SKILL.md` 对 `auto_extend_s` / `auto_extend_max_s` 自动续期功能的写法过于隐蔽，导致 Agent 启动长任务前未与用户确认并漏配该参数
- **现场现象**：2026-12-24 `20:22–22:16`，在 `tc-omnipolar-v3-runs` 的 `phase3_colab_v2` Grant 下连续提交 2 个预计耗时 ~2 小时的 Colab CPU 回填任务（`rfdb6f36ee196db563604`、`rd599a50cc6a27bdc8813`，`duration_s = 7200`）。由于 `SKILL.md` 仅在第 14 行括号内一笔带过 `auto_extend_s` + `auto_extend_max_s`、未将其列为发车前显式必确认项与标准长任务模板字段，Agent 启动前未与用户对齐是否开启自动续期、任务 JSON 亦未配置这两个字段；运行至 `22:16` 临近 `stop_by`（仅剩 533s / 578s）才在用户主动追问进度时被发现并手动 `run extend`。

### [x] 27. Colab 抢卡阶段 `compute_colab.py` 未覆盖 `colab-cli` 内置 4 次重试（`COLAB_CLI_ASSIGN_RETRIES=3`），叠加外层 300s 指数退避导致单轮多卡试探耗时长达 5–10 分钟
- **关联设计方案**：[COLAB_ACQUISITION_DESIGN_20261225.md](./COLAB_ACQUISITION_DESIGN_20261225.md)（双盲冷启动架构师汇总方案，对应 #27–#31）
- **现场现象**：2026-12-25 `15:23–15:35`，在 `phase3_colab_gpu`（`preferences: ["H100", "G4"]`）排队抢卡期间，实测单次 H100 试探切到 G4 耗时接近 10 分钟；核查源码（`compute_colab.py:297` 与 `colab_cli/client.py:447-476`）及本机 27 天 `colab.log`（5,400+ 次 503）发现，Colab 后端每次 GPU 503 挂起约 `30.5s`，而 `colab new` 默认在内部串行重试 4 次并额外休眠 `10+20+40=70s`（单卡耗时 ~196s），叠加 `acquisition.py:206-217` 封顶 `240–300s` 的外层退避，导致单卡有效在队占空比跌至 20–40%。

### [x] 28. `compute_colab.py` 拒卡正则仅匹配 `HTTP 503`，遇到 `412 / 400 / 502 / 504 / 429 / SSLEOFError` 时误入 `PendingVerify` 冻结 600s 并直接终止整个 Run
- **现场现象**：2026-12-25 源码核查（`compute_colab.py:308-344`、`master.py:1577-1591`、`db.py:162-169`）结合本机 27 天 `colab.log`（184 次 0.4s 瞬回 `HTTP 412`、28 次 `SSLEOFError` 及 `502/504`）证实，`refusal_re` 未覆盖 `412/400/502/504/429` 与代理断流，未命中时抛 `PendingVerify` 占住租约等待 `create_timeout(480s) + visibility_grace(120s) = 600s`，到期标 `CREATE_EXPIRED` 并经 SQLite 触发器直接将 `run_acquisitions.state` 置为 `ended`（且不触发 `auto_resume`）。

### [x] 29. 同 Google 账号下存在任意外部 Colab 会话（`[?] <endpoint>`）时，`compute_colab.py` 503 释放路径触发 `Unattributed Colab endpoint(s)` 直接判死排队 Run
- **现场现象**：2026-12-25 源码核查（`compute_colab.py:302, 483-514`、`master.py:2271-2278`）：`ensure()` 在 503 判定前写入 `slot/1/uncertain` 且未在干净拒配时清除，随后 `_release()` 调必败的 `colab stop` 并检查全局 `colab sessions` 中的未知 `[?] <endpoint>`；当同账号浏览器或其他终端存在已有 Colab 会话时，返 `ReleaseResult(False, warning="Unattributed Colab endpoint(s)")`，上层直接将排队 Run 置为 `ended`。

### [x] 30. `colab ssh --proxy-mode -s orch-<did>` 在远端会话被清理（prune）后存在静默自动新建默认 CPU 实例的副作用
- **现场现象**：2026-12-25 源码核查（`compute_colab.py:407` 与 `colab_cli/commands/ssh.py:631-634`）：`ColabAdapter.connection()` 通过 `ProxyCommand=colab ssh --proxy-mode -s orch-<did>` 连接远端；当该会话已被 `colab` 从本地 `sessions.json` 移除后，`colab_cli` 的 `_select_proxy_session` 会自动调用 `_auto_create_session(..., name=session)` 在后台新建一台默认 CPU 会话。

### [x] 31. `waiting_capacity` 期间 `diagnose` 直接短路返回空记录，且 `status` 不展示分卡型探测错误/冷却/账户并发信息；同时每次 503 试卡前都会在 Google Drive 创建空目录并触发多轮冗余 CLI 调用
- **现场现象**：2026-12-25 源码核查（`diagnostics.py:145-158`、`master.py:1425, 1721-1746`、`storage_gdrive.py:218-268`）：① `active_task_lease_id IS NULL` 时 `diagnose()` 直接返回 `records=[]`；② 每次 503 尝试前 `master.py` 已调用 `GDriveAdapter.bind()` 在 Drive 实际创建空写目录，失败后又串联调用 `colab sessions` / `stop` / `sessions` / `usage`；③ 上游进入 `keep_warm_until` 或释放槽位时未唤醒同 Grant 处于 `waiting_capacity` 退避睡眠期的下游任务。

## P4 · AutoDL 实盘新发现（2026-12-25～）

> 记录口径：仅记录 AutoDL 后端实际运行过程中遇到的异常问题与现场现象，不写猜测性修复方案。

### [x] 32. AutoDL `pro/create` 默认基础镜像 `base-image-l2t43iu6uk` 为 Python 3.8 + PyTorch 2.0.0+cu118，在 RTX PRO 6000（Blackwell）上不支持 `sm_120`；且 `pro/list` 返回的 `region_sign`（如 `bj-B1`）直接传入 `data_center_list` 会触发 `RequestParameterIsWrong`
- **现场现象**：2026-12-26 `05:55–05:58`，向 `/api/v1/dev/instance/pro/create` 申请 `pro6000-p`：
  1. 将 `pro/list` 中查到的 `region_sign: "bj-B1"` 传入 `data_center_list: ["bj-B1"]` 返回 `{"code": "RequestParameterIsWrong", "msg": "请求参数错误"}`；改传 `"beijingDC2"` 后成功创建至北京 B 区（`pro-79825a12bf7a`）。
  2. 使用 `compute_autodl.py` 内置默认镜像 `DEFAULT_IMAGE_UUID = "base-image-l2t43iu6uk"`（`cuda_v_from = 118`）创建出的两台 RTX PRO 6000 实例（`pro-7982f1cff02e`、`pro-79825a12bf7a`）预装均为 `Python 3.8.10` + `PyTorch 2.0.0+cu118`（`get_arch_list()` 最高仅到 `sm_90`，不含 Blackwell `sm_120`）。

### [x] 33. `compute_autodl.py` 私有镜像列表路径与 AutoDL 容器实例 Pro 官方文档不一致
- **现场现象**：2026-12-26 `08:26`，核对 AutoDL《容器实例 Pro API》官方文档，私有镜像列表接口路径为 `POST /api/v1/dev/instance/pro/image/private/list`，而 `compute_autodl.py:581` 请求的是 `/api/v1/dev/image/private/list`。

### [x] 34. AutoDL 容器实例 Pro 后端对官方文档能力调研与利用不充分（多项关键接口/枚举缺失或未对齐）
- **现场现象**：2026-12-25 至 2026-12-26 实盘使用 AutoDL 容器实例 Pro 期间集中暴露多处平台 API 对齐与利用缺口：
  1. 官方已提供 `POST /api/v1/dev/instance/pro/power_on`（`payload="gpu"` 支持将已关机/无卡模式实例自动拉起为有卡模式），但 `compute_autodl.py` 未接入该接口且不支持接管已有实例，导致用户手动预配或经 `release_mode="stop"` 关机留盘的实例无法交由 `ml-orch-v2` 托管拉起；
  2. 官方文档附录中给出的 `data_center_list` 区域代号（如 `beijingDC2`）与现代 CUDA 12.8 / PyTorch 2.8 基础镜像 UUID 未纳入工具配置或文档参考，默认仍停留在旧版 `cu118` 镜像（`#32`）；
  3. 私有镜像查询路径与官方 Pro 文档不一致（`#33`）；
  4. 同区多实例共享文件存储（`/autodl-fs/data`）等平台原生能力未在工具工作流与文档中体现。

## P5 · 后续架构演进 TODO

### [x] 35. SSH 连接方式优化（统一处理免费与付费算力逻辑）
- 免费常驻机按槽位清理。付费 SSH 要求计价单位和对应的 Grant 预算。控制器开机的目标必须配置关机命令，并独占物理主机。外部管理的付费主机需显式选择 `release_mode="cleanup"`，停费由外部管理方负责。
- SSH 和 AutoDL 共用反向隧道管理器，支持 IPv4、IPv6 回环端点和预签名 URL。隧道终止未确认时保留重试记录，继续执行授权范围内的关机或销毁。配置示例见 [SSH targets](references/targets-and-backends.md#ssh-targets)。

## P6 · 四轮实盘新发现（2026-12-31～）

> 记录口径：仅记录任务运行与监控过程中暴露的异常问题与现场现象，不写猜测性修复方案。

### [ ] 36. 训练任务启动后缺少定时窗口化资源利用率与进度心跳监测，导致低利用率瓶颈运行数小时才被人工发现
- **现场现象**：2026-12-31 `04:46–09:23`，在 `545server2`（RTX 3090）上持续运行 `tc-omnipolar-v4` 的 `P1-A` 训练任务（`PID=1181423`，4 组模型 × 10 epochs，`bf16`）超过 **4 小时 35 分钟**。期间：
  1. 进程存活、显存稳定占用 `6,144 MiB`、累计 CPU 时间持续增长（至 `14h50m`），单次 `nvidia-smi` 快照多次显示 `gpu_util = 0%`；
  2. 直到人工追问后执行 5 秒 `nvidia-smi dmon` 连续采样，才发现 GPU 计算利用率呈剧烈锯齿空等（`0% / 56% / 0% / 47% / 0%`，功耗 `128–139 W`），主线程单核 94% 满载并累计读盘 `734 GB`（`p1_runner.py` 的 `DataLoader` 默认 `num_workers=0` 单线程现读 HDF5 所致）；
  3. 同时训练日志 `train.log` 仅停留在启动时的一条 PyTorch `UserWarning`（592 字节），运行 4.5 小时期间未输出任何 epoch/step 进度或吞吐心跳，工具与上层 Agent 均未在启动初期识别到低效空等或无进度日志现象。


