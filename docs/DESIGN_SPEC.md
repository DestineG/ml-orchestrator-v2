# ml-orchestrator-v2 详细设计

## 注册与寻址

`[compute.NAME]` 和 `[storage.NAME]` 独立注册，保留旧配置入口。计算声明 protocols、network_zones、mounted_volumes、deadline_mode。存储声明 storage_id、protocols、reachable_from。store://NAME/path 相对实例根解析，本地路径与 gdrive://、HTTP(S) 地址可直接使用。规范化后比对授权根。GuardedStorage 拒绝只读根的任何写入或裁剪。

## 派发

1. `staging.py` 用 stat/seal 固定对象位置、服务 ID、大小和摘要。LocalFS 本地计算，HTTP 读取 HEAD，Drive 查询对象 ID 和散列。目录先校验授权，再批量列举并在同一事务中封存。根目录缺失、不可读或没有可读文件时拒绝派发。`plan`、`submit`、`wf plan/create/patch` 对照封存清单检查命令中的 `../code/<根目录名>/...`。工作流只在显式更新根时重新列举。
2. `planning.py` 过滤不兼容的设备并核算预算，空交集返回 NO_COMPATIBLE_ACCESS。按服务合并读取清单和可选的任务写目录。延迟绑定的只读预检调用 `compatible(caps)` 和 `GuardedStorage.writable()`，分配成功后才创建写目录。
3. BEGIN IMMEDIATE 提交预算、设备和任务意图。事务提交后由 bind 签发 AccessPlan，数据库不保存令牌和签名 URL。网络调用在事务外完成。节点通过匿名管道接收配置。短连接 send_control 按设备代次投递停止、延长或令牌刷新。Slurm 使用作业时限和共享控制目录。
4. 代理直接通过 posix、http 或 gdrive 驱动下载并验证输入。训练使用 code、inputs、resume、work、ckpt、out 六目录。断点队列只保留一个上传项和一个候选项，先提交对象再发布 latest.json。Drive 使用 16 MiB 可恢复分块。
5. status.json 为小于 8 KiB 的运行快照。terminal.json 包含退出码、OOM 计数、64 KiB 脱敏尾、输出及断点。reconcile 在同一写事务内复核 D/gen/T、释放意图与序号，导入对象引用。失联期间节点继续执行，重新连接后仅拉取小对象。按首次 OOM 计数的增量归因。DDL 与兼容迁移由 src/ml_orch_v2/db.py 维护。
6. release 先落库再停设备。旧代控制无效。SSH 只终止所属进程组并清理工作区，Colab 停止并核对命名会话，Slurm 按集群和作业 ID 取消。AutoDL 临时设备按设置销毁或关机，固定 UUID 的已有设备只关机。CLI 与 MCP 的 23 个工具共用控制面。

## 排队和运行时控制

- `run_acquisitions` 记录排队期限、轮次、已试候选与 `retry_not_before`。后端显式指定的最短等待优先于退避、分阶段解锁和同 Grant 槽位唤醒。`waiting_capacity`、`acquiring`、`pending_verify` 的状态快照含 `provider_capacity_state`，按授权的后端和硬件展示连续失败次数、最近子码、冷却截止时间及剩余秒数，隐藏账户标识。
- MCP 的 `run_extend(acquire_timeout_s=...)` 在读取请求时更新排队期限，`run_extend(seconds=...)` 在独立线程池查询余额并投递新期限。两者均可在 `wf_watch` 或等待中的 `run_submit` 完成前执行。`wf create` 与 `wf patch` 接受 `--reuse-policy`。热机绑定失败且未启动时，回滚设备代次与预留成本。失败任务解除设备关联，后继仍须通过重试额度与唯一后继检查。
- 控制端 Python 3.12+，独立的 `node_agent.py` 兼容 Python 3.8+。`diagnose RUN --op autodl` 从 `orch.jsonl` 读取 API 耗时和错误类型。普通数据库操作的锁等待上限为 10 秒，尽力写入的审计事件为 250 毫秒。`dropped_audit_events` 是当前数据库对象的累计丢弃数，`transfer.diagnostic_gaps` 记录节点诊断缺口。

## 存储对象与控制通道

每个任务只写 `<managed_output_prefix>/<task_lease_id>/`。读取项按存储实例分组，只有输出实例可获得写命名空间。每组包含 driver、storage_id、reads、namespace、expires_at。Drive 读取使用 file_id，写入使用 write_folder_id，节点只接收短效 access_token。HTTP 用 HEAD 获取长度及摘要或 ETag，下载时按需发 Range 和 If-Match。预签名表按方法及对象地址索引。自建服务提供 `GET ?list=1` 枚举，JSON 数组的条目含相对路径 path 和字节数 size。

- `ckpt-<seq>` 和 `out-<name>` 保存原始字节。校验和与对象大小写入相应的提交记录。断点按序号单调发布，入队前要求 `0 < seq < 2**63`。控制面只认已提交对象，独立计算路径并复核围栏。
- `status.json` 含 fence、phase、ts、memory、oom_kill_baseline、latest_ckpt、tail。首次启动后补发一次快照，再按 heartbeat_interval_s 周期写入。`terminal.json` 还含 `trainer_started`、`failure_phase`、`exit_code`、`log_gap`、`outputs`。未观察到训练进程退出时退出码为 `null`，下载或启动失败分别归为 `DOWNLOAD_FAILED` 和 `LAUNCH_FAILED`。旧版整数退出码回执仍可读取。
- `control.json` 在代次目录内原子替换，携带 fence、stop 和 stop_by 的完整期望值。成功投递后按任务 ID、设备 ID、代次和截止时间条件清除 `deadline_changed`。失败时保留标记以便重试。自动延期失败事件含原因码及剩余额度秒数。短效凭据经 send_control 单独刷新，Linux 用 Unix 域套接字，Windows 用命名管道。HTTP 授权覆盖更新后的回执宽限期。Drive 默认从到期前 10 分钟开始续签。OAuth 刷新材料仅在控制端使用。
- SSH 与 Colab 的启动载荷经短连接 stdin 和匿名管道传递。Slurm 要求可信 Linux 提交机和共享槽位目录。sbatch 通过匿名内存描述符接收导出字段，作业启动器取出并移除 ORCH_INIT，再经 stdin 启动代理。脚本和训练环境均不含令牌。调度器可以看到初始作业环境，部署时须检查其持久化与访问策略。

- 配置主密钥的 HTTP 服务使用 HMAC 校验任务的读取清单、写命名空间和有效期。GET 从同一文件描述符取得元数据和正文。CLI 与 MCP 的 `download_to` 对 HTTP 和 Drive 媒体读取共用单调时钟总期限，按已读字节更新停滞期限，限制每次套接字读取。校验 SHA-256 后才发布目标文件。小对象接口仍限制在 1 MiB 以内。Drive 远端对象不存在与本机缺少 `rclone` 分开处理。

### 预算准入计算法则（`planning.py`）

1. 按 Grant 和计价单位汇总已释放设备的已知实际费用。AutoDL 使用 CNY，Colab 使用 CU。
2. 对已释放且已结算或确认从未创建的设备，未结算上界为零。其余设备按创建至释放（仍在用时至今）的时长乘小时费率计费。仍在用或缺少后端句柄时，再与预留费用取较大值。
3. 新建设备按请求时长计入新增上界，热机复用仅计延长的时长。`max_total` 限制同一 Grant 同单位的实际费用、未结算上界和新增上界之和。
4. 设置 `min_balance` 后，从账户余额扣除同单位同账户跨 Grant 的未结算上界和本次新增上界，结果必须达到保底余额。余额未知时拒绝准入。

---
