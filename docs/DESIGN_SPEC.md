# ml-orchestrator-v2 详细设计

## 注册与寻址

`[compute.NAME]` 和 `[storage.NAME]` 独立注册，保留旧配置入口。计算声明 protocols、network_zones、mounted_volumes、deadline_mode。存储声明 storage_id、protocols、reachable_from。store://NAME/path 相对实例根解析，本地路径与 gdrive://、HTTP(S) 地址可直接使用。规范化后比对授权根。GuardedStorage 拒绝只读根的任何写入或裁剪。

## 派发

1. 用 stat/seal 固定对象位置、服务 ID、大小和摘要。LocalFS 本地计算，HTTP 读取 HEAD，Drive 查询对象 ID 和散列。数据库 artifacts.meta_json 保存额外元数据。禁止为定钉下载远端大文件。
2. 过滤不兼容的设备，空交集返回 NO_COMPATIBLE_ACCESS。按服务合并读取清单和可选的任务写目录。
3. BEGIN IMMEDIATE 提交预算、设备和任务意图。事务提交后由 bind 签发 AccessPlan，数据库不保存令牌和签名 URL。网络调用在事务外完成。节点通过匿名管道接收配置。短连接 send_control 按设备代次投递停止、延长或令牌刷新。Slurm 使用作业时限和共享控制目录。
4. 代理直接通过 posix、http 或 gdrive 驱动下载并验证输入。训练使用 code、inputs、resume、work、ckpt、out 六目录。断点队列只保留一个上传项和一个候选项，先提交对象再发布 latest.json。Drive 使用 16 MiB 可恢复分块。
5. status.json 为小于 8 KiB 的运行快照。terminal.json 包含退出码、OOM 计数、64 KiB 脱敏尾、输出及断点。reconcile 在同一写事务内复核 D/gen/T、释放意图与序号，导入对象引用。失联期间节点继续执行，重新连接后仅拉取小对象。按首次 OOM 计数的增量归因。DDL 与兼容迁移由 src/ml_orch_v2/db.py 维护。
6. release 先落库再停设备。旧代控制无效。SSH 只终止所属进程组并清理工作区，Colab 停止并核对命名会话，Slurm 按集群和作业 ID 取消。CLI 与 MCP 的 22 个工具共用控制面。

## 存储对象与控制通道

每个任务只写 `<managed_output_prefix>/<task_lease_id>/`。读取项按存储实例分组，只有输出实例可获得写命名空间。每组包含 driver、storage_id、reads、namespace、expires_at。Drive 读取使用 file_id，写入使用 write_folder_id，节点只接收短效 access_token。HTTP 用 HEAD 获取长度及摘要或 ETag，下载时按需发 Range 和 If-Match。预签名表按方法及对象地址索引。自建服务提供 `GET ?list=1` 枚举，JSON 数组的条目含相对路径 path 和字节数 size。

- `ckpt-<seq>` 和 `out-<name>` 保存原始字节。校验和与对象大小写入相应的提交记录。每个目录只有一个代理写入，断点按序号单调发布。控制面只认已提交对象，独立计算路径并复核围栏。
- `status.json` 含 fence、phase、ts、memory、oom_kill_baseline、latest_ckpt、tail。首次启动后补发一次快照，再按 heartbeat_interval_s 周期写入。`terminal.json` 还含 exit_code、log_gap、outputs。仅当 remote_ts 推进时，控制面才用本机时间更新心跳。
- `control.json` 在代次目录内原子替换，携带 fence、stop 和 stop_by 的完整期望值。发生延长或协作停止时，对账会重复投递。短效凭据刷新走同一 send_control 接口，避免把令牌写入 JSON 文件。Linux 用 Unix 域套接字，Windows 用命名管道。Drive 按存储实例记录实际过期时间，reconcile 从到期前 10 分钟开始续签。有效期未延长时下一轮重试。OAuth 刷新材料仅在控制端使用。
- SSH 与 Colab 的启动载荷经短连接 stdin 和匿名管道传递。Slurm 要求可信 Linux 提交机和共享槽位目录。sbatch 通过匿名内存描述符接收导出字段，作业启动器取出并移除 ORCH_INIT，再经 stdin 启动代理。脚本和训练环境均不含令牌。调度器可以看到初始作业环境，部署时须检查其持久化与访问策略。

- 配置主密钥的 HTTP 服务使用 HMAC 校验任务的读取清单、写命名空间和有效期。CLI 与 MCP 通过 download_to 分块下载并校验 SHA-256，校验成功后才发布目标文件。小对象接口仍限制在 1 MiB 以内。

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
