# ml-orchestrator-v2 架构

算力设备服务（Compute）与存储服务（Storage）正交、独立、平级注册。LocalMaster 只负责控制面，维护 SQLite WAL、预算、租约和工作流。训练数据、断点和产物在节点与存储间直接传输。服务之间没有固定搭配。

```text
CLI / MCP → LocalMaster → Compute.ensure / inspect / send_control / release
                 ↓                         ↓
         Storage.stat / bind         Detached node_agent → trainer
                 ↓                         ↕
         storage.local / HTTP(S) / Google Drive
```

每个输入和输出命名空间独立计算 Storage offers ∩ Compute capabilities ∩ Grant → AccessPlan。协议、可达网络域或挂载卷不匹配时返回 `NO_COMPATIBLE_ACCESS`。例如节点直接从 Drive 读取数据并向自建 HTTP 存储提交结果。用户可以在本机或远端运行独立的存储服务器。节点必须能直接访问服务器。

## 一、控制面与适配器

控制端使用 Python 3.12+。CLI、MCP 和工作流共用 `master.py` 中的 `LocalMaster`。它负责初始化、授权、输入封存与访问、状态查询、等待、日志和产物下载。`staging.py` 解析输入、生成封存记录并检查暂存路径。单文件 `node_agent.py` 仅依赖 Python 3.8+ 标准库。

三个混入类通过同一个 `LocalMaster` 实例协作，共享数据库、时钟和适配器注册表。`_master_context.py` 声明跨模块调用所需的类型，三个模块都不反向导入 `master.py`。

| 模块 | 职责与事务边界 |
|---|---|
| `scheduler.py` | 计划、提交、派发、续跑、延期和热机交接。调用 `planning.py` 核算预算。`_reserve_candidate` 在同一写事务内复核钱包版本、预留设备、绑定任务并更新申请记录。存储绑定在提交后进行，失败由 `_handle_bind_failure` 恢复热机或发起释放。 |
| `reconciler.py` | 激活、凭据刷新、终态判定和轮询。每轮从 `master.sync` 取得存储同步函数。`_inventory` 在调用提供商前读取已提交的最大 `release_rev`，再将该值作为 `observed_rev` 传给 `acquisition.freeze_late`，防止用旧观测推翻更晚的释放确认。 |
| `teardown.py` | 撤销授权、停止任务、释放设备、处理镜像保存和检查设备健康。先提交释放意图，再调用后端，取得清场证明后才确认释放。截止时间维护为释放和续签各保留一个独立的四线程池。退出时限时等待，未确认的释放由后续控制器继续处理。相同目标的同一项探测超时后，原调用返回前不重复启动。 |

数据库写事务由 `Database.transaction()` 执行 `BEGIN IMMEDIATE`，钱包报价通过 `WalletQuotes.transaction()` 复用同一写锁。`plan`、`status` 和 `evaluate_auto_resume` 分别用显式读事务取得一致快照。提供商和存储网络调用都在写事务外进行。

`adapters/compute_autodl.py` 中的 `AutoDLAdapter` 管理租约归属、实例启动、巡检与回收，并组合三个组件。

- `autodl_client.py` 的 `AutoDLClient` 负责 OpenAPI 鉴权、错误分类、余额快照、分页清单和实例操作。
- `autodl_images.py` 解析镜像配置并核对热机端点。`AutoDLImageManager` 负责同名镜像互斥、保存和中断恢复，每次按注册表设置的 `image_lock_root` 定位锁目录。
- `_transport.py` 为 SSH、AutoDL 和 Colab 构造 SSH 参数，提供远端 Python 探测和租约清理。SSH 与 AutoDL 使用其中的 `ReverseTunnelManager` 管理反向隧道。

SSH、AutoDL 和 Colab 通过短连接启动独立会话，Slurm 提交批作业。本机代理也可在 CLI 退出后独立完成任务。`--no-wait` 在首轮派发后返回。控制连接中断不证明设备死亡，重连后按持久化状态对账。定期运行 `reconcile`，尤其是付费设备回收和短效凭据刷新。节点截止时间限制训练进程，云服务停费取决于提供商确认。

前台对账按存储超时等待凭据续签。每轮所有设备共享 20 秒的等待上限。超时后记录 `refresh_pending` 事件，CLI 的 `reconcile` 和 `run status` 在续签仍未完成时返回 `renewal_pending=true`。短命令退出可能中断后台工作，应再次对账确认续签。

## 二、核心领域模型（5 个一等概念）

| 概念 | 最小职责与核心不变量 |
|---|---|
| **1. `Grant`（预算与权限）** | 用户授权可用的算力、输入和输出范围、按计价单位（CU/CNY/USD/GPU-h）设定的总预算与最低余额、并发和重试上限。授权覆盖本次分配资源的回收。在限额内可用 `run extend` 延长任务。 |
| **2. `Device Lease (D)`（设备租约）** | 绑定设备标识、后端句柄、归属、费用上界、`create_by`（最迟创建）与 `stop_by`（停止训练和发起释放的期限）。`device_released` 表示完成该租约约定的清场。外部管理的 SSH 主机仍可能持续计费。算力费按 `D` 只计一次，设备租约不授予数据权限。 |
| **3. `Task Lease (T)`（任务租约）** | 管**进程和数据**，用完即吊销：将单次执行尝试绑定到 **`(D, 代次)`**，含命令、代码 `Ref`、只读输入 `Ref[]`、可选解耦断点 `resume_from: Ref`、有序硬件偏好（如 `["H100","A100","L4"]`）、本次最小只读/隔离写存储权限与退出小回执。**断点与代码哈希解耦**，改代码可直接从任意已有断点新建关联任务续跑。 |
| **4. `Artifact Ref`（不可变对象引用）** | 统一表达已封存版本（位置、大小、摘要、类型：`code / dataset / env / checkpoint / receipt / output`）。半包不可见、迟到旧序号不可覆盖新断点；每个任务维护 `O(1)` 原子指针 `latest.json`（滚动保留最近 K 个有效版本及被引用版本）。 |
| **5. `Workflow`（极轻 DAG 胶水）** | 仅存任务模板与依赖边；派发节点时才将上游产物解析为具体 `Ref`。所有未派发节点随时可 `wf patch` 换卡、改参、改代码或改依赖，单步失败只重做该步。 |

---

## 三、双租约协作与算力映射

### 1. 三条协作铁律（释放优先、代次隔离）
1. **停设备永远优先（单向支配）**：`release(D)` 先在 SQLite 落盘不可逆释放意图、禁止再绑定，直接走设备管理停机/撤单——**不等任务确认、不等存储回执、不等费用结算**。迟到创建回包到达时也立即回收。控制器排除待生效的创建请求并确认后端满足对应的释放条件后，才置 `device_released=true`。
2. **`(D, 代次)` 围栏防热机误杀**：同一 `D` 同时只跑一个 `T`；默认用完即放。当同一 `Grant` 内配置了 `reusable=true` 的后端（本机、SSH、Colab 及可选 Slurm）显式开启热机交接（受 `Grant.max_handoff_s` 与 `allow_reuse` 约束）且前序任务进程已退、控制面已封存旧任务、工作区已清理且设备通过独立健康检查时，Master 在同一事务内递增代次（`gen: 1 → 2`）再绑定新任务 `T_B`（支持同机 `D/_cache/` 只读硬链接输入缓存）。任务失败不自动淘汰设备。检查期间任务保持 `finalizing`，事务外探测并在提交前再次校验租约与授权。仅失败后做深度 CUDA 检查，失联直接释放。远端交接在同代启动锁下核验围栏，只有确认未启动且写入中止标记后才能在重试额度内重新排队。`T_A` 的迟到 `stop` 无法操纵新槽位。旧写入仅涉及旧命名空间，控制面拒绝采纳过期证据。
3. **默认 `D + 首个 T` 一起提交**：首版将 `D` 和首个 `T` 的规格一步提交，天然适配 Slurm 单次批作业（无需先租空机再派任务）。

### 2. 各类算力的释放范围

| 算力类型 | 设备租约 `D` | 任务租约 `T` 与复用 | 释放 `D` 的动作 |
|---|---|---|---|
| **Colab 自建会话** | 一个受管会话 | 一次沙箱执行，支持配置热机复用（默认用完即放） | 终止本次会话 |
| **免费 SSH / 本机** | `free_attached`，常驻主机上的槽位 | 一个隔离进程组，可重新派发 | 清理租约进程和文件，归还槽位，主机保持运行 |
| **控制器关机的 SSH** | `paid_attached`，独占物理主机 | 开机后检查 SSH 与 Python，再绑定存储 | 尝试远端清理并执行 `stop_command`，配置了状态命令时还要确认关机 |
| **外部管理的付费 SSH** | `paid_attached`，显式配置 `release_mode="cleanup"` | 按付费截止时间结束训练 | 只归还槽位。主机停机和账单核对由外部管理方负责 |
| **AutoDL Pro 租卡云** | 临时创建的实例或按 UUID 指定的已有实例 | 同一镜像可串行复用 | 临时实例按配置销毁或关机，指定实例只关机 |
| **Slurm / HPC 批作业** | 单个 Job ID 对应的排队与分配 | 默认一步提交。显式启用复用时，同一分配可通过 `srun --overlap` 串行交接 | `scancel` 撤单，调度器收回资源 |

**SSH** 默认按计价单位推断生命周期。免费目标使用 `billing_unit="NONE"` 和零费率。正费率、付费模式或任何电源控制都要求配置非 `NONE` 的计价单位和对应的 Grant 预算。配置 `power_on_command` 时必须同时提供 `stop_command`，且禁止降级为仅清理。注册表按规范化主机名和端口校验独占性。为同一物理机的所有别名设置相同的 `physical_host_id`。任一目标控制电源时，同机禁止注册其他目标。

**关机确认与磁盘残留**。控制器管理关机的 SSH 主机和按 UUID 固定的 AutoDL 实例均尽力清理远端沙箱与输入缓存。即使 SSH 清理失败，也会继续关机以停止算力计费。确认关机且本地隧道等释放条件均已满足后，`device_released=true` 仍可伴随 `release_unconfirmed` 清理告警。请按设备租约号核对告警内容。保留的磁盘上可能仍有代码、输入或输出，转交机器前应检查并清理残留。关机或本地隧道终止尚未确认时，租约仍待释放，应继续执行 `reconcile`。

付费设备到达 `stop_by` 即发起释放。免费常驻机可留出回执上传时间。共享钱包使用相同的计价单位和 `billing_account_id`。控制器核对所有已配置的同钱包动态余额来源，即使其硬件或存储条件不符合任务要求。结算版本变化后重新获取动态余额。静态 `account_balance` 视为该账本的期初余额，校验 `min_balance` 时扣除跨 Grant 已结算费用和未结清预留。热机交接保留前代承诺的余额来源及较低的期初余额上限。所需来源缺失时拒绝交接。

**Colab** 使用 CLI，`transport="auto"` 等同于 `"cli"`。同一计费账户的目标应设置相同的 `billing_account_id`，让共享注册目录的控制器串行申请会话。每次使用 SSH 代理前都重新查询会话，查询失败或查不到目标时停止连接。

**AutoDL Pro** 的 `data_center_list` 使用数据中心编号数组，例如 `["beijingDC2"]`。列表接口中的区域标记 `bj-B1` 不能直接用于创建。Pro6000 和 5090-32G 需要支持 CUDA 12.8 及以上的私有或自定义镜像，且 `cuda_v_from` 至少为 `128`。可在目标下定义 `image_profiles.<名称>`，填写真实的 `image_uuid`、`cuda_v_from`、`python` 和最低版本 `min_cuda`。任务的 `image_uuid` 可填写配置名或实际 UUID，任务的 `cuda_v_from` 优先于配置值。

AutoDL 固定按 CNY 计费。指定 `pinned_instance_uuid` 时，请按现有实例的实际硬件配置 `shapes`。控制器通过目标目录下的 `owner` 互斥占用实例，对已关机实例调用 `power_on`，指定 `payload="gpu"`。已运行的无卡实例按容量不足处理。释放时先尝试清理远端进程和沙箱，按 UUID 确认关机后才归还占用权。此模式禁止 `release_mode="release"`。同一配置内的临时目标自动排除所有指定实例，另可用 `ignore_instance_uuids` 排除其他实例。区域编号、私有镜像和同区共享目录 `/autodl-fs/data` 见[后端配置](references/targets-and-backends.md)。

任务成功且配置了 `save_image_name` 时，保存镜像和释放设备的意图在同一事务中提交。保存期间其他控制器可以关机，只有记录了保存成功或失败后才能销毁实例。控制器中断后，后继控制器根据本地记录继续查询已提交的保存请求，避免重复提交。

---

### 3. 排队、缓存与自动恢复

- 正常启动按 `create_by + visibility_grace_s` 判定超时。进入 `pending_verify` 后才从 `pending_verify_since` 起算额外的核验时限。首次建机超时后，只有确认从未创建且申请窗口仍有效，才将 Run 送回 `waiting_capacity`。
- 排队延期仅在 SQLite 事务内修改 `acquire_by`，以 Run 和请求键去重，受 Grant 到期时间和任务时长约束。建机和轮末退避都读取最新期限。
- `provider_capacity_state` 按后端、账户和硬件累计失败，软冷却影响候选顺序。显式重试下限保存在 `run_acquisitions.retry_not_before`。解锁备选卡型和同 Grant 释放槽位都不能提前越过该时刻。`status` 在排队、申请和待核验期间展示脱敏的分卡型状态。
- `run_extend` 的排队延期和运行时延期均可越过阻塞的 MCP 等待。控制消息投递成功后，仅当任务、设备代次、`stop_by` 仍匹配才清除延期标记。HTTP 写权限按自身过期时间续签。自动延期异常会产生 `auto_extend_failed` 事件。
- 只读输入在设备内按 SHA-256 复用。清理沙箱后原子封存 `D/_cache/meta.json`。快路径核对普通文件、只读位、设备、inode、大小、修改时间及 POSIX ctime。MD5 来源还要匹配已封存的 MD5。仅有 ETag 时，还须核对封存的来源标识与大小。清理前核对文件变更时间，清理后仅封存只读且没有其他硬链接的文件。索引缺失或失配时并行复核内容，损坏时重新下载。可用 `verify` 强制校验。
- `auto_resume` 默认关闭。启用后，由 Master 在等待、显式派发或 Workflow 推进时决定是否续跑。手动和自动续跑按失败任务租约共同领取唯一后继。自动子 Run 用 `auto-resume:{parent}` 去重，先在一个事务内绑定父子关系和仍指向原尝试的工作流节点，再调用算力后端。查询不会创建新设备。
- 停止与迟到建机清场沿 `auto_resumed_to` 链取消后继，按设备、代次与任务围栏隔离无关任务。前代设备仍在清场时禁止建替代机。失败后的热机复用沿用原复用策略，只使用原租约剩余时间。续跑仍受授权、余额和整棵实验树的重试配额限制。硬件故障按同一 Grant 的实验树、后端及型号累计，只对授权后的候选降权，成功后清零。

## 四、信任边界

SSH 与 AutoDL 共用 `adapters/_transport.py` 的 `ReverseTunnelManager`。它为存储地址和预签名 URL 中显式指定端口的 IPv4、IPv6 回环端点建立独立隧道，记录转发端点时丢弃签名参数。

每个设备租约最多同时运行一个隧道进程操作。启动前先写入 `tunnel_pending.json`，取得进程句柄后记录 PID，绑定成功且核实进程创建时间后才发布 `tunnel.json`。控制器限时等待启动线程，超时后仍可执行已授权的关机或销毁。线程负责回收迟到的进程句柄。重启后的控制器仅凭 PID 不能向进程发信号，必须核对创建时间。清理未确认时保留相应标记和租约，供后续对账重试。

每次尝试拥有独立命名空间。Master 仅接收当前 D、gen、T 全部匹配且没有被撤销的状态。过期或迟到的旧任务不能覆盖后续代次。节点进程只在内存中接收 AccessPlan，训练子进程仅继承白名单环境。普通文件权限与用户级沙箱不提供同 UID 恶意代码隔离。只在可信节点执行可信训练程序，按最小权限配置存储账户。Drive 短效 OAuth 令牌的实际权限由账户授权决定。
