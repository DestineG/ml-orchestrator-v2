# `ml-orch-v2` Colab 抢卡模块架构重设计方案（双盲冷启动架构师汇总）

- **日期**：2026-12-25
- **评审架构师**：Carbon High (`62e7e077`) & Neon XHigh (`12388f85`)（独立冷启动，同口径源码穿透 + 只读实测 + 本机 27 天 `colab.log` 实证）
- **关联问题**：`docs/BACKLOG.md` #27–#31

> **Wave 2 实现说明**　下文保留最初设计与实测记录。当前 `transport="auto"` 和 `"cli"` 都调用 CLI。`provider_capacity_state` 提供分卡型连续失败次数、最近子码与冷却时间。热机和槽位唤醒可以缩短软退避，但须遵守 `retry_not_before`。配置项和实际支持范围见[后端参考](references/targets-and-backends.md#colab-acquisition)。

---

## 1. 实证底牌（本机 27 天 104 万行 `colab.log` + 只读 CLI 实测）

- 本机代理下 CLI 延迟：`colab --help` ~0.75s、`colab sessions` ~1.62–1.64s、`colab usage` ~1.93–2.33s、`GET /tun/m/ccu-info` ~0.84s（原生返回 `currentBalance / consumptionRateHourly / assignmentsCount / eligibleGpus / eligibleTpus`）。
- 27 天真实 `POST /tun/m/assign` 统计（5,400+ 次 503、184 次 412、0 次 429、0 次 `DENYLISTED`）：
  - **H100**：0 成机 / ~2,336 次 503（503 耗时 p50=`30.4s`，真实命中率 **0.00%**）
  - **G4**：26 成机 / ~1,480 次 503 / 36 次 412（**>55% 即 15/26 成机在 `29.5–31.3s` 压哨返回 200**，真实命中率 **~1.7%**）
  - **A100**：26 成机 / ~820 次 503 / 7 次 412（`~26%` 在 `~30s` 压哨成机，真实命中率 **~3.0%**）
  - **L4**：85 成机 / ~293 次 503 / 123 次 412（真实命中率 **~22%**）
- **关键协议规律**：Colab GPU 分配是 **30 秒服务端长轮询**（非秒拒），因此客户端读超时**必须 `>= 45s`**；单账户严格 Single-Flight（每次最多 1 个 in-flight `POST`）下，30.5s 服务端耗时 + `4–10s` 客户端抖动天然限速在 `~1.5–1.7 POST/min`，零风控且可将有效在队占空比从 20–40% 拉到 **~80%+**。

---

## 2. 架构划界（严守 `ml-orch-v2` 防双开/防漏释放四大不变量）

- **共享上层（`master.py` / `acquisition.py` / `workflow.py` / `types.py`）**：
  - 消费结构化容量异常族（`CapacityBusy(subcode, scope, retry_after_s)` / `AccountConcurrencyBusy` / `HardwareIneligible` / `ProviderRateLimited` / `ProviderAuthError`）
  - 按 `adapter.probe_profile` 区分长轮询稳态短抖动（`4–10s`）与传统瞬回指数退避（`10→300s`）
  - SQLite 共享表 `provider_capacity_state` 实现按 `(provider, account, hardware)` 阶梯容量软冷却（3m → 10m 低频回探，全冷时挑最早到期探测）
  - 两阶段延迟存储绑定（Lazy Storage Bind：每轮只做 1 次只读 preflight，成机后再 `bind()` 建 Drive 写目录）
  - 事件驱动热机/槽位唤醒（`finish()` 进 `keep_warm` 和 `_confirm_release()` 释放时，同事务将同 Grant `waiting_capacity` 的 `next_attempt_at` 置为 `now`）
  - 全链路排队遥测（解除 `diagnostics.py` 排队短路，`status()` 展示分卡型尝试数/错误分布/占空比/账户状态/熔断器）

- **Colab 后端适配层（`adapters/compute_colab.py`）**：
  - `colab new` 注入 `COLAB_CLI_ASSIGN_RETRIES=0`、`COLAB_CLI_REQUEST_TIMEOUT=45`
  - 完整快败分类器（`503` 30s 满池 vs `<5s` 快拒 / `412` 并发或单卡前置 / `400` 无资格 / `502,504` / `429` / `401,403` / `SSLEOFError`）
  - 账户级 Single-Flight 文件锁 + Pre-create `[?]` 匿名端点基线差集缺席证明 + 清洁拒配清除 `uncertain` 并跳过必败 `colab stop` / 冗余 `sessions` & `usage`
  - `ccu-info` 15–30s TTL 缓存（前置过滤 `eligibleGpus` 与 `assignmentsCount`）
  - `ProxyCommand` 守卫彻底封死 `colab ssh --proxy-mode` 在会话 prune 后静默偷开默认 CPU 实例
  - 账户级防风控熔断器（`429` / 连续 3 次 `<5s` 快 503 / 连续 2 次建机后 `404/401` 秒断 → `OPEN` 冷却 15–30min）与实际 GPU 型号核验

---

## 3. 分阶段 MVP 落地清单（按 ROI 排序）

1. **P0-1（~50 行）**：`COLAB_CLI_ASSIGN_RETRIES=0` + `REQUEST_TIMEOUT=45s` + 长轮询稳态 `4–10s` 抖动（单卡 196s → 32s，在队占空比 20–40% → ~80%）。
2. **P0-2（~120 行）**：补全 `412/400/502/504/429/Auth/SSLEOF` 快败分类器 + `PendingVerify` 建机未观测超时解耦（600s → 90–120s，验空回退 `waiting_capacity`，晚到 `gen=1` 实例接管）。
3. **P0-3（~120 行）**：账户文件锁 + `[?]` 基线差集证明 + 清洁 503 快径免 `stop` + 封死 `colab ssh --proxy-mode` 偷开 CPU 漏洞 + `ccu-info` 20s 缓存。
4. **P1-1（~170 行）**：`provider_capacity_state` 阶梯容量软冷却 + 事件驱动热机/槽位瞬时唤醒（~20 行）。
5. **P1-2（~250 行）**：延迟存储绑定（Lazy Bind）+ 打通 `diagnose/status` 排队遥测 + 账户级防风控熔断器 + 整点/半点潮汐微加速。
6. **P2（可选，~250 行）**：进程内直连 `colab_cli.client.Client`（确定性 `nbh` 幂等证明 + 零 CLI 冷启动 + 预留 `v1beta/runtimes` Public API 接口）。
