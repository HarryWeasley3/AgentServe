# P3.6 真实多轮 Agent 动态负载与固定分片对照

## 1. 问题与冻结边界

P3.4/P3.5 在并发 2、固定输入输出长度和独立 Episode 下，未观察到 ARR 超过固定 RR 512。P3.6 要回答的是：完整会话的持续负载中，最佳固定分片是否随状态变化；不变的 P3.5 ARR 能否利用这种变化；不能时限制在哪里。

本轮**不修改 ARR**。`scripts/p3_4_scheduler.py` 的模型键、EWMA/陈旧度、探索、候选和 deadline 规则均保持 P3.5 D；Decode 优先交付关闭。只新增 Trace 适配、会话回放、观测分析和独立实验分组。`scripts/p3_3060.py` 的 `trace_runner` 是原 Episode 驱动中的独立入口，默认 Episode 路径仍按原逻辑运行。

主对照：

| 组 | 策略 | 固定/服务器 Prefill 上限 |
| --- | --- | ---: |
| R128 | 原有 Round Robin | 128 |
| R256 | 原有 Round Robin | 256 |
| R512 | 原有 Round Robin，严格输出参考 | 512 |
| R1024 | 原有 Round Robin | 1024 |
| ARR | P3.5 D，原始 Overlap | 2048；候选仍为 64～2048 |

所有组使用 Qwen3-0.6B BF16、P1 `skip_output`、Radix Cache、FlashInfer、50 ms 间隔 SLO、关闭 CUDA Graph、原 Overlap。固定 RR 没有 Decode 优先，ARR 没有调参或候选缩减。每次运行先进行同样的 JIT warmup；服务与缓存覆盖完整持续回放，不在轮次之间清空。

## 2. 数据来源、授权与边界

来源为 Harvard MadSys [FreeInference Agentic Trace](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace)，CC BY 4.0；官方 [schema 与说明](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/raw/f65ece8f88f53e3d4e86766b565b8bc3f79344b1/README.md)于 2026-12-21 访问。本地缓存为第一周，release revision 固定 `f65ece8f88f53e3d4e86766b565b8bc3f79344b1`，manifest SHA256 为 `ee47aab41342750b6dd66388ee43891e4e0b28cdd203435b54ec9742528c5153`。还核对了官方读取器在 commit `58e7fc5934b446b33b8eb9c5c28977eace4dc154` 的 `release/trace_lines.py`：每行是完整顶层 session，子 Agent 嵌套在 tool call 下；日文件按顶层会话首次开始日归档。

源周共 106 个顶层 session、10,548 个顶层请求。全周构建校验每个日文件的**解压后 JSONL** 行数及 SHA256，不只信任压缩文件存在。原计划错误地展开了子 Agent；本轮将它们整体排除，因为研究范围是单 Agent 多轮，不研究父子 Agent 协作。存在零输出请求或超过单请求容量边界的会话也整体排除，逐类记录，不将部分轮次拼接成假会话。

没有真实消息文本，只有 `o200k_base` 的匿名化 16 Token chained Block ID。工具参数不执行、不导出，工具结果文本也不能从 Block ID 恢复。输入 Token 序列只是保留前缀共享关系的确定性重建；生成文本由 Qwen3 在这些输入上真实产生，与原模型响应不同，不用于执行真实工具。

## 3. 会话回放语义

每个 session 有一个 worker；请求严格串行：

```text
session nominal admission
  → request i: client c0 → response end
  → wait(replay_wait_ms), 不占推理请求槽
  → request i+1: client c0 → response end
```

`dependency_wait_ms = next.start_ms - previous.end_ms` 是源网关上两次调用之间的总间隔，包含工具、用户和调度器外的等待；官方多个并行 tool call 的 latency 不代表它们可串行相加。本设计使用可观察的总间隔，保留 `step_trigger` 和 mutation，不把全部间隔都声称是工具 CPU 时间。

不同 session 使用有界并发，默认最多 4 个 admitted session。满员时主线程等待已完成 session，再提交新 session；不会把一个长 session 的工具等待算作 GPU 请求占用。`client_admission_ms` 独立于 `server_arrival_lag_ms`，不能把客户端等待记为引擎排队。

原始日文件只是归档边界，不是可独立打散的 Episode。`at_ms` 是完整 session 的首请求到达时间；后续请求由实际响应完成加缩放后等待决定。`nominal_at_ms` 只用于披露相对源节奏，不能覆盖依赖等待。计划保留源 session 标识的匿名化哈希、请求 index、session id 和 step，不导出消息内容。

## 4. 缩放规则与负载筛选

原 16 Token Block 每 `stride` 个取一个链尾 ID，以 8 个安全普通 Qwen Token 对 Block ID 作可逆等价编码。默认 `stride=2` 时重建输入长度为 `8×ceil(B/2)`；输出为 `ceil(source_output/4)`。因此偶数块输入和可整除输出都是 1/4；奇数块/短输出有取整偏差，逐请求 ratio 写入计划。代码强制 `output_divisor=2×stride`，不再出现旧草稿约 80:1 输入压缩、输出仅 4:1 的不对称比例。

`source_block_count` 与 `source_block_token_upper_bound` 是 Block 结构长度/上界，不冒充 provider 的精确 prompt token 数。`replay_prefix_to_previous`、`replay_increment` 是重建序列上的量，源 Block 公共长度另存；实测命中只从 scheduler `match` 事件读取，并受 Radix Cache 淘汰影响。

当前候选均使用 8,192 最大序列、24,576 个 page-size-1 KV 页、4 个并发请求；每个请求输入+输出必须能单独容纳。`time_scale=1/60` 用于 session 到达，`wait_scale=1/500`、`wait_cap_s=2` 用于依赖等待，**这是明确的压力变体，不是原始生产时序**。Pilot 之后可以基于稳定性和覆盖降低/提高压力，但不能根据哪个策略胜出来选择窗口。

| 候选 | 完整 session / 请求 | 输入 p50 / p95 | 输出 p50 / p95 | 后继新增 p50 / p95 | 新增量 >128 / >512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2026-05-22，4:1 | 5 / 46 | 4472 / 5656 | 12 / 50 | 64 / 920 | 16 / 10 |
| 2026-05-22，8:1 | 6 / 54 | 2352 / 3584 | 7 / 59 | 40 / 1328 | 17 / 11 |
| 2026-05-21，4:1 | 1 / 10 | 7160 / 7784 | 19 / 75 | 208 / 1384 | 8 / 3 |
| 2026-05-23，4:1 | 2 / 68 | 5800 / 7696 | 19 / 96 | 56 / 528 | 12 / 6 |
| 2026-05-21，8:1 | 6 / 134 | 4496 / 6784 | 12 / 124 | 56 / 1032 | 47 / 23 |

这些是 CPU 读取真实 Trace 后生成的结构统计，不是 GPU 性能。4:1 对 5 月 21 日仅保留一个 session，不能作为多会话结论；候选 Pilot 首选 5 月 21 日 8:1 与 5 月 22 日 8:1 的压力变体，优先覆盖更多会话，同时把会话选择偏差列为边界。是否进入正式实验由 Pilot 的并发/排队/有效竞争覆盖决定，而非 ARR 胜负。

## 5. 观测与统计口径

主指标使用 scheduler 真实 token 事件计算相邻间隔，不把客户端聚合 SSE 内容块当作 token。客户端 TTFT、首个非空内容、服务端 TTFT 与内容间隔另列。沿用 P3.5 的“相邻内容/Token 间隔”约束范围：只有一个 token 或没有相邻间隔的请求标为 non-eligible，不自动通过；其 TTFT 仍必须记录。`request_pass_rate`、`request_goodput` 和 token goodput 都只用 eligible 请求。

`replay_wall_s` 是持续回放开始到全部完成的墙钟，包含依赖等待；`service_busy_s` 是客户端请求区间的并集。两者分别保留，不与 P3.5 的单目标 E2E goodput 分母直接比较。失败、超时、OOM、缺失输出、坏日志及未释放 GPU 都进入失败清单，不删除差 Repeat。

逐 UID 校验：输入 key 与长度、首次 `match.matched`、所有 Prefill 的实际 `extend_len` 总和等于输入−命中；后续 `cached_len` 必须等于前一片 `cached_len+extend_len`；scheduler Token 数等于计划输出；原始 Overlap 的客户端 `steps_delta∈{0,-1}` 只表示已知末尾 ACK 边界，不能替代 scheduler 严格 Token 数。

逐 batch 校验 schedule↔GPU event 的序号、请求 UID 顺序、阶段、batch size，GPU query 必须完整 ready 且时长有限非负。CPU Forward 与 GPU Event 分开报告，不能相加。KV 检查 `total=protected+evictable`、`total+free=capacity`，结束要求无 protected 页，但允许正常 LRU 留下 `evictable=total`，不能误把持续缓存当成泄漏。

RR 轮转检查依据 `prefer_decode_before`、实际 Decode runnable 和实际 phase；连续 Prefill 在没有 Decode 可运行时合法。ARR 还要求实际竞争决策、cycle/pending 更新、普通候选满足其自身预测期限；饥饿保护和合规探索单列。

输出对照以**同 Repeat R512** 为固定参考，所有策略必须具有相同 request-index 集合，同时比较 scheduler token 序列与客户端文本哈希。任一差异保留为失败，不将其解释成收益。P3.4 的长请求单 Token 差异及 P3.5 的未复现仍是历史边界，本轮重建 Token/更长多轮输入下是否发生，另由真实 GPU 判断。

## 6. 动态性与收益空间

先报告实际策略快照中的：Decode batch 分布、Decode context、Prefill cached/新增量、ARR 选择/拒绝/探索/饥饿、KV 占用/淘汰、输入输出长度、有效请求到达与回放区间。仅有另一请求未结束不能证明它正在 Decode，故该离线标记命名为 `chunks_with_other_unfinished`，不用于声称真实干扰。

固定策略的状态时间窗比较提供“最佳固定分片是否变化”的直接实测证据；ARR 的后续负载随其自身调度改变，不能把各组不同后续状态伪装成相同状态的反事实 oracle。`competitive_opportunities` 只描述已有策略日志中的机会，不向 ARR 注入未来信息。

如果 ARR 仍不胜出，候选原因按证据区分：有效竞争机会不足；小分片重复 CPU 发射；大分片 GPU 工作/交付等待；多 Decode deadline；未进模型的 batch size 与缓存状态；时间性漂移。只有单变量对照或明确时序能支持因果，相关与事后模型重放都不能替代。

## 7. 执行阶段与验收

1. CPU：Trace 完整性、真实周构建、closed-loop 时钟、完整会话筛选、UID/key、分片/缓存/事件完整性、SLO non-eligible、同 Repeat 严格输出、全局 deadline 与失败落盘。
2. GPU Pilot：原 RTX 3060 Laptop 6GB（UUID 记录于运行档案），同一 Windows→SSH→WSL2 环境；启动前检查 `nvidia-smi`、compute apps、项目进程、端口与仓库状态，显式 UUID，服务只监听回环。先单策略、小窗口，再检查实际动态性与清理。
3. 正式：通过 Pilot 后固定计划，RR 四档+ARR，每个窗口至少 3 次交错 Repeat；所有 Run 保留。若长窗口不能稳定完成，失败计入并报告缩减原因，不选择有利片段。
4. 回传：原始结果在远端个人目录，回传后核对 commit、exit、SHA256；大型日志不入库，只提交脱敏摘要。
5. 审核：设计/实现与最终实验材料通过既有可见 Codex 审核后，才按长期授权发布、部署和继续实验。

**当前状态：GPU Pilot 与正式实验尚未执行。不得将 CPU 模拟或历史 P3.5 数值写成 P3.6 性能结果。**
