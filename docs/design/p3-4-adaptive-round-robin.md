# P3.4 Adaptive Round Robin 与独立 Decode 优先交付

本文记录 P3.4 的设计决策、状态不变量和预测口径。P3.4 要分别回答两个问题：
固定轮转下动态选择 Prefill 分片是否有效，以及在 Decode → Prefill 转换时提前交付
上一批 Decode Token 是否有效。两组机制通过独立开关组合，不能因为某组结果不理想
而改变另一组的语义。

## 1. 已有证据与待验证假设

固定 Round Robin（RR）在 P2/P3.2 的 3060 实验中优于调优前、后的 Slack Stealing。
但固定 512 不是免费午餐：

- P3.2 的事件显示，长请求的 Prefill 分片会推迟正在流式输出的目标请求 Token；
  B 组 108 个超时间隔中 101 个发生在连续至少两个 Prefill 分片之后。
- P3.3 测得每次 CPU `forward` 提交约 11–12 ms；连续小分片会重复支付这部分
  CPU 开销，而更大的分片会增加一次轮转的 GPU 工作。
- GPU 完成 Decode 后，调度器仍可能先提交下一批 Prefill，再走原有结果处理路径
  交付已经就绪的 Token。这个顺序不是 GPU 成本预测能解释的。
- P3.3 观察到明显的跨时间性能漂移，因此不能用一组固定的离线常数代替在线观测。

本轮的待验证假设是：保留 Prefill/Decode 轮转和饥饿保护，用在线完整的轮转墙钟
预测选择满足目标流 SLO 的最大分片，可以降低长请求 TTFT、提高 Goodput/吞吐；
在 Decode → Prefill 转换前交付上一批 Decode Token，可以进一步降低目标流的交付
延迟。两者的组合可能超过固定 RR，也可能因为提前交付等待 GPU 完成而损失
Overlap；实验不预设胜者。

不引入 CUDA Graph、`torch.compile`、算子融合或复杂预测模型；不全局关闭 Overlap，
不新增全设备同步；不在决策中使用未来信息。

## 2. 策略开关与 2×2 消融

动态策略是独立模块 `scripts/p3_4_scheduler.py` 中的
`adaptive_round_robin`，只在
`AGENTSERVE_SCHEDULER_POLICY=adaptive_round_robin` 时安装。原有
`prefill_first`、`round_robin`、`slack_stealing` 的安装路径和默认行为不变。

Decode 优先交付由独立环境变量 `AGENTSERVE_DECODE_PRIORITY` 控制，不放进策略名。
它只支持 `round_robin` 和 `adaptive_round_robin`；支持范围之外显式报配置错误，
避免“开关已打开但实际没有交付”的静默假象。

| 组 | 分片 | Decode 优先交付 |
| --- | --- | --- |
| A | 固定 RR 512 | off（原始 Overlap） |
| B | 固定 RR 512 | on |
| C | ARR 动态分片 | on |
| D | ARR 动态分片 | off（原始 Overlap） |

A/B/C/D 都使用 P1 `skip_output`、最大并发 2 和目标/长请求序列相同的 P3.2
负载。C/D 的服务器 Prefill 上限提高到 2048，动态候选为
64、128、256、512、1024、2048 Token；A/B 的服务器上限和固定预算保持 512。
同一 p3.4 profile 还定义补充固定分片参比 E/F（固定 64，分别关闭/开启
Decode 优先）与 G/H（固定 2048，分别关闭/开启 Decode 优先）；它们只在
第 6 节所述的退化对照条件下运行，不属于主 2×2 表。

## 3. 调度状态机

ARR 只在 Prefill 和 Decode 同时可运行时改变分片；无竞争时沿用原有逻辑：
只有 Prefill 可运行时使用完整 `prefill_budget`，只有 Decode 可运行时执行
Decode，两者都不可用时返回 None。

竞争时有以下不变量：

1. 每次竞争中的 Prefill 之后必须执行一次 Decode（`must_decode`）。
2. 每次 Decode 后允许选择一次动态 Prefill；如果没有候选满足预算，可以继续
   Decode，不能连续执行竞争中的 Prefill。
3. 连续 `max_decode_streak=8` 次在 Prefill 可运行时选择 Decode，触发饥饿保护，
   强制选择最小的合法候选分片，避免长请求永久得不到服务。
4. 冷启动探索与饥饿保护分开记录：探索只用于尚未观测过的分片，不冒充饥饿保护，
   也不在没有任何候选可满足时反复强制最大分片。

纯选择逻辑放在 `plan_adaptive`，不导入 torch/minisgl，可在 Windows 上做 CPU
单元测试。运行时 mixin 只负责状态、调用真实管理器和记录事件。Prefill 预算
仍然只传给 `PrefillManager.schedule_next_batch` 一次；不能用多次试探调用推断
候选结果，也不能在决策中做有副作用的 `match_req`。

### 3.1 C/D 共享的轮转目标

设 Prefill 决策开始时刻为 `t0`，当时仍在 Decode 集合中的请求的 uid 集合为
`U`。对每个候选分片，定义：

- 当前待交付 Token：在 `t0` 已提交、结果尚未由 `_process_last_data` 处理的
  Decode 批次产生的 Token。它只存在于原始 Overlap（D）中；C 在决策前通过
  Decode 优先交付处理它。
- 下一枚 Token：`t0` 之后由下一批 Decode 为 `U` 产生的第一枚新 Token。
- `T_cycle(n)`：从 `t0` 到“下一枚 Token”由调度器交付的墙钟时间。
- `T_pending(n)`：从 `t0` 到“当前待交付 Token”交付的墙钟时间；仅 D 需要。

`T_cycle` 在 C 中从决策前已交付的 Token 之后算起；在 D 中跳过当前待交付
Token，仍测量同一语义的“下一枚新 Token”。这两种测量都不是简单叠加 CPU
Forward 和 GPU Event：它们直接测量端到端墙钟，已经自然包含 CPU 提交、GPU
执行、Overlap、Event 等待和结果处理中的重叠部分。D 的原始 Overlap 会把下一批
Decode 的交付推迟到下一轮提交之后，这个结构性代价会进入 D 的 `T_cycle` 实测值，
而不会被抹平。

只使用已经完成并交付的观测更新模型。决策时只读模型和过去 Token 的交付时间，
不读取当前候选尚未发生的 GPU/CPU 时间，也不使用后续 Episode 的信息。每个服务
进程内模型跨 Episode 保留；每次 Repeat 使用新进程，冷启动成本会如实在结果中
保留。

### 3.2 分桶、EWMA 与冷启动

模型是直接预测完整轮转的墙钟表，不做部件相加。键为：

```
(p1_skip, prefill_token_bucket, prefill_context_bucket)
```

- Token 与上下文长度向上取 2 的幂，Token 最小桶为 64，与现有 P2 成本表一致。
- 同一键的观测使用 `alpha=0.2` 的 EWMA。
- 未见过上下文桶时借用同 Token 桶、更低上下文桶；仍无历史时使用初始线性
  公式。初始公式只用于冷启动，不代表正式结果。本轮采用
  `T_cycle ≈ 20 + 0.04 × tokens` ms，
  `T_pending ≈ 10 + 0.02 × tokens` ms，未做大规模调参。
- 单次观测超过当前基线 8 倍时按基线 8 倍截断后再更新，并在观测事件中标记
  `outlier_clipped`。极端启动抖动不能把一个分片永久钉死，也不能污染后续决策。
- 尚未得到观测的分片不会仅因初始估计偏高而永久不可见：每累计
  `explore_after_turns=8` 个可评估的 Prefill 机会，如果存在更大的未观测候选，
  强制尝试其中最小的未观测分片一次，原因记为 `cold_start_explore`。尝试过的
  分片记入已尝试集合，避免反复扰动。该机制只用于获取一次真实观测，后续仍由
  EWMA 预测决定是否选择；它产生的时间代价属于在线学习成本，不能从报告中删除。

### 3.3 C 的时间预算

C 在决策前已经通过 Decode 优先交付处理了上一批 Decode Token。对当前活跃
Decode 请求，取最近实际交付时间 `L_u`，最早截止时间为
`min_u(L_u + SLO)`。因此：

```
S = min_u(L_u + SLO) - now
T_cycle_hat(n) + margin <= S
```

取满足条件且不超过服务器预算的最大候选 `n`。没有候选满足时继续 Decode。
如果上一枚 Token 的交付本身已经超过 SLO，`S` 为负，不会为了长请求 TTFT
继续插入大 Prefill。

### 3.4 D 的双期限时间预算

D 保留原始 Overlap，决策时上一批 Decode 结果可能尚未处理。设当前待交付
Token 的预测交付间隔为 `T_pending_hat(n)`，下一枚 Token 的预测间隔为
`T_cycle_hat(n)`，最近的最后实际交付时间为 `L`：

```
当前待交付 Token 截止时间:   L + SLO
下一枚 Token 截止时间:       (now + T_pending_hat(n)) + SLO

当前约束: T_pending_hat(n) + margin <= L + SLO - now
下一约束: T_cycle_hat(n) + margin <= T_pending_hat(n) + SLO
```

只有两个约束同时满足的候选才可选。`T_pending_hat` 和 `T_cycle_hat` 都来自 D
自己的已完成观测，不借用 C 的数值；C/D 的“下一枚 Token”语义一致。D 没有
待交付 Token（例如首轮竞争或非 Overlap 边界）时退化为 C 式的单期限约束，但
仍然不改变原始 Overlap 顺序。

## 4. Decode 优先交付的执行顺序

`DecodePriorityMixin` 只在 Overlap 循环中工作。它不改变 `normal_loop`，不关闭
Overlap，也不修改上游源码。循环等价于：

```
receive messages
if last_data is decode
   and prefill is runnable and decode is runnable
   and the policy turn allows a Prefill:
      process last_data with the original _process_last_data path
      last_data = None
forward_input = _schedule_next_batch()
if forward_input:
      engine.stream.wait_stream(scheduler.stream)
      ongoing = _forward(forward_input)
_process_last_data(last_data)   # 此时不会重复处理已提前交付的 batch
return ongoing
```

`_schedule_next_batch` 仍会走 P1 包装层，因此 P1 的 `skip_output` 标记、P1 的
`_forward` 和 `_process_last_data` 都保留。提前交付使用原有结果处理路径，
其中 `copy_done.synchronize()` 是原路径已有的按 Event 同步，不是新增的全设备
同步；它可能让 CPU 等待已提交的 Decode Token，这段时间正是需要测量的
Overlap 损失。

必须保持的不变量：

- 同一 `last_data` 在提前路径和循环末尾二选一处理，不能处理两次；
- `finished_reqs`、请求释放、Radix Cache 插入/释放、KV 页、Decode 集合和
  Token 结果都由原路径维护，不在包装层重复修改；
- Stream 依赖保持 `engine.stream.wait_stream(self.stream)` 和原 `copy_done`
  Event 关系；不改变模型/采样/缓存状态；
- P1 纯中间 ChunkedReq 批没有 Token 交付，不能计入 Token 观测或 `T_cycle`；
- 没有可运行的 Prefill 时不提前处理，只继续原始 Decode Overlap。

在固定 RR（B）中，允许 Prefill 的回合由 `_p2_prefer_decode` 决定；在 ARR（C）中
由 `must_decode` 决定。决策时如果因预算不足而继续 Decode，C 已经完成了本次
回合允许的提前交付；这一“空等待”也会被记录，不能只统计成功的 Prefill。

## 5. 观测与事件

Boot facts 增加 `decode_priority`、`arr_slo_ms`、`arr_margin_ms`、
`arr_candidates`、`arr_max_decode_streak`、`arr_ewma_alpha`、
`arr_init_*`、`arr_explore_after_turns` 和 `p34_profile`。旧字段保留，旧运行
缺失新字段时分析器必须容忍。

每个决策在原有的 `schedule` 事件 `p2` 字段中包含候选、预测、历史来源、
约束、决策原因、是否强制、`must_decode` 和 `batch_seq`。新增事件包括：

- `arr_cycle_observation`：轮转关闭时的候选键、预测、实际墙钟、误差、是否
  截断、交付 uid 和是否曾经有待交付 Token；
- `arr_pending_observation`：D 中当前待交付 Token 的预测/实际/pending 误差；
- `decode_priority_eager`：提前交付的开始/结束时间、耗时、批次和请求集合；
  与后续 `schedule`/`forward` 事件配对可测提前交付对 Prefill 提交的等待成本；
- P3.4 统一 `p34_gpu` 观测：每个 batch 的 CPU Forward 起止、引擎 CUDA Event
  实际时长及其查询状态。Event 只用 `record`/`query` 读取；查询未就绪时记录
  状态，不为了报告新增同步。原有 probe 的 `schedule`/`forward`/`process`/
  `token` 事件仍用于交付时刻和客户端对照。

CPU Forward 时间与 GPU Event 时间是不同口径，不能直接相加；正式分析分别报告
分布，并用端到端墙钟验证预测误差。

## 6. 正确性验证与正式实验

CPU 测试覆盖：C/D 预测与 EWMA、上下文借用、截断、C 单期限和 D 双期限、
最大合法分片、无候选继续 Decode、饥饿保护、冷启动探索只触发一次、无竞争
回退、必须 Decode 回合、Decode 优先不重复处理/不改变状态、开关关闭时旧路径
不变、P1 选择钩子仍生效。

GPU Pilot 先检查：所有 Episode token 数/文本与 P3.2 固定 RR 对照一致、前缀
命中为 0、无错误、ARR 的 `must_decode` 不变量、C/D 均保留原始/优先交付顺序、
GPU 清理确认、provenance 和事件字段完整。

正式实验为 4 Group × 3 Repeat × 10 Episode，共 120 Episode。每 Repeat 使用
新服务进程，Group 顺序按现有 P3 计划轮转平衡，所有组共用同一组 prompt 序列。
每组输出必须保留，不因为波动或负收益删除 Repeat。

主要指标：客户端目标流最大内容输出间隔、请求级 SLO 通过率、长请求 TTFT、
Token Goodput、请求级 Goodput 和组级聚合输出吞吐。机制指标：长请求 Prefill
分片大小分布、ARR 选择/拒绝/强制分布、轮转预测误差、CPU Forward 与 GPU
Event 分布、提前交付耗时和交付延迟、D 的当前/下一 Token 预测误差、饥饿保护
次数、冷启动探索次数与代价。

检查动态策略是否退化为固定小分片：如果 C/D 的分片选择高度集中在小分片，
必须在相同环境补充固定小分片对照（必要时再补一个固定大分片参照），用对照
判断收益是否真的来自动态预测；不通过调参隐藏退化。失败条件包括正确性
校验失败、状态不变量失败、提前交付重复/漏交付、预算与实测严重背离或 GPU
资源未释放；这些都必须记录为失败，不能用平均指标掩盖。

正式 2×2 运行后，C/D 的分片选择高度集中在小分片（C 的 64/128/256 Token
分片占多数，D 的 64 Token 分片最多），满足本节的补充对照条件。补充组因此
定义为固定 Round Robin、同环境、同负载：

| 组 | 分片 | Decode 优先交付 |
| --- | --- | --- |
| E | 固定 64 | off |
| F | 固定 64 | on |
| G | 固定 2048 | off |
| H | 固定 2048 | on |

补充实验为 4 Group × 3 Repeat × 10 Episode，每组每 Repeat 新服务进程，
Group 顺序按 plan 轮转。E/F 检验 ARR 是否只相当于固定最小分片；G/H 检验
C/D（服务器上限 2048 但未选满）与固定最大分片的差异。补充结果不替换、
不删除原 2×2 的任何 Repeat，并与原实验分开报告。

主 2×2（A/B/C/D）和补充对照（E/F/G/H）使用不同的 plan 与结果根目录；
补充组的 `decode_priority` 与固定分片同时写进 item、run、spec 和 Phase
manifest，分析器按 Group 输出、`PAIRS` 固定列出所有预期配对；若某次运行
只有主组，缺失的补充配对不生成，不会把未运行误报为通过。

## 7. 已知边界

- 目标负载只有一个持续流式 Decode 请求；多请求竞争时使用最早截止时间，
  当前模型没有单独的多流公平性项。
- 分桶键只有 P1 skip、Prefill Token 和 Prefill 上下文；Decode 批大小、
  模型/驱动的慢漂移只通过在线观测间接吸收。
- 冷启动探索会引入少量主动分片并可能造成 SLO 抖动，这是在线学习的可测量
  成本。
- D 保留原始 Overlap，结构上比 C 多一层交付延迟；C 的提前交付也可能等待
  GPU Event 而损失 Overlap。两者都不被预先假定为更优。
- 预测只基于单个 RTX 3060 Laptop、Qwen3-0.6B、最大并发 2 和现有 SLO 口径，
  不外推到其他硬件、模型或负载。

## 8. 实现与验证落点

`scripts/p3_4_scheduler.py` 提供纯函数 `plan_adaptive`、`CycleModel`、
`ArrConfig`，以及四个 mixin：`DecodePriorityMixin` 只替换 Overlap 循环中
“先提交下一批还是先交付上一批”的顺序；`AdaptiveRoundRobinMixin` 负责 ARR
状态与决策；`P34ScheduleMixin` 给已有 `p2_last_decision` 补充 `batch_seq`、
决策耗时和 eager 信息；`P34ObservationMixin` 记录 CPU Forward 与 CUDA Event。
`install` 根据策略、`AGENTSERVE_DECODE_PRIORITY` 和
`AGENTSERVE_P34_PROFILE` 组合这些 mixin；三者全部关闭时返回原类，旧策略
路径不变。`v02_worker.py` 无论策略是 `round_robin`、`slack_stealing` 还是
`adaptive_round_robin` 都会经过这条安装路径，未知策略显式报错。

`v02_probe.py` 在 boot 事件中记录上述环境事实。决策事件继续使用已有的
`schedule` 事件，字段在 `p2` 下，与 `slack_stealing` 的历史字段同名前缀；
`p3_3060.py` 的 `_episode_stats` 对 ARR 关闭固定分片数量校验，改为
`p1_3060._validate_arr_dynamic_chunks` 检查每个分片为正、不超过服务器预算
和当次决策预算、冷缓存下分片总和等于 prompt 长度，以及单请求 Prefill 批
是否仍按 P1 规则标记 `p1_skip`/`p1_skip_head`。`parse_scheduler_events`
额外输出 `prefill_chunk_sizes` 与带 `scheduled_budget` 的
`prefill_batch_records`，供上述校验和长请求分片分布使用。

分析器为 `scripts/p3_4_analyze.py`，由 `p3_3060.py analyze` 在
`plan.json` 的 `experiment_profile == "p3.4"` 时自动调用，也可独立运行：

```
python scripts/p3_4_analyze.py --in <实验根目录> \
  --baseline <固定 RR 的 analysis.json> --baseline-group C
```

它复用 `p3_analyze._run_summary` 的 Episode、Goodput、TTFT 和分片定义，
再汇总 ARR 决策分布、预测误差、eager 交付与 `p34_gpu` 分布，并输出
`p34_analysis.json`、`p34_analysis.md`、`p34_episodes.csv` 和 `curves/`
图表。`--baseline` 按 Repeat 取固定 RR 基线的对应 Run，以当前 Run 的
`episodes_requested` 为计划范围逐 Episode 对照 target/long scheduler token
序列哈希、token 数、客户端文本哈希、客户端内容 Token 数、前缀命中和
`target_client_ntokens`。短 Pilot 不因未计划的后缀 Episode 失败；当前 Run
缺少计划内 Episode、或基线缺少对应 Repeat/Episode 会单独记为失败；任一侧
字段缺失标为 `unavailable`，不伪造为匹配。分析器不把缺失预测填 0 参与均值，
`not_ready` 等未完成 Event 只出现在状态计数中。

正确性判定除客户端文本、调度器 token 序列、shortfall 和前缀命中外，还要求：
所有 P3.4 Run 的 boot 字段与分组一致；ARR 的 `must_decode`/连续 Prefill
不变量无违规；Decode 优先的提前交付没有重复批次或非法回合；计划开启 Decode
优先的 Run 实际出现提前交付，关闭的 Run 不出现；ARR Run 至少有有效 cycle
观测，存在待交付竞争但未开启 Decode 优先的 ARR Run 至少有有效 pending
观测；P3.4 运行至少产生 `p34_gpu` 观测，且 `query_error`、`elapsed_error`、
`cuda_error` 或重复 CUDA 批次均为失败。未就绪的 CUDA Event 保留为 `not_ready`
状态，不触发失败，也不新增同步。

`tests/test_p3_4.py` 覆盖本文第 6 节的 CPU 项：分桶/EWMA/截断/借用、
C 单期限与 D 双期限、最大合法分片、无候选继续 Decode、饥饿保护、冷启动
探索只一次、无竞争回退、`must_decode`、Decode 优先不重复处理且不改状态、
开关关闭返回原类、P1 选择钩子、driver 分组与环境校验、动态分片校验，以及
分析器的机制重建、容忍旧字段、基线对照和失败判定。

Episode 边界由 `p3_3060.py` 的触发式驱动流程定义，ARR 与既有 Round Robin
都不接收 Episode 控制消息（只有 Slack Stealing 使用
`AGENTSERVE_COST_CONTROL`）。因此 ARR 的决策、候选、预测和交付偏斜机制按
Run 聚合，不伪造成逐 Episode 归属；逐 Episode 指标只来自 Episode manifest、
客户端结果和调度事件中的 token 统计。
