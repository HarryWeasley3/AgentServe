# P2/P3 调度探索：首版设计与独立检查

本文记录在 3060 的 P1 分支上实现 `prefill_first`、PR #197
`round_robin` 和受 Slack Stealing 启发的 `slack_stealing` 的设计。
当前已完成 CPU/运行期组合测试、三次 capacity pilot、一次六组性能
pilot 和正式的 capacity/correctness/performance 矩阵；结果是该负载
与 50 ms SLO 下 Slack Stealing 未超过合理调优的固定轮转，见
`docs/experiments/p2-p3-3060.md`。适用边界与未执行的补充矩阵也在
该实验记录中明确标注。

## 1. 固定版本与原始资料

- Mini-SGLang：`9a91cfafe754aa85daee49998176275667eb58f2`（与 P1 相同，
  未修改 `third_party/mini-sglang` 源码）。
- [Issue #195](https://github.com/sgl-project/mini-sglang/issues/195)：
  `_schedule_next_batch()` 总是先尝试 Prefill，持续 Prefill 到来时 Decode
  可能被推迟。
- [PR #197](https://github.com/sgl-project/mini-sglang/pull/197)：
  基线提交 `9a91cf...`，修改提交 `543e9693892f3cf414675d64464bcf42d44c525e`。
  抓取时该 PR 仍为 open，作者只报告了 CPU 调度测试，没有 GPU TTFT/ITL/
  吞吐数据。其语义是：一轮 Prefill 后若 Decode 可运行则下一轮 Decode；
  Decode 后恢复 Prefill 优先；只有一侧可运行时继续运行该侧，不空转。
- [Sarathi-Serve](https://arxiv.org/abs/2403.02310)：Chunked Prefill
  把 Prefill 切成近似等长的小片，追求 stall-free 的吞吐/延迟折中。本项目的
  实现不直接复用其调度器，而是借鉴 chunk 大小与 Decode 延迟之间的预算关系。
- [vLLM Chunked Prefill 优化文档](https://docs.vllm.ai/en/latest/configuration/optimization/)：
  以 token budget 约束每个 batch，并优先处理 Decode。
- Lehoczky & Ramos-Thuel（1992，DOI `10.1109/REAL.1992.242671`）和
  Davis、Tindell、Burns（1993，DOI `10.1109/REAL.1993.393496`）的 Slack
  Stealing 工作属于固定优先级、可抢占实时系统；GPU kernel 不能在任意点
  低成本抢占，因此本项目只借用“利用截止时间前的剩余预算”思想，不声称
  经典可调度性保证。

## 2. 调度扩展点与 P1 正交性

上游 `Scheduler._schedule_next_batch()` 直接先调用
`prefill_manager.schedule_next_batch()`，再回退到
`decode_manager.schedule_next_batch()`。`PrefillManager.schedule_next_batch()`
会在调用时修改待处理队列、KV 预留和请求状态，因此不能为了试探多个候选
分片而反复调用它。

P1 原来的 `P1Scheduler._schedule_next_batch()` 先调用父类选择 batch，再在
`ForwardInput.batch` 上标记 `p1_skip_output` / `p1_skip_head`。如果 P2 策略
直接继承 P1Scheduler 并覆盖 `_schedule_next_batch()`，就可能绕过这套标记。
本实现把“选择哪个 batch”与“选择后做 P1 标记”拆开：

- `P1Scheduler._schedule_next_batch()` 调用 `self._select_next_batch()`，再做
  P1 标记；`_select_next_batch()` 默认返回上游 Prefill-first 选择。
- P2 策略只替换 `_select_next_batch()`。P1 开启时策略类继承
  `P1Scheduler`，仍走 P1 的外层标记；P1 关闭时由一层薄包装直接调用选择函数。
- 调度策略与 P1 模式由两个独立环境变量控制：
  `AGENTSERVE_SCHEDULER_POLICY` 和 `AGENTSERVE_P1_MODE`。

`v02_worker.run_probed_scheduler()` 先按 P1 模式安装 P1 Engine/Scheduler，再按
调度策略安装 `p2_scheduler`；`ProbeScheduler` 仍是能记录事件的最终子类。

## 3. 三种策略

### 3.1 prefill_first

保留上游行为。它同时是 A/B 两组基线，也是无策略包装时的默认值。

### 3.2 round_robin（PR #197 忠实复现）

只维护一个 `_prefer_decode` 状态位，按 PR 的选择顺序执行：

1. 若 `_prefer_decode` 且 Decode 可运行，选择 Decode；
2. 否则先尝试 Prefill，再尝试 Decode；
3. 只有产生 batch 时才更新 `_prefer_decode = batch.is_prefill`；
4. 无 batch 时不更新状态，不准备空 batch。

因此两侧持续可运行时为 Prefill → Decode → Prefill → Decode；只有一侧可运行
时连续运行该侧。正常与 Overlap 主循环共用同一个选择函数。

### 3.3 slack_stealing

活跃 Decode 请求共享同一个全局 ITL SLO（首版不引入请求级参数）。对请求
\(i\)，定义下一次输出的目标时间：

```text
D_i = t_last,i + SLO
D_min = min_i D_i
B = D_min - effective_now - T_decode_hat - margin
```

其中 `t_last` 是引擎侧已经产生并交给调度器处理的 Token 时间；如果该请求
已有一个待处理（in-flight）Decode Token，则用该 Token 的预计主机可见时间
作为下一 Token 的计时起点，避免把一个已经提交的区间重复计入，也避免把它
误认为“还可以自由使用的时间”。

`effective_now` 是 GPU 最早可以开始下一个 batch 的时间，取当前时间与已提交
但尚未完成工作的预计完成时间的较大值。首版只需要处理 Overlap 深度为 1 的
情况：最近一次提交的 batch 是唯一 in-flight batch。

候选集合默认是 `[64, 128, 256, 512, 1024, 2048]`，并受服务配置的
`prefill_budget` 限制。策略在候选集合中取预计耗时不超过 `B` 的最大 token
budget，然后**只调用一次** `prefill_manager.schedule_next_batch(budget)`。
预计 token 数由待处理请求剩余长度估算；真正是否有多请求混合、KV 预留是否
成功仍由真实 PrefillManager 决定。若它返回空而 Decode 可运行，则回退 Decode。

Decode 一侧用活跃 batch size 预测耗时；Prefill 一侧按 token 数和是否命中 P1
跳过分片建模。没有 Decode 时直接使用最大预算；没有 Prefill 时连续 Decode；
两者都无法运行时返回空，不去制造空 batch。

## 4. Overlap 专用处理

首版不关闭 Overlap Scheduling，也不在每轮调度中增加 CUDA 同步：

- 每个 `_forward()` 在引擎 stream 上记录开始/结束 CUDA Event。只有后续
  轮询发现事件已完成（`query()`）时，才读取 `elapsed_time()` 并更新代价表。
  CPU 侧 `forward` 函数返回耗时不会被当作 GPU 执行耗时。
- 在 `_forward()` 时记录最近提交 batch 的预计 GPU 完成时间，以及该 batch
  中会产生 Token 的请求及其预计主机可见时间。Decode 请求有 in-flight Token
  时，`D_i` 使用该预计时间 + SLO。
- 选择逻辑同时读取 `PrefillManager.pending_list` 和
  `DecodeManager.running_reqs`，但只读取状态；调度 manager 只调用一次。
- `effective_now` 会把“已经提交、还没完成”的 GPU 工作算进去，从而不会把
  同一段 GPU 时间重复分配给新的 Prefill 和待完成 Decode。
- 引擎侧 Token 时间以调度器在 `_process_last_data()` 完成后的主机时间记录；
  在飞行 Token 的预计时间额外加 `handoff_ms` 近似。客户端实际 ITL 由请求
  端独立测量，不用它替代调度器事件。

这是有意的近似：CUDA Event 可以无同步地观测实际 GPU 执行时间，但在事件尚未
完成时仍要用预测值估计剩余时间；预测误差会记录到 `p2_timing` 事件中。
首版固定 `margin_ms`，不宣称消除预测误差。

## 5. 代价模型

- Prefill：按 token 数的 2 的幂桶（最小 64）、上下文长度的 2 的幂桶和 P1
  `skip` 命中与否分开维护；未见上下文桶时先复用同一 token 桶最近的较低
  上下文观测，再回退到可配置的初始截距/每 token 斜率。
- Decode：按活跃 batch size 和上下文长度桶维护 EWMA；未见 batch size 时
  用保守的初始单步成本乘 batch size 回退，直到有观测。
- 3060 驱动传入的独立校准初值来自 P1 3060 基线：Prefill 约 9 ms 固定
  开销 + 0.05 ms/token，Decode 约 15 ms/step；运行期再按 CUDA Event
  实测更新。
- P1 预处理预测：若 P1 开启、Overlap 开启、模型支持 hidden-only 路径，且
  预算小于队首请求剩余长度、队首为 greedy，则预计为 P1 跳过分片。
  这是预测，实际 `p1_skip` 仍由 P1 的真实判断决定。
- 可通过 `AGENTSERVE_SLACK_CALIBRATION` JSON 加载独立校准表，再由运行期
  EWMA 更新；当前初值可由 P1 3060 基线或后续独立校准得到。
- 首轮 capacity pilot 发现首次请求的首次 CUDA/FlashInfer 编译会把
  Prefill 单批耗时放大到数百毫秒、首次 Decode 放大到数秒。调度器仍将
  这些观测写入 `p2_timing`，但 `CostModel` 对超过当前预测 8 倍的观测
  不更新模型（`model_updated=false`），避免首次使用开销污染正式决策；
  正常观测继续用 EWMA 更新。
- 记录 `p2_timing` 事件：phase、token 数/batch size、P1 skip、预测毫秒、
  实际毫秒和误差；调度事件记录选择的 budget、预计 skip、预计 prefill/decode
  耗时、slack、deadline 和覆盖率。

上下文感知是 pilot 驱动的第一轮修正：首次 capacity pilot 中 256-token
分片在缓存上下文增加时实际从约 17.6 ms 升到约 28.2 ms，而旧模型仍以
相近的 22 ms 预测。加入上下文桶与“最近较低上下文”回退后，第三次
capacity pilot 中 256-token 分片在上下文 0/2560 的预测/实际约为
21.8/19.2 ms 和 26.6/29.0 ms，误差明显缩小。当前仍使用固定 margin，
未对 margin 做在线分位数更新；单次 pilot 的剩余最大间隔中出现了
31.2 ms 的单次 Decode 实际耗时（预测 8.4 ms），需要正式重复与
SLO 取值再评估，不能据单次结果判定算法优劣。

## 6. 饥饿、资源不足和降级

- Prefill 与 Decode 都持续可运行但 Slack 不足时，持续选择 Decode 会使
  Prefill 长期等待。实现一个可配置的最大连续 Decode 次数
  （`AGENTSERVE_SLACK_MAX_DECODE_STREAK`，0 表示关闭）。达到上限后强制选择
  最小候选分片，并记录 `forced=true` 和 `reason=starvation_guard`。
- 强制 Prefill 可能突破 SLO；这被视为可观测的降级而非静默行为，后续同时
  报告 SLO 违约率与长请求 TTFT。
- 真实 `PrefillManager.schedule_next_batch()` 返回空时，若 Decode 可运行则
  回退 Decode，并记录 `decode_fallback`。不会再次尝试探针式 Prefill。
- P1 跳过分片、Overlap 和 P2 策略通过标记/状态组合，不改变请求生命周期、
  KV 释放或 CUDA Stream 依赖。

## 7. 对题目设计的独立检查与修正

1. 题目公式把 \(C\) 写成单个分片大小。本实现的 \(C\) 是
   `PrefillManager.schedule_next_batch()` 的 **整个 Prefill batch token
   budget**；多请求时实际每请求分片可能更小。预计 token 数只是代价估计，
   不替代真实 manager。
2. 如果直接用 `time.perf_counter()` 做候选预算而不考虑 Overlap，
   会低估已提交 Decode 的剩余工作。本实现用 in-flight token ETA 和
   GPU 完成时间修正 `effective_now`。
3. 如果每轮为了找候选调用多次 `schedule_next_batch()`，会导致 KV 预留、
   队列状态和 chunk 状态被反复试探。本实现只在决定后调用一次；资源不足时
   回退 Decode 或空闲。
4. CPU 异步发射耗时不是 GPU 执行时间。实现用 CUDA Event 观测实际执行，
   仅使用 `query()`/`elapsed_time()`，不新增 `synchronize()` 或事件等待。
5. 固定 1:1 的 PR #197 作为基线必须先在多个固定分片大小上调优；否则
   “自适应更好”可能只是比较了未调优基线。实验必须扫描 PR #197 的多个
   固定 budget，并报告相同 SLO 下的代价和违约率。
6. 单靠“Slack 不足就 Decode”不能保证 Prefill 前进；需要显式饥饿保护，
   并把保护造成的 SLO 违约单独记录。
7. 经典 Slack Stealing 的硬实时保证不适用：GPU kernel 不可低成本任意抢占，
   截止时间也受主机处理/网络影响。首版目标是可解释的启发式和真实 GPU
   对照，不宣称实时可调度性证明。

## 8. 实验计划（待 pilot 校准后锁定）

六组：`prefill_first` / `round_robin` / `slack_stealing` × P1 off/on。
“P1 on”主实验使用 `skip_output`，必要时的 `skip_sampling` 作为补充对照。
复用 P1 的 3060 模型、BF16、缓存、请求、warmup 与测量框架，并保留原始失败、
清理和资源竞争证据。

需要回答的核心矩阵：

1. 固定 SLO 下比较六组的目标流最大 ITL、ITL 分布/违约率、长请求 TTFT、
   聚合吞吐和调度器额外开销。
2. PR #197 扫描多个固定分片（至少 128/256/512；再加入 1024/2048 和 4096
   无分片负对照），找到它的合理配置后再与 Slack Stealing 比较。
3. Slack Stealing 扫描多个 ITL SLO（先用 30/50/80 ms 试探，按基线 Decode
   ITL 和 pilot 结果调整），报告 SLO 违约与有效吞吐的折中。
4. 记录实际 chunk 大小、连续 Prefill 次数、Decode 插入次数、预测误差和
   强制 Prefill 次数。

第一次六组 performance pilot（budget 512、SLO 50 ms、repeat 1，
`p2-3060-20261218T064614Z-sixgroup-pilot`）的初步结果：固定
`round_robin` 的目标最大间隔约 45 ms、长 TTFT 约 260 ms，已通过 SLO；
`prefill_first` 目标最大间隔约 200 ms；`slack_stealing` 在 margin 5 ms
下目标最大间隔约 78/51 ms（P1 off/skip_output），未通过 50 ms SLO，
且长 TTFT 明显更高。P1 `skip_output` 对 Slack 的收益大于对固定分片的
收益，符合自适应策略使用更多中间分片的机制。该结果来自单 repeat 且
有桌面 GPU 背景占用，只能作为负收益和后续调参证据，不是最终统计。
详细记录见 `docs/experiments/p2-p3-3060.md`。

当前状态：调度器策略、实验驱动初版、上下文感知成本模型和单元/运行期
组合测试、独立性能分析器和摘要报告已实现；3060 上 51 项测试通过。
已完成三次 Slack capacity
pilot：第一次暴露首次使用开销污染成本模型，加入 outlier gating 后
第二次通过容量与清理门禁；第三次加入上下文桶后，256-token 预填预测
误差明显缩小。第一次六组 performance pilot 已完成并暴露 margin 尾延迟
问题（详见实验记录）。正式 capacity、correctness 和 90 个 performance
run 已完成：固定 `round_robin` budget 512 通过 SLO 50 ms，且优于
`slack_stealing` 的 SLO 通过率、长请求 TTFT 和目标有效吞吐；
`slack_stealing` 没有 3/3 通过的 cell。详细数据、失败/负收益与测试边界
见 `docs/experiments/p2-p3-3060.md`。

本次正式矩阵锁定 SLO 50 ms。设计中的 30/80 ms 多 SLO 扫描未作为正式
phase 执行；50 ms 的主要原因是基线目标最大间隔通常在 17–32 ms 的
Decode 尾延迟之上、固定 round_robin 的可用 budget 也只有 512 能兼顾
长请求 TTFT，30 ms 低于本机观测到的固定策略目标最大间隔下界，而
80 ms 尚未实测，不能预设它不会改变固定/Slack 的排序；它只是一个
比 50 ms 更宽松的候选 SLO。该点保留为待验证假设。margin 10/20 ms
只在 budget 512 做了 pilot 消融；多 SLO 与更多 margin 的完整矩阵保留为
后续研究问题，不用以掩盖当前负结果。
