# P3.2：基于 CUDA 完成事件校正的 GPU 在途工作估计

## 1. 本阶段只改什么

P3.1 的 Slack Stealing 使用一个 `_p2_inflight` 保存最近提交批次的预测
完成时间，且只有该批次的一个 `token_eta`。在 Mini-SGLang Overlap
Scheduling + P1 `skip_output` 下，CPU 可以先提交多个 GPU 批次，再由
`_p2_process_last_data_impl` 的 P1 路径等待旧结果；因此“最近批次”不等于
“唯一未完成批次”。同时，`predicted_gpu_finish` 只由历史预测递推，已完成的
GPU Event 实际耗时主要用于 EWMA，没有显式更新当前队列的完成状态。

P3.2 只研究 GPU 在途工作估计、相关时间预算和 Token deadline 的独立性。
以下内容保持不变：

- Overlap 主循环顺序和 batch 选择入口；
- P1 `skip_output` 及其 GPU-side `stream.wait_event`；
- EWMA 成本模型、初始化参数和最大可行分片选择；
- 候选集合 64/128/256/512/1024/2048、SLO 50 ms、margin 5 ms；
- Decode fallback、独立 starvation guard、P3.1 成本历史控制；
- 不新增 `torch.cuda.synchronize()`、`event.synchronize()`、忙轮询或
  每批阻塞等待。查询仍复用已有的 `_p2_poll_timings` 时机。

## 2. 原模型的两个反例

### 2.1 低估：预测已经过期，但 Event 尚未完成

P3.1 原始 `02_r00_C` Episode 16 的 4013–4021 九批 CUDA Event 耗时之和为
193.9999 ms，而 4013 与 4022 的 `schedule.t` 差为 180.884803 ms。在
schedule.t 时刻，至少还剩约 13.1151 ms；用后续 4022–4024 的实际耗时和
4024 的 Event 观察时刻给出的上界约为 16.4220 ms。原因是 P1 skipped
Prefill 使 CPU 已经进入下一次决策，而 4021 的 Event 仍未确认。原 P2 只看
`_p2_inflight.predicted_gpu_finish`，得到 `effective_now_rel_ms = 0`，
并把 256 Token 分片当成可行。

离线回放中，使用决策前已经可见的 Event 观察，4022 的
`R_corr` 约为 13.044 ms（4021 尚未观察，使用其预测成本）；这已经足够
把可用 slack 从 34.1604 ms 降到 21.1161 ms，低于 256 Token 的预测
24.5064 ms。回放只使用决策前信息，没有读取 4022 的未来 actual。

### 2.2 高估：Event 已完成，旧预测仍占用预算

P3.1 原始 `11_r02_B` Episode 21 中，5384 的完成 Event 已在 5385 决策前
被观察到（5384 的 `p2_timing.t` 为 3635.262241412，5385 的
`schedule.t` 为 3635.264996512），但 5385 仍记录
`effective_now_rel_ms = 16.9892`。原对象在完成后没有被清空，旧的
预测完成时间继续压低预算，使本可选择的 256 Token 只选择了 128。

## 3. 数据结构与状态机

实现位于 `scripts/p2_scheduler.py`，不修改上游 Mini-SGLang。

### 3.1 GPU 工作

`GpuWorkItem` 保存：

- `batch_seq`、`phase`、`request_uids`、`token_uids`；
- `submit_begin_perf`、`submit_end_perf`：`submit_begin` 在
  `start_event.record` 之前采集；
- `predicted_ms`、`predicted_finish_at_submit`；
- `start_event`、`end_event`；
- `completion_state`、`actual_ms`、`completion_observed_perf`、
  `query_errors`、`last_query_error`。

`GpuWorkTracker` 按 engine stream 的提交顺序维护未完成后缀，不保留无限
的已完成逐批历史。它维护两种队列生命周期状态：

1. 原预测链：
   `F_old[i] = max(A[i], F_old[i-1]) + C_hat[i]`
2. 已完成历史下界：
   `L[i] = max(A[i], L[i-1]) + C_actual[i]`

只有队列前缀中已经确认完成的批次会进入 `L`。对仍未完成的后缀：

`F_corr[j] = max(A[j], F_corr[j-1]) + C_hat[j]`

其中 `A` 是 `start_event.record` 前的 CPU 提交起始时间；所有绝对时间都用
`perf_counter`，预测成本按毫秒保存、计算时换算为秒。`L` 是完成时间
下界，不是 GPU 精确完成时刻；CPU `query(True)` 的时刻只作为观察事件，
不回填为 GPU 完成时间。

队列中所有相关 Event 都确认完成时，清空该队列生命周期并令
`remaining_gpu_ms = 0`，下一次提交重新建立锚点。完成历史不能继续传播
到已经清空的队列。完成观察与 EWMA 学习分开：即使成本模型拒收 JIT 或
outlier，`C_actual` 仍进入 `L`，GPU 完成状态不会被隐藏。

### 3.2 Event 查询结果

`query(False)`、`query(True)` 和查询异常分别处理：

- `False`：标记 `not_ready`，保留为未完成；
- `True`：读取 `elapsed_time`，标记 `done`，更新 `L` 和 Token 的 GPU
  完成状态；
- 查询异常或 `elapsed_time` 异常：记录 `query_error` / `elapsed_error`
  和错误次数，保留未完成，不静默当成普通 `False`；同时发出
  `p2_gpu_query_error` 事件。

### 3.3 预算保护与 overdue

第一版采用保守策略，开关为 `AGENTSERVE_SLACK_GPU_CORRECTION`，默认关闭，
P3.1 代码路径保持不变：

1. 所有相关 GPU 工作确认完成：`remaining_gpu_ms = 0`，清空虚拟积压。
2. 仍有未完成工作：`remaining_gpu_ms = max(R_old, R_corr)`，其中
   `R_old` 和 `R_corr` 来自同一未完成队列生命周期。
3. 若尾部预测完成时间已经过去、但 Event 仍未确认（包括 `not_ready` 和
   查询异常），标记 `overdue_unfinished`。Decode 可运行时不再放行普通
   Prefill；starvation guard 仍保留为独立例外，并记录
   `overdue_starvation_guard`。

预算公式保持：

`B = D_min - now - remaining_gpu_ms - predicted_decode_ms - margin_ms`

候选选择、PrefillManager 每次决策最多调用一次、no-decode/no-prefill/
empty-batch/Decode fallback 语义均未改变。`R_old` 与 `R_corr` 不是
两份工作之和；它们是对同一队列尾部的两个估计，预算使用两者最大值。

### 3.4 Token deadline 与 GPU 完成分离

`TokenDeliveryTracker` 维护尚未由 CPU 交付的 Token：

- 提交时记录 `batch_seq`、UID、预测的 host ETA；
- GPU Event 完成时只标记该 Token 的 GPU 工作完成，不删除 Token；
- 下一次决策的 `deadline_sources` 报告 `last_token_time`、
  `inflight_eta`、`gpu_done_capped` 等来源；
- GPU 已完成但 CPU 尚未交付时，旧的 host ETA 如果晚于
  `now + handoff_ms`，上限截断到 `now + handoff_ms`，避免旧预测继续
  错误延后 deadline；
- 只有 `_p2_process_last_data_impl` 真正处理完该 batch 后才移除记录并更新
  `last_token_times`。

`same work in deadline and budget` 的旧语义保留：in-flight Token 的 GPU
预测成本在 `D_min` 和 `R` 中出现时用于相对计算，P3.2 不改变该公式；
本轮只修正“已完成 GPU 工作仍作为未来工作”和“旧 token_eta 在 GPU
完成后继续未来化”这两种状态。更激进的 deadline 策略没有混入本轮。

### 3.5 观测

P2 事件继续复用，并增加：

- 决策：`decision_now_perf`、`submit_begin_perf`、`submit_end_perf`、
  `inflight_count`、`oldest_inflight_seq`、`newest_inflight_seq`、
  `event_ready_last_poll`、`event_not_ready_last_poll`、
  `event_query_error_*`、`raw_predicted_finish`、
  `corrected_predicted_finish`、`remaining_gpu_old_ms`、
  `remaining_gpu_corrected_ms`、`remaining_gpu_used_ms`、
  `overdue_unfinished`、`correction_reason`、`deadline_source`、
  `deadline_rel_ms`、`predicted_decode_ms`、`slack_ms`、
  `selected_chunk`、`gpu_correction`。
- 完成：`completion_observed_perf`、`query_errors`、`event_ready`、
  `submit_begin_perf`、`submit_end_perf`、`predicted_finish_at_submit`、
  `legacy_predicted_finish_at_submit`。
- CPU 处理：新增 `p2_result`，记录 `batch_seq`、`process_begin_perf`、
  `process_end_perf`、`token_uids`、`p1_skip`、处理后的 Token pending 数。
- 原有 `v02_probe` 的 `token`、`process`、`sync` 时间仍保留；它们分别表示
  Token 发送前探针、CPU 开始处理结果和等待完成，不能混用为同一个时间。

`batch_seq` 贯穿 schedule、forward、p2_timing、p2_result 和 token 关联。
没有新增同步等待，只增加低成本的字段和每个处理批次一个 `p2_result`。

## 4. 离线回放与 CPU 交付诊断

`scripts/p3_2_replay.py` 在 P3.1 正式日志上做固定原始执行路径的回放：

- A：原始 `_p2_inflight` 虚拟完成时间；
- B：仅完成历史重新递推（`R_corr`）；
- C：原预测与完成校正保护（`max(R_old, R_corr)`，队列清空归零）。

回放只使用决策前已出现的 Event 观察、提交时的预测成本和 P2 候选行；
不能读取未来 `actual_ms` 来选择新 chunk。P3.1 没有
`decision_now_perf`，因此用 `schedule.t` 作为评估时刻，新 slack 是真实
决策时刻 slack 的上界；这会影响绝对数值，但不会把 4022 的风险误判掉。
回放是固定路径，不是闭环吞吐或 SLO 实验。

`scripts/p3_2_delivery.py` 独立输出 CPU 交付诊断：目标 Token 间隔、
`process` 开始时刻、以及用后续 Event 观察推导的 GPU 完成上界。它不改变
调度器，也不把“GPU 完成上界在 deadline 内而 CPU 开始处理已晚”解释成
可直接消除的违约比例。

## 5. 验证边界与当前结论

- CPU 单元测试覆盖 Fake Event、可控时钟、多批 P1 skip、实际耗时误差传播、
  队列清空重锚、Event 查询异常、EWMA 拒收、GPU 完成但 Token 未交付、
  多 UID deadline、overdue、starvation guard 和 A 原路径。
- P3.1 正式日志回放将 4022 的 256 Token 风险暴露出来，并将 5385 的
  已确认完成虚假积压清零；这回答的是机制正确性，不是真实性能改善。
- P3.1 360 个 Slack Episode 的 CPU 交付复核为：
  92160 个目标调度器 Token、91800 个间隔、627 个超过 50 ms、其中
  409 个 GPU 完成上界在 deadline 内而 CPU 开始处理结果已超时。
  4020→4023 案例的独立数字见实验报告。
- P3.2 的实时 GPU A/B/C 实验使用修复了增量触发逻辑的 P3.1 driver：
  A 原 Slack、B 修正 Slack、C Round Robin；不重跑 480 Episode，也不做
  参数搜索。

本阶段不预设修正一定超过 Round Robin。若 GPU 估计更准确而客户端 SLO
没有改善，剩余问题应优先拆成 CPU 交付延迟、Overlap 处理顺序、Decode
成本误差和剩余预算利用，不把多个变量混进当前修复。
