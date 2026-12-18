# P3.2：GPU 在途工作估计与预算校正实验记录

## 1. 范围与变量

本阶段只改变 Slack Stealing 的 GPU 在途工作估计、相关预算保护和 GPU
完成与 Token 交付的状态分离。调度主循环、Overlap、P1 `skip_output`、
EWMA 参数、候选集合、SLO 50 ms、margin 5 ms、最大可行分片、Decode
fallback、starvation guard 和成本历史控制不变。

代码基于 P3.1 提交
`f6d2ed6385fdfdb317bad42cf92f2f839e93df0d`，Mini-SGLang 固定
`9a91cfafe754aa85daee49998176275667eb58f2`。正式 GPU 实验使用：
RTX 3060 Laptop 6GB、Qwen3-0.6B BF16、目标 15/256、长请求 3000/1、
并发 2、SLO 50 ms、margin 5 ms。

GPU 分组：

- A：原 Slack，`retain_all`，`skip_output`，budget 4096；
- B：修正 Slack（实现保护性 `max(R_old, R_corr)`、overdue 保护、
  Token 独立跟踪），其余同 A；
- C：Round Robin，`skip_output`，budget 512。

每组 3 个独立 Repeat，每个 Repeat 连续 10 个 Episode；先短 Pilot 再正式。
不重跑 480 Episode，不做 SLO/margin/EWMA 参数搜索。

## 2. 独立复核原始案例

### 2.1 4022 的低估

`02_r00_C/scheduler.jsonl` Episode 16 中：

- 4013–4021 的实际 CUDA Event 耗时之和为 193.9999 ms；
- 4013 与 4022 的 `schedule.t` 差为 180.884803 ms，差额约
  13.1151 ms；
- 用后续 4022–4024 的实际耗时和 4024 的 Event 观察时刻推导的
  schedule.t 剩余上界约为 16.4220 ms。

原记录 `effective_now_rel_ms = 0`、`slack_ms = 34.1604`，选择了 256
Token（预测 24.5064 ms）。P3.2 回放在不读取 4022 未来 `actual_ms` 的
条件下，使用 4013–4020 已完成 Event 和 4021 的提交时预测，得到
`R_corr = 13.044 ms`，把可用 slack 降到 21.1161 ms，因此不再放行
256 Token。这里 13.044 与事后全部 actual 的 13.115 不同，原因是后者
使用了 4021 的 future actual；在线决策不能使用它。

上述 13.115/16.422 是独立事后验证范围；P3.1 没有
`decision_now_perf`，`schedule.t` 晚于策略读取 `now`，因此回放中的新
slack 是真实决策时刻 slack 的上界，真实风险只会更紧。

### 2.2 5385 的高估

`11_r02_B/scheduler.jsonl` Episode 21 中，5384 的完成观察
`p2_timing.t = 3635.262241412` 早于 5385 的
`schedule.t = 3635.264996512`，但原记录仍为
`effective_now_rel_ms = 16.9892`。回放在决策前看到该完成观察后将
`R = 0`，并把 128 改为 256；原 16.9892 ms 的虚拟积压来自已完成的
单 `_p2_inflight`。

### 2.3 4020→4023 的 CPU 交付

`02_r00_C` Episode 16 target UID 32：

- 前一个目标 Token 时间 1757.624285518，当前 Token
  1757.677848139，间隔 53.562621 ms；
- 当前 result 的 `process` 开始 1757.675941799，相对前一个 Token
  51.656281 ms；
- 4023 的 GPU 完成上界为 1757.671705722，相对前一个 Token
  47.420204 ms；下界约 44.11 ms；
- 4023 的 `p2_timing.t` 为 1757.677086687（52.801169 ms），它是
  CPU 查询/记录时间，不是 GPU 完成时间。

## 3. 机制实现与 CPU 测试

机制、状态机、Event 状态和 Token 交付独立性见
`docs/design/p3-2-gpu-work-correction.md`。核心文件：

- `scripts/p2_scheduler.py`：`GpuWorkTracker`、`TokenDeliveryTracker`、
  `plan_slack` 的保守保护、P2 观测和 `gpu_correction` 开关；
- `scripts/p3_3060.py`：P3.2 A/B/C 分组配置和 `--profile`；
- `tests/test_p3_2.py`、`tests/test_p3.py`：Fake Event、可控时钟、
  P1 skip、误差传播、队列清空、查询异常、EWMA 拒收、Token 未交付、
  overdue、starvation guard、A 原路径和 P3.2 分组测试。

本地通过 81 项测试（2 项 runtime 跳过）；3060 在正式运行前通过
78 项，正式运行后补入 replay 选择和控制线程尾批刷新回归测试，
最终同步后复核 81 项。测试覆盖
“预测完成但 Event 未完成”“Event 完成但预测时间在未来”“多个连续
P1 skipped Prefill”“已完成批次耗时误差向后续传播”“GPU 队列清空后
重新提交”“GPU 已完成但 Token 尚未交付”“多 UID deadline”“查询
异常”“EWMA 拒收不隐藏 GPU 完成”“deadline 边界”和“P1/Decode
fallback/starvation guard 语义”。

## 4. P3.1 正式日志离线回放

对 P3.1 最终 360 个 Slack Episode（A/B/C 共 12 个 run）做固定原始
执行路径回放；不使用未来 actual 选择新 chunk。回放结果在
`.local/returned/p3-3060-20261218T123134Z-formal/formal/p3_2_replay.json`。

离线标签：

- A：原始 `_p2_inflight` 虚拟完成时间；
- B：仅完成历史重新递推 `R_corr`；
- C：原队列预测链与完成校正保护 `max(R_old, R_corr)`（这也是实时 GPU
  B 的核心预算保护；“原始预测”使用队列生命周期链，而不是旧的单个
  inflight 值）。

6091 个决策的汇总：

| 指标 | 数量 |
| --- | ---: |
| 原始估计低于完成校正估计（低估） | 177 |
| 原始估计高于完成校正估计（高估） | 4027 |
| 差值在 0.05 ms 内 | 40 |
| 决策时 GPU 队列已全部完成 | 1847 |
| 队列已完成但原始估计仍占用预算 | 1240 |
| 预测完成已过期但 Event 未完成（overdue） | 105 |
| 旧策略危险放行 | 89 |
| B 与旧选择不同 | 3478 |
| C 与旧选择不同 | 2886 |
| B 选择更大分片 | 1855 |
| B 从 Prefill 减小/阻塞 | 89 |
| B 从 Decode 新放行 Prefill | 1534 |
| B 未变 Decode | 956 |
| C 选择更大分片 | 1732 |
| C 从 Prefill 减小/阻塞 | 89 |
| C 从 Decode 新放行 Prefill | 1065 |
| C 未变 Decode | 1425 |
| 原始剩余中位数 | 24.567 ms |
| 完成校正剩余中位数 | 6.627 ms |
| C slack 中位数 | 26.584 ms |
| C slack 最小/最大 | -21.010 / 181.704 ms |

具体案例：

| 案例 | 原始剩余 | 队列旧链 | R_corr | C slack | 原选择 | C 选择 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| C/02_r00_C ep16 4022 | 0.000 | 0.000 | 13.044 | 21.116 | 256 | 128 |
| B/11_r02_B ep21 5385 | 16.989 | 0.000 | 0.000 | 32.122 | 128 | 256 |
| A/07_r01_A ep16 4022 | 39.651 | 20.711 | 22.157 | 13.581 | decode | 64 |
| B/01_r00_B ep21 5385 | 113.304 | 0.000 | 0.000 | 148.463 | 256 | 2048 |

4022 的风险在决策前即可识别；5385 的已确认完成积压被清零。B 的仅
完成重推更乐观，C 保留队列原预测与完成校正的最大值，因此 C 对
“已完成旧单 inflight 估计”更保守。离线回放不是闭环吞吐/SLO 结果，
也不能直接外推真实性能。

## 5. CPU 交付诊断

`scripts/p3_2_delivery.py` 对 P3.1 360 个 Slack Episode 独立复核，结果在
`.local/returned/p3-3060-20261218T123134Z-formal/formal/p3_2_delivery.json`：

- 目标调度器 Token：92160；
- 目标 Token 间隔：91800；
- 间隔超过 50 ms：627；
- 同时满足 GPU 完成上界不超过 deadline、CPU 开始处理结果已超过
  deadline：409。

409/627 是离线可构造的“GPU 上界内、CPU 处理已晚”子集，不是可以直接
消除的违约比例；GPU 上界使用后续 Event 观察，CPU 开始时刻使用
`process` 事件。4023 的 53.56/47.42/51.66 ms 已单独复核。该现象说明
剩余违约中有明显的 CPU 交付成分，但 P3.2 没有修改 Overlap 主循环，
因此本阶段不会声称修复了这一层。

## 6. 必要 GPU 验证

### 6.1 Pilot 与失败记录

第一次 P3.2 Pilot（`p3_2-3060-20261218T165353Z-pilot`）的 A 组在成本
控制确认阶段失败：
`RuntimeError: control restored mismatch: [] != ['prefill', 'decode']`。
原因是 P3.1 driver 仍按旧 group 名称把 A 组期待为 `reset_all`，而 P3.2
A/B 使用 `retain_all`。这是实验 driver 校验错误，不是 P3.2 调度机制
错误；已改为按 `item["retention"]` 推导期待值并增加回归测试，随后
重新部署运行。该失败 Pilot 不进入结果统计。

第二次 Pilot（`p3_2-3060-20261218T165653Z-pilot`）用于检查正确性、
增量触发、计时观测和 A/B 修正是否实际生效；正式实验在其后运行。

Pilot 结果：

- 3 组各 3 Episode，target correctness 通过，cleanup 3/3；长请求
  1 Token 客户端文本在 Episode 1 与基线不同，不能由当前证据归因为
  P3.2 GPU 估计。
- 触发观察延迟中位数 A 6.4 ms、B 8.9 ms，长请求开始时目标约 3 个
  scheduler Token；P3.1 最终正式运行约 123.8 ms 的从头重扫漂移已由
  driver 增量读取消除，P3.2 触发点可比。
- A/B/C 的 target 最大内容间隔中位数分别约 68.1/70.0/49.7 ms，
  长请求 TTFT 约 350/311/270 ms，请求级 goodput 约 0/0/40.7 TPS，
  aggregate TPS 约 55.7/60.6/61.6。
- A/B 的 1600 个决策中，保守保护下的估计误差审计为：A 确定低估
  28、确定高估 122；B 确定低估 19、确定高估 15。A 的 overdue
  有效放行 0（检测 2），B 的有效 overdue 5；A/B 危险放行分别
  5/4。B 的 GPU 估计明显减少高估，但 3 Episode 不足以证明客户端 SLO
  或 goodput 改善。
- A/B 的目标调度器 Token 间隔各 765 个，其中 >50 ms 各 9 个；
  符合“GPU 上界在 deadline 内而 CPU 开始已晚”的分别 6/5 个。

Pilot 只用于确认正确性和观测可靠，不作为最终性能结论；C 的 3 Episode
数据已经显示 Round Robin 在 target 流上更强，正式实验保留该负结果。

### 6.2 正式结果

正式实验：`p3_2-3060-20261218T170133Z-formal`，9/9 run done，
A/B/C × 3 Repeat × 10 Episode = 90 Episode。本地回传路径：
`.local/returned/p3_2-3060-20261218T170133Z-formal/formal/`；3060：
`/mnt/f/llxxll/AgentServe/results/p3_2-3060-20261218T170133Z-formal/formal/`。
代码基线 `f6d2ed6`，正式运行的是 `AGENTSERVE_SLACK_GPU_CORRECTION`
的 P3.2 运行期版本（9 个 `spec.json` 的 p2_scheduler.py SHA256
为 `8046edfc...`）。正式运行后按审核意见补充了 `__all__` 导出和
“调度器空闲时刷新尾批 GPU Event”的控制线程修复；该修复只影响
episode 结束控制路径，不改变调度决策、预算公式或 GPU 查询时机，
因此正式数据保留、无需重跑。最终工作树 p2_scheduler.py SHA256
为 `64284bd2...`，差异副本见
`.local/codex-review/p3_2-3060-20261218T170133Z-formal/formal-runtime-vs-current.diff`。
审查通过后按仓库规范提交。

正确性：target correctness 通过，target scheduler token ID/
shortfall/文本跨组一致，cleanup 9/9；长请求 1 Token 本次无 BF16
文本差异。Pilot 的 Episode 1 长请求差异单列，未进入正式统计。
`06_r02_C/scheduler.jsonl` 第 1744 行存在一条坏行，JSONL 读取跳过
并在该 run 的 `run.json` 记录；目标 Token、跨组正确性和核心性能
证据完整。

触发与观测：A/B/C 的 `trigger_observation_delay` 中位数约
7–10 ms，长请求开始时目标约 3 个 scheduler Token；P3.1 最终正式运行
约 123.8 ms 的重扫漂移没有复发。B 组的
`gpu_correction=true`、`overdue_unfinished`、`deadline_source`
字段均实际出现，说明修正路径生效。

系统指标（A/B/C × 3 Repeat × 10 Episode；period 窗口为 initial/
learning，未设置 late）：

| group | target content max gap (initial/learning ms) | request-level SLO pass 均值 (3 repeats) | request goodput (initial/learning TPS) | long TTFT (initial/learning ms) | aggregate TPS (initial/learning) |
| --- | --- | ---: | --- | --- | --- |
| A | 54.86 / 63.82 | 0.200 (0.3/0.2/0.1) | 9.83 / 10.15 | 316.9 / 385.3 | 54.29 / 51.14 |
| B | 71.46 / 63.94 | 0.067 (0.0/0.1/0.1) | 0.00 / 0.00 | 383.4 / 380.2 | 54.63 / 54.93 |
| C | 47.47 / 49.67 | 0.567 (0.8/0.3/0.6) | 39.42 / 38.13 | 260.5 / 268.4 | 64.13 / 64.05 |

补充：

- target scheduler token 间隔的 per-run 最大值中位数 A/B/C 约
  83/96/58 ms；A 有一次 304 ms 的极值，因此仅看单次最大值不能
  代表中位表现。
- Prefill：A/B 的 P2 Prefill 决策约 12.6/13.6 次/Episode，C 为
  Round Robin；长请求 Prefill 分片数约 11.6/12.6/6.0，平均分片
  约 280/247/500 Token。B 更常切小片，C 片更大。forced prefill
  A/B/C 均为 0。
- 调度 CPU 开销：P2 `policy_ms` 中位数 A/B 约 0.044/0.045 ms，
  C Round Robin 约 0.006 ms；B 相对 A 的增量很小，A/B 都包含
  P3.2 跟踪插桩。
- 9/9 cleanup released；validation errors/warnings 0。

GPU 估计审计（离线事件上下界；A/B 共 16088 个决策）：

| group | decisions | definite underestimate | definite overestimate | within bounds | overdue detected/effective | dangerous non-forced | risky non-forced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 8029 | 152 | 1706 | 6171 | 11 / 0 | 25 | 34 |
| B | 8059 | 200 | 163 | 7696 | 19 / 19 | 37 | 54 |

`dangerous` 用实际剩余时间下界（即最宽松预算）判断，超过则为确定
危险；`risky` 用实际剩余时间上界（最严格预算）判断，属于可能危险。

该审计的结论是混合的：B 把“确定高估”从 1706 降到 163，明显
减少了已完成/旧预测的虚假积压；但 B 的确定低估从 152 增到 200，
overdue 检测到 19 次，其中 10 次没有待处理 Prefill（no_prefill），
9 次进入 `gpu_overdue_unfinished` 保护分支，7 次原本存在预算可行
候选。按上述事件上下界判定的 dangerous/risky 非强制放行反而增加
（25→37、34→54）。B 的目标 SLO 与请求级
goodput 也没有改善，反而低于 A 和 C。因此“估计更不保守”不等于
“预算更可靠”；B 允许了更多 Prefill 和更小分片，但没有转化为
目标流收益。

CPU 交付对比（A/B，60 Episode）：

- 目标调度器 Token 15360、间隔 15300；
- 超过 50 ms 的间隔 200；
- GPU 完成上界在 deadline 内而 CPU 开始处理已晚 128
  （A/B 分别 58/70）；
- 与 P3.1 360 个 Slack Episode 的 409/627（约 65%）同一方向：
  GPU 执行与 CPU 处理/交付延迟分离仍然是主要剩余因素。

## 7. 最终回答五个问题

1. **原来的 GPU 在途工作估计有哪些缺陷？**
   - 单个 `_p2_inflight` 被最新批次覆盖；P1 `skip_output` 和
     Overlap 会同时留下多个未完成 GPU 批次。
   - `predicted_gpu_finish` 只用历史预测递推；已完成 Event 的
     `actual_ms` 主要进入 EWMA，没有更新当前队列的完成状态。
   - 预计完成已过但 `query(False)` 时，原路径把 GPU 剩余时间当成 0
     （4022）。
   - Event 已确认完成后，旧预测仍占用预算（5385）。
   - GPU Event 完成与 Token 已交付是不同状态；旧 token_eta 在 GPU
     完成后仍可能延后 deadline；多 UID/多批次的 deadline 缺少统一
     队列视图。
   - 查询异常被当成普通未完成，没有与 `False`/`True` 分开；队列
     清空后的历史预测没有显式重锚。

2. **修改后是否消除了已确认的错误状态？**
   机制上已消除：显式保留全部未完成批次；完成 Event 更新 `L`；
   队列清空归零；overdue 在 Decode 可运行时阻止普通 Prefill；
   query 异常单独记录；GPU 完成与 Token 交付分开。79→81 项 CPU
   测试、P3.1 离线回放、P3.2 Pilot/正式日志中的
   `gpu_correction/overdue/remaining` 字段都能复核。4022 在决策前
   的 `R_corr` 足以把 256 改为 128；5385 的已确认完成积压被清零。
   仍需保留的限制：`L` 是完成下界，不是 GPU 精确完成时刻；
   预测误差仍存在；本轮没有修改 CPU 交付和 Overlap 顺序。

3. **更准确的时间预算是否改善了分片选择？**
   预算确实改变了分片选择：P3.1 日志回放中 C 策略改变 2886/6091
   个决策，4022 从 256 改为 128，5385 从 128 改为 256；正式 B
   的 Prefill 决策更多、平均长请求分片更小。但“更准确”是双向的：
   B 减少虚假高估的同时增加了一些确定低估和 dangerous/risky 放行，
   目标 SLO/goodput 没有改善。因此不能把选择变化等同于选择质量
   改善。

4. **目标流 SLO、长请求 TTFT 与 goodput 是否改善？**
   没有观察到 B 相对 A 的稳定改善：B 的 target content max gap
   在 initial/learning 为 71.46/63.94 ms（A 54.86/63.82），请求级
   SLO 通过均值 0.067（A 0.200），请求级 goodput 0.00/0.00（A
   9.83/10.15），长请求 TTFT 383.4/380.2 ms（A 316.9/385.3）。
   C Round Robin 在这 90 Episode 中最好：target gap 47.47/49.67，
   SLO 0.567，request goodput 39.42/38.13，长 TTFT 260.5/268.4。
   B 的 aggregate TPS 略高于 A（54.6/54.9 vs 54.3/51.1），但不能
   替代请求级 SLO/goodput 结论。负结果保留。

5. **剩余违约中有多少表现为 CPU 交付延迟，是否值得下一阶段单独研究？**
   P3.1 360 个 Slack Episode 的 91800 个目标 Token 间隔中，627 个
   超过 50 ms，其中 409 个（65.2%）满足 GPU 完成上界在 deadline 内
   而 CPU 开始处理结果已超时；4023 的具体间隔为 53.56 ms、GPU
   上界 47.42 ms、CPU 开始 51.66 ms。P3.2 正式 A/B 的 15300 个
   间隔中 200 个超时，128 个（64.0%）属于同类。这个统计是离线
   可构造子集，不能解释为可直接消除的违约比例，也不是全部剩余
   违约；但它足以支持把 CPU 交付/Overlap 处理顺序作为下一阶段的
   独立科学问题，而不再混入 GPU 估计变量。

## 8. 运行与结果文件

- P3.1 原始正式结果：
  `.local/returned/p3-3060-20261218T123134Z-formal/formal/`
- P3.1 离线回放：
  `.local/returned/p3-3060-20261218T123134Z-formal/formal/p3_2_replay.json`
- P3.1 CPU 交付诊断：
  `.local/returned/p3-3060-20261218T123134Z-formal/formal/p3_2_delivery.json`
- P3.2 正式结果：
  `.local/returned/p3_2-3060-20261218T170133Z-formal/formal/`
  含 `analysis.json`、`analysis.md`、`p3_2_gpu_analysis.json`、
  `p3_2_delivery.json` 和原始 `scheduler.jsonl`。
- P3.2 Pilot：
  `.local/returned/p3_2-3060-20261218T165653Z-pilot/pilot/`
- 运行期版本差异证据：
  `.local/codex-review/p3_2-3060-20261218T170133Z-formal/runtime-hash-evidence.md`
- Codex 审核对话：
  `.local/codex-review/p3_2-3060-20261218T170133Z-formal/conversation.md`
  （首轮需要修改：运行版本哈希证据、控制线程尾批刷新；复审通过）。
- 3060：
  `/mnt/f/llxxll/AgentServe/results/p3_2-3060-20261218T170133Z-formal/formal/`

## 9. 结论边界

当前已经确认的机制事实是：

- 多个未完成 GPU 批次不再被单个 `_p2_inflight` 覆盖；
- 已确认完成的队列会释放虚拟积压；
- 预测完成但 Event 未完成会保留剩余工作，并在 overdue 时阻止普通
  Prefill；
- GPU Event 完成不等于 Token 已交付；
- 新增观测不需要新增同步等待。

正式 A/B/C 结果已纳入第 6.2 节：GPU 估计的虚假高估显著减少，但 B
没有带来目标 SLO/goodput 改善，并增加了按事件下界判定的危险放行；
C Round Robin 在本批 90 Episode 上更好。剩余 CPU 交付延迟是下一阶段
需要单列研究的问题，不把本阶段修正宣称为端到端性能修复。
