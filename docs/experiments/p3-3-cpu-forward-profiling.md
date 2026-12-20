# P3.3：CPU Forward 开销来源与 CPU-GPU 异步执行机制分析

## 1. 范围与结论摘要

本轮只解释 P3.2 已观察到的 CPU Forward 开销，不实现优化。Mini-SGLang 固定为
`9a91cfafe754aa85daee49998176275667eb58f2`，工作树基线为
`4f5cc4f07f70faa4d0177457f90074b101a32794`；未改调度策略、Slack 预算、
Overlap 顺序、P1 语义或上游源码。诊断用运行期包装默认关闭，仅在显式环境变量
或独立脚本中启用。

实验设备仍是 RTX 3060 Laptop 6GB，GPU UUID
`GPU-04706616-3035-ff39-f6af-bb619e2a078e`；Windows 宿主机 + WSL2 Ubuntu，
Qwen3-0.6B BF16，PyTorch 2.9.0+cu128，FlashInfer 0.5.3，`nvcc`/CUDA toolkit 12.6，
驱动 592.00，CUDA Graph 关闭，P1 `skip_output`，并发 2。不把 3060 与 4090
的数据拼接；以下 GPU 数据全部来自上述 3060。

主要发现如下，详细证据和边界见各节。

1. 约 11.5 ms 是 **CPU 提交路径的墙钟时间**，不是纯 Python 时间、纯 CPU 核心
   计算时间，也不是纯 GPU Kernel 时间。对正常微基准样本，wall time 与调度线程
   CPU time 几乎相等；主要耗时发生在 28 层 eager Qwen3 trunk 的调用路径内。
   常规样本首层 FlashInfer 初始化（同步+plan）约 0.2–0.7 ms，但真实服务中
   少数最终 Prefill 的该初始化 span 为约 11–12 ms，是一条可区分的
   长尾路径（见 4.2 节）；该 span 未单独拆出 synchronize 的等待时长。
2. 64 Token 的一个预热后 Forward 在实际 Trace 中发射 **366 个 Kernel**。它高于
   只数主算子的 338 下界，原因是每层 FlashInfer prefill attention 另有 1 个
   merge-states kernel，共多 28 个。512 Token Trace 则是 **338 个 Kernel**：没有
   merge-states，但每个 GEMM 的 tile 选择改变。**层数和主要算子调用数固定成立，
   二进制 Kernel 数严格固定不成立**。线上 P3.2 的 CPU Forward 中位数仍接近常数，
   而 GPU Event 从 8.49 ms 增至 37.27 ms。
3. 小 Prefill 不是“GPU 已做完、CPU 干等”的简单图景：以 64 Token、GPU 已排空
   的干净微基准为参照，CPU Forward 约 11.9–12.6 ms，而 profiler 下 366 个
   Kernel 的执行时间合计约 7.15–7.42 ms（Profiler 本身有扰动，不能把这个和
   未插桩值直接相减）。到了 512 Token，未插桩 GPU Event 约 37–40 ms，干净
   微基准 CPU Forward 约 12.08–12.62 ms，瓶颈明显转向 GPU 执行。
4. 20–40 ms 长尾不能由同一个原因解释。两次同配置服务采集中，531/538 个正式
   Forward 分别有 37/196 个超过 20 ms。第一次的 37 个包括 34 个
   `inflight_count=0`、FI 仍 <0.7 ms 的 Decode，2 个 FI 初始化 span 为 11–12 ms 的最终
   Prefill，1 个 FI 正常但 trunk 变慢的中间 Prefill；第二次所有 FI≤1.11 ms，
   却出现 196 个整体变慢的 Forward。这既显示两种长尾机制，也显示强烈的
   整轮时间性漂移。存在**没有可确认在途 GPU 工作也变慢**的案例（844/845），
   也存在 `inflight_count=2` 时 CPU p50 升高的关联；但
   `inflight_count` 不是 CUDA driver 队列深度，单批前序工作在微基准里没有造成
   稳定、同向的 CPU 增幅。OS 抢占没有得到支持：实测慢样本的 wall 与线程 CPU
   仍几乎相等，但线程 CPU 也会计入 CUDA driver 的忙等，因此不能据此排除驱动
   内部阻塞。
5. P3.2 中 200 个超过 50 ms 的目标 Token 间隔里，按“完成 Event 在 deadline 前
   已由 CPU 观察到、下一次调度决策晚于该观察、结果处理晚于 deadline”的实时
   口径可复现 **91** 个；按“事后 GPU 完成上界在 deadline 内、结果处理已晚”的
   另一口径得到 **128** 个。两者定义不同，不能混用，也都不是可直接消除的违约
   比例。91 个案例中 73 个的下一次调度批次是 Prefill；该批 Forward 的 p50 约
   12.05 ms、p90 约 39.37 ms。案例 842→844 的 55.66 ms 间隔确实跨过一次
   128 Token Prefill 845 的 CPU Forward，但 845 本身不产生目标 UID 8 的 Token。

## 2. 计时语义与真实调用链

### 2.1 一次 Overlap 迭代的定义

固定源码中的顺序是：

```text
Scheduler.overlap_loop
  → receive_msg
  → SlackStealingMixin._select_next_batch
      → plan_slack / GpuWorkTracker 决策
      → _prepare_batch（token_pool 索引、positions、page table、FlashInfer metadata）
  → engine.stream.wait_stream(scheduler.stream)
  → v02_probe.forward 开始计时
      → SlackStealingMixin._p2_forward_impl
          → 预测与成本表查询，创建/记录 start Event
          → P1Scheduler._forward
              → token_pool[input_mapping]
              → P1Engine.forward_batch
                  → Context.forward_batch
                  → Qwen3Model.forward
                      → embedding
                      → 28 × Qwen3DecoderLayer.forward
                      → final fused_add_rmsnorm
                  → P1 done Event.record、req.complete_one()
              → decode_manager.filter_reqs
          → 记录 end Event、保存 submit_begin/end 与待查 timing
      → v02_probe 记录 forward.dt（此时输出探针记录尚未写入）
  → _process_last_data(上一批)
      → 原版等待上一批 copy_done，或 P1 skip 的 done Event
      → token 回传/缓存操作
```

实际继承关系是 `ProbeScheduler → SlackStealingMixin → P1Scheduler → Scheduler`。
P1 `skip_output` 合格条件是 overlap 开启、纯未完成 chunked Prefill、全部 greedy、
模型支持 hidden-only。该路径绕过 LM head、sampling、GPU→CPU token 拷贝和
`copy_done.synchronize()`，但仍执行 embedding、28 层 trunk、KV 写入、final norm。

### 2.2 六类容易混淆的时间

| 名称 | 本轮含义 | 不包含或不能推断 |
| --- | --- | --- |
| `forward.dt` | `v02_probe` 在 `scheduler._forward` 调用前后的 `perf_counter` 差；单位秒，P3.2 数值约 0.011 s | 不含 `_prepare_batch`、`wait_stream`、上一批 `_process_last_data` 或本次 forward JSONL 写入。含 Python、PyTorch Dispatcher、CUDA API、可能的隐式阻塞与 OS 调度 |
| `submit_end - submit_begin` | P2 在 `_p2_forward_impl` 内记录的墙钟子区间 | 与 `forward.dt` 重叠；`forward.dt - submit` 只覆盖 P2 外层记录与 tracker 等，不能解释成模型计算 |
| 线程 CPU 时间 | `time.thread_time_ns()` 在线程内计费的时间 | 正常样本约等于 wall；包括 CUDA driver 在本线程执行的 CPU 时间，不等于“Python 时间”，也不能把 wall−thread 直接等同 GPU 等待 |
| CUDA Runtime API 时间 | Nsight/PyTorch Profiler 记录的 `cudaLaunchKernel` 等调用持续时间 | 异步 launch 的 API 返回不代表 GPU 完成；CUPTI 记录本身也有开销 |
| `actual_ms` | 同 stream 上 P2 start/end CUDA Event 的 GPU 时间戳差 | **不包含 start Event 时间戳之前的前序排队**（Event 到该点才计时）；包含 start→end 间本批执行、GPU 等 CPU 后续发射的空隙以及设备拷贝；不是 Kernel 时长之和，也不是 GPU 精确完成墙钟 |
| `p2_timing.t` | CPU 在 `end.query()` 成功的轮询中读到完成的时刻 | 是观察时刻，不是 GPU 实际完成时刻 |

`p2_timing.submit_begin_perf + actual_ms` 混合了主机提交时刻和设备 Event 时长；
`start Event` 实际执行时刻不早于 submit_begin，所以该和是完成时刻的近似下界，
不是完成上界。它只用于估计在途工作，不是 driver 的 `actual queue depth`。

### 2.3 静态算子、真实 Kernel 与同步点

对 Qwen3-0.6B、TP=1、BF16、page size 1，每层静态主路径是：

- 1 个 input fused-add RMSNorm；
- 1 个 QKV GEMM；
- Q/K 各 1 个 RMSNorm；
- 1 个 Q/K RoPE；
- 1 个 KV store JIT kernel；
- 1 个 FlashInfer paged prefill attention；
- 1 个 O projection GEMM；
- 1 个 post-attention fused-add RMSNorm；
- 1 个 gate/up GEMM、1 个 SiLU-and-mul、1 个 down GEMM。

即每层 12 个逻辑算子、4 个 GEMM、7 个 FlashInfer 调用和 1 个自有 JIT 调用。
28 层加 embedding 和 final norm 的**静态名义下界**是 338 次主 Kernel；只数逻辑
调用会漏掉 FlashInfer prefill 的内部 merge-states kernel，也会漏掉 GEMM tile
选择造成的同名重复。PyTorch Trace 在实际预热后 64 Token Forward 中记录
**366 个 Kernel**：每层额外 1 个
`PersistentVariableLengthMergeStatesKernel`，28 层共 28 个；微基准的 input
gather 在 marker 外完成，不计入 366。实际命名计数为：

- 112 个 GEMM（4/层）；
- 56 个 QK RMSNorm、56 个 fused-add RMSNorm；
- 28 个 RoPE、28 个 store_kv、28 个 prefill attention、28 个 merge-states；
- 28 个 SiLU-and-mul；
- 1 个 embedding、1 个 final norm；
- 总计 366。

同一微基准的 512 Token Trace 则恰好是 **338 个 Kernel**：56 个
`QKRMSNorm`、56 个 `FusedAddRMSNorm`、28 个 RoPE、28 个 store、28 个
prefill attention、28 个 SiLU-mul、1 个 embedding、1 个 final norm，以及
112 个 GEMM；这里 **没有** `PersistentVariableLengthMergeStatesKernel`。
512 Token 时 4 个 GEMM 中有两个使用同一 Kernel 名称（例如
`ampere_bf16_s1688gemm_bf16_128x128_...` 共 56 次），64 Token 使用另一组
tile 名称。因此不能把 64 Token 的 366 泛化为所有 shape 的固定 Kernel 数；
可确认的是 28 层、12 个主要逻辑算子和约 338–366 次 Kernel launch 同量级。
这也是一个对 H1 的反面约束：Token 变化会改变库内部 Kernel 选择，CPU 固定
时长并非因为命令流逐字相同。

`skip_output` 热路径中**不存在** `.item()`、token D2H、同步内存拷贝或依赖 GPU
数值的 Python 控制流。P1 在 `P1Engine.forward_batch` 创建 `done_event` 并
`record(self.stream)`，不等待；`_process_last_data` 用 `scheduler.stream.wait_event`
建立设备依赖。明确的主机等待只有 FlashInfer `_initialize_metadata_once` 中的
`self.last_event.synchronize()`：每个 batch 的首次 attention 规划前调用一次，
保护共享 pinned staging buffer；后续 27 层因 `initialized` 为真而跳过。
`engine.stream.wait_stream(scheduler.stream)` 位于 `forward.dt` 之外，是 GPU
流依赖，不等于 CPU 等待。临时输出需要 allocator 分配，但 trace 中预热后的
分配主要来自缓存分配器复用，不能把每次 `torch.empty` 当成 `cudaMalloc`。

## 3. P3.2 正式数据独立复核

输入为 `.local/returned/p3_2-3060-20261218T170133Z-formal/formal/` 的 9 个 run。
新分析脚本只读取 `scheduler.jsonl` 与 `run.json`，没有启动 GPU，输出至
`.local/p3_3-offline-20261220/`，含完整逐批表、SHA256 manifest 与 Markdown。

- 读取 177,539 条有效 JSON object；1 条坏 JSONL 行在
  `06_r02_C/scheduler.jsonl`，跳过并在输入摘要中计数，不填补。
- schedule→forward 以流式顺序配对 24,142 个；有效 CUDA timing 16,208 个；
  RoundRobin 的 7,971 个 schedule 没有唯一 P3.2 timing 或 p2_result，因此不把
  缺失填为 0，也不参与 91/128 的交付分母。
- formal Episode 的严格样本为 23,767 个；其中 B 组中间 Prefill（`episode_id`
  非空、`phase=prefill`、`p1_skip=true`、Token 数恰为 64/128/256/512）349 个。
- 本轮“中间”按 `p1_skip=true` 识别；不能用前缀缓存命中数或预算 bucket 猜。

### 3.1 B 组中间 Prefill 结果

所有数值为 ms；分位数用 `(n-1)q` 线性插值，因此与某些工具/版本的 p90 舍入
可能不同。**p50、样本量、配对与 Event 顺序均可精确复核**；任务给出的 p90 在
64/512 组与这里的线性插值不相等（128/256 组接近），原报告的 p90 口径不能在
现有日志上唯一恢复，不能把差异归因为数据处理而隐去。

| Token | n | Forward p50 | p90 | p95 | max | Event p50 | Forward−submit 中位差 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 59 | 11.464 | 27.125 | 32.782 | 37.987 | 8.487 | 0.040 |
| 128 | 64 | 11.750 | 22.179 | 23.048 | 29.681 | 11.940 | 0.042 |
| 256 | 180 | 11.748 | 21.718 | 26.320 | 43.704 | 23.697 | 0.041 |
| 512 | 46 | 11.452 | 18.307 | 19.695 | 30.836 | 37.267 | 0.039 |

与任务摘录的偏差仅出现在部分尾部分位数；p50 分别复现为
11.464208/11.750318/11.748387/11.452206 ms，合并的
`forward.dt−(submit_end−submit_begin)` 中位数为 0.0407 ms，任务所述“约
0.041 ms”成立。四组 Forward−submit 差值都很小，说明**在这条 P1 skip 路径里，
11 ms 主要位于 `submit_begin..submit_end` 覆盖的实际 forward 调用链内**，不是
监控器记录 `forward.dt` 本身或外层 P2 记账造成。Submit 区间与 forward 是嵌套
关系，不能相加。

循环计时分解的中位数（全部 B 中间 Prefill）：

- 决策时刻到 `submit_begin`：约 1.6–2.1 ms，即 `_prepare_batch` 和 P2 预测等
  位于 `forward.dt` 之外但在一次迭代关键路径上；这也是 Slack 仅看 GPU 时间时
  容易漏掉的 CPU 预算。
- `submit_begin..submit_end`：与 Forward 几乎相同（差约 0.04 ms）。
- `submit_end` 到 forward 探针返回：约 0.021 ms。
- 调度器 `_process_last_data` 的 `sync.dt` 只代表上一批处理包装，不在本次
  forward 11 ms 内；P1 skip 时它没有 token D2H 同步。

### 3.2 按组、阶段与调度状态

- 全 formal 的 Forward p50：A（原 Slack）11.063 ms，B（修正 Slack）11.253 ms，
  C（RoundRobin）10.482 ms；C 无 P3.2 timing，Event 统计缺失，不能把它的
  `actual_ms` 当作 0 或与 A/B 的 Event 做同口径比较。
- 全部正式记录：Forward p50 10.928 ms，p90 19.567，p95 24.976，max 54.411；
  Event p50 11.926，p90 22.985，p95 27.406，共 16,088 个有效样本。
- `inflight_count=0`：Forward p50 11.151、p90 20.553（n=15,212）；
  `inflight_count=1`：p50 11.168、p90 15.840（n=711）；
  `inflight_count=2`：p50 15.649、p90 29.336（n=165）。
  这表明高 inflight 与较长 CPU Forward 有描述性关联，但不是单调因果：0 和 1
  的中位数接近，且中间 Prefill 分组里 64/128 Token 的 `inflight=0` 样本反而
  更慢（见下）。`inflight_count` 是调度器观测值，P1 skip 时多个 GPU Event
  未完成才会到 2，底层 CUDA driver 队列另有多个 Runtime/Driver 操作未完成。
- B 中间 Prefill 按 inflight 的 Forward p50：64 Token 为 13.950（0）/11.351
  （1）/33.178（2）；128 为 20.019/11.520/26.075；256 为 12.061/11.498/16.017；
  512 为 11.316/11.490/17.565。64/128 的低 inflight 组更慢，说明**组别、Episode
  起点、上下文/缓存与时间性热状态混杂**；不能仅据此断言“前序 GPU 工作导致 CPU
  调度变慢”。256/512 的 inflight=2 升高则与反压假说相容，需要时间线确认。
- 中间 Prefill 的 Spearman：Forward 对 Token 数 ρ=0.071、context ρ=0.080、
  `inflight_count` ρ=0.052、离线前序工作下界 ρ≈−0.0045；Event 对 Token 数
  ρ=0.841、context ρ=−0.106。相关只是单变量描述，不能作为因果证明；尤其
  offline prior work 使用未来 `actual_ms`，不是在线可用信息。
- 离线前序工作下界（16,088 个有唯一 timing 的行；RoundRobin 保持缺失而非 0）
  的中位数和 p90 为 0，最大 42.94 ms；没有样本 lower > upper（容差 1e−6），
  也没有“lower 晚于自身 completion observation”的记录。基础情况下绝大多数
  提交前已被观察为排空，这反对“稳定 11 ms 主要由持续 GPU 积压造成”。

### 3.3 844/845 案例（01_r00_B Episode 4，UID 8）

| 事件 | 批次 | 相对上一目标 Token 的 ms | 说明 |
| --- | ---: | ---: | --- |
| 上一目标 Token | 842 | 0.000 | `token.t=716.900068468` |
| Decode 844 提交/返回 | 844 | 3.456 / 26.789 | `forward.dt=22.792 ms`，自身 `actual_ms=22.627 ms` |
| CPU 观察到 844 Event 完成 | 844 | 28.309 | `completion_observed_perf=716.928377568`，这是观察时刻 |
| 下一轮调度决策 | 845 | ~29.7 | Prefill 128 Token，决策时 `inflight_count=0`、`all_gpu_complete=true` |
| Prefill 845 的 CPU Forward | 845 | 30.984→54.062 | `forward.dt=22.643 ms`，`actual_ms=22.555 ms` |
| 处理 844 的结果 | 844 | 54.610 | 进入 `_process_last_data` |
| 当前目标 Token 发出 | 844 | 55.660 | 842→844 间隔 55.660 ms |

844 是 Decode，845 是长请求的中间 Prefill，845 的 `token_uids=[]`；844 后下一
个 UID 8 Token 实际属于 847，并不是 845。该案例说明 CPU 在 28.3 ms 就能确认
目标 Decode 的 GPU 工作完成，但随后提交 845 的 22.6 ms Forward，Overlap 循环
直到其返回才处理上一批 844 的结果，延迟最终交付。这是一个**明确的 CPU 队头
延迟机制**，但 55.66 ms 中还有调度、CPU 处理和传输等部分，不能全归给 845；
也不能声称只要把 845 移开就必然消除全部违约。另一个重要事实是 845 的 Event
从 11.94 ms 的中位胖到 22.555 ms，且 CPU Forward 同时约 22.643 ms；两者同时
变慢，不能用“CPU 与 GPU 完全解耦”解释。

### 3.4 两个不同的延迟交付口径

- **91（实时观察子集）**：目标 Token 间隔 >50 ms；当前目标 Token 所属批次的
  `completion_observed_perf <= 上一 Token + 50 ms`；当前批次之后首个有
  `batch_seq` 的 schedule 的 `decision_now_perf > completion_observed_perf`；
  该批次的结果处理探针 `process.t > 上一 Token + 50 ms`。9 个 run 分布为
  8/14/19/18/20/12（按 run 排序），合计 91；91 个中下一 schedule 为 Prefill
  的有 73 个、Decode 18 个。下一 schedule 的确认到决策延迟中位仅约 1.30 ms，
  说明“观察后拖很久才决策”并不普遍；主要可见区间是随后 CPU 的提交/Forward。
   `completion_observed_perf` 是查询返回 True 的时间点，`p2_timing.t` 更晚
   （发生在 JSONL 记录阶段）。独立用更保守的 `p2_timing.t` 作确认时刻复算，
   91 仍为 91；128 口径不使用确认时间，保持 128。本节保留更贴近查询语义的
   observation 字段作为主口径。
- **128（事后 GPU 上界子集）**：从未来 CUDA Event 观察时刻和后续 Event 时长
  离线反推当前批完成上界，只要求该上界 <= deadline 且 `process.t > deadline`，
  共 128（A/B 60 Episode 中的 200 个超时间隔里）。91 与 128 不是同一筛选，
  前者要求“实时已观察”，后者依赖事后上界；128 也不能直接解释为可消除。

## 4. 低干扰分段计时与受控微基准

### 4.1 仪器和扰动边界

`p3_3_profile.py` 用 `perf_counter_ns` 和 `thread_time_ns` 包住已有界面的
调用，默认关闭；不新增同步、不读 GPU 张量。档位 `stages` 记录 P2 Forward 外层、
engine 调用、model trunk、FlashInfer plan、token_pool 索引、filter_reqs；
`layers` 再加 28 层 timer；`ops` 再加层内算子。P33 的最外层 `p33.forward_outer_v02`
位于原 v02 forward 计时之外，既包含 v02/JSONL 记录，也包含外层插桩自身；
**不能将它和原始 `forward.dt` 混为同一个定义**。所有 Span 的时间戳在同一个
服务进程内，用时间排序连接，不能用 P3.2 的 CPU `perf_counter` 与独立微基准的
时间相减。

真实服务默认用 SIGTERM 结束进程组，不能依赖 Python finally；因此诊断模式另设
内存缓冲、每 64 次 Forward 检查一次控制文件、由驱动程序请求原子快照。
该检查只在诊断运行开启，正常服务没有此文件检查；快照写盘在 Forward 返回后
进行。正常配置与诊断配置分开报告，不能把分段服务运行当做无插桩正式 baseline。

独立微基准直接复用真实 `P1Engine`、Qwen3 trunk、metadata preparation 和
FlashInfer plan，固定 30000 词表、context=2048、每事务新表项/新 tensor；每个
格子预热 3 次、测 10 次（早期 5 次运行因后述重复包装缺陷作废）。它**不是** P3.2 完整 Overlap
服务：没有 scheduler/TCP/API、每步显式 CUDA Event、诊断用 page_table 写入，
前序队列仅通过一个刻意保留的上一批 Event 构造。它只回答同一 P1 trunk 的
内部成本与形状关系，不把微基准新增长尾直接归到正式服务。

失败/污染记录：两次归档路径错误使启动在 Python 之前失败；一次 JIT 因误用旧
`nvcc` 失败；两次 PyTorch/层数任务在本地路径或参数检查阶段失败；Torch
Profiler 首次导出因不存在父目录失败，修复后成功；Nsight 在 WSL2 仅采到 CUDA
API/NVTX，报告明确“does not contain CUDA kernel data”，GPU memory 数据也为空；
Nsight 的自定义 push/pop NVTX 标签未落盘，改用 PyTorch Profiler。以上失败
不进入性能数值。另有首轮独立审核发现的诊断缺陷：NVTX 开启时的调用分支
错误、同一微基准 engine 跨 cell 重复叠加 wrapper、离线下界把 completion
observation 当递推起点；均已在最终代码中修复并补回归测试，首轮离线/微基准
产物则作废重算，不沿用。提前终止/失败的 Pilot 以及首次 2 Episode 无诊断文件运行均
保留在 `.local/returned/p3_3-3060/` 或远端 results 下。所有成功 GPU 运行后
`nvidia-smi --query-compute-apps` 为空；harness 的 cleanup.released 在成功
服务运行中为 true。

### 4.2 分段结果

#### 4.2.1 真实两 Episode 服务（stages 档，opt-in）

两次独立启动的 2 Episode 服务都成功（`status=done`、无错误、cleanup
released），且两个 `p33-spans.json.meta.json` 均证实安装在调度进程内
（`level=stages`、`env_level=stages`、`num_layers=28`）。它们是同一配置、
同一 3060 的不同时间段，不能合并为一个大样本；这两个运行本身显示出了
整轮尺度的性能状态差异。

运行 A：`.local/returned/p3_3-3060/p3_3-3060-20261220T034241Z-service-stages/`，
531 个带 `episode_id` 的正式 Forward（17 个中间 Prefill：12×256、4×512、
1×128；4 个最终 Prefill；510 个 Decode；20 个预热批次不进入统计）。
该次 P1 token_pool 叶子计时因当时漏连 `scheduler._p33_recorder` 而未出现，
但 outer/model/FI/engine 均有效。逐批连接结果保存为该目录下
`p33-service-analysis.json`。

| subset | n | forward.dt p50 | p33 outer p50 | 线程 CPU p50 | model p50 | FI 初始化 p50/max | Event p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 中间 Prefill 256 | 12 | 12.723 | 13.369 | 12.680 | 12.514 | 0.239 / 0.353 | 21.662 |
| 中间 Prefill 512 | 4 | 12.675 | 13.387 | 12.673 | 12.450 | 1.188 / 2.197 | 37.359 |
| 中间 Prefill 128 | 1 | 13.114 | 13.619 | 13.115 | 12.626 | 0.350 / 0.350 | 12.887 |
| Decode | 510 | 11.668 | 12.390 | 11.677 | 11.191 | 0.195 / 0.836 | 12.366 |
| 最终 Prefill（全部） | 4 | 22.798 | 23.572 | 22.736 | 22.107 | 5.705 / 12.235 | 24.193 |

最后一行仅汇总 4 个最终分片而且跨越不同上下文，不能视为独立形状的
中位基线；它的两项“慢”具体为 batch 40（上下文 2560 后追加 440，
forward 31.515、model 30.830、FI 12.235、Event 36.262、inflight=1）与
batch 306（上下文 2688 后追加 312，forward 24.081、model 23.383、FI 11.086、
Event 32.509、inflight=1）。其余两个最终分片 FI 仅约 0.3 ms。

三个 Forward 超过 20 ms 的 Prefill 中：

- batch 40、306 是上述 FI 长等待样本。减去 FI 后其余 model 时间分别约
  18.6 ms 和 12.3 ms；前者仍有其他变慢，后者基本是正常 trunk 加等待。
  FI timer 与 model 是嵌套关系，不能相加；`fi.initialize_and_wait` 的 11–12 ms
  本身已经覆盖了尾部的大部分，是比常规 0.2–0.35 ms 多出的关键段。源码在该
  函数中先 `last_event.synchronize()` 再 plan，但该 span 同时包含 plan，**不能
  把这 11–12 ms 全部定量归给 synchronize**。它在两个样本中都与 `inflight=1`
  同现，也无法仅凭服务数据分离前序 GPU 时间和同步本身。
- batch 27 是 Episode 1 开头 256 Token 的 P1 skip 中间 Prefill，forward
  27.718、model 27.457、FI 仅 0.285、Event 28.588、`inflight_count=0`。
  这是“FI 正常但 trunk 整体慢”的独立案例。
- 34 个 Decode Forward 超过 20 ms，最大 35.51 ms；这些样本全部
  `inflight_count=0`、FI 最大不超过约 0.67 ms，且 model 几乎等于 Forward
  （例如 batch 175：Forward 35.506、model 34.679、FI 0.489、Event 36.054）。
  这些不能由显式 FI 同步或调度器观测到的上一批 GPU 工作解释。线程 CPU 与
  wall 仍接近；观察到的是整个模型的 CPU 调用路径和 GPU Event 一起变慢，
  提示同一时间段内 GPU 执行/驱动 CPU 路径的整体速度下降，而不是单次 Python
  等待。可能机理包括 GPU 时钟/共享图形上下文争用、驱动内部流控或主机 CPU
  频率变化；本轮没有 Nsight GPU 活动/时钟数据，不能确定具体哪一项。

运行 B：`.local/returned/p3_3-3060/p3_3-3060-20261220T034735Z-service-stages/`，
538 个正式 Forward（24 个中间 Prefill：3×64、1×128、20×256；4 个最终
Prefill；510 个 Decode）。这次修正了叶子计时连接，558 条 P33 outer（含预热）
与 558 条 P1 token_pool 一一对应；所有 FI 初始化的最大值为 1.108 ms
（Decode p50 0.274、最大 1.108）。但整轮显著变慢：

| 运行 B subset | n | forward.dt p50 | p33 outer p50 | model p50 | FI p50/max | Event p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decode | 510 | 15.993 | 16.661 | 15.481 | 0.274 / 1.108 | 16.564 |
| 中间 Prefill 256 | 20 | 17.003 | 17.530 | 16.635 | 0.354 / 0.669 | 24.390 |
| 中间 Prefill 64 | 3 | 22.521 | 23.381 | 22.150 | 0.632 / 0.720 | 22.434 |
| 最终 Prefill 120/440 | 1/1 | 15.614 / 22.061 | 16.313 / 22.830 | 15.003 / 21.231 | 0.329 / 0.227 | 14.753 / 37.249 |

运行 B 超过 20 ms 的 Forward 为 196/538（15 个 Prefill、181 个 Decode），
而运行 A 为 37/531（3 个 Prefill、34 个 Decode）。运行 B 中 FI 均不等待，
慢样本的慢点仍在整个 trunk；运行 A 的 Decode 中位数 11.668 ms，运行 B 为
15.993 ms，CPU Event 也同步从 12.366 变为 16.564 ms。两轮间只增加了微秒级的
token_pool timer 与一个控制文件检查，不能解释 4.3 ms 的整轮 CPU 中位增幅。
**这支持一个在整轮尺度上同时影响 CPU 调用路径和 GPU 执行速度的外部/环境
状态因素**（也可能包含共享桌面 GPU 上下文与时钟），但它与“偶尔一次 11–12 ms
FI 初始化异常”是两种不同现象。

运行 B 的直接 token_pool 叶子计时：Decode p50 0.066 ms、中间 Prefill 256 p50
0.069 ms、64 p50 0.106 ms、最终 120/440 为 0.074/0.043 ms；所有组均小于
0.16 ms。`p1.filter_reqs` 与 P2 其余记账也处于亚毫秒量级。因此
“token_pool 输入索引 + filter”不是 11 ms 或 20–40 ms 的主要来源。

两次服务运行的 `p33.forward_outer_v02` 中位数比原 `forward.dt` 高约 0.55–0.75 ms
（含 v02 JSONL 记录、P33 外层计时与每 64 次控制检查）；模型 trunk 在正常
中间/Decode 样本中占 Forward 的大多数，FI 与 token_pool/filter/P2 开销
合计仅占小子区间。运行 A 的 256 Token p50 为 12.72 ms，运行 B 为 17.00 ms，
正式无插桩 P3.2 为 11.75 ms；不能把两轮差额归因为模型或 p1 hook 变化，也不能
精确分离插桩、负载时序和主机/GPU 状态，故正式基线仍用 P3.2。

#### 4.2.2 无 Profiler 的独立微基准

无 Profiler、无驱动 sync 的**修复后**微基准，stages 与 layers 各自一个进程，
每格预热 3 次、测量 10 次。审核发现早期版本在同一 engine 上跨 cell 重复叠加
wrapper，旧 `stages/layers` 表的后序 cell 被递增的计时器污染，已全部作废；
以下为修复恢复逻辑后重采的最终数据（新目录
`p3_3-3060-20261220T035601Z-micro-clean`）：

| Token | 前序批数 | stages wall p50 | layers wall p50 | layers 线程 CPU p50 | CUDA Event p50 (stages / layers) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0 | 17.783 | 11.886 | 11.877 | 17.895 / 11.866 |
| 64 | 1 | 22.603 | 12.532 | 12.531 | 22.584 / 12.331 |
| 128 | 0 | 17.738 | 11.792 | 11.790 | 17.708 / 12.089 |
| 128 | 1 | 14.773 | 11.494 | 11.492 | 14.428 / 11.690 |
| 256 | 0 | 15.783 | 12.402 | 12.398 | 25.007 / 25.079 |
| 256 | 1 | 11.449 | 12.567 | 12.564 | 24.030 / 24.695 |
| 512 | 0 | 12.479 | 12.622 | 12.618 | 40.114 / 40.049 |
| 512 | 1 | 12.169 | 12.084 | 12.069 | 38.615 / 39.115 |

stages 文件是较早开始的那一轮，前几个 cell 的 CPU/Event 同时变慢；稍后开始的
layers 一轮所有形状均约 11.5–12.6 ms。layers 比 stages 多 28 个层计时器却
反而更快，排除了“计时器数量造成 stages 慢”的解释。**干净数据没有显示
CPU 时间随 64→512 Token 上升，也没有显示一个前序批稳定抬高 CPU**；先前
“256/512 比 64/128 高 2–4 ms”的观察被撤回，它是重复包装与时间段共同造成的
伪趋势。stages 各格的 first-FI 初始化 p50 约 0.22–0.40 ms（layers 约
0.20–0.32 ms），stages 的慢峰同样表现为 model p50 同步变慢，而非 FI 单独异常。

逐样本的 wall−thread CPU 中位 0.0026 ms、p95 0.017 ms，160 个样本中最大
1.32 ms。它否定“这 11 ms 主要是线程被 OS 挂起/睡眠”的解释，支持线程
持续运行在 Python、PyTorch 和 CUDA 调用上；但线程 CPU 包含 CUDA driver 的
CPU 执行，不能把它全部标记为“用户态纯计算”。上述微基准没有显式在计时区内
做 GPU synchronize，Event 前序批的读取与等待均在计时区之外。

修复后，排空与一个前序批的 CPU 中位数差异方向和大小均不稳定（例如 layers
64 Token q1 比 q0 高 0.65 ms，128 Token q1 反而低 0.30 ms），不支持“只要前面
有一个大 GPU 批就必然反压”。同形状跨轮次可从约 11.5–12.6 ms 变成约 18–23 ms
（stages 早期），且 CPU 与 Event 基本一起变化；需要真实 driver queue/CPU
frequency/GPU clock 证据才能继续归因。

干净阶段嵌套示例（同一轮 layers，64 Token、排空）：`model_trunk` 11.801、
`engine_and_p1_finalize` 11.851、28 个 layer wall 求和 11.556 ms、
first-FI 初始化 0.200 ms；512 Token 对应为 12.415、12.487、12.065、
0.315 ms。stages 的 64 排空轮为 model 17.670、engine 17.732、FI 0.282；
其 512 轮为 model 12.264、engine 12.351、FI 0.352。层求和比 trunk 略低是
合理嵌套损失，没有某一层独占 11 ms 固定开销。慢时段的 FI 仍只有约 0.28 ms，
说明该时段的额外时间分布在 trunk 其余部分，不是单次 FI 初始化。
微基准中 token 索引发生在 marker 前，filter/P2 wrapper 也不参与；它们的直接
测量来自运行 B（见 4.2.1：token_pool 0.043–0.149 ms）。

### 4.3 层数对照与 Kernel 证据

`p3_3_microbench.py --layer-count` 临时把真实 trunk 的 OPList 截为 1/7/14/28 层，
不修改模型权重；输出不是完整模型推理结果，只用于 CPU 发射成本随层数关系。
128 Token、GPU 排空、10 次测量（同一 3060）：

| 层数 | CPU wall p50 (ms) | 线程 CPU p50 | CUDA Event p50 |
| ---: | ---: | ---: | ---: |
| 1 | 0.790 | 0.788 | 0.855 |
| 7 | 3.015 | 3.002 | 3.159 |
| 14 | 5.730 | 5.725 | 6.423 |
| 28 | 12.123 | 12.117 | 13.113 |

层数成本近似线性（约 0.40–0.42 ms/层），与“固定层数重复相同算子调用”的 H1
一致；单层约 0.79 ms 含固定首尾与一次 plan，不能外推成每层精确 0.4 ms。
28 层结果与线上 11–12 ms 同量级，但微基准的 Event 略高，且该对照不是正式
服务的同时间，故只作为量级/趋势证据。

PyTorch Profiler（GPU 排空，2 次 warmup 后 2 次测量；同一进程内
forward 标记）对两种形状各采了一组：

| 指标（Profiler 内数值） | 64 Token | 512 Token |
| --- | ---: | ---: |
| CPU marker 墙钟 | 18.93–20.08 ms | 24.47–30.60 ms |
| 实测 Kernel 数 | 366 | 338 |
| Kernel 名称种类 | 15 | 13 |
| Kernel duration 总和 | 7.39–7.42 ms | 41.00–42.08 ms |
| 从首至末 Kernel 的 GPU 跨度 | 18.27–19.80 ms | 42.75–44.26 ms |
| 跨度内非 Kernel 空隙 | 10.86–12.41 ms | 1.75–2.18 ms |
| CUDA Runtime API 记录数/总时间 | 860 / 5.68–5.98 ms | 748 / 6.25–8.86 ms |

64 Token 的同格无 Profiler CPU 约 12 ms，说明 Profiler 显著放大了 CPU 时间；
512 Token 的 profiler Kernel 总和甚至高于无 Profiler 的 Event（37–40 ms），
因此**绝对 Kernel 时长和空隙比例不能当作无扰真值**。但同一次 profiler 内
的对照仍给出机制线索：64 Token 时 GPU 有 59–63% 的跨度处于非 Kernel 空隙，
CPU 发射节奏与 GPU 消费接近；512 Token 时 Kernel duration 几乎覆盖整个 GPU
跨度（约 96%），CPU 执行窗口远短于 GPU 完成时间。换言之，小形状主要受
固定发射节奏限制，大形状转向 GPU 执行；这解释了为什么相同 CPU 代码可把
Event 从约 8.5 ms 看到 37 ms。Profiler 的 `aten::mm/linear` 与
`cudaLaunchKernel/Ex` 也显示没有单个 11 ms Kernel：64 Token 最慢单 Kernel
约 0.27 ms，其余为大量约 0.06 ms 级调用。由于 Profiler 扰动和 API/Python
嵌套，不能从 18–20 ms 中减去 5.7–6.0 ms 的 Runtime API 时间就宣称得到
“纯 Python 11 ms”。

Nsight Systems 2024.5.1 在 WSL2 的这次采集只产生 CUDA Runtime API/NVTX 数据，
没有 GPU Kernel/内存表；因此本轮不报告“Nsight 得到的 Kernel 数或 GPU 空闲
比例”。全局 API 汇总仅可用于确认 `cudaLaunchKernel/Ex` 等 API 存在，不能
回答每个 API 长尾；自定义 push/pop NVTX 也没有进入产物，后改用 PyTorch
Profiler 的 `record_function` 标记。

### 4.4 11 ms 成本模型及仍不可分部分

以服务运行 A 的中间 Prefill 256（n=12）为例，同一个 P33 outer 内可以严格
嵌套地读出：

```text
T_forward(12.723)
  ├─ Model trunk(12.514)
  │    └─ first FI init,含等待+plan(0.239)，其余 trunk 工作约 12.275
  └─ 其它 P2/P1 wrapper 与 token_pool/filter 约 0.21
T_outer(13.369) = T_forward + v02 记录/P33 外层开销约 0.65
outer thread CPU(12.680)；同区间 outer wall−thread = 0.689 ms
```

outer 的 wall−thread 差 0.689 ms 包含 v02 JSONL 写入等可能阻塞，不能拿
outer 的 thread CPU 与内层 Forward 的 wall 相减当作 Forward 的被抢占时间。
同一运行的正常 Decode（n=510）为 Forward 11.668、model 11.191、FI 0.195、
outer thread CPU 11.677、outer wall 12.390；中间 engine（P1 finalize 等）
11.469。修复后的微基准在**同一对起止边界**上同时测 wall 与 thread CPU
（两个 profile 各 80 个测量样本）：wall−thread CPU 中位 0.0026 ms、p95
0.017 ms、最大 1.32 ms；因此该独立微基准支持线程持续占用 CPU，但服务日志内
的跨边界差不能用于这一结论。结合本设备得到实测成本模型量级：

```text
T_forward ≈ 28 层固定主路径成本（主导，含 Python/Dispatcher/API/Kernel）
            + 形状相关 GEMM/attention 的额外主机/设备成本
            + FI 初始化段（同步+plan，通常约 0.2 ms，异常可至约 12 ms）
            + 当轮整机/驱动状态漂移（两轮服务约 0–4 ms 量级）
            + OS 调度噪声（本次线程 CPU≈wall，未观察到主要贡献）
```

上式是对实测边界的归纳，**不是可直接数值求解的闭合方程**。把全部 11 ms
称为“CPU 纯计算”不成立（其中有 CUDA driver CPU 时间和可能的当前批内流控）；
把全部 11 ms 称为“GPU 等待”也不成立（wall≈thread CPU，且 GPU Event 在
64 Token 小于 Forward，在 512 Token 大于 Forward）。现有无扰分段与 Profiler
证据还不足以把主导的 28 层固定成本继续严格拆为 Python、PyTorch Dispatcher、
CUDA Runtime 和 GPU 执行；这是本轮工作诚实的能力边界，也是下一轮应做的
无/低扰动 CUPTI 或原生 Linux 环境实验。

## 5. 假设判定

| 假设 | 结论 | 证据与反面 |
| --- | --- | --- |
| H1 固定模型调用/发射成本 | **得到支持，是正常 11 ms 的主要量级来源；内部细分未闭合** | 28 层固定、Token 64→512 时线上 CPU 中位数近似不变；64/512 Token 实际 Kernel 为 366/338 个，逻辑层与主要算子数同量级；CPU 1→28 层近线性；正常 FI plan 仅约 0.2–0.7 ms（长尾同步例外见 H3）；wall≈thread CPU。512 时 Kernel 组成改变是反面证据，说明不能把 11 ms 当作逐指令固定；但不能称 11 ms 全部是“纯 Kernel Launch API”，Python/Dispatcher/CUDA driver/allocator 各占多少尚无无扰逐调用分解 |
| H2 CUDA driver 队列反压 | **部分支持，不能作为基础 11 ms 或所有长尾的充分解释** | `inflight=2` 的线上 p50 15.65 vs 0/1 约 11.2；256/512 在 inflight=2 的 CPU 升高。一个前序批的受控微基准没有稳定增加；844/845 提交前已确认排空仍 22.6 ms；`inflight` 非 driver 深度；64/128 组 inflight=0 反而更慢，混杂明显 |
| H3 隐式同步/内存操作 | **显式初始化同步不是基础开销主因；2 个最终 Prefill 的 FI 初始化段明显变长，但不能把整个 span 定量归为同步；其他隐藏同步不能排除** | P1 skip 无 `.item`/D2H；`last_event.synchronize()` 位于 FI 初始化函数。中间 Prefill FI 初始化最大约 2.2 ms、Decode 最大约 0.84 ms，正常约 0.2–0.35 ms；服务 A 的 2 个最终 Prefill 的 FI 初始化 span 为 11.09/12.24 ms（含 plan，不是纯 wait）。反面：34 个慢 Decode 的 FI 仅约 0.2–0.7 ms，且服务 B 所有 FI≤1.11 ms 但 181 个 Decode >20 ms，说明初始化不是多数尾部的解释。CUDA allocator 使用缓存，无每 Forward `cudaMalloc` 证据 |
| H4 OS WSL/调度/实验干扰 | **正常样本不支持线程抢占；整轮时间性状态漂移得到强支持，具体环境原因仍待验证** | 干净微基准 wall−thread CPU 中位 0.0026 ms、p95 0.017 ms、max 1.32 ms（n=160），慢样本仍主要占用线程 CPU；同配置服务运行 A/B 的 Decode p50 从 11.67 变为 15.99 ms、>20 ms 样本从 37/531 变为 196/538，且两次代码只差微秒级 token timer；同形状微基准的 p50/max 也波动。线程 CPU≈wall 说明不是睡眠/简单被抢占；可能是 CPU 频率、共享桌面 GPU 上下文/时钟、WSL 驱动或主机干扰。不能仅凭“在 WSL2”就定因。Profiler 与 Nsight 的扰动本身已被分开记录 |

补充解释：

- **基础 11 ms 与 20–40 ms 不是同源必然结论**。基础分布在各 token 档都约
  11–12 ms，且可被固定层数/固定调用数量级解释；长尾是少见的整体变慢或高
  inflight 条件下的附加时间，证据尚不足以确认单一机制。
- P1 去掉 LM head 和采样后，剩余成本以 28 层 trunk 为主；实际 Kernel 数
  随形状为 366（64 Token，包含 FlashInfer merge-states）或 338（512 Token，
  无 merge-states），不是单一静态常量。
- 连续小 Prefill 的额外成本有两层：CPU 侧每个 chunk 重走一遍 28 层调用路径
  （约 11 ms/chunk，Token 不会让调用次数减少）；GPU 侧小 GEMM/attention
  每次固定开销与效率下降。用 B 组 p50 粗略对照：两次 256 Token 的 Event
  中位数之和约 47.4 ms，一次 512 Token 约 37.3 ms；前者多约 10.1 ms（约 27%），
  两次 Forward 的 CPU 时间约 23.5 ms 对比一次约 11.5 ms。样本跨上下文长度
  与时间不配对，这不是净因果效应，但机制方向可由固定算子数支持。
- 对“CPU 提交是否经常阻碍已就绪 Decode 交付”：91 个选定间隔中 73 个下一批
  是 Prefill，下一 Forward 中位约 12.05 ms，说明 Overlap 的当前 Forward 在
  前一结果处理之前执行，确实构成可见 CPU 队头路径；统计不能证明每个都能
  直接消除。844 的具体链条是该机制的典型例子。Slack 只看 GPU 时间预算会漏掉
  每次决策到提交约 1.6–2.1 ms 的 CPU preparation 以及后续的 Forward CPU
  关键路径；这是本轮对系统问题的回答，**不是本轮的调度修改建议**。

## 6. 未解释的现象与最值得继续研究的问题

尚未解答：

1. 同一固定 28 层模型为何在个别已排空批次从约 12 ms 变成 22–35 ms，并为什么
   一个完整服务运行会整体从 Decode p50 11.67 漂到 15.99 ms；中间 Prefill 和
   Decode 慢样本中 FI plan 短、层数一致而多层同时变慢，缺少能在无大扰动下
   逐 CUDA API 计时和 GPU 时钟/活动计时的证据。另一方面，已确认少数最终
   Prefill 的 FI 初始化 span 为约 11–12 ms（包含 synchronize 与 plan，不能拆分），
   不能把两类长尾合并。
2. 64/128 Token 时 `inflight=0` 组比 `inflight=1` 更慢，不能仅用队列深度
   解释；Episode/repeat 顺序、上下文、GPU/CPU 频率和线程状态混杂未控制。
3. Nsight 在此 WSL2 缺少 GPU Kernel 活动数据，且自定义 NVTX push/pop 没有
   进入产物，无法给出未受 Profiler 重大扰动时的精确 Kernel 间空隙和 API 长尾。
4. P3.2 给出的部分 p90 数值与本轮线性插值分位数有差异，无法从现有日志唯一
   判断原 p90 是否用了另一种 quantile 定义；报告显式保留这一差异。

最值得继续的两个问题：

- **问题 A（主问题）**：在真实 3060 隔离环境，用可在无同步条件下记录每个
  CUDA API 进入/返回、CPU 频率和 P1 trunk 每阶段耗时的低扰动手段，抓取同一
  固定形状的慢/快样本，判定 22–35 ms 是 Python/Dispatcher、单个 driver API、
  分配器、CPU 频率/虚拟化还是 GPU 执行时间。不要引入 CUDA Graph 或改变
  Overlap 后才回答这个问题。
- **问题 B（调度边界）**：对 64–512 Token 做受控的多前序批次深度（0/1/2/4）
  与真实 P2 timing 的对照，并将 CPU 提交关键路径和 Decode 结果处理排序分开
  观测；验证“当前 Forward 阻塞上一批结果处理”的机制上限，而不是把它直接当成
  可消除的 SLO 违约比例。

## 7. 交付物与复现入口

新增诊断文件（工作树 `p1-3060`）：

- `scripts/p3_3_offline.py`、`tests/test_p3_3_offline.py`：P3.2 只读离线复核。
  运行：`python scripts/p3_3_offline.py --input <formal目录> --out <新目录>`。
  本地结果 `.local/p3_3-offline-20261220/`（JSON、Markdown、manifest、SHA256SUMS）。
- `scripts/p3_3_profile.py`：默认关闭的 wall/thread 分段包装，档位
  `stages/layers/ops`；通过 `AGENTSERVE_P33_PROFILE`、`AGENTSERVE_P33_OUTPUT`、
  `AGENTSERVE_P33_CONTROL` 控制。`v02_worker.py`/`p1_lightweight.py` 只加 opt-in
  调用和 token_pool 计时钩子，默认分支保持原表达式。
- `scripts/p3_3_microbench.py`：直接复用真实 P1Engine 的受控固定形状基准；
  `--torch-profiler`、`--layer-count` 是诊断专用开关。
- 本地辅助脚本：span/trace 汇总与交叉统计（原始 rows/spans/trace 均在上述目录作为复核入口）。

本地原始数据/失败记录：

- `.local/returned/p3_3-3060/p3_3-3060-20261220T033128Z-torch/`：PyTorch
  Chrome Trace、每 Forward marker 汇总、1/7/14/28 层 rows.json。
- `.local/returned/p3_3-3060/profile/`：stages/layers spans、Nsight
  `.nsys-rep`/`.sqlite`/API CSV、Nsight 局限日志与空 Kernel 结果；其中
  `stages/layers` 是审核发现重复包装缺陷前的初采，仅作为失败/污染证据保留，
  不进入任何性能表。
- `.local/returned/p3_3-3060/p3_3-3060-20261220T035601Z-micro-clean/`：
  修复包装恢复和 NVTX 分支后重采的最终干净 stages/layers 微基准（每格 n=10），
  为 4.2.2 表的唯一来源。
- `.local/returned/p3_3-3060/` 下其余带时间戳的 tgz：失败与成功服务运行；
  失败尝试不作为性能统计。
- `.local/returned/p3_3-3060/p3_3-3060-20261220T034241Z-service-stages/`：
  真实服务分段成功运行 A（551 个 P33 forward、531 个可连接正式样本、meta 与
  并入分析的 `p33-service-analysis.json`）。
- `.local/returned/p3_3-3060/p3_3-3060-20261220T034735Z-service-stages/`：
  真实服务分段成功运行 B（558 个 P33 forward、538 个正式样本、558 条
  token_pool 计时行，并含整轮变慢的第二时间窗证据）。
- `.local/returned/p3_3-3060/p3_3-3060-20261220T034506Z-torch512/`：
  512 Token 的 PyTorch Trace 与其 GPU 投影区间汇总。
- 远端成功结果目录均在
  `/mnt/f/llxxll/AgentServe/results/p3_3-3060-*`；回传后核对归档 SHA256。

版本与测试：

- 工作树基线 `4f5cc4f`；固定上游 `9a91cfa`；模型快照
  `c1899de289a04d12100db370d81485cdf75e47ca`。
- 最终本地诊断源码 SHA256：`p3_3_profile.py` `117f37c9...`、
  `p3_3_microbench.py` `098eff10...`、`p3_3_offline.py` `dccc855e...`、
  `v02_worker.py` `1dd5ff84...`、`p1_lightweight.py` `9046b307...`。
  3060 最终隔离副本的 profile/microbench 哈希与本地一致；前两次含 hook 的
  运行分别由早期已定位的缺失 `_p33_recorder` 连接和重复 `pid` 元数据错误
  阻断，均未进入性能统计。**不包含在正式进度文档中的临时分析脚本不提交仓库。**
- 新增离线 11 项 + 诊断 6 项测试（共 17 项）本地全部通过；相关旧测试 37 项
  通过（含 2 项跳过的既有 runtime 条件），3060 隔离副本上的既有 81 项与新增
  诊断测试均通过（最终部署的 17 项测试与最终代码哈希见报告版本记录）。
- 本地完整 `unittest discover -s tests` 本次运行 428 项，3 失败、1 错误、
  12 跳过。4 个失败/错误均位于本轮未修改的历史代码/测试：`test_v01` 因
  worktree 没有未跟踪的 `third_party/mini-sglang` 目录找不到上游，及
  `test_service_contract` 的 Windows 换行/fixture 字节与 SHA256 断言不符；
  它们不是本轮诊断测试失败，也不能据此声称当前 Windows 完整套件通过。
- 所有 GPU 诊断成功/失败均记录了实际 GPU UUID、启动前后显存/计算进程与
  cleanup；未升级驱动、未改系统环境、未使用 sudo、未扩大硬件范围。
- 回传的全部结果归档 SHA256：`0a938d48ceb8246548efed002f86cda6b756f4fecdec1cde5f7e75c640898389`。
- 独立 Codex 审核共两轮：首轮指出离线 Event 下界、NVTX 分支、微基准
  跨 cell 重复包装及若干计时/因果表述问题；修复并在 3060 重采干净微基准后，
  复审结论为“通过”，明确无需追加 GPU 实验或实施优化。审核对话原文保存在
  `.local/codex-review/p3_3-3060-20261220/conversation.md`。审核通过后的
  非阻断文档/口径统一（用更晚的 `p2_timing.t` 保守复核 91）已记录，本轮
  未自动提交/推送。
