# V0.2 验收自检（对照 PROJECT_SPEC）

本文把 `PROJECT_SPEC.md` 对 V0.2 的要求逐条对照现状，标明"已满足 / 部分满足 / 未执行"，并给出可核对的证据位置。写这份自检的目的是防止"做过但没记录"和"记录里说得比做得多"两类问题，也让后续审核可以按条目抽查而不是通读全部文档。

## 1. 交付物（第 4 节表格）

V0.2 的验收描述是"可重复运行的 Benchmark，原始数据，初步 Profiling，候选问题排序"。四项分别对应：

| 要求 | 状态 | 证据位置 |
| --- | --- | --- |
| 可重复运行的 Benchmark | 已满足 | `scripts/workflow.py --v02-gpu` 一条命令完成发布、远端执行、回传与 SHA256 校验；五次运行（`e8219d74`、`dd151df8`、`06c0cef8`、`b5a442e0`、`e8c9dfbc`）都是同一入口产生，档位与场景参数写在每个档位的 `profile.json` 里 |
| 原始数据 | 已满足 | 本地 `results/returned/v02-server-*/`（逐请求 `client.jsonl`、逐事件 `scheduler.jsonl`、`gpu.csv`、`bench.json`）；仓库内轻量快照 `results/v02-baseline-20261214T074723Z-e8219d74/` 与 `results/v02-repeat-20261214/{dd151df8,06c0cef8,b5a442e0,e8c9dfbc}/`，各含 `hashes.txt` 与 `SHA256SUMS` |
| 初步 Profiling | 已满足（探针级，不含 Nsight） | `scripts/v02_probe.py` 的 12 类事件（`arrive/match/cache/alloc/evict/schedule/forward/process/sync/token/idle/boot`），文档见 `docs/design/v02-harness.md` 第 3 节，结果见 `docs/experiments/v02-baseline.md` 6.3 与 6.7 节 |
| 候选问题排序 | 已满足 | `docs/experiments/v02-baseline.md` 6.6 节四位候选，含量级、机制、对照与源码路径 |

## 2. 指标（第 5.3 节）

第 5.3 节列了九个指标并要求"保留绝对值、样本量和测试条件"。逐项对照如下。

| 指标 | 状态 | 说明 |
| --- | --- | --- |
| TTFT | 已满足 | 定义为发出请求到第一个内容 chunk，`scripts/v02_bench.py` 直接读原始 SSE 计时；报 p50/p95/p99 与样本量 |
| TPOT | 已满足 | 定义为第一个内容 chunk 之后相邻 chunk 的平均间隔；短输出（16 token 的 S4 到达流）单独按场景统计，不与 64 token 场景混算 |
| Throughput | 部分满足 | 输入、输出 token/s 与 req/s 三个量都已记录，但**现有数值是旧口径**：整改前的 `bench.json` 未记录预热结束时刻，吞吐分母用的是含预热的整段场景时间，导致绝对值系统性偏低。工具已修（新增 `measure_wall_s`），需补跑基线场景才能给出正式窗口下的吞吐；`summary.json` 的 `throughput_basis` 字段标明每条数值的分母口径 |
| P50/P95/P99 Latency | 已满足 | 客户端 TTFT/TPOT/E2E 与引擎侧 decode gap/forward 都给出分位数；表里同时给出样本量（正式请求数） |
| KV Cache Hit Rate | 已满足 | 以 Token 为分母（`matched_tokens / input_tokens`），在 6.2 节表内标注；同时记录块级 `match` 事件长度分布。整改后预热请求不再进入分母，S1 的值由 0.7214 修正为 0.7718 |
| Eviction Latency | 部分满足 | 已记录淘汰次数（每档位 81 至 84 次，`pressure` 23 次）与单次淘汰耗时（`evict_ms` 的 p50/p95/max）；**累计成本**未单独汇总成一项指标，只在 `docs/experiments/v02-baseline.md` 6.6 节按"次数 × p50"做了量级估算 |
| Scheduler Latency | 已满足 | `schedule_overhead_ms` 给出调度决策耗时分布，并拆出 `forward_ms`、`sync_ms`，6.7 节给出三次运行的中位数 |
| GPU Memory Usage | 已满足 | `nvidia-smi -lms 250` 采样的整卡已用显存，报 count/mean/p50/p90/p95/p99/max/min；另有按 `2 × 28 层 × 8 KV 头 × 128 head_dim × 2 字节` 算出的理论值 114688 B/token，与探针 `boot` 事件的 `kv_bytes_per_token` 互相验证 |
| SLO Goodput | 未执行 | 本轮没有预先定义 SLO（延迟约束），因此没有测 goodput。不补一个事后挑选阈值的数字，明确记为未执行；如果要补，需先在下一轮实验里写死 SLO 定义（例如"TTFT ≤ 100 ms 且 TPOT ≤ 10 ms 的请求占比"）再测 |

## 3. 实验规范（第 5.4 节）

| 要求 | 状态 | 证据 |
| --- | --- | --- |
| 固定模型、精度、引擎版本、硬件、负载、采样设置和随机种子 | 已满足 | 模型 revision `c1899de289a04d12100db370d81485cdf75e47ca`、权重 SHA256、dtype bfloat16、引擎 commit（首轮 `ea4a62b`，后续 `f5efbc3`/`b8fec76`，引擎代码零改动）、`--page-size 1`、`--num-pages`、`--max-running-requests 8`、`--max-prefill-length 2048`、`temperature=0`/`top_k=1`/`ignore_eos=True`、场景种子（101/202/203/204/205/304/303）全部写进 `run.json`/`prepare.json`/`profile.json` |
| 区分冷/热缓存及 warm-up | 已满足 | 每个场景前两个固定请求预热并标 `warmup=true`，统计时剔除；S3-reuse 场景本身就是冷/热对照（第 1 次冷、第 2/3 次整段命中）。整改前的分析脚本曾把预热纳入引擎侧统计与吞吐分母，已修复并加 3 项回归测试 |
| 记录重复试验次数和波动，能做多次重复时至少三次 | 已满足 | `radix`/`naive` 各三次（`e8219d74`、`dd151df8`、`06c0cef8`），`reuse-radix`/`reuse-naive` 各两次且结果逐位相同；波动在 `docs/experiments/v02-baseline.md` 6.7 节按中位数与最大/最小倍数记录 |
| 对 GPU 计时正确处理异步执行和同步边界 | 部分满足 | 探针把 `forward`（提交）与 `sync`（`copy_done.synchronize()`）分开记录，客户端计时边界是 SSE chunk 到达；但本轮没有做 CUDA event 级别的 kernel 时长测量，因此"GPU 侧真实计算时间"仍是从 `sync` 与 `forward` 之差间接推断，未用 Nsight 校准 |
| Profiler 开销与正式 Benchmark 分开测量 | 已满足 | 探针是常驻插桩而非采样 Profiler，其开销体现在 `schedule`/`process` 事件里（p50 0.4 至 0.5 ms）；没有在正式 benchmark 期间跑 nsys/ncu，CPU 微基准（`docs/experiments/v02-cpu.md`）与 GPU 端到端是两套独立实验 |
| 失败、OOM、超时及退化结果均应记录 | 已满足 | 失败运行 `v02-server-20261214T083046Z-566e8aaa`（GPU2 被占用 1474 MiB、`preflight` 6 次未放行）保留在 `results/returned/`；`docs/experiments/v02-baseline.md` 6.8 节记录了 `reuse-radix` 在串行 S3-reuse 下比 `reuse-naive` 慢的负收益；7 节记录了 `pressure`/`radix-ns` 只有单次样本、跨两卡未做交叉对照等局限 |

## 4. 资源预算与正确性（第 5.5 节）

| 要求 | 状态 | 证据 |
| --- | --- | --- |
| 按 `2 × layers × kv_heads × head_dim × bytes` 计算每 Token KV 开销 | 已满足 | 2 × 28 × 8 × 128 × 2 = 114688 B/token；探针 `boot` 事件记录的 `kv_bytes_per_token` 与之一致，16384 页 × 112 KiB = 1792 MiB 也与实测显存增量吻合 |
| 共享前缀 | 已满足 | S3-reuse 档：`reuse-radix` 的 26 次 `match` 中 16 次 `matched=1031`、9 次 `3`、1 次 `0`，对照 `reuse-naive` 全部为 0 |
| 引用计数 | 部分满足 | 探针记录了 `cache` 事件的 `evictable/protected/total`，可以在日志里看到锁定页与可淘汰页的分离；但没有为"引用计数本身是否泄漏"写专门的断言式检查（例如同一 hash 多次 lock 后 unlock 的计数归零），这一项属于后续要补的回归用例 |
| 活动请求保护 | 部分满足 | 同上，`CacheManager.lock_handle` 的行为通过 `protected` 字段间接观察，未做主动的越界测试；上游 `cache.py:70-74` 的 dedup 释放活页风险本轮没有并发窗口可触发 |
| 淘汰后重算 | 已满足 | `pressure` 档在 2048 页池里发生 23 次淘汰，命中率降到 0.0030，TTFT 被重算推到 233 ms；淘汰本身 p50 1.50 ms |
| 缓存块回收 | 部分满足 | `cache` 事件记录了 `free_pages` 的变化，五次运行结束后 `cleanup.released` 均为真、显存回落到启动前；但没有对"块回收后页复用是否导致脏读"做专门验证 |
| 重复访问 | 已满足 | S3-reuse 的 8 个 prompt 各访问 3 次，`reuse-naive` 三次同文、`reuse-radix` 第 2/3 次彼此逐位相同 |
| 空缓存 | 已满足 | 每个档位启动即空缓存，首个请求 `matched=0`（`e8219d74` 的 radix 档 105 次 match 中恰有 1 次为 0，即冷启动那一次） |
| 容量边界 | 部分满足 | `pressure` 档是超载场景（需求约为容量四倍），`reuse` 档是充足场景（整段前缀留在池里）；"刚好接近容量"的中间点（4096 至 8192 页）本轮没有测，已在 6.6 节列为后续实验 |
| 使用确定性生成或数值容差对照验证推理语义，不要求不同 GPU Kernel 输出逐位一致 | 已满足 | 见 `docs/experiments/v02-baseline.md` 6.8 节：跨档位哈希差被判为 FlashInfer prefill 分支不同造成的数值差异，判据是"同路径确定性 + 语义等价 + 数值容差"，并用 S3-reuse 的受控对照与两次独立运行的逐位复现作为证据 |

## 5. 最终验收（第 6 节）对 V0.2 的映射

第 6 节六条中与 V0.2 直接相关的有两条，其余属于 V0.3 及之后（优化问题、收益、面试材料）。

第一条"从本地发布的固定版本可在授权实验机复现真实推理服务和测试请求，记录依赖、模型版本、运行命令与回传结果"：已满足，五次运行的 `run.json` 含完整提交号、Python/Torch/Transformers 版本、驱动版本、GPU UUID 与整卡占用，`prepare.json` 含权重复核与 GPU 快照，回传目录经 SHA256 校验。

第三条"正确性测试通过；如无法验证某项性质，明确说明"：部分满足。已通过的是运行完整性、客户端计数一致性、复用档的路径内确定性与语义等价；明确说明未验证的是引用计数泄漏、并发 dedup 活页、块回收脏读、以及"radix 命中与 naive 重算逐 token 等价"这个后验不成立的强断言。第 4 节表格已逐项标注。

第五条"README、架构图、实验复现说明、原始数据及报告齐全"：已满足。`README.md` 的 V0.2 段说明工具链、六个档位、九组场景与复现命令，`docs/design/v02-harness.md` 含 Mermaid 架构图与事件定义，`docs/experiments/v02-baseline.md` 含口径、结果、波动与正确性论证，`docs/experiments/v02-cpu.md` 与 `docs/experiments/v02-trace.md` 分别覆盖 CPU 微基准与 Trace 适配。

## 6. 需要提请审核确认的四处判断

第一，"跨档位输出文本哈希不一致"这件事的定性。本项目判定为"缓存语义没有被破坏"，依据是三条独立证据（同档位跨运行也只有 0.89 至 0.91、分歧与是否复用前缀无关、`prepare_metadata` 确实按 batch 形状切换分支）加一组受控实验（同 prompt 三次重复时命中路径内部逐位可复现、冷启动与命中路径的输出差异是语义等价改写）。但要注意区分两个层次：**"不是缓存错误"这一判定有实验支撑，而"差异由 FlashInfer 两条 prefill 分支的 bf16 归约顺序造成"只是待验证的机制假设**——本轮没有采集 logits、没有做逐层数值对照。希望审核就两点给意见：一是"路径内确定性 + 语义等价 + 数值容差"这个判据是否足以覆盖第 5.5 节；二是机制假设是否有必要在 V0.3 前用 logits 对照证实。

第二，第 5.3 节的 `SLO Goodput` 与 `Eviction Latency` 的累计成本两项没有完整交付。前者是因为本轮没有预先定义 SLO，后者是因为只给了单次耗时与次数、没有汇总累计时间。这两项不是遗漏，而是在文档里显式标为未执行；如果验收要求必须补齐，需要增加一轮专门的实验。

第三，第 5.4 节的"GPU 计时正确处理异步执行和同步边界"只做到探针级拆分（`forward` 提交与 `sync` 等待分别计时），没有做 CUDA event 或 Nsight 级别的校准。因此"decode forward 6.5 ms 而带宽下界 1.2 ms"这个对比是量级判断，不是严格的 kernel 时长测量；也正因为缺这一层，"剩余耗时属于 CPU 发射与 Python 开销"只能作为待验证假设，6.4 节与第 7 节的表述已按此调整。

第四，第 5.3 节的吞吐指标目前是旧口径（分母含预热），与其它指标不同步。工具已修复并有回归测试，但历史数据无法准确恢复，需要在 GPU 授权后补跑基线场景。在此之前，本文档与其他材料中所有吞吐绝对值都带"旧口径"标注。
