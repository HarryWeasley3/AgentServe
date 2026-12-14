# V0.2 审核材料

这份材料用于把 V0.2 交给独立审核者（GPT Astra）复核。它不重复实验报告的内容，而是回答三个审核最需要的问题：这一阶段声称完成了什么、每条声称的证据在哪里可以自己复核、哪些声称是有争议或尚未验证的。审核者如果只想看结论，读第 2 节与第 6 节即可；如果要逐条抽查，第 3 节给出了每条声称对应的文件、命令与预期输出。

## 1. 阶段范围与本轮提交

V0.2 在 `PROJECT_SPEC.md` 第 4 节的定义是"建立性能基线、CPU/GPU 测量工具、合成负载与 Trace 适配"，验收为"可重复运行的 Benchmark，原始数据，初步 Profiling，候选问题排序"。本轮提交 `49b62c4` 补齐了此前缺的三块：三次重复运行的波动记录、跨档位输出差异的正确性判定、以及按 `PROJECT_SPEC.md` 逐条的自检。引擎代码（`third_party/mini-sglang/`）在本阶段**零改动**，所有运行都是未修改的上游引擎加外部探针。

提交内容分四类。文档类改了 `docs/experiments/v02-baseline.md`（新增 6.7、6.8 节，更正 6.4、6.5 节，重写第 7 节）、`docs/design/v02-harness.md`（补六个档位、S3-reuse 场景、prefill 内核分支机制）、`docs/research/upstream-2026-12.md`（更新 #173 精确形态、新增第七条定性、补源码入口）、`docs/progress.md` 与 `README.md`（同步结论）。新增文档 `docs/experiments/v02-acceptance.md` 是验收自检。证据类新增 `results/v02-repeat-20261214/`（四次运行的轻量快照，每次 10 个文件），`.gitignore` 加了对应白名单。工具类在更早的提交里已有 `scripts/v02_correctness.py` 与 `reuse-radix`/`reuse-naive` 两个档位定义。

## 2. 五条主要声称（已按整改后的证据强度重述）

第一条，**原版引擎在 0.6B 模型上的单流 TTFT 为 30 至 75 ms、TPOT 为 6.6 至 10.5 ms（吞吐为旧口径，见第 4 节）；每步 decode 耗时显著高于 GPU 计算下界，但"剩余耗时属于 CPU 发射与 Python 开销"是待验证假设，不是结论**。量级证据是 decode forward p50 约 6.5 ms，而按 1008 GB/s 带宽读一遍 1.19 GiB 权重的下界约 1.2 ms；机制观察是 decode batch 中位数为 1、GPU 利用率均值约 10%；对照证据是关闭 overlap 后 S2-c2 的 TPOT 从 8.71 ms 升到 21.86 ms、idle 占比从 0.591 升到 0.867。这三条加起来只支持"GPU 计算不足以解释每步耗时"，要判定剩余部分归属，必须先做 `--cuda-graph-max-bs 8` 对照。

第二条，**重复运行后只有每步指标与命中率可以跨运行比较，端到端绝对值不行**。`radix` 的窗口时长三次为 59.3、234.4、218.2 s，`naive` 为 63.7、386.9、292.6 s，同时 idle 占比从约 0.6 涨到约 0.87；而 decode gap p50 在 `radix` 上只有 7.29 至 7.80 ms 的波动、decode forward p50 只有 6.52 至 6.78 ms、淘汰次数 81 至 84、显存 p50 三次完全相同，命中率三次逐位相同（整改后 S1 为 0.7718）。

第三条，**跨档位输出文本哈希不一致不构成缓存语义错误；至于差异的物理成因，目前只是待验证的机制假设**。有实验支撑的部分是：同档位跨运行也不完全确定（0.89 至 0.91）、分歧与是否真的复用前缀无关、`reuse-naive` 同一 prompt 三次输出完全相同而 `reuse-radix` 第 2、3 次彼此逐位相同、两次独立运行复现同一结果、差异文本是语义等价改写。没有实验支撑的部分是"差异由 FlashInfer 两条 prefill 分支的 bf16 归约顺序造成"——`attention/fi.py:203-208` 确实按 batch 形状切换分支，但本轮没有采集 logits、没有逐层数值对照。

第四条，**前缀缓存并非无条件有利**。串行 S3-reuse 负载下 `reuse-radix` 比 `reuse-naive` 慢（`e8c9dfbc`：TTFT p50 67.0 对 58.6 ms、TPOT 8.91 对 7.12 ms、输出 83.0 对 108.3 token/s，吞吐为旧口径）。

第五条，**chunked prefill 在本次负载下确实被触发**，成因是同批请求竞争 `max_extend_tokens` 预算，而不是单个 prompt 超长。这一点更正了本仓库更早文档里的错误表述。

此外，本轮整改修复了两处预热统计缺陷，它影响的是全部命中率与吞吐数值，因此也构成本次审核需要复核的一项：`request_metrics()` 曾把 `warmup=1` 的记录一并做 uid 配对并计入统计，`client_summary()` 的吞吐分母曾用含预热耗时的整段场景时间。修复后新增 3 项回归测试，本地 51 项测试通过。

## 3. 逐条复核路径

### 3.1 复现命令与结果目录

GPU 实验需要获授权的单卡。完整命令与可选的档位参数见 `README.md` 的 V0.2 段和 `docs/experiments/v02-baseline.md` 第 5 节；核心是 `uv run python scripts/workflow.py --v02-gpu <完整GPU-UUID> --v02-offline`，加 `--v02-profiles radix,naive` 或 `--v02-profiles reuse-radix,reuse-naive` 可以只跑一部分。工作流会自己核对提交号、退出码与全部文件的 SHA256。

不需要 GPU 的部分可以完全在本地复核：`uv run python scripts/v02_correctness.py --run results/returned/<目录>` 对已回传的结果重算跨档位一致率与档内重复一致性；`scripts/v02_analyze.py` 对已回传目录重新生成 `summary.json`/`summary.md`；`uv run python -m unittest discover -s tests` 跑 48 项单元测试（本轮通过，`Ran 48 tests ... OK`）。

### 3.2 声称一与声称二的数据入口

`docs/experiments/v02-baseline.md` 6.2 节是首轮四档位的客户端指标表，6.3 节是引擎侧指标表，6.7 节是三次重复的引擎侧与客户端中位数/离散度表。原始数据在 `results/v02-repeat-20261214/<后缀>/summary.json`（后四次运行）与 `results/v02-baseline-20261214T074723Z-e8219d74/summary.json`（首轮）。注意 `summary.json` 的结构是 `profiles.<档位>.engine` 与 `scenarios.<档位>.<场景>.client`，档位在外层、场景在内层，与直觉相反；`profiles.<档位>.gpu` 是 `nvidia-smi` 采样统计。

### 3.3 声称三的证据链

第一层，同档位跨运行的噪声基线。`dd151df8` 与 `06c0cef8` 是同一份代码（`f5efbc3`）、同一张卡、同一负载，逐位比较引擎 token 序列：`radix` 相同 65/69、`naive` 相同 64/69；按客户端全文哈希比较 `radix` 85/93、`naive` 83/93。也就是说即使不做跨档位对比，引擎在并发 batching 下也有约 10% 的不确定性。

第二层，跨档位一致率显著低于这个噪声基线：同一运行内 `radix` 与 `naive` 的逐位相同率分别是 0.516（`e8219d74`）、0.495（`dd151df8`）、0.538（`06c0cef8`），首个分歧位置最小 6、中位 22 至 25、最大 52 至 61，全部落在生成段，所有请求的第一个生成 token 都相同。作为对照，`radix` 与只改调度模式的 `radix-ns` 在 S2-c1、S2-c2 上 token 序列 16/16 完全相同。

第三层，差异与是否真的复用前缀无关。基础场景里 `radix` 的 105 次 `match` 只有 1 次为 0，其余是 3、5、6、7 个 token（各 16、36、36、10 次）加 263、1095、1328 各 1 至 2 次，这正是 S2 命中率只有 0.5% 的来源；命中 3 个 token 的请求同样分歧。

第四层，机制（**这一层是假设，不是证据**）。`third_party/mini-sglang/python/minisgl/attention/fi.py:203-208` 按 batch 整体形状三选一：`if max_seqlen_q == 1` 走 decode，`elif all(l == 0 for l in cached_lens)` 走整段 prefill，否则走 extend prefill 并重新构造 `cu_seqlens_q_cpu`。只要批里有一个 `cached_len > 0`，整个 batch 就从整段路径切到 extend 路径。这段代码证明"两条路径的 batch 形状不同"，但"形状不同导致 FlashInfer fa2 选择不同 kernel、进而使 bf16 归约顺序不同、最终翻转贪心取样"是一条四步推理链，本轮只验证了第一步。要证实需要采集两条路径的首步 logits 对比，或用确定性更高的累加路径复现。

第五层，受控实验。`reuse-radix` 与 `reuse-naive` 只差 `cache_type`，页池都保持 16384 页，跑 8 个 1024 token 上下文各 3 次。探针显示 `reuse-radix` 的 26 次 `match` 中 16 次 `matched=1031`、9 次 `3`、1 次 `0`，同 key 第 1 次 prefill 是 `(extend=1029, cached=3, device=1032)`、第 2/3 次是 `(extend=1, cached=1031, device=1032)`；`reuse-naive` 全部 `matched=0`，三次都是 `(1032, 0, 1032)`。结果：`reuse-naive` 8 个重复 prompt 三次同文（`inconsistent_prompts=0`），`reuse-radix` 有 4 个 prompt 第 1 次与第 2/3 次不同、而第 2/3 次彼此逐位相同（8/8）；两次独立运行（`b5a442e0` 正序、`e8c9dfbc` 反序）给出逐位相同的结果。文本差异都是英文散文里的近义改写或一个逗号，没有语义崩坏。

这五层证据里，前四层支持"不是缓存语义错误"，第五层（受控实验）是其中最有力的一条。审核者可以只读 `results/v02-repeat-20261214/{b5a442e0,e8c9dfbc}/correctness.json` 就能看到核心数据：`reuse-naive` 的 `repeat_consistency.inconsistent_prompts=0` 与 `reuse-radix` 的 `4`，以及 `compare_to_baseline.text_equal_ratio=0.5`。需要提醒的是：这组数据能推翻"缓存读到了错误内容"，但不能证成"差异来自 bf16 归约顺序"。

### 3.4 声称四与声称五的数据入口

负收益在 `docs/experiments/v02-baseline.md` 6.8 节末段与表格（`results/v02-repeat-20261214/{b5a442e0,e8c9dfbc}/summary.json` 的 `scenarios.reuse-radix.S3-reuse.client`）。chunked prefill 的实例可以直接在 `results/returned/v02-server-20261214T074723Z-e8219d74/profiles/radix/scheduler.jsonl` 里搜 uid 47 的 `schedule` 事件，会看到 `[47, 1018, 5, 1023]` 与 `[47, 13, 1023, 1036]` 两段。

### 3.5 快照完整性与两份产物的区别

这里有两份不同的产物，核对时不要混淆。**回传目录** `results/returned/<运行>/` 是远端工作流的原始产出，受该目录 `SHA256SUMS` 覆盖，其中 `summary.json`/`summary.md` 是最初那次分析的结果；**仓库快照** `results/v02-baseline-20261214T074723Z-e8219d74/` 与 `results/v02-repeat-20261214/<后缀>/` 是入库的轻量副本，其中 `summary.json`/`summary.md` 已按整改后的口径重算（因为命中率等数字变了），并在目录内 `hashes.txt` 记录自己的校验和。也就是说：快照里的 `summary.json` 与回传目录里的同名文件**内容不同**，这是刻意为之，重算逻辑见 `scripts/v02_recompute.py`（默认只预览，`--write` 才落盘）。

`results/v02-repeat-20261214/<后缀>/` 每次 10 个文件，`hashes.txt` 对该目录内其余 9 个文件给出 SHA256（本轮已复算全部匹配，且文件统一为 LF 以与 `.gitattributes` 的 `eol=lf` 一致，避免克隆后哈希失效）。回传目录的 `SHA256SUMS` 共 9 项，与快照逐项对比会看到两处差异，都是预期的：`run.remote.log` 不在快照里（体积大），而 `SHA256SUMS` 自身列在清单里属于自引用。其余 7 项（`commit.txt`、`exit.txt`、`model-path.txt`、`prepare.json`、`run.json`、`summary.json`、`summary.md`）在快照中都能按回传哈希核对到**原始版本**位于回传目录；`correctness.json`/`correctness.md`/`hashes.txt` 是本地分析产物，不在远端清单里。

需要如实记录一处整改前就存在的偏差：首轮 `e8219d74` 的回传 `SHA256SUMS` 里 `summary.json`/`summary.md` 两项与回传目录中的实际文件不匹配，原因是在提交 `1feda56` 时快照就已用后续版本分析器重新生成过（`analyze()` 会写入当前时间戳，内容等价但字节不同）。其余四次运行的回传产物本轮已核对，`SHA256SUMS` 除自引用项外全部匹配。

## 4. 本轮明确未验证的五项

第一，`PROJECT_SPEC.md` 第 5.3 节的 `SLO Goodput` 未测。原因是本轮没有预先定义 SLO 延迟约束，事后挑一个阈值再算 goodput 不构成合规的指标。文档里显式标为未执行，没有补数字。

第二，`Eviction Latency` 的累计成本未汇总成指标。已有的是淘汰次数（`radix` 每档位 81 至 84 次、`pressure` 23 次）与单次耗时分布（`evict_ms` 的 p50/p95/max），6.6 节按"次数 × p50"做过量级估算，但没有把累计时间作为独立指标列出。

第三，输出吞吐仍是旧口径。整改修复了 `v02_bench.py` 与 `v02_analyze.py` 的预热统计缺陷（预热曾进入引擎侧命中率、引擎 token 数、排队等待；吞吐分母曾用含预热的整段场景时间），并新增 `measure_wall_s` 与 `throughput_basis` 以及 3 项回归测试。可准确恢复的指标已用新逻辑重算并覆盖快照，但吞吐无法从旧数据恢复（旧 `bench.json` 没有记录预热结束时刻），需补跑基线场景。

第四，`PROJECT_SPEC.md` 第 5.4 节的"GPU 计时正确处理异步执行和同步边界"只做到探针级拆分：`forward`（提交）与 `sync`（`copy_done.synchronize()`）分开记录，客户端计时边界是 SSE chunk 到达。没有做 CUDA event 级或 Nsight 级的 kernel 时长校准，因此"6.5 ms 对 1.2 ms 下界"是量级判断而非精确 kernel 归因，也无法据此把剩余耗时归到 CPU 发射。

第五，`PROJECT_SPEC.md` 第 5.5 节列的六项缓存正确性里，引用计数泄漏、并发 dedup 活页释放、块回收后脏读三项只做了间接观察（`cache` 事件的 `protected`/`evictable`/`free_pages` 字段），没有写断言式的越界测试；上游 `cache.py:70-74` 的 dedup 释放活页风险本轮没有并发窗口可触发。"刚好接近容量"的中间页池（4096 至 8192 页）也没有测。

## 5. 已知的方法论薄弱点

第一，五次运行跨了两张物理卡（首轮 GPU2，其余 GPU3），没有做卡间交叉对照，因此跨运行的绝对值差异不能完全排除卡间贡献。文档的对策是所有跨档位结论只用三次中位数比值与方向，不用单次绝对值。

第二，实验机是 128 核共享节点，三次运行期间 load average 一直在 20 以上，其他用户同时跑 CPU 任务。这直接造成了窗口时长 4 至 6 倍的离散。虽然每步指标稳定，但"客户端 p50 的区间倍数"本身也受此影响，`naive` 的 TTFT p50 区间倍数达到 1.98 至 5.91。

第三，`radix-ns` 与 `pressure` 两个档位只有一次样本，它们的数字只能当作量级参考；这一点在 6.7 节开头与第 7 节都写明了。

第四，S2 各场景只有 16 个请求、S4 只有 24 个，样本量不足以支撑"调度不公"或"长尾"层面的强结论；本轮没有复现 decode 饥饿，只能说明该到达密度与 prefill 规模不足以制造饥饿。

## 6. 需要审核者裁决的四个问题

第一，"跨档位输出文本哈希不一致"的定性是否成立。本项目判为"缓存语义没有被破坏"，依据是第 3.3 节的受控实验与跨运行噪声基线，并援引 `PROJECT_SPEC.md` 第 5.5 节"不要求所有不同 GPU Kernel 的浮点输出逐位一致"。需要确认的是：这个判据（路径内确定性 + 语义等价人工核对 + 数值容差）是否足以覆盖第 5.5 节的要求，还是必须补一个"同一 prompt 在不同缓存状态下逐 token 等价"的强断言（本项目认为在现有机制下这个断言不成立，因此没有把它作为验收条件）。同时希望就"是否需要在 V0.3 前用 logits 对照证实机制假设"给意见。

第二，未执行的两项指标（`SLO Goodput`、淘汰累计成本）是否必须在 V0.2 验收前补齐。本项目的判断是可以在文档中显式标注为未执行、留到 V0.3 与优化对照一起测，因为这两项在没有 SLO 定义、没有优化改动的情况下参考价值有限。吞吐旧口径则建议按"工具已修 + 补跑基线场景"处理，不重做全部实验。

第三，"每步 CPU 开销是主要瓶颈"目前只是假设，其证据强度是否足够支撑进入 V0.3 的实现阶段。现有证据是量级对比（6.5 ms 对 1.2 ms）、机制观察（batch 中位数 1、GPU 利用率 10%）与 overlap 消融（关闭后 TPOT 翻倍），但缺少 CUDA Graph 对照与 kernel 级别的拆分。本项目的计划是先做 `--cuda-graph-max-bs 8` 对照再决定实现，希望在这一点上得到"是否应该先做更细的 Profiling"的意见。

第四，本轮整改修复了预热统计缺陷，影响的是命中率、引擎 token 数与排队等待（可恢复，已重算）以及吞吐（不可恢复，需补跑）。希望确认这种处理方式（可恢复的重算并覆盖快照、不可恢复的标注旧口径而非估算）是否符合项目对数据可追溯性的要求。

## 7. 材料清单

| 材料 | 路径 | 用途 |
| --- | --- | --- |
| 基线实验报告 | `docs/experiments/v02-baseline.md` | 口径、结果、波动、正确性论证、候选问题排序 |
| 测量工具设计 | `docs/design/v02-harness.md` | 组件划分、事件定义、客户端口径、已知局限 |
| 验收自检 | `docs/experiments/v02-acceptance.md` | 按 PROJECT_SPEC 第 4 至 6 节逐条标注状态 |
| CPU 微基准 | `docs/experiments/v02-cpu.md` | 前缀缓存数据结构在 CPU 侧的成本趋势 |
| Trace 适配 | `docs/experiments/v02-trace.md` | Mooncake Trace 字段核查、重建与偏差 |
| 上游调研 | `docs/research/upstream-2026-12.md` | 候选问题来源、Issue 状态、反面证据与实测后优先级 |
| 首轮快照 | `results/v02-baseline-20261214T074723Z-e8219d74/` | 四档位基线的可核对摘要与全文件 SHA256 |
| 重复与复用快照 | `results/v02-repeat-20261214/` | 四次运行的摘要、正确性结果与哈希清单 |
| 测试 | `tests/test_v01.py`、`tests/test_v02.py` | 48 项单元测试，覆盖探针事件、客户端口径、分析聚合与正确性比较 |
