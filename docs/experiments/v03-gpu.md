# V0.3 GPU 端到端对照：淘汰优化原型与原版（单卡 RTX 4090）

## 1. 目标与前提

V0.3 的待验证假设是：在真实单卡服务里，`RadixPrefixCache` 每次淘汰的整树遍历与建堆开销是否值得改成增量候选集合/持久化惰性堆。调研（`docs/research/v03-eviction.md`）和 CPU 微基准（`docs/experiments/v03-cpu.md`）已经证明局部 CPU 成本真实存在但只在特定规模/频率下明显；本文回答端到端问题。

必须同时满足三个前提，否则性能对照没有意义：

1. 使用**整改后的正式测量窗口**：每个场景先发两个预热请求，`bench.json` 的 `measure_wall_s` 从预热结束开始计算，客户端 TTFT/TPOT/E2E 只统计正式请求，吞吐分母是正式窗口；`summary.json` 的 `throughput_basis` 必须为 `measure_window_excludes_warmup`。V0.2 旧结果中吞吐分母包含预热，本文不引用旧口径吞吐计算任何优化收益。
2. 复用 V0.2 的固定底座、模型、页大小、输入负载、采样设置与测量工具，只改变被测变量 `cache_type`。原版 `radix` 是一个档位，候选 `radix-set`、`radix-heap` 与它在同一组场景、同一页池下对照；`pressure`（2048 页池、S3-reuse）用于观察更频繁的淘汰。
3. 保留原版实现与回退方式。候选类型是 `scripts/v03_cache.py` 在运行期注册的子类，不改 `third_party/mini-sglang`；不传候选 `--cache-type` 时行为与原版完全一致。

环境与固定参数：Qwen3-0.6B（修订 `c1899de289a04d12100db370d81485cdf75e47ca`，bf16）、Mini-SGLang `9a91cfafe754aa85daee49998176275667eb58f2`、单张 RTX 4090（授权 GPU3，`GPU-e4bfc7c6-f546-475b-0999-58541c9b1004`，驱动 550.144.03，CUDA 12.4）、CPython 3.12.12、torch 2.9.0+cu128；`--page-size 1`、`--cuda-graph-max-bs 0`、`--max-running-requests 8`、`--max-prefill-length 2048`、`--max-seq-len-override 2560`，页池常规 16384、压力档 2048。

## 2. 档位与场景

- `radix`：原版前缀缓存 + overlap 调度，作为原版基线；补齐正式窗口下的原版吞吐基线也用它。
- `naive`：关闭前缀复用，用来补正式窗口下的无缓存基线；只在一次完整运行的同一批环境里测到一次，原因见第 3 节。
- `radix-set`（方案 A）：增量维护可淘汰叶子集合，仍每次 heapify；用于区分"消除树遍历"与"消除建堆"各自的贡献。
- `radix-heap`（方案 B）：在方案 A 上增加持久化惰性最小堆，用于验证"消除建堆"端到端是否有增益。
- `pressure` / `pressure-set` / `pressure-heap`：与 `radix` 组使用不同的 2048 页池和 S3-reuse 场景（8 个 1024-token 上下文各连续发 3 次），用于把淘汰频率压低到更接近上游 issue 描述的压力方向；注意这个档位的 TTFT 大量来自保守淘汰后的重算，不等于"淘汰成本"。`pressure` 是这三个档位中唯一不含候选改造的原版对照，因此 S3-reuse 的正确性基线选它。

基础场景沿用 V0.2：`S1-multiturn`（系统提示 + 5 轮对话）、`S2-c1/c2/c4/c8`（16 请求、不同并发）、`S4-arrivals`（每 250 ms 到达请求，同时 4 个长输出请求在解码）。每个场景两个预热请求不计入统计；`temperature=0`、`top_k=1`、`ignore_eos=True`。

## 3. 运行记录与阻塞

V0.3 的 GPU 时段是共享服务器上的抢占式使用，期间多次受到其他用户任务的影响。所有尝试都保留在本地 `results/returned/` 和服务器个人目录，不用失败运行的数据补成"成功"。

| 时间（UTC） | 结果目录后缀 | 结果 | 说明 |
| --- | --- | --- | --- |
| 2026-12-14T14:17:26Z | `9bbf596c` | 失败，无测量 | 未加 `--v02-offline`，`prepare` 访问 `hf-mirror.com` 遇到 SSL EOF；之后改用已校验的离线模型缓存。 |
| 2026-12-14T14:20:11Z | `1c98426a` | 部分成功，整轮失败 | `radix` 完成且 cleanup `released=true`；`naive` 运行期间另一用户 `lj` 的 `run_baseline.py` 占用了 GPU3（pid 1429047/1431493），naive 的 cleanup `released=false`，随后 `radix-set`/`radix-heap`/`pressure*` 均因空闲检查失败。该轮不作为正式对照；仅记下 radix 在正式窗口下 79 次淘汰、累计约 19.4 ms 的旁证，不参与统计。 |
| 2026-12-14T17:25:33Z | CPU 验收 `eb47696b` | 失败，未进入 GPU | 服务器上 `results/v03-cpu-*` 原始目录因 `.gitignore` 的过宽例外变成未跟踪文件，远端 clean 检查失败；已把例外收窄到已提交快照的精确路径（提交 `3d6ff59`），并把两份未跟踪结果目录移出仓库后重试。这是流程缺陷，不是 GPU 测量结果。 |
| 2026-12-14T17:26:44Z | `9c560d55` | **成功，全部 7 档位** | 本轮主结果之一：radix、naive、radix-set、radix-heap、pressure、pressure-set、pressure-heap 全部退出码 0、cleanup `released=true`、`status=done`。 |
| 2026-12-14T17:49:00Z | `8ce3349c` | 六档位成功、naive 失败 | `pressure-heap`、`pressure-set`、`pressure`、`radix-heap`、`radix-set`、`radix` 完成；`naive` 启动前 GPU3 被另一用户 `jq` 的 `finetune.py` 占用（8696 MiB），6 次空闲检查失败，`naive` 无数据，整轮 `status=failed`。六个已完成档位保留使用。 |
| 之后 | — | 第三次完整重复未执行 | GPU3 持续被 `jq` 的任务占用，直到本文档定稿前仍未释放；按用户"继续等待 GPU3"的指示，没有改用其他 GPU，也没有与其他用户共享计时窗口。因此候选档位的有效重复是 2 次（其中 naive 只有 1 次），不是计划中的 3 次。 |

`--v02-offline` 只是不访问网络、复用已校验模型快照；`prepare` 仍复核模型配置和权重 SHA256。上述成功的两次运行都在同一个 GPU3、同一个提交（`3d6ff59`）、同一套参数下完成；失败轮次的日志与退出码留在回传目录，未并入统计。

## 4. 正式测量窗口下的基线吞吐补齐

V0.2 的吞吐分母包含预热，不能用于比较优化收益。V0.3 的第一轮成功运行 `9c560d55` 同时跑出了 `radix` 和 `naive`，其 `bench.json` 均有 `measure_wall_s`，summary 的 `throughput_basis` 全部为 `measure_window_excludes_warmup`。下面给出这一轮的**原版正式窗口吞吐基线**；由于后续轮次 naive 被其他用户占用，只有一个同批干净的 naive 样本，不能据此宣称 3 次重复的 naive 吞吐中位数。相对值均以 `radix / naive` 表示（低于 1 表示 radix 更快）：

| 场景 | TTFT p50 radix / naive（ms） | 比值 | TPOT p50 radix / naive（ms） | 比值 | 输出 tok/s radix / naive | 比值 | 正式窗口 radix / naive（s） |
| --- | --- | ---: | --- | ---: | --- | ---: | --- |
| S1-multiturn | 77.216 / 116.526 | 0.663 | 7.228 / 8.670 | 0.834 | 116.8 / 87.9 | 1.329 | 2.698 / 3.582 |
| S2-c1 | 57.974 / 139.291 | 0.416 | 7.239 / 10.160 | 0.713 | 117.9 / 69.0 | 1.709 | 8.551 / 14.615 |
| S2-c2 | 66.916 / 123.130 | 0.543 | 10.836 / 10.493 | 1.033 | 147.2 / 142.2 | 1.035 | 6.846 / 7.087 |
| S2-c4 | 45.349 / 82.254 | 0.551 | 8.156 / 9.108 | 0.895 | 267.2 / 314.1 | 0.851 | 3.776 / 3.209 |
| S2-c8 | 42.713 / 123.212 | 0.347 | 8.407 / 11.942 | 0.704 | 462.4 / 364.4 | 1.269 | 2.180 / 2.766 |
| S4-arrivals | 46.414 / 38.333 | 1.211 | 8.040 / 7.442 | 1.080 | 472.0 / 475.2 | 0.993 | 4.966 / 4.933 |

这张表有两个和 V0.2 一致的提醒：第一，radix 的收益依场景不同，S2-c4 的正式窗口吞吐甚至低于 naive（0.851×），S4 的 TTFT 反比 naive 高（1.211×），因此"前缀缓存总是更快"不成立；第二，由于共享节点负载高、只有一个 naive 样本，单场景的绝对值波动仍然很大（例如同一运行的窗口从 2.18 s 到 14.6 s）。它完成了"补齐正式窗口原版吞吐基线"的必要工作，但不支撑精细的跨档位吞吐比较。V0.2 的旧口径吞吐值在本文档里没有用于任何优化收益计算。

## 5. 淘汰事件与端到端指标

### 5.1 档位级淘汰统计

下表来自 `summary.profiles[*].engine`（整个服务进程生命周期），以及原始 `scheduler.jsonl` 里带 `e=evict` 的事件。`窗口` 指 `engine.window_s`（首请求到末 token，包含场景间 idle），`活跃窗口` 指各场景 `measure_wall_s` 之和。由于每次 `v02.py run` 都为每个档位单独拉起一个服务进程，"淘汰次数/耗时"是档位级统计，不是某个场景单独的值。

| 运行 | 档位 | 淘汰次数 | 淘汰均值 ms | 累计 ms | 窗口 s | 活跃窗口 s | 占活跃窗口 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `9c560d55` | radix | 87 | 0.185 | 16.10 | 186.27 | 29.02 | 0.056% |
| `9c560d55` | radix-set | 78 | 0.261 | 20.36 | 123.17 | 27.99 | 0.073% |
| `9c560d55` | radix-heap | 84 | 0.378 | 31.75 | 130.50 | 31.04 | 0.102% |
| `9c560d55` | pressure | 23 | 0.250 | 5.75 | 15.93 | 15.01 | 0.038% |
| `9c560d55` | pressure-set | 23 | 0.404 | 9.29 | 17.97 | 16.86 | 0.055% |
| `9c560d55` | pressure-heap | 23 | 1.836 | 42.23 | 30.35 | 24.42 | 0.173% |
| `9c560d55` | naive | 0 | — | 0 | 196.79 | 36.19 | 0 |
| `8ce3349c` | radix | 82 | 0.913 | 74.87 | 306.38 | 45.05 | 0.166% |
| `8ce3349c` | radix-set | 79 | 0.131 | 10.35 | 120.21 | 28.71 | 0.036% |
| `8ce3349c` | radix-heap | 75 | 0.331 | 24.83 | 218.69 | 27.64 | 0.090% |
| `8ce3349c` | pressure | 23 | 1.001 | 23.02 | 23.16 | 18.68 | 0.123% |
| `8ce3349c` | pressure-set | 23 | 0.355 | 8.16 | 16.32 | 15.24 | 0.054% |
| `8ce3349c` | pressure-heap | 23 | 0.282 | 6.49 | 13.69 | 12.83 | 0.051% |
| `8ce3349c` | naive | — | — | — | — | — | 缺失（GPU3 被占用） |

要点：

- 在两种窗口口径下，所有档位的淘汰累计耗时都远小于 1% 的推理时间；最不利的 `pressure-heap` 在 `9c560d55` 也只有活跃窗口的 0.17%。即便把这份淘汰时间完全归零，端到端窗口变化也顶多是千分之几，远小于同机负载造成的 2～4 倍窗口波动。
- 候选与原版的淘汰均值在两次运行里**方向相反**：`9c560d55` 中 `radix-heap` 0.378 ms 高于 `radix` 0.185 ms，`pressure-heap` 1.836 ms 高于 `pressure` 0.250 ms；`8ce3349c` 中 `radix-heap` 0.331 ms 低于 `radix` 0.913 ms，`pressure-heap` 0.282 ms 低于 `pressure` 1.001 ms。`radix-set` 与 `pressure-set` 也出现类似方向反转。两次运行的服务档位顺序不同（第一轮从 radix 到 pressure 顺序，第二轮反过来），且共享节点 load average 在 18–25 上下波动，这些因素足以盖过毫秒级差异。因此这组数据不能支持"候选淘汰更快"或"更慢"的稳定结论；它只再次确认淘汰累计量在当前配置下不是端到端主项。
- 候选结构计数（原始事件字段）：`radix-heap` 的 `candidates` 最大 16、`heap_len` 最大 33～34，整个 5～6 个基础场景累计 `heap_stale_pops=100`、`heap_compactions=0`、`heap_refreshes=0`（这里的 refreshed 计数按窗口差分，刷新发生在匹配路径而非淘汰窗口，详见 `v03-cpu.md` 的计数器含义）。`pressure` 组在每次淘汰后候选数、堆长均归零。也就是说，在这批 16k 页池、小候选规模的真实负载里，惰性堆没有积累到触发压缩，它的维护成本主要是读路径上的版本入堆和逐次淘汰的元组弹出。对照 CPU 微基准里 64k/256k 规模下的收益，这里没有足够的树规模让它发挥。

### 5.2 端到端指标（代表场景）

下面的数值都是正式窗口下的单次运行绝对值；全部 7 档位、全部 6 个基础场景的逐次结果见快照 `results/v03-gpu-20261214/comparison.md`（自动汇总，含每个场景的原始逐次值和中位数比值）。表中 `TTFT`、`TPOT` 单位为 ms，`tok/s` 为正式窗口输出吞吐。

| 场景 | 运行 | radix TTFT/TPOT/tok/s | radix-set 同指标 | radix-heap 同指标 | pressure 三档对应 |
| --- | --- | --- | --- | --- | --- |
| S1-multiturn | `9c560d55` | 77.2 / 7.23 / 116.8 | 79.6 / 7.80 / 105.0 | 121.2 / 8.90 / 86.7 | — |
| S1-multiturn | `8ce3349c` | 204.7 / 10.71 / 64.9 | 64.2 / 8.31 / 97.4 | 75.4 / 6.99 / 97.7 | — |
| S2-c8 | `9c560d55` | 42.7 / 8.41 / 462.4 | 69.6 / 8.85 / 520.4 | 89.3 / 9.82 / 568.5 | — |
| S2-c8 | `8ce3349c` | 150.4 / 13.98 / 305.3 | 45.1 / 8.17 / 608.3 | 62.9 / 8.90 / 643.3 | — |
| S4-arrivals | `9c560d55` | 46.4 / 8.04 / 472.0 | 40.2 / 7.85 / 473.2 | 90.5 / 11.84 / 384.2 | — |
| S4-arrivals | `8ce3349c` | 105.5 / 13.39 / 336.1 | 43.0 / 9.63 / 465.3 | 43.9 / 7.84 / 471.8 | — |
| S3-reuse | `9c560d55` | — | — | — | pressure 58.3 / 7.96 / 100.7；pressure-set 64.6 / 9.20 / 89.7；pressure-heap 211.2 / 11.46 / 61.9 |
| S3-reuse | `8ce3349c` | — | — | — | pressure 138.4 / 9.07 / 81.0；pressure-set 91.1 / 8.05 / 99.2；pressure-heap 56.5 / 7.01 / 117.8 |

逐次看，候选在一轮大幅领先、下一轮又大幅落后（例如 S2-c8 的 radix-heap 相对 radix 的 TTFT：第一轮 89.3 vs 42.7，第二轮 62.9 vs 150.4），但这两轮的档位执行顺序相反、系统负载不同，淘汰累计只占活跃窗口 <0.2%，无法把差异归因于缓存实现。用两次运行的中位数比值当作"效果"会同时把系统负载的差异误归给缓存，因此本报告不这样做；只报告逐次值和范围。

### 5.3 显存与 GPU 利用率

- 整卡显存：radix、radix-set、radix-heap 的 p50 均为 3680 MiB，p90/p95 为 3680 或 3720 MiB；naive 为 3760 MiB；pressure 三档为 2060/2112/2112 MiB。这些差异与各自配置和显存分配粒度有关，与候选实现无关，没有观察到候选实现改变整卡显存。候选结构的额外内存是 CPU 侧 Python 对象（见 CPU 实验：512 叶子约 +95 KiB），不在 GPU 显存里。
- GPU 利用率均值在 3.5%～5.9% 之间、p50 为 0%（大部分时间没有 kernel），与 V0.2 的观察一致：这个 0.6B 模型和当前负载不是 GPU 算力受限，不能用"GPU 忙"解释端到端差异，也不能从 GPU 利用率判断候选收益。
- 这些数来自 `summary.profiles[*].gpu`（`nvidia-smi -lms 250` 的整卡采样）；压力档的显存较低是因为 2048 页池，而非优化结果。

## 6. 正确性：跨档位输出与缓存语义

缓存语义由独立的 CPU 差分验证覆盖，见 `v03-cpu.md`：5 个 seed × 200 步随机轨迹在淘汰 token 集合、命中长度、size_info、叶子路径和时钟调用次数上三种实现一致；共享前缀分裂、活动请求保护、淘汰后重算、重复访问、容量边界五个定向用例全部通过。GPU 侧再用 `scripts/v02_correctness.py` 对每次回传的 `client.jsonl` 做离线比较：

| 运行 | 场景 | baseline | 候选与 baseline 的文本哈希一致率（候选 / baseline） | 同档位内重复请求不一致 |
| --- | --- | --- | --- | --- |
| `9c560d55` | S1 | radix | radix-set 1.0，radix-heap 1.0 | 0 |
| `9c560d55` | S2-c1 | radix | radix-set 1.0，radix-heap 1.0 | 0 |
| `9c560d55` | S2-c2 | radix | radix-set 1.0，radix-heap 1.0 | 0 |
| `9c560d55` | S2-c4 | radix | radix-set 0.6875，radix-heap 0.8125 | 0 |
| `9c560d55` | S2-c8 | radix | radix-set 0.625，radix-heap 0.4375 | 0 |
| `9c560d55` | S4 | radix | radix-set 0.8333，radix-heap 0.8333 | 0 |
| `9c560d55` | S3-reuse | pressure | pressure-set 1.0，pressure-heap 1.0 | 0 |
| `8ce3349c` | S1/S2-c1/S2-c2 | radix | radix-set 1.0，radix-heap 1.0 | 0 |
| `8ce3349c` | S2-c4 | radix | radix-set 1.0，radix-heap 1.0 | 0 |
| `8ce3349c` | S2-c8 | radix | radix-set 0.75，radix-heap 0.75 | 0 |
| `8ce3349c` | S4 | radix | radix-set 0.75，radix-heap 0.75 | 0 |
| `8ce3349c` | S3-reuse | pressure | pressure-set 1.0，pressure-heap 1.0 | 0 |

解读：

- 高淘汰压力的 S3-reuse 在两次运行里三种 pressure 档位与压力原版的输出哈希全部一致，且档内重复 8 个 prompt 不一致数为 0。这是对"候选缓存保存/淘汰/重算没有破坏复用出正确输出"最直接的真实服务证据。
- 基础场景里候选与 radix 的文本哈希一致率在 0.4375～1.0 间；V0.2 已经证明同一 prompt 在冷启动整段 prefill 与命中后 extend prefill 两条 FlashInfer 路径上会因 bf16 归约顺序产生语义等价改写，同一档位跨运行的一致率也只有约 0.89～0.91。V0.3 的候选差异没有超出这个路径依赖的波动范围，且 `radix-set`/`radix-heap` 与 `radix` 命中率逐场景完全相同（S1 0.7718、S2 0.0051～0.0052、S4 0.0066），说明缓存复用语义和页管理没有改变。尽管如此，本报告不声称"候选逐位等价"；逐位等价只在 CPU 缓存层验证里成立，GPU 层只到项目要求的语义等价/数值容差边界，未采集 logits。
- 与 V0.2 相同，跨档位文本哈希不一致本身不用于判定缓存错误；如果后续要把它升级成数值级结论，需要新增同一请求的 logits 对照或固定计算路径的实验。

## 7. 结论、取舍与止损

**结论：** 在这个固定的小模型、单卡、`page_size=1`、默认 16,384 页池、V0.2 负载下，GPU 端到端没有可重复的候选收益。淘汰累计耗时占正式活跃窗口不到 0.2%，候选与原版在两次有效运行里的胜负方向相反，系统窗口/TTFT 波动远大于候选可能带来的改变；这与 CPU 微基准的判断一致：局部固定成本真实存在，但它不是当前配置下的端到端瓶颈。无法证明候选会加速，也没有足够证据说它会显著退化；数据只说明当前测量无法分辨小于约 0.2% 的理论上限。

**取舍：**

- 不把 `radix-set` 或 `radix-heap` 设为默认；默认保持 `radix` 原版路径，候选通过显式 `--cache-type` 开关选择。回退只需去掉候选档位或把 `cache_type` 改回 `radix`。
- 保留两个候选类与实验脚本，作为后续"缓存池放大、叶子数到数千、淘汰频率足够高"场景的起点；不声称它们已在通用 LLM Serving 上验证。CPU 数据说明方案 B 的收益依赖树规模和读/淘汰比例，且存在陈旧条目和读路径的负收益；方案 A 风险更低但收益也更小。
- V0.3 的这次 P1 假设在当前配置下按"局部成立、端到端未证实"结项。按照项目规范，不把未证实的收益写成优化成果；如果继续追求端到端收益，应先把缓存池/分支规模推到能占窗口 ≥1% 的压力档，或者把这一项放到 P1 池中排后，先做更有可能影响每步开销的方向（例如 V0.2 留下的 CUDA Graph / CPU launch 对照）。后者是下一阶段建议，本轮没有执行。

**局限：**

- 有效候选对照只有 2 次，naive 只有 1 次；计划中的 3 次重复因 GPU3 被其他用户占用而未完成。每次运行内部各档位是顺序执行的，没有跨机器/跨卡交叉；两次运行的档位顺序不同，负载也不同，无法把运行间差异完全分解为缓存实现与系统噪声。
- 共享节点 load average 约 18–25（更早的尝试期间可达 30–50），同一档位的窗口、TTFT 和淘汰均值在两次间差 2～4 倍；`summary` 的引擎窗口包含场景间 idle，而淘汰只发生在请求处理期间，因此份额取决于分母定义；本报告同时给出 `engine.window_s` 与各场景 `measure_wall_s` 之和两种口径（表 5.1 用活跃窗口）。
- 探针的 `evict` 事件记录的是 `_allocate` 中的淘汰阶段耗时，不包含页表写入、后续 forward 或网络；它不等同于端到端额外开销。候选的统计字段只在淘汰事件快照中记录，没有每个请求的树节点数/叶子数完整分布；`heap_compactions=0` 只说明本批负载没有触发压缩，不代表更大规模下不会触发。
- 2,048 页池的压力档把重算占比推高，TTFT 差异主要由重算调度决定；该档位只能作为"高频淘汰场景"的参考，不能用来分离淘汰本身的端到端影响。未执行 4096/8192 页中间压力档、真实 Trace 混合负载或 logits 数值对照。

## 8. 复现与数据位置

在已授权单卡、本地与 GitHub 同步、GPU3 空闲时，从 Windows 工程根目录运行（两个候选档位和对应原版一起跑；`--v02-offline` 使用已校验的离线模型快照）：

```powershell
$env:UV_CACHE_DIR = "$env:TEMP\agentserve-uv-cache"
uv run python scripts/workflow.py --v02-gpu GPU-e4bfc7c6-f546-475b-0999-58541c9b1004 --v02-offline --v02-profiles "radix,naive,radix-set,radix-heap,pressure,pressure-set,pressure-heap"
```

注意：不要同时运行两个工作流或与其他 GPU 任务共享时段；`v01.preflight` 要求指定卡无计算进程、GPU 利用率 0 且空闲显存 ≥ 8 GiB。该轮实验后 GPU3 被 `jq` 的 fine-tune 占用，第三次重复未执行，但所有已成功档位的 `profile.json` 均记录 `cleanup.released=true`、`process_group_stopped=true`；失败档位也保留了退出码和日志。

本次两个有效运行（commit `3d6ff599072acbfd53e126ffdc468e0c1791fdf0`）：

- `results/returned/v02-server-20261214T172644Z-9c560d55/`（`9c560d55`）：主运行，7 档位成功；`summary.json`、`summary.md`、`run.json`、`run.remote.log`、各档 `scheduler.jsonl`/`gpu.csv`/场景 `client.jsonl` 原始数据在本地保留，`correctness.json`/`correctness.md` 已离线生成。
- `results/returned/v02-server-20261214T174900Z-8ce3349c/`（`8ce3349c`）：第二轮，6 档位成功、naive 缺失（GPU3 被 `jq` 占用）；同样有 `summary`、`correctness` 与原始档位数据。
- 轻量快照写入 `results/v03-gpu-20261214/run1/` 与 `run2/`（只保留 `run.json`、`prepare.json`、`summary.json`、`summary.md`、`correctness.json`、`correctness.md`、`commit.txt`、`exit.txt`、`model-path.txt`、`SHA256SUMS`、`hashes.txt` 和说明 README），`comparison.md` / `comparison.json` 是 `scripts/v03_aggregate.py` 对两轮回传目录的汇总，可直接复算场景级与档位级比值。
- 失败运行 `results/returned/v02-server-20261214T142011Z-1c98426a/`、`results/returned/v02-server-20261214T141726Z-9bbf596c/` 与 CPU 验收失败目录 `results/returned/cpu-20261214T172533Z-eb47696b/` 也保留，作为阻塞和流程失败的原始证据；它们不进入本报告的任何统计。

`scripts/v03_aggregate.py` 读取 `summary.json` 的 `profiles[*].engine` 与 `scenarios[*][*]`，不依赖原始 JSONL 即可复算本文的档位级/场景级表中数字；若需核对候选结构计数，再读 `profiles/<name>/scheduler.jsonl` 里的 `e=evict` 事件。V0.3 的淘汰与计数实现见 `scripts/v03_cache.py`，性能/正确性口径见 `docs/experiments/v03-cpu.md`，上游调研、成熟方案与反面证据见 `docs/research/v03-eviction.md` 和 `docs/design/v03-eviction.md`。
