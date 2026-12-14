# V0.3 调研：RadixPrefixCache 淘汰路径的整树遍历与持久化惰性堆

本文是 V0.3 阶段的只读调研记录，调研日期为 **2026-12-14**。V0.3 当前唯一的主要性能假设是：原版 Mini-SGLang（固定 commit `9a91cfafe754aa85daee49998176275667eb58f2`）的 `RadixPrefixCache.evict()` 每次淘汰都要先整树遍历收集可淘汰叶节点、再重建堆，候选方案是持久化惰性淘汰堆。这篇文档要回答四个问题：这个开销在本地代码和 V0.2 实测里是否真实存在；上游 SGLang、SGLang-Omni 和 mini-sglang 自己目前有哪些实现、处于什么状态；在当前单卡 RTX 4090、Qwen3-0.6B、`page_size=1` 的配置下，它是否值得作为端到端优化去改；如果要改，mini-sglang 还缺哪些维护点、最小的验证实验应该怎么设计。本文没有修改项目代码、没有新增 GPU 实验，所有 V0.2 数据都来自仓库内已有记录与回传结果；所有上游资料均于 2026-12-14 通过 GitHub REST API、`raw.githubusercontent.com` 文件与 `patch-diff.githubusercontent.com` 的 PR diff 核对，具体核实方式在证据表中逐项标明。上一份 [upstream-2026-12.md](upstream-2026-12.md) 中因 GitHub 限流而标为"待核实"的 SGLang #46952 与 SGLang-Omni PR #1724，本次已通过 API/raw 重新核实；SGLang #53510 与 vLLM #68079 不在本轮范围，仍然是待核实状态。

## 1. 结论摘要

先把判断写在前面，后面各节再给出证据。

问题在代码层面是真实的：mini-sglang 的 `kvcache/radix_cache.py:148-175` 每次调用 `evict()` 都先执行 `_collect_leave_nodes_for_evict()`（`radix_cache.py:190-203`）做一次全树 DFS，再 `heapq.heapify(leave_nodes)`（`radix_cache.py:155-156`）；它既不维护"当前哪些节点是可淘汰叶子"的集合，也不保留跨调用的堆。V0.2 的 CPU 微基准已经证明单次淘汰耗时随树规模增长：125 / 500 / 2,000 条上下文、约 16k / 64k / 256k token 的缓存，淘汰 5% 的单次 p50 从 0.0390 ms 涨到 0.1408 ms、0.8392 ms，树节点数 129 / 517 / 2,084（`docs/experiments/v02-cpu.md` 第 3 节）。

在更大的系统里，这个问题有外部实证：SGLang issue #48623（2026-11-05）报告在约 5.5K 可淘汰叶子的池子上，每次 `evict_for_alloc` 中位数 5.5 ms、最大 38 ms，256 个请求的 wall time 从 2.0–2.5 s 变为 4.1–4.3 s；SGLang-Omni 的 #1724（2026-08-30 合并）用持久化堆在饱和后的 TTS/ASR soak 中拿到约 +19% qps 和 3–5 倍 qps 的改善；SGLang 的 legacy 修复 #48939（2026-11-06 打开，2026-12-11 仍在更新）用 20,000 个一 token 叶子的 CPU 合成测试把 200 次 `evict(1)` 从 0.48 s 降到 0.0008 s。**但这些收益都出现在叶子数、缓存规模或淘汰频率远高于我们当前实验配置的场景。**

对当前底座，结论要分两层。局部 CPU 成本是真实的、可测量的，但端到端占比很小：V0.2 三次常规 GPU 基线（`radix` 档，`--num-pages 16384`、`page_size=1`，即 16,384 token）分别发生 81 / 84 / 82 次淘汰，单次 p50 为 0.133 / 0.131 / 0.143 ms，用"次数 × 均值"算出的累计约 12.3 / 15.5 / 14.9 ms；相对 59.3 / 234.4 / 218.2 s 的服务窗口只占约 0.021% / 0.0066% / 0.0068%。即使把淘汰路径成本降为零，在这个配置和负载下能回收的时间也不足以在端到端上测出来（V0.2 三次重复的窗口波动本身达到 4–6 倍）。因此，**以"当前 4090、16,384 token 池、现有负载的端到端性能"为目标，证据不支持把持久化堆作为首要优化**；它更合适的定位是面向更大缓存池、更多并发分支或更高淘汰频率的扩展性改造，先做 CPU 原型的净收益与规模曲线，再决定是否值得进入 GPU 端到端实验。上游状态也支持谨慎：mini-sglang 的 `main` 仍是 `9a91cfa`（2026-05-17），`raw` 拿到的 `radix_cache.py` 与本地完全一致；SGLang 主线的 legacy `RadixCache.evict()` 仍在每次调用时重设堆，PR #48939 尚未合并；SGLang 的 `main` 已经维护 `evictable_leaves` 集合并引入可配置的 `eviction_strategy`，但它修的是"堆的重建"，不像 mini-sglang 还额外有"整树遍历"这一半开销。

## 2. 问题来源与当前底座代码路径

本项目最早在 `PROJECT_SPEC.md` 第 3 节把"Radix Cache 淘汰开销"列入 P1 候选池（参考线索是 SGLang #46952 与 SGLang-Omni PR #1724）。上游与本项目问题最直接对应的是 SGLang issue #48623（2026-11-05，标题即 "each eviction rebuilds a heap over all evictable leaves"），以及 SGLang-Omni 的 issue #1723（2026-08-25，"O(leaves) heap rebuild in radix cache eviction"）与 PR #1724（2026-08-25 提出、2026-08-30 合并）。V0.2 的 CPU 微基准（2026-12-14）在本地完整复现了"淘汰随树规模退化"的趋势，本轮的任务是把上游证据重新核实、拆解成熟方案，并判断它在当前底座上的价值。

### 2.1 原版实现（mini-sglang 9a91cfa）

问题集中在 `third_party/mini-sglang/python/minisgl/kvcache/radix_cache.py`：

- `RadixTreeNode`（`radix_cache.py:17-84`）用 `children: Dict` 保存子节点，`ref_count` 表示引用计数，`timestamp = time.monotonic_ns()` 作为 LRU 键；`__lt__`（`radix_cache.py:83-84`）直接按 `timestamp` 比较，所以它会参与 `heapq` 的排序。
- `RadixPrefixCache`（`radix_cache.py:101-111`）只有 `evictable_size` 与 `protected_size` 两个计数，没有维护"哪些节点当前是可淘汰叶子"的集合，也没有任何跨调用的堆或优先队列。
- `lock_handle()`（`radix_cache.py:113-130`）沿路径逐级加减 `ref_count`，在 0↔1 的边界上调整两个 size 计数；它不维护叶子集合，也没有锁对象。
- `match_prefix()`（`radix_cache.py:132-134`）与 `_tree_walk()`（`radix_cache.py:205-231`）在访问时刷新被遍历节点的 `timestamp`：整段命中时刷新沿途节点（`radix_cache.py:229`），部分命中分裂节点时刷新分裂出的节点（`radix_cache.py:225`）。
- `insert_prefix()`（`radix_cache.py:136-146`）在树中落下一个新节点（`value` 是 `indices[...].clone()`）；节点长度可以是多个 token（页对齐），一个节点承载一段连续前缀，而不一定是一个 token 一个节点。
- `evict()`（`radix_cache.py:148-175`）每次调用先 `_collect_leave_nodes_for_evict()`（`radix_cache.py:190-203`）从根做一次全树 DFS、收集 `is_leaf()` 且 `ref_count == 0` 的节点，再 `heapq.heapify(leave_nodes)`（`radix_cache.py:155-156`）；随后循环弹出 timestamp 最小的叶子，释放其 `value` 对应的索引，删除父子链接，若父节点变成叶子且 `ref_count == 0`（且非根）再 `heappush` 进本次的临时堆（`radix_cache.py:160-173`）。注意：即使只需要淘汰很少的页，它也要付出一次 O(树节点数) 的遍历和一次 O(可淘汰叶子数) 的建堆。
- 调用链：`scheduler/cache.py:42-54` 的 `allocate_paged()` 计算所需页数并调用 `_allocate()`（`cache.py:106-113`）；当空闲页不足时 `_allocate()` 计算缺口并调用 `prefix_cache.evict((needed_pages - free_pages) * page_size)`（`cache.py:106-113`）。因此淘汰发生在调度器线程准备 batch 的 `_prepare_batch()`（`scheduler/scheduler.py:204-217`）里，和分配、页表写入一起位于 decode/prefill 步的前置路径上。

### 2.2 触发条件与影响指标

触发条件有三层，缺一不可：一是 KV 池被填满到需要淘汰才能分配新页；二是树上有足够多的节点/可淘汰叶子，使全树遍历与建堆的固定成本显现；三是淘汰调用足够频繁，使单次成本累积起来。对多轮 Agent 场景而言，共享前缀会提高命中率、减少重算，但每轮新的 prompt 后缀和生成 token 会不断形成新的分支与叶子；会话数、轮数与历史长度共同决定了树的大小。V0.2 的 `radix` 档在 59–234 s 的窗口内发生 81–84 次淘汰，说明这个 16,384 token 的池子确实反复逼近容量上限，并不是"淘汰从不发生"。

对应到指标上，直接影响的是 Eviction Latency（`evict_ms`）与调度器准备 batch 的开销；如果单次淘汰足够大，它还会抬高被它推迟的 decode 步间隔（TPOT 尾延迟）或 prefill 的 TTFT。V0.2 baseline 记录的 `evict_ms` p50 是 0.13–0.14 ms，步内 `forward` p50 约 6.5 ms，`sync` p50 约 0.16 ms；从量级上说，单次淘汰大约是一次 decode forward 的 2%，而它发生的频率只有每几十个 decode 步一次。

### 2.3 本地复现成本

本地复现这个问题的 CPU 侧成本很低。仓库已有 `scripts/v02_cpu.py`，它直接实例化未修改的 `RadixPrefixCache`，用 CPU 张量模拟页表，在 125 / 500 / 2,000 条 512-token 上下文的规模上测量 insert、match、部分命中、冷未命中与 5%/25% 淘汰；也可以照 `tests/core/test_cache_allocate.py` 的方式用 `minisgl.core.Context(page_size=...)` 与 `CacheManager` 在纯 CPU 上构造小规模正确性用例。GPU 侧需要已授权的单卡 4090 与 `scripts/v02.py` 的基准流程，V0.2 已留下 `--num-pages 16384`（以及 `pressure` 档的 2,048）下的数据，若要复现高压力场景可以改小页池；若要做端到端 A/B，则还需要实际实现并跑对照，这部分本轮没有做。上游 SGLang 的规模数据需要其自身代码与相应硬件，本轮无法在本地复现，只能把它们当作外部证据。

## 3. 本地已有测量与规模现实

### 3.1 V0.2 CPU 微基准（直接测到规模化退化）

`docs/experiments/v02-cpu.md` 第 3 节的原始数据（提交 `ba60d41`，结果目录 `results/returned/v02-cpu-20261214T083006Z-fa78cf22`；脚本 `scripts/v02_cpu.py`）：

| 缓存规模（token） | 上下文条数 | 树节点数 | 淘汰 5% 单次 p50（ms） | 淘汰 25% 单次 p50（ms） |
| ---: | ---: | ---: | ---: | ---: |
| 16,383 | 125 | 129 | 0.0390 | 0.0407 |
| 64,376 | 500 | 517 | 0.1408 | 0.2059 |
| 256,330 | 2,000 | 2,084 | 0.8392 | 2.2342 |

这个实验已经在本地验证了代码路径的代价结构：整树 DFS 的成本随树节点数增长，堆与弹出成本随可淘汰叶子数和一次淘汰的 token 数增长。这里的缓存规模是"去重后的唯一 token 数"（125 条 512-token 上下文共享 384-token 前缀，唯一 token 数是 384 + 125×128 = 16,384，与表中 16,383 对应）；树节点数约等于上下文条数而不是 token 数，说明每个节点承载的是一段连续前缀（平均约 127 token/节点），节点数随分支/段数增长，而不是"一 token 一节点"。

`v02-cpu.md` 第 4 节曾按"16,384 页 × 512 token/页 = 800 万 token"做线性外推，指出单次淘汰可能到几十毫秒。这个外推需要纠正使用边界：那是假设 page_size=512 的配置，而 V0.2 的 4090 实验实际是 `--page-size 1`、`--num-pages 16384`，即 16,384 token 的页池（`docs/experiments/v02-baseline.md` 第 2 节），fi 后端本身也只接受 `page_size=1`（`attention/fi.py:57,66`；`engine/engine.py:222-225` 在 4090 这样的 pre-Hopper 设备上自动选 `fi`）。单张 24GB 卡按 112 KiB/token 也装不下 800 万 token，因此这个外推不能作为当前底座值得优化的证据。

### 3.2 V0.2 GPU 基线中的淘汰（已发生的真实调用）

从仓库内已提交的摘要文件 `results/v02-baseline-20261214T074723Z-e8219d74/summary.json` 与 `results/v02-repeat-20261214/{dd151df8,06c0cef8}/summary.json` 读取 `profiles.<profile>.engine` 的 `evict_ms`、`evictions`、`window_s`（回传原始目录为 `results/returned/v02-server-...`）：

| 运行 | 档位 | 服务窗口（s） | 淘汰次数 | 单次 p50（ms） | 单次均值（ms） | 累计（次数×均值，ms） | 占窗口比例 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| e8219d74 | radix | 59.302 | 81 | 0.133 | 0.152 | 12.31 | 0.021% |
| dd151df8 | radix | 234.429 | 84 | 0.131 | 0.184 | 15.46 | 0.0066% |
| 06c0cef8 | radix | 218.171 | 82 | 0.143 | 0.182 | 14.92 | 0.0068% |
| e8219d74 | pressure | 41.404 | 23 | 1.498 | 1.858 | 42.73 | 0.103% |

（累计值是用存储的 `count × mean` 计算的，原始逐事件样本在回传目录的原始数据里；`evict_ms` 统计的是 `evict` 调用本身。关闭 overlap 的 `radix-ns` 档为 78 次淘汰、均值 0.924 ms、累计约 72 ms、窗口约 320.3 s，约占 0.022%，量级结论不变，但其绝对值受关闭 overlap 后测量方式影响，不用于与 radix 档直接比较。）`pressure` 档把池子压到 2,048 token 后出现 23 次淘汰、单次均值 1.858 ms，但 V0.2 baseline 第 6.4 节已经指出，这个档位的 TTFT 被重算抬高到 233 ms，淘汰本身不是主因；它说明的是"淘汰频繁"并不等于"淘汰主导"，更不等于"重建堆主导"。

"占窗口比例"是一个上界估算，不是因果实验：淘汰时间确实在调度器线程上，但 V0.2 的窗口里混有大量空闲与等待（三档 `idle_ratio` 约 0.59–0.89，`v02-baseline.md` 第 6.3 节），所以这个比例只能说明"即使把所有淘汰时间完全省掉，收益上限也在这个量级"。三次重复运行的窗口分别为 59.3 / 234.4 / 218.2 s，离散度达到 4–6 倍，远大于 0.02% 的潜在收益；这意味着在当前基线的噪声下，任何"淘汰堆优化带来端到端提升"的结论都无法从整窗时间上被证实，只能依赖淘汰事件本身的微观指标或更高压力下的专门负载。

### 3.3 16,384 token 池的树规模：为什么不能拿 256k 档来论证

V0.2 基线的固定配置是 `--page-size 1`、`--num-pages 16384`、`--max-running-requests 8`、`--max-seq-len-override 2560`、`--max-prefill-length 2048`（`v02-baseline.md` 第 2 节）。在 `page_size=1` 下，树节点数不会超过缓存中的唯一 token 数（每个节点至少覆盖 1 个 token），所以节点数上界是 16,384；但实际节点数约等于分支/段的数量，正如 CPU 微基准所示。按"共享前缀存一份、每个分支一条唯一尾部"的模型粗算：

| 每条上下文的唯一尾部长度 | 16,384 token 池最多容纳的分支/叶子数（粗算） | 对应 CPU 微基准档位与淘汰 5% p50 |
| ---: | ---: | --- |
| 约 1,024 token | 约 16 条（若共享一段前缀则略多） | 小于 125 档，0.039 ms 以内 |
| 约 512 token | 约 32 条 | 同上量级 |
| 约 128 token（共享 384 token 前缀） | 约 125 条，节点约 129 个 | 正好是 16,383 token 档：0.0390 ms |
| 约 64 token | 约 256 条 | 介于 125 与 500 档之间 |

也就是说，在当前 16,384 token 的池子里，叶子数大约是"十几到一两百"的量级，而不是 CPU 微基准最大档的 2,000 叶子、也不是 SGLang #48623 的 5.5K 叶子；GPU 实测的 `evict` p50 0.13–0.14 ms 与 CPU 微基准最低档 0.039 ms 同量级（GPU 侧还包含实际释放、`torch.cat` 和探针开销，以及单次淘汰可能释放更多 token），这也从侧面支持"实际树规模远小于 256k 档"的判断。精确的 GPU 树节点/叶子数 V0.2 没有单独采集，上述是上界估算，不能当成实测值。

作为扩展性参照：如果把 `--num-pages` 放开、按 `memory_ratio=0.9` 自动分配，24GB 卡在扣除模型权重与运行时开销后可能有约 1.8–2.0×10^5 token 的 KV 容量（这是按 112 KiB/token 与 V0.2 启动前空闲显存粗估，未实测）；这时若每条上下文只有 128 token 尾部，叶子数可达约 1,400 个，接近 CPU 微基准 2,000 叶子档（0.84 ms/次）。SGLang #48623 的 5.5K 叶子规模在单张 24GB、`page_size=1`、KV 112 KiB/token 的约束下基本放不下（除非每条叶子只有几十个 token，或使用更大的显存/不同的 KV 布局）。这就是"问题真实但当前配置远未到痛处"的量化含义。

## 4. 上游证据逐条核实

**核实方式说明**：下表所有状态、日期、作者、标题与正文要点，均于 2026-12-14 通过 GitHub REST API（`/repos/{owner}/{repo}/issues/{n}` 与 `/pulls/{n}`、`/comments`）读取，并结合 `raw.githubusercontent.com` 上的当前文件和 `patch-diff.githubusercontent.com` 上的 PR diff 核对；本轮没有直接浏览 GitHub HTML 页面，因此下文的"已核实"指"API/raw/diff 已核对"，"未核实"指没有拿到该部分内容。所有链接的访问日期都是 2026-12-14（Asia/Shanghai）。另外，本轮通过 API 确认：mini-sglang 的 `main` 在 2026-12-14 仍为 `9a91cfafe7`（2026-05-17T12:37:42Z）；SGLang 的 `main` 为 `4006e9cbb8`（2026-12-14T12:45:24Z）；SGLang-Omni 的 `main` 为 `c071cd5a7c`（2026-12-14T09:53:44Z）。

| 条目 | 标题（链接） | 类型与状态（2026-12-14） | 创建 / 更新（或关闭）时间 | 作者 | 与 mini-sglang 的关系 |
| --- | --- | --- | --- | --- | --- |
| SGLang #48623 | [Perf] radix cache: each eviction rebuilds a heap over all evictable leaves | issue，open | 2026-11-05 / 2026-11-06 | tianyu-l | 同一机制在 SGLang Unified Cache 与 legacy RadixCache 上的报告，含 Qwen3-0.6B 的 5.5K 叶子测量 |
| SGLang #48939 | [Perf] radix_cache: Reuse the eviction heap across calls | PR，open，未合并 | 2026-11-06 / 2026-12-11 | he-yufeng | legacy `RadixCache` 的持久化 `LazyEvictionHeap` 实现（基于 `evictable_leaves`） |
| SGLang #46952 | [HiCache] write_back eviction blocks the scheduler for hundreds of ms per call under steady load, lowering the prefix-cache hit rate compared with write_through | issue，open | 2026-10-28 / 2026-10-28 | whybeyoung | 生产规模下 host/device 淘汰堆重建的极端案例；mini-sglang 没有 HiCache 与 host 层 |
| SGLang-Omni #1723 | [Perf] O(leaves) heap rebuild in radix cache eviction | issue，closed（已修复） | 2026-08-25 / 2026-08-30 | lijrjyan | 直接描述 O(L) 重堆与触发条件；由 #1724 修复 |
| SGLang-Omni #1724 | [Perf] Persistent lazy eviction heap for the radix tree cache | PR，closed，merged | 2026-08-25 / 2026-08-30 合入 | lijrjyan | 已合入的 `EvictHeapRadixCache` 子类实现，仅 LRU |
| mini-sglang `main` | `python/minisgl/kvcache/radix_cache.py` | raw 文件，与本地快照逐字节一致 | 2026-05-17 的 `9a91cfa` | — | 当前固定底座在调查日没有更新 |
| SGLang `main` | `python/sglang/srt/mem_cache/radix_cache.py` | raw 文件，当前主线 | 2026-12-14 的 `4006e9cbb8` | — | 已有 `evictable_leaves` 与 `eviction_strategy`，但 `evict()` 仍每次重建堆 |

本地复现成本方面：SGLang 与 SGLang-Omni 的规模数据、soak 结果依赖其自有代码与硬件（GB300/B300、TTS/ASR 管线），本地无法直接复现；本地可以复现的是 mini-sglang 自身的淘汰规模曲线（见 2.3 与 3.1），也可以用 SGLang PR #48939 描述的 20K 叶子、200 次 `evict(1)` 这类 CPU 合成轨迹做机制层面的对照（但这是复现其机制，不是复现其端到端数字，SGLang 本身没有装在本机）。

### 4.1 SGLang issue #48623（2026-11-05，open）

- **链接**：<https://github.com/sgl-project/sglang/issues/48623>（访问日期 2026-12-14）。
- **问题描述**：池子被未引用的缓存前缀填满后，每次需要空间的分配都会触发淘汰；每次淘汰都在 Python 侧对全部可淘汰 device 叶子重建堆。正文贴出 `python/sglang/srt/mem_cache/unified_cache/components/full.py:207-215` 的 `_evict_device_start()`：从 `self.tree_core.evictable_device_leaves` 逐个构造 `(session_ref_eviction_strategy(n), n)` 再 `heapq.heapify`；并指出 `RadixCache.evict`（当时 `radix_cache.py:557`）有相同模式。当前主线代码中 `unified_cache/components/full.py` 的 `_evict_device_start` 在 192–200 行，仍然是每次重建、`_evict_device_end`（229–232 行）丢弃堆；host 侧 `drive_host_eviction` 也在 `_host_eviction_heap is None` 时从 `evictable_host_leaves` 重建（253–258 行）并在末尾清空（269–274 行）。
- **测量（作者报告）**：Qwen3-0.6B、TP=2、2×GB300、SGLang `851642ade7`，调度器在进程内逐步驱动；256 个流式请求（300 prompt / 150 output），每步到 1 个。池未满时 `evict_for_alloc` 0 次，decode step p50 为 3.4–3.5 ms，wall time 2.0–2.5 s；池满后两次运行分别发生 184–185 / 266 次 `evict_for_alloc`，单次中位数 5.5 ms、最大 38 / 37–49 ms，累计 1.4 s / 2.1–2.2 s，可淘汰叶子约 5.5K / 5.7K；decode step p50 升到 8.0–8.8 / 8.4–9.6 ms，wall time 4.1–4.3 / 5.1–5.2 s。两次运行之间调用 `flush_cache()` 可以消除退化；cProfile 显示每次调用几乎全部时间在 `evict_device_start`（堆重建）。正文还提到该代码在 `main` 的 `f3532057e1` 上同样存在。
- **可能的修复方向**：一是跨调用保留淘汰优先队列，在节点进入/离开可淘汰叶子、优先级变化时更新（对陈旧条目做惰性删除）；二是摊销，分配需要淘汰时一次性多释放（例如固定比例的池），让多数分配不触发淘汰。
- **状态与讨论**：open；1 条评论（`aashimasisodia`，2026-11-06）表示愿意接手，并说 `unified_cache/components/full.py` 与 Rust core 的 `components/full.rs` 都每次重建堆，计划分别给 Python 和 Rust 提 PR；Rust 部分本轮没有进一步核实。正文未给出修复 PR 或已合并信息。
- **与当前底座的关系**：机制相同，但 SGLang 的 `unified_cache`/legacy 都已维护 `evictable_leaves`，只重建堆；mini-sglang 还多一次全树遍历（见 2.1 与 5.1）。这个 issue 是"在 5.5K 叶子规模下问题有多大"的直接外部参照，不是当前底座可以照搬的规模。

### 4.2 SGLang PR #48939（2026-11-06 创建，2026-12-11 更新，open，未合并）

- **链接**：<https://github.com/sgl-project/sglang/pull/48939>（访问日期 2026-12-14）；diff：<https://patch-diff.githubusercontent.com/raw/sgl-project/sglang/pull/48939.diff>（访问日期 2026-12-14）。
- **状态（API）**：`state=open`、`merged=False`、`merged_at=None`、`merge_commit_sha` 为空；作者 `he-yufeng`；基于 `main` 的 `0afb736d0a`，head 分支 `perf/radix-lazy-eviction-heap`、`e8d0797611`；改动 4 个文件，+313/-11；2 个 commit。API 返回的 `mergeable_state` 为 `unknown`。
- **问题与范围**：PR 正文说 "Related to #48623"；只改 legacy `RadixCache`，明确不修改 Unified Full 和 Rust core。它保留 `evictable_leaves`，把每次 `evict()` 里的 `list(self.evictable_leaves)` + `heapify` 换成跨调用复用的队列。
- **改动内容（diff 已读）**：新增 `python/sglang/srt/mem_cache/eviction_heap.py`（85 行），实现泛型 `LazyEvictionHeap[T]`；在 `radix_cache.py` 中 `__init__` 创建该堆（`priority=self.eviction_strategy.get_priority`、`candidate=lambda node: node in self.evictable_leaves`、`active_count=lambda: len(self.evictable_leaves)`），`reset` 清空，`evict` 改为 `pop()`，`_update_leaf_status` 在加入叶子集合时 `add`，`_match_prefix_helper` 与 `_insert_helper` 在访问节点时 `refresh`，淘汰时父节点成为新叶子用 `add` 入堆。测试新增 `test/registered/unit/mem_cache/test_eviction_heap.py`（150 行、7 个测试）与 `test/registered/unit/mem_cache/test_radix_lazy_eviction.py`（61 行、1 个跨调用 MRU/惰性删除集成测试）。
- **作者报告的正确性与性能**：PR 正文报告新测试 6/6 通过，现有 RadixCache 测试 33 通过 / 52 subtests 通过（Linux 原生哈希相关用例在 macOS 上被排除）；合成 CPU 测试为 20,000 个互不相同的一 token 叶子和连续 200 次 `evict(num_tokens=1)`，未修改的 `0afb736d0a` 耗时 0.483545 s（2.418 ms/次），本 PR 为 0.000824 s（0.00412 ms/次），两者最后都剩下 19,800 个可淘汰叶子；作者明确说明这是 macOS arm64 上的机制级合成测试，"No GPU inference evaluation was run"，也没有声称 Linux/GPU 结果。作者在 2026-11-07 的评论中报告了三次重复（未修改主线约 1.01–1.02 s；本 PR 总耗时约 0.00087 s 量级）；在后续 head `e8d0797611` 上作者称 7 个堆单元测试与 RadixCache MRU 测试在 CPU 上通过。
- **评审与生命周期**：PR 正文中 CI 状态显示 Skipped（需要维护者评论 `/tag-and-rerun-ci`）；2026-11-09 作者在评论中说明是缺少 `run-ci` 标签，不是测试回归。2026-12-10 评审者 `TongLiu678` 指出早期实现的 `_versions` map 在 pop 后仍保留对已淘汰 `TreeNode` 的强引用，会泄漏；作者在 `e8d0797611` 中改为 `_entries` 索引、pop 时删除条目，评审者在 2026-12-11 确认修复。此后未有合并记录。
- **与当前底座的关系**：这是最直接的"成熟参考实现"，但它的前提是 SGLang 已经有 `evictable_leaves` 集合和 `_update_leaf_status` 机制；mini-sglang 没有这些，移植时补维护点的成本更高（第 6 节）。此外它只覆盖 legacy RadixCache，未覆盖 SGLang 的 Unified Cache；它的收益只在 20K 叶子的合成测试中给出，没有端到端数据。

### 4.3 SGLang issue #46952（2026-10-28，open）

- **链接**：<https://github.com/sgl-project/sglang/issues/46952>（访问日期 2026-12-14）。
- **问题描述**：生产集群把 `--hicache-write-policy` 从 `write_through` 切到 `write_back` 后，单次淘汰从写得通的 0.6 ms 平均值涨到 260–340 ms，前缀缓存命中率从 0.964 降到 0.92–0.93（同一流量下缓存模拟器的理论命中率约 0.965–0.975），队列时间从 0.04 s 涨到 0.5–1.5 s；作者用排队→匹配前缀未被锁定→LRU 先淘汰→重算/回载的环路解释命中率下降。
- **规模与环境**：B300、每实例 TP=4、约 35 个实例；MoE、FP8 KV、`page_size=128`；设备 KV 池约 10.3M token/实例；HiCache ratio 1.6、无 L3；负载是 agentic 多轮、长共享前缀、平均 ISL 约 200K token，峰值约 500M input tokens/min；`write_back` 的淘汰耗时随 uptime 在约 6 小时内从约 4 ms 增长到 30 / 170 / 300 ms。
- **怀疑的根因**：作者列出三项，第一项是 host 的 LRU 堆"每淘汰一个节点就重建一次"——`evict_host()` 每次都从全部 `evictable_host_leaves` 做 `list` + `heapify`，在 host 约 16M token、页 128 时约有 10^5 个 host 叶子，单次淘汰 pass 的成本是 O(被淘汰节点数 × host 叶子数)；第二项是每个节点一次 D2H 提交；第三项是同步等待。正文明确说第一项只是"leading suspect"，"We have not confirmed the split with a profiler yet"；另外指出 `_make_eviction_heap()` 在两种写策略下都每次 `evict()` 重建 device 叶子堆。作者拟议的修复包括每次淘汰 pass 前一次性释放 host 空间、保留 host 叶子的持久有序结构、批量 D2H 等。
- **核实情况**：正文已通过 API 读取；页面显示 1 条评论，但本次 API 未返回评论内容，评论正文未核实。该 issue 的根因是作者推断、尚未用 profiler 确认，不能当作定论。
- **与当前底座的关系**：这是 HiCache 的 host/device 两层在 10.3M token、约 10^5 host 叶子规模下的问题，mini-sglang 的 `MatchResult` 里还留着 "TODO: support HiCache"（`kvcache/base.py:62-65`），没有 host 层、没有写回策略，页池也小四到五个数量级；它只能用于说明"淘汰堆在极端规模下确实会阻塞调度"，不能用来说明当前 4090 的收益。

### 4.4 SGLang-Omni #1723 与 #1724（#1724 已合并）

- **链接**：<https://github.com/sgl-project/sglang-omni/issues/1723>、<https://github.com/sgl-project/sglang-omni/pull/1724>、diff：<https://patch-diff.githubusercontent.com/raw/sgl-project/sglang-omni/pull/1724.diff>（均访问于 2026-12-14）。
- **#1723（2026-08-25 创建，2026-08-30 关闭）**：作者 `lijrjyan`；标题 "O(leaves) heap rebuild in radix cache eviction"；正文指出 `RadixCache.evict()` 每次重建堆是 O(L)，只有在两个条件同时成立时才会咬人：KV 池饱和到每次分配都触发淘汰，以及 L 很大（固定池下 `L = pool_tokens / tokens_per_leaf`，短请求意味着薄叶子、大 L）；总开销是 `allocation_rate × O(L)`，全部落在调度线程上，未饱和时成本为零，所以短基准测不出来。它还说经典 `RadixCache` 和较新的 unified core 都有这个模式，SGLang-Omni 因零命中流量、短请求、host-bound scheduler 而最容易暴露。
- **#1724（2026-08-25 创建，2026-08-30T22:15:14Z 合并，merge commit `c08f96082c06adb7aa284081bcb5620e55108350`；4 文件 +229/-2，base `302f79d091`，head `3aabdb8671`，作者 `lijrjyan`）**：新增 `EvictHeapRadixCache(RadixCache)`（`sglang_omni/scheduling/sglang_backend/evict_heap_radix_cache.py`），用持久化惰性最小堆：叶子加入时 push、弹出时校验是否仍是 `evictable_leaves`、优先级是否变化，过期条目跳过，超过阈值时重建；`create_tree_cache` 在 `eviction_policy == "lru"` 时返回它，其他策略回退到上游 `RadixCache`；`--disable-radix-cache` 路径不变。单元测试验证：在 3 个随机种子、4,000 步的 insert/lock/unlock/evict 随机轨迹上与上游 `RadixCache` 的淘汰顺序逐条一致；堆有界；清空后还能继续使用；reset 后可复用。PR 还给出 TTS/ASR soak 的结果（作者报告）：qwen3_tts 12 轮、c32、零命中流量，饱和后 qps 7.74–8.13 → 9.30–9.39（+19%），延迟 p50 3.87–4.05 s → 3.34–3.35 s（−17%），p95 5.82–6.23 → 4.90–5.03 s（−18%），audio ttfp p95 1.44–1.54 → 0.93–0.95 s（−39%）；qwen3_asr 25 轮、c32、模拟全唯一流量，饱和后 qps 28.8–54.4 → 137–172，p95 1.85–2.58 s → 0.43–0.45 s；per-model 回归矩阵里 mtd +0.8%、whisper +1.6%、fun_asr +0.2%、moss_tts +3.6%、arkasr −1.0%（作者认为属于测量带宽/无回归），并说明修复臂是把同一持久化堆补丁直接打在上游 sglang 0.5.16 的 `RadixCache` 上做的对照，PR 只是把逻辑搬进子类。
- **主线状态验证**：SGLang-Omni 当前 `main`（`c071cd5a7c`，2026-12-14）的 `sglang_omni/scheduling/sglang_backend/evict_heap_radix_cache.py` 存在（raw 可访问），`cache.py` 已在 LRU 分支返回 `EvictHeapRadixCache`（第 84–87 行附近）；说明这个方案在 SGLang-Omni 已落地。注意它是 TTS/ASR 服务，不是 LLM serving；其收益出现在池饱和后的持续运行里，且明确只支持 LRU。

### 4.5 mini-sglang 与 SGLang 主线当前代码状态

- **mini-sglang**：图 `main` 在 2026-12-14 仍为 `9a91cfafe754aa85daee49998176275667eb58f2`（2026-05-17）；从 `raw.githubusercontent.com/sgl-project/mini-sglang/main/python/minisgl/kvcache/radix_cache.py` 下载的文件与本地快照用 `git diff --no-index` 比较没有任何差异。因此固定版本之后没有上游修复可期待，本轮的"上游方案"只能作为 SGLang/SGLang-Omni 的对照实现来读。
- **SGLang 主线**（`4006e9cbb8`，2026-12-14）：`radix_cache.py` 中有 `self.eviction_strategy = get_eviction_strategy(...)`（397–400 行）和 `self.evictable_leaves = set()`（402 行）；`_update_leaf_status`（880–893 行）负责维护叶子集合，`_delete_leaf`（870–878 行）在删除叶子后更新父节点状态；但 `evict()`（642–670 行）仍然是 `leaves = list(self.evictable_leaves)`、构造 `(get_priority(node), node)` 列表再 `heapq.heapify`，没有持久化堆。`python/sglang/srt/mem_cache/eviction_heap.py` 在主线 raw 请求返回 404，PR #48939 未合入。也就是说，SGLang 主线当前**只解决了"整树遍历"这半边（通过增量维护的叶子集合），没有解决"每次重建堆"这半边**；而 mini-sglang 两半都没有解决。
- **SGLang 的淘汰策略方向**：`python/sglang/srt/mem_cache/utils.py` 的 `_EVICTION_POLICY_FACTORIES`（37–48 行）支持 `lru`、`lfu`、`fifo`、`mru`、`filo`、`priority`、`slru`、`tlru`、`joint_lru` 等策略，`get_eviction_strategy` 按配置选择策略；节点上有 `priority` 与 `last_access_time`，Unified Cache 的 device 堆键是 `(session_ref>0, session_ref, priority)`（`unified_cache/components/full.py` 的 `_session_ref_eviction_strategy`，188–190 行）。这说明 SGLang 的方向是把"淘汰顺序策略"抽象出来并支持优先级，持久化堆必须对所有策略保持顺序等价，而不是替代策略本身；#48939 的版本号/refresh 设计正是在处理 MRU 等优先级会下降的策略。mini-sglang 目前只有 LRU（timestamp），适配面更窄、更简单，但也意味着不能直接声称"我们实现了 SGLang 的全部 eviction_strategy 能力"。

## 5. 成熟方案拆解

### 5.1 SGLang PR #48939 的 `LazyEvictionHeap`

**数据结构**（`eviction_heap.py`，diff 1–90 行）：

- `_heap: list[tuple[priority, version, node]]`：最小堆，键由"优先级 + 版本号"构成，最后放节点本身；version 用于区分同一个节点先后入堆的多个条目。
- `_entries: dict[node, tuple[priority, version, node]]`：记录每个节点当前有效的条目，兼做去重与强引用索引；节点必须可哈希（SGLang 的 `TreeNode` 默认按对象身份哈希）。
- 构造参数：`priority`（`eviction_strategy.get_priority`）、`candidate`（是否仍是可淘汰叶子，SGLang 传 `node in evictable_leaves`）、`active_count`（`len(evictable_leaves)`）、`minimum_compaction_size=1024`。
- 方法：`__len__`、`clear()`、`add(node)`（只在 `_entries` 没有该节点时 push）、`refresh(node)`（已有条目则版本 +1 重新 push；没有条目但 `candidate` 为真则 add）、`_compact_if_needed()`（当 `len(_heap) > max(minimum_compaction_size, 2*active_count)` 时，从 `_entries` 中过滤掉不再 candidate 的条目、重建堆）、`pop()`（先做压缩检查；弹出时若 `_entries.get(node) is not entry` 说明条目已过期，跳过；删除 `_entries[node]`；若 `not candidate(node)` 跳过；若 `priority(node)` 与入堆时不同，则用当前优先级重新 push 并继续；否则返回节点）。

**维护点**（SGLang 侧，diff 中的接入位置）：

| 时机 | 所在函数 | 堆操作 |
| --- | --- | --- |
| 节点变成可淘汰叶子 | `radix_cache._update_leaf_status`（原主线 880–893 行） | 加入 `evictable_leaves` 时 `add(node)` |
| 节点被访问 | `_match_prefix_helper`、`_insert_helper`（diff 显示在节点遍历处 `refresh`） | 对可淘汰叶子 `refresh`（优先级/时间戳变化时推新版本） |
| 淘汰弹出 | `evict`（原主线 642–670 行） | 用 `pop()` 替代 `list+heapify`；父节点成为新叶子时 `add(x.parent)` |
| 重置 | `reset` | `clear()` |
| 堆膨胀 | `add`/`refresh` 内部 | 超过 `max(1024, 2×active)` 时压缩 |

**复杂度**：`add`、`refresh` 是 O(log H) 的堆 push（`refresh` 不原地 decrease-key，而是版本化后 push 新条目）；`pop` 均摊 O(log H) 加跳过过期条目的成本，每个过期条目至多被跳过一次，压缩是 O(active) 的摊还成本；单次 `evict` 不再有 O(L) 的 `heapify`，也没有 O(N) 的树遍历（因为叶子集合已经增量维护）。**额外内存**：`_heap` 中每个条目是 3 元素元组加一个列表槽位，`_entries` 每活跃节点一个字典条目；按 Python 对象粗估每条目约 100–150 字节，活跃叶子数百到数千时约为几十到几百 KB，压缩把过期条目限制在 `max(1024, 2×active)` 的量级。**维护成本**：每次匹配/插入路径上被访问的可淘汰叶子都要 push 一个版本（LRU 的 timestamp 更新意味着热路径有额外写入），因此对"访问多、淘汰少"的负载，新增的成本可能超过省下的堆重建；对"淘汰多、叶子多"的负载才反过来。**正确性约束**：候选必须与 `evictable_leaves` 严格一致；堆条目要能识别过期版本（同一节点被再次入堆时，旧元组不能复活）；`priority` 改变（尤其 MRU 这种优先级会下降的策略）必须 refresh；reset 必须清空；节点被淘汰后不能留下强引用（评审发现的泄漏就是早期 `_versions` map 未删节点导致的，`_entries` 在 pop 时删除修复了这个）；堆比较要有稳定的次级键，避免 priority 相同时比较节点对象。**不足**：只覆盖 legacy RadixCache，不覆盖 Unified Full 与 Rust core（#48623 的主要对象）；没有 GPU 端到端数据；CI 在最新 head 上仍显示 Skipped；截至 2026-12-14 仍未合并（已开放约五周），无法直接作为"上游已修复"引用。

### 5.2 SGLang-Omni PR #1724 的 `EvictHeapRadixCache`

**数据结构**：`EvictHeapRadixCache(RadixCache)` 子类，不修改上游类；`_evict_heap: list[(priority, seq, node)]` 与递增的 `_evict_heap_seq`；`_evict_heap_push(node)` 在堆长度超过 `max(1024, 4 × len(evictable_leaves))` 时调用 `_evict_heap_rebuild()`，从 `evictable_leaves` 重新构造堆；`_update_leaf_status` 覆盖父类方法，在节点"从未可淘汰变为可淘汰"时 push；`evict()` 弹出时先检查 `x in evictable_leaves`，再检查当前 priority 是否与入堆时一致，不一致则重新 push；合法则释放、`_delete_leaf(x)`（父类实现会通过 `_update_leaf_status` 把新叶子重新入堆）、记录事件；`reset` 清空堆。**维护点**：叶子加入、优先级变化、弹出校验、清空；父节点变成叶子由父类 `_delete_leaf` 统一处理。**复杂度**：与 5.1 同阶，重建阈值是 4×active（相比 #48939 的 2×，过期条目容忍度更高、压缩更少）；每次淘汰的建堆成本被摊还到叶子加入/弹出上。**正确性约束**：只保证 LRU 下顺序等价，工厂对其他策略回退到 `RadixCache`；测试用随机轨迹逐条比对淘汰顺序，保证 `--disable-radix-cache` 路径不变。**适用范围与不足**：为 SGLang-Omni 的 TTS/ASR 管线而做（零命中、短请求、host-bound 调度器），在饱和后收益明显（+19% qps、3–5 倍 ASR qps），但预饱和阶段两臂持平（9.3–9.5 qps）；per-model 回归矩阵多数为小幅持平（约 −1% 到 +3.6%）；没有 LLM serving 验证；依赖父类已有的 `evictable_leaves` 与 `eviction_strategy`；它是"已合并"的成熟参考，但不是"上游 SGLang 已修复"的证据。

### 5.3 当前 SGLang 主线形态与替代方案

SGLang 主线已经通过 `evictable_leaves` 集合把"整树遍历"消掉：`_update_leaf_status` 在 lock/unlock/删除等路径增量维护叶子集合，`evict` 只在这个集合上操作；它同时把淘汰顺序抽象成 `eviction_strategy`，支持多种策略和 priority。遗留的每次 `heapify` 是 #48939 要修的部分，Unified Cache 与 Rust core 也仍有同类模式（#48623 及其评论）。其他替代思路包括：在分配需要淘汰时一次性多释放（如固定比例池，见 #48623 的 "Possible fixes"），用更少的淘汰调用摊薄每次成本，但会牺牲一部分命中率；以及 #1723 提到的对零命中/全唯一流量使用 no-radix 参考路径（该 issue 的后续讨论未在本轮核实）。对 mini-sglang 来说，这些替代方案的评估都还没有任何本地数据，不能当作已成立。

## 6. 适配到 mini-sglang 的关键难点：它没有 `evictable_leaves` 集合

SGLang 的两个参考实现都建立在"已经增量维护可淘汰叶子集合"之上：#48939 只把 `list(evictable_leaves) + heapify` 换成持久堆；#1724 甚至直接用父类的 `_update_leaf_status` 和 `_delete_leaf`。mini-sglang 的 `RadixPrefixCache` 只有 `evictable_size`/`protected_size` 两个计数，没有任何叶子集合，因此移植时不是"替换 `evict` 函数"，而是要补齐一整套叶子状态维护。按当前源码（`radix_cache.py`）逐处列出需要补的点：

| 事件 | 当前代码位置 | 需要补的维护（候选设计） |
| --- | --- | --- |
| 新节点成为叶子 | `insert_prefix()`，`radix_cache.py:136-146` 创建并挂接 `new_node`；它在被进一步发生子节点前是 `ref_count == 0` 的叶子 | 把新节点加入可淘汰集合/堆；如果它在已有父节点下，父节点不再是叶子 |
| 父节点因插入而失去叶子身份 | `radix_cache.py:140-146` 在 `node` 下挂新子节点（`set_parent` 里写入 `parent.children`） | 若 `node` 此前在可淘汰集合/堆中，移除或标记失效；同时维护其父链的叶子状态（仅直接影响 `node`） |
| 节点被锁/解锁 | `lock_handle()`，`radix_cache.py:113-130`；锁时沿路径 `ref_count += 1`，解锁时沿路径 `ref_count -= 1` | 叶子节点 `ref_count` 0→1 时从可淘汰集合/堆移除；1→0 且仍为叶子时加入堆。注意路径上的内部节点通常不是叶子，不需要入堆，但锁定过程中若节点本身是叶子必须处理；`evictable_size`/`protected_size` 的现有更新要保留 |
| 访问刷新 LRU 时间戳 | `_tree_walk()`，`radix_cache.py:225,229`（匹配/插入都会走）；`match_prefix()`（132–134）、`insert_prefix()`（136–146） | 若堆键使用 `timestamp`，需要在访问后 refresh，或在 `pop` 时把条目里的旧 timestamp 与节点当前 timestamp 对比，不一致则重新入堆；前者把成本放在热路径，后者把成本放在淘汰的惰性校验里（见下文取舍） |
| 节点分裂 | `split_at()`，`radix_cache.py:69-81`，被 `_tree_walk()` 在 `radix_cache.py:223-226` 调用 | 分裂出的新节点是内部节点（有子节点），不是可淘汰叶子；原节点仍是叶子（或原本是内部节点），其叶子身份与 `ref_count` 由 `split_at` 复制；需保证原节点的堆条目、时间戳与 key 变化不破坏条目有效性（键是 timestamp 时不受 key 变化影响）；新父节点不应入堆 |
| 淘汰弹出 | `evict()`，`radix_cache.py:148-175` | 用持久堆的 `pop()` 替换 `_collect_leave_nodes_for_evict()`+`heapify`；弹出前校验条目：节点仍在树中、`is_leaf()`、`ref_count == 0`、非根；删除叶子后若父节点变成叶子且 `ref_count == 0` 且非根，则入堆；`evictable_size` 与 `evicted_indices` 的现有统计、根保护、`assert size <= evictable_size` 都要保持 |
| 重置 | `reset()`，`radix_cache.py:177-178` 目前直接 `raise NotImplementedError` | 如果未来实现 reset，需要清空堆与叶子状态；当前没有调用方 |
| 完整性校验 | `check_integrity()`，`radix_cache.py:187-188` 当前是空实现（上游 #149） | 可在实现后增加断言：堆中有效条目集合与可淘汰叶子集合一致、`evictable_size` 等于所有可淘汰节点长度之和；当前没有这个保护，适配时更需要靠测试 |

**设计取舍**：对 mini-sglang 有两种可行结构。方案 A 是照 #48939：维护 `evictable_leaves: set`，叶子加入时入堆，访问时 refresh（版本化），弹出时惰性校验并压缩。它最接近成熟参考、正确性最好验证，但需要给每个访问节点支付 refresh 的 push 成本；在 mini-sglang 的 `_tree_walk` 里每次访问会更新路径上所有节点的时间戳，若把这些都映射成堆操作，热路径新增开销可能比它省下的淘汰时间还显眼（V0.2 的匹配/插入单次只有几十微秒，而淘汰单次只有几十微秒到 0.14 ms；具体净效应必须实测，不能只凭直觉）。方案 B 是针对 LRU 的简化：堆条目只记录 `(timestamp, seq, node)`，只在叶子加入时入堆；`pop` 时若条目 timestamp 与节点当前 timestamp 不同则按新 timestamp 重新入堆；不维护版本字典也可以，只要处理同一节点重复入堆和节点已被删除的情况。方案 B 把维护成本留到淘汰路径、减少热路径写入，但堆里可能有更多过期条目，且必须在 `pop` 中严格校验叶子/引用计数；在没有 `evictable_leaves` 集合的情况下，判断"节点是否仍在树中/是叶子"只能用 `node.is_leaf()`、`ref_count == 0` 和父指针等现有字段，删除后节点仍保留旧父指针，必要时需要额外状态位。无论哪种方案，都必须维护"有效候选集合"的成员判断，否则无法跳过已删除节点；这也是为什么 SGLang 需要 `evictable_leaves`。**额外内存**：按 5.1 的估算，活跃条目为叶子数量级；在 16,384 token 池、数百个叶子的现实规模下是几十 KB；即使 2,000 叶子也是百 KB 量级，相对于 112 KiB/token 的 KV 缓存可以忽略；但过期条目与压缩阈值需要设得合理（对几百叶子的池子，`minimum_compaction_size=1024` 允许较多过期条目，需结合 pop 的扫描成本评估）。**一个额外风险**：上游评审已经踩到"堆字典保留已淘汰节点强引用"的坑（#48939 的评审）；mini-sglang 的 `RadixTreeNode` 虽然自带递增的 `uuid`（`radix_cache.py:25-26`），但当前没有"是否仍在树内/是否已失效"的标记，也没有叶子集合，若用字典或集合存节点，必须确保 pop 或删除时彻底清理，否则会把已淘汰请求的 Python 节点对象长期留在内存里（节点本身还持有 `key`/`value` 张量与父指针）。

## 7. 反面证据、适用边界与风险

第一，**"整树遍历"是 mini-sglang 独有的额外成本**。SGLang 主线与 SGLang-Omni 都已通过 `evictable_leaves` 消除了树遍历，只剩每次 `heapify` 的 O(L) 成本；因此 SGLang 的 #48623/#48939 数据只能证明"L 很大且淘汰频繁时重建堆很贵"，不能直接证明"树遍历在 mini-sglang 同样贵"，也不能把 SGLang 的收益倍数搬过来。反过来说，mini-sglang 的适配要自己补叶子集合，改动比 SGLang 的 PR 更接近"重构"，正确性风险也更高。

第二，**"上游已修复"的说法不成立**。mini-sglang `main` 仍是 `9a91cfa`；SGLang legacy 的修复 PR #48939 未合并，Unified Cache 与 Rust core 的同类问题还在 #48623 的讨论中；SGLang-Omni 的 #1724 已合并，但只覆盖其自身管线的 LRU 路径，不是通用 LLM 服务的结论。面试或文档中应明确区分：原文（mini-sglang 9a91cfa）没有持久化堆；成熟参考存在于 SGLang-Omni main（LRU 子类）和 SGLang 的未合并 PR；我们的候选实现还没有写。

第三，**收益只在特定条件下出现**。SGLang-Omni 的 +19% qps 出现在 c32、零命中、池饱和、host-bound 的 TTS soak 的 post-saturation 窗口；预饱和阶段两臂持平（9.3–9.5 qps），per-model 回归矩阵多数是 ±几个百分点，其中一个模型 −1.0%。SGLang #48623 的显著退化发生在约 5.5K 可淘汰叶子、每步都触发淘汰时；SGLang #46952 发生在 10.3M token、约 10^5 host 叶子、`write_back` 持续写回时。V0.2 的 4090 基线是 GPU 利用率均值约 3–10%、窗口 idle 占比约 0.59–0.89、decode forward p50 约 6.5 ms 的负载，scheduler 线程并不是这些测试里的首要瓶颈；而当前 `--num-pages 16384` 的池子只支持十几到一百多个分支，离上游的痛处差一到两个数量级。因此把上游的收益外推到当前底座没有依据。

第四，**端到端噪声大于潜在收益**。V0.2 三次重复的 radix 窗口为 59.3 / 234.4 / 218.2 s（4–6 倍波动），`evict` 累计约 12–15 ms，占窗口 0.007%–0.021%；即使把淘汰降到零，在整窗时间上也看不出来。要把这个优化做成"可证实的端到端收益"，需要先把负载改成高压力（更小的池、更多分支/短叶子、或更高的淘汰触发率），或者接受"这是一个局部 CPU/数据结构改进，端到端收益尚未证实"的定位。V0.2 baseline 的 `pressure` 档（2,048 token 池）确实制造了更频繁的淘汰（23 次、均值 1.86 ms），但 TTFT 的 233 ms 主要来自重算；它只能说明"频繁淘汰时单次成本会放大"，不能说明去掉堆重建就能改善 TTFT。

第五，**热路径维护成本与负收益可能**。如果采用方案 A（照 #48939 在访问时 refresh），每次前缀匹配/插入都可能产生堆 push；V0.2 的 CPU 微基准中，1.6 万 token 档的完整命中 p50 是 0.022 ms、部分命中 0.0197 ms、插入 0.0965 ms，而淘汰 5% 是 0.039 ms——热路径本就很短，若每个被访问叶子的 refresh 增加几微秒到十几微秒，多个请求匹配时可能抵消掉淘汰省下的时间。方案 B（惰性校验）可以避免热路径 push，但堆中的过期条目可能让 `pop` 多扫几轮，且需要更细致的正确性验证。这个取舍必须用包含 match/insert/evict 混合操作的 CPU 净收益实验来回答，不能只看 `evict_p50` 的下降。

第六，**测量与建模边界**。`v02-cpu.md` 的 8M token 外推不是当前配置（4090 上 fi 只接受 `page_size=1`，24GB 卡也放不下 8M token）；CPU 微基准是单线程、纯 Python、无并发、只有一种 75% 前缀共享比例；GPU 侧的 `evict_ms` 是探针测得，包含真实释放、张量拼接与调度噪声，不能直接和纯 CPU 数字做绝对比较；GPU 运行没有采集树节点/叶子数量，3.3 节的叶子数是估算而非实测。上述任何一条都影响"收益有多大"的结论，需要在后续实验中补齐。

第七，**替代方案与策略方向**。SGLang 主线把淘汰顺序抽象成可配置的 `eviction_strategy`（LRU/LFU/FIFO/MRU/FILO/priority/SLRU/TLRU 等）；如果 mini-sglang 未来要做的不只是堆的持久化，而是缓存淘汰策略，那么应该先决定策略语义，再决定数据结构，持久化堆是策略的底座而不是替代品。另一个替代是 #48623 提出的"一次多淘汰一点"的摊销策略，它可能比改堆更简单，但同样要权衡命中率；本轮没有本地实验支持它在 mini-sglang 上的净收益。当前 V0.3 的范围限定在 KV Cache 管理与 CPU 请求调度，不引入多策略抽象更符合"小而清晰"的项目约束。

## 8. 结论与下一步最小实验

**对"当前底座值不值得改"的判断**分两层。**局部 CPU 成本层**：问题真实，`evict()` 的复杂度是 O(树节点数 + 可淘汰叶子数)，V0.2 的 CPU 微基准已经给出随规模退化的曲线，若不修，它在缓存池扩大、并发/分支变多、或淘汰频率升高时会线性恶化；这个层面值得保留为候选问题。**当前 GPU 配置的端到端层**：在 V0.2 的 16,384 token 池、Qwen3-0.6B、RTX 4090、`page_size=1`、现有负载下，三次基线的淘汰累计只有约 12–15 ms，占服务窗口 0.007%–0.021%，而同一基线的窗口波动有 4–6 倍；即使把淘汰成本归零也无法从端到端时间上观察到收益。因此，**不建议在当前配置下把持久化堆作为 V0.3 的主要端到端优化目标直接实现并宣称收益**；如果 V0.3 仍要推进这个方向，它应被定位为"可扩展性与局部 CPU 性能的数据结构改造"，先做 CPU 净收益与正确性，再决定是否值得上 GPU 压力对照。

如果继续做，建议的最小实验顺序如下（本轮均未执行，属于下一步建议）：

1. **CPU 净收益原型（不修改上游源码）**：在独立脚本或适配器类中，把持久化惰性堆包装到未修改的 `RadixPrefixCache` 上。用 `scripts/v02_cpu.py` 的工作负载（125/500/2,000 条，384 共享 + 128 尾部，5%/25% 淘汰），同时记录 `evict` 与 `match`/`insert` 的 p50/p95、堆大小、过期条目数、Python 对象内存；重点比较"包含热路径 refresh 的开销"的净结果，而不是只看 `evict_p50`。再增加一个混合操作轨迹（随机 insert/match/lock/unlock/evict），用与原始实现逐条比较淘汰顺序的方式验证正确性（参考 #1724 的测试方法）。如果 CPU 净收益在 16k 档不成立、只在 256k 档明显，就明确记录"收益随规模，当前规模不划算"。
2. **规模与触发条件实验**：如果 CPU 原型有希望，再设计 GPU 压力档。可用更小的 `--num-pages`（如 2,048 已做过，可试 4,096/8,192）或构造更多分支/更短尾部的多轮负载，让淘汰调用更频繁、叶子更多；打开或关闭 overlap 分别看调度器线程上的累计时间（`evict_ms` 总和）和 decode step 间隔，而不是只看整窗 TTFT（整窗被 idle 与噪声主导）。目标是把"淘汰触发频率 × 单次成本"推到占窗口 ≥1% 的量级，再谈端到端收益；若达不到，就只能报告局部指标。
3. **对照与验收**：基线用未修改的 9a91cfa；改动保持小而可回退（例如独立 `RadixPrefixCache` 适配或开关），正确性至少覆盖共享前缀、引用计数/锁定保护、淘汰后重算、并发 dedup、空缓存与容量边界、`check_integrity`（如实现）等；性能报告区分 CPU 微基准、GPU 端到端与噪声，不把局部加速倍数当成端到端收益。

一个诚实的面试表述可以是：这个优化在源码层面确实存在（每次淘汰 O(树) 的叶子收集 + 建堆），上游也有 SGLang-Omni 已合并的 LRU 持久化堆和 SGLang 未合并的 `LazyEvictionHeap` 作参考；但我在 V0.2 的实测里发现，4090 单卡、16k token 池下淘汰累计只占窗口约 0.01%，当前叶规模也远小于上游报告的数万叶子，所以我没有把它包装成端到端优化成果，而是把它作为规模扩展时的候选问题记录，并先用 CPU 净收益实验判断是否值得投入；同时我也核对了上游的真实状态（mini-sglang 停更、SGLang legacy 修复未合并、Unified/Rust 仍受影响），避免把别人的方案说成已完成的修复。

### 8.1 V0.3 执行后的更新（2026-12-14）

上面的第 8 节是调研完成时的判断与建议。用户随后确认进入 V0.3，并将本问题作为本轮唯一主假设，要求按"原型—正确性—CPU 微基准—GPU 对照—决策"的顺序补上实验。以下记录截至本文档更新时实际执行的内容，避免把调研时的"未执行"与最终状态混淆。

**已执行。** 没有修改上游源码，而是在 `scripts/v03_cache.py` 中用子类实现两个候选层级：`radix-set` 增量维护可淘汰叶子集合（消除整树遍历、仍每次建堆），`radix-heap` 再加持久化惰性最小堆（`scripts/v03_heap.py`，版本化条目、惰性丢弃、超过 `max(1024, 2×候选数)` 时压缩）。正确性用确定性时钟下的随机轨迹（5 个 seed × 200 步）和五个定向用例验证，比较三种实现的淘汰 token 集合、命中长度、size_info、叶子路径签名与时钟调用次数；`verify.json` 记录 `passed=true`。CPU 微基准把规模 × 单次淘汰量、淘汰频率、缓存压力、访问分布、稳态 churn、内存与淘汰后重算分开测量，见 `docs/experiments/v03-cpu.md`。GPU 侧也补跑了 `radix`、`naive`、`radix-set`、`radix-heap`、`pressure`、`pressure-set`、`pressure-heap` 的正式窗口对照，结果与限制见 `docs/experiments/v03-gpu.md`。

**CPU 结果对第 8 节判断的修正与确认。** 262144 token、512 叶子树上的 1% / 5% / 25% 淘汰：原版完整 p50 为 0.302 / 0.395 / 0.911 ms，`set` 为 0.267 / 0.338 / 0.855 ms，`heap` 为 0.143 / 0.296 / 0.917 ms。原版遍历约 0.082 / 0.086 / 0.103 ms、建堆约 0.084 / 0.072 / 0.061 ms，说明"固定遍历/建堆开销"在 1%～5% 淘汰时确实显著，但 25% 时逐节点删除才是大头。高频小批量淘汰（262144 token、每次 128 token、20 次连续）下 heap 单次 p50 0.121→0.011 ms，80 轮稳态 churn 的累计淘汰 11.44→1.14 ms；但 churn 的 update 路径从 5.21 升到 5.62 ms，读路径和内存都有新增成本。负收益也被复现：64k 链形树（只有 1 个叶子）25% 淘汰时 heap 0.952 ms 对原版 0.594 ms，原因是访问积累的陈旧条目在 1024 的压缩下限前先被弹出；访问 128 个叶子后再淘汰，heap 读路径总耗时 3.47 ms 对原版 2.66 ms。

**与第 8 节结论的关系。** 调研阶段"当前默认配置端到端收益不可期待，不应作为默认实现"的判断没有改变，V0.3 也没有把候选方案设为默认：它只作为运行期注册的显式 `--cache-type` 开关保留，`radix` 原版路径和回退方式不变。实验的价值在于把"值不值得做"从推测变成可复核的局部数据，并明确了方案 B 的适用边界：淘汰固定成本占比高、缓存大、读路径刷新少的场景才可能有价值，小池/高频访问/大批量淘汰下会持平或变慢。第 9 节中"未执行"的条目应理解为调研阶段的收尾状态；V0.3 已完成的对应项以本节和实验记录为准，仍未做的部分（例如 4096/8192 页的压力档、真实 Trace 混合负载、logits 数值对比）仍需后续单独立项。

## 9. 待核实与未完成部分

- **调研阶段未执行、其中一部分已在 V0.3 完成**：调研时没有实现 mini-sglang 的持久化堆原型、没有做 CPU A/B 或 GPU 压力对照，也没有测量 GPU 运行中的真实树节点/叶子数量；这些中，原型、正确性、CPU A/B 与 GPU 档位对照已在 V0.3 执行（见 8.1 与实验记录），GPU 侧的候选叶子数/堆长计数也已由探针在淘汰事件中记录，但完整树节点数没有逐事件采集；3.3 节的叶子数仍是按池容量与尾部长度做的上界估算，精确值需要额外探针或插桩。
- **未核实**：SGLang PR #48939 的 CI 最终结果与可合并状态（API 返回 `mergeable_state=unknown`，PR 正文显示 CI Skipped，作者称缺标签）；SGLang #46952 的评论内容（API 显示 1 条评论但本次未取到正文）；SGLang issue #48623 评论中提到的 Rust core 与 Python 两套 PR 的后续进展；SGLang 当前 main 上 Unified Cache/Rust 具体代码与本轮读到的 Python `full.py` 的一致性（Rust 代码未下载）；SGLang-Omni 的 #1724 合并后是否有后续改动使行为变化（本轮只确认 main 上文件存在、工厂路由 LRU 以及 PR 报告的测试/基准）。
- **沿用待核实**：上一份报告中的 SGLang #53510 与 vLLM #68079 不在本轮范围，未核实；上一份报告中因 403 标为待核实的 SGLang issue #46952 与 SGLang-Omni PR #1724 本轮已通过 API/raw 核实。
- **本地数据边界**：V0.2 CPU 微基准的 16k/64k/256k 档来自单线程 CPU 进程，不能代表 GPU 多请求并发；V0.2 GPU 三次基线的窗口时长受共享服务器负载影响，不能用于比较微小差异；`pressure` 档的淘汰均值（1.858 ms）与 `radix` 档（0.152–0.184 ms）不同，既可能来自一次淘汰的 token 数不同，也可能来自池子状态和测量噪声，本轮没有拆解；这些都需要在 V0.3 的专门实验里控制变量后再下结论。

## 10. 参考链接（访问日期均为 2026-12-14）

- SGLang issue #48623：<https://github.com/sgl-project/sglang/issues/48623>
- SGLang PR #48939：<https://github.com/sgl-project/sglang/pull/48939>；diff：<https://patch-diff.githubusercontent.com/raw/sgl-project/sglang/pull/48939.diff>
- SGLang issue #46952：<https://github.com/sgl-project/sglang/issues/46952>
- SGLang-Omni issue #1723：<https://github.com/sgl-project/sglang-omni/issues/1723>
- SGLang-Omni PR #1724：<https://github.com/sgl-project/sglang-omni/pull/1724>；diff：<https://patch-diff.githubusercontent.com/raw/sgl-project/sglang-omni/pull/1724.diff>
- SGLang 主线 `radix_cache.py`：<https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/mem_cache/radix_cache.py>
- SGLang 主线 `unified_cache/components/full.py`：<https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/mem_cache/unified_cache/components/full.py>
- SGLang 主线 `mem_cache/utils.py`：<https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/mem_cache/utils.py>
- SGLang-Omni 主线 `evict_heap_radix_cache.py`：<https://raw.githubusercontent.com/sgl-project/sglang-omni/main/sglang_omni/scheduling/sglang_backend/evict_heap_radix_cache.py>
- SGLang-Omni 主线 `cache.py`：<https://raw.githubusercontent.com/sgl-project/sglang-omni/main/sglang_omni/scheduling/sglang_backend/cache.py>
- mini-sglang 主线 `radix_cache.py`：<https://raw.githubusercontent.com/sgl-project/mini-sglang/main/python/minisgl/kvcache/radix_cache.py>
- 本地证据：`third_party/mini-sglang/python/minisgl/kvcache/radix_cache.py:148-175,190-203`；`docs/experiments/v02-cpu.md`；`docs/experiments/v02-baseline.md` 第 2、6.3、6.4 节；`results/v02-baseline-20261214T074723Z-e8219d74/summary.json`；`results/v02-repeat-20261214/{dd151df8,06c0cef8}/summary.json`；`results/returned/v02-cpu-20261214T083006Z-fa78cf22/`；`scripts/v02_cpu.py`。
