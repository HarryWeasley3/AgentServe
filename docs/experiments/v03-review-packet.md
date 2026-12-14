# V0.3 审核材料：Radix Cache 淘汰路径专项

## 1. 本轮回答的问题

在固定版 Mini-SGLang（`9a91cfaf...`）、Qwen3-0.6B、单卡 RTX 4090、`page_size=1`、默认 16,384 页池的项目配置下，`RadixPrefixCache.evict()` 每次整树 DFS 收集可淘汰叶子再 `heapify` 的固定成本，是否值得改造成增量候选集合/持久化惰性堆，并能形成可测的端到端收益？

本轮明确不预设优化一定有效；若证据不支持，按 `PROJECT_SPEC.md` 与 `AGENTS.md` 记录证据、及时止损，不把局部数字包装成端到端收益。

## 2. 主要声称与证据

### 声称 1：上游证据与当前底座的关系被如实区分

- SGLang issue #48623 是 open；PR #48939 是 open、未合并（访问日期 2026-12-14），其 `LazyEvictionHeap` 只有约 20K 叶子的 CPU 合成数据；SGLang-Omni #1724 已合并的 `EvictHeapRadixCache` 只覆盖其 LRU 路径，且只在 TTS/ASR 管线验证；SGLang 主线有 `evictable_leaves`/`eviction_strategy`，不等于 mini-sglang 有这个能力。
- mini-sglang 固定版本 `9a91cfa` 的 `radix_cache.py` 没有叶子集合、没有持久化堆；`check_integrity()` 为空实现，`reset()` 抛 `NotImplementedError`。
- 证据：`docs/research/v03-eviction.md` 第 3–5、7、10 节及其中链接；`third_party/mini-sglang/python/minisgl/kvcache/radix_cache.py` 的 148–175、190–203 行。

### 声称 2：实现是最小的、默认关闭、可回退，且没有改上游源码

- `scripts/v03_cache.py` 通过子类实现 `CandidateSetRadixCache`（`radix-set`）与 `HeapRadixPrefixCache`（`radix-heap`）；`register_cache_types()` 在 `v02_server.py`（parse_args 前）和 `v02_worker.py`（spawn 后）运行期注册；`third_party/mini-sglang` 保持固定 commit 且 `v01.verify_source` 通过。
- 默认档位仍是 `radix`；回退只需把 `cache_type` 改回 `radix` 或选择 `--profiles radix`，不需要回滚代码。V0.2 的所有档位与结果仍可用。
- 证据：`scripts/v03_cache.py`、`scripts/v03_heap.py`、`scripts/v02.py`、`scripts/v02_server.py`、`scripts/v02_worker.py`、`docs/design/v03-eviction.md` 第 2、5 节。

### 声称 3：增量与惰性堆的维护点、复杂度和负收益已明确

- 原版每次 evict O(N + L + k log L)；方案 A 消除 O(N) DFS，仍每次 heapify；方案 B 摊还 O(k log L)，但压缩当次 O(N)，读路径每次命中叶子多一次 heappush。
- 惰性堆需要版本化条目、陈旧条目弹出和阈值压缩；阈值为 `max(1024, 2×候选数)`，每次操作返回前都检查，`check_integrity` 用 O(1) 断言；压缩阈值、陈旧条目、读路径成本都写进设计文档。
- 证据：`docs/design/v03-eviction.md` 第 2–4、7 节；`scripts/v03_heap.py` 的 `LazyNodeHeap`；`scripts/v03_cache.py` 的 `_maybe_compact` 调用点。

### 声称 4：正确性覆盖了本轮要求的语义

- CPU 验证：`scripts/v03_verify.py` 在确定性假时钟下对原版、方案 A、方案 B 执行同一串 5 seeds × 200 步随机操作，逐操作比较淘汰 token 集合、命中长度、`evictable_size`/`protected_size`、最终 token 集合和叶子路径签名（含长度、`ref_count`、时间戳），以及假时钟调用次数；另有 5 个定向用例：共享前缀与节点分裂、活动请求保护、淘汰后重算、重复访问改变 LRU、容量边界与超额淘汰。
- 结果：`results/returned/v03-cpu-20261214T141309Z-dcae886d/verify.json`（提交 `14061c3`，`verify.exit=0`）中 `passed=true`、`differential.passed=true`，定向用例全部 `passed=true`。第一次验证失败的原目录 `v03-cpu-20261214T140937Z-c11c3766` 保留；失败原因是验证脚本的叶子身份/跨实例 uuid 使用错误，不是候选缓存语义错误，修复见提交 `14061c3`，旧失败不进入统计。
- GPU 侧：`scripts/v02_correctness.py` 对两轮返回结果的逐请求文本哈希比较（`results/v03-gpu-20261214/run1/correctness.*`、`run2/correctness.*`）：S3-reuse 三种压力档位的候选与原版哈希一致率均为 1.0、同档位 8 个重复 prompt 的不一致数为 0；基础场景 S1/S2-c1/S2-c2 在两次运行中均为 1.0，S2-c4/S2-c8/S4 在 0.4375–1.0 之间，落在 V0.2 已确认的冷/热 prefill 路径 bf16 差异范围内；缓存命中率逐场景完全相同。未采集 logits，因此这里只声称项目口径的语义等价，不声称 GPU 逐位等价。
- 证据：`docs/experiments/v03-cpu.md` 第 3、9 节；`docs/experiments/v03-gpu.md` 第 6 节；`results/v03-cpu-20261214/`；`results/v03-gpu-20261214/`。

### 声称 5：CPU 局部收益真实但条件依赖，且存在负收益

- 262,144 token、512 叶子：原版 1%/5%/25% 淘汰完整 p50 0.302/0.395/0.911 ms，分项为遍历约 0.082/0.086/0.103 ms、建堆 0.084/0.072/0.061 ms，余下主要是逐节点删除；方案 A 在 1%～5% 时约快 12%～14%，25% 时基本持平；方案 B 在 1%～5% 时降到 0.143/0.296 ms。
- 262,144 token、每次 128 token 连续 20 次淘汰：单次 p50 原版 0.121 ms、heap 0.011 ms；80 轮 churn 的累计淘汰 11.44→1.14 ms，但 update 累计 5.21→5.62 ms。内存（tracemalloc，512 叶子）方案 B 约 +95 KiB，GPU 显存无变化。
- 负收益：只有 1 个叶子的链形树、64k/25% 淘汰时 heap 0.952 ms 对原版 0.594 ms（慢约 60%）；连续访问 128 个叶子后、读路径总耗时 heap 3.47 ms 对原版 2.66 ms（慢约 30%），随后淘汰也比原版慢。原因是读路径刷新产生陈旧条目，而 `minimum_compaction_size=1024` 在小候选数下不会及时压缩。
- 证据：`docs/experiments/v03-cpu.md` 第 4–8 节；`results/returned/v03-cpu-20261214T141309Z-dcae886d/cpu.json` 与 `cpu.md`；`results/v03-cpu-20261214/` 快照。

### 声称 6：GPU 端到端没有可重复收益，当前配置下淘汰不是主项

- 正式窗口：两次有效运行的所有 `bench.json` 和 summary 都含 `measure_wall_s`，`throughput_basis=measure_window_excludes_warmup`；V0.2 旧口径吞吐没有参与 V0.3 的计算。成功运行 `9c560d55`（提交 `3d6ff59`）同时有 radix 和 naive，补齐了正式窗口下的 radix/naive 基线（见 GPU 记录第 4 节；只有这一份干净 naive 样本）。
- 两次有效运行的淘汰累计占各场景 `measure_wall_s` 之和的比例：radix 0.056%/0.166%，radix-set 0.073%/0.036%，radix-heap 0.102%/0.090%，pressure 0.038%/0.123%，pressure-set 0.055%/0.054%，pressure-heap 0.173%/0.051%；按 `engine.window_s`（含场景间 idle）更低。即使淘汰耗时归零，也无法解释两次运行间数倍的窗口/TTFT 波动。
- 两次运行中候选与原版的淘汰均值方向相反（radix 0.185/0.913 ms，radix-heap 0.378/0.331 ms；pressure 0.250/1.001 ms，pressure-heap 1.836/0.282 ms），候选在端到端场景中的胜负也随运行翻转。共享节点 load average 约 18–25，档位执行顺序不同；无法把差异归因于缓存实现，无法支持收益宣称。
- 证据：`docs/experiments/v03-gpu.md` 第 4–7 节；`results/v03-gpu-20261214/comparison.json`/`comparison.md`；两轮原始目录 `results/returned/v02-server-20261214T172644Z-9c560d55/`、`...174900Z-8ce3349c/`。

### 声称 7：未完成项和阻塞被如实记录

- 计划的三次完整重复中，第三次未执行：GPU3 被其他用户 `run_baseline.py`/`finetune.py` 占用，用户明确选择继续等待 GPU3，没有换卡或共享计时窗口。naive 只有一次完整样本；候选仅有两次有效样本。
- 失败/干扰记录：`v02-server-20261214T141726Z-9bbf596c`（离线准备失败）、`v02-server-20261214T142011Z-1c98426a`（radix 完成、naive 被 `lj` 进程干扰、其余档位 preflight 失败）、`v02-server-20261214T174900Z-8ce3349c`（naive 被 `jq` 占用而失败，其余六档位可用）、`cpu-20261214T172533Z-eb47696b`（服务器工作区因 `.gitignore` 例外过宽而不干净；已收窄例外并恢复）。未执行 4096/8192 页中间压力档、真实 Trace 混合负载、logits 数值对照。
- 证据：`docs/experiments/v03-gpu.md` 第 3、7 节；`docs/experiments/v03-cpu.md` 第 3 节；`results/returned/` 中对应目录。

## 3. 结论与取舍

V0.3 的结论是分层而明确的：**局部数据结构成本成立**，原版每次淘汰的固定遍历与建堆在大树、淘汰频繁时可以测出，候选实现和 CPU 分项数据提供了可复核的收益边界和负收益；**当前配置的端到端收益未证实**，固定 16k token 池、Qwen3-0.6B、RTX 4090、现有负载下淘汰累计占正式活跃窗口 <0.2%，GPU 端到端差异被共享节点负载和窗口波动主导，候选与原版的胜负方向不稳定。

据此决定：不把 `radix-set`/`radix-heap` 设为默认，保留显式开关、原版对照和回退方式；本次 P1 按"局部成立、端到端未证实"记录并止损，不在 16k 页池上继续调参。若继续，应把缓存池/分支规模推到淘汰可占窗口 ≥1% 的压力档，或转向每步 CPU launch/CUDA Graph 开销对照（后者属于新的 P1 任务，不在 V0.3 内自动开启）。

## 4. 审核时可以重点复核的薄弱点

1. **GPU 重复不足**：候选仅两次、naive 仅一次有效重复；运行间档位顺序不同、共享节点 load average 波动大，不能采用两次运行的比值作为因果结论。报告已把单次绝对值和方向都列出，不挑最好的一次。
2. **淘汰均值的噪声**：GPU 的 `evict` 事件是 `_allocate` 内淘汰阶段的探针测量，候选与原版均值随运行翻转；没有把毫秒级差异归因给实现，也没有声称候选必然更快或更慢。
3. **端到端口径**：V0.3 使用 `measure_wall_s` 正式窗口；引擎窗口包含场景间 idle，报告同时给 `engine.window_s` 和活跃窗口两种分母，避免用更大的分母淡化占比。V0.2 旧口径吞吐未用于任何 V0.3 收益计算。
4. **候选统计的覆盖**：探针只在淘汰事件中记录候选数、堆长、推送/刷新/陈旧弹出/压缩计数，未逐请求采集完整树节点/叶子分布；`heap_compactions=0` 只代表这批负载未触发压缩。CPU 微基准对树规模/叶子数做了受控矩阵。
5. **正确性范围**：GPU 层只做项目允许的语义等价/哈希一致率判断，未采集 logits，不声称逐位等价；逐位级验证仅在 CPU 缓存层通过确定性时钟差分完成。
6. **上游状态**：证据来自 2026-12-14 的 GitHub API/raw 核对；PR #48939 仍未合并，SGLang issue 评论与后续提交可能变化，引用时保留访问日期和版本。

## 5. 复核命令与证据路径

- CPU 验证与微基准：Windows 根目录 `uv run python scripts/workflow.py --v03-cpu`；结果 `results/returned/v03-cpu-20261214T141309Z-dcae886d/`（`verify.json`、`cpu.json`、`cpu.md`），轻量快照 `results/v03-cpu-20261214/`。
- GPU 对照：`uv run python scripts/workflow.py --v02-gpu GPU-e4bfc7c6-f546-475b-0999-58541c9b1004 --v02-offline --v02-profiles "radix,naive,radix-set,radix-heap,pressure,pressure-set,pressure-heap"`；有效结果 `results/returned/v02-server-20261214T172644Z-9c560d55/` 与 `...174900Z-8ce3349c/`；离线汇总 `python scripts/v03_aggregate.py --runs <两轮目录> --md <文件>`；轻量快照 `results/v03-gpu-20261214/`。
- 设计/调研/解析：`docs/research/v03-eviction.md`、`docs/design/v03-eviction.md`、`docs/experiments/v03-cpu.md`、`docs/experiments/v03-gpu.md`、`docs/interview/v03-eviction.md`。
- 代码：`scripts/v03_cache.py`、`scripts/v03_heap.py`、`scripts/v03_verify.py`、`scripts/v03_cpu.py`、`scripts/v03_aggregate.py`、`scripts/v02.py`、`scripts/v02_probe.py`、`scripts/v02_server.py`、`scripts/v02_worker.py`、`scripts/v02_correctness.py`、`scripts/workflow.py`。
