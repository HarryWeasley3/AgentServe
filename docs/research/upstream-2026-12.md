# 上游 Mini-SGLang 性能相关 Issue / PR 调研（2026-12）

## 1. 调研背景与方法

V0.2 阶段要在固定负载下测量原版 Mini-SGLang 的 TTFT、TPOT 与吞吐，再定位瓶颈、排序候选优化问题（范围限定在 KV Cache 管理与 CPU 请求调度，服务多轮 Agent 的前缀共享场景）。动手之前必须先回答两个问题：其一，固定 commit `9a91cfafe754aa85daee49998176275667eb58f2` 之后，上游是否已经修掉了某些性能或正确性问题，我们能不能直接升级或拿来当基线；其二，上游社区对 KV Cache 管理与调度到底报告过哪些问题，哪些是真实的、哪些已经被修复、哪些与我们的场景相关。这份文档就是这次调研的结论记录，后续 V0.2 的实验设计、V0.3 的方案选型和面试讲解都以它为依据。

调研方法是：先通读本地快照 `third_party/mini-sglang` 中与调度、缓存、服务启动和基准测试相关的源码，确认每条"可疑点"在代码里的确切位置（精确到 `file:line`）；再用 GitHub API 和 `git log` 对比快照与上游 `main`，判断这些代码是否仍是最新；然后逐条抓取相关 issue/PR 的正文、评论与 diff，记录状态；最后主动去找反面证据，也就是"已有修复、已有成熟方案、与 Qwen3-0.6B 小模型场景无关"这三类情况。所有网络资料与 API 查询的访问日期都是 **2026-12-14**（Asia/Shanghai），文中标注的日期均为 GitHub 上记录的创建/关闭时间。调研过程中 GitHub 未认证 API 配额被限流，部分外部链接无法核实，这一点在第 4 节单独说明。

## 2. 固定版本事实：快照就是上游 HEAD，"更新版本"并不存在

这一点是整个调研里最重要的前提，必须先说清楚。本地快照的 `git log` 只有一条可见提交：`9a91cfa`，2026-05-17T12:37:42Z，提交信息是 `[Fix] Stabilize decode batch request order across TP ranks (#113)`。通过 GitHub API 查询 `sgl-project/mini-sglang` 可以看到：默认分支是 `main`，仓库只有 `main` 一个分支、没有任何 tag 和 release，`main` 一共 171 个 commit，而 `pushed_at` 恰好就是 2026-05-17T12:37:42Z。也就是说 `9a91cfa..main` 为空集，**固定 commit 就是当前上游 main 的 HEAD**。

这意味着三件事。第一，V0.2 没有"更新版本"可以作为基线或对照，任何"升级上游"的设想都不成立。第二，社区在 2026 年 10 月至 12 月仍不断提交新的 issue 和 PR（最新一条是 2026-12-08 的 #204），但 7 个月里没有任何一条被合并进 `main`，所以那些修复只能作为"对照实现参考"，不能当作已经可用的上游能力。第三，上游对这份代码的维护实际上处于停更状态，AgentServe 如果要在 KV Cache 管理与调度上做优化，必须自己承担正确性和回归测试，不能指望上游替我们兜底。本报告后文提到的所有 PR 都处于 open 或 closed（未合并）状态，只有极少数历史修复是在快照之前就已合并进 `main` 的，文中会逐条标明。

## 3. 与性能、正确性相关的 issue 与 PR

### 3.1 prefill 优先导致 decode 饥饿：#195 / #197 / #155 / #119 / #76

这是本次调研中证据最完整、与多轮 Agent 场景最贴近的一条。快照 `python/minisgl/scheduler/scheduler.py:219-225` 的 `_schedule_next_batch` 写的是 `batch = self.prefill_manager.schedule_next_batch(self.prefill_budget) or self.decode_manager.schedule_next_batch()`，220 行上方还留着 `# TODO: support other policies: e.g. DECODE first`。它的语义是：只要 prefill 队列还能组出 batch，decode 就必须排队等待，两类批次之间没有 token budget 的分配、没有公平性约束、也没有优先级。

issue [#195](https://github.com/sgl-project/mini-sglang/issues/195)（2026-11-30，open）正文直接贴出了这段代码，指出 decode 可能被持续饿死。对应的修复 PR [#197](https://github.com/sgl-project/mini-sglang/pull/197)（2026-12-04，open）引入了 `self._prefer_decode` 标记：当上一批是 prefill 时，下一轮如果 decode 有可运行请求就优先 decode，否则才回到原来的顺序；作者声明通过了 5 个 CPU 调度测试，并新增了 2 个在旧逻辑上会失败、只在新逻辑下通过的测试，但明确写了 "GPU, multi-rank, and workload-level TTFT/ITL measurements were not run"，也就是说这个修复到底值多少性能，目前没有任何公开数据。这正是我们的机会：在多轮 Agent 场景里，每一轮新对话都是一次 prefill 突发，而其他会话正在 decode，饥饿效应会被真实负载放大。

同类方向的另外两个 PR 也值得知道，但改动面更大、都未合并：[#155](https://github.com/sgl-project/mini-sglang/pull/155)（2026-10-07，open，"add decode-first mixed batch"，7 个文件 +155/-25）直接在同一个 forward 里混合 prefill 与 decode 请求，用来提高 GPU 利用率；[#119](https://github.com/sgl-project/mini-sglang/pull/119)（2026-04-20，open，"configurable scheduling policy"，3 个文件 +28/-9）把调度策略做成可配置项。更早的 [#76](https://github.com/sgl-project/mini-sglang/pull/76)（2026-02-19 提出，2026-02-22 关闭）尝试实现 "cache-aware prefill request selection"，也就是按前缀命中情况给 prefill 请求排序；它关闭时没有合并，快照的 `prefill.py` 中也不存在任何打分或重排逻辑，可以确认未进入 main。从设计角度看，#76 才是直接服务"多轮前缀共享"的那条线，但它的证据强度最弱：只有一个被关掉的 WIP PR，没有性能数据，也没有后续跟进。

### 3.2 在线基准计时口径不可信：#183 / #204

如果直接用仓库自带的 `benchmark/client.py` 测 TTFT 和 TPOT，得到的数字会有系统性偏差。快照 `benchmark/client.py:202-248` 的 `benchmark_one` 里，`tics = [time.perf_counter()]` 是放在 `await client.chat.completions.create(...)` 之后才执行的（236-237 行），也就是说建连、排队、服务端受理这些时间完全没有被计入 TTFT，测出来的是"请求发出并被服务端接受之后，到第一个 SSE 事件到达"的间隔。其次，`async for _ in response: tics.append(time.perf_counter())`（240-256 行）是每个 SSE chunk 记一个时间戳，而一个 chunk 里可能包含多个 token，所以后面被当作 TPOT 的"token 间隔"实际上是 chunk 间隔。第三，`process_benchmark_results`（320-404 行）把 `deltas[0]` 当作 TTFT、把其余间隔当作 TPOT，而 `num_tokens = sum(len(tic) for tic in results)` 还把初始时间戳也数成一个 token，等于每个请求多算了一个。输出指标只有 avg/p50/p90/p99/max，没有缓存命中率、淘汰耗时和调度延迟。

上游对这两处都有修复尝试。[#183](https://github.com/sgl-project/mini-sglang/pull/183)（2026-11-09，open，+1/-1）把计时起点移到 `create()` 之前，让 TTFT 包含建连与排队；[#204](https://github.com/sgl-project/mini-sglang/pull/204)（2026-12-08，open，+40/-35）只统计非空的 `delta.content`，把 first-content 延迟和 inter-content-chunk 延迟分开报告，并单独保留 completion 时间，其正文里明确说明本地用两段 content chunk 复现出"6 tokens"的虚高计数，也明确说"does not move the timer before the request; that is the separate change in #183"。两者都未合并。对我们的直接含义是：V0.2 要么自己写一个计时口径正确的客户端，要么把这两个 PR 的改法搬进 `benchmarks/` 层，绝不能用现成脚本的数字直接下结论。

### 3.3 每个 decode step 的 CPU 调度开销：#143

快照 `python/minisgl/core.py:56-57` 的 `append_host` 用 `torch.cat([self.input_ids, next_token])` 把新 token 接在请求的 host 端 input_ids 后面，每生成一个 token 就复制一次整段序列，单个请求的累计代价是 O(n²)。PR [#143](https://github.com/sgl-project/mini-sglang/pull/143)（2026-07-09，open，+11/-1）把它改成预分配 `_host_buf = torch.empty(max_device_len)` 的懒追加，代码注释直接点明 "O(n²) per request ... prevent GPU stalling on the scheduler thread"。除此之外，快照里还有几处每 step 都会执行的 Python 侧开销：`scheduler.py:236-267` 的 `_make_positions`、`_make_input_tuple`、`_make_write_tuple` 每一步都重新构造 pinned 张量、逐请求跑 Python 循环，再用 `torch.tensor(...)` 做一次 H2D；`scheduler.py:151-152` 对每个 token 调用 `int(next_token.item())` 做标量取值；`decode.py:14-15` 每步重建 `running_reqs` 的 set，`decode.py:32-35` 每步对请求做 `sorted(..., key=lambda req: req.uid)`（这是 #113 为跨 TP rank 顺序稳定引入的）；`cache.py:115-117` 的 `_free` 每次都 `torch.cat` 重建 free_slots。这些开销是否真的落在关键路径上，取决于 overlap 调度掩盖了多少——这一点必须实测，见第 4 节的反面证据。

### 3.4 前缀 dedup 释放了运行中请求仍在读的 KV 页：#168 / #142 / #154

快照 `python/minisgl/scheduler/cache.py:55-79` 的 `cache_req` 负责在 prefill 阶段把已经算完的前缀插入 radix 缓存、给尾部加锁。最可疑的是 70-74 行：当本次请求的前缀与缓存里已有节点重复时，代码会把这一段从 `page_indices` 中裁掉并 `_free` 掉，理由是"这段已经在前缀缓存里了"，但请求自己的 `page_table` 仍然指向这些页。一旦这些页被分配给别的请求并写入新的 KV，原请求就会用错误的 KV 继续解码。issue [#168](https://github.com/sgl-project/mini-sglang/issues/168)（2026-10-17，open）给出了完整的复现条件：mini-sglang 9a91cfa、Qwen3-0.6B、RTX 4060 Laptop 8GB、FlashInfer 后端，设置 740 个 KV slot 和 350 token 的 prefill budget，请求 A 与 B 共享 300 token 的前缀、B 的问题答案就在前 30 token 内，C 是一个无关的 200 token 提示；两个存在竞争的 PR [#142](https://github.com/sgl-project/mini-sglang/pull/142)（2026-07-08，open，+8/-2）和 [#154](https://github.com/sgl-project/mini-sglang/pull/154)（2026-10-05，open，+12/-2）都能通过这个复现，但都没有合并。对 AgentServe 来说这是首先必须排除的干扰项：多轮 Agent 场景里大量请求共享同一段 system prompt 和工具定义，正是最容易踩到这个问题的负载。

### 3.5 缓存完整性校验实际上是空的：#149 / #165

快照 `python/minisgl/scheduler/cache.py:81-91` 的 `CacheManager.check_integrity` 只在调度器空闲时（`scheduler.py:78-81` 的 `run_when_idle`）被调用，而且它只校验 `len(free_slots) + cache_pages == num_pages` 这个总量关系；`python/minisgl/kvcache/radix_cache.py:187-188` 的 `RadixPrefixCache.check_integrity` 是空实现（`pass`），树内从来没有被检查过。issue [#149](https://github.com/sgl-project/mini-sglang/issues/149)（2026-08-18，open）指出了后果：如果计数漂移，或者两个节点共享了同一个页索引，空闲检查依然会报 OK，问题只会在之后表现为错误的 decode KV 或 CUDA 非法内存访问。它提出的三个不变量是：每个缓存页只能存在于树中或 free_slots 之一、`evictable_size + protected_size` 必须与树一致、只有 `ref_count == 0` 的节点可被淘汰。PR [#165](https://github.com/sgl-project/mini-sglang/pull/165)（2026-10-13，open，+74/-1）实现了 BFS 遍历检查节点长度、ref_count 分布、页索引唯一性和环，但未合并。对我们来说，这条的价值在于：如果 V0.2 看到无法解释的非法访问或输出异常，最快的定位手段是先把这套不变量检查补上。

### 3.6 page_size 与 KV 准入口径：#198 / #80

快照 `python/minisgl/scheduler/prefill.py:39-63` 的 `_try_allocate_one` 用 `extend_len + output_len` 与 `cache_manager.available_size` 比较来决定是否准入（48-50 行），`prefill.py:65-90` 的 `_add_one_req` 里 `reserved_size += remain_len + output_len`（77 行）；`_try_allocate_one` 的 46 行还留着 `# TODO: better estimate policy`。这些都按 token 计数，而不是按页向上取整。在 page_size=1 时两者等价，所以默认路径没有问题；但一旦使用 page_size>1 的后端，准入检查会低估需要整页占用的 KV 量，分配时才发现要淘汰更多页，于是出现 #198 描述的断言失败。PR [#198](https://github.com/sgl-project/mini-sglang/pull/198)（2026-12-05，open，+11/-4）新增 `_kv_charge`，把计费改成 `(div_ceil(kv_len, page_size) - div_ceil(cached_len, page_size)) * page_size`，复现条件写得很具体：Qwen3-0.6B、page_size=256、`num_page_override=8`（共 2048 token）、三个"300 输入 + 380 输出"的 ignore_eos 请求，按 token 算是 3×680≤2048，按页算却需要 9 页，于是报 `AssertionError: Cannot evict 256, only 0 is evictable`。

这里有一条重要的"与我们的场景无关"的反面证据：快照 `python/minisgl/attention/fi.py:57` 把 `page_size` 类型写成 `Literal[1]`，66 行直接 `assert self.page_size == 1`；`python/minisgl/engine/engine.py:222-225` 在 `auto` 模式下按算力选择后端，`("fa,fi" if is_sm90_supported() else "fi")`，RTX 4090 是 sm_89，会选中纯 `fi`，于是 page_size 必须是 1。也就是说，**在我们这张 4090 上默认部署时 #198 根本不会触发**；它只对 fa/trtllm 后端或显式设了 `--page-size > 1` 的路径有意义。历史修复 [#80](https://github.com/sgl-project/mini-sglang/pull/80)（2026-02-22 合并，commit `dae78f6`）修的也是 page_size>1 的淘汰页对齐问题，快照 `tests/core/test_cache_allocate.py` 就是它的回归测试。

### 3.7 abort 与 overlap 的生命周期问题：#170 / #199 / #111 / #181

快照 `scheduler.py:169-198` 的 `_process_one_msg` 在收到 `AbortBackendMsg` 时会立刻 `_free_req_resources`（190-195 行），不等当前 in-flight 的 batch 处理完。而 overlap 调度的前提是"第 N 步的 forward 已经发出、结果下一轮才处理"，于是同一个请求会被处理第二次：如果它在 prefill 阶段被取消且命中了 radix 缓存，`cache_req` 会执行两次并解锁两次，触发 `assert node.ref_count >= 0` 崩溃（`radix_cache.py:113-130` 的 `lock_handle`）；如果没命中，第二次执行会把第一次刚放进去的页 free 掉，缓存被污染。issue [#170](https://github.com/sgl-project/mini-sglang/issues/170)（2026-10-18，open）用一张两行的表格把这两种情形讲得很清楚，PR [#199](https://github.com/sgl-project/mini-sglang/pull/199)（2026-12-05，open，+35/-11）的做法是：abort 时若请求在 in-flight batch 中，就先记入 `finished_reqs`，等这批结果处理完再释放，并在 `_process_last_data` 里优先处理这些请求。更早的 [#111](https://github.com/sgl-project/mini-sglang/pull/111)（2026-03-25，open，+24/-2）处理的是"请求在收尾时被 abort 导致 double free"的同类问题。对 AgentServe 的含义是：多轮 Agent 场景里超时、用户中断、工具调用失败都会触发取消，如果我们在 V0.2 压测时注入取消，就可能直接踩到这个 bug，必须先判断它是性能问题还是正确性问题。

### 3.8 EOS 之后多跑一步：#173 / #176 / #181

overlap 下第 N 步采样出 EOS 之后，第 N+1 步已经在 EOS 结果被处理之前启动了，而 `decode.py:14-15` 的 `filter_reqs` 只按长度过滤，于是这个已经结束的请求还会被再算一步。issue [#173](https://github.com/sgl-project/mini-sglang/issues/173)（2026-10-24，open）指出两个后果：一是这个多余的一步会以 `finished=False` 发出 `DetokenizeMsg`，离线路径 `llm/llm.py:74` 只在"finished 且是 EOS"时才丢弃，于是输出里多一个 token；二是那一步的 stale token_pool 写入可能污染下一个拿到同一 table 行的请求的 prompt。2026-11-03 有第三方在 9a91cfa 上用 Qwen2.5-0.5B、RTX 4070 Ti SUPER、WSL2、fi 后端复现，`max_running_req=4` 时 16 个短请求里有 12 个在 `finished=True` 之后又收到一条消息，多出来的 token 固定是 198。PR [#176](https://github.com/sgl-project/mini-sglang/pull/176)（2026-10-26，open，+2/-1）修的是 overlap 下 `max_tokens` 提前终止的变体，[#181](https://github.com/sgl-project/mini-sglang/pull/181)（2026-11-05，open，+20/-7）则引入 `copy_done_event`，让 EOS 请求等 in-flight step 真正完成后再 retire。这条对 V0.2 的直接影响是：如果基线负载里有短输出或 EOS 密集的请求，token 计数、吞吐和输出正确性都会被这个 bug 污染。

### 3.9 已合并的历史修复（作为对照与"同类问题会复发"的证据）

`main` 上快照之前合并的修复里，有几条和现在这批发的问题属于同一族，值得在写设计文档时一起引用。2026-01-06 的 `ef4367f`（"fix race condition in chunked prefill"）重写了 `DecodeManager.filter_reqs` 并清理了 `LLM.offline_send_result` 的批处理接口；同日的 `94fe255`（"fix potential dirty value of radix cache"）把 `insert_prefix` 里的 `indices[prefix_len:]` 改成 `.clone()`，避免树节点持有外部可变张量；2025-12-27 前后集中修了 `#44`（ref_count 断言）、`#46`（`match_prefix` 遍历父节点前保留 `matched_node`）、`#47`（`sum_input_len` 强制 prefill 预算）、`#48`（多 rank 模式下调用 `run_when_idle`）、`#52`（`lock_handle` 时漏掉的 lock/unlock）；2026-05-10 的 `ba3b55c`（#124）给 split 出来的父节点补了 `node.timestamp = tic`，修的是 LRU 语义；2026-05-17 的 `9a91cfa`（#113）就是快照 HEAD，为跨 TP rank 稳定 decode 顺序而按 uid 排序。这些修复说明"缓存与调度的生命周期"是这份代码反复出问题的地方，而不是某个孤立 bug。

### 3.10 其他相关问题与需要甄别的材料

[#147](https://github.com/sgl-project/mini-sglang/pull/147)（2026-08-07，open，3 文件 +13/-1）主张在引擎初始化时预热 radix 的 AOT kernel，避免第一个前缀匹配请求在关键路径上触发编译；[#102](https://github.com/sgl-project/mini-sglang/issues/102)（2026-03-12 提出，03-16 关闭）报告 offline bench 在 GB10（sm_121，PyTorch 尚不支持的算力）上稳定触发 CUDA 非法内存访问，崩溃点就在 `scheduler.py:143` 的 `copy_done.synchronize()`，关掉 overlap 可以绕开，最终按环境不兼容关闭；[#67](https://github.com/sgl-project/mini-sglang/issues/67)（2026-01-19 提出并当天关闭）是 overlap 下非阻塞传输未同步导致的非法内存访问，维护者当时给出的临时办法是 `MINISGL_OVERLAP_EXTRA_SYNC=1`，而这个开关在快照的 `env.py` 里已经不存在（`env.py:69` 只剩 `DISABLE_OVERLAP_SCHEDULING`），说明它后来被移除或改成常开；[#84](https://github.com/sgl-project/mini-sglang/issues/84)（2026-02-25 提出，02-26 关闭）是多 GPU 长序列生成后的显存泄漏，已由 `#87`/`#88` 修复；[#60](https://github.com/sgl-project/mini-sglang/issues/60)（2026-01-05，open）报告 torch.compile 兼容性差、H100 上比原生 FlashInfer 慢约 10 倍，维护者回应说没有把 torch.compile 作为目标，这是一条典型的"看起来是性能优化、实际不适用"的反面材料；[#12](https://github.com/sgl-project/mini-sglang/issues/12)（2025-12-18，open）是 CPU 推理支持，结论是没有 CPU 路径，所以我们的 CPU 工作只能做组件级微基准，不能做端到端推理；[#200](https://github.com/sgl-project/mini-sglang/pull/200)（2026-12-06，open）给 offline bench 加了参数化和 JSON 导出，作者的复现环境恰好是 RTX 4090 24GB / Ubuntu 22.04 / Python 3.12，可以借鉴它的口径来搭 V0.2 的基准。另外 `#99`（FlashInfer 版本升级解决 SM90 性能回退）、`#56`（CUDA Graph batch size 选择与 padding）、`#55`（批量 tokenizer）、`#37`（radix key 比较的 AVX2 优化）等 PR 都已关闭且未进入 `main`，与当前版本无关。

## 4. 反面证据、风险与不可核实项

第一类反面证据是"看起来是瓶颈、实际被现有机制掩盖"。overlap 调度的设计目标就是把 CPU 侧的调度开销藏到 GPU 计算后面（`docs/features.md:54-56` 引用 NanoFlow，`README.md:18-20` 也把 "Hides CPU scheduling overhead" 列为特性），所以 3.3 节列出的那些每 step Python 开销未必构成端到端瓶颈；另外 RTX 4090 上默认后端是 fi、page_size=1，`engine/engine.py:222-225` 的选择逻辑决定了 #198 这类页口径问题在默认部署里不会触发。第二类是"测量口径造成的假象"：现成的 `benchmark/client.py` 会低估 TTFT、把 chunk 间隔当 TPOT、把初始时间戳算成 token（3.2 节），`benchmark/offline/bench.py` 又只报吞吐、没有 TTFT/TPOT，并且显式用了 `page_size=256`，与在线 fi 路径不是同一套配置。任何直接拿这些脚本的输出去比较"优化前后"的做法都不可信。第三类是"容量层面可能让问题变轻"：按 Qwen3-0.6B 公开配置（28 层、8 个 KV 头、head_dim 128、bf16）估算，每个 token 约 112 KiB，24GB 卡按 0.9 的 memory_ratio 可用 KV 大约在 2×10^5 token 量级（该估算需要用实际 `config.json` 核实），在 1–4K 上下文、个位数并发下 radix 淘汰可能相当稀疏，所以"淘汰开销"的相关性要等实测再定。

风险方面，最需要警惕的是把未合并 PR 的"作者自述验证"当成既成事实。本报告引用的修复中，#197 只跑了 CPU 测试，#198/#199 的验证也以 CPU 断言和复现脚本为主，#173 的复现来自第三方而不是维护者，#142/#154/#165/#143/#147 都没有端到端数据；这些都只能算"有实现方案"，不能算"已证明收益"。上游自 2026-05-17 停更、104 个 issue/PR 全部 open，也意味着我们不能依赖上游评审来保证方案质量。

不可核实项需要单独标注：本次调研中，未认证的 GitHub API 配额在 2026-12-14 被耗尽（core remaining 0，重置时间约 2026-12-14T05:00Z），改用 harness 的 web_fetch 走另一出口 IP 访问 `https://api.github.com/repos/sgl-project/sglang/issues/46952` 与 `https://api.github.com/repos/vllm-project/vllm/issues/68079` 时均返回 HTTP 403 "API rate limit exceeded"。因此 PROJECT_SPEC 第 3 节候选池里引用的 SGLang #46952、SGLang-Omni PR #1724、SGLang #53510、vLLM #68079 这几条外部链接，本次**无法核实其真伪、标题与状态，必须标为"待核实"**，不能在设计文档或面试材料里当作已知事实引用。本报告所有 mini-sglang 的 issue/PR 状态、日期、diff 统计都来自 2026-12-14 的 GitHub API 与本地 `git show`/`git log` 实际输出，可以复核。

## 5. 候选问题排序

排序依据是三个维度的乘积：证据强度（有没有 issue/PR/代码/复现）、对 V0.2 的相关性（是否直接服务多轮 Agent 前缀共享、是否影响我们即将测量的指标）、可验证成本（本机 CPU 或单卡 4090 能否在 1–3 天内得出结论）。据此给出如下优先级，其中 P0 是前置条件，P1 是 V0.2 主假设候选，P2 是次级候选，P3 是观察项。

| 问题 | 对 V0.2 的相关性 | 复现成本 | 证据强度 | 建议优先级 |
|---|---|---|---|---|
| 基准脚本的 TTFT/TPOT/吞吐口径不可信（#183/#204） | 高：V0.2 所有结论都依赖它 | 低：纯客户端，可用 mock SSE 在 CPU 上验证 | 强：两个 open PR 的正文直接对应代码行为 | P0，先修再用 |
| prefill 优先导致 decode 饥饿（#195/#197/#155） | 高：Agent 每轮新请求都是 prefill 突发，会推高其他会话的 TPOT 尾延迟 | 中：CPU 可断言调度顺序，端到端需 4090 混合负载 | 强：TODO 注释＋issue＋CPU 复现；但无 GPU 端到端数据 | P1，V0.2 主假设 |
| 前缀 dedup 释放活请求仍在读的页（#168/#142/#154） | 高：共享 system prompt 的并发请求最容易触发 | 中：CPU 构造单测，端到端需 GPU 与并发 | 强：issue 带 Qwen3-0.6B 复现，两个 PR 都能通过 | P1，正确性前置 |
| 每 step 的 CPU 调度开销（#143 等） | 中高：0.6B 的 GPU step 很短，CPU 占比会被放大 | 低：CPU 微基准即可量化 | 中强：代码明确、有 O(n²) 诊断，但收益未测 | P1，先用数据决定是否优化 |
| prefill 队头阻塞（FIFO＋失败即 break＋整段预留） | 高：长 tool 输出/长历史会挡住后续短请求 | 低：CPU 构造 pending_list 即可观察 | 中：只有代码证据，无对应 issue | P2，与饥饿问题一起测 |
| abort/取消路径的 double free 与缓存损坏（#170/#199） | 中：Agent 超时、中断常见，压测会踩到 | 中：CPU 可复现调用顺序，端到端需 GPU | 强：issue＋PR＋明确代码路径 | P2，正确性前置 |
| radix 淘汰成本（全树遍历＋heapify＋每 token 节点） | 中：长会话推高树规模，但 24GB 下淘汰是否频繁待测 | 低：CPU 构树计时；GPU 用 `--num-pages` 压低强制淘汰 | 中：代码明确；spec 引用的 SGLang issue 待核实 | P2，先测频率再定 |
| page_size>1 的 KV 准入口径（#198） | 低：4090 默认 fi＋page_size=1 不触发 | 低：CPU 单测即可 | 强：issue 带精确复现 | P3，暂不投入 |
| 缓存完整性校验缺失（#149/#165） | 低到中：是定位工具而非性能问题 | 低：CPU 可实现 | 中：issue＋PR，未合并 | P3，作为排障工具准备 |
| 缓存感知调度（#76/#155/#119，SGLang 侧参照待核实） | 最高：正是多轮前缀共享的直接优化点 | 高：涉及 mixed batch 与 attention backend | 弱到中：三个未合并 PR，均无端到端数据 | P3，V0.3 方向 |

排序理由可以概括为：先把测量工具修好，否则后面的数字无法解释；再挑一个"上游明确未完成、有 issue、有 CPU 复现、但没有 GPU 端到端数据"的调度问题作为 V0.2 主假设，这正好是 decode 饥饿；同时把前缀共享场景下的正确性问题提前排除，避免性能数据被错误输出污染；CPU 开销与队头阻塞属于低成本可量化项，适合先测占比再决定是否投入；淘汰成本与 page_size>1 的问题需要先证明触发频率，否则容易做无用功；缓存感知调度相关性最高但工程成本最大、证据最弱，应放在 V0.3 而不是 V0.2。

## 6. 结论、待验证项与未完成部分

综合来看，V0.2 最值得优先验证的假设有两个。第一个是主假设：在"持续有新请求 prefill 到达"的混合负载下，`_schedule_next_batch` 的 prefill 优先会让正在 decode 的长输出请求被持续推迟，表现为这些请求的 TPOT p95/p99 显著上升，日志里能看到连续的 prefill 批次夹在两次 decode 之间；这个问题在快照代码里是显式 TODO，在上游是 #195/#197，但修复者自己承认没有做过 GPU 端到端测量，所以"它值多少"目前没有公开数字。第二个是并行要做的正确性前提：并发请求共享同一段长 system prompt 时，`cache_req(finished=False)` 是否会释放活请求仍在读的重复页（#168），以及 `--cache radix` 相对 `--cache naive` 的 TTFT 差值到底有多大——这决定了我们后续"前缀共享收益"的测量是否干净。

以下内容目前只能标为"待实测核实"，不能写成结论：每个 decode step 的 CPU 调度开销占 step 时间的比例（overlap 到底掩盖了多少）、radix 淘汰在 Qwen3-0.6B/24GB 下是否真的频繁、page_size>1 路径在真实部署中是否会出现、Qwen3-0.6B 的实际 KV 配置与 24GB 下的 token 容量、#173 的"EOS 后多一个 token"是否会在我们的负载上复现、以及 SGLang/vLLM 那几条外部引用（待核实）。此外，本报告没有做的事包括：没有实际运行任何 GPU 实验或基准测试，没有对 #155/#119/#165/#147 等 PR 做完整的代码移植与验证，没有核实 PROJECT_SPEC 引用的外部链接，也没有评估上游停更之后仓库的长期维护风险——这些都需要在 V0.2 的实验和设计阶段补齐。

**本报告结论需要在 V0.2 实测中验证。** 本文档的定位是"调研证据与假设排序"，不是性能结论；所有排序都会在拿到真实 TTFT/TPOT 分布、缓存命中率和调度延迟数据之后重新评估。

## 7. V0.2 实测后的证据更新（2026-12-14）

第一次有效的 GPU 基线（`v02-server-20261214T074723Z-e8219d74`）已经跑完，完整结果见 `docs/experiments/v02-baseline.md`。把实测对照回本报告的排序，有几条重要修正，记录如下，后续排序以这一节为准。

第一，原本列为 P1 主假设的 **decode 饥饿没有被本轮负载复现**：每 250 ms 到达一个 1024 token 短请求、同时 4 个长输出请求解码的场景里，探针只记录到 2.4% 的 decode 间隔被 prefill 批插入，arrival 流的 TPOT p95（10.0 ms）与 background（8.8 ms）差距很小。这不能说明问题不存在，只能说明该到达密度和 prefill 规模不足以制造饥饿；在更重的负载（更短到达间隔、更长 prefill、或更多并发长输出）下需要重测。因此这一项从"V0.2 主假设"降为"待在更重负载下验证的 P2 候选"，不能继续当作第一优先级。

第二，原本列为 P1、但"收益未测"的 **每个 decode step 的 CPU 调度开销**，在本轮拿到了量级证据：decode forward 的 p50 约 6.5 ms，而 0.6B bf16 权重的显存带宽下界约 1.2 ms；decode batch 中位数为 1、GPU 利用率均值约 10%；关闭 overlap 后 S2-c2 的 TPOT 从 8.71 ms 升到 21.86 ms，idle 占比从 0.591 升到 0.867。这组对照回答了报告里"overlap 到底掩盖了多少"的待验证项——掩盖的至少包含每步的阻塞等待，但**具体到"kernel 发射 / Python 循环 / 前端往返"三者各占多少，本轮没有拆分**，因为既未开 CUDA Graph 对照，也没有 kernel 级 Profiler。因此 **#143 类问题仍是下一轮最优先的性能候选，但其定位强度是"假设"而非"已确认瓶颈"**，必须先用 CUDA Graph 对照把发射与 Python 开销分开，才能决定改哪里。

第三，原本列在 P1 正确性前置里的 **前缀 dedup 释放活页（#168/#142/#154）** 本轮没有被覆盖：`pressure` 档的 S3 虽然是共享前缀，但请求是顺序执行的，不存在"一个请求在 decode、另一请求插入相同前缀"的并发窗口，所以这一条仍是未验证的正确性风险，下一轮要用专门的并发共享前缀用例去触发，而不是靠性能基线碰运气。

第四，**#173 的"EOS 之后多跑一步"在 overlap 档位上被确认，并且给出了精确形态**：radix、naive、pressure 三个开启 overlap 的档位，正式请求的 `steps_delta`（客户端内容 chunk 数减 `max_tokens`）恒为 -1，`ntokens` 比标称 `max_tokens` 少 1 而 `sse_events` 多 1；探针日志里每个非预热请求都有两个 `finished=1` 的 token 事件（末尾两个不同 token id）。关闭 overlap 的 `radix-ns` 档位没有这个现象，93 个正式请求的 `steps_delta` 全部为 0。这和本文档 3.8 节引用的上游讨论一致，也解释了为什么"按标称 max_tokens 数输出 token"会差 1。机制上，`minisgl/server/api_server.py:160-188` 的 `stream_chat_completions` 在 `if ack.finished: break` 之后才单独补发只有 `finish_reason: "stop"` 的收尾 chunk，客户端跳过这条收尾 chunk 时，把挂在同一条 ack 上的最后一个真实 token 也一起丢掉了。它是上游收尾竞态，不是本项目改动引入的；在后续任何以 token 数为分母的指标里都要显式处理。

第五，**淘汰成本在极端压力下才有存在感**：`pressure` 档用 2048 页（页大小 1 token，总容量 2048 token）制造了约四倍超载，命中率 0.3%、发生 23 次淘汰、淘汰本身 p50 约 1.5 ms，但 TTFT 被推到 233 ms，主要来自被淘汰页的重算 prefill，而不是淘汰函数本身。要判断"淘汰是否值得优化"，需要把页池调到接近工作集大小再测频率，本轮数据不足以支持任何"radix 淘汰是瓶颈"的结论。

第六，本项目自建客户端直接读原始 SSE、不走 OpenAI SDK，因此 #183/#204 指出的内置 benchmark 计时口径偏差不影响本项目的数字；但上游内置 benchmark 本身仍未修复，引用它的社区数据时要标注。

综合起来，实测后的优先级是：先做 **每步 CPU 开销**（#143，先用 CUDA Graph 对照分层，再决定实现）作为下一轮主假设；并行完成 **dedup 活页、abort 立即释放、EOS 多 token 三处正确性回归**；然后是 **缓存压力（接近工作集的页池）** 与 **更重负载下的 decode 饥饿/队头阻塞**；page_size>1、缓存完整性校验、缓存感知调度仍留在更后。上述判断的依据是可复核的实验数据，不是本报告的理论推测；如果下一轮实测推翻了其中任何一条，应以新数据为准并回写本节。

第七，**跨档位输出文本的哈希差不能用来证明缓存语义错误**，这是对第三节"正确性前置"清单的一次重要收敛；至于差异的物理成因，目前仍是待验证假设。`radix` 与 `naive` 的逐请求全文哈希一致率只有 0.25 至 0.75，但同一档位跨运行也只有 0.89 至 0.91；`radix` 与关闭 overlap 的 `radix-ns` 在 S2-c1、S2-c2 上 token 序列 16/16 完全相同，说明差异来自"是否走带缓存前缀的 prefill"而不是调度模式。`S3-reuse` 受控实验给出最有力的对照：`reuse-naive` 同一 prompt 三次输出完全相同，`reuse-radix` 的第 2、3 次彼此逐位相同而第 1 次不同，两次独立运行复现同一结果，且差异文本是语义等价改写。因此 #168/#142/#154 这类"缓存内容被写坏"的风险**不能**用跨档位哈希差来举证，本轮也没有观察到这类证据；它们仍需专门的并发共享前缀用例去触发，这条没有变化。需要与上述结论区分开的是机制解释：`attention/fi.py:203-208` 确实按 batch 形状切换 prefill 分支，首次请求是 `extend=1029 / cached=3`、后续是 `extend=1 / cached=1031`，但"分支不同 → kernel 不同 → bf16 归约顺序不同 → 贪心翻转"这条链本轮只验证了第一环，没有采集 logits，属于待验证假设，不应写成结论。同一实验还记录了一个负收益现象：串行 `S3-reuse` 下 `reuse-radix` 比 `reuse-naive` 慢；这与 `pressure` 档的表现一起说明命中率本身不是收益指标。

## 附录：复现要点与证据入口

| 用途 | 入口 |
|---|---|
| 官方在线对照（radix vs naive） | `README.md:169` 的 `--cache naive` 命令 |
| overlap 消融 | `MINISGL_DISABLE_OVERLAP_SCHEDULING=1`（`env.py:69`、`scheduler.py:121-131`） |
| chunked prefill 规模 | `--max-prefill-length`（`scheduler/config.py:16` 默认 8192） |
| 并发上限 | `--max-running-requests`（`engine/config.py` 默认 256） |
| 强制淘汰以测开销 | `--num-pages` 压低容量（`server/args.py`） |
| 缓存管理器 CPU 单测 | `tests/core/test_cache_allocate.py`（纯 CPU 构造 `CacheManager`） |
| 调度顺序观察 | `scheduler.py:219-225`、`prefill.py:126-151`、`decode.py:32-35` 三处打点 |
| prefill 内核分支切换 | `attention/fi.py:203-208`（整段 / extend / decode 三分支）与 `attention/fi.py:113-160` 的 `plan(...)` 参数 |
| 指标口径参考 | `benchmark/client.py:320-404`（注意 3.2 节指出的偏差） |
| 上游全部 issue/PR | `https://github.com/sgl-project/mini-sglang/issues`、`https://github.com/sgl-project/mini-sglang/pulls`（访问日期 2026-12-14） |
