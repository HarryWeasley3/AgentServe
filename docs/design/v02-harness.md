# V0.2 测量工具设计（调度器插桩与端到端基准）

V0.2 的第一项任务不是优化，而是在未经修改的 Mini-SGLang 上拿到可信、可复现的端到端基线：同一套固定负载下，TTFT、TPOT、吞吐和 KV Cache 行为是什么样，调度器的时间到底花在哪里。上游自带的 `minisgl.benchmark` 客户端只能给出粗粒度的客户端视角（而且 TTFT 的计时起点在 `create()` 返回之后、TPOT 实际是 SSE chunk 间隔、token 数把初始时间戳也算进去），并且完全没有前缀命中率、淘汰、调度延迟这些调度器侧指标。因此本项目在 V0.2 里自建了一套"客户端 + 调度器探针"的双侧测量工具，本文记录它的设计动机、组件划分、事件定义和已知局限。

## 1. 测量目标与约束

这项工作服务于一个具体的可证伪假设：在持续到达的多轮/并发负载下，Mini-SGLang 默认的"prefill 优先、decode 其次"调度策略是否会让 decode 请求被不断到达的 prefill 长期饿死，从而让 TPOT 尾延迟恶化。要检验这个假设，需要同时拿到两侧的证据：客户端看到的逐 token 到达时间，以及调度器在每一步做出的决策（这一步跑的是 prefill 还是 decode、批里有哪些请求、每个请求的 KV 位置、有没有发生前缀匹配和页淘汰）。只靠客户端时间戳无法区分"decode 变慢是因为 GPU 计算慢"还是"decode 根本没被调度"。

约束有三条。第一，基线必须是未经修改的 Mini-SGLang（固定 commit `9a91cfaf`），任何插桩都不能改变调度语义、内存布局或批次组成，否则测出来的就不是原版。第二，测量工具本身要能在 Windows 开发机上用纯标准库做单元测试，不能强依赖 torch 或 GPU，否则本地无法回归。第三，所有实验必须能通过既有的 `scripts/workflow.py` 从本地发布到 GitHub、再在共享服务器上执行并回传，结果目录要带完整提交号、设备信息和 SHA256 校验。

## 2. 组件划分

整套工具由六个文件组成，职责边界清晰：`scripts/v02.py` 是远端实验的驱动脚本，负责环境准备、启动服务、执行档位、清理资源；`scripts/v02_server.py` 是自定义启动器，用上游的 `launch.py` 启动拓扑搭起服务，但把调度器换成插桩子类；`scripts/v02_worker.py` 是子进程入口，保证探针在调度器子进程里安装；`scripts/v02_probe.py` 只负责记录事件，不依赖 torch；`scripts/v02_bench.py` 是客户端，负责构造负载、发流式请求并记录逐 chunk 时间；`scripts/v02_analyze.py` 把客户端记录和调度器事件按请求 key 关联，算出汇总指标和 Markdown 报告。另有 `scripts/v02_trace.py` 单独处理 Mooncake Trace 适配，与 GPU 档位解耦。

```mermaid
flowchart LR
    subgraph Local["Windows 本地"]
        WF["scripts/workflow.py"] -->|git push / ssh| SRV
        WF -->|scp 回传| RES["results/returned/"]
    end
    subgraph SRV["Ubuntu 实验机（单卡 GPU2）"]
        V02["scripts/v02.py<br/>档位驱动"] --> SVR["scripts/v02_server.py<br/>自定义启动器"]
        SVR --> WK["scripts/v02_worker.py<br/>子进程入口"]
        WK --> PRB["v02_probe.install()"]
        V02 --> BENCH["scripts/v02_bench.py<br/>客户端"]
        PRB --> SCHED["Scheduler 事件<br/>scheduler.jsonl"]
        BENCH --> CLIENT["客户端记录<br/>client.jsonl"]
        V02 --> ANA["scripts/v02_analyze.py"]
        ANA --> SUMMARY["summary.json / summary.md"]
    end
```

这里有一个容易被忽略的工程细节：探针不能在驱动脚本进程里安装。Mini-SGLang 用 `multiprocessing` 的 spawn 模式为每个 TP rank 起独立的调度器进程，调度器实例只在子进程里存在；如果在父进程里给 `Scheduler` 类打补丁，子进程 import 时会重新拿到未打补丁的类。`v02_server.py` 的做法是：调用上游 `launch.py` 的 `start_subprocess` 之前，把 `_run_scheduler` 需要调用的入口换成一个我们自己定义的、在子进程内部执行的函数（`v02_worker.py` 的 run），这个函数先构造 `ProbeScheduler`（`Scheduler` 的子类，在 `__init__` 末尾调用 `v02_probe.install()`），再进入 `run_forever()`。这样插桩发生在正确的进程和正确的时机，而且完全不改动 `third_party/` 下的上游源码。

## 3. 插桩方式与事件定义

探针通过替换运行中 `Scheduler` 实例的绑定方法实现：每个包装器先记录事件，再原样调用原实现并把返回值透传。之所以用实例属性而不是 `__getattribute__` 或 monkeypatch 类，是因为这样不影响上游类的任何定义，探针也能在 `install()` 时按需跳过不存在的属性（例如新版本改了方法名就报错而不是静默失效）。记录使用行缓冲的 JSONL 文件，每行一个 JSON 对象，公共字段 `e`（事件名）和 `t`（`time.perf_counter()` 时间戳），其余字段视事件而定。写失败时只计数并停用记录器，绝不抛进推理主循环。

| 事件 | 触发位置 | 关键字段 | 用途 |
| --- | --- | --- | --- |
| `arrive` | `prefill.add_one_req` | `uid, key, input_len, max_tokens, queued, decoding` | 请求进入调度队列的时刻与当时队列压力 |
| `match` | `cache.match_req` | `uid, input_len, matched, dt` | 前缀匹配命中长度与匹配耗时 |
| `cache` | `cache.cache_req` | `uid, matched, device_len, finished, evictable, protected, total, free_pages` | 缓存插入后的容量状态 |
| `alloc` | `cache.allocate_paged` | `n, free_before, free_after, dt` | 页分配开销 |
| `evict` | `cache._allocate` | `needed, free_before, free_after, dt` | 只有确实发生淘汰时才记录 |
| `schedule` | `_schedule_next_batch` | `phase, n, dt, queued, decoding, reqs` | 每个调度决策：跑了 prefill 还是 decode、批里每个请求的 `extend_len/cached_len/device_len` |
| `forward` | `_forward` | `phase, n, dt` | 单个 forward 的耗时（含 CUDA Graph replay） |
| `process`/`sync` | `_process_last_data` | `phase, n, dt` | 生成 token 前后的 Python 处理耗时，`sync` 含等待 GPU 完成 |
| `token` | `send_result` | `uid, tok, finished` | 每个输出 token 的引擎侧产生时刻 |
| `idle` | `receive_msg(blocking=True)` | `dt, msgs` | 调度器阻塞等待新消息的时间 |
| `boot` | 服务启动时一次 | `num_pages, page_size, max_seq_len, max_running_req, kv_bytes_per_token, ...` | 显存预算与容量事实 |

事件的时间戳都来自同一个进程的 `perf_counter()`。客户端和调度器跨进程，两个时钟的绝对值没有可比性，因此两侧通过请求 key 关联（`sha1(struct.pack("<Ni", ...))[:16]`，客户端用同一套 tokenizer 编码 prompt 得到 token ids 后计算），然后比较同一请求内相邻事件的时间差，而不是比较跨进程的绝对时刻。

## 4. 客户端口径

客户端直接对 `/v1/chat/completions` 发流式请求，用原始 HTTP 连接逐段读取 SSE，而不是走 OpenAI SDK。这样做是为了控制计时边界：`ttft_ms` 定义为从发出请求到收到第一个 token chunk 的时间，`tpot_ms` 定义为第一个 token 之后相邻 token chunk 的平均间隔，`e2e_ms` 从请求发出到流结束。每个 token chunk 的到达时刻都单独记录在 `token_times` 数组里，供后续算 P50/P95/P99 和画时间线。请求统一 `temperature=0, top_k=1, ignore_eos=True`，并且显式校验收到的 token 步数等于 `max_tokens`。

这里有一处必须记录的上游行为：在 overlap 调度下，请求收尾时调度器可能对同一个请求重复发出一条 `finished=True` 的 `DetokenizeMsg`，前端在收到第一条 finished ack 后就会 `break` 并删除 ack 表项，第二条 ack 到达时因 uid 已不存在而被丢弃。客户端看到的现象是恰好少一个 token chunk（64 期望、63 实得），而引擎侧探针记录的 token 事件数是对的。这个差异是上游 overlap 调度的收尾竞态，不是客户端解析错误；工具因此允许 1 个 token 的缺口并在 `steps_delta` 字段里显式记录，超过 1 个仍视为异常。后续正式基线会同时对比 `MINISGL_DISABLE_OVERLAP_SCHEDULING=1` 的档位，验证这个解释。2026-12-14 的基线运行已经验证了这一点：`radix`、`naive`、`pressure` 三个开启 overlap 的档位，全部 105 个正式请求的 `steps_delta` 都恰好是 1；关闭 overlap 的 `radix-ns` 档位则完全一致（0）。探针日志里每个非预热请求都有两个 finished token 事件（例如请求 0：6 个 unfinished + 1896(finished) + 264(finished)），和"多生成 1 个 token、发送两次 finished 回复、前端收到第一次即中断"的解释吻合。因此按标称 `max_tokens` 计算输出长度会差 1，TPOT 不受影响。

## 5. 档位与场景

实验分四个档位，全部使用同一张已授权 GPU、同一模型、同一组负载，只改变一个变量：`radix` 是默认的基数树前缀缓存 + overlap 调度，是主基线；`naive` 是关闭前缀复用的朴素缓存，用来量化前缀共享带来的收益；`radix-ns` 是 radix 加 `MINISGL_DISABLE_OVERLAP_SCHEDULING=1`，用来把 overlap 的影响单独拆出来；`pressure` 把页池从 16384 压到 2048 以制造缓存压力，观察淘汰和重算成本。每个档位独立起服务、跑场景、清资源，档位之间不共享 KV 状态。

前三个档位跑同一组六个场景：S1-multiturn 是固定多轮对话（5 轮，每轮在完整历史上追加 160 token，输出 64 token，复用系统提示与历史前缀）；S2-c{1,2,4,8} 是 16 个请求、并发 1/2/4/8 的短会话负载，输出 64 token；S4-arrivals 是开放式到达：每 250 ms 到达一个 1024 token 的短请求（输出 16 token），同时 4 个上下文只有 64 token 的长输出请求在解码（每个 512 token），共 20 个到达，用来制造 prefill 与 decode 的竞争。`pressure` 档位只跑 S3-reuse：8 个共享长前缀的上下文各重复 3 次，在 2048 页的池子里观察前缀命中、淘汰与重算。每个场景开始前先用两个固定请求做 warmup（加载 kernel、预热分配路径），warmup 记录单独标记，不计入正式统计。

## 6. 已知局限

第一，跨进程时钟只能做相对比较，客户端与调度器事件不能直接相减。第二，客户端 token 步数存在上述 upsteam 收尾竞态造成的 ±1 偏差，所以以引擎侧 token 事件作为 token 数的权威来源，客户端只负责"用户可观察到的"到达时间。第三，共享服务器上其他用户的进程可能在档位之间短暂占用显卡，驱动脚本在每次启动前做空闲检查并重试，但如果实验期间发生资源竞争，结果只能作废重跑，不能把噪声当结论。第四，`idle` 事件只在调度器阻塞等待消息时记录，无法覆盖启动加载、tokenizer 等纯 CPU 阶段，因此 `idle_ratio` 只在"首个 arrive 到最后一个 token"的窗口内有意义，报告里会显式标注窗口与样本量。

此外还有三点口径边界需要在读结果时记住。其一，`decode_gap` 的 p99 和最大值会被场景之间的空闲污染（例如 `radix` 的最大间隔 7 秒出头基本都来自场景切换和 Trace 阶段，而不是模型卡顿），所以结论以 p50/p95 为主，长尾只在"间隔是否被 prefill 插入"这类比例统计里使用。其二，引擎侧统计包含每个场景开头的两个预热请求，它们的 p99 和最大值会包含首次 kernel 编译的秒级尖峰（例如 `pressure` 的 prefill forward 最大值 3.5 秒，这一场景所有 26 次 prefill 中只有预热请求是这个量级），所以引擎侧长尾要结合预热标记一起看。其三，每个场景的执行体是独立子进程，里面要加载 tokenizer（约 8 秒）再发请求，因此 `profile` 级窗口包含这部分启动开销，`idle_ratio` 不等于"模型在空闲"。
