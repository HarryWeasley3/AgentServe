# V0.2 原版引擎性能基线（方案与结果）

本文档记录 V0.2 首项任务的实验方案、测量口径、原始数据位置和结论。任务是 `PROJECT_SPEC.md` 第 7 节规定的顺序：先在授权单卡上测出未经修改的 Mini-SGLang 的 TTFT、TPOT 和吞吐，再依据实测瓶颈决定后续优化方向。阅读本文前建议先读 `docs/design/v02-harness.md`，那里解释了测量工具的组件划分、插桩方式和事件定义。

## 1. 目标与可证伪假设

本阶段要回答的问题不是"哪个优化有效"，而是"原版引擎在固定负载下表现如何、瓶颈在哪个环节"。因此假设的写法是：如果调度器在持续到达的负载下优先切走 prefill、把 decode 请求推到队尾，那么在并发多轮与开放式到达场景里，客户端观察到的 TPOT 尾延迟会显著高于单请求场景，同时调度器探针会记录到 decode 步之间存在大量被 prefill 批填充的间隔。可以证伪的情形包括：decode 步间隔与单请求 TPOT 几乎一致（说明 GPU 计算才是主因）、或 prefill 批之间几乎没有 decode 步（说明负载没有制造出竞争）、或所有场景的 idle 占比都很高（说明瓶颈在等待而不是计算）。

对照设计上，每个档位只改变一个变量并回答一个问题：`radix`（前缀缓存 + overlap 调度）与 `naive`（无前缀复用）的差值量化前缀共享的收益；`radix-ns`（radix + `MINISGL_DISABLE_OVERLAP_SCHEDULING=1`）把 overlap 调度的影响单独拆出来；`pressure`（页池 16384 → 2048）观察缓存淘汰与重算；后加的 `reuse-radix` 与 `reuse-naive` 只跑 S3-reuse 一个场景、页池保持 16384，用来判定"命中缓存后生成的结果是否仍然可复现"。前四个档位的负载、模型、GPU 与测量口径完全一致，两个复用档位之间也只差 `cache_type`。

## 2. 环境与固定条件

实验在共享 Ubuntu 实验机上执行，全部运行都只使用用户临时授权的单张 RTX 4090，所有命令显式设置 `CUDA_VISIBLE_DEVICES`。首次基线 `e8219d74` 使用 GPU2（UUID `GPU-ff2cb6ea-59ac-f3f4-b959-4e25b48156d0`）；此后 GPU2 被其他用户的常驻进程占用（稳定约 1.4 至 1.5 GB 显存），经用户同意改用空闲的 GPU3（UUID `GPU-e4bfc7c6-f546-475b-0999-58541c9b1004`），两次重复基线 `dd151df8`、`06c0cef8` 与两次复用档实验 `b5a442e0`、`e8c9dfbc` 都在 GPU3 上完成。两张卡是同机同型号同驱动（RTX 4090 24 GB、550.144.03），但分属不同物理卡，因此跨运行比较只看比值与量级，不把绝对值差异归因于卡间差异。GPU 型号、显存、驱动和 CUDA 版本由 `scripts/v02.py` 在启动前写入 `run.json` 与 `prepare.json`，包括整卡已用、空闲、计算进程列表和启动前后对比；每次档位启动前都要求目标卡没有 compute 应用且空闲显存大于 8 GiB，不满足就等待重试，最终不满足则整个档位失败而不是绕过检查。五次运行的启动前状态一致：整卡 15 MiB 已用、24197 MiB 空闲、利用率 0%、`apps_before` 为空。

固定条件：模型 `Qwen/Qwen3-0.6B`（revision `c1899de289a04d12100db370d81485cdf75e47ca`，权重 SHA256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`）；dtype bfloat16；tensor parallel 1；`--page-size 1`（与上游默认一致，便于探针拿到精确的 `cached_len`）；`--num-pages 16384`（`pressure` 档位为 2048）；`--max-running-requests 8`；`--max-seq-len-override 2560`；`--max-prefill-length 2048`；`--cuda-graph-max-bs 0`（避免 CUDA Graph 对步间计时的干扰，第一轮先用 eager 路径跑通，后续对照再开启）。服务只监听 `127.0.0.1:1919`。每个档位启动前用 `nvidia-smi -lms 250` 采样整卡显存与利用率，实验结束后核对显存回落。

生成参数固定为 `temperature=0, top_k=1, max_tokens` 由场景指定、`ignore_eos=True`，以拿到固定长度的输出，便于跨档位比较 TPOT。每个场景开始前先用两个固定请求做预热（加载 kernel、预热 CUDA Graph 相关路径、触发一次缓存分配），预热记录带 `warmup=true` 标记，不计入统计。

## 3. 测量口径

客户端直接读原始 SSE，统计 `ttft_ms`（发请求到第一个 token chunk）、`tpot_ms`（第一个 token 之后相邻 token chunk 的平均间隔）、`e2e_ms`（到流结束），每个请求都记录 `token_times` 数组，所有指标都按 p50/p95/p99 和样本量报告。引擎侧由插桩探针记录每个 token 的生成时刻、每个调度决策的批次组成（phase、每个请求的 `extend_len/cached_len/device_len`）、前缀匹配长度、缓存容量、淘汰、forward 与 `copy_done.synchronize()` 的耗时、以及调度器阻塞等待的时长。两侧通过请求 key（对 token ids 做 sha1）配对，同一请求内比较调度时刻与 token 时刻的差值，跨进程绝对时间不做直接相减。

正确性检查分三层。第一层是运行完整性：`/v1/models` 可用、每个请求返回非空文本、服务退出码为 0、清理后目标卡显存回到启动前水平且没有本项目残留进程。第二层是客户端计数一致性：客户端内容 chunk 数与标称 `max_tokens` 的差在 overlap 档位恒为 -1、在非 overlap 档位恒为 0，两者都已被源码机制解释（见 6.5 节），超出这个范围的才记 `error`。第三层是输出语义一致性：`scripts/v02_correctness.py` 按请求 key 对齐各档位的 `text_sha256`，统计跨档位文本一致率与档内重复一致性，判定口径与证据见 6.8 节——跨档位哈希不同不等于缓存错误，真正的判据是"同一条计算路径内是否确定、差异是否是语义等价的改写"。只有 `bench_ok` 为真且每个场景 `errors=0` 的档位才进入统计，否则该次运行作废重跑，不做选择性丢弃。

## 4. 负载设计

S1-multiturn 用固定系统提示加 5 轮对话构造单会话负载，每轮把完整历史作为 prompt 再追加 160 token，输出 64 token；S2-cN 用 16 个请求、并发 N（N=1/2/4/8）的短会话，测量并发度对 TTFT 和 TPOT 的影响；S4-arrivals 用 open-loop 方式：每 250 毫秒到达一个 1024 token 的短请求（输出 16 token），同时 4 个上下文只有 64 token 的长输出请求在解码（每个 512 token），共 20 个到达，用来测量"prefill 周期性到达时 decode 是否被饿死"；S3-reuse 让 8 个 1024 token 的上下文各连续发 3 次、严格串行，用来观察同一 prompt 在"首次冷启动"与"后续整段命中"两种情形下的输出是否一致。`pressure` 档位在 2048 页的小池子里跑 S3-reuse 以制造频繁淘汰，两个复用档位则在 16384 页的池子里跑同一个场景以保留完整前缀。所有 prompt 由固定种子生成确定性 token 序列，多轮历史用批量拼接构造，避免逐轮重复编码历史带来的客户端开销污染计时。

每个档位的完整场景序列及参数写在该档位的 `profile.json` 里，驱动脚本按同一顺序执行，任何场景失败只记录并继续，全部结束后统一汇总 `bench_ok`。

## 5. 原始数据与复现

远端结果目录为 `results/v02-server-<UTC 时间>-<后缀>/`，包含 `run.json`、`prepare.json`、每个档位的 `profile.json`、`gpu.csv`、`scheduler.jsonl`、各场景的 `client.jsonl` 与 `bench.json`、以及 `summary.json`/`summary.md`。回传后逐文件校验 SHA256（`scripts/workflow.py` 的 `verify_v02`），本地再核对提交号、远端退出码。

复现命令（在 Windows 工位、已授权 GPU 的前提下）。把 `--v02-gpu` 换成当次获得授权的完整 UUID；本文五次运行用过两个：首轮是 GPU2 的 `GPU-ff2cb6ea-59ac-f3f4-b959-4e25b48156d0`，其余四次是 GPU3 的 `GPU-e4bfc7c6-f546-475b-0999-58541c9b1004`。

```powershell
$env:GIT_CONFIG_COUNT='1'; $env:GIT_CONFIG_KEY_0='http.sslBackend'; $env:GIT_CONFIG_VALUE_0='openssl'
$env:UV_CACHE_DIR="$env:TEMP\agentserve-uv-cache"
uv run python scripts/workflow.py --v02-gpu <获授权的完整GPU-UUID> --v02-offline --v02-trace
```

`--v02-profiles` 默认是 `radix,naive,radix-ns,pressure`，即 6.2 至 6.6 节的主数据。只重跑重复基线或复用正确性对照时显式指定档位，可把单次运行压到几分钟：

```powershell
uv run python scripts/workflow.py --v02-gpu <获授权的完整GPU-UUID> --v02-offline --v02-profiles radix,naive
uv run python scripts/workflow.py --v02-gpu <获授权的完整GPU-UUID> --v02-offline --v02-profiles reuse-radix,reuse-naive
```

离线分析（不需要 GPU）：`uv run python scripts/v02_correctness.py --run results/returned/v02-server-<...>` 生成逐请求的跨档位文本哈希对照与档内重复一致性，`scripts/v02_analyze.py` 由工作流自动调用，也可以在本地对已回传目录重新生成 `summary.json`/`summary.md`。

## 6. 结果

### 6.1 运行与数据完整性

本次基线运行是 `v02-server-20261214T074723Z-e8219d74`（commit `ea4a62b6b05c7495fa933cf5559b0d7e678fa394`），2026-12-14T07:47:51Z 开始、07:59:57Z 结束，共 12 分 6 秒。实验机为 `ubuntu-ESC4000-E10`，驱动 550.144.03，Python 3.12.12，Torch 2.9.0+cu128，transformers 4.57.3；GPU 为单张 RTX 4090（`GPU-ff2cb6ea-59ac-f3f4-b959-4e25b48156d0`），启动前整卡 15 MiB 已用、24197 MiB 空闲、利用率 0%，`apps_before` 为空。四个档位各起一次服务，运行结束后每个档位的 `cleanup.released` 都为 true，档位之间没有残留进程。`run.json` 的 `status` 为 `done`、`failures` 为空，所有场景 `bench_ok` 为真且 `errors=0`，共 303 个正式请求（radix/naive/radix-ns 各 93 个，pressure 24 个）外加 38 个预热请求（每个场景 2 个，radix、naive、radix-ns 各 12 个，pressure 2 个，client 总行数 341），没有失败请求，也没有为了凑结果丢弃样本。
原始数据在本地 `results/returned/v02-server-20261214T074723Z-e8219d74/`（约 11.7 MB 的 JSONL 与日志），仓库内保留轻量快照 `results/v02-baseline-20261214T074723Z-e8219d74/`；快照里的 `hashes.txt` 是回传后对所有文件重新计算的 SHA256 清单，`run.json` 与 `prepare.json` 记录了提交、GPU、依赖与模型校验信息。同一次运行中 Trace 阶段也单独执行成功（`trace.exit` 为 0），它只做长度/到达时间/块级共享结构的重建与校验，没有把重建出的请求真正打到服务上，这属于后续工作。

在首次四档位基线之后又完成了四次独立运行，用于满足"重复至少三次"的要求并回答正确性问题。五次运行的元数据如下，本地原始目录都在 `results/returned/`，仓库内轻量快照在 `results/v02-repeat-20261214/<后缀>/`（含 `run.json`、`summary.json`、`summary.md`、`correctness.json`、`correctness.md`、`hashes.txt`、`SHA256SUMS`、`commit.txt`、`exit.txt`、`prepare.json`）：

| 结果目录 | 提交 | 启动（UTC） | 时长 | GPU | 档位 | client 总行数（含预热） | 用途 |
| --- | --- | --- | ---: | --- | --- | ---: | --- |
| `...T074723Z-e8219d74` | `ea4a62b` | 07:47:51 | 12 分 6 秒 | GPU2 | radix / naive / radix-ns / pressure | 341 | 首次四档位基线（第 6.2 至 6.3 节的主数据；第 6.7 节把它作为三次重复的第一次样本） |
| `...T083046Z-566e8aaa` | `f5efbc3` | 08:30:46 | — | GPU2 | radix / naive | 0 | 目标卡被其他用户进程占用 1474 MiB，`preflight` 连续 6 次检查未通过，自动中止，未产生请求 |
| `...T083806Z-dd151df8` | `f5efbc3` | 08:39:22 | 13 分 5 秒 | GPU3 | radix / naive | 210 | 第一次重复基线（含输出文本哈希） |
| `...T085246Z-06c0cef8` | `f5efbc3` | 08:53:37 | 11 分 59 秒 | GPU3 | radix / naive | 210 | 第二次重复基线（含输出文本哈希） |
| `...T092947Z-b5a442e0` | `b8fec76` | 09:30:41 | 7 分 10 秒 | GPU3 | reuse-radix / reuse-naive | 52 | S3-reuse 复用正确性（第一次） |
| `...T094020Z-e8c9dfbc` | `b8fec76` | 09:40:53 | 1 分 45 秒 | GPU3 | reuse-radix / reuse-naive | 52 | S3-reuse 复用正确性（第二次） |

三次基线运行（`e8219d74`、`dd151df8`、`06c0cef8`）的退出码均为 0，`run.json` 的 `status` 都是 `done`、`failures` 为空，`cleanup.released` 全部为真，没有失败请求。`ea4a62b` 与 `f5efbc3` 之间除文档外只有三处代码改动：`scripts/v02_bench.py` 增加了 `text_sha256` 字段、`scripts/v02_analyze.py` 改了一行措辞、`scripts/v02.py` 增加了 `reuse-radix`/`reuse-naive` 两个档位与 `REUSE_SCENARIOS`；引擎侧插桩、场景参数与计时路径完全一致，因此三次基线可以直接横向比较。两次复用档运行只用 `REUSE_SCENARIOS` 一个场景，其余配置与前三个档位相同。

上表的"client 总行数（含预热）"按 `client.jsonl` 全部记录数统计，每个场景含 2 个预热请求（`warmup=1`、`index` 为负），它们计入 `bench.json` 的 `requests`；其中 `e8219d74` 的 341 行由 303 个正式请求与 38 个预热请求组成，正式请求按 `warmup` 标记之外的记录数统计。整改前的分析脚本把预热也纳入了命中率与引擎侧逐请求统计，导致命中率被稀释、引擎 token 数虚高；修正后的口径见 6.5 节。

### 6.2 客户端指标

下表是各档位每个场景的 TTFT 与 TPOT 的 p50/p95（毫秒）、正式请求的输出吞吐（token/s）、请求速率（req/s）以及引擎侧统计的 token 级前缀命中率。S4 场景还包含 `arrival`（周期性到达的短请求，20 个）与 `background`（4 个长输出请求）两类流，单独列在表下。

命中率与引擎侧逐请求指标已按整改后的口径重算（只统计正式请求，预热请求仅参与 uid 配对），因此 S1 的命中率从早期记录的 0.7214 修正为 0.7718。**输出吞吐一列仍是旧口径**：旧结果目录的 `bench.json` 没有记录预热结束时刻，无法准确恢复正式测量窗口，分母含预热耗时，因此这些数值系统性偏低；重新计算需要补跑对应场景，本轮未做。表中的 TTFT/TPOT 是逐请求统计，不受该问题影响。

| 档位 | 场景 | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | 输出 tok/s（旧口径） | req/s | 命中率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| radix | S1-multiturn | 52.8 | 60.3 | 6.82 | 6.96 | 95.9 | 1.52 | 0.7718 |
| radix | S2-c1 | 47.3 | 57.6 | 6.97 | 7.17 | 120.3 | 1.91 | 0.0051 |
| radix | S2-c2 | 53.8 | 76.2 | 8.71 | 9.53 | 186.0 | 2.95 | 0.0052 |
| radix | S2-c4 | 44.5 | 68.3 | 8.42 | 9.18 | 347.5 | 5.51 | 0.0052 |
| radix | S2-c8 | 47.3 | 57.0 | 9.30 | 10.56 | 565.3 | 8.97 | 0.0052 |
| radix | S4-arrivals | 36.4 | 72.7 | 8.24 | 9.71 | 450.3 | 4.61 | 0.0066 |
| naive | S1-multiturn | 75.5 | 81.8 | 9.98 | 10.83 | 69.8 | 1.11 | 0 |
| naive | S2-c1 | 47.9 | 62.6 | 6.60 | 9.27 | 118.8 | 1.89 | 0 |
| naive | S2-c2 | 51.4 | 64.5 | 7.09 | 8.47 | 217.5 | 3.45 | 0 |
| naive | S2-c4 | 56.1 | 66.7 | 9.00 | 11.08 | 312.8 | 4.97 | 0 |
| naive | S2-c8 | 47.7 | 66.9 | 10.51 | 11.07 | 497.5 | 7.90 | 0 |
| naive | S4-arrivals | 38.9 | 58.0 | 7.47 | 11.66 | 447.1 | 4.58 | 0 |
| radix-ns | S1-multiturn | 48.2 | 53.5 | 7.47 | 7.58 | 74.5 | 1.16 | 0.7716 |
| radix-ns | S2-c1 | 54.7 | 83.3 | 10.61 | 18.06 | 75.9 | 1.19 | 0.0051 |
| radix-ns | S2-c2 | 144.9 | 182.2 | 21.86 | 34.89 | 65.8 | 1.03 | 0.0052 |
| radix-ns | S2-c4 | 113.7 | 144.9 | 15.57 | 20.66 | 151.2 | 2.36 | 0.0052 |
| radix-ns | S2-c8 | 92.8 | 123.0 | 11.98 | 13.13 | 241.1 | 3.77 | 0.0052 |
| radix-ns | S4-arrivals | 45.2 | 67.0 | 10.91 | 15.09 | 378.8 | 3.84 | 0.0069 |
| pressure | S3-reuse | 233.2 | 324.2 | 17.37 | 26.39 | 36.3 | 0.58 | 0.0029 |

S4 的流拆分（radix）：arrival 20 个请求 TTFT 39.0/74.3、TPOT 7.82/10.0；background 4 个请求 TTFT 29.9/32.7、TPOT 8.79/8.80。naive 的对应值为 arrival 38.9/58.0、7.47/11.66，background 与 arrival 接近；radix-ns 为 arrival 45.2/67.0、10.91/15.09。

### 6.3 引擎侧指标

| 档位 | 窗口 s | idle 占比 | prefill 批 | decode 批 | decode batch 均值/p50/p95 | decode gap p50/p95 ms | 被 prefill 插入的间隔占比 | decode forward p50/p95 ms | sync p50 ms | 调度开销 p50 ms | 淘汰次数（p50 ms） | 显存 p95 MiB | 利用率均值 |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- | ---: | ---: | --- | ---: | ---: |
| radix | 59.3 | 0.591 | 98 | 2830 | 2.39 / 1 / 5 | 7.29 / 10.89 | 0.0237 | 6.52 / 8.29 | 0.160 | 0.402 | 81（0.13） | 3720 | 9.99% |
| naive | 63.7 | 0.609 | 96 | 2854 | 2.39 / 1 / 5 | 7.35 / 12.03 | 0.0235 | 6.48 / 8.63 | 0.185 | 0.402 | 0 | 3760 | 8.6% |
| radix-ns | 320.3 | 0.867 | 93 | 2800 | — | 11.14 / 33.04 | — | 9.78 / 24.18 | 0.399 | 0.402 | — | 3720 | 2.8% |
| pressure | 41.4 | 0.125 | 26 | 1526 | 1.00 / 1 / 1 | 15.71 / 48.0 | — | 13.73 / 36.33 | — | — | 23（1.50） | 2112 | 3.8% |

这里的窗口指"首个 arrive 到最后一个 token"的时长；`idle` 只在调度器阻塞等待消息时记录，`radix-ns` 的 0.867 主要反映关闭 overlap 后每步都要等 tokenizer 往返，而不是模型空闲。`radix` 的显存 p50 为 3680 MiB、`naive` 为 3760 MiB、`pressure` 为 2060 MiB；KV 池 16384 页 × 112 KiB = 1792 MiB，权重约 1.19 GiB，剩余是激活与运行时开销，与显存实测一致。KV 每 token 114,688 字节与配置计算（2 × 28 层 × 8 个 KV 头 × 128 head_dim × 2 字节）吻合，说明容量估算和探针读数能够互相验证。

### 6.4 瓶颈分析与假设检验

从量级上看，原版引擎在 0.6B 模型上单流 TTFT 为 30 至 75 ms、TPOT 为 6.6 至 10.5 ms，并发 8 时输出吞吐约 565 token/s（吞吐为旧口径，分母含预热）。这个结果首先说明工具链本身是稳定的：同一场景在各档位里的 TTFT 都落在几十毫秒量级，没有出现秒级抖动（除预热请求），说明客户端计时边界与 prefill 的实际耗时是一致的。

最值得追查的线索是每步开销：`decode` 的 forward p50 约 6.5 ms，而 decode batch 的中位数是 1、均值 2.4，GPU 利用率均值为 10%、p50 为 0。Qwen3-0.6B 的 bf16 权重约 1.19 GiB，单步解码在 4090 上按 1008 GB/s 带宽读一遍权重的理论下界约 1.2 ms（batch 较大时增加的是注意力 KV 的读取，量级仍远小于 6 ms）；实测 forward 约为下界的 5 倍，且把并发从 1 提到 8 时 forward p95 只从 7.2 ms 升到 8.3 ms 左右。**这只说明"GPU 计算本身不足以解释每步 6.5 ms"，并不足以证明剩余部分是 CPU 发射与 Python 开销**：本轮没有开 CUDA Graph 对照、没有 kernel 级 Profiler，`forward` 事件包住的是提交前的 Python 工作加 kernel 入队，`sync` 包住的是等待完成，二者之和无法进一步拆分到"发射"与"执行"。因此"每步 CPU 发射与 Python 调度开销主导"在本轮只能作为**待验证假设**，验证方式是下一步计划里的"原版 + `--cuda-graph-max-bs 8`"对照；它与上游 issue #143（每步 Python 开销）指向同一方向，但上游的描述不能替代本机证据。

overlap 调度起的作用可以由 `radix-ns` 对照解释：同样开启 radix 前缀缓存，仅关闭 overlap，S2-c2 的 TPOT 从 8.71 ms 升到 21.86 ms、端到端墙钟从约 59 s 升到 320 s，idle 占比从 0.591 升到 0.867。这说明 overlap 并不是"提升吞吐的锦上添花"，而是在掩盖每步都要等待消息往返的 CPU 与前端延迟；一旦关掉，单步延迟里就包含了完整的 tokenizer/detokenizer 往返。这个对照也提醒后续优化：如果直接减少 Python 开销，overlap 档位上的收益可能被前端往返部分稀释，需要同时看端到端而不是只看 forward 耗时。

前缀缓存的收益在 S1 上清楚可见：整改后的 token 级命中率是 77.2%（早期按含预热的口径记为 72.1%），radix 相对 naive 的 TTFT 为 0.70 倍、TPOT 为 0.68 倍，输出吞吐从 69.8 升到 95.9 token/s（该吞吐是旧口径，只用于同 run 内同口径对比）。S2 各场景没有共享前缀（命中率约 0.5%），radix 与 naive 的差异在 16 个请求的样本上并不稳定（有的场景 radix 快、有的慢约 10% 到 20%），这更可能是单次运行的噪声而不是缓存收益，因此不能拿 S2 的差值下结论。

本轮设计的可证伪假设——"持续 prefill 到达会把 decode 饿死"——没有被证实。S4 里 20 个 1024 token 的短请求按 250 ms 间隔到达，同时 4 个长输出请求在解码，但探针显示只有 2.4% 的 decode 间隔被 prefill 批插入；arrival 流的 TPOT p95 为 10.0 ms、background 为 8.8 ms，差距很小。可以观察到 arrival 请求的 TTFT 尾延迟更高（p95 74.3 ms 对 background 的 32.7 ms），说明 prefill 确实在后面排队，但在这个到达密度下 prefill 批很短（均值 1.1 个请求、最多 3 个），不足以长时间挤占 decode。要检验这个假设，需要更密集的到达（例如 50 至 100 ms 间隔）或更大的 prefill 预算，本轮不下结论，也不把"未复现"当作"不存在"。

缓存压力档位测到的是极端淘汰，而不是真实复用收益：`pressure` 的页池只有 2048 页、页大小 1 token，总容量 2048 个 token，而 S3 场景要在 8 个 1024 token 的上下文上重复，需求是容量的四倍，于是命中率只有 0.3%、发生了 23 次淘汰，TTFT 被推到 233 ms。它的显存也相应只有约 2.1 GiB。这个档位的价值是暴露淘汰与重算的代价量级（淘汰本身 p50 1.5 ms，但重算 prefill 把 TTFT 抬高），不能代表正常容量下的缓存行为；后续若要做缓存压力实验，应把页池调到"接近但不超过"工作集大小（例如 4096 至 8192 页），并重复多次。

此外还有两处待核实的异常。第一，`pressure` 档位的 prefill forward p99 为 2.64 s、最大 3.48 s；该场景总共只有 26 次 prefill，按排序第二个值就是预热请求，因此这两个数很可能来自首次 kernel 编译，而不是稳态。第二，`radix-ns` 的 gap p95 达到 33 ms，是 radix 的 3 倍；它是否完全由关闭 overlap 后的消息往返解释，还是另有每步同步点的叠加，需要更细粒度的 Profiling（ncu/nsys）确认。

### 6.5 已知测量残差与口径边界

客户端计到的 token 数与标称 `max_tokens` 之间存在恒定为 1 的残差，方向是客户端少记 1 个，不是引擎少生成。这里要更正本文档早期版本的两处笔误：开启 overlap 的 radix、naive、pressure 三个档位，每个正式请求的 `steps_delta`（客户端内容 chunk 数减 `max_tokens`）恒为 **-1**（早期写成 +1）；关闭 overlap 的 radix-ns 档 93 个正式请求恒为 0（早期写成 135 个，那是包含 12 个预热请求的 arrive 计数，不是正式请求数）。因此在 `max_tokens=64` 的场景里 radix 与 naive 每请求 `ntokens=63`、`sse_events=64`、`finish_chunks=1`，而 radix-ns 为 `ntokens=64`、`sse_events=65`。三次基线运行的完整分布是：`e8219d74` 的 naive -1×93、radix -1×93、pressure -1×24、radix-ns 0×93；`dd151df8` 的 radix -1×93、naive 为 -1×92 加 0×1；`06c0cef8` 的 radix -1×93、naive 为 -1×89 加 0×4；两次复用档运行各 48 个正式请求全部为 -1。

成因可以从源码读出来，不需要猜测：`minisgl/server/api_server.py:160-188` 的 `stream_chat_completions` 先 `async for ack in self.wait_for_ack(uid)` 逐条下发带 `content` 的 chunk，遇到 `if ack.finished: break` 才跳出循环，之后单独补发一条只有 `finish_reason: "stop"`、`delta` 为空的收尾 chunk。客户端按"收到 `finish_reason` 非空的那条就跳过"的口径统计，于是问题变成最后一个真实 token 挂在哪条 ack 上。探针日志显示 overlap 路径下每个非预热请求有两个 `finished=1` 的 token 事件（末尾两个不同的 token id，例如 `5257` 与 `5043` 相继出现），说明 `llm.py:74` 在 EOS 之后仍多走一步、最后一个真实 token 与 finished 标记被并进同一条 ack，客户端连同 finished 一起跳过，于是少记 1 个；非 overlap 路径的 ack 顺序不同，最后一个 token 单独成 chunk，`steps_delta` 才是 0。这条残差同时解释了 `sse_events` 恒比 `ntokens` 多 1（多出的就是收尾 chunk），以及为什么 `finish_chunks` 恒为 1。

残差还有统计上可见的例外，共 5 例，都不改变上述结论：dd151df8 的 naive 档 S4-arrivals 有 1 个请求（序号 19）`steps_delta=0`（`ntokens=16`、`sse_events=17`），06c0cef8 的同一场景有 4 个（序号 2、11、15、18，同样是 16 与 17）。这 5 例都出现在 S4 的 16 token 短请求上，属于收尾 ack 与最后一个内容 chunk 恰好拆开的时序偶发，方向仍是客户端计数偏少，不是引擎行为异常。由于残差恒定且不影响 TTFT（首个内容 chunk 的时刻）与 TPOT（首末内容 chunk 的时间差除以步数减一），本轮的客户端指标可以直接使用；但在与其他实现或上游 `benchmark/client.py` 的结果对比时，必须先把 token 口径对齐，否则会凭空产生约 1.5% 的输出吞吐差。这一点已写入 `docs/design/v02-harness.md` 第 4 节。

另外，引擎侧统计包含预热请求，其 p99/最大值混入了首次 kernel 编译的秒级尖峰；`decode_gap` 的 p99/最大值被场景之间的空闲污染（例如 radix 的最大间隔 7 秒出头）；每个场景的执行体是独立子进程、要加载约 8 秒的 tokenizer，因此 profile 级窗口包含这部分启动时间，idle 占比不等于"模型在空闲"；GPU 利用率由 `nvidia-smi` 每 250 ms 采样，10% 的均值只适合做量级判断，细粒度归因需要 ncu/nsys。所有阈值和窗口定义在 `scripts/v02_analyze.py` 顶部常量与 harness 文档里都有说明。

这里再记录一次**口径修正**，因为它改变了本文若干数字。整改前的 `scripts/v02_analyze.py` 在 `request_metrics()` 里遍历全部 `client.jsonl` 记录（包括 `warmup=1` 的两条预热请求）去和引擎 uid 配对，于是预热请求的 `input_len` 进入命中率分母、预热产生的引擎 token 进入 `engine_tokens`、预热的长排队与首次编译也被算进排队等待分位数；与此同时 `client_summary()` 的分子已经排除了预热，但吞吐分母用的是含预热耗时的整段 `bench.json.wall_s`，两侧口径不一致。修正后的行为是：预热请求仍参与 uid 配对（它们确实占用了引擎侧 uid，跳过会错位），但不进入任何统计；`bench.json` 新增 `measure_wall_s`（预热结束到最后一个请求完成）与 `warmup_s`，吞吐用它做分母，`summary.json` 里用 `throughput_basis` 标明分母口径。

已有五次运行的数据已按新逻辑重算。这里要区分两份产物：`results/returned/<运行>/` 下的 `summary.json`/`summary.md` 是**远端回传的原始聚合产物**，受该目录 `SHA256SUMS` 覆盖，**保持原样未改动**；重算结果写入仓库内的**快照目录** `results/v02-baseline-20261214T074723Z-e8219d74/` 与 `results/v02-repeat-20261214/<后缀>/`，它们在 `hashes.txt` 里记录自己的校验和。重算可复现：`uv run python scripts/v02_recompute.py --out <目录> --report` 默认只预览与对照，加 `--write` 才落盘。重算带来的变化是：命中率 S1 由 0.7214 修正为 0.7718、`reuse-radix` 由 0.6532 修正为 0.6670、S2 各档由 0.0053 修正为 0.0052；`engine_tokens` 一律减少 16（两个预热各 7 个 token，其中 2 个是 finished 事件）；排队等待 p50 的最大变化是 `dd151df8` 的 naive S2-c2，从 8.643 ms 降到 6.348 ms。**吞吐无法从旧数据准确恢复**，因为旧 `bench.json` 没有记录预热结束时刻，只能从各请求 e2e 近似推断，因此保留旧口径数值并在所有表格里标注，重新计算需要补跑对应场景（等 GPU 授权后只补基线场景，不重做全部实验）。

顺带记录一个整改前就存在、本次核实时发现的完整性问题：首轮快照 `results/v02-baseline-20261214T074723Z-e8219d74/` 的 `summary.json`/`summary.md` 与 `results/returned/v02-server-20261214T074723Z-e8219d74/SHA256SUMS` 记录的哈希不一致，原因是该快照在提交 `1feda56` 时就已是用后来版本的分析器重新生成的（`analyze()` 每次会写入当前时间戳，因此内容等价但字节不同）。其余四次运行的回传产物本次已核对，`SHA256SUMS` 中除自引用项外全部匹配。这条应作为后续"回传目录即证据、不要覆盖"的提醒。

### 6.6 候选问题排序（结合本轮实测）

到此，V0.2 要求的"候选问题排序"可以基于实测证据更新。排在第一的是**每步 CPU 发射与 Python 调度开销**，但它的状态是"最有希望、尚待验证"：本轮为它提供的是三条间接证据——量级对比（forward p50 约 6.5 ms，对 1.2 ms 的权重量带宽下界）、机制观察（batch 中位数 1、GPU 利用率约 10%）、以及 overlap 消融（关闭后 S2-c2 的 TPOT 从 8.71 ms 升到 21.86 ms）。这三条说明"GPU 计算不足以解释每步耗时"，但都**没有把剩余耗时拆到 kernel 发射与 Python 循环上**，因为本轮既没有开 CUDA Graph 对照，也没有 kernel 级 Profiler。因此它作为下一轮的主要**假设**是合理的，作为已确认的结论则不成立；判别方法是先做 `--cuda-graph-max-bs 8` 对照，看每步耗时能降多少。它方向上与上游 #143 一致，但上游的描述不能替代本机证据。

第二位留给**正确性隐患的排查**，而不是性能优化：上游 `cache.py:70-74` 在 dedup 时释放了活请求仍在读的页、`scheduler.py:190-195` 在 abort 时立即释放页、`llm.py:74` 在 EOS 后还会多生成一个 token（本轮 overlap 残差正是它的表现），这些问题一旦在共享前缀或并发 ablate 场景里触发就是输出错误，比性能收益优先。它需要专门的正确性用例（前缀共享、引用计数、淘汰重算、abort 后再访问），与性能基线并行推进。

第三位是**缓存压力下的淘汰与重算成本**：本轮 `pressure` 档已经暴露出淘汰频繁时 TTFT 被重算拖到 233 ms，但页池设置过于极端；CPU 微基准（[CPU 微基准](v02-cpu.md)）进一步给出了淘汰的规模趋势——真实 `RadixPrefixCache` 的单次淘汰 p50 在 1.6 万 token 规模约 0.04 ms，随树规模增长到 25.6 万 token 时升到 0.84 ms（5% 比例）和 2.23 ms（25% 比例），而本轮 radix 档真实发生的 81 次淘汰 p50 为 0.133 ms，两者同量级。下一轮应使用接近工作集的页池并重复测量，才能判断淘汰策略（全局堆 LRU、按叶子淘汰、每次 O(树大小) 的叶子收集）是否需要优化。

第四位是**decode 饥饿与 prefill 队头阻塞**（上游 #195/#197 与 `prefill.py:126-151` 的严格 FIFO）：本轮负载密度没有复现饥饿，所以这一项应排在有更重、更长的负载之后再验证，而不是现在投入实现。这里要更正一个先前写错的判断：本轮其实**已经触发了 chunked prefill**，只是触发原因不是"单个 prompt 超过 2048 token 预算"，而是同一个 batch 内多个请求竞争同一个 token 预算。`PrefillAdder` 的 `token_budget` 在循环里被逐个请求扣减（`self.token_budget -= chunk_size`），一旦剩余额度小于某个请求的剩余长度，该请求就被切成 `ChunkedReq` 只调度前缀部分（`chunk_size = min(self.token_budget, remain_len)`，`is_chunked = chunk_size < remain_len`），剩余部分重新插回队首（`self.pending_list = chunked_list + self.pending_list[len(reqs):]`）。探针日志里能直接看到实例，例如首次基线 radix 档 uid 47 的 `input_len=1036` 先以 `[47, 1018, 5, 1023]` 调度、再以 `[47, 13, 1023, 1036]` 续完，同一步里还有 `[46, 1030, 6, 1036]`。五次运行中 S1-multiturn 场景每次都出现了分两段的情况（radix 5 至 6 次、naive 6 至 10 次、radix-ns 10 次），单段最大 extend 长度是 1964（naive）与 1034（radix），全部远低于 2048 的预算，说明分片完全来自同批竞争而非单请求超长。这意味着"prefill 队头阻塞"与"chunking 引入的额外调度步骤"在这一档位就已经是可观测现象，V0.3 若选调度方向应把它们一起纳入实验设计。

### 6.7 三次重复运行与波动

`PROJECT_SPEC.md` 第 5.4 节要求"能做多次重复时至少三次"并记录波动。`radix` 与 `naive` 两个基础档位在 GPU3 上各跑了两轮（`dd151df8`、`06c0cef8`），加上 GPU2 上的首轮 `e8219d74`，同一负载、同一模型、同一套计时口径共三份独立样本。下表给出引擎侧 profile 级指标的三次原始值、中位数与最大/最小倍数。

| 档位 | 指标 | run1 | run2 | run3 | 中位数 | 最大/最小 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| radix | 窗口 s | 59.302 | 234.429 | 218.171 | 218.171 | 3.95× |
| radix | idle 占比 | 0.5913 | 0.8894 | 0.8714 | 0.8714 | 1.50× |
| radix | prefill 批 | 98 | 103 | 99 | 99 | 1.05× |
| radix | decode 批 | 2830 | 2885 | 2834 | 2834 | 1.02× |
| radix | decode gap p50 / p95 ms | 7.29 / 10.89 | 7.38 / 13.01 | 7.80 / 17.84 | 7.38 / 13.01 | 1.07× / 1.64× |
| radix | decode forward p50 / p95 ms | 6.52 / 8.29 | 6.58 / 9.19 | 6.78 / 10.92 | 6.58 / 9.19 | 1.04× / 1.32× |
| radix | 被 prefill 打断的 gap 占比 | 0.0237 | 0.0291 | 0.0247 | 0.0247 | 1.23× |
| radix | 调度开销 p50 ms | 0.402 | 0.412 | 0.523 | 0.412 | 1.30× |
| radix | 淘汰次数 | 81 | 84 | 82 | 82 | 1.04× |
| radix | 显存 p50 MiB | 3680 | 3680 | 3680 | 3680 | 1.00× |
| radix | 利用率均值 % | 9.99 | 2.89 | 2.96 | 2.96 | 3.45× |
| naive | 窗口 s | 63.656 | 386.860 | 292.647 | 292.647 | 6.08× |
| naive | idle 占比 | 0.6089 | 0.9216 | 0.8352 | 0.8352 | 1.51× |
| naive | prefill 批 | 96 | 96 | 92 | 96 | 1.04× |
| naive | decode 批 | 2854 | 2851 | 2800 | 2851 | 1.02× |
| naive | decode gap p50 / p95 ms | 7.34 / 12.03 | 7.57 / 22.47 | 12.56 / 37.37 | 7.57 / 22.47 | 1.71× / 3.11× |
| naive | decode forward p50 / p95 ms | 6.48 / 8.63 | 6.71 / 12.74 | 11.01 / 25.63 | 6.71 / 12.74 | 1.70× / 2.97× |
| naive | 被 prefill 打断的 gap 占比 | 0.0235 | 0.0249 | 0.0236 | 0.0236 | 1.06× |
| naive | 调度开销 p50 ms | 0.468 | 0.414 | 0.665 | 0.468 | 1.61× |
| naive | 淘汰次数 | 0 | 0 | 0 | 0 | — |
| naive | 显存 p50 MiB | 3760 | 3760 | 3760 | 3760 | 1.00× |
| naive | 利用率均值 % | 8.62 | 1.85 | 2.74 | 2.74 | 4.66× |

客户端指标波动更大，下表给出两个档位六个场景的 TTFT/TPOT p50 与 p95 中位数，以及每次运行的 radix/naive 比值中位数（原始三次值见 `results/v02-repeat-20261214/` 快照里的 `summary.json`）。

| 场景 | radix TTFT p50（区间倍数） | naive TTFT p50（区间倍数） | radix/naive TTFT p50 | radix/naive TTFT p95 | radix/naive TPOT p50 | radix/naive TPOT p95 | radix/naive 输出吞吐（旧口径） |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| S1-multiturn | 62.97（1.73×） | 108.90（1.98×） | 0.578 | 0.640 | 0.686 | 0.376 | 1.812 |
| S2-c1 | 55.95（1.20×） | 105.63（3.58×） | 0.530 | 0.595 | 0.988 | 0.774 | 1.362 |
| S2-c2 | 72.15（1.40×） | 110.15（4.12×） | 0.655 | 0.626 | 1.085 | 1.183 | 1.411 |
| S2-c4 | 49.79（1.46×） | 92.99（3.44×） | 0.535 | 0.524 | 0.935 | 0.976 | 1.308 |
| S2-c8 | 47.29（1.14×） | 135.88（5.91×） | 0.348 | 0.448 | 0.536 | 0.528 | 2.198 |
| S4-arrivals | 41.16（1.56×） | 58.37（3.52×） | 0.705 | 0.747 | 1.050 | 0.711 | 1.031 |

从表里能读出三个层次的现象。第一，profile 级窗口时长完全不可用作绝对性能指标：`radix` 从 59 s 涨到 218 s、`naive` 从 64 s 涨到 293 s，同时 `idle` 占比从约 0.6 涨到约 0.87，说明墙钟里被放大的部分是调度器阻塞等待而不是模型计算。这与每个场景都以独立子进程执行、需要重新加载 tokenizer 有关，也与实验机是 128 核共享机、三次运行期间 load average 稳定在 20 以上（其他用户同时跑 CPU 任务）有关。第二，真正反映 GPU 侧稳态的每步指标相当稳定：`radix` 的 decode gap p50 在 7.29 至 7.80 ms 之间（1.07×）、decode forward p50 在 6.52 至 6.78 ms 之间（1.04×），`naive` 稍差但同量级；淘汰次数 81 至 84（1.04×）、显存 p50 三次逐位相同，说明批组成与缓存容量这类结构性量是可复现的。第三，客户端 p50 的离散度在档位之间差异明显：`radix` 的 TTFT p50 区间倍数是 1.14 至 1.73，`naive` 是 1.98 至 5.91。这个差异的**候选解释**是 `naive` 每个请求都要整段 prefill，探针记录到的单段最大 extend 长度在 `naive` 下是 1964 token、在 `radix` 下是 1034 token，前者对共享 CPU 上的 kernel 发射与同步更敏感；但本轮没有做能分离这一因素与外部负载的对照实验，因此它只是假设，不是结论。命中率是唯一三次完全一致的量（整改后 `radix` 的 S1 为 0.7718、S2 各档为 0.0051 至 0.0052、S4 为 0.0066，`naive` 全为 0），因为它只取决于 prompt 内容与缓存状态，不取决于时序。

由此得出的使用边界是：跨运行比较只能用中位数与比值方向，不能引用任何单次绝对值来论证收益；`radix/naive` 的比值本身也在漂移（TTFT p50 在 S2-c8 上三次分别是 0.992、0.380、0.160），所以本轮的收益判断只用"三次中位数比值"这一个口径，并在正文里同时保留每次运行的比值。`radix` 在 TTFT 上有稳定优势（六个场景的中位数比值全部小于 1），在 TPOT 上并非全面领先：S2-c2 与 S4 的中位数比值分别是 1.085 和 1.050，即 radix 反而更慢约 5% 至 9%，这与"前缀命中只省 prefill、不省 decode 步"的预期一致。注意这一列的吞吐比值是用**旧口径**吞吐算出来的（分母含预热），由于两个档位的预热量相同（各 2 个请求、各 7 个 token），比值方向受该问题影响较小，但绝对值不可引用。

### 6.8 跨档位输出差异与复用档正确性

正确性要分两层回答：第一层是"前缀缓存是否破坏了语义"，第二层是"同一条路径上的输出是否可复现"。前者不能直接用文本哈希跨档位比对来判定，后者才是缓存实现自身的可测属性。

先说第一层的现象。以 `radix` 为基线逐请求比对客户端收到的全文哈希（`scripts/v02_correctness.py`），`naive` 的相对一致率在三次运行里分别是：`dd151df8` 的 S1 0.667、S2-c1 0.438、S2-c2 0.438、S2-c4 0.250、S2-c8 0.375、S4 0.750；`06c0cef8` 的 S1 0.667、S2-c1 0.438、S2-c2 0.438、S2-c4 0.438、S2-c8 0.438、S4 0.625。token 数一致率是 1.0（只有 S4 一例为 23/24，对应该请求的 `steps_delta=0` 残差），没有任何截断、乱码或空输出。把这些差异当成"缓存算错了"是错的，理由有三条相互独立的证据。

第一条证据是"同档位跨运行也不完全确定"。同一份代码、同一档位、同一 key，在 `dd151df8` 与 `06c0cef8` 两次运行之间逐位比较引擎 token 序列：`radix` 相同 65/69、`naive` 相同 64/69；按客户端全文哈希比较则是 `radix` 85/93、`naive` 83/93（约 0.89 至 0.91）。也就是说，即使完全不涉及跨档位对比，引擎在并发 batching 下本来就不是逐位确定的，数值噪声基线约为 10%。而同一运行内 `radix` 与 `naive` 的一致率只有 0.375 至 0.495，显著低于噪声基线，说明两档走的确实是不同的数值路径，而不是随机抖动。

第二条证据是"差异与否和是否真的复用了前缀无关"。逐位比较三次运行的引擎 token 序列，`radix` 与 `naive` 的逐位相同率分别是 0.516（`e8219d74`）、0.495（`dd151df8`）、0.538（`06c0cef8`），首个分歧位置的分布是最小 6、中位 22 至 25、最大 52 至 61，全部落在 prompt 之后的生成段；所有请求的第一个生成 token 在全部比较里都相同。另一方面，基础场景里 `radix` 的前缀命中短得几乎可以忽略：105 次 `match` 事件中只有 1 次为 0，其余都是 3、5、6、7 个 token（各 16、36、36、10 次），另有 263、1095、1328 三个长命中各 1 至 2 次——这正是 S2 各场景命中率只有 0.5% 的来源，共享的只是 chat template 开头那几个 token。命中 3 个 token 的请求同样会分歧，这一事实本身就排除了"复用越多越容易出错"的假设。

第三条证据是机制层面的解释，但要注意它目前是**待验证假设**。`third_party/mini-sglang/python/minisgl/attention/fi.py:203-208` 的 `prepare_metadata` 按 batch 的整体形状三选一：`if max_seqlen_q == 1` 走 decode 分支，`elif all(l == 0 for l in cached_lens)` 走整段 prefill 分支（`cu_seqlens_q_cpu = cu_seqlens_k_cpu`），否则走 extend prefill 分支（`cu_seqlens_q_cpu = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)`）。只要 batch 里有一个请求的 `cached_len > 0`，整个 batch 就从"整段 prefill"切到"extend prefill"，`seqlens_q` 也随 `extend_len` 变化。`radix` 档因为有模板命中，prefill 批大多走 extend 路径；`naive` 档的 `cached_len` 恒为 0（除了同请求被切块的续算），永远走整段路径。这段代码确实证明"两条路径的 batch 形状不同"，但它只说明差异**可能**来自 FlashInfer fa2 在两种 `q` 长度下的 kernel 选择与 bf16 归约顺序不同，并没有直接测量 logits 或 kernel 选择。本轮没有采集 logits、没有做逐层数值对照、也没有关掉缓存前缀做单变量复现，因此"bf16 数值路径导致贪心翻转"应作为待验证的机制假设；需要它的原因只是解释既有观测，而不是把它当作已验证事实。它与 `PROJECT_SPEC.md` 第 5.5 节"不要求所有不同 GPU Kernel 的浮点输出逐位一致"的表述不冲突，但"符合规范"不等于"机制已证实"。

再说第二层，用 `S3-reuse` 档做的受控实验是决定性的。该场景让 8 个 1024 token 的上下文各连续发 3 次，页池是 16384 页（足够让整段前缀留在缓存），`reuse-radix` 与 `reuse-naive` 只有 `cache_type` 不同。探针数据表明复用确实发生且路径清晰：`reuse-radix` 的 26 次 `match` 里 16 次 `matched=1031`、9 次 `matched=3`、1 次 0；同一 key 第 1 次的 prefill 是 `(extend=1029, cached=3, device=1032)`，第 2、3 次是 `(extend=1, cached=1031, device=1032)`，即命中整段前缀后只推进 1 个 token；`reuse-naive` 的 26 次 `match` 全部为 0，prefill 三次都是 `(extend=1032, cached=0, device=1032)`。两次独立运行（`b5a442e0` 与 `e8c9dfbc`，正序与反序各一次）给出**逐位相同**的结果，说明整条路径上没有随机性。

在这个受控场景里，`reuse-naive` 的 8 个重复 prompt 三次输出全部相同（`inconsistent_prompts=0`），因为它们每次都走同一条整段 prefill 路径；`reuse-radix` 则出现 4 个 prompt 的第 1 次与第 2、3 次不同（`inconsistent_prompts=4`），而第 2 次与第 3 次彼此完全一致（token 序列逐位相同 8/8）。四个分叉 key 的首个分歧位置分别是 32、43、40、60，全部远晚于首 token，文本差异都是英文散文里的近义改写或一个逗号（例如 "resume is supposed to be in Chinese, but the user might have translated it" 对 "resume should cover key areas like skills, experience, and achievements"，"upsilon latency cycle" 对 "sigma latency cycle"，"pi process, resume" 对 "pi process resume"），没有一处是语义崩坏或重复输出。因此缓存语义是保住的：命中路径自身可复现、跨运行可复现、首 token 与热路径一致，差异只存在于"冷启动整段 prefill"与"命中后 extend prefill"两种计算形状之间。

同时要明确记录本轮没有验证、也不打算作为验收条件的强断言：没有证明"同一 prompt 在 radix 命中与 naive 重算下逐 token 完全等价"，而且在上面的机制下这个断言本就不成立；正确的判据是"路径内确定性 + 语义等价（人工核对改写）+ 数值容差"，这也正是 `PROJECT_SPEC.md` 第 5.5 节允许的口径。

最后记录一个负收益结果，避免把前缀缓存说成无条件有利。在 `S3-reuse` 这样"8 个 prompt 依次发、每个重复 3 次"的串行负载下，`reuse-radix` 比 `reuse-naive` 更慢：`e8c9dfbc` 里 radix 的 TTFT p50 是 67.0 ms、TPOT p50 是 8.91 ms、输出吞吐 83.0 token/s，naive 分别是 58.6 ms、7.12 ms、108.3 token/s；`b5a442e0` 里两者分别是 288.7/13.46/36.4 与 75.7/7.79/79.3（这一次受外部争用影响更大，绝对值不可比，但方向一致）。原因在于命中之后每次请求仍要走一次 forward：`extend=1` 只省掉了 1031 个 token 的 prefill 计算，却省不掉这一次 kernel 发射、`match` 的 CPU 成本与同步开销，而串行负载里没有 batch 可以摊薄固定成本。这个结果说明前缀缓存的收益取决于"命中省下的计算占单步固定开销的比例"，在 `--page-size 1`、单请求串行、输出只有 64 token 的条件下比值很差；它不否定 S1 多轮场景里 0.70 倍 TTFT 的正收益，但提醒后续评估必须按场景区分，不能用一个档位的结论覆盖全部负载。

| 运行 | 档位 | TTFT p50/p95/p99 ms | TPOT p50/p95/p99 ms | 输出 tok/s（旧口径） | 命中 token 占比 | 服务端窗口 s | idle 占比 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| b5a442e0 | reuse-radix | 288.7 / 365.7 / 413.5 | 13.46 / 22.88 / 46.13 | 36.4（旧口径） | 0.6670 | 41.50 | 0.1691 |
| b5a442e0 | reuse-naive | 75.7 / 190.8 / 192.6 | 7.79 / 11.21 / 12.05 | 79.3（旧口径） | 0 | 19.08 | 0.1246 |
| e8c9dfbc | reuse-radix | 67.0 / 87.0 / 91.8 | 8.91 / 15.93 / 19.74 | 83.0（旧口径） | 0.6670 | 18.21 | 0.0622 |
| e8c9dfbc | reuse-naive | 58.6 / 69.9 / 75.1 | 7.12 / 7.70 / 7.77 | 108.3（旧口径） | 0 | 13.96 | 0.0686 |

## 7. 局限与后续

第一，虽然 `radix` 与 `naive` 已经各跑了三次（6.7 节），但这三次的离散度大到无法支撑"某一档位快百分之几"这类结论：窗口时长差 4 至 6 倍、客户端 p50 差 1.1 至 5.9 倍，能稳定比较的只有每步指标（decode gap、forward、淘汰次数、显存）与命中率。原因是实验机为 128 核共享节点、三次运行期间 load average 一直在 20 以上，且每个场景都以独立子进程重新加载 tokenizer。要把端到端收益做成可判定的对照，需要先在独占或低争用的时段重跑，并把客户端与引擎侧的子进程启动开销从测量窗口里剔除。`radix-ns` 与 `pressure` 两个档位目前仍只有一次样本，它们的数字只能当作量级参考。

第二，本轮的 eager 模式没有开启 CUDA Graph（`--cuda-graph-max-bs 0`），而 CUDA Graph 恰恰会减少 kernel 发射开销，因此"CPU 开销主导"在开启 Graph 后可能减弱，甚至被推翻。这条目前是待验证假设，不是结论。按顺序应先做"原版 + `--cuda-graph-max-bs 8`"的对照，确认每步耗时中发射开销与 Python 开销各占多少，再决定是否值得改代码；这个对照属于下一轮实验。

第三，本节第 6.8 节给出的"两条 FlashInfer prefill 分支导致 bf16 数值差异、进而翻转贪心取样"同样只是待验证的机制假设。支撑它的是三条间接证据（同档位跨运行也不完全确定、分歧与是否复用前缀无关、`prepare_metadata` 确实按 batch 形状切换分支）和一组受控实验（同 prompt 三次重复时冷启动与命中路径输出不同、命中路径内部逐位可复现），但本轮没有采集 logits、没有做逐层数值对照、也没有用单变量方式隔离缓存前缀。可以确定的是"缓存语义没有被破坏、差异是语义等价的改写"，不能确定的是"差异的物理成因就是 bf16 归约顺序"。若要证实，需要在同一次运行内比较两条路径的首步 logits，或用确定性更高的路径（如 fp32 累加）复现。

第四，输出吞吐一列是旧口径（分母含预热耗时），无法从旧数据准确恢复，因为旧 `bench.json` 没有记录预热结束时刻。这使所有绝对吞吐数值系统性偏低，跨档位吞吐比值的影响较小（两档预热量相同）。重新计算需要补跑基线场景；在此之前，任何引用吞吐绝对值的地方都应以"旧口径"标注。

第五，共享服务器的资源竞争需要继续显式记录：五次运行启动前都通过了空闲检查，运行期间没有出现其他用户的 compute 进程，但这只是 250 ms 采样的观察；后续实验仍要在实验前后保存 GPU 占用、驱动版本与提交号，并记录是否有竞争。本文已按运行把 `gpu.csv` 与 `run.json` 的 `apps_before` 一并回传，竞争情况可以从快照复查，而不是只依赖文字描述。

第六，S4 的到达密度、S2 的并发上限（8）和单次运行的样本量都不足以支撑"调度不公"或"长尾"层面的强结论；本轮没有观察到 decode 饥饿，不等于更高压力下不存在，后续验证需要专门设计更重的负载。

第七，Trace 适配目前只完成"重建 + 校验"，重建出的请求还没有真正打进服务；把 Trace 请求接入 GPU 实验、并跑出与合成负载的对比，是后续工作。内核级 Profiler 方面，实验机有 `/usr/local/bin/nsys` 但没有 `ncu`，本轮的 profiling 证据来自自建探针（引擎侧事件）而不是 Nsight；如果后续需要区分 kernel 发射、CUDA API 与 Python 各占多少，可以再补一轮 `nsys profile` 短时采样，报告留在个人目录、只回传脱敏摘要。

第八，五次运行里有四次是在 GPU3（`GPU-e4bfc7c6-f546-475b-0999-58541c9b1004`）上完成的，首轮在 GPU2 上，两张卡同型号、同驱动（550.144.03）、启动前都通过同一套 `preflight`（单卡空闲显存 ≥ 8 GiB 且无其他 compute 进程），但本文没有做两卡之间的交叉对照，因此不能排除卡间差异对绝对值的贡献；这也是为什么 6.7 节只用比值方向与中位数。另有一次运行（`566e8aaa`，08:30:46Z）在 GPU2 上因其他用户进程占用约 1.47 GB、`preflight` 连续 6 次未放行而自动中止，该次只有 `commit.txt`/`exit.txt`/`run.remote.log` 回传，作为失败记录保留在 `results/returned/` 下，没有计入任何统计。

第九，前缀缓存并非无条件有利：在 `S3-reuse` 的串行负载下 `reuse-radix` 比 `reuse-naive` 慢（6.8 节末段），命中率（整改后 66.7%）却换来更长的 TTFT，说明"命中率"本身不是收益指标，收益取决于命中省下的计算能否摊薄单步固定开销。这一点在后续任何缓存相关改动里都要作为前提条件写清楚。

下一步的最小任务因此是：先完成"原版 + CUDA Graph 开启"的对照（回答 CPU 开销中有多少来自 kernel 发射），再设计"每步 CPU 开销"的最小改动方案并准备三次重复的收益验证；同时补齐正确性测试用例，把 dedup 活页释放、abort 立即释放、EOS 多 token 这三处风险变成可执行的回归测试，并把 6.8 节的判据（路径内确定性 + 语义等价 + 数值容差）固化成脚本，避免后续每次改动都重新论证"跨档位哈希差是否等于错误"。这些工作与 V0.3 的边界还要按 `PROJECT_SPEC.md` 与用户确认后再推进。
