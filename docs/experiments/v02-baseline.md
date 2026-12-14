# V0.2 原版引擎性能基线（方案与结果）

本文档记录 V0.2 首项任务的实验方案、测量口径、原始数据位置和结论。任务是 `PROJECT_SPEC.md` 第 7 节规定的顺序：先在授权单卡上测出未经修改的 Mini-SGLang 的 TTFT、TPOT 和吞吐，再依据实测瓶颈决定后续优化方向。阅读本文前建议先读 `docs/design/v02-harness.md`，那里解释了测量工具的组件划分、插桩方式和事件定义。

## 1. 目标与可证伪假设

本阶段要回答的问题不是"哪个优化有效"，而是"原版引擎在固定负载下表现如何、瓶颈在哪个环节"。因此假设的写法是：如果调度器在持续到达的负载下优先切走 prefill、把 decode 请求推到队尾，那么在并发多轮与开放式到达场景里，客户端观察到的 TPOT 尾延迟会显著高于单请求场景，同时调度器探针会记录到 decode 步之间存在大量被 prefill 批填充的间隔。可以证伪的情形包括：decode 步间隔与单请求 TPOT 几乎一致（说明 GPU 计算才是主因）、或 prefill 批之间几乎没有 decode 步（说明负载没有制造出竞争）、或所有场景的 idle 占比都很高（说明瓶颈在等待而不是计算）。

对照设计上，四个档位分别回答不同问题：`radix`（前缀缓存 + overlap 调度）与 `naive`（无前缀复用）的差值量化前缀共享的收益；`radix-ns`（radix + `MINISGL_DISABLE_OVERLAP_SCHEDULING=1`）用于把 overlap 调度的影响单独拆出来；`pressure`（小页池）用于观察缓存淘汰与重算。四个档位之间只改变一个变量，负载、模型、GPU 和测量口径完全一致。

## 2. 环境与固定条件

实验在共享 Ubuntu 实验机上执行，使用用户授权的单张 RTX 4090（UUID `GPU-ff2cb6ea-59ac-f3f4-b959-4e25b48156d0`），所有命令显式设置 `CUDA_VISIBLE_DEVICES`。GPU 型号、显存、驱动和 CUDA 版本由 `scripts/v02.py` 在启动前写入 `run.json` 与 `prepare.json`，包括整卡已用、空闲、计算进程列表和启动前后对比；每次档位启动前都要求目标卡没有 compute 应用且空闲显存大于 8 GiB，不满足就等待重试，最终不满足则整个档位失败而不是绕过检查。

固定条件：模型 `Qwen/Qwen3-0.6B`（revision `c1899de289a04d12100db370d81485cdf75e47ca`，权重 SHA256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`）；dtype bfloat16；tensor parallel 1；`--page-size 1`（与上游默认一致，便于探针拿到精确的 `cached_len`）；`--num-pages 16384`（`pressure` 档位为 2048）；`--max-running-requests 8`；`--max-seq-len-override 2560`；`--max-prefill-length 2048`；`--cuda-graph-max-bs 0`（避免 CUDA Graph 对步间计时的干扰，第一轮先用 eager 路径跑通，后续对照再开启）。服务只监听 `127.0.0.1:1919`。每个档位启动前用 `nvidia-smi -lms 250` 采样整卡显存与利用率，实验结束后核对显存回落。

生成参数固定为 `temperature=0, top_k=1, max_tokens` 由场景指定、`ignore_eos=True`，以拿到固定长度的输出，便于跨档位比较 TPOT。每个场景开始前先用两个固定请求做预热（加载 kernel、预热 CUDA Graph 相关路径、触发一次缓存分配），预热记录带 `warmup=true` 标记，不计入统计。

## 3. 测量口径

客户端直接读原始 SSE，统计 `ttft_ms`（发请求到第一个 token chunk）、`tpot_ms`（第一个 token 之后相邻 token chunk 的平均间隔）、`e2e_ms`（到流结束），每个请求都记录 `token_times` 数组，所有指标都按 p50/p95/p99 和样本量报告。引擎侧由插桩探针记录每个 token 的生成时刻、每个调度决策的批次组成（phase、每个请求的 `extend_len/cached_len/device_len`）、前缀匹配长度、缓存容量、淘汰、forward 与 `copy_done.synchronize()` 的耗时、以及调度器阻塞等待的时长。两侧通过请求 key（对 token ids 做 sha1）配对，同一请求内比较调度时刻与 token 时刻的差值，跨进程绝对时间不做直接相减。

正确性检查包括：`/v1/models` 可用、每个请求返回非空文本、客户端收到的 token 步数与期望相差不超过 1（上游 overlap 收尾竞态，见 harness 文档第 4 节）、服务退出码为 0、清理后目标卡显存回到启动前水平且没有本项目残留进程。只有 `bench_ok` 为真且每个场景 `errors=0` 的档位才进入统计，否则该次运行作废重跑，不做选择性丢弃。

## 4. 负载设计

S1-multiturn 用固定系统提示加 5 轮对话构造单会话负载，每轮把完整历史作为 prompt 再追加 160 token，输出 64 token；S2-cN 用 16 个请求、并发 N（N=1/2/4/8）的短会话，测量并发度对 TTFT 和 TPOT 的影响；S4-arrivals 用 open-loop 方式：每 250 毫秒到达一个 1024 token 的短请求（输出 16 token），同时 4 个上下文只有 64 token 的长输出请求在解码（每个 512 token），共 20 个到达，用来测量"prefill 周期性到达时 decode 是否被饿死"；`pressure` 档位另跑 S3-reuse：8 个共享长前缀的上下文各重复 3 次，在 2048 页的小池子里观察命中、淘汰与重算。所有 prompt 由固定种子生成确定性 token 序列，多轮历史用批量拼接构造，避免逐轮重复编码历史带来的客户端开销污染计时。

每个档位的完整场景序列及参数写在该档位的 `profile.json` 里，驱动脚本按同一顺序执行，任何场景失败只记录并继续，全部结束后统一汇总 `bench_ok`。

## 5. 原始数据与复现

远端结果目录为 `results/v02-server-<UTC 时间>-<后缀>/`，包含 `run.json`、`prepare.json`、每个档位的 `profile.json`、`gpu.csv`、`scheduler.jsonl`、各场景的 `client.jsonl` 与 `bench.json`、以及 `summary.json`/`summary.md`。回传后逐文件校验 SHA256（`scripts/workflow.py` 的 `verify_v02`），本地再核对提交号、远端退出码。

复现命令（在 Windows 工位、已授权 GPU 的前提下）：

```powershell
$env:GIT_CONFIG_COUNT='1'; $env:GIT_CONFIG_KEY_0='http.sslBackend'; $env:GIT_CONFIG_VALUE_0='openssl'
$env:UV_CACHE_DIR="$env:TEMP\agentserve-uv-cache"
uv run python scripts/workflow.py --v02-gpu GPU-ff2cb6ea-59ac-f3f4-b959-4e25b48156d0 --v02-offline --v02-trace
```

## 6. 结果

> 状态：待本轮 GPU 运行完成后填写。原始数据位置、各档位与场景的指标表、以及基于引擎侧证据的瓶颈分析都写在本节。

## 7. 局限与后续

第一轮基线只跑一次，主要目的是确认工具链正确、拿到量级与瓶颈线索；`PROJECT_SPEC.md` 第 5.4 节要求的"重复至少 3 次"会在确定主假设后的收益验证阶段执行（`pressure` 档位的显存压力实验也放到那时）。共享服务器上其他用户的短时占用会触发空闲检查重试，实验期间若发生明显资源竞争，结果作废重跑并在本节记录。
