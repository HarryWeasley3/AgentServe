# V0.4 GPU 端到端实验：共享 tokenizer worker 的长输入 encode 阻塞与拆分对照

## 1. 问题与假设

Mini-SGLang 默认使用 `--num-tokenizer 0`（`share_tokenizer=true`）。在这种拓扑下，`launch.py` 只启动一个 tokenizer/detokenizer worker，`minisgl.tokenizer.server.tokenize_worker` 从同一个队列里接收消息，并在同一个进程里同步执行 `DetokenizeManager.detokenize` 和 `TokenizeManager.tokenize`。也就是说，一个约 3000 token 的长输入请求在做 `tokenizer.encode` 时，这个 worker 无法同时处理其他请求的 detokenize 或新的 encode。改用 `--num-tokenizer 1`（split）后，detokenizer 和独立的 tokenizer worker 由不同进程承担，长输入的 encode 理论上不再占用负责逐 token detokenize 的 worker。

由此提出两个待检验假设：第一，在 `shared` 拓扑下，长输入的同步 encode 会推迟并发短输出流式请求的首个内容或后续 token 的交付；第二，在相同输入、到达时刻、采样参数和页池参数下改用 `split` 拓扑，这种推迟会下降。这里只把真实 Mini-SGLang 服务端和真实 Qwen3-0.6B 权重上的测量当作结论依据；在没有成功运行之前，本文件不给出任何性能结论。

## 2. 固定条件与实验设计

模型固定为 `Qwen/Qwen3-0.6B`，修订 `c1899de289a04d12100db370d81485cdf75e47ca`，权重 SHA256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`；上游 Mini-SGLang 固定为 `9a91cfafe754aa85daee49998176275667eb58f2`，实验机环境为 CPython 3.12.12、torch 2.9.0+cu128、transformers 4.57.3，模型使用已经校验过的离线快照 `/home/lx/.cache/agentserve/hf-verified-c1899de2/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`。服务端固定参数为 `--dtype bfloat16 --tp-size 1 --attn fi --page-size 1 --num-pages 16384 --max-seq-len-override 4096 --max-prefill-length 2048 --max-running-requests 8 --cuda-graph-max-bs 0 --cache-type radix --host 127.0.0.1 --port 1919`。`shared` 与 `split` 两种拓扑的唯一差别是 `--num-tokenizer 0` 与 `--num-tokenizer 1`，页池、长度上限、并发上限、调度相关参数完全相同。

**与最小矩阵固定底座的偏离。** 矩阵 4.1 的底座写的是 `--max-seq-len-override 2560`，但本实验的长输入目标约 3000 token，2560 无法容纳。这里显式把 4096 作为预注册偏离，所有正式档位统一使用 4096；固定版 `engine.py` 还会按 `min(max_seq_len, num_pages * page_size)` 截断，本实验 16384 页 × page_size 1 的页池下实际上限就是 4096。该偏离已由 GPT 独立审核批准（2026-12-15 用户确认），状态为 `approved`，批准记录写入 `env.json`、`spec.json` 与 `plan.json`；这些清单同时记录 2560 基准、4096 实际配置和截断公式，`run.json` 的 `validation.observed_max_seq_len` 再记录启动后 `boot` 事件里的引擎实际值。因此本实验的结论只适用于 4096 这一配置，不能直接外推到 V0.3 的 2560 底座。

客户端使用 `/v1/chat/completions` 的 SSE 流式接口，固定 `temperature=0`、`top_k=1`、`top_p=1.0`、`ignore_eos=True`、`stream=True`。默认目标短流请求 `max_tokens=12`（目标 `ntokens` 允许区间 8–16）；按固定版 `api_server.py:160-188` 的 SSE 行为，客户端可见的 ack chunk 数可以等于 `max_tokens`，也可以在默认 overlap 调度下少 1 个，因此校验使用 `steps_delta = ntokens - max_tokens`，只接受 0 或 -1，且 -1 必须同时有 scheduler 的 `token` 事件数等于 `max_tokens` 作为阶段探针证据；小于 -1 或大于 0 判失败。长输入请求使用同一 tokenizer 的 chat template 构造并在发送前实测 token 数，默认要求约 3000 token（允许 [2850, 3150]），其 `max_tokens=1`，同样按这一计数关系校验。每个 `long_inputs=1` 的重复里运行两种到达模式：`midstream` 让目标请求先到达、长输入在 60 ms 后到达，用于观察长输入 encode 落在目标流解码途中；`head` 让长输入先到达、目标请求在 30 ms 后到达，用于观察长输入 encode 落在目标请求的首个内容之前。`long_inputs=0` 是负对照，只发送目标短流请求，用于确认没有长输入时的基线交付间隔。长输入文本、目标提示词和请求 key 由固定种子构造并写入 `plan.json` 与各运行的 `spec.json`。

每个 item 都重新启动一个全新服务端进程；计划条目按“独立的 topology × pattern × repeat”展开。每个 cycle 内所有 topology 与 pattern 组合各出现一次，拓扑在相邻 item 间交替，pattern 随 cycle 轮换；`long_inputs=0` 负对照单独成组，先于 long_inputs 组执行，拓扑同样交替。`--patterns` 只允许 `midstream` 和 `head` 的逗号分隔子集，未知、空或重复值在参数解析阶段直接报错；`--pilot` 把重复数降为 1，plan 中只包含实际会执行的条目。`run()` 先按这些参数构造 `planned_items`，执行后把实际执行的 `executed_items` 写回 `plan.json`，正常完成时 `items`、`executed_items` 与 `planned_items` 一致，`plan_matches_execution=true`；若被 GPU 占用中断，未执行条目单独列在 `unexecuted_items`，不会被冒充成已完成。每个场景同时发送两个 warmup，warmup 有独立的文本、`warmup_key`、seed、序号和 `counted=false`，不进入任何 measured 统计；measured key 在同一 profile 内必须唯一，warmup 与 measured 的 key 命名空间分离。正式运行前先做一次 pilot（`--pilot`，默认仍按命令行给出的 pattern 与拓扑组合执行），只有 `cleanup.released=true`、第一层硬门禁全部通过后才冻结参数；如果 pilot 暴露出环境或参数问题，正式运行必须使用修正后重新冻结的参数并在文档中记录。

## 3. 启动器、探针与时钟域

`scripts/v04_server.py` 是上游 `minisgl/server/launch.py` 的最小派生：用上游 `parse_args(sys.argv[1:], False)` 解析同样的命令行参数，按上游顺序启动 scheduler、1 个 detokenizer worker 和 `num_tokenizer` 个 tokenizer worker，等待 `num_tokenizers + 2` 个 ack（primary scheduler、tokenizer 与 detokenizer 各一个）后再调用上游 `run_api_server`。它复用了 `scripts/v02_worker.py` 的 `run_probed_scheduler` 来保留 scheduler 已有事件，同时在 worker 与 API 进程安装 `scripts/v04_probe.py` 的只观测探针，不改动上游源码和返回值。旧 `scripts/v02_server.py` 在 split 路径下启动 tokenizer worker 时缺少 `frontend_addr` 和 `local_bs`，`create` 也误用了 `frontend_create_tokenizer_link`；`v04_server.py` 的 `worker_topology` 现在与上游一致地传入 `frontend_addr=zmq_frontend_addr`、`local_bs=1`、`create=tokenizer_create_addr`，detokenizer 与 tokenizer 分别使用 `zmq_detokenizer_addr` 与 `zmq_tokenizer_addr`，`tokenizer_id` 也按上游分别设置为 `num_tokenizers` 和 `i`。`tests/test_v04_gpu_e2e.py` 对 shared/split 的参数生成做了离线断言。

服务端保留 scheduled 的 `boot, idle, arrive, match, alloc, schedule, forward, process, cache, token, sync, evict` 事件（写入 `scheduler.jsonl`），并新增 API 进程的 `api_boot, api_recv, api_enqueued, api_stream_start, api_first_yield, api_stream_end` 和每个 worker 进程的 `worker_boot, encode_start, encode_end, encode_error, detok_start, detok_end, detok_error`（写入 `api.jsonl` 与 `workers/worker_<role>_<id>.jsonl`）。每条事件都带有本进程的 `t`（`time.perf_counter()`）、`t_unix`、`clock` 和 `pid`。客户端在驱动进程里、构造 payload、`json.dumps` 序列化和创建 `HTTPConnection` 之前记录 `C0 = time.perf_counter()` 与 `C0_unix`。`first_chunk` 是首个解析成功的 `data:` JSON chunk，`C1` 是首个 `finish_reason` 为空（即引擎一个 ack 输出）的 chunk，`V` 是首个 `delta.content` 非空的 chunk，`E2E` 从 `C0` 计到 `[DONE]`（缺失时回退到 `finish_reason` 收尾 chunk）。

**固定版计数语义（2026-12-15 核对）。** `python/minisgl/server/api_server.py:160-188` 对每个由 scheduler 发来的 ack 都发出一个 `finish_reason=None` 的 chunk：首个 ack 额外带 `delta.role="assistant"`，内容是否为空取决于该 ack 的 `incremental_output`；收到 `ack.finished` 的 ack 也先发一个这样的 chunk，再发 `finish_reason="stop"` 的最终 chunk 和 `[DONE]`。因此 `SSEParser` 现在把 `finish_reason=None` 的 chunk 全部计入 `ack_chunks`（也就是兼容旧字段的 `ntokens/steps`），把其中有非空 `delta.content` 的 chunk 计为 `content_chunks`，并把 `content_tokens` 定义为当前协议下“每个内容 chunk 对应一个内容 token”的代理值（`content_tokens_basis=content_chunks_proxy`）；`role_only_chunks`、`empty_delta_chunks`、`finish_chunks`、`finish_reasons`、`sse_events`、`parse_errors` 与 `steps_delta` 一并写入 `rows.jsonl`。V0.2 归档中 max_tokens=64 时客户端 ack chunk 为 63、scheduler `token` 事件为 64 的情况（`steps_delta=-1`）是默认 overlap 计数边界的已知残差；本工具不把它当作性能收益，也不在缺少 scheduler 证据时直接判成丢 token，而是要求 scheduler `token` 事件数等于 `max_tokens` 后记录为可解释的 overlap 残差。若未来运行的 `steps_delta` 不在 0/-1 范围，或 -1 时探针事件数不闭合，第一层门禁直接失败。

**TPOT 口径。** 矩阵 4.1 要求 TPOT 使用首末内容 chunk 的相邻间隔并报告内容 token/chunk 数。现在 `SSEParser` 只在 `delta.content` 非空时记录 `first_content_ts` 与 `last_content_ts`，所以 `tpot_ms = (last_content_ts - first_content_ts) / (content_chunks - 1)`，少于两个内容 chunk 时为 `null`；`first_token_ms`/`last_token_ms` 保留旧口径（全部 ack chunk 的首尾），内容端点单独写入 `first_content_chunk_ms`/`last_content_chunk_ms`，`first_ack_ms`/`last_ack_ms` 也记录全部 ack 的端点，`tpot_basis` 写明定义。这样 role-only 首块与 finished 空 delta 步不会改变 TPOT 的端点或分母。每个 chunk 的到达时间都按统一时钟相对 `C0` 记为毫秒并原样写入 `rows.jsonl`；`id=cmpl-<uid>` 解析出 uid，再与服务端 `arrive` 事件中的 uid、`key`（prompt token ids 的小端 int32 SHA1 前 16 位）和 `input_len` 配对。

不同进程的 `perf_counter()` 原点不同，因此**不把跨进程时间戳直接相减**：服务端 encode 的耗时只取 worker 自己测得的 `encode_end.dt`，到达顺序只用同一进程内的 `arrive` 序列和事件先后关系判断，客户端指标只使用客户端自己的 `C0` 与 chunk 到达时刻。长输入编码窗口在目标流上的覆盖范围用同一驱动进程里目标请求的 `C0`、长请求的 `C0` 与长请求的客户端 `E2E` 计算，得到的“最大交付间隔”是客户端视角的窗口近似，并用 worker 的 `encode_start/encode_end` 与 scheduler 的 `arrive` 作旁证，不把 worker 时钟和客户端时钟混在一起。

## 4. 启动前检查、污染判定与数据完整性

每张卡在每次服务启动前都要同时通过 `nvidia-smi` 和 `gpustat --json` 的严格检查：UUID 必须是指定的 `GPU-...`，`nvidia-smi` 的 compute-apps 必须为空，已用显存不超过 512 MiB、空闲显存不少于 8192 MiB、利用率为 0；`gpustat` 必须能找到该卡、其进程列表为空、利用率为 0 且已用显存不超过 512 MiB。任何一条不满足就写出该运行的 `spec.json`（含 `preflight.verdict.reasons`）和 `run.json`（`status=blocked_gpu_busy`），不启动服务端，也不把该运行算作有效重复。启动前还会检查 `(host, port)`：已有监听或无法绑定时记录 `status=failed_port_in_use`，不连接旧服务。就绪要求同时满足 `ready.json` 出现、其中 pid 属于本次服务进程组、`/proc` 可用时监听 socket 也由该进程组持有、`/v1/models` 返回 200 且子进程仍存活；仅凭 200 不再判定为就绪。运行期间每 250 ms 采样一次目标卡并写入 `gpu.csv`；如果发现目标卡上出现不属于本服务进程树的 PID，就把它记录到 `contamination.jsonl`，该运行标记为 `failed_contaminated`，不参与汇总。清理时无论主进程是否已退出，都向 `start_new_session=True` 启动的整个进程组发 SIGTERM，轮询组内进程并超时升级 SIGKILL；随后轮询目标卡确认没有残留计算进程，把 `group_empty`、`remaining_pids`、`forced`、`post_group_pids`、`foreign_pids`、`post_samples` 与 `released` 写入 `cleanup.json`。只有 `released=true`、`group_empty=true` 且目标卡无计算进程时，运行才可能是 `done`。

每次运行保留原始 `rows.jsonl`、`scheduler.jsonl`、`api.jsonl`、`workers/*.jsonl`、`server.log`、`gpu.csv`、`spec.json`、`run.json`、`cleanup.json` 和 `env.json`，运行目录与总结果目录都生成 `SHA256SUMS`。`env.json` 记录模型权重 SHA256、模型 revision、预期与实际 Mini-SGLang commit、仓库根/HEAD/status、Mini-SGLang 根/HEAD/status、driver/server/probe/v02 worker/v02 probe 五个脚本的哈希与仓库副本比对结果、Python 与模块版本、GPU 查询结果、预注册服务配置、按 `max_seq_len_override` 与页池公式计算的 `actual_max_seq_len` 以及 4096 偏离状态；任何一项 provenance 不可取得、仓库 dirty、上游 commit 不匹配或权重不匹配，都会先写 `env.json` 再拒绝运行。`spec.json` 在启动后另写 `observed_max_seq_len`（从 scheduler `boot` 事件读取），`run.json` 的 validation 再核对它等于期望值。运行后的校验包括：必需 JSONL 文件齐全且坏行计数为 0；`rows.jsonl` 行数与内存请求列表一致；scheduler 以 uid 为键的 `arrive`/`token` 审计（未知 uid、缺失/多余/精确重复 token 事件、`steps_delta` 与探针不闭合都会计入 `scheduler_audit_total`）；scheduler `boot` 的 `max_seq_len` 与实际配置一致；目标与长输入的 HTTP 状态、错误字段、`[DONE]`、finish 原因、`steps_delta` 在 0/-1 且 -1 有探针证据、uid、key、input_len；两个 warmup 与 measured 隔离、key 唯一；worker `encode_start` 覆盖所有 uid；API `api_recv`/`api_stream_start` 覆盖所有 uid。`run.json` 只有 `validation.ok=true`、`cleanup_released=true` 且未污染时才是 `status=done`。同一配置组的多次重复还会硬性比较目标输出的 `text_sha256` 与 `content_tokens` 是否一致，把 `output_equivalence_ok`、差异 run/hash 和内容 token 数写入 `summary.json`；不一致、坏行或 audit 异常都会让 `run()` 与 `analyze` 返回非零。分析命令是 `python scripts/v04_gpu_e2e.py analyze --in <结果目录> --out <新的分析目录>`，它只读输入，先校验输入目录 `SHA256SUMS`，把摘要写入新的独立目录（拒绝已存在或位于输入目录内部的输出目录），分析前后各校验一次输入哈希，输出目录内再生成自己的 `SHA256SUMS`。

**单卡可见性、异常清理与停止策略。** 每个 run 在服务启动前都会在短生命周期子进程中调用固定仓库 `scripts/v01.visible_device(uuid)`：要求 `CUDA_VISIBLE_DEVICES` 与 `NVIDIA_VISIBLE_DEVICES` 都等于授权 UUID，PyTorch 可见设备数恰好为 1、设备 UUID 与授权值一致、设备为 RTX 4090 且支持 BF16；检查结果写入 `spec.json` 和 `run.json`，失败时 `status=failed_gpu_visibility`，不启动服务。服务启动后安装与 `scripts/v01.py` 相同的 SIGINT/SIGTERM/SIGHUP 处理，把终止信号转为 `KeyboardInterrupt`，并在覆盖整个服务生命周期的 `try/finally`（包括 Popen、监控线程、就绪等待和请求）中执行进程组清理；清理顺序上先清理服务进程组，再收尾监控线程，并单独捕获 `monitor.join()` 的异常，避免监控线程尚未启动或 join 失败时跳过 GPU 进程清理。清理期间忽略新的终止信号，结束后恢复旧处理函数。异常退出时仍写 `rows.jsonl`、`cleanup.json` 和 `run.json`（含 `interrupted` 字段），然后重新抛出非普通异常，停止后续实验。若清理后的 `cleanup.released=false`（包括进程组未清空或目标卡仍有计算进程），`run()` 在写完当前结果后不再启动后续 item；GPU 可见性失败和端口占用也停止后续 item。`run.json`、`summary.json`、`run()` 退出码和 `analyze` 都会拒绝这些失败运行。

**跨拓扑输出等价。** 每次 `summarize` 还会按 `long_inputs` 与 `pattern` 条件汇总 shared/split 两边的有效目标输出，新增 `cross_topology_output_equivalence` 和 `cross_topology_output_equivalence_ok`：同一条件下两边都必须有有效运行，目标 `text_sha256` 与 `content_tokens` 必须一致；缺拓扑、缺哈希或任一不一致都写入 `gate_failures`，使 `gates_ok=false`、`run()` 返回非零、`analyze` 返回非零。该检查只看被测量的目标输出，不把 max_tokens=1 的长输入输出作为等价判据，因为后者受默认 overlap 的 `steps_delta=-1` 残差影响。

## 5. 未运行记录

以下是准备稿阶段的历史检查，未在本次阻断修复中重新检查 GPU。准备稿记录从 2026-12-15T07:09Z 到 07:25Z 多次检查实验机 GPU，四张卡全部被其他用户的计算进程占用，没有任何一张满足上面的严格空闲条件；其中一次记录的检查时间为 2026-12-15T07:25:28Z，服务器负载为 `load average: 26.65, 26.77, 26.44`，有 16 个用户登录，更晚一次检查记录的时间为 07:26:59Z，说明这只是连续轮询中的不同快照，不应把某一个时刻当成唯一最新值：

| GPU UUID | 已用 / 空闲 MiB | 利用率 | 占用计算进程（PID / 路径 / 已用 MiB） |
| --- | --- | ---: | --- |
| `GPU-cad66086-d3bc-8c1e-1128-dfe1a0a148fc` | 9759 / 14452 | 40% | 1587401 `/home/jq/anaconda3/envs/myrec/bin/python` 6986；2102604 `/home/wlz/anaconda3/envs/clip-kd/bin/python` 1328；2251318 同上 1418 |
| `GPU-1b242103-d369-7c32-8055-86df28748d26` | 13180 / 11032 | 14% | 3173328 `/home/zc/ACE-Trader-encoder87/.venv/bin/python` 928；372719 `/home/jfy/cfy/env/dit4sr/bin/python` 12230 |
| `GPU-ff2cb6ea-59ac-f3f4-b959-4e25b48156d0` | 16298 / 7914 | 100% | 1918868 `/home/jq/anaconda3/envs/myrec/bin/python` 8838；2195507 `/home/lj/anaconda3/envs/recbole/bin/python` 7438 |
| `GPU-e4bfc7c6-f546-475b-0999-58541c9b1004` | 9018 / 15194 | 100% | 2221296 `/home/wlz/anaconda3/envs/clip-kd/bin/python` 1530；2252672 `/home/lj/anaconda3/envs/recbole/bin/python` 7466 |

因此本轮**没有上传运行脚本到服务器启动服务，也没有产生任何 V0.4 GPU 结果目录**；本文档不提供 `first_content-C0`、`first_chunk-C0`、`V-C1`、`E2E`、`TPOT`、长输入 encode 期间最大交付间隔、缓存命中或淘汰、GPU 占用等实际测量值，也不对 shared 与 split 的优劣作任何结论。`scripts/v04_probe.py`、`scripts/v04_server.py`、`scripts/v04_gpu_e2e.py` 和 `tests/test_v04_gpu_e2e.py` 已在本地通过静态编译与标准库 unittest（75 项全部通过，覆盖上游真实 SSE 计数、steps_delta 与 TPOT、坏 JSON 与 scheduler audit、进程组清理、端口与 ready 归属、provenance 拒绝场景、warmup/key 隔离、计划与执行一致、输出等价门禁、只读 analyze、配置偏离和 SHA256SUMS）；这些测试只验证离线工具逻辑，**没有覆盖真实服务启动、HTTP/GPU、真实上游导入、真实 token/overlap 计数或完整 run 端到端**，不能替代 GPU 实验。

## 6. 空闲卡上的执行步骤

当至少一张卡满足严格空闲条件时，按下面的顺序执行。以下步骤只把新增脚本复制到服务器个人临时目录，不修改服务器仓库中的跟踪文件，不使用 sudo，也不操作其他用户的进程。由于 `prepare()` 现在要求临时目录中的 driver/server/probe/worker/probe helper 哈希与真实仓库副本一致，并读取仓库与 Mini-SGLang 的 HEAD/status，临时目录执行时必须显式传入 `--repo-root` 与 `--minisgl-root`；若改为直接在真实仓库运行，则默认路径可以通过同样的检查。未获得新的单卡 UUID 授权与独立审核批准前，仍不得执行这些 GPU 命令。

1. 在本地把需要的五个脚本复制到服务器临时目录（`v02_worker.py` 与 `v02_probe.py` 是已有的调度器探针，只复制到临时目录供导入）：

```powershell
$stamp = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ")
ssh agentserve-server "mkdir -p /tmp/lx-v04-gpu-$stamp/scripts"
scp scripts/v04_probe.py scripts/v04_server.py scripts/v04_gpu_e2e.py scripts/v02_worker.py scripts/v02_probe.py "agentserve-server:/tmp/lx-v04-gpu-$stamp/scripts/"
```

2. 在服务器上确认目标卡 UUID 与严格空闲状态，然后执行 pilot。`status` 子命令只查询、不启动服务，返回码 0 表示满足严格条件。实验机上的仓库虚拟环境绝对路径是 `$HOME/projects/AgentServe/.venv-v01/bin/python`，`v04_gpu_e2e.py` 会通过 `PYTHONPATH` 从脚本所在目录导入 `v04_probe.py`、`v04_server.py` 以及临时目录里的 `v02_worker.py`/`v02_probe.py`。准确命令为：

```bash
cd /tmp/lx-v04-gpu-<UTC>
PATH="$HOME/projects/AgentServe/.venv-v01/bin:$PATH"
export HF_HOME="$HOME/.cache/agentserve/hf-verified-c1899de2"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1
PY="$HOME/projects/AgentServe/.venv-v01/bin/python"
MODEL="$HF_HOME/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
GPU="GPU-<空闲卡UUID>"
"$PY" scripts/v04_gpu_e2e.py status --gpu "$GPU"
"$PY" scripts/v04_gpu_e2e.py run --gpu "$GPU" --model "$MODEL" \
  --repo-root "$HOME/projects/AgentServe" \
  --minisgl-root "$HOME/projects/AgentServe/third_party/mini-sglang" \
  --out /tmp/lx-v04-gpu-<UTC>/pilot --pilot --only-long-inputs 1 --patterns midstream
```

3. pilot 的 shared 与 split 两次运行都达到 `status=done`、`validation.ok=true`、`cleanup.released=true` 后，冻结参数并执行正式重复。正式命令包含 3 次独立重复、两种拓扑、两种到达模式以及 `long_inputs=0` 负对照：

```bash
"$PY" scripts/v04_gpu_e2e.py run --gpu "$GPU" --model "$MODEL" \
  --repo-root "$HOME/projects/AgentServe" \
  --minisgl-root "$HOME/projects/AgentServe/third_party/mini-sglang" \
  --out "/tmp/lx-v04-gpu-<UTC>/results/v04-gpu-e2e-$(date -u +%Y%m%dT%H%M%SZ)" \
  --repeat 3 --output-tokens 12 --long-tokens 3000 \
  --patterns midstream,head --only-long-inputs both
```

如果命令中途因目标卡被其他用户占用而返回非零，脚本会保留已完成的运行目录与拒绝启动的 `blocked_gpu_busy` 记录，不把失败样本混入统计；`summary.json` 会列出每组的有效重复数和失败运行名。不要在失败后只挑选成功的运行，也不要在 GPU 被占用时继续启动。

4. 将结果目录回传本地并按新的只读分析命令校验（分析输出必须是新的独立目录）：

```powershell
scp -r "agentserve-server:/tmp/lx-v04-gpu-<UTC>/results/v04-gpu-e2e-<UTC>" results/
python scripts/v04_gpu_e2e.py analyze --in results/v04-gpu-e2e-<UTC> --out results/v04-gpu-e2e-<UTC>-analysis
```

本地 `analyze` 会先校验输入目录的 `SHA256SUMS`，再把 `summary.json`、`summary.md` 和输入哈希清单副本写入新的分析目录，并在输出目录生成自己的 `SHA256SUMS`；输入目录及其原始摘要保持不变。回传后若要提交结果，需要在 `.gitignore` 中为该精确结果目录增加例外，并注意当前全局规则忽略 `*.jsonl` 与 `*.log`，因此还要为该目录下的原始 JSONL 与日志显式放行；不要放宽 `/results/*` 的整体规则。结果提交前应在实验文档中补充实际运行时间、GPU UUID、各组有效重复数、指标表和失败记录，只有全部成功的重复才能按预注册的统计口径汇总，未运行或失败的部分保持原样记录。

## 7. 局限与证据边界

本方案测的是单卡、单用户、无外部负载下的局部排队效应，结论不能直接外推到高并发或高负载服务器。长输入的 3000 token 是按目标区间选定的单一规模；长输入 encode 与目标流是否真正重叠由到达偏移和调度时序决定，客户端窗口只是近似，因此报告必须同时给出 worker 的 encode 起止事件和 scheduler 的 arrive/schedule 顺序，并在没有发生重叠的样本上明确标注。`first_chunk-C0`、`first_content-C0` 和 `V-C1` 都包含 HTTP 与驱动进程本身的开销，只有同一驱动进程、同一配置下的相对比较才有意义。当前 `content_tokens` 是内容 chunk 的代理计数，而不是 tokenizer 逐 token 回传的独立计数；如果后续需要精确 token 序列等价，应补充 token id 或受控 logits 采集。由于本轮没有获得空闲 GPU，以上均为待执行方案与离线工具验证，不是实验结果；75 项标准库测试只覆盖离线逻辑，不能替代真实服务、GPU 和上游计数语义的端到端验证。
