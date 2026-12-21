# P3.4：Adaptive Round Robin 与 Decode 优先交付实验记录

## 1. 范围、问题与结论摘要

P3.4 检验两个相互独立的机制：

1. **Adaptive Round Robin（ARR）**：保留 RR 的 Prefill/Decode 轮转，用在线观测的
   完整轮转墙钟预测，在目标流 SLO 约束下选择当次 Prefill 分片。
2. **Decode 优先交付**：在 Decode → Prefill 转换时先交付上一批已经就绪的 Decode
   Token，再提交下一批 Prefill。

设计见 [P3.4 设计](../design/p3-4-adaptive-round-robin.md)。本轮没有实现 CUDA Graph、
`torch.compile`、算子融合或新预测模型，也不修改 Mini-SGLang 上游源码。

**结论先行：在主 2×2 与补充固定分片对照中，两个机制都没有带来收益，登记结果均为
负收益。** 主实验 A/B/C/D × 3 Repeat × 10 Episode，共 120 Episode，12/12 Run
`done`、0 error、0 warning、清理 12/12，正确性通过；在这些运行上：

- B（固定 RR 512 + Decode 优先）相对 A（固定 RR 512 原始 Overlap）配对中位差异为
  target max gap **+10.38 ms**、通过率 **−0.50**、长请求 TTFT **+27.05 ms**；
- D（ARR 无 Decode 优先）相对 A 为 gap **+9.02 ms**、通过率 **−0.30**、长 TTFT
  **+188.55 ms**、聚合 TPS **−0.66**；
- C（ARR + Decode 优先）相对 B 为 gap **+2.01 ms**、通过率 **+0.20**、长 TTFT
  **+115.68 ms**、聚合 TPS **−0.59**；
- C/D 出现明显分片退化：C 的分片以 64/256 Token 为主（64:141、256:116、128:39），
  D 更集中在 64 Token（399 段中 211 段），且跨 Repeat 波动很大（D 平均分片
  117.7/316.7/381.0 Token，分片数 25.5/9.5/8.0）。
- 补充固定分片对照（E/F 固定 64、G/H 固定 2048，各含 Decode 优先开关）**同样未
  带来收益**：E（固定 64 无优先）gap 51.57 ms、长 TTFT 1503.2 ms；G（固定 2048
  无优先）gap 114.37 ms、TTFT 217.7 ms；主实验 A（固定 512 无优先）在三者中综合
  最好（gap 49.74 ms、TTFT 272.1 ms）。F/H 相对 E/G 的 Decode 优先也未改善目标流。
  因此 C/D 的负收益不能仅归因于“ARR 退化到小分片”，固定小分片/大分片本身同样未
  胜过固定 512。
- 主实验 Episode 1 长请求 1 Token 客户端文本出现与 A/B/C 不同的 `' Let'`
  （哈希 `0f8c681764675a86`，D 的 Repeat 0 与 C 的 Repeat 2），与 P3.1 已披露的
  长请求 1 Token 差异先例同类；target 序列、shortfall、prefix、validation 全部通过。
- 以 P3.2 固定 RR 分析结果作为 strict baseline 对照，主实验有 **4 个 mismatch
  （全在 Episode 1）**，判定 `pass=false`；边界与原因见第 8.2 节，不能把 target
  正确性通过扩大为“与 P3.2 输出完全一致”。

## 2. 设备、环境与代码版本

- 实验日期：2026-12-21（UTC）。
- 设备：RTX 3060 Laptop 6GB（实验记录中的完整 GPU UUID 见本地归档与
  `env.json`）；Windows 宿主机 + WSL2 Ubuntu；
  Qwen3-0.6B BF16；PyTorch `2.9.0+cu128`；驱动 `592.00`；CUDA toolkit 12.6；
  FlashInfer 0.5.3；CUDA Graph 关闭；`nvcc` 用于编译。不使用 4090 数据。
- 模型修订 `c1899de289a04d12100db370d81485cdf75e47ca`，权重
  `model.safetensors` SHA256
  `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`（与预期一致）。
- Mini-SGLang 固定 `9a91cfafe754aa85daee49998176275667eb58f2`；P3.4 实验代码
  commit 见下表。两组实验的 driver 与 runtime 清单写在各自 `env.json`、
  `spec.json.runtime_manifest` 与 `repo_head.txt`。
- 服务配置（A/B/C/D 除 Prefill 上限外相同）：`dtype=bfloat16`、`tp_size=1`、
  `attn=fi`、`page_size=1`、`num_pages=12288`、`max_seq_len_override=4096`、
  `max_running_requests=2`、`cuda_graph_max_bs=0`、`cache_type=radix`、
  `host=127.0.0.1`、`port=1919`。A/B 的 `max_prefill_length=512`，C/D 为 2048；
  补充组 E/F 为 64，G/H 为 2048。
- 实验前 GPU 空闲（显存约 1532–1535 MiB，无 compute apps、无项目进程）；实验后
  显存回落到约 1536 MiB，`cleanup.released=true`，所有 Run 无残留 fetch/服务进程。

| 实验 | ID | commit | 时间（UTC） | 结果根目录（本地返回） |
| --- | --- | --- | --- | --- |
| Pilot | `p3_4-3060-20261221T025611Z-pilot` | `c27a536120b55a10916c0796bf04b0a076940db7` | 02:56:11 启动 | `.local/returned/p3_4-3060-20261221T025611Z-pilot/` |
| 主 2×2 | `p3_4-3060-20261221T030412Z-formal` | `c27a536120b55a10916c0796bf04b0a076940db7` | 03:04:12 启动，03:27:21 结束 | `.local/returned/p3_4-3060-20261221T030412Z-formal/` |
| 补充对照 | `p3_4-3060-20261221T034426Z-supplement` | `e0cd8afece10fa2ed43fbd234446cc4cfc57180a` | 03:44:26 启动，04:08:26 结束 | `.local/returned/p3_4-3060-20261221T034426Z-supplement/` |

远端原始结果保存在仓库工作区外的个人目录 `results/<实验 ID>/`（不提交
仓库）；回传包 SHA256：主实验
`6de9553c612540ddfefac7b87ac81420b736182cc701425bd11c89db1af3754b`，补充实验
`35406b1e3e13ae965dd3da066159d3b7575f9721fc1138be74764fe343e95d4d`。本报告中的
数值全部来自回传的 `formal/p34_analysis.json` 与原始 `run.json`/`rows.jsonl`；
没有重跑、补写数字或删减 Repeat。

## 3. 假设与 2×2 设计

- 待验证假设 1：在固定 RR 轮转与饥饿保护下，用在线完整的轮转墙钟预测选择满足 SLO
  的最大可用分片，可以在不牺牲目标流的情况下降低长请求 TTFT、提高 goodput/TPS。
- 待验证假设 2：在 Decode → Prefill 转换前先交付上一批 Decode Token，可以减少
  目标流交付延迟；它可能因等待 GPU Event 损失 Overlap，也可能不改善。
- 设计变量：`Decode 优先 delivery`（off/on）与 `分片策略`（固定 RR 512 / ARR）。
  主 2×2 组：

| 组 | 分片 | Decode 优先 |
| --- | --- | --- |
| A | 固定 RR 512 | off |
| B | 固定 RR 512 | on |
| C | ARR（候选 64–2048） | on |
| D | ARR（候选 64–2048） | off |

- 补充固定分片组（主实验后因 C/D 分片退化触发）：E/F 固定 64（off/on），G/H
  固定 2048（off/on），均为 Round Robin、`skip_output`、`retention=none`。
- 基线：同一环境的固定 RR 512（A）和 P3.2 正式固定 RR 分析结果
  （`p3_2-3060-20261218T170133Z-formal`，commit `4f5cc4f07f70faa4d0177457f90074b101a32794`）
  用作跨实验参考；
  P3.2 基线只用于披露差异，不替换主实验内部配对。
  P3.2 正式运行实际使用的是审核期间的运行期 `p2_scheduler.py`（9 个 `spec.json`
  SHA256 `8046edfc...`），后续归档提交 `4f5cc4f` 中该文件为 `64284bd2...`；
  两者差异（导出与空闲控制路径）已在 [P3.2 报告](p3-2-gpu-work-correction.md)
  第 6.2 节披露，正式数据保留，本轮沿用该正式数据作为基线并保留此版本差异。

## 4. 负载、命令与变量控制

- Episode：目标输入 15 Token、输出 256 Token；长输入 3000 Token、输出 1 Token；
  目标第 3 个 scheduler Token 到达时触发长请求；最大并发 2。目标与长请求共享同一组
  30 对 prompt，10 或 30 Episode 取前 N 对；warmup 为 short 16 Token + long 4 Token，
  顺序 `warmup_short → warmup_long`。采样温度 0、top_k=1、`ignore_eos=true`。
- 所有 Episode 使用冷缓存（`prefix_matched=0`，`retention=none`），服务每 Repeat
  新建进程，Group 顺序按 plan 轮转平衡。
- 分析快照中的 `baseline comparison: None (0 mismatches)` 表示该次运行没有加载
  外部基线（原始分析未传 `--baseline`）；第 7.6 节的 strict baseline 结论是另外在
  本地副本上加载 P3.2 分析结果后得到的，二者不矛盾。
- 主实验命令（远端原样，`$DEST=.local/p3-runtime-p34`）：

```
$R/.venv-v01/bin/python $DEST/scripts/p3_3060.py run \
  --gpu <GPU_UUID> \
  --model <MODEL_SNAPSHOT_PATH> \
  --out $R/results/p3_4-3060-<UTC>-formal --phase formal \
  --profile p3.4 --groups A,B,C,D --repeats 3 --episodes 10 \
  --prompt-episodes 30 --slo-ms 50 --repo-root $R \
  --minisgl-root $R/third_party/mini-sglang \
  --server-script $DEST/scripts/v04_server.py \
  --port 1919 --startup-timeout 600 --request-timeout 900 --keep-going
```

- 补充命令只把 `--groups` 改为 `E,F,G,H`、输出根改为
  `p3_4-3060-<UTC>-supplement`，其余相同。
- Pilot 命令同样为 `--profile p3.4 --groups A,B,C,D --repeats 1 --episodes 3
  --prompt-episodes 30 --slo-ms 50`，`--phase pilot`，结果作为实现和事件层的冒烟，
  不替代正式结果。
- 启动前均检查了 `nvidia-smi`、compute apps、端口 1919、仓库 HEAD 与工作区干净；
  两次实验均显式设置 GPU UUID，未使用 `setsid`/脱离 SSH 生命周期的方式启动；首次
  Pilot 曾尝试带 `setsid` 的 detached 启动，只留下空目录
  `p3_4-3060-20261221T025541Z-pilot`，随后以前台方式重跑，成功结果使用
  `025611Z-pilot`。该失败只记录为启动方式问题，不参与性能统计。

## 5. 指标定义与统计口径

- `target_max_gap_ms`：每个 Run 内先对全部 Episode 的目标请求最大客户端内容输出
  间隔求中位数，再跨 Repeat 取中位数/范围。
- `target_max_gap_worst_ms`：所有 Episode 中目标最大内容输出间隔的最大值。
- `request_pass_rate`：目标请求的每个客户端内容输出间隔都不超过 SLO（50 ms），
  该请求记为通过；通过请求数占总目标请求数的比例。
- `long_client_ttft_ms`：长请求从客户端发出到首个内容 Token 的时长（客户端 TTFT）。
- `long_server_prefill_ms`：从调度器收到长请求到其首 Token 的时长。
- `request_level_slo_goodput_tps`：无 SLO 违约的目标请求内容 Token 数 /
  目标请求 E2E 秒数之和。
- `token_level_goodput_tps`：不跟随违约间隔的目标内容 Token 数 / 目标 E2E 秒数。
- `aggregate_output_tps`：(目标 + 长请求 scheduler 输出 Token 数) / Episode 墙钟。
- `target_engine_p95_ms`：目标请求引擎侧输出间隔 p95。
- ARR 机制指标：决策数、chunk budget 分布、forced/explore/starvation 次数、
  cycle/pending 观测误差、候选来源与拟合次数。
- `p34_gpu`：每个 batch 的 CPU Forward 墙钟与引擎 stream CUDA Event 时长，两者
  不同口径，分别报告，不能相加。`eager` 是 Decode 优先提前交付原路径的耗时。
- 每组先按 Repeat 求值，再跨 Repeat 取中位数（范围用 min..max）；配对差异为
  left − right，按相同 Repeat 配对；所有 3 个 Repeat 都保留。

## 6. Pilot 结果（`p3_4-3060-20261221T025611Z-pilot`）

- 4 组 × 1 Repeat × 3 Episode，4/4 Run `done`，errors 0，cleanup released 4/4；
  分析 `pass=true`，boot mismatches 0，ARR/eager/GPU/event 违规 0；`provenance` 中
  repo HEAD `c27a536`、minisgl `9a91cf`、工作区干净、模型权重校验一致。
- 观测到机制事件：A 无 ARR、无 eager；B 18 次 eager；C 822 次 ARR 决策、28 次
  eager、28 个有效 cycle 观测、3 次冷启动探索；D 809 次 ARR 决策、15 个有效
  cycle 观测、15 个有效 pending 观测。
- Pilot 发现 D 的 Episode 1 长请求 1 Token 文本与 A/B/C 不同（`' Let'`，哈希
  `0f8c681764675a86`），与正式实验的 `Episode 1` 差异一致；已在正确性中单列。
- Pilot 短运行只用于验证实现和事件层，不用于参数选择；正式运行没有使用 Pilot 的
  数据调参。Pilot 的具体指标（gap、TTFT 等）保存在原始 `pilot/p34_analysis.json`，
  本报告不把它们与正式结果混算。

## 7. 正式实验：主 2×2（A/B/C/D）

### 7.1 分组主指标

（数值为 3 个 Repeat 的中位数（范围）；越低越好，除吞吐外。）

| 组 | policy | Decode 优先 | target max gap (ms) | pass rate | request goodput (tok/s) | long client TTFT (ms) | long server prefill (ms) | aggregate TPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | round_robin | off | 49.739 (47.704..53.525) | 0.500 (0.300..0.700) | 27.017 (15.960..40.480) | 272.095 (267.369..277.824) | 246.990 (237.270..254.293) | 54.458 (53.616..58.281) |
| B | round_robin | on | 61.086 (60.120..62.303) | 0.000 (0.000..0.000) | 0.000 (0.000..0.000) | 299.141 (294.074..317.868) | 272.218 (265.073..278.750) | 55.712 (53.041..56.682) |
| C | adaptive_round_robin | on | 62.132 (59.872..64.353) | 0.200 (0.100..0.400) | 10.666 (4.732..21.876) | 433.550 (386.458..873.898) | 410.084 (351.198..839.899) | 53.751 (47.688..55.120) |
| D | adaptive_round_robin | off | 59.757 (58.759..66.080) | 0.200 (0.100..0.300) | 10.675 (4.772..16.068) | 460.643 (407.036..926.264) | 426.163 (373.097..904.550) | 53.794 (48.094..53.980) |

A 与 P3.2 固定 RR 参考（C 组 3 个 Repeat 的中位数，分析归档 commit
`4f5cc4f07f70faa4d0177457f90074b101a32794`；运行期 `p2_scheduler.py` 为
`8046edfc...`，见第 3 节版本说明）相比：P3.2 参考 gap 48.57、
通过率 0.6、长 TTFT 266.87 ms、aggregate 64.52 TPS；本次 A 为 49.74、0.5、
272.1 ms、54.46 TPS。A 是本次实验内部的固定 RR 基线，跨实验数字只作环境漂移
披露，不用于主结论配对。

### 7.2 每 Repeat 的请求级表现

| 组 | Repeat | gap median (ms) | gap worst (ms) | pass rate | request goodput | long TTFT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0 | 47.704 | 56.370 | 0.700 | 40.480 | 267.369 |
| A | 1 | 49.739 | 68.030 | 0.500 | 27.017 | 272.095 |
| A | 2 | 53.525 | 60.093 | 0.300 | 15.960 | 277.824 |
| B | 0 | 62.303 | 73.038 | 0.000 | 0.000 | 317.868 |
| B | 1 | 60.120 | 76.605 | 0.000 | 0.000 | 299.141 |
| B | 2 | 61.086 | 74.469 | 0.000 | 0.000 | 294.074 |
| C | 0 | 59.872 | 152.833 | 0.200 | 10.666 | 433.550 |
| C | 1 | 62.132 | 157.762 | 0.400 | 21.876 | 386.458 |
| C | 2 | 64.353 | 136.414 | 0.100 | 4.732 | 873.898 |
| D | 0 | 66.080 | 150.765 | 0.100 | 4.772 | 926.264 |
| D | 1 | 58.759 | 144.346 | 0.200 | 10.675 | 460.643 |
| D | 2 | 59.757 | 112.459 | 0.300 | 16.068 | 407.036 |

### 7.3 配对差异（left − right；按 Repeat 配对，中位数（范围））

| 配对 | 标签 | target max gap (ms) | pass rate | request goodput | long TTFT (ms) | aggregate TPS |
| --- | --- | --- | --- | --- | --- | --- |
| B−A | decode_priority_at_rr | +10.381 (7.561..14.599) | −0.500 (−0.700..−0.300) | −27.017 (−40.480..−15.960) | +27.046 (16.249..50.499) | +1.254 (−5.241..3.066) |
| C−D | decode_priority_at_arr | +3.372 (−6.209..4.597) | +0.100 (−0.200..0.200) | +5.894 (−11.336..11.201) | −74.185 (−492.714..466.862) | +1.326 (−6.292..5.656) |
| D−A | arr_without_decode_priority | +9.020 (6.232..18.377) | −0.300 (−0.600..0.000) | −16.342 (−35.708..0.108) | +188.548 (129.211..658.895) | −0.664 (−10.187..0.364) |
| C−B | arr_with_decode_priority | +2.012 (−2.431..3.267) | +0.200 (0.100..0.400) | +10.666 (4.732..21.876) | +115.682 (87.317..579.824) | −0.592 (−8.994..0.710) |

### 7.4 机制与 ARR 观测

- 组级 ARR：C 8162 次决策（planned prefill 422 / decode 7704 / idle 36）、forced 30、
  冷启动 explore 11、starvation guard 19、must_decode 383、no_slack 140；D 8178 次
  决策（prefill 438 / decode 7704 / idle 36）、forced 24、explore 7、starvation 17、
  must_decode 399、no_slack 158。A/B 无 ARR 决策。
- C 的分片选择分布：64:141、128:39、256:116、512:51、1024:3、2048:3，另含结尾
  收尾分片 56/120/184/440/568/952/1592/1976 等；D：64:211、128:33、256:50、512:66、
  1024:6、2048:3。完整分布见 `p34_analysis.json` 与下列原始事件。
- C 建立 383 个有效 cycle 观测（MAE 7.00 ms、bias +2.84 ms、低估 >5 ms 占 27.4%），
  D 有 399 个 cycle 有效（MAE 13.82 ms、bias +4.19 ms、低估 36.6%）和 399/557 个
  pending 有效观测（MAE 6.19 ms、bias −0.04 ms、低估 20.3%）。C 无 pending 观测，
  D 的 pending 预测与 C 不混用。
- Decode 优先的 eager 次数与时延：B 180 次（p50 14.27 ms、p95 24.20 ms），C 523 次
  （p50 2.05 ms、p95 13.44 ms），D/A 0 次。C 的 eager 单次时延短但事件达 523 次；
  C 的 ARR 选择更多小分片、cycle MAE 7.00 ms（D 为 13.82 ms，C 反而更低），现有
  观测不足以把性能劣化归因于 eager 次数或预测误差中的某一个；此处保留观测差异
  而不作单因归因。
- 分片退化跨 Repeat 明显：C 平均分片 337.5/337.5/182.1 Token（分片数 9/9/17），D 为
  117.7/316.7/381.0（分片数 25.5/9.5/8.0）。D Repeat 0 的 Episode 10 出现
  27 段 Prefill，是最清楚的退化样本。
- GPU 事件：C/D 的 prefill_skip Event p50 分别约 21.96/13.59 ms，A 为 35.65 ms、
  B 为 34.83 ms；prefill 纯（非 skip）p50 在 C/D 约 12.28/18.66 ms；C/D 的 CPU
  forward p50 均在 11 ms 左右。两项口径分开保留在 `p34_analysis.json` 的
  `gpu.categories`。

### 7.5 正确性

- `target_correctness_pass=true`；target client text mismatch、target scheduler
  token 序列 mismatch、target shortfall、target prefix nonzero、validation errors 和
  warnings 全部为空；ARR 不变量、eager 重复批次、decode-priority cover、ARR cover、
  ARR observation cover、GPU 事件覆盖与事件完整性违规全部为空；boot mismatches 0；
  cleanup released 12/12。
- 长请求 1 Token 客户端文本差异：`long_client_text_mismatch_episodes=['1']`；
  第 1 Episode 中 D Repeat 0（`03_r00_D`）和 C Repeat 2（`08_r02_C`）的
  `long_client_text_sha256=0f8c681764675a86`（文本 `' Let'`），其余 10 个 Run 为
  `2c16f3cac1d4fb2e`（文本 `' The'`）。差异只在长请求的 1 Token 输出，长度都是 1；
  早于这一步的输入/缓存、目标 256 Token、target scheduler 序列、shortfall 与 prefix
  命中都没有差异。该现象与 P3.1 已披露的长请求 1 Token 差异先例同类，可能是
  BF16/FlashInfer 数值路径差异，现有证据不能独立确认原因；它不被当作调度收益，也
  不据此放宽 target 正确性。
- 逐 Episode 结果见 `p34_episodes.csv`（120 行），原始 row/scheduler/GPU 事件见
  本地与远端归档。

### 7.6 失败与退化记录

- **严格基线对照失败（保留）**：以 P3.2 正式固定 RR 分析结果
  `p3_2-3060-20261218T170133Z-formal/formal/analysis.json` 为 `--baseline`、选择
  基线 C 组（固定 RR）在本地副本上运行分析器，结论为 `pass=false`，共 **4 个
  mismatch**，全部在 Episode 1：
  - `03_r00_D`：`long_scheduler_token_ids_sha256` 基线 `f3457dabe1b412ed` vs
    观测 `4d52971a69a6c4b4`，`long_client_text_sha256` 基线
    `2c16f3cac1d4fb2e` vs 观测 `0f8c681764675a86`；
  - `08_r02_C`：同上两项（同样在 Episode 1）。
  这说明主实验不能通过“与 P3.2 输出逐字节一致”的严格对照；本报告的 target 正确性
  结论仅基于本实验内部 target 序列/shortfall/前缀/validation 和 P3.2 对照的失败披露，
  不把失败隐藏或放宽。严格基线失败的具体输出保存在
  `.local/p3_4-3060-20261221T030412Z-formal-baseline-check/formal/`（仅本地分析副本，
  未改写原始结果）；该失败不影响 GPU 清理/事件不变量，但必须作为正确性边界报告。
- **长请求差异**（见 7.5）单独保留，不能当作 BF16 容差自动放行。
- C/D 出现小分片退化，触发设计第 6 节的补充固定分片对照；未通过调参隐藏，补充
  结果作为独立实验报告（第 7.7 节）。
- Pilot 的 detached 启动第一次未产出运行数据（空目录），已以前台方式重跑并保留
  失败记录；没有把空目录计入正式数据。
- 主实验 12 个 Run 的 GPU 采样 `monitor_error_rows=0`，无 CUDA 错误、无项目计算
  残留；温度峰值 74°C，显存峰值约 4476 MiB。

### 7.7 补充固定分片对照（E/F/G/H）

补充实验命令与主实验相同，分组改为 `E,F,G,H`；4 组 × 3 Repeat × 10 Episode，
120 Episode；12/12 Run `done`，0 errors/warnings，清理 released 12/12；分析
`pass=true`，boot/ARR/eager/GPU/event 违规均为 0；target 正确性通过，长请求文本
差异为空。补充实验 HEAD 为 `e0cd8afece10fa2ed43fbd234446cc4cfc57180a`，runtime
与仓库均已更新到该 commit。

| 组 | 固定分片 | Decode 优先 | target max gap (ms) | pass rate | request goodput | long TTFT (ms) | aggregate TPS | 分片数（每长请求） |
| --- | ---: | --- | --- | --- | --- | --- | --- | ---: |
| E | 64 | off | 51.569 (47.586..68.829) | 0.400 (0.100..0.600) | 20.503 (4.448..30.840) | 1503.217 (1494.614..1819.811) | 51.659 (44.830..51.803) | 47 |
| F | 64 | on | 57.863 (55.920..58.405) | 0.200 (0.100..0.300) | 9.638 (4.814..14.611) | 1612.194 (1608.251..1628.550) | 48.566 (48.516..49.087) | 47 |
| G | 2048 | off | 114.370 (112.508..118.813) | 0.000 (0.000..0.000) | 0.000 (0.000..0.000) | 217.732 (217.541..223.232) | 51.702 (50.106..56.801) | 2 |
| H | 2048 | on | 122.784 (121.721..131.870) | 0.000 (0.000..0.000) | 0.000 (0.000..0.000) | 232.050 (228.907..247.646) | 53.358 (52.384..57.612) | 2 |

- E/F 固定 64 的长请求 TTFT 约 1.5–1.6 s，远高于主实验 A 的 272 ms 和 C/D 的
  434–461 ms；每个长请求固定 47 个分片。F 相对 E 的 Decode 优先配对中位差异：
  gap +4.35 ms、pass −0.30、长 TTFT +108.98 ms（范围跨 0）、aggregate −2.72 TPS；
  F 的 eager 1410 次（p50 1.48 ms）。
- G/H 固定 2048 的长请求只有 2 个分片（2048 + 952 Token，平均 1500 Token），但 target max gap 约
  114–123 ms、通过率 0；H 相对 G 的 Decode 优先配对：gap +10.28 ms、pass 0、
  长 TTFT +14.32 ms（H 的 eager 60 次，p50 39.33 ms、p95 114.44 ms）。
- 主实验 A（固定 512）在此对照中整体优于 E/F/G/H 的固定 64/2048；C/D（ARR）在 gap
  和 TTFT 上劣于 A，但 TTFT 优于固定 64。结论不是“固定 64 更好”或“固定 2048
  更好”，而是当前 3060/Qwen3-0.6B/并发 2 条件下，固定 512 RR 仍是已测配置中综合
  最好的一个，Decode 优先和 ARR 均未观察到收益。
- 补充实验同样以 P3.2 固定 RR 分析结果为 strict baseline 在本地副本上重算：0 个
  mismatch，`pass=true`，长请求文本差异为空。
- 补充实验的跨实验比较（与主实验 3 个 Repeat 配对，仅描述性，不合并为同一实验）：
  E−A 的 gap 中位 +3.87 ms、pass −0.30、长 TTFT +1235.85 ms、aggregate −6.62 TPS；
  G 相对 A 的 gap +64.80 ms、pass −0.50、长 TTFT −54.36 ms（G 用少量大分片换来
  更低 TTFT，但目标流明显更差）；C−F 的 gap +3.95 ms、pass +0.10、长 TTFT
  −1178.64 ms、aggregate +5.23 TPS；D−E 的 gap +12.17 ms、pass −0.30、长 TTFT
  −1087.58 ms。跨实验存在时间漂移、不同 commit 和不同分片上限，不能把补充组与主
  2×2 直接作因果等价；这里仅按同 Repeat 配对列出，原始结果各自保留。

## 8. 结论、失败边界与未完成项

### 8.1 结论

1. **Decode 优先交付没有收益，且在固定 RR 下明确变差**：B−A 的 target max gap、
   通过率、长 TTFT 和 goodput 全部负向；C−B 的通过率（+0.20）和请求级 goodput
   （+10.67 tok/s）有改善，但 gap（+2.01 ms）和 long TTFT（+115.68 ms）更差、
   aggregate TPS 略降，目标流的核心间隔指标未改善；C/D 之间方向也不稳定；不能把
   “提前交付”当作免费收益。
2. **ARR 没有带来收益**：D−A 的 gap 与长 TTFT 均变差；C−B 的通过率和 goodput
   有改善，但 gap、长 TTFT 与 aggregate 更差；C−B 的综合权衡仍是负向。ARR 在
   正式运行中频繁选择 64/128/256 Token 小分片，D 甚至出现 27 段
   退化 Episode。观测到预测误差（C cycle MAE 7.00 ms、D cycle 13.82 ms）和低估
   比例（27.4%/36.6%）；现有证据不足以把性能劣化单独归因于预测误差。
3. **补充固定分片对照表明，负收益不是简单的“ARR 恰好选中了固定 64”**：
   固定 64（E/F）的 TTFT 极差，固定 2048（G/H）的目标 gap 极差，固定 512（A）在
   三者中综合最好。固定最小/最大分片同样不能替代固定 512。
4. **正确性边界**：内部 target 正确性通过，GPU/清理/事件不变量通过；Episode 1
   长请求 1 Token 文本差异保留。P3.2 strict baseline 对照主实验有 4 个 mismatch 并
   判 `pass=false`，这必须在任何后续复用中保留，不能把 target 正确性通过当作与
   P3.2 输出完全等价。
5. **适用边界**：单卡 RTX 3060 Laptop 6GB、Qwen3-0.6B BF16、并发 2、15 Token
   目标输入/256 Token 输出、3000 Token 长输入/1 Token 输出、50 ms SLO、
   `skip_output` 和固定 Mini-SGLang
   `9a91cfa`。不外推到 4090、多卡、其他模型、多请求并发或不同 SLO。

### 8.2 为什么保留负结果与 strict baseline 失败

本轮的预注册设计明确要求：不通过调参隐藏退化、不删除 Repeat、不把 target 正确性
通过扩大为所有输出一致。C/D 的分片退化触发了设计第 6 节的固定分片对照；补充对照
进一步说明固定 64/2048 也不能产生收益。严格基线对照的 4 个 mismatch 全部集中在
Episode 1 的长请求 1 Token 文本/调度 token 序列，和 Pilot 已发现的差异同源；
虽然 target 序列和 shortfall 检查通过，但分析器按“输出文本/调度 token 序列与基线
不一致即失败”的严格口径判定 `pass=false`。这里如实保留该失败，不将其静默改为
通过，也不重跑 GPU 以挑选更有利的输出。

### 8.3 未完成或未验证

- 没有验证 CUDA Graph、`torch.compile`、算子融合或不同的跨 Episode 预测模型；本轮
  只验证已实现的 ARR 与 Decode 优先机制。
- 没有验证 4090、多卡、请求并发 >2、更多长请求同时竞争、不同 SLO 或不同模型。
- 没有独立解释 Episode 1 长请求 1 Token 文本差异的数值根因；P3.1 的 BF16 假设仍
  未独立确认。
- 没有用 P3.2 基线重新运行 GPU；strict baseline 结论是在本地副本上离线重算得到，
  原始数据未修改。
- 没有新增论文引用或实现新的控制器；本轮仅增加补充固定分片组与对应配对，未重新
  运行主 2×2。

## 9. 引擎、事件与复现入口

- 调度与交付实现：`scripts/p3_4_scheduler.py`；分析与报告：
  `scripts/p3_4_analyze.py`；分组与 driver：
  `scripts/p3_3060.py`（p3.4 profile 含 E/F/G/H 补充组）和
  `scripts/p1_3060.py`（P1 skip/分片校验的 P3.4 分支）；事件：
  `scripts/v02_probe.py`、`scripts/v02_worker.py`；测试
  `tests/test_p3_4.py`。
- 运行时安装：仅当 `AGENTSERVE_SCHEDULER_POLICY=adaptive_round_robin`、
  `AGENTSERVE_DECODE_PRIORITY=true` 或 `AGENTSERVE_P34_PROFILE=1` 时安装对应
  mixin；三者都关闭时返回原类。默认策略不变。
- 事件层打开时记录 `arr_cycle_observation`、`arr_pending_observation`、
  `decode_priority_eager`、`p34_gpu` 以及原有 `schedule`/`forward`/`process`/`token`
  事件；boot facts 包含 ARR 参数、`decode_priority`、`p34_profile` 和模型/缓存
  配置。查询未就绪不新增同步；CPU Forward 与 CUDA Event 不同口径，分开报告。
- 本地复现（CPU 测试）：`uv run --frozen --no-sync --offline python -m unittest
  tests.test_p3_4`（35 项）和相关回归（99 项，2 skip；见
  `.local/codex-review/p3_4-3060-20261221/` 与补充审核记录）。
- 远端复现：在 GPU 空闲并通过 `nvidia-smi`/compute apps/端口检查后，使用第 4 节
  命令；结果根目录必须为新 ID，`--baseline` 只在本地副本追加分析，不改写原始结果。
- 审核记录：首轮设计/实现与复审记录在
  `.local/codex-review/p3_4-3060-20261221/conversation.md`；补充固定分片改动审核
  记录在 `.local/codex-review/p3_4-3060-20261221-supplement/`。首轮为“需要修改”
  （基线对照与观测覆盖阻断），修复后复审“通过”；补充组审核也“通过”，非阻断建议
  （跨实验配对、边界披露）已纳入本报告和后续检查。最终实验报告审核的请求与回复
  归档在 `.local/codex-review/p3_4-3060-20261221-final/`；结论以该记录为准。
