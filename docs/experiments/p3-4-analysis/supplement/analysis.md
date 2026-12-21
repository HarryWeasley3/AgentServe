# P3.4 Adaptive Round Robin 与 Decode 优先交付分析

- phase: `formal`
- runs: 12
- groups: E, F, G, H
- target correctness pass: True
- status/cleanup: True / True
- boot config mismatches: 0
- ARR invariant violation records: 0
- eager violation records: 0
- decode-priority cover mismatches: 0
- ARR decision cover mismatches: 0
- event integrity issues: 0

## 分组主指标

每组以重复为样本先求中位数，再给出范围；目标最大输出间隔越低越好。

| group | policy | decode priority | target max gap (ms) | pass rate | request goodput (tok/s) | long client TTFT (ms) | long server prefill (ms) | aggregate TPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E | round_robin | False | 51.569 (47.586..68.829) | 0.400 (0.100..0.600) | 20.503 (4.448..30.840) | 1503.217 (1494.614..1819.811) | 1474.122 (1467.153..1787.056) | 51.659 (44.830..51.803) |
| F | round_robin | True | 57.863 (55.920..58.405) | 0.200 (0.100..0.300) | 9.638 (4.814..14.611) | 1612.194 (1608.251..1628.550) | 1587.841 (1585.643..1599.812) | 48.566 (48.516..49.087) |
| G | round_robin | False | 114.370 (112.508..118.813) | 0.000 (0.000..0.000) | 0.000 (0.000..0.000) | 217.732 (217.541..223.232) | 189.081 (187.906..192.918) | 51.702 (50.106..56.801) |
| H | round_robin | True | 122.784 (121.721..131.870) | 0.000 (0.000..0.000) | 0.000 (0.000..0.000) | 232.050 (228.907..247.646) | 201.567 (197.488..201.958) | 53.358 (52.384..57.612) |

## 每 Repeat 的请求级表现

| group | repeat | target max gap median (ms) | target max gap worst (ms) | pass rate | request goodput | long TTFT (ms) | aggregate TPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E | 0 | 51.569 | 260.255 | 0.400 | 20.503 | 1503.217 | 51.659 |
| E | 1 | 68.829 | 74.578 | 0.100 | 4.448 | 1819.811 | 44.830 |
| E | 2 | 47.586 | 71.571 | 0.600 | 30.840 | 1494.614 | 51.803 |
| F | 0 | 55.920 | 78.705 | 0.100 | 4.814 | 1612.194 | 48.516 |
| F | 1 | 58.405 | 72.112 | 0.200 | 9.638 | 1628.550 | 48.566 |
| F | 2 | 57.863 | 70.369 | 0.300 | 14.611 | 1608.251 | 49.087 |
| G | 0 | 112.508 | 171.104 | 0.000 | 0.000 | 223.232 | 51.702 |
| G | 1 | 118.813 | 142.989 | 0.000 | 0.000 | 217.732 | 56.801 |
| G | 2 | 114.370 | 296.133 | 0.000 | 0.000 | 217.541 | 50.106 |
| H | 0 | 122.784 | 281.936 | 0.000 | 0.000 | 228.907 | 52.384 |
| H | 1 | 121.721 | 149.744 | 0.000 | 0.000 | 232.050 | 57.612 |
| H | 2 | 131.870 | 208.983 | 0.000 | 0.000 | 247.646 | 53.358 |

## 配对差异（left - right；按 Repeat 配对后取中位数/范围）

| pair | label | target max gap | pass rate | request goodput | long TTFT | aggregate TPS |
| --- | --- | --- | --- | --- | --- | --- |
| F-E | decode_priority_at_fixed_64 | 4.350 (-10.424..10.277) | -0.300 (-0.300..0.100) | -15.689 (-16.228..5.190) | 108.977 (-191.261..113.637) | -2.716 (-3.143..3.737) |
| H-G | decode_priority_at_fixed_2048 | 10.276 (2.907..17.500) | 0.000 (0.000..0.000) | 0.000 (0.000..0.000) | 14.319 (5.675..30.104) | 0.811 (0.682..3.252) |

## ARR 决策机制

| group | decisions | planned prefill/decode | reasons | chunk budgets | forced | explore | starvation | max streak | violations |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| E | 0 | {} | {} | {} | 0 | 0 | 0 | 0 | 0 |
| F | 0 | {} | {} | {} | 0 | 0 | 0 | 0 | 0 |
| G | 0 | {} | {} | {} | 0 | 0 | 0 | 0 | 0 |
| H | 0 | {} | {} | {} | 0 | 0 | 0 | 0 | 0 |

探索实际执行次数、候选观测来源与已观测/未观测候选数：

| group | explore actual | observed candidates | unobserved candidates | prediction sources |
| --- | ---: | ---: | ---: | --- |
| E | 0 | 0 | 0 | {} |
| F | 0 | 0 | 0 | {} |
| G | 0 | 0 | 0 | {} |
| H | 0 | 0 | 0 | {} |

| group | evaluated decisions | pending-token deadlines | fallbacks |
| --- | ---: | ---: | ---: |
| E | 0 | 0 | 0 |
| F | 0 | 0 | 0 |
| G | 0 | 0 | 0 |
| H | 0 | 0 | 0 |

## 预测误差与观测

| group | cycle valid/records | cycle MAE (ms) | cycle bias (ms) | cycle >5ms | pending valid/records | pending MAE (ms) | pending bias (ms) | eager count | eager p50 (ms) | eager→decision p50 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| E | 0/0 |  |  |  | 0/0 |  |  | 0 |  |  |
| F | 0/0 |  |  |  | 0/0 |  |  | 1410 | 1.482 | 0.429 |
| G | 0/0 |  |  |  | 0/0 |  |  | 0 |  |  |
| H | 0/0 |  |  |  | 0/0 |  |  | 60 | 39.327 | 0.459 |

## CPU Forward 与 CUDA Event（分开统计，不能相加）

| group | category | CPU count | CPU p50 (ms) | CPU p95 (ms) | GPU count | GPU p50 (ms) | GPU p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E | decode | 7704 | 10.570 | 23.469 | 7704 | 11.434 | 24.287 |
| E | prefill | 66 | 10.890 | 32.237 | 66 | 11.930 | 33.008 |
| E | prefill_skip | 1518 | 10.800 | 23.353 | 1518 | 10.853 | 23.471 |
| F | decode | 7704 | 10.678 | 23.223 | 7704 | 11.566 | 23.995 |
| F | prefill | 66 | 11.018 | 34.821 | 66 | 11.912 | 35.581 |
| F | prefill_skip | 1518 | 10.932 | 23.164 | 1518 | 10.999 | 23.165 |
| G | decode | 7704 | 10.653 | 24.177 | 7704 | 11.498 | 25.060 |
| G | prefill | 66 | 77.410 | 191.937 | 66 | 67.613 | 90.582 |
| G | prefill_skip | 33 | 10.518 | 21.730 | 33 | 111.371 | 178.985 |
| H | decode | 7704 | 10.797 | 24.316 | 7704 | 11.641 | 25.219 |
| H | prefill | 66 | 11.033 | 162.255 | 66 | 65.399 | 92.374 |
| H | prefill_skip | 33 | 11.075 | 22.460 | 33 | 112.879 | 180.511 |

## 正确性、缓存与配置

- base target correctness pass: True
- target client text mismatch episodes: []
- long client text mismatch episodes: []
- target scheduler token-ID mismatch episodes: []
- target scheduler token-shortfall episodes: []
- target prefix nonzero episodes: []
- validation errors: 0
- warnings: 0
- cleanup released: {'released': 12, 'total': 12}
- boot mismatches: []
- ARR invariants: []
- eager violations: []
- decode-priority cover: []
- ARR cover: []
- ARR observation cover: []
- observation cover: []
- GPU event violations: []
- event integrity issues: []
- baseline comparison: None (0 mismatches)

长请求 1 Token 客户端文本差异如存在，单独列出，不等同于 target 调度器 token 序列错误；目标序列、token shortfall、前缀命中与 validation errors 才决定本轮主要正确性。

## 定义

- `target_max_gap_ms`: per-run median across episodes of each target request's maximum client content gap
- `target_max_gap_worst_ms`: maximum client content gap in any episode
- `request_pass_rate`: fraction of target requests whose every client content gap is <= SLO
- `long_client_ttft_ms`: long request client time to first content
- `long_server_prefill_ms`: time from scheduler arrival to the first scheduler token
- `request_level_slo_goodput_tps`: target content tokens from requests with no SLO violation divided by the sum of all target request E2E seconds
- `token_level_goodput_tps`: target content tokens not following a violating interval divided by target E2E seconds
- `aggregate_output_tps`: (target + long scheduler output tokens) / episode wall time
- `arr_cycle_observation`: complete round-trip wall time from a Prefill decision to delivery of the next token for requests that were decoding at the decision
- `arr_pending_observation`: D-only interval from a Prefill decision to delivery of the already submitted pending decode token under the original overlap order
- `decode_priority_eager`: time spent inside the original result-processing path when the previous decode batch is delivered before the next permitted Prefill
- `p34_gpu`: per-batch CPU forward wall time and engine-stream CUDA Event duration; the two are separate measurements and are never added

原始事件、逐 Episode 指标、每组机制汇总与配对差异均在 `p34_analysis.json`；每 Episode 的紧凑表在 `p34_episodes.csv`。

## 图表

- [每 Episode 的目标最大内容输出间隔（重复中位数）](curves/target_max_gap.svg)
- [每 Episode 的长请求客户端 TTFT（重复中位数）](curves/long_ttft.svg)
- [每 Episode 的长请求平均 Prefill 分片大小（重复中位数）](curves/long_chunk_avg.svg)
- [每 Episode 的长请求 Prefill 分片数量（重复中位数）](curves/long_chunk_count.svg)
- [每 Episode 的目标请求级 Goodput（重复中位数）](curves/request_goodput.svg)
- [每 Episode 的 Episode 级聚合输出吞吐（重复中位数）](curves/aggregate_tps.svg)
