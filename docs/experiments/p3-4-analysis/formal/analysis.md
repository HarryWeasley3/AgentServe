# P3.4 Adaptive Round Robin 与 Decode 优先交付分析

- phase: `formal`
- runs: 12
- groups: A, B, C, D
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
| A | round_robin | False | 49.739 (47.704..53.525) | 0.500 (0.300..0.700) | 27.017 (15.960..40.480) | 272.095 (267.369..277.824) | 246.990 (237.270..254.293) | 54.458 (53.616..58.281) |
| B | round_robin | True | 61.086 (60.120..62.303) | 0.000 (0.000..0.000) | 0.000 (0.000..0.000) | 299.141 (294.074..317.868) | 272.218 (265.073..278.750) | 55.712 (53.041..56.682) |
| C | adaptive_round_robin | True | 62.132 (59.872..64.353) | 0.200 (0.100..0.400) | 10.666 (4.732..21.876) | 433.550 (386.458..873.898) | 410.084 (351.198..839.899) | 53.751 (47.688..55.120) |
| D | adaptive_round_robin | False | 59.757 (58.759..66.080) | 0.200 (0.100..0.300) | 10.675 (4.772..16.068) | 460.643 (407.036..926.264) | 426.163 (373.097..904.550) | 53.794 (48.094..53.980) |

## 每 Repeat 的请求级表现

| group | repeat | target max gap median (ms) | target max gap worst (ms) | pass rate | request goodput | long TTFT (ms) | aggregate TPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0 | 47.704 | 56.370 | 0.700 | 40.480 | 267.369 | 58.281 |
| A | 1 | 49.739 | 68.030 | 0.500 | 27.017 | 272.095 | 54.458 |
| A | 2 | 53.525 | 60.093 | 0.300 | 15.960 | 277.824 | 53.616 |
| B | 0 | 62.303 | 73.038 | 0.000 | 0.000 | 317.868 | 53.041 |
| B | 1 | 60.120 | 76.605 | 0.000 | 0.000 | 299.141 | 55.712 |
| B | 2 | 61.086 | 74.469 | 0.000 | 0.000 | 294.074 | 56.682 |
| C | 0 | 59.872 | 152.833 | 0.200 | 10.666 | 433.550 | 53.751 |
| C | 1 | 62.132 | 157.762 | 0.400 | 21.876 | 386.458 | 55.120 |
| C | 2 | 64.353 | 136.414 | 0.100 | 4.732 | 873.898 | 47.688 |
| D | 0 | 66.080 | 150.765 | 0.100 | 4.772 | 926.264 | 48.094 |
| D | 1 | 58.759 | 144.346 | 0.200 | 10.675 | 460.643 | 53.794 |
| D | 2 | 59.757 | 112.459 | 0.300 | 16.068 | 407.036 | 53.980 |

## 配对差异（left - right；按 Repeat 配对后取中位数/范围）

| pair | label | target max gap | pass rate | request goodput | long TTFT | aggregate TPS |
| --- | --- | --- | --- | --- | --- | --- |
| B-A | decode_priority_at_rr | 10.381 (7.561..14.599) | -0.500 (-0.700..-0.300) | -27.017 (-40.480..-15.960) | 27.046 (16.249..50.499) | 1.254 (-5.241..3.066) |
| C-D | decode_priority_at_arr | 3.372 (-6.209..4.597) | 0.100 (-0.200..0.200) | 5.894 (-11.336..11.201) | -74.185 (-492.714..466.862) | 1.326 (-6.292..5.656) |
| D-A | arr_without_decode_priority | 9.020 (6.232..18.377) | -0.300 (-0.600..0.000) | -16.342 (-35.708..0.108) | 188.548 (129.211..658.895) | -0.664 (-10.187..0.364) |
| C-B | arr_with_decode_priority | 2.012 (-2.431..3.267) | 0.200 (0.100..0.400) | 10.666 (4.732..21.876) | 115.682 (87.317..579.824) | -0.592 (-8.994..0.710) |

## ARR 决策机制

| group | decisions | planned prefill/decode | reasons | chunk budgets | forced | explore | starvation | max streak | violations |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | 0 | {} | {} | {} | 0 | 0 | 0 | 0 | 0 |
| B | 0 | {} | {} | {} | 0 | 0 | 0 | 0 | 0 |
| C | 8162 | {'decode': 7704, 'idle': 36, 'prefill': 422} | {'cold_start_explore': 11, 'deadlines_fit': 353, 'no_decode': 39, 'no_prefill': 7211, 'no_slack': 140, 'nothing_runnable': 36, 'prefill_turn_complete': 353, 'starvation_guard': 19} | {'1024': 5, '128': 39, '2048': 59, '256': 116, '512': 51, '64': 152} | 30 | 11 | 19 | 8 | 0 |
| D | 8178 | {'decode': 7704, 'idle': 36, 'prefill': 438} | {'cold_start_explore': 7, 'deadlines_fit': 375, 'no_decode': 39, 'no_prefill': 7177, 'no_slack': 158, 'nothing_runnable': 36, 'prefill_turn_complete': 369, 'starvation_guard': 17} | {'1024': 7, '128': 33, '2048': 69, '256': 50, '512': 66, '64': 213} | 24 | 7 | 17 | 8 | 0 |

探索实际执行次数、候选观测来源与已观测/未观测候选数：

| group | explore actual | observed candidates | unobserved candidates | prediction sources |
| --- | ---: | ---: | ---: | --- |
| A | 0 | 0 | 0 | {} |
| B | 0 | 0 | 0 | {} |
| C | 11 | 2711 | 427 | {'borrow_lower_context': 604, 'exact': 1898, 'initial': 636} |
| D | 7 | 3095 | 247 | {'borrow_lower_context': 1146, 'exact': 1801, 'initial': 395} |

| group | evaluated decisions | pending-token deadlines | fallbacks |
| --- | ---: | ---: | ---: |
| A | 0 | 0 | 0 |
| B | 0 | 0 | 0 |
| C | 523 | 0 | 0 |
| D | 557 | 7668 | 0 |

## 预测误差与观测

| group | cycle valid/records | cycle MAE (ms) | cycle bias (ms) | cycle >5ms | pending valid/records | pending MAE (ms) | pending bias (ms) | eager count | eager p50 (ms) | eager→decision p50 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| A | 0/0 |  |  |  | 0/0 |  |  | 0 |  |  |
| B | 0/0 |  |  |  | 0/0 |  |  | 180 | 14.271 | 0.432 |
| C | 383/383 | 7.002 | 2.840 | 0.274 | 0/0 |  |  | 523 | 2.048 | 0.426 |
| D | 399/399 | 13.821 | 4.186 | 0.366 | 399/557 | 6.188 | -0.043 | 0 |  |  |

## CPU Forward 与 CUDA Event（分开统计，不能相加）

| group | category | CPU count | CPU p50 (ms) | CPU p95 (ms) | GPU count | GPU p50 (ms) | GPU p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | decode | 7704 | 10.463 | 26.523 | 7704 | 11.305 | 27.242 |
| A | prefill | 66 | 22.321 | 44.851 | 66 | 34.466 | 40.603 |
| A | prefill_skip | 165 | 14.982 | 33.020 | 165 | 35.647 | 45.472 |
| B | decode | 7704 | 10.630 | 24.570 | 7704 | 11.477 | 25.463 |
| B | prefill | 66 | 11.336 | 43.581 | 66 | 34.958 | 38.560 |
| B | prefill_skip | 165 | 10.948 | 23.605 | 165 | 34.832 | 44.247 |
| C | decode | 7704 | 10.756 | 24.950 | 7704 | 11.608 | 25.704 |
| C | prefill | 66 | 11.301 | 126.974 | 66 | 12.278 | 131.375 |
| C | prefill_skip | 356 | 11.030 | 25.210 | 356 | 21.960 | 38.721 |
| D | decode | 7704 | 10.738 | 24.886 | 7704 | 11.591 | 25.768 |
| D | prefill | 66 | 11.834 | 122.176 | 66 | 18.657 | 136.071 |
| D | prefill_skip | 372 | 11.039 | 23.933 | 372 | 13.594 | 40.700 |

## 正确性、缓存与配置

- base target correctness pass: True
- target client text mismatch episodes: []
- long client text mismatch episodes: ['1']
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
