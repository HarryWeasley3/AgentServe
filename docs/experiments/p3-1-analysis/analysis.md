# P3.1 连续服务在线成本学习分析摘要

- phase: `formal`
- runs: 16
- 每重复 Episode 数: [30]

## 正确性摘要

- target correctness pass: True
- target client text mismatch episodes: []
- long client text mismatch episodes: ['1', '13', '15', '19', '20', '24', '26', '28']
- target scheduler token-ID mismatch episodes: []
- target scheduler token-shortfall episodes: []
- cleanup released: {'released': 16, 'total': 16}
- validation errors: 0
- warnings: 0

目标 scheduler token shortfall / target scheduler token 序列 mismatch 是正确性失败，不再用目标客户端文本相同来放行；第一次 Pilot 的 B 组在第二个 token 位置缺少 `2326`，原因未确定，保留为失败。最终正式运行目标 token/文本一致。长请求 1 Token 的客户端文本差异单列，可能与 BF16 数值路径有关，现有证据不能独立确认。

## Phase 窗口汇总（每个 Repeat 内求值，再跨 Repeat 取中位数/范围）

| group | period | prefill MAE | decode MAE | exact | low5 | target max | long TTFT | request goodput | aggregate TPS | prefill entries |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | initial | 4.1811 (3.1413..4.7648) | 2.0311 (1.5226..3.0569) | 0.9522 (0.9515..0.9536) | 0.0607 (0.0326..0.1327) | 50.0475 (46.7480..64.0547) | 325.7766 (296.1937..362.4969) | 22.8966 (0.0000..45.6659) | 56.7336 (50.4021..58.2750) | 8.5000 (8.0000..9.0000) |
| A | learning | 3.9058 (3.4466..4.3917) | 2.0026 (1.5196..2.2012) | 0.9531 (0.9515..0.9534) | 0.0565 (0.0357..0.0765) | 49.3836 (47.8092..50.2096) | 316.0561 (277.5103..330.7321) | 33.4457 (21.0361..52.6969) | 56.1801 (53.0028..59.0113) | 9.0000 (8.0000..9.0000) |
| A | late | 3.8879 (3.7026..4.6143) | 1.7222 (1.4330..2.3376) | 0.9516 (0.9499..0.9529) | 0.0483 (0.0474..0.0793) | 52.7846 (48.6180..54.8800) | 304.0035 (296.7758..336.8444) | 21.8669 (15.7676..41.8307) | 57.1525 (53.8679..59.5924) | 7.5000 (7.0000..12.0000) |
| B | initial | 2.4299 (1.8759..3.4957) | 1.9124 (1.3984..2.3814) | 0.9736 (0.9723..0.9768) | 0.0544 (0.0427..0.0684) | 50.9791 (42.7327..61.4589) | 372.0824 (315.4964..420.2616) | 16.3197 (0.0000..33.5031) | 56.3313 (54.0456..61.6556) | 14.5000 (12.0000..17.0000) |
| B | learning | 1.9311 (1.4664..2.5030) | 2.2581 (1.1424..2.5240) | 0.9824 (0.9814..0.9828) | 0.0553 (0.0250..0.0839) | 54.2690 (45.7235..65.8161) | 370.4084 (334.0032..475.0784) | 22.7032 (15.5212..45.7235) | 55.9279 (52.1432..62.1197) | 22.5000 (14.0000..25.0000) |
| B | late | 2.7902 (2.1577..3.0101) | 2.2910 (1.8978..2.3618) | 0.9836 (0.9828..0.9841) | 0.0658 (0.0483..0.0841) | 55.6956 (50.7232..60.9262) | 353.9064 (333.9559..397.0258) | 18.4135 (3.4123..26.1174) | 55.7583 (51.5856..56.4048) | 27.0000 (17.0000..30.0000) |
| C | initial | 3.2163 (2.0532..4.6044) | 2.6896 (1.6677..3.5633) | 0.9828 (0.9799..0.9863) | 0.0928 (0.0493..0.1465) | 55.0520 (46.8992..56.9074) | 334.2708 (282.4382..368.0968) | 9.9223 (0.0000..55.8138) | 53.2071 (49.8383..57.3464) | 18.0000 (14.0000..23.0000) |
| C | learning | 2.3640 (1.8700..3.8695) | 1.9206 (1.6765..2.7456) | 0.9968 (0.9955..0.9981) | 0.0635 (0.0497..0.1052) | 57.1671 (50.1409..58.9920) | 320.3963 (302.9620..351.3689) | 15.7582 (11.0789..29.5218) | 56.1737 (51.1494..59.5067) | 26.5000 (26.0000..28.0000) |
| C | late | 1.9611 (1.6780..3.0342) | 1.5490 (1.0923..2.3981) | 0.9996 (0.9993..1.0000) | 0.0488 (0.0253..0.0844) | 55.1967 (50.1914..62.4625) | 334.4758 (324.9418..380.0447) | 20.8218 (7.2882..28.3160) | 57.9550 (55.0900..61.1531) | 28.0000 (28.0000..29.0000) |
| D | initial |  |  |  |  | 50.3858 (48.1511..53.1538) | 269.7809 (259.1216..288.7636) | 28.8840 (12.6771..50.7608) | 61.2225 (57.7089..63.9487) |  |
| D | learning |  |  |  |  | 49.5929 (46.2954..52.7517) | 268.0418 (262.6388..273.9744) | 35.2937 (16.4908..55.4765) | 59.4867 (55.4004..62.1240) |  |
| D | late |  |  |  |  | 48.8129 (48.0213..56.1679) | 268.5120 (265.0342..281.5888) | 34.9765 (3.2814..40.6316) | 61.0809 (49.6078..63.8621) |  |

## 配对差异（left - right；每个周期按 repeat 配对后取中位数/范围）

| pair | period | prefill MAE | decode MAE | target max | long TTFT | request goodput | aggregate TPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A-B | initial | 1.4953 (0.4770..2.5693) | 0.1187 (-0.8588..1.6586) | 1.4882 (-2.2437..4.0153) | -62.3718 (-91.9359..47.0004) | 0.5949 (-10.3497..34.4764) | 1.5178 (-11.2536..1.9984) |
| A-B | learning | 2.0170 (0.9436..2.8405) | -0.2555 (-1.0044..1.0588) | -4.3859 (-18.0069..3.4870) | -53.8664 (-163.0208..-38.7902) | 4.5481 (-12.2985..37.1757) | -1.3539 (-5.9047..6.8682) |
| A-B | late | 1.0977 (0.6925..2.4566) | -0.4076 (-0.8652..0.0537) | -4.2388 (-6.0462..0.5503) | -48.6808 (-64.0610..-35.7450) | 10.3856 (-7.3262..21.5304) | 2.2177 (0.4109..3.4119) |
| B-C | initial | -0.3708 (-2.7285..0.6111) | -0.6200 (-2.1650..0.3992) | 0.4104 (-13.1330..4.5515) | 46.8149 (-18.6449..85.8613) | 5.7478 (-44.6243..23.6130) | 3.2864 (-3.3008..11.4929) |
| B-C | learning | -0.4752 (-2.3183..0.6330) | 0.3376 (-1.6032..0.8475) | -2.3048 (-8.7918..10.0117) | 60.3177 (10.4299..123.7094) | 10.0710 (-1.8097..16.2017) | -1.7398 (-4.3755..10.9703) |
| B-C | late | 0.9173 (-0.8765..1.1557) | 0.5418 (-0.0363..1.2058) | 0.0899 (-9.7104..9.5239) | 9.8115 (-13.3476..58.5812) | -6.0570 (-13.4511..14.6740) | -2.3632 (-9.0199..1.1003) |
| C-D | initial |  |  | 3.2670 (-2.4145..7.7146) | 64.4899 (-6.3253..108.9752) | -12.8133 (-40.8707..20.9497) | -7.0411 (-14.1104..-2.3110) |
| C-D | learning |  |  | 5.9624 (3.8455..9.4641) | 50.7810 (40.3233..80.5414) | -22.4268 (-29.3940..3.8098) | -3.4001 (-4.2510..-2.4431) |
| C-D | late |  |  | 3.1021 (1.7016..13.3264) | 61.1643 (56.5404..111.4221) | -10.2512 (-28.8701..12.7543) | -2.9594 (-8.5576..10.9977) |

## 每个 Repeat 的请求级 Goodput

| group | repeat | request goodput | token goodput | request pass | aggregate TPS |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 26.3127 | 56.2075 | 0.4667 | 56.8266 |
| B | 0 | 33.8010 | 56.0919 | 0.6000 | 56.7768 |
| C | 0 | 23.9045 | 54.8037 | 0.4333 | 55.5969 |
| D | 0 | 43.9556 | 62.6870 | 0.7000 | 63.2862 |
| B | 1 | 13.6435 | 57.8989 | 0.2333 | 58.9308 |
| C | 1 | 22.0302 | 54.7228 | 0.4000 | 55.5075 |
| D | 1 | 29.1061 | 58.0296 | 0.5000 | 58.6688 |
| A | 1 | 18.7636 | 55.8639 | 0.3333 | 56.7322 |
| C | 2 | 11.5866 | 57.5164 | 0.2000 | 58.3873 |
| D | 2 | 16.1701 | 53.4777 | 0.3000 | 54.3232 |
| A | 2 | 21.3950 | 53.1449 | 0.4000 | 53.9070 |
| B | 2 | 13.9844 | 51.8794 | 0.2667 | 52.8528 |
| D | 3 | 33.9330 | 59.7488 | 0.5667 | 60.3515 |
| A | 3 | 46.0347 | 57.4983 | 0.8000 | 57.9947 |
| B | 3 | 17.9905 | 53.4140 | 0.3333 | 54.3947 |
| C | 3 | 16.5953 | 54.8622 | 0.3000 | 55.7516 |

## 图表

- [prefill_mae.svg](curves/prefill_mae.svg)
- [decode_mae.svg](curves/decode_mae.svg)
- [exact_rate.svg](curves/exact_rate.svg)
- [low5_rate.svg](curves/low5_rate.svg)
- [target_max_gap.svg](curves/target_max_gap.svg)
- [long_ttft.svg](curves/long_ttft.svg)
- [avg_chunk_tokens.svg](curves/avg_chunk_tokens.svg)
- [chunk_count.svg](curves/chunk_count.svg)
- [request_goodput.svg](curves/request_goodput.svg)
- [trigger_delay.svg](curves/trigger_delay.svg)
- [target_progress.svg](curves/target_progress.svg)

## 定义

- `target_client_itl`: seconds between consecutive client content chunks
- `target_engine_itl`: time between consecutive scheduler token events for the target uid
- `long_window`: target intervals overlapping the long request's client start-to-end window
- `request_level_slo_goodput_tps`: over the stated window, target content tokens from episodes with zero client-content ITL > SLO divided by the sum of all target client E2E seconds in that window; failing requests contribute zero tokens but their service time remains in the denominator
- `token_level_goodput_tps`: target content tokens not following an SLO-violating interval divided by the sum of target client E2E seconds
- `aggregate_output_tps`: (target scheduler output tokens + long output tokens) divided by the episode wall time from target request start to the later of the two client completions
- `prefill_prediction`: decision prediction when the scheduling decision recorded one, otherwise the pre-execution batch prediction; source and available history are recorded at that moment
- `decode_prediction`: pre-execution batch prediction; decode batches generally do not have a separate plan prediction
- `residual`: actual_ms - predicted_ms; positive means underestimation
- `low_estimate`: residual > 5 ms

成本表、每 Episode 原始指标、每决策候选和 reset 证据均在 `analysis.json` 与原始 `scheduler.jsonl` / `episodes.jsonl` 中。
