# V0.2 实验结果汇总（自动生成）

- 提交：`b8fec768192f1c17dd6a73bed24d8b98a9d41b7f`
- GPU UUID：`GPU-e4bfc7c6-f546-475b-0999-58541c9b1004`
- 显卡：NVIDIA GeForce RTX 4090，驱动 550.144.03，启动前整卡已用 15 MiB / 24564 MiB
- 汇总时间：2026-12-14T09:37:51Z（UTC）

## 档位 reuse-naive

- 页数 16384，页大小 1，max_seq_len 2560，max_running 8，cache_type naive，KV 池 1792.0 MiB（114688 B/token）
- 服务端窗口 41.921 s，idle 占比 0.1246，prefill 批 26，decode 批 1526，淘汰次数 0
- decode 步间隔 p50/p95：7.519/13.659 ms；被 prefill 打断的 decode 间隔占比 0.0164（25/1525）
- 显存占用 p50/p95/max：3628.0/3680.0/3680.0 MiB；GPU 利用率均值 5.112%，p95 28.2%（457 个样本）

### reuse-naive / S3-reuse

- 请求 26（可用 24，失败 0），服务端窗口 19.077 s
- 客户端 TTFT p50/p95/p99：75.737/190.822/192.605 ms；TPOT p50/p95/p99：7.795/11.207/12.049 ms
- 吞吐：输入 1298.3 tok/s，输出 79.3 tok/s，1.258 req/s
- 引擎侧：排队等待 p50/p95 5.825/21.52 ms，调度到首 token p50/p95 38.014/85.959 ms，命中 token 占比 0.0
- token 步数（引擎-客户端）均值 1.0、范围 1..1，不一致 26 个（引擎 token 1552 个）

## 档位 reuse-radix

- 页数 16384，页大小 1，max_seq_len 2560，max_running 8，cache_type radix，KV 池 1792.0 MiB（114688 B/token）
- 服务端窗口 87.88 s，idle 占比 0.1691，prefill 批 26，decode 批 1526，淘汰次数 0
- decode 步间隔 p50/p95：12.583/49.229 ms；被 prefill 打断的 decode 间隔占比 0.0164（25/1525）
- 显存占用 p50/p95/max：1916.0/3680.0/3680.0 MiB；GPU 利用率均值 2.882%，p95 21.0%（1018 个样本）

### reuse-radix / S3-reuse

- 请求 26（可用 24，失败 0），服务端窗口 41.495 s
- 客户端 TTFT p50/p95/p99：288.726/365.734/413.532 ms；TPOT p50/p95/p99：13.464/22.876/46.125 ms
- 吞吐：输入 596.9 tok/s，输出 36.4 tok/s，0.578 req/s
- 引擎侧：排队等待 p50/p95 24.611/37.116 ms，调度到首 token p50/p95 106.034/141.652 ms，命中 token 占比 0.6532
- token 步数（引擎-客户端）均值 1.0、范围 1..1，不一致 26 个（引擎 token 1552 个）

