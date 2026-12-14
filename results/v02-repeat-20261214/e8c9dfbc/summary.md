# V0.2 实验结果汇总（自动生成）

- 提交：`b8fec768192f1c17dd6a73bed24d8b98a9d41b7f`
- GPU UUID：`GPU-e4bfc7c6-f546-475b-0999-58541c9b1004`
- 显卡：NVIDIA GeForce RTX 4090，驱动 550.144.03，启动前整卡已用 15 MiB / 24564 MiB
- 汇总时间：2026-12-14T09:42:38Z（UTC）

## 档位 reuse-naive

- 页数 16384，页大小 1，max_seq_len 2560，max_running 8，cache_type naive，KV 池 1792.0 MiB（114688 B/token）
- 服务端窗口 21.948 s，idle 占比 0.0686，prefill 批 26，decode 批 1526，淘汰次数 0
- decode 步间隔 p50/p95：7.116/9.111 ms；被 prefill 打断的 decode 间隔占比 0.0164（25/1525）
- 显存占用 p50/p95/max：3628.0/3680.0/3680.0 MiB；GPU 利用率均值 8.592%，p95 32.0%（179 个样本）

### reuse-naive / S3-reuse

- 请求 26（可用 24，失败 0），服务端窗口 13.955 s
- 客户端 TTFT p50/p95/p99：58.611/69.945/75.147 ms；TPOT p50/p95/p99：7.117/7.703/7.765 ms
- 吞吐：输入 1774.8 tok/s，输出 108.3 tok/s，1.72 req/s
- 引擎侧：排队等待 p50/p95 4.279/7.146 ms，调度到首 token p50/p95 28.578/42.526 ms，命中 token 占比 0.0
- token 步数（引擎-客户端）均值 1.0、范围 1..1，不一致 26 个（引擎 token 1552 个）

## 档位 reuse-radix

- 页数 16384，页大小 1，max_seq_len 2560，max_running 8，cache_type radix，KV 池 1792.0 MiB（114688 B/token）
- 服务端窗口 25.504 s，idle 占比 0.0622，prefill 批 26，decode 批 1526，淘汰次数 0
- decode 步间隔 p50/p95：8.5/20.486 ms；被 prefill 打断的 decode 间隔占比 0.0164（25/1525）
- 显存占用 p50/p95/max：3628.0/3680.0/3680.0 MiB；GPU 利用率均值 8.044%，p95 30.0%（183 个样本）

### reuse-radix / S3-reuse

- 请求 26（可用 24，失败 0），服务端窗口 18.213 s
- 客户端 TTFT p50/p95/p99：67.0/86.966/91.787 ms；TPOT p50/p95/p99：8.911/15.93/19.735 ms
- 吞吐：输入 1359.9 tok/s，输出 83.0 tok/s，1.318 req/s
- 引擎侧：排队等待 p50/p95 6.26/11.211 ms，调度到首 token p50/p95 31.374/44.318 ms，命中 token 占比 0.6532
- token 步数（引擎-客户端）均值 1.0、范围 1..1，不一致 26 个（引擎 token 1552 个）

