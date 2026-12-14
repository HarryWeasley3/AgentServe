# V0.2 跨档位输出一致性

贪心解码下同一 prompt 在不同缓存/调度档位应生成相同 token 序列。表内为与基线档位逐请求比较的结果（只统计非预热请求）；基础场景以 radix 为基线，S3-reuse 等只在复用档位出现的场景以 reuse-radix 为基线。末尾一列统计同一档位内重复出现的 prompt 是否得到不同输出。

- 结果目录：`v02-server-20261214T094020Z-e8c9dfbc`
- 档位：reuse-naive, reuse-radix

## S3-reuse（基线：reuse-radix）

| 档位 | 请求数 | 错误数 | 比较数 | 文本一致 | 文本一致率 | token 数一致 | 重复 prompt 不一致 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reuse-naive | 26 | 0 | 8 | 4 | 0.5 | 1.0 | 0 |
| reuse-radix | 26 | 0 | - | - | - | - | 4 |
