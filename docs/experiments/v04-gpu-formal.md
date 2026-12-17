# V0.4 GPU 首次正式实验与根因线索（2026-12-17）

## 1. 运行与版本

- 运行日期：2026-12-17（Asia/Shanghai）
- 执行提交：`592ad57fd2e6acf33a4323145475abf447e4bd34`
- 审核后的分析门禁修订提交：`9ea7a0db90bac4b502baffde8784740b64e40e11`
- 服务器：`ubuntu-ESC4000-E10`，RTX 4090 24GB，驱动 550.144.03
- GPU：GPU2 `GPU-ff2cb6ea-59ac-f3f4-b959-4e25b48156d0`
- 模型：Qwen/Qwen3-0.6B，修订 `c1899de289a04d12100db370d81485cdf75e47ca`
- Mini-SGLang：`9a91cfafe754aa85daee49998176275667eb58f2`
- 固定服务配置：BF16、TP=1、FlashInfer、page_size=1、num_pages=16384、max_seq_len_override=4096、max_prefill_length=2048、max_running_requests=8、CUDA Graph 关闭、radix cache。4096 偏离沿用既有批准。

首次 pilot 曾因首请求在默认 FlashInfer 缓存中重新 JIT 编译而在 120 秒 warmup 超时；在启动环境显式传入已验证的 `TVM_FFI_CACHE_DIR` 与 `FLASHINFER_WORKSPACE_BASE` 后，pilot 的 shared/split 两个运行通过。正式运行随后执行 18 个 item（6 个 `long_inputs=0` 负对照、12 个 `long_inputs=1`，`repeat=3`、`patterns=midstream,head`）；全部 `status=done`，清理释放、无污染、无坏 JSON。18 个运行的引擎 target token ID 序列完全一致。

按用户 2026-12-17 的明确指示，服务器使用一次性运行期 wrapper 忽略 `gpustat` 的 Xorg 显示进程和上一轮结束后的短时利用率尾值；wrapper 保留 `nvidia-smi` 计算进程为空、显存阈值、UUID、单卡可见性与 BF16 检查，未修改当时已审核的仓库源码。结果目录的 `preflight_exemption.json` 保留豁免记录。

## 2. 输出等价门禁与审核

原始正式结果的 `gates_ok=false`。唯一失败是 `split:long1:midstream` 的客户端可见目标输出：三次重复中两次收到 11 个内容 chunk（`steps_delta=-1`），一次收到 12 个内容 chunk（`steps_delta=0`）；18 个运行的 scheduler target token ID 序列均为：

`151667,198,32313,11,279,1196,6801,264,2805,1140,315,22670`

差异来自既有 overlap 收尾时 SSE 少收最后一个 ack，而不是模型生成结果不同。第一次 Codex 审核要求修改，随后按审核意见把组内/跨拓扑输出等价改为以 scheduler target token ID 序列为主判据，并只允许有 scheduler 证据的末尾一个客户端 ack 缺失、可见文本为严格前缀；完整第 12 个 chunk、TPOT 与最大间隔均保留。新增回归测试后，后续审核通过，无剩余阻断项。

- 原始正式结果：`results/v04-gpu-e2e-formal-20261217T034820Z`（原始 `gates_ok=false` 保留）
- 独立修订分析：`results/v04-gpu-e2e-formal-20261217T034820Z-reanalysis-20261217`（`gates_ok=true`，无需重跑 GPU）
- 审核材料与对话：`.local/codex-review/v04-gpu-formal-20261217/`
- 测试：输出等价门禁审核提交 `9ea7a0d` 时 V0.4 专用 78 项通过、`PYTHONUTF8=1` 全量 322 项通过（9 项跳过）；随后单独提交的预检移除提交 `2cb30e5` 为专用 74 项、全量 320 项通过（9 项跳过）

## 3. 正式运行性能摘要

以下为修订前后一致的分组中位数，单位为 ms；这些数字来自单卡、两个并发请求、固定 4096 配置的局部窗口，不等同于高并发或生产吞吐。

| 组 | 有效重复 | 目标 first_content p50 | TPOT p50 | max_gap p50 |
| --- | ---: | ---: | ---: | ---: |
| shared long0 negative_control | 3 | 21.33 | 6.56 | - |
| split long0 negative_control | 3 | 20.44 | 6.60 | - |
| shared long1 midstream | 3 | 47.89 | 9.83 | 35.09 |
| split long1 midstream | 3 | 45.31 | 9.93 | 34.37 |
| shared long1 head | 3 | 58.19 | 6.52 | 6.97 |
| split long1 head | 3 | 59.03 | 6.64 | 7.79 |

负对照与 Midstream 的 target 发送时间、线程结构不同；Midstream 的长输入在目标请求开始后约 60 ms 才发送，而目标首内容约 46–48 ms 已返回。因此表中的 Midstream 与负对照首内容差不能归因于长输入，需在下一轮通过相同时间/线程结构修正。正式最大间隔本身不能区分多次卡顿。

## 4. 事后探索性发现：两次不同的卡顿

这一节是 2026-12-17 正式实验后的逐 token 探索性分析，不是原预注册主要指标，也不改变输出等价门禁的审核结论。

### 4.1 逐 token 交付间隔

Shared R0 的目标客户端相邻内容交付间隔为：

`6.34, 7.45, 28.61, 0.25, 0.24, 0.26, 3.71, 9.78, 35.09, 6.58 ms`

Split R0 为：

`7.17, 6.67, 6.86, 6.73, 6.64, 6.68, 6.55, 10.83, 34.37, 7.09 ms`

在 Midstream 的三轮重复中，Shared 都出现一次较早的约 25–29 ms 卡顿，并都出现第二次约 33–36 ms 卡顿；Split 没有前一次卡顿，但仍有第二次卡顿。原来只取最大交付间隔，因而只保留了第二次卡顿。

| 运行 | 第一次明显卡顿 | 第二次明显卡顿 |
| --- | ---: | ---: |
| Shared R0 | 28.61 ms | 35.09 ms |
| Shared R1 | 28.46 ms | 33.79 ms |
| Shared R2 | 25.66 ms | 35.80 ms |
| Split R0 | 无明显卡顿 | 34.37 ms |
| Split R1 | 无明显卡顿 | 31.98 ms |
| Split R2 | 无明显卡顿 | 35.25 ms |

### 4.2 第一次卡顿的阶段性证据

在 Shared R0 的 `workers/worker_shared_detok_0.jsonl` 中，约 24.88 ms 的长输入 Encode 与目标 detokenizer 处理重叠；目标端相邻交付间隔约 28.61 ms，而对应的 scheduler token 发送间隔仅约 6.88 ms。Shared 其余两轮出现同类关系；Split 中 tokenizer 与 detokenizer 分属不同 worker，第一次卡顿未出现。这构成“共享 tokenizer/detokenizer worker 的长输入 encode 阻塞输出处理”的强观察性证据，但仍需受控的 tokenizer-only 实验确认。

### 4.3 第二次卡顿的阶段性证据

六次 Midstream 运行的 scheduler 自身最大 target token 发送间隔约为 30.7–35.4 ms，与客户端最大交付间隔接近；长请求实际为 3035 token，匹配 6 token 前缀后剩余 3029 token，被分成 2048 与 981 两块 Prefill。调度器采用 Prefill 优先：

```python
batch = (
    self.prefill_manager.schedule_next_batch(self.prefill_budget)
    or self.decode_manager.schedule_next_batch()
)
```

目前只能说明第二次停顿已经在引擎侧发生，并且与长请求 Prefill 处理时间重合；尚不能把全部约 35 ms 归因于 GPU Prefill 计算，需要继续拆分调度、forward、同步与 overlap 收尾开销。

### 4.4 负对照混杂与指标问题

- 无长输入组在预热结束后立即发送目标请求；Midstream 组在约 150 ms 后启动双线程定时发送，线程结构和发送方式也不同。下一轮负对照必须使用相同等待时间、线程结构、请求发送方式和预热状态；Midstream 首内容差异不能直接用于因果归因。
- 逐 token 分析应统一目标 token 视界（例如前 11 个内容 chunk），或显式标注 11/12 chunk 的末尾 ack 缺失，否则对变化 N 的求和会产生偏差。
- 后续打算加入的流式卡顿指标需要预注册阈值。一个候选定义为

  \[
  S_\tau = \sum_{i=2}^{N}\max(0,\Delta t_i-\tau)
  \]

  其中 \(\Delta t_i\) 是相邻有效内容交付间隔，\(\tau\) 是允许间隔。阈值必须在下一轮实验前固定，并同时报告多个阈值/灵敏度，不能事后挑选对 Split 有利的数值。

### 4.5 负对照修正后的短期 pilot（2026-12-17）

在根因准备审核通过后，按审核建议执行了 `--pilot --only-long-inputs both --patterns midstream`，使用修正后的负对照路径。结果目录为 `results/v04-gpu-e2e-negctl-pilot-20261217T045153Z`；4 个 item 全部 `status=done`、`gates_ok=true`、无坏 JSON 和清理失败。

| 组 | 目标 first_content p50 | TPOT p50 | max_gap p50 |
| --- | ---: | ---: | ---: |
| shared long0 negative_control | 45.17 ms | 6.97 ms | - |
| split long0 negative_control | 45.30 ms | 6.63 ms | - |
| shared long1 midstream | 46.53 ms | 11.36 ms | 34.97 ms |
| split long1 midstream | 47.49 ms | 9.89 ms | 34.43 ms |

负对照与 Midstream 的首内容时延已收敛到约 45–47 ms；此前正式数据中约 20 ms 对 46–48 ms 的差异不能归因于长输入。Shared 的 Midstream 目标逐 token 间隔仍出现第一次约 20 ms 卡顿，随后第二次约 35 ms；Split 仍有第二次约 34 ms 卡顿但没有第一次。该 pilot 只用于验证负对照修正，不代表完整 A/B/C/D 根因实验已经完成。

## 5. 下一步（暂不开发优化算法）

1. 补齐正式实验记录、78/322 测试记录与逐 token 分析（本文档及进度文档）。
2. 修正负对照的时间、线程和发送结构，增加同等待时间的 sham/no-long 对照；对齐目标 Decode 进度触发而非固定墙钟偏移。
3. 用受控 A/B/C/D 矩阵分离 CPU 分词与 GPU Prefill 干扰：A 无分词无 Prefill，B 仅真实分词、不入调度器，C 预分词后直接注入相同 token ID 的 Prefill，D 完整路径；B/C 需要保持同一 tokenizer worker/前缀缓存/分页状态，并作为诊断路径而非生产调度改动。每组测试 Shared/Split。
4. 根据归因结果，再决定是否研究 Prefill chunk、Prefill/Decode 交替或延迟感知调度。当前不把 Split 当作最终解决方案，也不放弃 Shared tokenizer 线索。

以上第 4 节属于事后探索性发现，正式结论仍需新协议、独立审核和新的 GPU 实验确认。
