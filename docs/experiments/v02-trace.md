# Mooncake Trace 适配与 CPU 验证（2026-12）

`PROJECT_SPEC.md` 第 5.2 节要求：优先核查 Mooncake 轨迹的原始字段、数据规模与授权，再决定适配方式；若公开数据只有长度、时间戳和匿名哈希，就构造匹配其统计特征的合成 Token，并记录重建方式、长度缩放、采样规则与偏差。本文记录 V0.2 里实际完成的工作：数据来源与核验、字段结构、统计结果、Token 重建方法、CPU 实测偏差，以及还没有做的 GPU 回放。运行在共享服务器上、只用 CPU 与 Python 标准库（下载与重建），不占用任何 GPU 资源。

## 1. 数据来源与核验

使用的是 Mooncake 仓库 `FAST25-release/traces/` 目录下、固定 commit `3cca71daccf2` 的 `conversation_trace.jsonl`。文件 12,031 条记录、4,656,276 字节，SHA256 为 `b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df`；同目录的 `toolagent_trace.jsonl`（23,608 条）与 `synthetic_trace.jsonl`（3,993 条）也在代码里登记了相同的固定 SHA256，但本轮只实际运行了 conversation 一份。数据以 Apache-2.0 许可发布，仓库里只保存下载地址、校验和与统计结果，原始 4.6 MB jsonl 不进入 Git。

下载与校验发生在 2026-12-14，实验机通过 HTTPS 直接访问 `raw.githubusercontent.com` 成功，下载后由脚本用固定 SHA256 校验，`docs/experiments/v02-trace.md` 对应的 `trace.json` 里同时记录了 `url`、`commit` 与校验和，便于任何人重复核验。三份文件的字段结构完全一致，只有记录数不同。

## 2. 字段结构与不变式

每条记录只有四个字段：`timestamp`（毫秒，一条请求的到达时间）、`input_length`（输入 token 数）、`output_length`（输出 token 数）、`hash_ids`（该请求输入前缀的块级哈希列表）。没有 chat_id、parent_chat_id、turn，也没有任何文本内容。`hash_ids` 是 512 token 块的"当前块 + 全部前序块"的累积哈希：若一个请求的输入包含 N 个块，`hash_ids` 长度为 N，第 i 个元素表示"前 i+1 个块的累积哈希"。因此两个请求只要前缀块序列相同，它们的 `hash_ids` 就有公共前缀，可以据此判断块级前缀共享；但无法从中还原真实 token，也无法直接得到会话结构。

脚本对全部 12,031 条记录校验了不变式 `len(hash_ids) == ceil(input_length / 512)`，违例数为 0。这个不变式是后续所有块级共享统计的基础：如果公开数据在某个版本上违反它，脚本会显式报错并停止，而不是悄悄算出一个错误的前缀共享率。

## 3. 统计结果

| 指标 | conversation_trace |
| --- | --- |
| 记录数 | 12,031 |
| 总输入 token | 144,793,823 |
| 总块数 / 命中块数 | 288,500 / 105,710 |
| 块级前缀复用率 | 36.64% |
| Token 级前缀复用率 | 37.36% |
| 输入长度 mean / p50 / p90 / p99 / max | 12,035 / 6,909 / 27,367 / 85,400 / 126,195 |
| 输出长度 mean / p50 / p90 / p99 / max | 342.6 / 350 / 597 / 1,118 / 2,000 |
| 时间跨度 / 唯一时间戳 | 3,537 s / 1,180 |

时间戳有一个必须记录的特点：`timestamp % 1000` 的分布集中在 0（8,492 次）和 999（3,494 次）两个桶上，说明原始时间被量化到约 3 秒的粒度，毫秒级的到达分布无法恢复。Token 级复用率（37.36%）与块级复用率（36.64%）相差不到 1 个百分点，是因为长度不是 512 整数倍时最后一个块只共享一部分 token。

## 4. Token 重建方法与实测偏差

公开数据没有真实 token，所以回放时必须重建。`scripts/v02_trace.py` 的做法是：对每个 `hash_id` 用确定性随机数（`random.Random(seed * 1_000_003 + hash_id)`）生成 512 个落在 Qwen3 词表内的 token id，同一个 `hash_id` 在任何请求里都映射为同一段 token；然后从第一个块开始按 `hash_ids` 顺序拼接、截断到 `input_length`，用 tokenizer 解码成文本，走与真实服务完全一致的 chat template，再编码回 token。这样"块级共享"就变成了"token 级共享"，且共享边界不会被随机内容破坏。

在 200 条抽样（`max_input=8192`，seed 7）上实测：重建后的 prompt 经 chat template 编码，平均长度比目标多 194.5 个 token（最小 43、最大 462），这是系统提示、角色标记与特殊 token 带来的固定开销，需要在回放时从 `max_tokens` 里扣掉或显式接受总长度变长。共享前缀方面，19,900 对请求中"按块链应共享的前缀 token 数"与"重建后实际共享的公共前缀 token 数"完全相等（平均 512.7 vs 512.7，偏差均值 0、最大 0），说明重建方法在块边界上不引入任何额外偏差；偏差只出现在模板与长度截断处。

## 5. 回放方案

`plan.json` 给出可直接回放的规格：抽样 200 条、按 `arrival_s = (timestamp - min_timestamp) / 1000 * scale` 做时间轴缩放（本轮 `scale=0.1`）、每条请求的 `messages` 是重建后的单轮 user 文本、`max_tokens` 取原始 `output_length`。采样规则是"先过滤 `input_length <= max_input`，再 `random.Random(seed).sample`，最后按 (timestamp, input_length) 排序"，规则本身写进 `trace.json` 的 `sampling` 字段，保证任何人用同样参数能得到同样的抽样。

回放只在 GPU 档位下才有意义：它把 trace 的到达模式、长度分布和前缀共享结构叠加到真实推理服务上。但由于 V0.2 本轮 GPU 实验因显卡被其他用户占用而未能执行（详见下文），回放这一环目前只有 CPU 侧的规格生成与偏差测量，没有 GPU 端到端数字。

## 6. 合规、偏差与未完成项

这份适配只能声称"复现统计结构"，不能声称"复现 Kimi 的生产性能"：token 内容由随机数重建、没有语义；时间戳只有约 3 秒粒度；块级前缀复用是结构估计而不是真实 KV Cache 命中率；conversation 与 toolagent 两份真实 trace 之间存在 91% 的记录重叠，本文只用了 conversation 一份，不把两份简单相加当作独立样本。原始数据不进入仓库，只保存下载地址、SHA256 与统计结果，符合 Apache-2.0 的署名与再分发要求。

未完成或待后续补充的内容包括：toolagent 与 synthetic 两份 trace 的统计没有运行；重建后的长度偏差目前只测了 200 条抽样而不是全量；GPU 端到端回放因为本轮显卡被其他用户占用而没有执行，等 GPU 空闲后作为 V0.2 的一个场景接入而不是重跑整套压力实验。这些在 `docs/progress.md` 的遗留问题里也会列出。

## 7. 复现命令

```bash
# 实验机，CPU 即可（不占用 GPU）
cd ~/projects/AgentServe
export HF_HOME=/home/lx/.cache/agentserve/hf-verified-c1899de2
.venv-v01/bin/python scripts/v02_trace.py \
    --out "$HOME/agentserve-runs/trace-20261214-raw" \
    --tokenizer /home/lx/.cache/agentserve/hf-verified-c1899de2/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
    --sample 200 --scale 0.1 --plan
```

输出 `trace.json`（下载来源、校验、统计、抽样规则、重建偏差）与 `plan.json`（回放规格）。本轮实测结果已回传并存放在本地 `results/trace-cpu-20261214-raw/`，回传后按 `scripts/workflow.py` 的 SHA256 规则核对过文件完整性。
