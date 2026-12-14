# Mooncake Trace 调研报告（2026-12）

调研日期：2026-12-14。调研人：AgentServe 项目只读调研（未修改仓库代码、未启动 GPU）。本文所有链接均为 2026-12-14 访问；凡标"实测"的结论均来自对官方文件的完整拉取后统计，凡标"推断"的均注明依据，无法核实的列入第 8 节待核实项。

## 1. 背景

AgentServe V0.2 需要把真实的多轮 Agent 推理负载适配成可复现的实验负载，用来研究 KV Cache 管理、前缀复用与 CPU 请求调度。社区里最常被引用的真实来源之一是 Mooncake 团队随 FAST'25 论文《Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving》公开的请求 Trace（下文简称 Mooncake Trace）。本报告核查三件事：这份数据能不能拿到、拿到后每个字段到底是什么含义、以及它在本项目里能支持什么实验、不能支持什么结论。调研结论直接决定 V0.2 是"回放真实 trace"，还是"只借用它的统计特征构造合成负载"。

## 2. 数据来源与版本

官方发布位置是 Mooncake 仓库的 FAST25-release 目录（不是论文附件）：https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release 。其中 `traces/` 存放三份可直接使用的 JSONL，另有 `arxiv-trace/mooncake_trace.jsonl`（arXiv 报告阶段的旧版单文件）和 `Mooncake-FAST25.pdf`（17 页终稿）。本次调研时仓库 `main` 指向 commit `1b2aa81935b4f14faf2e1121d3288da4c4be3034`（committer date 2026-12-14T04:15:20Z），而 `traces/` 目录最后一次变更是 commit `3cca71daccf2`（提交信息 "add FAST25 release"，2025-02-21T10:31:44Z），此后未再改动，因此下文所有哈希都固定在该 commit 上。

下载方式与日期：2026-12-14 通过 Python 3.13 的 `urllib` 直连 raw 地址逐文件完整下载并计算哈希，未使用 git clone、未使用代理。raw 地址形如 `https://raw.githubusercontent.com/kvcache-ai/Mooncake/3cca71daccf2/FAST25-release/traces/<file>`。

| 文件 | 大小（字节） | 样本数 | 时间跨度 | SHA256 | git blob SHA-1 |
|---|---|---|---|---|---|
| conversation_trace.jsonl | 3,029,533 | 12,031 | 3,536,999 ms（约 59 分钟） | b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df | 5a371794b81d7fc7487ec8a02a2c631bcc7fbdf8 |
| toolagent_trace.jsonl | 4,415,857 | 23,608 | 3,536,999 ms（约 59 分钟） | 48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71 | b765599d1e0828b37f68d481563c385d3c11de54 |
| synthetic_trace.jsonl | 1,136,313 | 3,993 | 1,022,025 ms（约 17 分钟） | bd070915a98fc0ed264d7cfef2ce746002eb3076a695ec31ba2674c0111ec131 | e4838049c0dcfc358a5f24ab08251279475cba94 |
| arxiv-trace/mooncake_trace.jsonl | 4,446,104 | 23,608 | 3,600,000 ms（60 分钟） | 本次未重复下载校验 | — |

校验方法：从 commit `3cca71daccf2` 的 raw 地址 GET 三份文件，HTTP 状态均为 200，`Content-Length` 与 GitHub contents API 报告的 `size` 完全一致；用 `sha1("blob <len>\0" + 内容)` 计算的 git blob SHA-1 与仓库对象值逐一吻合，说明拿到的字节确实属于该 commit。三份文件合计 8,581,703 字节（约 8.6 MB），远低于本地下载限制，可以一次性读入内存，无需断点续传，也无需写入磁盘。

复核记录：项目负责人于 2026-12-14 用独立脚本（本地 `.local/verify-trace.py`，不入库）重新下载三份文件，SHA256 与上表逐一相同，记录数分别为 12,031 / 23,608 / 3,993，时间跨度分别为 3,536,999 / 3,536,999 / 1,022,025 毫秒，与报告一致。该脚本同时核对了首条记录内容（`{"timestamp": 0, "input_length": 6758, "output_length": 500, "hash_ids": [0..13]}` 等），可作为原始数据的独立校验证据。

第三方镜像：HuggingFace 上的 `schideron/mooncake-traces`（https://huggingface.co/datasets/schideron/mooncake-traces ，license 标注 apache-2.0）把数据转成了 4 个 config 的 parquet。用 HF datasets-server 的 `first-rows` 接口核验（2026-12-14）：4 个 config 的列都只有 `timestamp`、`input_length`、`output_length`、`hash_ids` 四列；`conversation`/`toolagent` 首行与官方一致（input_length 6758），而 `mooncake` config 首行 input_length 为 6755，与 `arxiv-trace` 版本一致，说明该 config 对应的是旧版 trace。`synthetic` 首行 input_length 40160。该镜像可供 GitHub 不可达时备用，但上传者是个人账号，与 Moonshot 官方的实际关系未能核实，正式记录中应写成"第三方镜像，已按行数与首行抽样核对"。

ModelScope 未发现可信镜像：`https://modelscope.cn/api/v1/datasets/MoonshotAI/Mooncake-Trace` 与 `https://modelscope.cn/api/v1/datasets/kvcache-ai/Mooncake` 均返回 HTTP 404，站内数据集检索也未命中 Mooncake trace 条目（2026-12-14）。

## 3. 字段结构

三份 trace 每行都是一个只有四个字段的 JSON 对象，没有嵌套结构，也没有任何文本。

| 字段 | 类型 | 示例 | 含义 |
|---|---|---|---|
| timestamp | int（毫秒） | 27000 | 相对 trace 起点的请求到达时刻，取值从 0 到约 3.6×10^6 |
| input_length | int（token 数） | 6955 | 该请求 prompt 的 token 数，包含 system prompt 与已有对话历史 |
| output_length | int（token 数） | 52 | 该请求生成的 token 数 |
| hash_ids | list[int] | [46,47,…,57,2111,2112] | prompt 前缀块的累积哈希 ID 序列，块大小 512 token |

真实首条记录（conversation 文件）为：

```json
{"timestamp": 0, "input_length": 6758, "output_length": 500, "hash_ids": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]}
```

第二条记录为 `{"timestamp": 0, "input_length": 7322, "output_length": 490, "hash_ids": [0, 14, 15, …, 27]}`。两条请求在同一毫秒到达、只共享 0 号一个块，说明同一时刻的两条请求除一个约 512 token 的公共前导（大致对应 system prompt）之外并不共享前缀。README 中的示例记录是 `{"timestamp": 27000, "input_length": 6955, "output_length": 52, "hash_ids": [46, …, 57, 2111, 2112]}` 与 `{"timestamp": 30000, "input_length": 6472, "output_length": 26, "hash_ids": [46, …, 57, 2124]}`，用来演示"前 12 个 hash id 相同即前 12×512=6144 个 token 可复用"。

关于 hash_ids 的粒度，必须说清楚三点。第一，块大小是 512 token，哈希是"当前块 + 全部前序块"的累积前缀哈希（论文附录 A.2 的规则），再把哈希值映射为文件内全局唯一整数。第二，因此相同的 hash id 只代表"从序列开头到该块为止的 token 内容相同"，它只能用于计算块级共享，还原不出具体的 token 或文本；同一 ID 在两个文件之间也不可比，因为 ID 是按文件、按首次出现顺序重新编号的（conversation 内共 182,789 个唯一 ID，toolagent 内共 183,299 个）。第三，实测恒等式 `len(hash_ids) == ceil(input_length / 512)` 在 63,240 条记录（FAST25 三文件 39,632 条加 arxiv 23,608 条）中 0 例外，说明最后一个块常常是不足 512 的部分块，因此用块数×512 估算复用 token 时误差上界小于 512 token。

本报告确认：公开 trace 中不存在 `chat_id`、`parent_chat_id`、`turn` 之类的会话标识字段。若在别处看到这类字段的讨论，多半来自未公开的原始生产日志或某个派生数据集，至少本仓库 FAST25-release 的四个文件都不含它们（HF 镜像的 4 个 config 同样只有四列，已用 first-rows 接口核验）。这意味着真实的多轮轮数、会话归属、父子请求关系、工具调用名称与间隔都无法从数据中直接读出，只能借助时间戳与哈希链的包含关系做粗粒度近似（见第 5、7 节）。

字段含义的来源：README 给出字段名与块哈希构造规则，论文 §5.2.1 与附录 A.1/A.2 给出采集方法与哈希定义；论文明确回放时使用 dummy 的 LLaMA3-70B 权重模拟计算量，即长度口径与真实生产模型并不一致。一个可观察的版本差异印证了这一点：arxiv-trace 与 toolagent 是同一批 23,608 条请求，但 input_length 有 14,348 条不同（差值从 −805 到 +23），(input,output) 完全相同的只有 9,260 条，说明两个版本经过了不同的 tokenizer 或长度统计口径；该差异的具体原因属推断，列待核实项。

## 4. 可观测统计

以下统计均为本次对三份 FAST25 文件的完整解析结果，计算方法写在每项后面。

样本数：conversation 12,031 条，toolagent 23,608 条，synthetic 3,993 条，另有 arxiv-trace 23,608 条。

输入长度分布（token）：conversation 均值 12,035、p50 6,909、p90 27,367、p99 85,401、最大 126,195，其中超过 40,960（Qwen3-0.6B 的 max_position_embeddings）的有 561 条，占 4.7%，超过 8,192 的有 5,411 条；一小时输入总量 144.8M token。toolagent 均值 8,596、p50 6,346、p90 16,810、p99 61,671、最大 126,195，超过 40,960 的有 489 条；输入总量 202.9M。synthetic 均值 15,326、p50 11,587、p90 38,615、最大 191,378，超过 40,960 的有 306 条；输入总量 61.2M。

输出长度分布（token）：conversation 均值 342.6、p50 350、p90 597、p99 1,120、最大 2,000；toolagent 均值 182.1、p50 30、p90 507、p99 898、最大 2,000；synthetic 均值 149.1、最大 893。输出长度整体很短，p99 不超过 2,000，适合直接映射为 `max_tokens`。

到达速率与时间结构：conversation 平均 3.40 req/s，toolagent 6.67 req/s，synthetic 3.91 req/s。一个重要发现是，conversation 与 toolagent 在"一小时"内都只有 1,180 个不同的 timestamp，且全部落在约 3,000 毫秒的网格上（arxiv-trace 是约 3,053 毫秒网格）；同一 timestamp 上的请求数，conversation 中位 10、p95 16、最大 28，toolagent 中位 20、p95 30、最大 47；conversation 的 timestamp 模 1000 后 8,492 个为 0、3,494 个为 999，其余只有零星的 1/2/3。由此推断：发布方把到达时刻量化到了约 3 秒的桶，桶内再叠加 0 或几毫秒的抖动，毫秒级的原始到达分布已经不可恢复。该推断基于对时间戳取值的穷举观察，具体生成机制没有文档说明，列待核实项。

多轮结构：因为缺少 chat_id/parent_chat_id/turn，"总轮数"无法直接统计。作为代理指标，我用哈希链的包含关系近似"同会话下一轮"：某条请求的 hash_ids 与某条更早请求的 hash_ids 前缀相同、只差最后一个块，说明它在既有上下文上追加了新内容。按此口径，conversation 有 2,294 条（19.1%）属于这种"父链已存在"的延续请求，toolagent 有 7,277 条（30.8%）。另有一个全局现象：conversation 全部 12,031 条请求、toolagent 的 10,938 条请求都以 0 号 hash 块开头，而全局真正被所有请求共享的前导只有 1 个块（约 512 token），可以认定为统一的 system prompt 前缀。

前缀共享与缓存命中率上限：方法是对每条请求的 hash_ids 链做字典树匹配，按到达顺序（timestamp 升序、同刻保持文件顺序）逐条比较，最长公共前缀的块数乘以 512 即视为该请求可复用的 token 数（上限取 input_length）；"命中率"定义为所有请求可复用 token 数之和除以输入 token 总数。结果：conversation 总块数 288,500、命中 105,710，块级共享率 36.6%，token 级约 37.4%（54,123,520 / 144,793,823）；每条请求至少有 1 块复用；整条哈希链完全重复的请求 118 条。toolagent 总块数 409,616、命中 226,316，块级 55.3%，token 级 57.1%（115,873,792 / 202,940,084）。synthetic 的块级共享率 64.0%。这组数字与论文 §5.2.1 所述"conversation 负载由于多轮对话约有 40% 的前缀缓存比例""tool&agent 负载前缀缓存比例高、输入输出更短"在量级上吻合，可以作为统计方法正确性的交叉验证。需要强调，这是"无限缓存、完美调度、块级对齐"假设下的结构上界：真实 KV Cache 命中率只会更低，还取决于并发、淘汰策略、调度顺序与缓存容量，不能把这个 37.4% / 57.1% 直接写成"实测缓存命中率"。

## 5. 适配方案

把 Mooncake Trace 映射成 Mini-SGLang 可执行的请求计划，本质上是一次"结构迁移"而不是"回放原始负载"，因为数据里没有文本、没有 token、长度口径还与本项目的 Qwen3 tokenizer 不一致。具体做法建议如下。

第一，选定主负载与子集。V0.2 建议以 conversation_trace 的 12,031 条为主，因为它的多轮属性最强、长度分布覆盖了本项目关心的 4k–32k 区间；如果要做"工具/Agent 调用"变体，可再用 toolagent，但必须先处理第 8 节指出的重叠问题，不能把两份当独立数据集叠加。

第二，按哈希链重建共享前缀。顺序扫描选定的记录，维护一个"hash id → 512 token 块内容"的字典：对每条请求的 hash_ids 逐个处理，若 ID 已存在则复用对应块（并校验它与该请求此前块的父子链一致），若不存在则用 Qwen3 词表（151,936）随机生成一个新的 512 token 块；所有块按顺序拼接即构成该请求的 prompt。这样构造出的 token 序列在块粒度上与 trace 的共享结构一一对应。由于 Mini-SGLang 的 OpenAI 兼容服务端只接受文本（`python/minisgl/server/api_server.py` 的 `OpenAICompletionRequest` 只取 prompt/messages 文本，未知字段会被 pydantic 静默忽略，因此上游 client.py 里的 `input_length_override` 在本快照服务端不生效），还需要"token 序列 → 文本 → 重新 tokenize"的往返，而 BPE 在块边界处可能与后续内容合并，导致共享前缀在 token 级不是严格的 512 对齐。因此脚本要同时记录"目标长度"和"重新 tokenize 后的实测长度"，并在实验记录中报告偏差分布（预期为几个到几十个 token，需实测）。

第三，长度缩放与截断。Qwen3-0.6B 的 `max_position_embeddings` 为 40,960，而 trace 最长 126,195（conversation）与 191,378（synthetic），必须处理。可选方案有两种：按比例整体缩放（例如把 40,960 以上的请求缩放到 8,192 或 16,384），或直接截断到上限。无论哪种，都要记录每条的原始长度、缩放系数或截断标记，并在报告里说明长度分布被改变的方向。

第四，时间压缩与并发上限。原始 conversation 是 3.4 req/s、输入总量 144.8M token/小时，单张 4090 配 Qwen3-0.6B 无法以原速消化（需要的 prefill 吞吐在 40k token/s 量级），必须做时间轴缩放（建议先取 scale 0.05–0.2，例如把一小时压缩到 5–20 分钟观察稳态）并限制 `max_running_requests`（例如 8–16），避免 24GB 显存被打爆。按每 token KV 约 112 KiB（2×28 层×8 KV heads×128 head_dim×2 字节）估算，8k 上下文的 8 个并发请求约需 7.3GB KV，加上 0.6B 权重与激活，处于单卡可承受范围，但 16k 以上就要进一步压低并发。

第五，采样规则。建议 N 取 200–500 条，且按 hash 链子图或按时间窗口抽样，而不是均匀随机抽样，否则前缀共享结构会被打散，测出来的复用率会系统性偏低。抽样种子、抽样脚本版本、子集选择规则都要写入元数据。

第六，明确边界。这样得到的负载只能称为"基于 Mooncake Trace 统计结构重建的合成负载"（synthetic workload from trace statistics），不能声称复现 Kimi 或任何生产系统的性能；也不能用它的结果去论证"生产环境下的缓存命中率"，因为真实语义、tokenizer、多轮内容、系统负载都已被替换。上游 Mini-SGLang 的 `benchmark/client.py` 已经提供了 `read_mooncake_trace`、`scale_traces`、`benchmark_trace` 的骨架（445–495 行、287–309 行），但当前实现把 hash_ids 标为 `# unused for now` 完全忽略，默认等于"定长随机 prompt、零前缀复用"，直接拿来用会把 V0.2 要研究的核心现象做没，必须补上共享前缀重建这一步。

## 6. 授权与合规

许可证是 Apache License 2.0：仓库根目录 `LICENSE-APACHE`（11,357 字节），GitHub license API 返回 `key=apache-2.0`、`spdx_id=Apache-2.0`，没有单独的数据许可文件。FAST25-release 的 README 写明这些 trace 用于"可复现地模拟和评估 KV cache 复用行为，同时不暴露用户内容"，即数据在发布前已匿名化，只保留长度、时间与块级哈希，不含任何 prompt 文本或用户标识。

Apache-2.0 允许研究使用与商业使用，也允许再分发，义务是在再分发时保留版权与许可声明，并对修改过的文件标注变更；没有"仅限研究""禁止商用""必须署名到某个具体个人"之类的额外条款。论文引用属于学术规范要求而非许可义务，建议在 README 与实验记录中引用 FAST'25 论文并在项目文档注明数据来源与 commit。

与本项目规范一致的处理方式：原始 trace（合计约 8.6 MB，另有旧版 4.4 MB）不提交到 git，放在本地数据目录或服务器个人目录，用 `.gitignore` 排除；仓库里只提交经过审查的脱敏摘要与统计结果（本文即为统计与结论，不含逐条记录）、下载与校验脚本、以及从 trace 派生出的"构造计划"摘要。若将来要外部分享，需随附 Apache-2.0 许可文本与来源说明。

## 7. 落地建议（V0.2 用什么、记录什么）

建议 V0.2 采用"真实 trace 的结构统计 + 合成 token 内容"的混合路线，而不是直接把 trace 当文本负载回放，也不建议完全抛弃它自己造统计特征。理由有三点：trace 真正有价值的是"到达时间、输入输出长度、块级前缀共享结构"这三类可观测统计，它们正是研究 KV Cache 与调度所需要的；而文本内容它根本没有，长度口径也与 Qwen3 不一致，直接回放既不可能也不必要；同时，如果完全凭空合成这些统计，又失去了"来自真实负载"的外部效度。混合路线既保留了真实统计的外部效度，又让负载在 Qwen3-0.6B 与单卡显存约束下可执行。

风险需要提前写明：其一，前缀复用比例只是块级结构上界，不是真实命中率；其二，时间戳被量化到约 3 秒桶，按它回放得到的 QPS 曲线与突发性可能偏离真实系统；其三，多轮结构只能用哈希链包含关系近似，轮数与工具间隔不准确；其四，conversation 与 toolagent 存在 91% 的记录重叠（详见第 8 节），不能当独立负载；其五，合成长度与真实 tokenizer 的偏差需要逐条记录，否则"长度匹配"是空话。

实验记录必须固定以下元数据：trace 文件名与来源 commit（`3cca71daccf2`）、SHA256、下载日期与下载脚本版本；解析与构造脚本的 commit；抽样规则、抽样种子与样本数 N；长度缩放/截断规则与每条的原始长度；时间轴 scale 系数；并发上限与 `max_running_requests`；Qwen3 tokenizer 的版本与来源；块大小（512）与重建后的"目标长度 vs 实测 tokenize 长度"偏差分布；实测前缀缓存命中率与结构上界的对比；模型、精度、GPU UUID、驱动与 CUDA 版本；以及"不声称复现生产性能"的适用边界说明。

## 8. 待核实项与未完成部分

（1）timestamp 的约 3 秒量化网格是本次从数据分布推断出来的，发布方没有文档说明生成机制，需要向作者或社区确认。

（2）input_length 的 tokenizer 口径未核实：arxiv-trace 与 toolagent 同一批请求有 14,348 条长度不同，推断是重算 token 数导致，但具体用哪个 tokenizer、以哪一版为准，需要进一步查证。

（3）conversation 与 toolagent 不是独立样本：conversation 的 10,938/12,031（91%）条记录的 (timestamp,input_length,output_length) 在 toolagent 中按保序子序列方式重现，只因哈希 ID 按文件重新编号，仅开头 6 条记录的 hash_ids 数值恰好一致，从第 5 条起 ID 就发生错位（conv 为 [0,59,60,…]，tool 为 [0,65,66,…]）。论文附录 A.1 称两份 trace 来自不同 cluster，这与 91% 的重叠矛盾，属于已知的文档-数据不一致，使用前必须再核实。

（4）synthetic_trace 自称"1 小时"实际只有 1,022 秒（约 17 分钟），与 README 描述不符，原因未知。

（5）HuggingFace 镜像 `schideron/mooncake-traces` 的上传者与 Moonshot 官方的实际关系未核实；ModelScope 确认无官方镜像（404）。

（6）在 Qwen3 tokenizer 下，按 512 块边界重建的共享前缀实际能命中多少 token，尚未实测，需要 CPU 侧先跑 tokenize 往返实验。

（7）真实 KV Cache 命中率与结构上界（37.4% / 57.1%）的差距，需要获授权的单卡 4090 实验确认。

（8）本次未下载 arxiv-trace 文件做完整校验（仅通过 GitHub API 拿到大小与记录数），也未做任何 GPU 或 Mini-SGLang 端到端实验；上游 `input_length_override` 是否在别处（非本快照版本）真正生效，未核实。

附：本次调研使用的关键命令（Windows，系统 Python 3.13）：

```powershell
python -c "import urllib.request,ssl,hashlib; ..."  # 拉取 raw 文件、校验 sha1('blob '+len+'\0'+content) 与 SHA256
python -c "import urllib.request,ssl,json; ..."      # 全量统计记录数、长度分位数、timestamp 分布、hash 链 trie 复用率
```

统计脚本与结果摘要将在 V0.2 实验目录中固化（`benchmarks/`），原始 trace 不进入仓库。
