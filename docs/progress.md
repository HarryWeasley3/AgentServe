# AgentServe 进度

## 2026-12-21 · P3.6 真实多轮负载准备与审核暂停

[设计](design/p3-6-agent-trace.md) · [准备与失败记录](experiments/p3-6-agent-trace.md)

已实现 FreeInference 完整会话的 closed-loop 有界回放、Block ID 确定性重建、固定 RR128/256/512/1024 与不变 P3.5 ARR 分组，以及逐 UID 输入/分片/Token/KV/日志完整性分析。输入/输出缩放、完整会话排除和竞争压力变体均有真实 Trace 统计；没有把缩放回放称为生产复现。

本地真实周完整性校验、zstd 截断测试和模拟多轮服务分析完成；70 项相关回归通过。全量 495 项仍有既存 3 失败、1 错误、12 跳过，未修改无关路径。ARR 调度算法未修改。

通过既有私有通道找到原 RTX 3060 Laptop/WSL2 环境，仓库与模型仍在；只读检查未发现计算进程、本项目进程或端口占用。未启动 GPU 服务。

Codex 首轮与复审均判“需要修改”，对应 ARR 状态作用域、Repeat 配对、活动 KV、超时/监控、Pilot/正式门禁问题逐项修复。用户明确授权继续审核后，revision4 request `7a7555fc-8a90-4b8e-833e-cd84fb800a53` 获**通过**，允许限定范围的单策略 GPU Pilot；尚无性能结论。71 项相关回归通过，审核与候选见主工作树 `.local/codex-review/p3_6-3060-20261221-implementation/`，最终工作树补丁为其中 `final-candidate.patch`。

## 2026-12-21 · P3.5 竞争轮转收尾与 ARR 恢复

[设计](design/p3-5-round-robin.md) · [正式对照与失败记录](experiments/p3-5-round-robin.md) · [120 个 Episode](experiments/p3-5-episodes.csv)

实验代码 `be48009` 通过 ORCA 审核后部署，新增独立 p3.5 profile。RTX 3060 Pilot 12 个、正式 120 个 Episode 完成，16 个 Run 全部释放，P3.2 严格输出对照零差异。正式 B/C 共 416 次轮转正确收尾，C/D 共 21 次探索均满足预测预算，1 次实测超时。D 在慢速期触发 26 次饥饿保护，长请求 TTFT 最坏达 4.60 秒。C 组一条非竞争调度事件损坏，保留原始证据。

三个问题完成修复，提前交付仍将部分等待移到后一间隔，分片变小会增加轮转次数。同期固定 RR 512 原始 Overlap 继续作为基线。代码与结果审核记录分别保存在主工作树 `.local/codex-review/p3_5-3060-20261221/` 与同名 `-final/` 目录。

## 2026-12-21 · P3.4 Adaptive Round Robin 与 Decode 优先交付

本轮检验两个独立机制：在线预测轮转墙钟的 Adaptive Round Robin（ARR）分片，以及
Decode → Prefill 转换前提前交付上一批 Decode Token。设计见
[P3.4 设计](design/p3-4-adaptive-round-robin.md)，完整实验报告、失败与边界见
[P3.4 Adaptive Round Robin](experiments/p3-4-adaptive-round-robin.md)，分析与曲线
快照见 [P3.4 主 2×2 分析](experiments/p3-4-analysis/formal/analysis.md) 和
[P3.4 补充固定分片](experiments/p3-4-analysis/supplement/analysis.md)。

主实验 `p3_4-3060-20261221T030412Z-formal`（commit `c27a536`，A/B/C/D × 3 Repeat
× 10 Episode，120 Episode）与补充实验 `p3_4-3060-20261221T034426Z-supplement`
（commit `e0cd8af`，E/F 固定 64、G/H 固定 2048，各含 Decode 优先开关，120 Episode）
均 12/12 `done`、0 error/warning、清理释放 12/12，target 正确性通过。主实验
A 固定 RR 512 综合最好（gap 49.74 ms、通过率 0.500、长 TTFT 272.1 ms、aggregate
54.46 TPS）；B（RR + Decode 优先）相对 A 的配对中位差异为 gap +10.38 ms、
通过率 −0.50、长 TTFT +27.05 ms；D（ARR 无优先）相对 A 为 gap +9.02 ms、
通过率 −0.30、长 TTFT +188.55 ms；C（ARR + 优先）相对 B 为 gap +2.01 ms、
通过率 +0.20、长 TTFT +115.68 ms。ARR 频繁选择 64/128/256 Token 小分片，D
某 Episode 出现 27 段 Prefill，触发设计第 6 节的补充固定分片对照；补充组同样
没有胜出：固定 64 的长 TTFT 约 1.5–1.6 s，固定 2048 的 target gap 约 114–123 ms，
Decode 优先在两个固定分片上均未改善目标流。两个机制在本次设置下均为负收益。

正确性边界必须保留：主实验 Episode 1 长请求 1 Token 文本有 2 个 Run 为 `' Let'`
（哈希 `0f8c681764675a86`），其余 10 个 Run 为 `' The'`（`2c16f3cac1d4fb2e`），
与 P3.1 已披露的同类差异先例一致，原因未独立确认；target 客户端文本、target
scheduler token 序列、shortfall、prefix 命中与 validation 全部通过。以 P3.2 固定
RR 分析结果为 strict baseline 时，主实验有 4 个 mismatch（均在 Episode 1，涉及
2 个 Run 的长请求调度 token 哈希与客户端文本哈希），分析器判 `pass=false`。该
失败未被隐藏或放宽，原分析结果保存在 `.local/p3_4-3060-20261221T030412Z-formal-
baseline-check/`；不能把 target 正确性通过扩大为与 P3.2 输出完全一致。

代码：`scripts/p3_4_scheduler.py`（ARR、Decode 优先、观测 mixin）、
`scripts/p3_4_analyze.py`（分析、基线对照、事件覆盖检查、SVG/CSV）、
`scripts/p3_3060.py`（p3.4 分组与 E/F/G/H 补充组）、`scripts/p1_3060.py`（动态
分片校验）、`scripts/v02_worker.py`/`v02_probe.py`（安装与 boot facts）、
`tests/test_p3_4.py`。本地测试 `tests.test_p3_4` 35 项通过，相关回归 80 项通过；
完整套件既有失败未变。首轮 Codex 审核指出基线对照并集误报/漏检与观测覆盖缺失，
修复（35 项测试）后复审通过；补充固定分片组审核也通过，非阻断建议的跨实验配对
与边界披露已纳入报告。设计/实现与补充组审核原文在
`.local/codex-review/p3_4-3060-20261221/conversation.md` 与
`.local/codex-review/p3_4-3060-20261221-supplement/`；最终报告的审核记录在
`.local/codex-review/p3_4-3060-20261221-final/`。

## 2026-12-20 · P3.3 CPU Forward 开销来源与 CPU-GPU 异步执行机制

本轮只做探索性 profiling，不修改调度、Overlap、Slack 或性能基线。使用固定
Mini-SGLang `9a91cfa` 和 RTX 3060（UUID `GPU-04706616-3035-ff39-f6af-bb619e2a078e`）
完成只读 P3.2 离线复核、opt-in wall/thread 分段、真实 P1Engine 受控微基准、
PyTorch Kernel Trace 和 Nsight API/GPU 时间线尝试。报告与失败/边界见
[P3.3 CPU Forward 开销来源](experiments/p3-3-cpu-forward-profiling.md)。

主要结果：P3.2 的 B 组 64/128/256/512 Token 中间 Prefill 样本量
59/64/180/46、Forward p50 11.46/11.75/11.75/11.45 ms 及 Host-Event 差
约 0.041 ms 可独立复现；200 个 >50 ms 目标间隔中，实时已观察到 Event 完成且
下一次调度/结果处理在其后的子集为 91，事后 GPU 上界口径为 128，两者不混用。
正常 Forward 的线程 CPU≈wall，主体位于 28 层 eager trunk；64/512 Token 的
PyTorch Trace 分别见 366/338 个 Kernel（FlashInfer merge-states 是否出现和
GEMM tile 随形状改变），Kernel 总时长在 profiler 下分别约 7.4/41–42 ms。
基线不是纯 GPU 等待，也没有发现持续的 driver 队列积压。新发现真实服务中
2 个最终 Prefill 的 FlashInfer 首次初始化段（含同步与 plan）为约 11–12 ms，
另有 34 个 Decode（inflight=0、FI<0.7 ms）与 1 个中间 Prefill 呈“trunk
整体变慢”。第二次同配置复采整轮变慢（Decode p50 11.67→15.99 ms，>20 ms
样本 37/531→196/538，FI 均 ≤1.11 ms），支持整轮时间性状态漂移，不能把两类
长尾合并或用单一原因解释。详细数据、测试、失败与审核后的修正记录均在报告中。
Codex 两轮审核首轮指出离线 Event 下界、NVTX 分支和微基准重复包装问题；
修复、重算并在 3060 干净重采后复审通过，无需追加 GPU 实验；未进入性能优化，
未自动提交/推送。

## 2026-12-18 · P3.1 连续服务在线成本学习与调度收益

本轮实现并运行 `p3-3060-20261218T123134Z-formal`：A/B/C/D × 4 个独立服务
Repeat × 30 Episode，共 480 Episode；16/16 `done`，无 validation error/警告，
清理释放 16/16。A 每 Episode 把 Prefill/Decode 恢复到 post-warmup 基线，B 只保留
Prefill，C 保留两者，D 为无成本模型的固定 Round Robin（skip_output + budget 512）。
结果、Pilot、失败记录和指标定义见
[P3.1 连续服务在线成本学习](experiments/p3-1-continuous-learning.md)，机器摘要与
11 张 SVG 曲线见 [P3.1 Analysis](experiments/p3-1-analysis/analysis.md)。

关键结论：

- 没有观察到跨 Episode 历史保留带来稳定 SLO 收益；也不能给出 P2 Slack 失败中
  “在线经验不足”的因果占比。A 不做跨 Episode 历史保留，target max 在
  initial/learning/late 为 50.05/49.38/52.78 ms、请求级 SLO 通过率均值 0.500；
  B 保留 Prefill 为 50.98/54.27/55.70 ms、0.358；C 保留两者为
  55.05/57.17/55.20 ms、0.333；固定 D 为 50.39/49.59/48.81 ms、0.517。B/C 的
  Prefill MAE 和 exact match 更好，但 target max、长请求 TTFT（B 约 372 ms 对
  A 约 326 ms）和请求级 goodput 更差；C late exact 99.96% 仍未转化为 SLO。
  这些是描述性结果，late 触发延迟漂移和持续服务混杂使因果结论必须收窄。
- 固定 D 在本次运行综合表现最好；P3 D 通过率 0.517 与 P2 D 3/3 只能作为跨实验
  差异，现有数据不能单独证明持续服务/缓存/热状态导致退化。P3 的 8 个长请求
  1 Token 输出存在 client text 差异（可能与 BF16 数值路径有关，未独立确认）；
  target 客户端文本、target scheduler token 序列和 target shortfall 最终全部一致，
  `target_correctness_pass=true`。
- 首轮 Codex 审核（request `48829c16-d16c-472a-a0e0-8b272e6eb44f`）判定
  “需要修改”，要求保留 480 Episode、不重跑 GPU，并修复：
  ① P1 触发 helper 每 Episode 从 0 重扫造成 late 触发延迟漂移（A/B/C 约
  123.8 ms、D 约 37.4 ms，长请求到达时目标约 10/5 个 scheduler token）；
  ② scheduler token shortfall 不得仅凭客户端文本相同放行（第一次 Pilot B 实际
  缺少第二个 token `2326`）；③ `--keep-going` 不得绕过未确认的 GPU/进程释放
  与启动前 GPU 占用/采样门禁；④ 收窄“在线经验不足”和 P3-vs-P2 的因果表述。
  已移除目标 shortfall 过滤、改为每任何 shortfall 失败；driver 改为
  `SchedulerTail` 持久偏移增量触发；恢复启动前 GPU compute-apps/telemetry 门禁
  并使用 `p1.should_continue_after_failure`；结论已按审核意见收敛。
- 触发漂移、目标 shortfall、控制器锁停顿和第一次正式尝试全部保留在报告/原始
  结果。driver 的触发修复在后续运行生效；现有正式数据只补充触发偏差，不重跑。
- 第一次正式尝试 `p3-3060-20261218T121219Z-formal` 暴露控制面 `RLock` 造成的
  70–295 ms target 停顿，随后移除热路径控制锁、控制线程只在无活动 batch/
  in-flight/pending timing 时应用，A 15 Episode 验证 target max 48.3 ms；最终
  正式运行使用移除控制锁的代码（Recorder 仍有写入锁）。
- 代码：`scripts/p2_scheduler.py`（预测来源/可用历史/快照恢复/控制面）、
  `scripts/v02_probe.py`（Recorder 并发写）、`scripts/p3_3060.py`（连续服务和
  控制协议）、`scripts/p3_analyze.py`（Episode 级分析、正确性、SVG 曲线）。
  本地相关测试 61 项通过（2 项 runtime 跳过）；3060 runtime 最终代码测试与
  审核后续记录见测试报告。
- D_off 可选补充未运行；没有新增调度策略、预测模型、TCP 式动态 margin、EWMA
  参数搜索或多 SLO。论文 SLOWeave/DLFP/VelServe/Reservoir/RFC6298 已核对并在
  P3.1 文档中标注为背景，均未在本轮实现为新控制器。

## 2026-12-15 至 2026-12-17 · V0.4 宿主侧验收、首次正式运行与根因定位

本轮提交前的主工程基线为 `5c28052dc925cb69ac3b8fb7506abc84612162d4`。8 个 Orca 工作树起点相同，已按文件整合实验代码和数据。用户于 2026-12-15 更新长期授权（见 [AGENTS.md](../AGENTS.md) 第 14 节）：AgentServe 可在当前研究方向和预算内自主决定是否、何时以及做什么单卡实验，单卡可使用任何当前空闲且符合实验室规则的 GPU，并可自动提交、推送、部署审核通过的代码；多卡、改变研究大方向、修改服务器环境和超出预算仍需用户人工审核。

实验完成后的自动 Codex 审核流程见 [AGENTS.md](../AGENTS.md) 第 15 节。审核对话保留在 ORCA 的 AgentServe `main` 工作树里已创建的 Codex 审核 Agent 会话中，并要求把请求和回复原样归档到 `.local/codex-review/<experiment-id>/conversation.md`，方便用户查看。

| 状态 | 成果与边界 |
| --- | --- |
| 已验收 | V0.1 单卡功能与 V0.2 基线保留。V0.2 首轮 341 行含 303 条正式请求和 38 条预热。V0.3 淘汰耗时占活跃窗口不足 0.2%，端到端收益未证实，保留原版 radix 默认值，停止该配置下的调参。 |
| 已验收，限离线 | [TTFT 工具](experiments/v04-ttft.md)重建 7 + 6 个有效档位，报告与旧归档一致。第二轮整轮失败，naive 缺失。[队列原型](experiments/v04-host-proto.md)默认输出复现，[契约样例](design/v04-service-contract.md)20/20 通过。保留作对照，不再扩展模拟器或服务集成。 |
| 已验收，限宿主侧 | [真实 tokenizer 实验](experiments/v04-tokenizer-real.md)两轮 40 + 80 次，输入、输出、时延与双层清单复核通过。只接受长输入阻塞方向，跨轮量级差异未归因。原始脚本随快照留存，历史布尔值无法还原数值退出码。 |
| 已运行，待根因定位 | V0.4 完成首次 pilot 与正式 18 个运行；原始输出等价门禁因已允许的 `steps_delta=-1` 客户端少收最终 ack 失败，经 Codex 审核修改门禁后独立重算通过，无需重跑 GPU。正式运行全部 `done`、无污染、清理释放。逐 token 事后分析发现 Shared 特有的第一次 CPU 侧卡顿和 Shared/Split 共有的第二次引擎侧停顿；负对照时间/线程结构存在混杂，下一阶段做根因定位。测试：审核提交 `9ea7a0d` 为专用 78 项、全量 322 项（跳过 9）；预检移除提交 `2cb30e5` 为专用 74 项、全量 320 项；负对照修正提交 `f9ed330` 为专用 75 项、全量 321 项（跳过 9）。 |
| 进行中 | 长输入干扰的根因定位：补齐正式记录和逐 token 分析；修正负对照时间/线程结构；用 A/B/C/D 受控矩阵分离 CPU 分词与 GPU Prefill 干扰。暂不开发新的优化算法。 |

本地 `PYTHONUTF8=1 uv run --frozen --no-sync --offline python -m unittest discover -s tests` 退出 0，321 项通过、跳过 9（5 项依赖 torch，4 项需要真实 tokenizer 环境或快照）。不设置 `PYTHONUTF8` 时，既有 `tests/test_service_contract.py` 因 Windows 代码页下子进程 stdout 解码有 13 个错误，按用户决定作为非关键环境问题暂缓。V0.4 GPU 专用测试当前 75 项全部通过；审核提交 `9ea7a0d` 时为 78 项。日志与交接记录见本地 `.local/v04_safety_targeted.log`、`.local/v04_safety_full_utf8.log`、`.local/v04-safety-fix-report.md`。

2026-12-17，V0.4 首次真实 GPU 运行完成。使用 GPU2 和提交 `592ad57` 执行 pilot 与正式 18 运行；正式运行全部 `status=done`、无污染、清理释放。原始正式结果因客户端漏收末尾 ack 触发输出等价门禁失败（`gates_ok=false`）；经 ORCA Codex 两轮审核，门禁改为以 scheduler target token ID 序列为主判据，修订分析 `gates_ok=true`，不需要重跑 GPU。审核后修订提交为 `9ea7a0d`。测试为 V0.4 专用 78 项、全量 322 项（跳过 9）通过。逐 token 事后分析发现两次不同性质的停顿：Shared 特有的约 25–29 ms CPU/detokenizer 阻塞，以及 Shared/Split 共有的约 31–36 ms 引擎侧停顿；负对照与 Midstream 的等待时间、线程结构和目标首内容解释存在混杂。正式记录见 [V0.4 首次正式实验与根因线索](experiments/v04-gpu-formal.md)。随后按根因准备审核建议，用负对照修正提交 `f9ed330` 执行了 4 个 item 的短期 pilot：负对照首内容时延与 Midstream 收敛到约 45–47 ms，证明旧差异主要是混杂；Shared/Split 两次停顿模式仍存在。pilot 结果目录为 `results/v04-gpu-e2e-negctl-pilot-20261217T045153Z`。

### 下一步：根因定位，不直接开发优化算法

下一阶段按用户 2026-12-17 建议执行：先补齐正式实验记录、78/322 测试记录和逐 token 分析；再修正负对照的时间/线程结构，并以对齐目标 Decode 进度的方式触发长输入；然后用 A/B/C/D 受控矩阵分离 CPU tokenizer 阻塞与 GPU Prefill 调度干扰。暂不把 Split 当作最终方案，也不放弃 Shared tokenizer 线索。只有在归因结果明确后，才根据证据决定是否研究 Prefill chunk、Prefill/Decode 交替或延迟感知调度。

历史 GPU 准备稿、独立审核清单、最小实验矩阵和原始复核仍保留在本地 `.local/handoff-20261215/`，包括 `SHA256SUMS`。这些本地材料不进入仓库。

## 历史阶段

**2026-12-15 · V0.3 Radix Cache 淘汰路径专项完成，结论是“局部 CPU 成本成立，当前配置的端到端收益未证实”，候选不作为默认。** 本轮按用户固定要求完成上游调研、最小实现、正确性验证、CPU 微基准和单卡 GPU 正式窗口对照，并在证据不支持下止损：`radix-set`（增量维护可淘汰叶子集合）与 `radix-heap`（持久化惰性最小堆）通过运行期注册接入，不修改固定上游源码，默认仍是 `radix`。CPU 微基准显示 262k token、512 叶子下 1%/5%/25% 淘汰原版完整 p50 为 0.302/0.395/0.911 ms，高频小批量淘汰时 heap 从 0.121 降到 0.011 ms/次、80 轮稳态累计淘汰从 11.44 降到 1.14 ms，但 25% 大批量淘汰基本持平，只有 1 个叶子的链形树因陈旧条目反而慢约 60%，连续访问 128 个叶子时读路径慢约 30%；正确性用确定性时钟下 5 个 seed × 200 步差分与五个定向用例全部通过。GPU 侧使用整改后的正式窗口（`measure_wall_s`，V0.2 旧口径吞吐不参与计算）完成两次有效对照：`9c560d55` 七档位全部成功，`8ce3349c` 六档位成功、naive 因 GPU3 被其他用户占用而缺失；第三次重复未完成，因为 GPU3 先后被其他用户的 `run_baseline.py` 和 `finetune.py` 占用，用户选择继续等待 GPU3 而不改用其他显卡。两次运行中候选与原版淘汰均值方向相反，淘汰累计占正式活跃窗口都不到 0.2%，TTFT/TPOT/吞吐的逐次差异受档位顺序及未控制的节点负载影响，现有数据无法分别归因，没有可重复的端到端收益，也没有稳定退化证据。详细数据、失败记录和代码/文档路径见 [V0.3 CPU 记录](experiments/v03-cpu.md)、[V0.3 GPU 记录](experiments/v03-gpu.md)、[V0.3 设计](design/v03-eviction.md)、[淘汰机制调研](research/v03-eviction.md)、[V0.3 审核材料](experiments/v03-review-packet.md)和[V0.3 面试材料](interview/v03-eviction.md)；轻量快照为 `results/v03-cpu-20261214/`、`results/v03-gpu-20261214/`。本地与服务器 CPU 测试共 76 项（5 项因无 torch 跳过），CPU 验收作业 `cpu-20261214T172635Z-dfdbe329` 退出 0；V0.3 CPU 验证/微基准作业 `v03-cpu-20261214T141309Z-dcae886d` 的 verify 与 cpu 退出均为 0。失败记录包括：首次 V0.3 正确性作业 `v03-cpu-20261214T140937Z-c11c3766` 因验证脚本自身使用页号/跨实例 uuid 作叶子身份失败、修复后通过；GPU 准备失败 `v02-server-20261214T141726Z-9bbf596c`（未离线、hf-mirror SSL）；GPU 干扰轮 `v02-server-20261214T142011Z-1c98426a`（radix 完成、naive 被其他用户影响、其余 preflight 失败）；GPU 第二轮 `v02-server-20261214T174900Z-8ce3349c`（naive 被 GPU3 占用而失败，其余六档位可用）。V0.3 的代码实现提交为 `3d6ff599072acbfd53e126ffdc468e0c1791fdf0`；本轮未提前进入 V0.4，也未在 16k 页池上继续调参。

**2026-12-14 · V0.1 验收完成，V0.2 基线完成并通过独立审核后的整改。** 原版 Mini-SGLang 在共享服务器的单张 RTX 4090 上运行 Qwen3-0.6B，三组两轮对话全部通过。GPU 实验与验收范围已统一为服务器单卡。V0.2 的两项交付——固定负载下的性能基线（含三次重复与波动记录）、跨档位输出正确性判定——都已执行并留下可复现结果。整改修掉了预热请求污染命中率与引擎侧统计、吞吐分母含预热两处缺陷，并把"每步 CPU 发射与 Python 调度开销主导""bf16 数值差异导致输出翻转"两条从结论降为待验证假设。

## 2026-12-14 · V0.2 完成（含审核整改）

**状态：基线、重复运行与正确性判定三项都已落盘。** 首轮基线 `v02-server-20261214T074723Z-e8219d74`（commit `ea4a62b6b05c7495fa933cf5559b0d7e678fa394`）在授权的 GPU2 上跑完 `radix`、`naive`、`radix-ns`、`pressure` 四个档位、7 组场景、303 个正式请求与 24 个预热请求；四个档位退出码为 0，模型与 GPU 校验通过，运行结束后显存全部回收。随后 GPU2 被其他用户的常驻进程占用，经用户同意改用空闲的 GPU3（UUID `GPU-e4bfc7c6-f546-475b-0999-58541c9b1004`），又完成四次运行：`dd151df8` 与 `06c0cef8` 把 `radix`/`naive` 各重跑一遍以满足"重复至少三次"，`b5a442e0` 与 `e8c9dfbc` 用新加的 `reuse-radix`/`reuse-naive` 档位专门检验缓存命中路径的正确性。五次运行全部退出码 0、`status=done`、`failures` 为空，实验结束后 GPU3 显存回落到 15 MiB。完整结果、口径、波动与正确性论证见 `docs/experiments/v02-baseline.md`，轻量快照在 `results/v02-baseline-20261214T074723Z-e8219d74/` 与 `results/v02-repeat-20261214/`，原始 JSONL 与日志保留在本地 `results/returned/`。

已经完成并落盘的部分：自建测量工具链（`scripts/v02_server.py`、`v02_probe.py`、`v02_worker.py`、`v02_bench.py`、`v02_analyze.py`、`v02_correctness.py`、`v02.py`、`v02_trace.py`、`v02_cpu.py` 与 `scripts/workflow.py` 的 V0.2 流程）；本地 51 项单元测试通过（整改前 48 项，新增 3 项覆盖预热口径缺陷），实验机 CPU 验收在 `cpu-20261214T094013Z-b6a88cad` 通过（远端 48 项测试、`Ran 48 tests ... OK`，那是整改前的提交）；设计文档 `docs/design/v02-harness.md`、实验方案与结果 `docs/experiments/v02-baseline.md`、按 `PROJECT_SPEC.md` 第 4 至 6 节逐条标注状态的 `docs/experiments/v02-acceptance.md`、供独立审核复核的 `docs/experiments/v02-review-packet.md`；CPU 前缀缓存微基准（真实上游 `RadixPrefixCache`，1.6 万至 25.6 万 token 规模）完成并回传，见 `docs/experiments/v02-cpu.md` 与 `results/returned/v02-cpu-20261214T083006Z-fa78cf22/`；Mooncake Trace 完成下载校验与结构适配（12,031 条记录、块大小 512、块级共享率 36.6%、token 级 37.4%、长度重建偏差均值 +194.5 token，见 `docs/experiments/v02-trace.md` 与 `results/trace-cpu-20261214-raw/`）；上游调研记录在 `docs/research/upstream-2026-12.md`，Trace 字段与授权记录在 `docs/research/mooncake-trace-2026-12.md`。

本轮实测的关键数字：单流 TTFT 约 30 至 75 ms，TPOT 约 6.6 至 10.5 ms，并发 8 时输出吞吐约 565 token/s（吞吐为旧口径，见下文的口径修正）；S1 多轮负载的 token 级命中率按整改后口径为 77.2%，按三次运行的中位数算，`radix` 相对 `naive` 的 TTFT 为 0.578 倍、TPOT 为 0.686 倍、输出吞吐为 1.81 倍；关闭 overlap 的 `radix-ns` 在 S2-c2 的 TPOT 从 8.71 ms 升到 21.86 ms。最值得追查的线索是每步 decode 开销：`decode` forward 的 p50 约 6.5 ms、batch 中位数为 1、GPU 利用率均值仅约 10%，而 0.6B bf16 权重的带宽下界约 1.2 ms——这只说明 GPU 计算不足以解释每步耗时，"剩余部分是 CPU 发射与 Python 开销"仍是待验证假设，需用 CUDA Graph 对照判定。原先设想的"持续 prefill 让 decode 饥饿"在这一轮负载密度下没有被复现（prefill 只插入约 2.4% 的 decode 间隔），但同批 token 预算竞争确实触发了 chunked prefill，每档位 1 至 10 次、单段最长 1964 token，这一点已修正进文档第 6.4 节。overlap 收尾竞态导致的"客户端少收 1 个 token"在 93 个正式请求上逐条确认（`steps_delta=-1`，`ntokens=63` 而 `sse_events=64`），非 overlap 档位为 0，机制取自 `minisgl/server/api_server.py` 的收尾顺序而非猜测。

独立审核后的整改修复了两处预热统计缺陷：`scripts/v02_analyze.py` 的 `request_metrics()` 曾把 `warmup=1` 的记录也做 uid 配对并计入统计（命中率被稀释、`engine_tokens` 虚高、排队等待混入首次编译长尾），现改为预热只参与配对、不进入任何统计；`client_summary()` 的吞吐分子早已排除预热，但分母用的是含预热耗时的整段场景时间，现改为使用 `bench.json` 新增的 `measure_wall_s`（预热结束后的正式窗口），并用 `throughput_basis` 标明分母口径。已有五次运行的数据已按新逻辑重算并覆盖 `summary.json`/`summary.md`：S1 命中率 0.7214 → 0.7718、`reuse-radix` 0.6532 → 0.6670、S2 各档 0.0053 → 0.0052，`engine_tokens` 一律减少 16，排队等待 p50 最大变化是 `dd151df8` 的 naive S2-c2 从 8.643 ms 降到 6.348 ms。**吞吐无法从旧数据准确恢复**（旧 `bench.json` 没有记录预热结束时刻），因此保留旧口径数值并在所有表格标注，需等 GPU 授权后只补跑基线场景。新增 3 项回归测试覆盖这两处缺陷，本地测试 48 → 51 项全部通过。

重复运行的波动必须如实记录：三次基线运行的窗口时长差 4 至 6 倍（`radix` 59.3→218.2 s、`naive` 63.7→292.6 s），`idle_ratio` 从约 0.6 涨到约 0.87，原因是实验机为 128 核共享节点、期间 load average 一直在 20 以上，且每个场景都以独立子进程重新加载 tokenizer。稳定可比的只有每步指标——`radix` 的 decode 间隔 p50 7.29 至 7.80 ms、forward p50 6.52 至 6.78 ms、淘汰 81 至 84 次、显存 p50 三次完全相同，以及命中率三次逐位相同（整改后 S1 0.7718、S2 约 0.0051 至 0.0052、S4 0.0066）。客户端 p50 的离散度是 `radix` 1.14 至 1.73 倍、`naive` 1.98 至 5.91 倍，因此文档里所有跨档位收益都只给中位数比值，不给单次绝对值。

正确性判定也已完成，可以确定的是"缓存没有破坏语义，但同一 prompt 在冷启动与命中路径下不复现同一段文本"。跨档位输出文本哈希一致率只有 0.25 至 0.75，但同一档位跨运行也只有 0.89 至 0.91，说明差异不是缓存引入的；`S3-reuse` 受控实验给出更直接的对照：`reuse-naive` 同一 prompt 三次输出完全相同，`reuse-radix` 的第 2、3 次彼此完全相同却与第 1 次不同，两次独立运行逐位复现同样的结果，且文本差异是语义等价的改写。至于物理成因，一条待验证的机制假设是：首次请求走 1029 token 的整段 prefill、之后走 1031 token 缓存加 1 token extend，两条路径在 `third_party/mini-sglang/python/minisgl/attention/fi.py` 里落到不同的 FlashInfer 内核分支，bf16 下近似并列的 logits 被翻转。本轮没有采集 logits、没有做逐层数值对照，因此"bf16 归约顺序导致翻转"只是解释性假设，不是已验证结论；可以确定的是它符合 `PROJECT_SPEC.md` 第 5.5 节"不要求不同 GPU Kernel 输出逐位一致"的容差口径，且不构成缓存语义错误。同一实验还记录了负收益：串行 `S3-reuse` 负载下 `reuse-radix` 反而比 `reuse-naive` 慢（TTFT p50 67.0 对 58.6 ms，另一次运行 288.7 对 75.7 ms），说明命中率本身不是收益指标。

取得这次有效结果之前的失败也如实保留：05:22Z 至 07:47Z 之间的五次尝试里，前两次是工具链自身缺陷（`v01.prepare` 在父进程做算子自检、留下 CUDA 上下文导致启动前的空闲检查失败；场景驱动的端口检查没有 `SO_REUSEADDR`，在 `TIME_WAIT` 上误报占用；严格 token 计数又把 overlap 调度的正常收尾残差判成错误），后三次被 `preflight` 正确拦下——其他用户的进程占用了 GPU2。08:30:46Z 的 `v02-server-20261214T083046Z-566e8aaa` 同样被拦下：目标卡被其他用户进程占用 1474 MiB，连续 6 次空闲检查未通过，运行自动中止、零请求，只回传了提交号、退出码与远端日志，作为失败记录留在 `results/returned/` 下，没有计入任何统计。

仍未完成、需要在下一阶段处理的：输出吞吐仍是旧口径（分母含预热），需等 GPU 授权后只补跑基线场景才能得到正式窗口下的吞吐；实验使用 eager 模式、未开 CUDA Graph，因此"CPU 开销主导"需要在开启 Graph 的对照下再确认；"bf16 数值路径导致贪心翻转"只有间接证据，需要采集 logits 或做单变量隔离才能证实；S4 的到达密度不足以制造 decode 饥饿；`pressure` 档的页池只有 2048 个 token，测到的是极端淘汰而非正常容量下的缓存行为；Trace 只完成重建与校验，尚未把重建请求真正打进服务；`radix-ns` 与 `pressure` 只有一次样本；五次运行跨了两张物理卡，没有做卡间交叉对照；CPU 微基准是单线程、单共享比例、纯 CPU 的，只能用于相对比较与规模趋势；`PROJECT_SPEC.md` 第 5.3 节要求的 SLO Goodput 因为本轮没有预先定义 SLO 而未测，文档里已显式标注而不是补一个编造的数字。

下一步的最小任务：先做"原版 + `--cuda-graph-max-bs 8`"的对照，回答每步开销里 kernel 发射与 Python 各占多少；补跑基线场景以拿到正式窗口下的吞吐；再把 `docs/experiments/v02-baseline.md` 第 6.6 节排出的第一候选（每步 CPU 发射与 Python 调度开销，上游 issue #143 同源）做成最小改动方案并准备公平对照实验；正确性方面把 dedup 活页释放、abort 立即释放、EOS 多 token 三处风险写成回归用例，并把"路径内确定性 + 语义等价 + 数值容差"的判据固化成脚本。未经确认不进入 V0.3。

## V01-SERVER-20261214T040331Z-cab8db9b

本次验证目标是确认单卡推理能处理独立会话和带真实历史的追问，并能在退出后释放资源。Windows、GitHub 与 Ubuntu 的实验提交均为 `0c648b80787512d9e5ab80a9aa68b7b1b14833d1`，Mini-SGLang 固定为 `9a91cfafe754aa85daee49998176275667eb58f2`。相对前次失败，明确要求回复不加标点，保留逐字匹配，使用已校验的离线模型快照。上游推理代码和权重均未改动。

| 验收项 | 实测结果 |
| --- | --- |
| CPU 与传输 | Windows 和 Ubuntu 各 22 项测试通过。推理的 env、prepare、run 和总退出码均为 0，SCP 回传后核对了提交、退出码、文件清单及 16 个文件的 SHA256。 |
| 软硬件 | Ubuntu 22.04、RTX 4090 24 GB × 1、驱动 550.144.03、nvcc 12.4、CPython 3.12.12、uv 0.9.30、PyTorch 2.9.0+cu128、FlashInfer 0.5.3、sgl-kernel 0.3.17.post1、Transformers 4.57.3。 |
| 算子 | BF16 全 1 矩阵乘法求和为 4096。与 FP32 参考值比较，RMSNorm 和 SiLU-and-Mul 的最大绝对误差分别为 0.01554 和 0.02882，均小于 0.05。 |
| 模型与服务 | Qwen3-0.6B 修订 `c1899de289a04d12100db370d81485cdf75e47ca`。配置匹配，权重 SHA256 为 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`。服务仅监听 `127.0.0.1:1919`，模型路径匹配。 |
| 真实请求 | 6 次 POST 均返回 HTTP 200，结束原因为 stop。去掉开头的空思考标签和首尾空白，三组依次得到 `OK → 731`、`OK → 482`、`OK → 965`。逐条核对第二轮请求，均携带该组原始回复，追问文本未给出数字。 |
| 整卡显存 | 启动前 12 MiB，就绪 2,060 MiB，请求后 2,096 MiB，退出后 12 MiB。服务进程启动至停止期间，nvidia-smi 以 250 ms 为目标间隔采样 77 次，观测峰值 2,096 MiB，可能遗漏更短的峰值。 |
| 资源释放 | 进程组退出，前后均无计算进程。复查服务端口无监听。成功运行的 Python resource_tracker 报告退出时清理 1 个信号量。另两次超时各残留 1 个个人信号量，核对归属、时间和占用后已释放，复查实验时段残留为 0。 |

在已准备缓存的实验机上，按 [README](../README.md) 检查单卡授权与占用，在 Windows 运行 `python scripts/workflow.py --v01-gpu <获授权的完整UUID> --v01-offline`。实际 UUID、依赖清单和完整请求只保存在个人结果目录。单卡使用 CUDA 12.4 工具链，OMP 线程数为 1，MAX_JOBS 为 2。BF16、TP=1、FlashInfer、Radix Cache、页大小 1、2,048 页、最大序列长度 1,024、最大 Prefill 长度 512、并发 1，关闭 CUDA Graph。理论 KV 预算为每 Token 112 KiB，含占位页共 234,995,712 字节。

成功运行共启动一次服务，复用先前的 JIT 编译产物，无额外请求预热。每组开始时清空对话历史，组间保留服务缓存。采样参数为 temperature=0、top_k=1、top_p=1、max_tokens=128，非流式。该结果仅用于功能验收，尚未验证空 JIT 缓存下的首次启动和性能收益。

复核 `responses.jsonl` 时，按每条记录的 `(end_unix - start_unix) × 1000` 计算客户端从发出请求到完成回复校验的耗时。首个请求为 1,223.41 ms，随后五次为 77.14–116.08 ms，中位数 89.87 ms。不同轮次的输入和输出长度不同，只有一次服务启动，无法据此归因于 JIT 或前缀缓存。固定版 `server/api_server.py` 在非流式路径中将 `usage` 写为零，`finish_reason` 固定为 `stop`。这些字段无法证明实际生成长度或停止原因。

V0.2 首先在同一组固定多轮输入上对照上游 `--cache-type naive` 和 `--cache-type radix`。前者不复用跨请求前缀，仍保留单次生成所需的 KV Cache。两组分别记录首个请求，再用相同规则预热并重复测量。按请求记录调度器实际采用的前缀长度和新增 Prefill Token 数，同时测量流式首个非空内容的到达时间。引擎首 Token 时间和输出 Token 数需在引擎侧单独记录，不能用流式消息条数替代。

本地原始目录为 `results/returned/cpu-20261214T040326Z-41fc519f/` 和 `results/returned/v01-server-20261214T040331Z-cab8db9b/`。核心证据见 `env.json`、`dependencies.txt`、`prepare.json`、`responses.jsonl`、`gpu.csv`、`server.log`、`cleanup.json` 及 `SHA256SUMS`。

## 2026-12-14 · 环境准备

推理环境采用 CPython 3.12.x，已撤销自动回退。部署入口只查找已有的 3.12，缺失时先按 README 单独准备。运行前校验新建或现有虚拟环境，回传时复核实际 Python 版本。CPU 验收及启动脚本仍可使用系统 Python。

Windows 上 uv 锁定的 20 项 CPU 测试通过。另在临时目录中按 Windows 解释器路径离线验证，拒绝了 CPython 3.13.1，成功创建并复用 CPython 3.12.14 环境。本轮复测发现 Windows 上 `patch.dict(os.environ)` 恢复环境时会丢失 Git 需要的空值，改用独立字典模拟环境。

SSH 和两端的 GitHub 访问已恢复。安装前 Windows、GitHub、Ubuntu 均指向 `48d4dd066f79622f603bb693850580fc8b5e07ce`。服务器直连 GitHub Releases 下载缓慢，主动中止本次下载，按 README 备用流程在本地下载 Linux 包，经 SCP 回传并在两端核对 SHA256。uv 0.9.30 已在服务器个人目录离线安装 CPython 3.12.12，实测可导入 ssl，系统 Python 为 3.10.12。

实验机的 `gpustat --json` 输出进程列表，导致 JSON 解析失败。用个人环境的 gpustat 1.1.1 已验证可读出四张卡的 UUID 与利用率。部署入口复核指定卡的利用率、计算进程和空闲显存。

### 2026-12-14 · 首次真实部署与失败记录

提交 `ef636395751ccfd681c30fcb9194270d3633a9c0` 已通过 Windows 和 Ubuntu 各 20 项 CPU 测试，回传目录为 `results/returned/cpu-20261214T025509Z-dc846d32`。以下目录均在本地 `results/returned/`，已核对文件清单、SHA256、提交和退出码。

- `v01-server-20261214T025518Z-8daf04ba` 的 PyPI 下载停滞，主动中断安装，env 退出 1。改用清华 PyPI 镜像，四项主要依赖的 wheel 哈希与 PyPI 一致，91 个包通过 uv pip check。
- `v01-server-20261214T030647Z-910b1e24` 通过 BF16 和 FlashInfer 自检，模型镜像读取超时、重试后进展缓慢。主动停止 prepare，退出 143，显存回落至 12 MiB。改用 ModelScope 预取，逐一比对 Hugging Face 固定修订的元数据。两个 LFS 文件按 SHA256、其余五个文件按 Git blob ID 验证，存入 README 所列个人快照目录。权重大小 1,503,300,328 字节。[ModelScope 权重](https://www.modelscope.cn/models/Qwen/Qwen3-0.6B/resolve/d033240f3f8fbdda767f6c43ba6d856b6871eaa6/model.safetensors) · [固定修订文件清单](https://huggingface.co/api/models/Qwen/Qwen3-0.6B/revision/c1899de289a04d12100db370d81485cdf75e47ca?blobs=true)
- `v01-server-20261214T033602Z-7941b87c` 与 `v01-server-20261214T034307Z-3ab070b4` 均在首个请求等待 300 秒后超时，run 退出 1。期间观察到 RoPE、Prefill、Decode 等 JIT 编译。第二次退出后，复用上游生成的 build.ninja，在个人 TVM FFI 缓存的对应 Radix 目录用虚拟环境的 `ninja -j1 minisgl__radix.so` 编译原版 CPU 扩展。
- `v01-server-20261214T035536Z-fb8aacdf` 的首个请求返回 HTTP 200，去掉思考标签后得到 `OK.`，与要求的 `OK` 相差一个句点，run 退出 1。三次失败的服务均已停止，整卡显存均回落至启动前的 12 MiB。

## 2026-12-13 部署记录

已发布版本 `48d4dd066f79622f603bb693850580fc8b5e07ce` 的服务器 CPU 验收为 8 项通过。本地复核了 `results/returned/cpu-20261213T113959Z-1044f847` 中的提交号、退出码和 SHA256。根据上次记录，远端 `env` 因下载托管 Python 3.12 超时而中止，失败日志在远端 `results/v01-server-20261213T1145Z/env.remote.log`。

### 当时的本地修复与验证（解释器回退已撤销）

本地修复禁止 uv 自动下载解释器，优先查找系统 Python 3.12，缺失时使用启动解释器。修正了首次执行 `all` 的创建顺序、虚拟环境软链接识别、Python 3.10 的流式 SHA256 计算和 RMSNorm 维度。服务启动前检查可见设备，清理时回收服务组长并保留整卡记录。新增可选的 `--v01-gpu` 流程，CPU 验收通过后才执行 GPU 阶段与结果回传。

Windows 上已通过 uv 锁定的 18 项 CPU 测试。离线创建临时环境时，找不到系统 3.12 后成功使用本机 3.13.1。使用 Python 3.10 语法规则检查了脚本和测试，未在 3.10 上运行新版本。设备、算子入参、清理和传输异常测试使用模拟对象或临时文件，不计入 GPU 验收。

## 早期 CPU 工作流

本地 Windows 工程仍是唯一源码目录。GitHub 复用已有仓库 `HarryWeasley3/AgentServe`，首个提交为 `e235974bbccaa2392a6faac762fce06ff87084cf`，共 15 个项目文件。`AGENTS.md` 只保留在本地，`.local` 辅助配置、登录信息、原始日志、虚拟环境、上游源码和下载缓存均未进入仓库；`.gitignore` 覆盖这些内容以及模型权重、编译缓存和大型结果文件。Mini-SGLang 继续固定为 `9a91cfafe754aa85daee49998176275667eb58f2`，其来源、许可证和固定策略与上一轮一致，未因仓库初始化而改变。

SSH 使用本地私有别名 `agentserve-server`，配置保存在未跟踪的 `.local/ssh_config` 中。登录使用本机已登记的 Ed25519 公钥，`BatchMode=yes` 下可直接执行远程命令，未覆盖已有密钥或授权，也没有在代码、配置和日志中保存密码。服务器个人目录已安装 uv 0.9.30，项目克隆到 `~/projects/AgentServe`，由 uv 基于系统 Python 3.10.12 独立创建 `.venv`，没有复制 Windows 的虚拟环境。

## 首次 CPU 验收结果

2026-12-13 10:46 UTC 执行一次完整工作流（`python .local/publish.py`，其末尾调用 `python scripts/workflow.py`），结果如下：

| 验收项 | 实际结果 |
| --- | --- |
| 本地提交与 GitHub 推送 | 本地 `main` 与 GitHub `refs/heads/main` 均为 `e235974bbccaa2392a6faac762fce06ff87084cf` |
| SSH 远程连接 | 别名 `agentserve-server`，公钥免密登录，退出码 0 |
| 服务器获取代码 | 首次克隆到 `~/projects/AgentServe`，使用 `git pull --ff-only origin main`，HEAD 与 GitHub 一致，工作区干净 |
| 三端提交一致 | 本地 = GitHub = 服务器 = `e235974bbccaa2392a6faac762fce06ff87084cf` |
| 远程 CPU 测试 | uv 0.9.30、CPython 3.10.12，Mini-SGLang 版本核对与 5 项 unittest 全部通过 |
| 结果回传与校验 | SCP 取回 `results/returned/cpu-20261213T104652Z-bab91877`，`exit.txt` 为 0，commit 与 SHA256SUMS 校验通过 |
| GPU 与公共环境 | 远程脚本显式设置 `CUDA_VISIBLE_DEVICES=''`，未创建计算进程；未使用 sudo，未修改系统环境、驱动或其他用户文件 |

本地同样的 5 项 CPU 测试在发布前通过。服务器上的 GPU 仍被其他用户的任务占用，本轮没有申请或使用任何显卡。
