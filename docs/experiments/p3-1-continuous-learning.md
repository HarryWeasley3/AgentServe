# P3.1 RTX 3060 连续服务在线成本学习与调度收益

## 1. 问题与假设

P2/P3 的正式结果显示：在 SLO 50 ms、margin 5 ms 的条件下，Slack Stealing 的最佳
`skip_output + budget 4096` 只有 2/3 次通过，目标最大输出间隔 49.67 ms；固定
`round_robin + skip_output + budget 512` 3/3 通过，目标最大输出间隔 48.01 ms。
P2 的每次运行只有一段有限的在线观测，不能回答“Slack 的失败有多少来自在线经验不足”。

P3.1 只改变**同一个服务进程内的成本历史保留方式**，不新增调度策略、不改变预测公式、
不引入 TCP 式动态 margin、不做 EWMA 参数搜索或多 SLO 扫描。它把问题拆成四组：

| 组 | 调度 | 成本历史 | P1 | budget |
| --- | --- | --- | --- | --- |
| A | Slack Stealing | 每个 Episode 后 Prefill、Decode 都恢复 post-warmup 基线 | skip_output | 4096 |
| B | Slack Stealing | 保留 Prefill；每个 Episode 后 Decode 恢复基线 | skip_output | 4096 |
| C | Slack Stealing | Prefill、Decode 都保留 | skip_output | 4096 |
| D | Round Robin | 无成本模型 | skip_output | 512 |

A/B 的差衡量 Prefill 历史的价值，B/C 的差衡量 Decode 历史的增量价值，C/D 衡量
“学到的自适应”相对固定策略。D_off（Round Robin + P1 off）作为可选补充，不在核心
480 Episode 中。

## 2. 连续服务与 Episode

- **Repeat**：一次服务启动、统一 warmup、post-warmup 成本基线快照、连续多个
  Episode、服务停止。正式实验每个组 4 个独立 Repeat，每个 Repeat 30 个 Episode。
- **Episode**：一次完整的目标流 + 长请求并发实验。目标输入 15 Token、输出 256 Token；
  长输入 3000 Token、输出 1 Token；目标第 3 个 scheduler token 时触发长请求；最大并发
  2；SLO 50 ms、margin 5 ms、EWMA alpha 0.2；Prefill 初始公式为 9 ms + 0.05 ms/token，
  Decode 初始 15 ms；Slack 候选 64/128/256/512/1024/2048 Token。
- 统一 warmup 与 P1/P2 一致。Slack 组在 warmup 结束、Episode 1 开始前抓取
  post-warmup 基线；A/B 之后的恢复使用同一份基线，而不是空模型。
- Episode 边界由服务外的控制文件触发：服务先确认没有活动请求、没有待处理的
  p2 timing（CUDA event 已 `query()` 完成）后，才记录、恢复或保留成本表；然后进入下
  Episode。调度器不增加新的调度策略或预测公式。p2 的成本/决策记录仍走原来的
  timing 路径；控制本身是实验控制面，不属于调度策略。
- 服务在 Episode 之间保持启动状态，不重启；仅控制表状态按组变化。D 不加载控制。
- 控制面使用独立线程轮询控制文件，只在没有活动 batch、没有 in-flight、没有待处理
  p2 timing 时读取/应用控制；调度入口不加锁，也不增加 CUDA `synchronize`
  （`v02_probe.py` 的 Recorder 仍有 JSONL 写入锁）。服务
  的 driver 协议保证控制确认前不会提交下一 Episode 请求，因此控制线程只在调度器
  空闲时改成本表。第一版曾以 Python `RLock` 串行化
  `_select_next_batch`/`_forward`/`_process_last_data`；第一次正式尝试在 A 组后半段
  观察到大量 70–295 ms 的 target 停顿（p2 batch 实际耗时仍约正常，无慢 forward），
  且 target 停顿正好落在无控制命令的 Episode 内。该锁是主要嫌疑；随后移除热路径
  锁、把控制线程改为只在完全空闲时轮询，A 组 15 Episode 验证的 target max 从
  72.0 ms 降到 48.3 ms，最终 Pilot 的 target max 为 47.1–53.4 ms。该失败运行保留。

## 3. 请求、缓存与正确性

正式实验使用 30 个目标/长请求对，所有组和 Repeat 共享同一输入序列。目标输入固定
15 Token，长输入固定 3000 Token；warmup_short=14 Token、warmup_long=3000 Token。
生成时逐一验证精确 Token 长度和唯一首 Token；60 个 Episode 请求加两个 warmup 的
首 Token 均不同，因此 Radix Cache 的跨 Episode 前缀匹配必须为 0。运行时逐请求
记录 `prefix_matched`、输入长度、输出数、缓存容量、淘汰和 P1 skip token 数；每个
正式请求要求真实 `prefix_matched=0`。Episode 的目标文本、长请求文本、scheduler
Token 序列和 Token 数均保留。

采样为温度 0、top_k=1、`ignore_eos=true`。本项目 P1 已记录 BF16/不同 FlashInfer
路径可能翻转近似并列的 logits。P3.1 把目标正确性、长请求文本差异和数值容差分
开处理，不能只凭客户端文本相同放行 scheduler token 缺失：

- 目标客户端文本 SHA256 与 target scheduler token 序列都记录；目标 scheduler
  shortfall（例如 255 vs 256）或目标 token 序列 mismatch 是**正确性失败**，
  `p3_analyze` 的 `target_correctness_pass=false` 并使分析退出 1；不再把
  `shortfall=1` 当作 BF16/overlap 容差。
- 长请求的 1 Token 输出也记录 SHA256；它与目标正确性分开，最终有 8 个 Episode
  的文本差异，已单列披露。
- 当前 Pilot 已观察到两类现象：
  1. 第一次 pilot 的 B 组 Episode 3 目标 scheduler 序列是
     `[1759, 22670, 4938, ...]`，恰好缺少第二个 token `2326`；A/C/D 为
     `[1759, 2326, 22670, 4938, ...]`。客户端文本碰巧相同，但这是 scheduler
     序列正确性失败，不是在末尾少最终 ack，也不能归为 BF16 数值路径（原因未
     确定）；该运行保留为失败。修正后驱动不再过滤此错误。
  2. 重跑 pilot 的 C 组 Episode 1 长请求 1 Token 输出文本与 A/B/D 不同，长度仍为
     1 Token；可能与 BF16 数值路径有关，现有证据不能独立确认，analysis 显式列出。

最终正式运行的目标客户端文本、target scheduler token 序列和 shortfall 全部通过
（target_correctness_pass=true）；长请求 8 个 Episode 的 1 Token 文本差异保留。

## 4. 指标定义

- 目标侧同时保留客户端与 scheduler 侧：客户端 content chunk 间隔、目标流最大间隔、
  ITL P95/P99、50 ms 违规数/率、累计超出时间、完整请求通过率；scheduler token 侧
  单独输出 engine ITL。长请求窗口内的目标最大间隔单独输出。
- 请求级 SLO Goodput：在声明的窗口内，只统计“目标客户端 content ITL 全部不超过
  SLO”的 Episode 的目标 content token，失败请求贡献 0 token，但所有目标请求的
  客户端 E2E 秒数仍计入分母。`analysis.json` 同时输出 token 级 goodput（不把违规
  间隔后的 token 计入分子）和运行级/Phase 窗口的聚合值。
- 聚合吞吐按 P1 口径：`(目标 scheduler 输出 token + 长请求输出 token) / 目标开始到
  两者较晚完成的 wall`。
- 预测误差：Prefill 优先用调度决策时的预测；Decode 大多数批次只有执行前 batch
  预测，使用该预测，并把 origin（decision/forward）、来源（initial/borrow/exact）、
  可用历史数、表项数、表项更新数一并输出。残差为 actual − predicted；正值为低估。
- 成本表：post-warmup 基线、每 Episode 结束前状态、reset 后状态、最终表项与每项
  有效更新次数都在 analyze JSON 中。
- 学习曲线按 Episode 1–5（initial）、6–15（learning）、16–30（late）分窗口；每个
  Repeat 独立保留，组间给中位数/范围，配对给 A−B、B−C、C−D 的重复级差异。

## 5. 实现与文件

- `scripts/p2_scheduler.py`：在 `CostModel` 增加预测来源、借用/精确、可用历史、
  表项和更新计数，`snapshot()/restore()/describe()`；Slack 记录两组 timing 的
  decision/forward 预测与来源；控制文件在 Episode 边界执行 baseline/episode_end。
- `scripts/v02_probe.py`：Recorder 对后台 p2 timing/control 线程的写入加锁，避免
  JSONL 交错。
- `scripts/p3_3060.py`：连续服务驱动、prompt 生成、A/B/C/D 计划、控制文件 ack、
  Episode manifest、行级统计与错误保留。
- `scripts/p3_analyze.py`：按 Episode/Repeat/Phase 分析预测、系统、缓存、正确性；
  输出 JSON、Markdown 和 SVG 学习曲线。
- `tests/test_p2_scheduler.py`、`tests/test_p3.py`：成本表来源/快照/恢复、控制
  语义、计划和 analyzer 单元测试。

## 6. Pilot

### 6.1 单组冒烟

`p3-3060-20261218T114616Z-smoke-A1`：A 组 1 个 Repeat、1 个 Episode。服务只启动
一次，warmup 后 baseline 控制生效，Episode 1 后 episode_end 将 Prefill/Decode 表
恢复到基线（Prefill 7→1 项，Decode 7→3 项）；282 条 p2 timing，清理释放确认。

### 6.2 第一次四组短 Pilot（保留失败）

`p3-3060-20261218T114853Z-pilot`：A/B/C/D 各 1 个 Repeat、3 个 Episode。A/C/D
完成，B 在 Episode 3 因为目标 scheduler token 255 != 256 失败。B 的目标客户端
文本 SHA256 与 A/C/D 相同（Episode 3 为 `71cd07a540e8af25`），目标 content chunk
均 255。进一步核对 scheduler 序列：B 在第二个 token 位置缺少 `2326`
（`[1759, 22670, 4938, ...]`），A/C/D 为 `[1759, 2326, 22670, 4938, ...]`。
这不是末尾最终 ack 少 1 个，也不能归为 BF16/overlap 容差；原因是 scheduler
序列少 token，具体原因未确定。该失败运行和原始 scheduler 日志原样保留；
修正后的驱动不再过滤 `target_scheduler_token_shortfall=1`，该错误会直接使运行失败。

### 6.3 重跑四组 Pilot

`p3-3060-20261218T115956Z-pilot`：四组均完成 3 个 Episode，清理释放 4/4；目标
客户端文本 3 个 Episode 均跨组一致，scheduler token shortfall 0；但 C 组 Episode 1
长请求的 1 Token 输出文本与其他组不同（`0f8c681764675a86` vs `2c16f3cac1d4fb2e`），
长度均为 1 Token。Analysis 明确把这条列为 `long_client_text_mismatch_episodes`。
不把 C 的这条差异算成学习收益。

Pilot 的 A/B/C/D 初始窗口（每 Repeat 内、跨 Repeat 中位数）：

| 组 | Prefill MAE | Decode MAE | exact | low>5ms | target max | long TTFT | 请求级 goodput |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 5.0697 | 1.9525 | 0.9568 | 0.0572 | 47.1451 | 268.2847 | 60.8183 |
| B | 4.0606 | 2.3969 | 0.9633 | 0.0796 | 48.7931 | 274.0226 | 37.6887 |
| C | 3.4610 | 2.1655 | 0.9736 | 0.0680 | 48.2008 | 277.5625 | 38.5914 |
| D | — | — | — | — | 50.4868 | 267.5495 | 21.8404 |

该 Pilot 每个组只有 1 个 Repeat、3 个 Episode，且 B/C/D 出现目标 SLO 破坏，数值只
用于检查链路，不作为正式结论。Pilot 的原始结果、SVG 曲线和 `analysis.md` 在
`.local/returned/p3-3060-20261218T115956Z-pilot/pilot/`。

### 6.4 控制锁失败与移除调度入口控制锁后的 Pilot

第一版控制线程在每次 5 ms 循环和调度入口都获取 Python `RLock`。第一次正式尝试
`p3-3060-20261218T121219Z-formal` 的 A 组 30 Episode 中，Episode 9 之后出现
多段独立于长请求窗口的 70–295 ms target 停顿；对 episode 19 的检查显示
target content/engine 最大间隔 295.8/295.6 ms，但 p2 timing 的 forward 实际耗时没有
超过 60 ms，说明不是慢算力，而是调度线程被控制面锁/线程抢占。这违反了 P3.1
“正常调度热路径不引入新同步”的约束，因此中止该次正式尝试；A/B 的已完成数据和
C 的部分原始数据保留为失败记录，不使用其性能结论。

随后移除 `_select_next_batch`/`_forward`/`_process_last_data` 的控制锁，控制线程
只在 `_p2_has_active_work()` 为假、且 p2 timing 清空时应用 baseline/episode_end；
调度入口完全不加锁。验证：

- 移除调度入口控制锁的 A 组 15 Episode（`lock-fix`）：target max 中位数 48.3 ms，target SLO
  通过 8/15，未再出现无 forward 慢的 70–295 ms 停顿。
- 最终移除调度入口控制锁的 A/B/C/D 3 Episode Pilot（`p3-3060-20261218T122537Z-pilot`）：
  A/B/C/D 全部 done、清理 4/4；target 文本、长请求文本、scheduler token 序列
  均无跨组差异，prefix 全 0。target max 中位数 A=47.37、B=47.11、C=53.45、
  D=50.71 ms；请求级 goodput A=62.0、B=62.8、C=17.6、D=21.1 tok/s。该 3 Episode
  Pilot 中 A/B 通过目标 SLO，C/D 未完全通过；C 的 Decode 历史保留反而使
  Decode MAE 升到 2.86 ms。由于每格只有 1 个 Repeat、3 个 Episode，这些只用于
  确认链路，不能作为正式结论。

该 Pilot 的原始结果、SVG 曲线和 `analysis.md` 在
`.local/returned/p3-3060-20261218T122537Z-pilot/pilot/`。

## 7. 正式实验

最终正式运行 `p3-3060-20261218T123134Z-formal`（移除调度入口控制锁的代码，
Recorder 仍有写入锁）：A/B/C/D × 4 个
Repeat × 30 Episode，计划 480 Episode，组顺序按 Repeat 轮转以平衡先后。结果、
原始路径、每 Phase/每 Repeat 的数值、配对差异和正确性结论见下方。

正式运行实际完成 16 个 Repeat、480 个 Episode，16/16 `done`，validation errors 0，
warnings 0，清理释放 16/16，GPU 空闲检查通过。目标客户端文本、target scheduler
token 序列、目标输出数和目标 256 Token 全部跨组一致（没有 BF16 target mismatch，
没有 target shortfall），`target_correctness_pass=true`；长请求 1 Token 输出仍有
8 个 Episode 的 client text 不一致（Episode 1、13、15、19、20、24、26、28），
长度均为 1 Token。这可能与 BF16 数值路径有关，现有证据不能独立确认；已保留在
`analysis.json` 的 `long_client_text_mismatch_episodes`，不当作调度收益。

脱敏的机器摘要和 11 张 SVG 曲线已复制到
[p3-1-analysis/analysis.md](p3-1-analysis/analysis.md)；原始 480 Episode
`scheduler.jsonl` / `rows.jsonl`、完整 `analysis.json` 和失败运行保留在本地
`.local/returned/p3-3060-20261218T123134Z-formal/` 与 3060 的
`results/p3-3060-20261218T123134Z-formal/`。

30 个 Episode 的 target prompt 产生 15 种 target client text（模型输出文本部分
重复）；每个 Episode 的 target 文本在 16 个组/Repeat 间完全一致。长请求 1 Token
文本除上述 8 个 BF16 Episode 外也跨组一致。
每请求的真实 `prefix_matched=0`；缓存/淘汰、GPU 温度/频率/功耗、p2 decision
候选与来源、成本表每项更新均在原始结果和分析 JSON 中。P3 的 8 个长请求文本
差异可能与 BF16 数值路径有关，不影响它的 3000 Token 输入和 TTFT 口径；具体
原因未独立确认。

### 7.1 四组 Phase 窗口（跨 4 个 Repeat 的中位数；范围见 analysis.json）

| group | period | target max ms | long TTFT ms | request goodput tok/s | prefill MAE ms | decode MAE ms | exact | aggregate TPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | initial | 50.05 | 325.8 | 22.90 | 4.18 | 2.03 | 0.952 | 56.73 |
| A | learning | 49.38 | 316.1 | 33.45 | 3.91 | 2.00 | 0.953 | 56.18 |
| A | late | 52.78 | 304.0 | 21.87 | 3.89 | 1.72 | 0.952 | 57.15 |
| B | initial | 50.98 | 372.1 | 16.32 | 2.43 | 1.91 | 0.974 | 56.33 |
| B | learning | 54.27 | 370.4 | 22.70 | 1.93 | 2.26 | 0.982 | 55.93 |
| B | late | 55.70 | 353.9 | 18.41 | 2.79 | 2.29 | 0.984 | 55.76 |
| C | initial | 55.05 | 334.3 | 9.92 | 3.22 | 2.69 | 0.983 | 53.21 |
| C | learning | 57.17 | 320.4 | 15.76 | 2.36 | 1.92 | 0.997 | 56.17 |
| C | late | 55.20 | 334.5 | 20.82 | 1.96 | 1.55 | 0.9996 | 57.96 |
| D | initial | 50.39 | 269.8 | 28.88 | — | — | — | 61.22 |
| D | learning | 49.59 | 268.0 | 35.29 | — | — | — | 59.49 |
| D | late | 48.81 | 268.5 | 34.98 | — | — | — | 61.08 |

每组的 target 请求级 SLO 通过率均值（4 个 Repeat）为 A=0.500、B=0.358、C=0.333、
D=0.517。每 Repeat 的完整请求级 goodput、token goodput、通过率和聚合吞吐见
`analysis.md` 与 `analysis.json`；A/B/C/D 的 Repeat 顺序已轮转。

### 7.2 配对差异（left − right；每个周期按 Repeat 配对）

- A−B：learning 的 target max 中位数差 −4.39 ms（A 更好），但 A 的 prefill MAE
  高 2.02 ms；A 的 long TTFT 低 53.9 ms。即 B 的 prefill 历史降低 MAE，却使
  target max 与长请求 TTFT 变差。
- B−C：learning target max 差 −2.30 ms（B 更好），late 仅 +0.09 ms；C 的
  prefill/decode MAE 在 late 更低（1.96/1.55 vs B 2.79/2.29），但 target max
  仍比 A 和 D 差；Decode 历史保留没有转化为更好的调度。
- C−D：learning target max 差 +5.96 ms（C 更差），long TTFT 高 50.8 ms，
  request goodput 低 22.4 tok/s，aggregate TPS 低 3.40；固定 D 仍是最好的。

### 7.3 触发时机漂移（必须保留的混杂）

Codex 复核和本轮 analysis.json 都确认：驱动调用 P1 的
`wait_for_target_token_event_robust()` 时每次都从文件 0 偏移重扫不断增长的
`scheduler.jsonl`，因此“看到第 3 个 target token”的观察点越来越晚，长请求实际
进入 scheduler 时目标已经输出更多 token。分析 JSON 的
`trigger_observation_delay_ms`（`trigger_perf - trigger_event_t`）与
`target_tokens_at_long_start` 已保留：

| group | initial delay / target tokens | learning delay / target tokens | late delay / target tokens |
| --- | --- | --- | --- |
| A | 9.4 ms / 3 | 18.5 ms / 4 | 123.7 ms / 10 |
| B | 7.9 ms / 3 | 19.4 ms / 3.5 | 123.2 ms / 10 |
| C | 8.3 ms / 3 | 20.4 ms / 3.8 | 123.9 ms / 10 |
| D | 9.5 ms / 3 | 9.3 ms / 3 | 37.4 ms / 5 |

（`target_tokens_at_long_start` 与 Codex 的“约 11–12/7”差异来自计数边界是 long
HTTP 开始还是实际 scheduler 进入；两者都表明 late 阶段 A/B/C 的触发点明显
晚于 D，且 `12_r03_D` Episode 2 的触发事件实际对应第 4 个 target token。）

因此 P3 的 late 阶段 C/D、B/C 对照和“持续服务/在线历史”的解释存在触发进度
混杂。Codex 明确要求保留现有 480 Episode、不重跑 GPU；driver 已改为使用
`SchedulerTail` 的持久偏移增量观察 target token（不再从 0 重扫），未来运行时
可消除该漂移；本正式数据的触发偏差由 analysis.json 单列，不能据此做强因果结论。

### 7.4 正确性、缓存与失败

- target 客户端文本、target scheduler token 序列、shortfall 均无跨组差异，
  `target_correctness_pass=true`；
  480 个目标请求均 `prefix_matched=0`；target 输出 256（client content 255，
  P1/P2 已记录的客户端少收末尾 ack 仍存在），长请求输出 1。
- 长请求 1 Token 文本有 8 个 Episode 的差异，可能与 BF16 数值路径有关（现有
  证据不能独立确认）；这些 Episode 的输入长度、TTFT 计算、target 窗口和 SLO
  口径不受影响，但逐 Token 文本不是全组相同。
- 成本表/控制证据：A 每 Episode Prefill/Decode 恢复到 post-warmup 基线；
  B 保留 Prefill、恢复 Decode；C 两者保留；D 无控制。每条
  `p2_cost_control` 的 `state`/`after`/`restored`、每项更新次数和 baseline 表均在
  原始 `scheduler.jsonl` 与 analysis.json；A/B/C 的 reset 语义未出现漂移。
- 缓存：各组均有真实淘汰（Repeat 0 的 Evict 次数 A=42、B=48、C=58、D=28），
  所有请求 `prefix_matched=0`；长度、首 Token、跳过 token 和 cache 容量均被记录。
  因此没有“长请求通过缓存命中绕过 Prefill”的污染。
- 资源：16 个 Repeat 清理释放；GPU 监控无错误行；热/功耗/频率字段在结果中。
- 第一次正式尝试 `p3-3060-20261218T121219Z-formal` 的控制器锁失败记录保留：
  其 A 组后半段出现独立于长请求窗口的 70–295 ms target 停顿，已在第 6.4 节
  记录，不进入最终结论。

## 8. 结论

**Prior Slack 失败有多少可归因于在线经验不足？** 本实验没有建立“在线经验不足
是 P2 Slack 失败主因”的证据；也不能给出一个因果占比。描述性结果是：A 不做
跨 Episode 历史保留，target max 为 50.05/49.38/52.78 ms（initial/learning/late），
请求级 SLO 通过率均值 0.500；B 保留 Prefill 为 50.98/54.27/55.70 ms、0.358；
C 保留两者为 55.05/57.17/55.20 ms、0.333；D 固定 Round Robin 为
50.39/49.59/48.81 ms、0.517。A 不是经验最多的组，却在 initial/learning 比 B/C
更好；C 的 exact match 最高（late 99.96%），target SLO 仍差于 A/D。因此这组
受控对比**没有观察到跨 Episode 历史保留带来稳定 SLO 收益**；但触发时机漂移
（late A/B/C 约 123.8 ms、D 约 37.4 ms；A/B/C 长请求到达时目标已输出约 10 个
scheduler token，D 约 5 个）以及持续服务/缓存/热状态混杂，使得不能据此断言
在线历史与 P2 Slack 失败“无关”，也不能排除历史保留以外的预测模型、余量、
策略或系统原因。

**P3 固定 D 与 P2 固定 D 的差异**（P3 通过率 0.517 vs P2 3/3）只能作为跨实验
差异记录。P3 固定 D 同样经历了连续服务、真实缓存淘汰和长时负载，但没有做
“P3 vs P2 单变量”隔离；现有数据不能单独证明持续服务、缓存淘汰或热状态导致了
退化。它也不能被 B/C 的在线历史问题替代。

**预测改善是否转化为调度收益？** 观察到的是“预测指标改善但未观察到稳定 SLO
收益”，并且该观察受触发漂移混杂。B 的 Prefill MAE 低于 A（initial 2.43 vs
4.18、learning 1.93 vs 3.91）、exact match 更高（0.974/0.982），但 target max
更高（learning 54.27 vs 49.38）、请求级 goodput 更低；C late 的
Prefill/Decode MAE 降到 1.96/1.55 ms、exact 0.9996，但 target max 55.20 ms、
goodput 20.82 tok/s，差于 A 的 52.78 ms/21.87 tok/s 和 D 的 48.81 ms/34.98。
固定 D 在本次运行的综合表现最好。可保留的结论是：**在这组 3060/50 ms/
margin 5 的配置下，历史保留改善了部分预测指标，但没有观察到稳定的 SLO
收益；固定 Round Robin 仍然较好。** 不能把这解释成“在线历史/预测精度已被
排除为 P2 Slack 失败的原因”。

**适用边界和未完成项**：这是单卡 RTX 3060、Qwen3-0.6B BF16、30 Episode × 4
Repeat、固定 SLO 50 ms/margin 5/EWMA 0.2 的结果；没有引入新调度策略、预测模型、
TCP 式动态 margin、多 SLO 或 EE 参数搜索。D_off 没有运行。目标 scheduler token
shortfall（第一次 pilot 的 B 组缺第二个 token 2326）是正确性失败、原因未确定；
最终正式运行 target 正确性通过。长请求 1 Token 的文本差异 8 个 Episode 可能与
BF16 数值路径有关，原因未独立确认。触发延迟漂移由 driver 的增量读取修复
（验证在 future run 生效）；按 Codex 要求保留现有 480 Episode、不重跑 GPU，
只对现有数据补充触发偏差并收敛结论。第一次正式尝试的控制器锁停顿以及
P2/P3 的所有失败记录均保留。下一步若继续，应先隔离固定 D 与 P3 系统/触发
因素，再检查 margin/剩余预算/长 Prefill 交互，而不是继续做成本表参数搜索。

## 9. 相关资料与边界

以下资料在 2026-12-18 访问核对，只作为 P3.1 设计背景，不在本轮实现新控制器：

- SLOWeave, *Deadline-Aware Adaptive Prefill Chunking for Efficient Large Language
  Model Serving*, arXiv:2609.07883, 2026-09-07,
  <https://arxiv.org/abs/2609.07883>. 它要求准确的 iteration cost predictor 来选最大
  feasible chunk；P3.1 只检验现有 Slack 成本模型的在线历史价值，不改变选择策略。
- DLFP, *Decode-Latency Feedback Prefill: A Model-Free Controller and Its
  Generalization Limits*, arXiv:2609.38386, 2026-09-29,
  <https://arxiv.org/abs/2609.38386>. 报告了模型无关反馈在 Qwen3-0.6B 上的收益以及
  在 8B/32B/TP 配置上的负泛化；P3.1 不引入该控制器，只把 C/D 作为学习自适应 vs
  固定策略的实际对照。
- VelServe, *Taming Decode Jitters in LLM Inference with Tail-Calibrated
  Scheduling*, arXiv:2611.18392, 2026-11-13,
  <https://arxiv.org/abs/2611.18392>. 它用测得的 iteration tail 留头寸并优先短
  等待 Prefill；P3.1 不做动态 margin/tail calibration，保留原始 margin=5。
- Reservoir, *Tokens in the Bank: Cumulative Deadlines and Slack Reserves for
  Chunked-Prefill LLM Serving*, arXiv:2612.10091, 2026-12-06,
  <https://arxiv.org/abs/2612.10091>. 它把快速迭代累积的 slack 和残差分位数 reserve
  用于吸收低估；P3.1 的 A/B/C 只测“历史是否保留”，不实现 reserve，正是为了先回答
  预测历史价值这一前置问题。
- RFC 6298, *Computing TCP's Retransmission Timer*,
  <https://datatracker.ietf.org/doc/html/rfc6298>. P3.1 沿用固定 EWMA alpha=0.2，
  不做 TCP 式 RTO/动态 margin，也不做参数搜索。

与 P2/P3 基线相同，本文中的 GPU 数据只来自单张 RTX 3060 Laptop 6 GB、Qwen3-0.6B
BF16、Mini-SGLang 固定提交；不把 3060 的结果外推到 4090 或多卡。

## 10. 复现

本地单元测试：

```powershell
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe -m unittest \
  tests.test_p2_scheduler tests.test_p3 tests.test_p2_analyze \
  tests.test_p2_3060 tests.test_p2_p1_composition tests.test_p1_3060 tests.test_p1_lightweight
```

3060 驱动：

```bash
.venv-v01/bin/python .local/p3-runtime/scripts/p3_3060.py run \
  --gpu GPU-... --model ... --out /mnt/f/llxxll/AgentServe/results/<id> \
  --phase formal --groups A,B,C,D --repeats 4 --episodes 30 \
  --prompt-episodes 30 --slo-ms 50 --keep-going ...
```

分析：

```bash
.venv-v01/bin/python .local/p3-runtime/scripts/p3_analyze.py --in <phase-dir>
```

原始 `results/` 和回传的 `.local/returned/` 不提交；仓库只保留代码、测试、设计/结果
摘要和必要的脱敏图表。
