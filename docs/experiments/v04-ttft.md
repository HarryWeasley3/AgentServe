# V0.4 离线 TTFT 测量分析

## 背景与问题

V0.2 的基准脚本在 `client.jsonl` 中记录了客户端侧的 `ttft_ms`、`e2e_ms`、`tpot_ms` 等时长，同时 `scheduler.jsonl` 记录了引擎进程内的到达、调度、前向、同步与逐 token 时间戳。两端各自使用的时钟不同，事件命名也容易让人把某个差值误读成“纯排队时间”或“纯 GPU 时间”，因此需要一套只读、可审计的离线分析工具，把客户端记录、引擎事件与原有基准窗口的统计口径统一起来，并明确标出哪些量可以比较、哪些量只能作为区间或合计残差。本轮交付的 `scripts/v04_ttft.py`、`tests/test_v04_ttft.py` 与本文件即围绕这一目标完成，不运行新的 GPU 实验，也不修改任何原始产物。

本次验证使用主工作区 `results\returned\` 下两轮已回传的 GPU 数据，均严格只读：第 1 轮目录为 `results\returned\v02-server-20261214T172644Z-9c560d55`，`run.json` 记录 `status=done`、`failures=[]`、commit `3d6ff599072acbfd53e126ffdc468e0c1791fdf0`、GPU `NVIDIA GeForce RTX 4090`，运行时间为 `2026-12-14T17:28:06Z` 到 `2026-12-14T17:48:38Z`，profile 顺序为 `radix, naive, radix-set, radix-heap, pressure, pressure-set, pressure-heap`，7 个 profile 全部完整。第 2 轮目录为 `results\returned\v02-server-20261214T174900Z-8ce3349c`，`run.json` 记录 `status=failed`，唯一失败项为 `naive: RuntimeError: 无法确认指定显卡空闲，请重新核对资源占用`，profile 顺序为 `pressure-heap, pressure-set, pressure, radix-heap, radix-set, radix, naive`，时间从 `2026-12-14T17:50:17Z` 到 `2026-12-14T18:12:49Z`，其中 `profiles/naive` 是空目录，没有 `profile.json`、`scheduler.jsonl` 或场景数据，其余 6 个 profile 完整。第 2 轮的 `run.remote.log` 显示 GPU 空闲检查连续 6 次失败，因此 `naive` 没有启动，这是实验运行阶段的资源占用问题，不是分析工具的读取错误。

## 工具结构、输入输出与保护

`scripts/v04_ttft.py` 只用 Python 标准库，入口为 `main(argv=None)`，位置参数是原始 run 目录，可选参数 `--out` 指定一个新的输出目录。工具通过 `InputReader` 以只读方式打开输入文件，对每个实际读取的文件记录字节数和 SHA256，并区分缺失文件、坏 JSON 行、非对象行、空行与读取错误；不会在输入目录内创建临时文件或缓存。报告顶层包含工具名与版本 `v04_ttft 0.4.0`、输入清单、`SEMANTICS` 口径说明、`run` 元数据、`totals` 汇总与逐 profile 结果。每个 profile 下依次记录 `profile_meta`、`scenarios`、`scheduler`、`client_overall`、`pairing` 和 `notes`；每个场景下记录 `client`、`scheduler`、`bench`、`spec` 以及该场景的配对结果。

CLI 有两条输出路径。不传 `--out` 时，工具把完整报告 JSON 直接写到 stdout（`ensure_ascii=False`、`allow_nan=False`、缩进 2），不写任何文件，退出码为 0。传入 `--out` 时，工具先完成分析，再以 `exist_ok=False` 创建目标目录，写入 `report.json` 和 `report.md`，并在 stdout 输出一段简短摘要 JSON。`validate_out_dir` 会拒绝已经存在的目录，也会拒绝位于输入 run 目录内部的路径，此时打印中文错误并以退出码 2 结束，不写入任何文件；输入目录本身不存在同样退出码 2；写入阶段失败则退出码 3。本次验证时 `--out results/v04-ttft-20261215/run1` 和 `run2` 均返回退出码 0，摘要分别显示第 1 轮 `profiles=7, profiles_ok=7, profiles_missing=0, scheduler_audit_total=0`，第 2 轮 `profiles=7, profiles_ok=6, profiles_missing=1, scheduler_audit_total=0`；对已存在的 `run1` 目录再次执行 `--out` 返回退出码 2，把 `--out` 指向第 1 轮输入目录下的 `should-not-write` 子目录也返回退出码 2 且目录未被创建，对不存在的输入目录返回退出码 2。默认 stdout 模式与 `run1/report.json` 逐字节一致，长度 1,024,859 字节，SHA256 为 `ca023189090b4bc18c205dab20e0bf7f54712446ec86d246c4faebefe663a489`。

工具对输入缺失采取不补造数据的方式。缺失的 profile 目录或文件会在 `missing_artifacts` 和报告中明确列出，状态记为 `missing`，配对状态为 `none`，不会崩溃。第 2 轮空目录 `naive` 的 `missing_artifacts` 为 `profiles/naive/profile.json` 与 `profiles/naive/scheduler.jsonl`，`client_total_rows=0`，没有场景条目；工具仍然完整分析了其余 6 个 profile。

## 事件语义与审计结果

`client.jsonl` 的 measured 行通过 `key` 与 `scheduler.jsonl` 的 `arrive`、`schedule`、`token` 关联。`key` 是 prompt token ids 的 SHA1 前 16 位，warmup 行也使用同样的 key 生成方式，因此同一个 profile 内不同场景的 warmup 可能复用相同的 key。当前产物中没有任何 SSE uid 字段，全量扫描未发现 uid 字段，所以配对只能依赖 `key`、`uid` 和场景边界，不能依赖流式响应里的请求标识。工具统计的事件种类包括 `boot, idle, arrive, match, alloc, schedule, forward, process, cache, token, sync, evict`，其中 `evict` 可以为 0。工具对 `scheduler.jsonl` 做两遍审计：第一遍逐行检查 JSON 结构、时间戳单调性、负 `dt`、非法或缺失的 `t`/`dt`、`schedule` 的 `phase` 取值、`n` 与 `reqs` 长度关系以及重复 arrive uid；第二遍检查每个 arrived uid 是否都有 schedule、prefill schedule 与 token，检查 token 是否早于 arrive 或早于首个 prefill schedule，检查 schedule 是否早于 arrive，以及是否存在孤儿 token/schedule。批次分布只使用 `schedule.reqs` 中的 uid 归属，不依赖事件顺序或相邻事件猜测批量。

审计时发现一个需要修正的细节：真实数据中 `phase=None` 的空调度事件有 `t`、`n=0` 和 `dt`，但不携带 `reqs` 字段。最初的实现把缺少 `reqs` 一律记为 `schedule_missing_reqs`，导致第 1 轮出现 277、第 2 轮出现 225 个“异常”。核对原始事件后确认这是正常的空转调度记录，而不是缺失数据；工具改为仅在“`phase=None` 且 `n=0` 的空调度”这种情形外才把缺失或非法类型的 `reqs` 计为异常，并把这些 `phase=None` 事件单独列入 `batch_stats.none`，不计入 prefill/decode 有效批次分布。修正后两轮真实数据的 `scheduler_audit_anomalies` 均为空对象，`scheduler_audit_total=0`，所有坏 JSON 行数也为 0。

两轮 13 个完整 profile 的事件总数与审计结果如下（第 1 轮 7 个 profile 全部完整，第 2 轮 6 个完整，另有 1 个 `naive` 空目录）。第 1 轮中 `radix` 有 22,292 个事件，其中 `arrive` 105、`schedule` 3,009、`token` 6,880；`naive` 有 22,185 个事件；`radix-set` 有 22,258 个事件；`radix-heap` 有 21,966 个事件；`pressure`、`pressure-set`、`pressure-heap` 各有 9,492 个事件。第 2 轮中 `radix` 有 21,954 个事件，`radix-set` 有 21,986 个事件，`radix-heap` 有 22,203 个事件，三个 pressure profile 各有 9,492 个事件。所有完整 profile 的 `partition.ok` 均为 `true`，即按 `profile.json` 中的场景顺序与每个场景的 client 行数切分 `arrive` 后，每个场景切片的 arrive key 多重集合与 client 行 key 多重集合完全相等，arrive 总数等于 client 行总数；其中 S4 的 client 文件行序按完成顺序写入，与 arrive 顺序不同，因此工具只要求多重集合一致并记录 `order_match`，不要求顺序一致，也不按 arrive 顺序逐个对位。

为了核对 warmup，注意到 scheduler 事件没有 warmup 标记，且同一 profile 内跨场景会重复出现相同的 warmup key，所以工具采用“场景顺序 + 每个场景 client 行数”切分 arrive，再在每个场景切片的开头 `warmup_count` 个 arrive 上比较 warmup key 多重集合，同时利用 client 行里的 `warmup=1` 标记识别 warmup 行本身。实测两轮全部完整 profile 的 warmup key 多重集合都能与各自场景的 warmup 行一致。对 S1、S2、S3 来说 arrive 顺序恰好与 client 文件顺序一致，但工具不把这个巧合当作规则，S4 则是明确的顺序不同案例。

batch 规模与 chunked prefill 的实测结果如下。第 1 轮 `radix` 的 prefill 批次为 103 个，请求槽位 105，批大小分布为 `{1: 101, 2: 2}`，chunked prefill 请求数为 0；`naive` 的 prefill 批次为 95，请求槽位 114，批大小分布为 `{1: 79, 2: 13, 3: 3}`，chunked 请求数为 9（uid 为 47, 51, 55, 59, 65, 68, 70, 73, 75）；`radix-set` 的 prefill 批次为 95，请求槽位 113，分布 `{1: 80, 2: 12, 3: 3}`，chunked 请求数为 8；`radix-heap` 的 prefill 批次为 96，请求槽位 113，分布 `{1: 83, 2: 9, 3: 4}`，chunked 请求数为 8；三个 pressure profile 各有 26 个 prefill 批次，全部为单请求批，chunked 请求数均为 0。第 2 轮 `radix` 的 prefill 批次为 95，请求槽位 114，分布 `{1: 78, 2: 15, 3: 2}`，chunked 请求数为 9；`radix-set` 的 prefill 批次为 96，请求槽位 113，分布 `{1: 81, 2: 13, 3: 2}`，chunked 请求数为 8；`radix-heap` 的 prefill 批次为 93，请求槽位 115，分布 `{1: 76, 2: 12, 3: 5}`，chunked 请求数为 10。`phase=None` 的空 schedule 事件数量分别为第 1 轮 `radix 47, naive 52, radix-set 52, radix-heap 48, pressure 系列各 26`，第 2 轮 `pressure 系列各 26, radix-heap 51, radix-set 48, radix 48`。decode 批次方面，例如第 1 轮 `radix` 有 2,859 个 decode 批、请求槽位 6,775、批大小 1 到 8 均有出现（`{1: 1447, 2: 522, 3: 19, 4: 475, 5: 276, 6: 5, 7: 3, 8: 112}`）；三个 pressure profile 的 1,526 个 decode 批全部为单请求批。

`forward` 与 `sync` 事件的 `dt` 是整批事件耗时，工具只把它们按 phase 汇总为分布，不把整批耗时归因到单个请求；配对或请求级分析只使用 `schedule` 与 `token` 的 uid 时间戳。两轮完整 profile 的 `forward`/`sync` 都没有非法的 `dt` 或负 `dt`，`schedule.n` 与 `len(reqs)` 在真实数据中完全一致，没有重复 arrive uid、孤儿事件或顺序违规。仅 `process` 事件计数在配对时按 phase 记录，用于交叉核对批次数量。

## 客户端 TTFT 的实际截止点与区间边界

旧客户端的 `ttft_ms` 不能简单理解为“首个非空内容 chunk 的到达时间”。核对 `scripts/v02_bench.py` 的流式解析实现（约在 104-152 行）可知：客户端在发起请求前记录 `perf_counter()`，逐个解析 SSE `data:` 项，每解析一个 data 项就累加 `sse_events`，并在解析第一个 data 项时记录 `first_chunk`；如果该项带有 `finish_reason`（非 None），只累加 `finish_chunks` 并跳过后续；只有 `finish_reason` 为空时，才把该 data 项视为首 token 项并记录 `first_token`，之后才提取 `delta.content` 中非空的部分累积文本。也就是说，实测的 `ttft_ms` 截止到“首条 `finish_reason` 为空的已解析 SSE data 项”，这一项可能只包含 role、content 为空，产物中也没有保存 SSE payload 或逐事件时间戳，事后无法验证它是否包含非空内容。此外 `v02_bench.py` 第 9 行的 docstring 写的是“第一个含 content 的流式 chunk”，与第 104-152 行的实际行为不一致，`SEMANTICS` 中已明确记录 `v02_bench.py:9` 与 `scripts/v02_bench.py:104-152` 的这处差异，工具在文案和报告里均不把 `ttft_ms` 标成“首个非空内容 chunk”。

引擎侧的两个区间同样按可核查的时间戳边界定义。`arrive_to_first_schedule_prefill_ms` 是同一 profile 调度进程内 `arrive` 到该 uid 第一次出现在 `schedule(phase="prefill")` 的 `reqs` 列表中的时间差。这段时间包含请求到达后的排队等待、调度器选出该请求并做匹配与首批准备的整个过程，因此它不等于“排队等待本身”，也不应被当作与客户端无关的纯队列延迟。`first_schedule_to_first_token_ms` 是首次 prefill schedule 到该 uid 第一条 `token` 事件的时间差；对于被 chunked prefill 拆成多次 prefill schedule 的请求，首次 prefill schedule 之后的后续分片、与其他请求的 overlap 干扰、处理与发送 token 前的记录开销都在这个区间内，因此它不是 GPU forward 的纯计算时间。原始 scheduler 事件只保存 `schedule` 完成并发射后的时间，没有 GPU 开始或结束时间戳，工具据此在报告中明确说明这些区间包含哪些因素。

配对后的 `client_minus_engine_arrive_to_first_token_ms` 是客户端 `ttft_ms` 减去引擎同域 `arrive_to_first_token_ms` 得到的差值，工具将其标记为“客户端与引擎两端合计残差”。它把客户端解析 SSE 的边界、时钟起点、网络与进程调度、引擎侧未拆分的排队与处理等全部未拆分因素混在一起，报告中明确禁止把它推断或归因为任何单一阶段。不同 profile 的 scheduler 时钟来自不同进程的 `perf_counter()`，彼此不可比较或相减，工具不输出跨 profile 的时间差或分位数之差。为了验证工具不会因绝对时钟偏移改变统计量，单元测试构造了时钟起点相差很大的两份相同事件数据，确认各区间与残差的分位数保持不变。

## 全局 key 歧义策略与 S3 重复 key 排除

配对规则要求在整个 profile 内同时满足几个条件：measured 行的 key 全局唯一，不能与 warmup 行、error 行或同一 profile 的其他 measured 行复用；同一 key 不能跨场景出现；scheduler 侧同一 key 只能有一次 arrive，uid 不能重复，场景切分必须一致，且该 arrive 必须属于对应场景。任一条件不满足时，该行会被记入排除列表，并给出主要排除原因与完整原因列表；对于 key 级问题，还会在 `ambiguous_keys` 中汇总 client 侧行数、涉及场景、scheduler arrive 次数与原因。配对不依赖客户端时长数值是否合法：只要 key 与 scheduler 归属关系可以确定，就会形成 pair，客户端 `ttft_ms` 非法的 pair 在 `client` 字段中不给出数值并标记残差不可用，引擎时长缺失或顺序违规的 pair 也保留配对记录但把 `residual_reason` 标为 `engine_duration_invalid`，残差统计中的 `excluded.unavailable` 会记录这些不可用数量。这样可以把“归属不确定”和“归属确定但数值不可计算”区分开。

S3 场景的 `pressure`、`pressure-set`、`pressure-heap` 三个 profile 正是重复 key 的案例：每个 profile 有 26 条 client 行，其中 2 条 warmup、24 条 measured；24 条 measured 行只对应 8 个唯一 key，每个 key 重复 3 次，scheduler 也有 26 次 arrive、10 个不同 key（包含 warmup 的两个 key），每个 measured key 同样对应 3 次 arrive。两轮中这三个 profile 的 `pairing.status` 都是 `excluded`，`paired_count=0`、`excluded_count=24`，`ambiguous_keys_total=8`，24 条排除记录的主要原因是 `duplicate_measured_key`，完整原因中同时包含 `duplicate_measured_key` 与 `scheduler_key_not_unique`。工具没有强行按到达顺序给重复 key 建一一对应关系，也没有用第一对 key 代替全部重复请求，而是把这些行从配对残差中整体排除；与此同时，客户端侧的 `ttft_ms` 统计仍基于全部 24 条 measured 行保留在场景报告中（例如第 1 轮三个 profile 的整场景 `ttft_ms` p50/p95/p99 分别为 pressure `58.264/70.668/70.983 ms`、pressure-set `64.612/84.596/93.210 ms`、pressure-heap `211.242/308.275/326.598 ms`），引擎侧 26 条请求（含 2 条 warmup）的同域时长与事件统计也完整保留（同轮 `arrive_to_first_token_ms` 的 p50/p95 分别为 pressure `37.471/47.634 ms`、pressure-set `42.383/59.907 ms`、pressure-heap `92.379/192.250 ms`），只是不输出配对残差与跨端比较。第 2 轮三个 pressure profile 同样为 `excluded`、24 条排除、8 个唯一 measured key，客户端的整场景 `ttft_ms` p50/p95/p99 分别为 pressure-heap `56.528/66.131/71.604 ms`、pressure-set `91.102/109.932/118.718 ms`、pressure `138.392/191.885/209.928 ms`，引擎侧 `arrive_to_first_token_ms` 的 p50/p95 分别为 pressure-heap `35.033/43.417 ms`、pressure-set `40.998/44.682 ms`、pressure `61.188/86.796 ms`。口径边界方面，S3-reuse 的重复 key 目前整体标记为 excluded，因为用于配对的 `key` 对同一 prompt 的第 1、2、3 次访问完全相同，客户端行虽带 `index`/`turn` 序号，scheduler 侧 `arrive` 却没有对应的访问次序字段，无法可靠区分第 1/2/3 次访问并建立一一对应；后续若要做配对统计，需要引入能区分第 1、2、3 次的请求键（或等价的访问次序标识），否则只能维持当前这种两侧独立统计、不做跨端配对残差的处理方式。

第 1 轮 4 个基础 profile 的配对状态均为 `paired`：每个 profile 93 条 measured 行全部配对、0 条排除、`ambiguous_keys_total=0`，按场景配对数都是 `S1-multiturn 5, S2-c1 16, S2-c2 16, S2-c4 16, S2-c8 16, S4-arrivals 24`；第 2 轮 3 个基础 profile 也是同样的 93 条全部配对、0 排除。基础 profile 的 S4 场景中，client 共有 26 行（2 条 warmup、24 条 measured），measured 里 20 条 `stream=arrival`、4 条 `stream=background`，工具在场景 `by_stream` 中分别汇总；例如第 1 轮 `radix` 的 S4 `ttft_ms` p50 为 arrival `44.951 ms`、background `67.546 ms`，配对残差按 stream 统计为 arrival 20 条 p50 `26.507 ms`、p95 `29.673 ms`，background 4 条 p50 `32.973 ms`、p95 `46.671 ms`。值得注意的是 S4 的 `e2e_ms` 因 background 请求输出较长可达数秒，这是正常现象，工具不把 `e2e_ms` 混入 TTFT 统计，并且吞吐率始终使用 `bench.json` 的 `measure_wall_s`（正式测量窗口，不含 warmup）而非包含预热的 `wall_s`。

## 两轮真实数据的统计结果

第 1 轮 7 个 profile 的客户端 `ttft_ms` 汇总、配对状态与配对残差如下（所有数值单位为毫秒，`ttft` 基于各 profile 的 93 条或 24 条 measured 行；配对残差仅基础 profile 存在）：

| profile | 场景数 | measured 行 | 配对状态/配对/排除 | 客户端 ttft p50/p95/p99 | 引擎 arrive→first_token p50/p95 | 配对残差 p50/p95 |
|---|---|---|---|---|---|---|
| radix | 6 | 93 | paired/93/0 | 53.334 / 84.884 / 91.599 | 26.002 / 48.955 | 27.274 / 45.639 |
| naive | 6 | 93 | paired/93/0 | 95.436 / 219.060 / 318.625 | 42.584 / 98.065 | 49.083 / 109.119 |
| radix-set | 6 | 93 | paired/93/0 | 60.242 / 112.012 / 131.531 | 34.124 / 59.252 | 29.382 / 64.777 |
| radix-heap | 6 | 93 | paired/93/0 | 83.993 / 129.613 / 141.987 | 36.996 / 62.242 | 50.867 / 86.798 |
| pressure | 1 | 24 | excluded/0/24 | 58.264 / 70.668 / 70.983 | 37.471 / 47.634 | 不输出（重复 key） |
| pressure-set | 1 | 24 | excluded/0/24 | 64.612 / 84.596 / 93.210 | 42.383 / 59.907 | 不输出（重复 key） |
| pressure-heap | 1 | 24 | excluded/0/24 | 211.242 / 308.275 / 326.598 | 92.379 / 192.250 | 不输出（重复 key） |

第 1 轮各基础 profile 的 `arrive_to_first_schedule_prefill_ms` 与 `first_schedule_to_first_token_ms` 的 p50 分别为：`radix` 2.306 / 23.632，`naive` 4.021 / 37.901，`radix-set` 3.234 / 28.719，`radix-heap` 3.723 / 31.430；三个 pressure profile 虽然不配对，其引擎侧 26 条请求的对应区间 p50 分别为 pressure 3.734 / 32.951、pressure-set 5.471 / 36.637、pressure-heap 20.911 / 72.615。这些数字再次说明不同 profile 的运行条件和缓存状态会影响两段区间的比例，不能把其中任何一段单独解释为排队或计算。

第 2 轮 6 个完整 profile 的结果如下：

| profile | 场景数 | measured 行 | 配对状态/配对/排除 | 客户端 ttft p50/p95/p99 | 引擎 arrive→first_token p50/p95 | 配对残差 p50/p95 |
|---|---|---|---|---|---|---|
| pressure-heap | 1 | 24 | excluded/0/24 | 56.528 / 66.131 / 71.604 | 35.033 / 43.417 | 不输出（重复 key） |
| pressure-set | 1 | 24 | excluded/0/24 | 91.102 / 109.932 / 118.718 | 40.998 / 44.682 | 不输出（重复 key） |
| pressure | 1 | 24 | excluded/0/24 | 138.392 / 191.885 / 209.928 | 61.188 / 86.796 | 不输出（重复 key） |
| radix-heap | 6 | 93 | paired/93/0 | 61.022 / 93.997 / 123.541 | 37.695 / 59.558 | 26.305 / 42.905 |
| radix-set | 6 | 93 | paired/93/0 | 48.349 / 69.220 / 74.526 | 28.997 / 46.502 | 20.537 / 31.397 |
| radix | 6 | 93 | paired/93/0 | 160.324 / 265.965 / 312.947 | 62.912 / 123.469 | 98.041 / 174.341 |

第 2 轮 `naive` 状态为 `missing`，没有任何 client 行与 scheduler 事件，不参与统计。第 2 轮每个 profile 的场景级指标、吞吐率和 `by_stream` 也完整保留在 `results/v04-ttft-20261215/run2/report.json` 与 `report.md` 中。两轮共 13 个完整 profile 的 `totals` 分别为：第 1 轮 `profiles_total=7, profiles_ok=7, profiles_partial=0, profiles_missing=0, client_total_rows=498, client_measured_rows=444, client_warmup_rows=54, bad_json_lines=0, scheduler_audit_total=0`；第 2 轮 `profiles_total=7, profiles_ok=6, profiles_partial=0, profiles_missing=1, client_total_rows=393, client_measured_rows=351, client_warmup_rows=42, bad_json_lines=0, scheduler_audit_total=0`。

## 离线复算与边界

在工程根目录运行 `python scripts/v04_ttft.py <原始运行目录> --out <新目录>`。两份 report.json 均与本地归档的 SHA256 一致。第一轮 444 个正式请求、54 个预热请求，第二轮 351 个正式请求、42 个预热请求。两轮坏 JSON 行数与调度事件审计异常数均为 0。

按 client.jsonl 的 `steps_delta` 复算，第一轮 443/444、第二轮 349/351 个正式请求为 −1，其余为 0。固定版 `stream_chat_completions` 对每个 ack 发一个普通块，首块可同时携带 role 和 content，结束时另发 stop 块。普通块的数量无法独立证明引擎实际生成了多少 token。新对照需要用调度器事件解释计数差，不能仅凭 −1 判定丢失或直接放行。

本工具的边界和局限包括：原始产物没有保存 SSE payload 或逐事件时间戳，所以无法事后验证客户端“首条 `finish_reason` 为空的 SSE data 项”是否包含非空内容，也无法把客户端 `ttft_ms` 拆成更细的网络、解析或排队分量；scheduler 事件没有 warmup 标记，warmup 识别只能依赖场景顺序、client 行数和 key 多重集合，如果未来出现同一场景内 client 行数缺失或 key 统计不一致，切分校验会报告失败而不是猜测；不同 profile 的 scheduler 时钟来自不同进程，不能跨 profile 相减或比较绝对时间；批处理事件 `forward`/`sync` 只记录整批耗时，不能把耗时归因到批内单个请求；S3 的重复 key 为了不制造虚假的一一对应关系被整体排除在配对残差之外，只保留两侧独立统计；第 2 轮 `naive` 因 GPU 占用检查失败而没有产生数据，工具只能如实标记缺失；本轮没有运行新的 GPU 实验，只对两轮已有回传数据做只读离线分析。

## 与 V0.2/V0.3 口径的关系

V0.4 继续沿用 `scripts/v02_analyze.py` 的百分位线性插值算法：排序后 `position=(n-1)*q`，取相邻两项按小数部分插值，单元素直接返回，空序列返回 `None`，因此相同输入的 p50/p90/p95/p99 与 V0.2 一致。吞吐率分母继续使用 `bench.json` 的 `measure_wall_s`，统计字段的命名和四舍五入到 3 位小数的习惯也保持一致，便于与 V0.2 的已有结果对照。主要改进在于把旧命名容易误导的量重新命名并明确边界：V0.2 的 `queue_ms` 在 V0.4 中对应 `arrive_to_first_schedule_prefill_ms`，并注明包含排队等待与首批准备；V0.2 的 `prefill_to_first_token_ms` 对应 `first_schedule_to_first_token_ms`，并注明包含 chunked prefill 后续分片、overlap 干扰与处理时间，不能当作 GPU forward；V0.2 按 key 取“首个未使用 uid”的配对方式对重复 key 有歧义，V0.4 改为整个 profile 全局唯一的严格配对并把重复、warmup、error 与跨场景复用的行显式排除；V0.4 新增两端合计残差及其不可单项归因约束、按 stream 的分组统计、scheduler 全量审计、批次规模分布、warmup 切分校验与缺失产物处理。V0.3 的聚合与 heap 测试属于逐出策略相关工具，本次未改动它们，V0.4 的分析对象仍是 V0.2 基准回传的原始产物。
