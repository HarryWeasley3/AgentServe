# V0.4 宿主侧 tokenizer/detokenizer 阻塞合成原型

[离散事件原型](../../scripts/v04_host_proto.py)用合成的到达时间和处理成本说明队列如何积压。默认输出保存在本地 `results/v04_host_proto_default.json`。所有时长都来自模型假设。

## 机制与简化

固定版 Mini-SGLang 的 `tokenizer/server.py` 在同一批内先处理 detok，再同步执行 encode。新到的 detok 消息可能需要等待上一批的编码结束。

对于共享 worker，`shared` 策略在每个调度轮次先取出当前就绪且尚未交付的 token，最多取 `local_bs` 个，计算 `token 数 × detok_ms` 的 detok 时间并记录交付时间，然后紧接一个 encode 分块串行执行，执行期间不处理新的 detok。`split` 策略把 encode 分块交给一条从 0 时刻起连续执行的独立 worker，目标流 detok 只按就绪时间与 `local_bs` 排队，因此 encode 的时长不会推迟目标流 detok。需要明确的是，原型中的 `local_bs` 含义与真实系统不同：这里它是每批 detok 的 token 数上限，而真实 `tokenize_worker` 中是每次 `recv_listener.get()` 聚合的消息条数；原型没有建模消息聚合，只把 `local_bs` 当作 detok 批大小的简化控制量。对于 prefill 优先，encode 工作列表按“全部长输入请求优先、其次短请求”的顺序展开，并按 `encode_chunk_ms` 切成块；共享 worker 每轮只消费一个块，短请求的编码块排在长输入之后，这只用来说明 chunked prefill 占预算、长输入拉长 decode 延迟的大致方向，并没有建模真实 `schedule_next_batch` 队首不可准入即 break 的行为，也没有验证由此造成的小请求饥饿。对于 overlap 与阶段等待，模型把每个 token 的交付时间设为所在批次 detok 完成时间加 `overlap_delay_ms`，这个参数同时加在 `shared`、`split` 和无编码基准上，只是交付路径额外延迟的合成灵敏度参数，当前不模拟 overlap 调度顺序变化，也不改变 encode 完成时间或 `blocked_ms`。

参数全部可以在 `DEFAULTS` 中看到，也可以通过 `simulate(policy, **overrides)` 或命令行 `--set KEY=VALUE` 覆盖，时间单位统一为毫秒。关键参数包括：长输入数量 `long_inputs` 与单个长输入 encode 成本 `long_encode_cost_ms`；短请求数量 `short_requests` 与成本 `short_encode_cost_ms`；编码分块预算 `encode_chunk_ms`；每批 token 上限 `local_bs`；目标流数量 `target_streams`、每条流输出 token 数 `output_tokens`、相邻 token 就绪间隔 `token_interval_ms`、单个 token detok 成本 `detok_ms`、首个 token 就绪前延迟 `target_prefill_ms`，以及额外交付延迟 `overlap_delay_ms`。每条目标流输出一个请求记录，字段为 `request_id`、`policy`、`first_content_ms`、`delivery_gaps_ms`、`completion_ms`、`blocked_ms` 和 `delivered_tokens`；顶层还有 `schema`、`synthetic`、`unit`、`params`、`assumptions` 与 `summary`。`simulate_all` 还会额外输出 `comparison` 直接比较两种策略。`blocked_ms` 的定义是同参数、同策略下把全部 encode 工作去掉后的无编码基准交付时间与实际交付时间之差的正部之和，按请求汇总，它不是墙钟总耗时。

## 合成假设与真实源码观察的区别

必须把模型里的输入和真实系统观察分开看。真实源码观察只有上文三条机制摘要：共享单 worker、detok 先于 encode、prefill 优先与 chunked prefill 可能拖慢 decode、overlap 调度可能推迟已就绪结果交付。而本模拟器里的 `800 ms` 长输入 encode 成本、`200 ms` 分块预算、`20 ms` token 就绪间隔、`5 ms` 单 token detok 成本、`10 ms` 额外交付延迟等全部是为了让现象可见而设定的合成假设，没有任何一条来自 AgentServe 的真实测量、真实 tokenizer 或 GPU profiling。

模型也刻意省略了大量真实因素。它没有模拟 GPU kernel 时间、真实 tokenizer 的吞吐与批内差异、prefill 计算本身对 decode 步进的影响、网络传输、前端渲染和调度器真实队列，也没有模拟 detok 与 encode 在真实进程里可能存在的锁、GIL、内存带宽竞争或优先级反转。因此，模型能展示的是“共享单 worker 同步 encode 会按构造推迟后续 detok，拆分后不会”这一结构性因果；它不能证明 AgentServe 真实部署里 shared 与 split 的阻塞毫秒数、不能证明拆分后整体延迟一定按某个比例下降，也不能替代真实 tokenizer/GPU 环境下的验收。

这里还有一个值得说明的建模取舍：原型中的 `overlap_delay_ms` 仅作为交付路径额外延迟的合成灵敏度参数，代码只是把它同时加到 `shared`、`split` 和无编码基准的交付时间上，不会改变调度顺序、encode 完成时间或 `blocked_ms`；例如把它从 10 改为 0，只会让两种策略的首内容时间与完成时间统一减 10 ms。当前原型不模拟 overlap 调度顺序变化，真实系统中 overlap 是否以及如何推迟已就绪结果交付，仍需用真实时间戳观察，而不能从本模型推出。

## 离线复算

运行 `python -X utf8 scripts/v04_host_proto.py` 可重建默认输出。与存档比较，解析后的 JSON 完全一致。运行 `python -m unittest discover -s tests -p test_v04_host_proto.py` 可复验 11 项测试。

## 使用边界

模型用于解释队列阻塞。后续的[真实 worker 实验](v04-tokenizer-real.md)验证了长输入下的延迟方向。原型中的处理时间由参数指定，不能用来预测端到端收益。
