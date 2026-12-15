# V0.4 长输入编码对流式输出的影响

2026-12-15，宿主侧 CPU 实验。一个 worker 同时处理长输入编码和流式反分词时，目标流的首个非空内容和逐条消息累计等待时间都增加了。拆分 worker 后，这两项指标在三个长输入配置下均下降。无长输入时没有稳定方向。实验只使用真实 tokenizer 和 worker，目标 token 按计划注入，未运行模型、调度器或 HTTP 服务。

## 负载与读数

固定版 Mini-SGLang 的 `python/minisgl/tokenizer/server.py` 先处理同批 detok，再同步执行 encode。此时后到的 detok 只能等到下一批。用 [v04_tokenizer_bench.py](../../scripts/v04_tokenizer_bench.py) 通过 ZMQ 向真实 `tokenize_worker` 发消息。shared 用一个进程，split 用独立的 encode 和 detok 进程。两种策略均为 `local_bs=1`，每个会话预热两轮。长输入从 0 ms 开始，每条目标流从 2 ms 起每隔 4 ms 发送一个 token，共 12 个。

下表为各策略的中位数，单位 ms，每格按 **shared / split** 排列。首内容从试验起点计至任一流首条非空回复。累计时延是所有流每条 detok 消息从实际发送至收取的时差之和，重叠等待会重复计入，不能当作单次请求耗时。

| 配置 | 输入 token / 流数 | v1.0 首内容 | v1.1 首内容 | v1.0 累计时延 | v1.1 累计时延 |
| --- | ---: | ---: | ---: | ---: | ---: |
| pilot | 3009 / 1 | 27.69 / 2.77 | 149.68 / 10.54 | 98.47 / 5.53 | 1509.50 / 20.12 |
| pilot-batch4 | 3009 / 4 | 27.90 / 3.58 | 145.97 / 10.90 | 411.19 / 45.26 | 5877.63 / 94.30 |
| half-encode | 1499 / 4 | 18.08 / 3.74 | 97.90 / 12.10 | 186.30 / 52.65 | 3569.49 / 109.78 |
| negative | 无 / 4 | 3.89 / 3.31 | 9.02 / 10.41 | 41.31 / 36.43 | 84.37 / 92.43 |

v1.0 先跑完 shared 再跑 split，每组各 5 次，共 40 次。v1.1 两套会话同时常驻，每配置 5 个 ABBA/BAAB 块，共 80 次。按配置与 repeat 配对，顺序以 `order_index` 为准。三个正例的首内容、单条最大时延、累计时延和最迟流末条相对计划的超时量（`total_blocking_ms`）均为 10/10 对 shared 较大。负对照依次为 4、4、5、5 对。三个正例的 encode 回复时延分别为 5、5、4 对 shared 较大。

**复现的是阻塞方向。** v1.0 的 pilot 最迟流末条超时量仅 0.69 / 1.09 ms，首条受阻时积压也可能在结束前清空。到 v1.1，pilot shared 首内容变为首轮的 5.41 倍，累计时延变为 15.33 倍。3009 token 的独立编码校准中位数仅从 7.44 变为 7.92 ms。会话并存、接收线程、执行顺序和节点竞争没有独立控制，无法确定跨轮差异成因。不得合并两轮估算加速比，也不能推断服务端 TTFT、TPOT 或吞吐改善。

## 复算与版本

基准工程为 `5c28052dc925cb69ac3b8fb7506abc84612162d4`。两轮在服务器临时目录执行了当时未提交的脚本副本，复算以各快照中的脚本和哈希为准，单独检出基准提交不能复现。两轮记录的三个 tokenizer 源文件哈希均与 Mini-SGLang `9a91cfafe754aa85daee49998176275667eb58f2` 一致。Qwen3-0.6B 修订为 `c1899de289a04d12100db370d81485cdf75e47ca`。Linux，CPython 3.12.12，torch 2.9.0+cu128，transformers 4.57.3，tokenizers 0.22.2，pyzmq 27.3.0。CUDA 不可见，OMP、MKL、OpenBLAS 各一线程，关闭 tokenizer 内部并行。

| 本地 results/ 下的快照 | 脚本参数 | 正式运行退出码 |
| --- | --- | --- |
| `v04-tokenizer-cpu-20261215T0632Z/` | v1.0 `--suite --repeat 5` | 仅留存布尔值 True，数值退出码不可追溯 |
| `v04-tokenizer-interleaved-cpu-20261215T0657Z/` | v1.1 `--suite --order interleaved --repeat 10` | `logs/full-exit.txt` 为 0 |

完整命令和依赖见各目录的 `full/env.json`。两层 SHA256 清单均通过，v1.0 保持冻结。用 `full/delivery_raw.csv` 按配置、策略、repeat 和流重建 4680 条交付记录，逐流 token ID 与拼接文本均符合 `bench.json` 的预期，编码事件与参考摘要一致。逐次指标、分组中位数及交错配对方向与归档相符。两轮单测日志分别记录 16、21 项 OK，v1.1 日志末尾的 `exit=True` 不能证明数值退出码。试验数据和日志仅留本地。
