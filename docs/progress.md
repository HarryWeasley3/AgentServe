# AgentServe 进度

**2026-12-14 · V0.1 验收完成，V0.2 基线完成。** 原版 Mini-SGLang 在共享服务器的单张 RTX 4090 上运行 Qwen3-0.6B，三组两轮对话全部通过。GPU 实验与验收范围已统一为服务器单卡。V0.2 的首项任务——固定负载与预热规则、测量原版引擎的 TTFT、TPOT 与吞吐——已执行并留下可复现结果，瓶颈分析指向每步 CPU 发射与 Python 调度开销。

## 2026-12-14 · V0.2 进行中

**状态：首项任务（GPU 性能基线）已完成，结果可复现。** `v02-server-20261214T074723Z-e8219d74`（commit `ea4a62b6b05c7495fa933cf5559b0d7e678fa394`）在授权的 GPU2 上跑完 `radix`、`naive`、`radix-ns`、`pressure` 四个档位、7 组场景、303 个正式请求与 24 个预热请求；四个档位退出码为 0，模型与 GPU 校验通过，运行结束后显存全部回收（`cleanup.released` 均为真）。完整结果、口径与瓶颈分析见 `docs/experiments/v02-baseline.md`，轻量快照（含全文件 SHA256 清单）在 `results/v02-baseline-20261214T074723Z-e8219d74/`，原始 JSONL 与日志保留在本地 `results/returned/`。

已经完成并落盘的部分：自建测量工具链（`scripts/v02_server.py`、`v02_probe.py`、`v02_worker.py`、`v02_bench.py`、`v02_analyze.py`、`v02.py`、`v02_trace.py`、`v02_cpu.py`、`v02_correctness.py` 与 `scripts/workflow.py` 的 V0.2 流程）；本地 47 项单元测试通过（其中 27 项为本阶段新增），实验机 CPU 验收在 `cpu-20261214T082326Z-a6bf2f76` 通过；设计文档 `docs/design/v02-harness.md`、实验方案与结果 `docs/experiments/v02-baseline.md`；CPU 前缀缓存微基准（真实上游 `RadixPrefixCache`，1.6 万至 25.6 万 token 规模）完成并回传，见 `docs/experiments/v02-cpu.md` 与 `results/returned/v02-cpu-20261214T083006Z-fa78cf22/`；Mooncake Trace 完成下载校验与结构适配（12,031 条记录、块大小 512、块级共享率 36.6%、token 级 37.4%、长度重建偏差均值 +194.5 token，见 `docs/experiments/v02-trace.md` 与 `results/trace-cpu-20261214-raw/`）；上游调研记录在 `docs/research/upstream-2026-12.md`，Trace 字段与授权记录在 `docs/research/mooncake-trace-2026-12.md`。

本轮实测的关键数字：单流 TTFT 约 30 至 75 ms，TPOT 约 6.6 至 10.5 ms，并发 8 时输出吞吐约 565 token/s；S1 多轮负载的 token 级命中率为 72.1%，radix 相对 naive 的 TTFT 为 0.70 倍、TPOT 为 0.68 倍、输出吞吐提升 1.37 倍；关闭 overlap 的 `radix-ns` 在 S2-c2 的 TPOT 从 8.71 ms 升到 21.86 ms。瓶颈证据指向每步 CPU 发射与 Python 调度开销：`decode` forward 的 p50 约 6.5 ms、batch 中位数为 1、GPU 利用率均值仅约 10%，而 0.6B bf16 权重的带宽下界约 1.2 ms。原先设想的"持续 prefill 让 decode 饥饿"在这一轮负载密度下没有被复现（prefill 只插入约 2.4% 的 decode 间隔），结论与候选问题排序见 `docs/experiments/v02-baseline.md` 第 6.4 与 6.6 节。overlap 收尾竞态导致的"客户端少收 1 个 token"也在 105 个请求上得到确认，并已写入 harness 文档。CPU 微基准进一步排除了缓存匹配开销：插入与命中 p50 在 0.04 ms 与 0.02–0.11 ms 之间，淘汰单次 p50 随规模从 0.04 ms 涨到 2.2 ms（25% 比例），真实 radix 运行里 81 次淘汰的 p50 为 0.133 ms，与 CPU 微基准在 1.6 万 token 规模附近的量级一致。

取得这次有效结果之前的失败也如实保留：05:22Z 至 07:47Z 之间的五次尝试里，前两次是工具链自身缺陷（`v01.prepare` 在父进程做算子自检、留下 CUDA 上下文导致启动前的空闲检查失败；场景驱动的端口检查没有 `SO_REUSEADDR`，在 `TIME_WAIT` 上误报占用；严格 token 计数又把 overlap 调度的正常收尾残差判成错误），后三次被 `preflight` 正确拦下——其他用户的进程占用了 GPU2，其中一次连续重试 6 次、每次间隔 10 秒仍未通过。失败运行的远端日志、退出码与回传目录都保留在本地，没有把失败写成通过。

遗留问题需要如实记录：基线只跑了一次，尚未满足 `PROJECT_SPEC.md` 第 5.4 节"重复至少 3 次"；重复运行在 08:30Z 因 GPU2 被其他用户进程占用（稳定占用约 1.47 GB，连续 6 次空闲检查未通过）被 `preflight` 拦下，尚未取得第二次独立运行，因此跨档位正确性对比（`v02_correctness.py`）也还没有执行；实验使用 eager 模式、未开 CUDA Graph，因此"CPU 开销主导"需要在开启 Graph 的对照下再确认；S4 的到达密度不足以制造饥饿；`pressure` 档的页池只有 2048 个 token，测到的是极端淘汰而非正常容量下的缓存行为；Trace 只完成重建与校验，尚未把重建请求真正打进服务；S2 各场景的 p50 差异在 16 个请求的样本上不稳定，不能当结论；CPU 微基准是单线程、单共享比例、纯 CPU 的，只能用于相对比较与规模趋势。

下一步的最小任务：等 GPU2 空闲后重跑一次 `radix,naive`（带输出哈希），用 `scripts/v02_correctness.py` 做跨档位正确性对比并记录运行间波动；同时做"原版 + `--cuda-graph-max-bs 8`"的对照，回答每步开销里 kernel 发射与 Python 各占多少。完成自检后按原定验收标准整理材料，提交审核；未经确认不进入 V0.3。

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
