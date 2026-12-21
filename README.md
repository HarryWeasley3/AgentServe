# AgentServe

AgentServe 研究多轮 Agent 服务中的 KV Cache 管理和 CPU 请求调度。Mini-SGLang 提供推理、分词、调度和 Radix Cache。本项目实现了单卡部署、环境与版本校验、对话验收、显存采样、进程清理和结果回传。

**2026-12-14，V0.1 共享服务器验收通过。** 原版 Mini-SGLang 在单张 RTX 4090 上以 BF16 运行 Qwen3-0.6B，三组两轮对话全部通过。成功运行复用了 JIT 缓存，整卡显存采样峰值为 2,096 MiB，退出后回到启动前的 12 MiB。前两次冷启动请求超时，另一次首轮回复多了句点。详见[验收数据与失败记录](docs/progress.md)、[项目说明](PROJECT_SPEC.md)及[个人设备早期记录](docs/experiments/v01.md)。

**V0.2 完成（完成独立审核后的整改）。** 测量工具链、合成负载与 Mooncake Trace 适配已完成并通过 CPU 测试，原版引擎的 GPU 性能基线也已在授权的单张 RTX 4090 上取得可复现结果。五次运行共覆盖六个档位与两组场景集合：首轮 `radix`、`naive`、`radix-ns`、`pressure` 四档位跑 7 组场景、303 个正式请求，单流 TTFT 约 30 至 75 ms、TPOT 约 6.6 至 10.5 ms、并发 8 时输出吞吐约 565 token/s（吞吐是旧口径，见下文修正说明）；随后 `radix`/`naive` 各重跑一次以满足"至少三次重复"，另加两次 `reuse-radix`/`reuse-naive` 受控实验判定缓存命中路径的输出可复现性。三次运行的中位数比值是 `radix` 相对 `naive` 的 TTFT 0.578、TPOT 0.686、输出吞吐 1.81 倍（S1 多轮场景命中率按整改后口径为 77.2%）；最值得追查的线索是每步 decode 开销——forward p50 约 6.5 ms、batch 中位数 1、GPU 利用率均值约 10%，但"剩余耗时来自 CPU 发射与 Python 开销"仍是待验证假设。工具与插桩设计见[测量工具设计](docs/design/v02-harness.md)，实验方案、结果、波动、正确性论证与候选问题排序见[基线实验](docs/experiments/v02-baseline.md)，逐条验收状态见[验收自检](docs/experiments/v02-acceptance.md)，独立审核用材料见[审核材料](docs/experiments/v02-review-packet.md)，Trace 适配见[Trace 实验](docs/experiments/v02-trace.md)，CPU 缓存微基准见[CPU 微基准](docs/experiments/v02-cpu.md)，上游调研见[上游调研](docs/research/upstream-2026-12.md)。

**V0.3 完成一次有边界的 Radix Cache 淘汰路径专项。** 调研确认上游问题在 mini-sglang 固定版本中真实存在（`evict()` 每次整树遍历并重建堆），SGLang-Omni 有已合并的 LRU 持久化堆实现、SGLang 有仍未合并的 `LazyEvictionHeap` PR，但都不能证明当前小模型单卡配置的端到端收益；V0.3 在运行期注册了两个不改上游源码的候选缓存类型 `radix-set`（增量维护可淘汰叶子集合）和 `radix-heap`（再加持久化惰性最小堆），并完成 CPU 微基准、确定性正确性验证和单卡 GPU 正式窗口对照。结果是：CPU 局部成本在特定规模/频率下可测，方案 B 在 256k token、高频小批量淘汰时明显更快，但也出现链形树、读路径和陈旧条目的负收益；GPU 两次有效运行中候选与原版的淘汰均值方向相反、淘汰累计占正式活跃窗口不到 0.2%，窗口波动与档位顺序的影响未能分离，没有可重复的收益。因此**不把候选设为默认**，`radix` 原版行为和回退方式不变；本次 P1 假设按"局部 CPU 成本成立、当前配置端到端收益未证实"记录并止损，后续转向宿主侧请求排队。实验与取舍见[V0.3 CPU 记录](docs/experiments/v03-cpu.md)、[V0.3 GPU 记录](docs/experiments/v03-gpu.md)、[V0.3 设计](docs/design/v03-eviction.md)和[淘汰机制调研](docs/research/v03-eviction.md)。

**V0.4 已验证宿主侧分词阻塞，端到端效果待验证。** [历史 TTFT 复算](docs/experiments/v04-ttft.md)无法把两端时间差单独归给 tokenizer。[真实 worker 对照](docs/experiments/v04-tokenizer-real.md)改用固定的 token 到达计划，长输入下三个配置的首内容时延在交错复测中均有 10/10 对 shared 高于 split。无长输入时方向不稳定。测试未运行模型和 HTTP 服务，尚无 V0.4 GPU 结果。GPU 端到端准备稿已完成 11 条运行前阻断修复与上卡前安全整改（单卡可见性、异常退出清理、释放失败停止后续实验、跨拓扑目标输出等价），4096 配置已获批准；脚本与实验记录见[GPU 对照说明](docs/experiments/v04-gpu-e2e.md)。当前任务见[进度](docs/progress.md)。

**P3.4 Adaptive Round Robin 与 Decode 优先交付：两个机制均未观察到收益。** 在 RTX 3060 Laptop 6GB（Qwen3-0.6B BF16、并发 2、50 ms SLO）上完成主 2×2（A/B/C/D × 3 Repeat × 10 Episode，120 Episode）和因 C/D 分片退化触发的补充固定分片对照（E/F 固定 64、G/H 固定 2048，各含 Decode 优先开关，120 Episode）。两次共 24/24 Run `done`、清理释放 24/24，target 正确性通过；固定 RR 512（A）综合最好（gap 49.74 ms、请求通过率 0.500、长请求 TTFT 272.1 ms），B 相对 A 的配对中位差异为 gap +10.38 ms、通过率 −0.50、长 TTFT +27.05 ms；ARR 组 gap 与长 TTFT 也变差，固定 64 的长 TTFT 约 1.5–1.6 s、固定 2048 的 gap 约 114–123 ms。主实验 Episode 1 长请求 1 Token 文本有 2 个 Run 与其余不同（原因未独立确认，单独披露）；以 P3.2 固定 RR 为 strict baseline 时主实验有 4 个长请求哈希 mismatch 并判失败，未被隐藏或放宽。报告、失败与边界见 [P3.4 Adaptive Round Robin](docs/experiments/p3-4-adaptive-round-robin.md)，分析与曲线快照见 [P3.4 分析](docs/experiments/p3-4-analysis/formal/analysis.md)。

## 工作方式

Windows 主工程负责开发和分析。提交通过 [GitHub](https://github.com/HarryWeasley3/AgentServe) 发布。Ubuntu 个人目录只执行已发布代码，结果单独用 SCP 回传。不要用共享网盘或双向目录复制覆盖 Git 工作区。

### 首次准备

在主工程根目录执行以下命令。CPU 测试仅需 Git、uv 和已有的 Python 3.10–3.13。`uv.lock` 只锁定 CPU 项目。服务器独立创建自己的 `.venv`，不会复制 Windows 环境。

```powershell
uv sync --locked --offline --no-python-downloads
uv run --frozen --no-sync --offline python scripts/upstream.py
uv run --frozen --no-sync --offline python -m unittest discover -s tests -v
```

`scripts/upstream.py` 从 [Mini-SGLang](https://github.com/sgl-project/mini-sglang/tree/9a91cfafe754aa85daee49998176275667eb58f2) 获取固定提交 `9a91cfafe754aa85daee49998176275667eb58f2`，保存在未纳入主仓库的 `third_party/mini-sglang`，保留 MIT 许可。已有目录只验证版本、来源、完整性和工作区，检查失败时保留现场。首次获取需要 GitHub 网络，uv 的离线选项仅约束 Python 包管理。

本地 SSH 别名为 `agentserve-server`。当前工位在未跟踪的 `.local/ssh_config` 中维护该别名。换电脑时在自己的 OpenSSH 配置里填写主机、端口、用户和个人密钥路径。先通过可信渠道核对服务器主机指纹。辅助脚本强制校验已知主机，不转发 SSH Agent。`python scripts/check_host.py` 检查远程系统、依赖和 GitHub 连通性。用户名、主机地址和私钥均不得写入仓库。

只有首次配置个人账号且确实需要登记现有公钥时，才运行 `python scripts/bootstrap_host.py`。它读取现有 Ed25519 公钥，缺失时追加到服务器个人授权文件。若 Ubuntu x86_64 未安装 uv，则下载 [uv 0.9.30](https://github.com/astral-sh/uv/releases/tag/0.9.30) 并校验 SHA256，只在用户目录安装。脚本不替换现有密钥或 uv。交互密码仅在本地终端输入。

### 日常修改与验收

修改完成后运行 CPU 测试，检查变更，按需暂存具体文件。经授权提交并推送后运行工作流。下面的暂存命令以仅修改说明文档为例。

```powershell
uv run --frozen --no-sync --offline python -m unittest discover -s tests -v
git status --short
git add -- README.md
git diff --cached
git commit -m "Document the experiment setup"
git push -u origin main
python scripts/workflow.py
```

`workflow.py` 要求本地 main 干净且与 GitHub main 一致。服务器首次克隆到 `~/projects/AgentServe`，后续只用 `git pull --ff-only origin main`。工作区有改动、来源不匹配或提交号不同都会中止。出现分叉时先检查双方历史，禁止强推或强制重置。

远端 CPU 测试禁用 CUDA，可用线程数限制为 1。脚本先运行 uv 的锁文件检查与环境同步，再校验上游、执行 unittest，将完整提交号、退出码、环境版本、输出及校验和写入 `results/cpu-<UTC 时间>-<随机后缀>/`。SCP 将该目录取回到 `results/returned/`。只有核对三端提交号、退出状态和文件哈希后才报告成功。若测试失败仍尝试取回日志。遇到 SSH 退出码 255 先检查连接。单独回传其他已知结果目录时使用以下形式，参数仅为目录名，不接受任意路径。单独回传不会自动验收实验内容。

```powershell
python scripts/workflow.py --fetch "实际结果目录名"
```

默认通过 HTTPS 匿名读取公开仓库。若改用私有仓库，在服务器个人目录创建仓库专用密钥，仅把公钥登记为 GitHub 的 [只读 Deploy Key](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/managing-deploy-keys)，不要勾选写权限。为该密钥配置服务器端 SSH 别名 `github-agentserve`，指向 github.com，用户 git，限定 IdentitiesOnly，核对 [GitHub 主机指纹](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints)。首次运行改用 `python scripts/workflow.py --deploy-key`。已经克隆的目录须先人工核对来源再调整 origin，脚本不会自动替换。

### V0.1 单卡推理部署

#### 准备 Python 3.12

推理环境遵循固定版 Mini-SGLang 的 [README](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/README.md) 和 [Dockerfile](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/Dockerfile)，采用 CPython 3.12.x。先在服务器个人账户下检查已有解释器。以下命令不安装推理依赖，也不使用 GPU。

```bash
export PATH="$HOME/.local/bin:$PATH" CUDA_VISIBLE_DEVICES=''
uv python find --no-project --system --no-python-downloads cpython@3.12
```

若未找到 3.12，使用下列命令单独安装。这里选择 3.12.12 是因为服务器的 uv 0.9.30 收录了此版本。上游未指定补丁号。`--no-bin` 避免在个人可执行目录中替换命令，系统 Python 保持不变。

```bash
UV_HTTP_TIMEOUT=1200 uv python install --no-bin 3.12.12
uv python find --no-project --system --no-python-downloads cpython@3.12
```

若 GitHub Releases 仍超时，可在网络畅通的电脑上根据 [uv 0.9.30 的下载清单](https://github.com/astral-sh/uv/blob/0.9.30/crates/uv-python/download-metadata.json) 获取 `cpython-3.12.12-linux-x86_64-gnu` 对应的 [Linux 安装包](https://github.com/astral-sh/python-build-standalone/releases/download/20260203/cpython-3.12.12%2B20260203-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz)。确认 SHA256 与下方一致后，用同一 SSH 别名通过 SCP 传至服务器个人目录 `~/.cache/agentserve/python-dist/20260203/`，保留下方文件名中的加号。只传安装包，不复制 Windows 虚拟环境。在服务器上再次校验并从本地文件安装。

```bash
mirror="$HOME/.cache/agentserve/python-dist"
archive="$mirror/20260203/cpython-3.12.12+20260203-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
digest=5164e8ddfca4b0b04a160e11bf411bc453e6c2f8f111f6a9bbd152a1b1a6d7b4
printf '%s  %s\n' "$digest" "$archive" | sha256sum -c - &&
    UV_PYTHON_INSTALL_MIRROR="file://$mirror" uv python install --offline --no-bin 3.12.12 &&
    uv python find --no-project --system --no-python-downloads cpython@3.12
```

#### 运行与验收

默认运行 `python scripts/workflow.py` 只进行 CPU 验收。运行单卡验收前，确认本地与 GitHub main 同步、实验室单卡授权有效。核对 `gpustat` 和 `nvidia-smi` 的输出，再把示例中的占位符替换为获授权的完整 UUID。显卡编号可能变化，请勿只凭编号选择。

V0.1、V0.2 和 V0.4 由调用方在启动前确认 GPU 分配、预约和占用情况。实验脚本记录显卡状态，保留单卡可见性与清理验证，不根据显存、利用率或已有进程决定能否启动。

```powershell
ssh -F .local/ssh_config -o ForwardAgent=no -o StrictHostKeyChecking=yes agentserve-server "gpustat && nvidia-smi -L && nvidia-smi"
python scripts/workflow.py --v01-gpu GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
```

在已完成依赖安装和模型预取的实验机上，可在上述命令末尾追加 `--v01-offline`。该选项仅对远程 uv 与 Hugging Face 生效，版本同步仍需 GitHub。它从 `~/.cache/agentserve/hf-verified-c1899de2/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca/` 读取已核对的 7 个文件，仍执行算子、权重和配置检查。首次安装可在服务器个人环境中设置 `UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple` 后运行下文的分阶段命令。

工作流先核对版本并完成两端 CPU 测试。通过后在服务器个人目录创建唯一的结果目录，依次运行以下三个阶段。任一阶段失败都会停止后续任务，正常返回时会通过 SCP 回传已有日志，核对文件列表、SHA256、提交号和退出码。SSH 中断时须先检查任务和资源是否仍在运行，再按上文的 `--fetch` 方法取回结果，不能直接判定测试通过。

- `env` 使用已安装的 CPython 3.12 在 `.venv-v01` 建立独立环境，支持系统或 uv 管理的解释器。首次创建可用 `AGENTSERVE_PYTHON` 指定 3.12 路径。部署期间禁止自动下载解释器，版本不符时停止并保留现场。实际补丁版本和依赖清单见 `env.json` 与 `dependencies.txt`。
- `prepare` 验证单卡 UUID、BF16 矩阵乘法以及 FlashInfer RMSNorm 和 SiLU 的数值结果，随后从缓存或默认镜像 `https://hf-mirror.com` 读取固定修订的 Qwen3-0.6B，校验权重 SHA256 和模型配置。
- `run` 复核准备记录和权重，只监听 `127.0.0.1:1919`，执行三组串行的两轮对话。结束时只停止本次创建的进程组。若存在新增计算进程或整卡占用高于启动前 512 MiB 以上，结果需人工复核，不能据此判定其他用户的进程属于本项目。

结果保存在 `results/returned/v01-server-<UTC 时间>-<后缀>/`。各阶段的 `*.remote.log`、`*.exit` 可用于定位失败。成功时还应检查 `env.json`、`prepare.json`、`responses.jsonl`、`server.log` 和 `cleanup.json`。`gpu.csv` 依次记录时间、总显存、已用显存、空闲显存（MiB）和 GPU 利用率（%），包含整卡其他进程的影响。原始结果不提交。

在已同步的 Ubuntu 实验机上，也可用 `python3 scripts/v01.py all --gpu "$GPU_UUID"` 依次运行三个阶段。单独分阶段调用时必须传入相同的 `--out` 目录。手动调用不包含自动回传。

### V0.2 性能基线与测量工具

V0.2 的目标是把原版引擎在固定负载下的 TTFT、TPOT、吞吐和缓存行为测成可重复的基线，再依据实测瓶颈排序候选优化问题。设计与实验分开记录：[测量工具设计](docs/design/v02-harness.md) 讲组件、插桩位置和事件含义，[基线实验](docs/experiments/v02-baseline.md) 讲负载、口径和结果。

工具链由几个分工明确的脚本组成。`scripts/v02_server.py` 启动原版服务，但不直接调用 `launch.py`：它在子进程里用探针版调度器替换原版调度器，其余行为保持上游不变；`v02_worker.py` 是子进程入口，`v02_probe.py` 负责把每个调度批次、每个 token 的生成时刻、前缀匹配与分配、淘汰、forward 以及 `copy_done.synchronize()` 的耗时写进 JSONL；`v02_bench.py` 是直接读原始 SSE 的客户端与场景驱动，`v02_analyze.py` 在本地离线合并两侧事件并输出 `summary.json` 与 `summary.md`；`v02.py` 负责在服务器上编排准备、档位、场景执行和 Trace；`v02_correctness.py` 是纯离线分析，按请求 key 比对各档位记录的输出文本哈希并统计档内重复一致性；`v02_trace.py` 把 Mooncake Trace 的长度、到达时间和块级前缀共享结构重建为可执行的请求计划。客户端与引擎之间没有共享时钟，两侧通过请求 token ids 的 sha1 配对，同一请求内比较调度时刻与 token 时刻，跨进程绝对时间不做直接相减。

档位设计每次只改变一个变量：`radix` 是前缀缓存加 overlap 调度；`naive` 关闭前缀复用；`radix-ns` 在 `radix` 基础上设置 `MINISGL_DISABLE_OVERLAP_SCHEDULING=1`，用来把 overlap 的影响单独拆出来；`pressure` 把页池从 16384 压到 2048 以观察缓存淘汰与重算；`reuse-radix` 与 `reuse-naive` 是后加的复用正确性对照，只跑 S3-reuse 场景，两者除 `cache_type` 外完全相同，页池保持 16384 页，让 1024 token 的前缀能完整留在缓存里。前三个档位跑同一组六个场景：S1 固定系统提示加 5 轮对话；S2-c1/c2/c4/c8 是 16 个请求、并发 1、2、4、8 的短会话；S4 每 250 毫秒到达一个 1024 token 短请求，同时 4 个长输出请求在解码，用来制造"prefill 到达时 decode 是否被推迟"；S3-reuse 是 8 个 1024 token 上下文各连续发 3 次，用来检验缓存命中路径的输出是否可复现。生成参数固定为 `temperature=0`、`top_k=1`、`ignore_eos=True`，输出长度由场景指定；每个场景先用两个请求预热，预热记录带 `warmup=true` 且不计入统计。

本轮结果摘要（首轮 `v02-server-20261214T074723Z-e8219d74`，commit `ea4a62b`；重复与正确性用 `dd151df8`、`06c0cef8`、`b5a442e0`、`e8c9dfbc`）：单流 TTFT 约 30 至 75 ms，TPOT 约 6.6 至 10.5 ms，并发 8 时输出吞吐约 565 token/s（吞吐是旧口径，见下）；S1 多轮负载的 token 级命中率 77.2%（整改后口径，早前含预热时记为 72.1%），三次运行的中位数比值是 `radix`/`naive` 的 TTFT 0.578、TPOT 0.686、输出吞吐 1.81 倍；关闭 overlap 的 `radix-ns` 在 S2-c2 的 TPOT 从 8.71 ms 升到 21.86 ms，说明 overlap 在掩盖每步的 CPU 与前端往返开销。最值得追查的线索是 decode forward 的 p50 约 6.5 ms、batch 中位数为 1、GPU 利用率均值仅约 10%，而 0.6B bf16 权重的带宽下界约 1.2 ms——这只说明 GPU 计算不足以解释每步耗时，"剩余部分是 CPU 发射与 Python 开销"仍是待验证假设，需要用 CUDA Graph 对照才能判定。原先设想的持续 prefill 造成 decode 饥饿在这一轮没有复现（prefill 只插入约 2.4% 的 decode 间隔），但 chunked prefill 在同批 token 预算竞争下确实发生（每档位 1 至 10 次，单段最长 1964 token）。正确性方面，跨档位输出文本的哈希一致率只有 0.25 至 0.75，但同一档位跨运行也只有 0.89 至 0.91，且 reuse 档实验证明命中路径本身逐位可复现、冷启动与命中路径的输出差异是语义等价改写，因此可以判定缓存语义没有被破坏；至于"差异由 FlashInfer 两条 prefill 分支的 bf16 归约顺序造成"，那是待验证的机制假设，不是已验证结论。同一实验也记录了负收益：串行 S3-reuse 负载下 `reuse-radix` 反而比 `reuse-naive` 慢。局限与候选问题排序写在[基线实验](docs/experiments/v02-baseline.md)第 6、7 节。

需要特别说明一处口径修正：`scripts/v02_bench.py` 与 `v02_analyze.py` 早期把预热请求纳入了引擎侧逐请求统计（命中率、引擎 token 数、排队等待），并且吞吐分母用的是含预热耗时的整段场景时间。这两处已修复：预热请求现在只参与 uid 配对、不进入任何统计，`bench.json` 新增 `measure_wall_s` 记录预热结束后的正式窗口，`summary.json` 用 `throughput_basis` 标明分母口径。已有五次运行的数据已用新逻辑重算（命中率、引擎 token 数、排队等待、调度到首 token 均可准确恢复），但**吞吐无法从旧数据恢复**，因为旧 `bench.json` 没有记录预热结束时刻；因此本文所有吞吐数值都标注为旧口径，重新计算需要等 GPU 授权后只补跑基线场景。

CPU 缓存微基准（`v02-cpu-20261214T083006Z-fa78cf22`，commit `ba60d41`）用真实上游 `RadixPrefixCache` 在 1.6 万至 25.6 万 token 规模上测量，插入与命中 p50 分别为 0.04 ms 与 0.02–0.11 ms，说明前缀匹配不是本规模下的瓶颈；淘汰单次 p50 从 0.04 ms 涨到 2.2 ms（25% 比例），随树规模近线性以上增长，真实 radix 运行里 81 次淘汰的 p50 为 0.133 ms，与微基准同一量级。方法、结果与局限见[CPU 微基准](docs/experiments/v02-cpu.md)；复现命令为 `uv run python scripts/workflow.py --v02-cpu`，该流程只占用实验机 CPU，不申请 GPU。

在已授权单卡、本地与 GitHub 同步的前提下，运行以下命令。`--v02-trace` 会在 GPU 档位之前先跑一遍 CPU 侧的 Trace 阶段，因为 Trace 重建只需要 tokenizer 和网络，不占用显卡。

```powershell
$env:GIT_CONFIG_COUNT='1'; $env:GIT_CONFIG_KEY_0='http.sslBackend'; $env:GIT_CONFIG_VALUE_0='openssl'
$env:UV_CACHE_DIR="$env:TEMP\agentserve-uv-cache"
uv run python scripts/workflow.py --v02-gpu <获授权的完整GPU-UUID> --v02-offline --v02-trace
```

只重跑复用正确性对照（两个档位、单场景、约两分钟）时，把档位列表显式传进去：

```powershell
uv run python scripts/workflow.py --v02-gpu <获授权的完整GPU-UUID> --v02-offline --v02-profiles reuse-radix,reuse-naive
```

结果目录为 `results/returned/v02-server-<UTC 时间>-<后缀>/`，其中 `run.json` 记录环境与各档位的启动命令，`profile.json` 记录每个档位的场景参数，`gpu.csv` 是 `nvidia-smi -lms 250` 的整卡采样，每个场景的 `client.jsonl` 保存逐请求的原始时间戳与指标，`scheduler.jsonl` 保存引擎侧探针事件，`summary.json`/`summary.md` 是合并后的指标与可读摘要，`trace/` 是 CPU 侧 Trace 结果。工作流会核对提交号、退出码与每个文件的 SHA256，原始结果不提交仓库。仓库内的轻量快照有两处：`results/v02-baseline-20261214T074723Z-e8219d74/` 是首轮四档位基线（`run.json`、`prepare.json`、聚合摘要、Trace 校验、全文件 SHA256 清单），`results/v02-repeat-20261214/<后缀>/` 是后四次运行（`dd151df8`、`06c0cef8`、`b5a442e0`、`e8c9dfbc`，各含 `run.json`、`prepare.json`、`summary.json`、`summary.md`、`correctness.json`、`correctness.md`、`hashes.txt`、`SHA256SUMS`、`commit.txt`、`exit.txt`），可据此核对本地原始数据未被改动。

口径上，TTFT 是发出请求到第一个非空 token chunk 的时长，TPOT 是第一个 chunk 之后相邻 token chunk 间隔的平均值，E2E 是到流结束的总时长；所有指标报告 p50/p95/p99 和样本量。引擎侧额外给出 decode 步之间的 idle 占比、decode 步间隔、前缀命中（token 级与块级）以及淘汰计数与耗时。客户端 token 计数比标称 `max_tokens` 少 1 个，原因是上游 overlap 调度的收尾顺序把最后一个真实 token 并进了 `finish_reason` 那条 ack，客户端按"`finish_reason` 非空即跳过"统计时连同它一起丢掉；工具把这个差值记为 `token_step_delta`，overlap 档位恒为 -1、关闭 overlap 时为 0，超出这个范围才判为错误。这一条不影响 TTFT 与 TPOT，但与外部实现对比输出吞吐前必须先对齐口径。

V0.2 的验收自检按 `PROJECT_SPEC.md` 第 4 至 6 节逐条对照，标明了哪些已满足、哪些部分满足、哪些明确未执行（`SLO Goodput`、淘汰累计成本、CUDA event 级计时校准），见[V0.2 验收自检](docs/experiments/v02-acceptance.md)；交给独立审核复核的材料（五条主要声称、逐条复核路径、未验证项与方法论薄弱点）见[V0.2 审核材料](docs/experiments/v02-review-packet.md)。

### V0.3 Radix Cache 淘汰路径专项

V0.3 只围绕一个假设展开：当前固定版本 Mini-SGLang 的 `RadixPrefixCache.evict()` 每次调用都先做一次整树 DFS 收集 `ref_count == 0` 的叶子，再对叶子集合 `heapify`，最后按时间戳逐个弹出；如果缓存规模或淘汰频率上升，这部分每次固定发生的“遍历 + 建堆”开销是否会变成值得修的瓶颈。调研见[淘汰机制调研](docs/research/v03-eviction.md)：SGLang issue #48623（5.5K 叶子、单次 `evict_for_alloc` 中位约 5.5 ms）与未合并的 PR #48939（`LazyEvictionHeap`，20K 叶子 CPU 合成数据）给出的是上游大规模证据；SGLang-Omni #1724 已合并的 `EvictHeapRadixCache` 也只在 TTS/ASR 管线验证，且 SGLang 主线还未把 legacy `evict()` 全面改成持久化堆。mini-sglang 固定版本 `9a91cfa` 没有叶子集合也没有持久化堆，所以候选需要自己补维护点，而不是直接搬运上游补丁。

本轮的实际改动是 `scripts/v03_cache.py` 和 `scripts/v03_heap.py`，加上运行期注册、探针字段、CPU 微基准和验证脚本；`third_party/mini-sglang` 一个字节都没改。`radix-set` 用 `_leaves` 增量维护可淘汰叶子集合，在 insert、lock、unlock、evict 四个改变叶子状态的入口更新，读路径不写堆；`radix-heap` 在它上面加一个按 `(timestamp, seq, node)` 排序的惰性最小堆，访问命中可淘汰叶子时刷新版本，淘汰时跳过陈旧条目，堆长超过 `max(1024, 2×候选数)` 才扫描树压缩。原版路径仍是默认。回退方式很简单：档位 `cache_type` 保持 `radix` 即可，开关只在 `--cache-type radix-set|radix-heap` 时生效。

CPU 端先确认了成本结构：在 262,144 token、512 叶子上，原版 1%/5%/25% 淘汰的完整 p50 为 0.302/0.395/0.911 ms，其中遍历 0.082/0.086/0.103 ms、建堆 0.084/0.072/0.061 ms，余下是逐节点弹出/删除；高频小批量淘汰（每次 128 token、连续 20 次）下 `radix-heap` 单次 p50 0.121→0.011 ms，稳态 churn 的 80 轮累计淘汰 11.44→1.14 ms。这些是真实的局部加速，但负收益同样可测：25% 大批量淘汰时 0.917 vs 0.911 ms，基本持平；只有 1 个叶子的链形树因访问积累的陈旧条目，64k/25% 淘汰时 heap 0.952 ms 对原版 0.594 ms；读路径连续访问 128 个叶子时 heap 总访问时间 3.47 ms 对原版 2.66 ms。因此“持久化堆总比原版快”不成立，收益取决于“每次固定遍历/建堆成本”与“读路径维护、陈旧条目、压缩”之间的比例。正确性由确定性时钟下 5 个 seed × 200 步的随机轨迹逐操作对比（淘汰 token 集合、命中长度、`size_info`、叶子路径、时钟调用次数）和五个定向用例覆盖，全部通过；细节、噪声和反例见[V0.3 CPU 记录](docs/experiments/v03-cpu.md)和[V0.3 设计](docs/design/v03-eviction.md)。

GPU 端到端按 V0.2 的同一套工具补齐了正式窗口口径：`bench.json` 记录预热后的 `measure_wall_s`，`summary.json` 的 `throughput_basis` 为 `measure_window_excludes_warmup`，本文所有 V0.3 吞吐结果都不使用 V0.2 旧口径分母。实际完成两次有效候选对照（一次七档位全部成功 `9c560d55`，一次六档位成功、naive 因另一用户占用 GPU3 而缺失 `8ce3349c`）；第三次重复因 GPU3 先后被其他用户的 `run_baseline.py` 和 `finetune.py` 占用，按用户“继续等待 GPU3”的指示没有改用其他显卡或共享计时窗口，故未完成。两次运行中 `radix-heap`/`radix-set` 与原版的淘汰均值方向相反（例如 `radix` 的均值分别为 0.185 与 0.913 ms，`radix-heap` 为 0.378 与 0.331 ms；`pressure` 与 `pressure-heap` 同样翻转），淘汰累计耗时占正式活跃窗口最高也只有 `pressure-heap` 的 0.17%，其余多在 0.04%–0.10%；而正式窗口时长与 TTFT 在两次运行间相差数倍（例如 S2-c8 的 radix TTFT 42.7 vs 150.4 ms，候选前后次序相反）。档位顺序变化且缺少同时间段的 CPU 负载记录，差异无法归因于缓存实现，因此不能声称候选带来端到端收益，也没有稳定证据表明它必然带来退化。最终决定是不把候选设为默认，保留显式开关与实验代码；本次 P1 按“局部成本成立、当前配置端到端收益未证实”止损，不继续在 16k 页池上微调。若要继续追求端到端收益，应先把缓存池/分支数推到淘汰可占窗口 ≥1% 的压力档（例如 4096/8192 页并构造更多短叶子），或者按 V0.2 候选排序先做 CUDA Graph/每步 CPU launch 开销对照；这些属于后续阶段，未在 V0.3 执行。

复现与证据：CPU 端运行 `uv run python scripts/workflow.py --v03-cpu`，结果目录为 `results/v03-cpu-20261214/`（轻量快照）与本地原始 `results/returned/v03-cpu-20261214T141309Z-dcae886d/`；GPU 端运行 `uv run python scripts/workflow.py --v02-gpu GPU-e4bfc7c6-f546-475b-0999-58541c9b1004 --v02-offline --v02-profiles "radix,naive,radix-set,radix-heap,pressure,pressure-set,pressure-heap"`，轻量快照在 `results/v03-gpu-20261214/`（`run1/`、`run2/`、自动汇总 `comparison.json`/`comparison.md`），原始数据在本地 `results/returned/v02-server-20261214T172644Z-9c560d55/` 与 `...174900Z-8ce3349c/`。失败与阻塞记录（网络、共享 GPU 被其他用户占用、`gitignore` 导致远端工作区不干净等）同时保留在回传目录和 [V0.3 GPU 记录](docs/experiments/v03-gpu.md)第 3 节。给独立审核的材料见[V0.3 审核材料](docs/experiments/v03-review-packet.md)，面试讲解材料见[V0.3 面试材料](docs/interview/v03-eviction.md)。
