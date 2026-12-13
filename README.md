# AgentServe

AgentServe 研究多轮 Agent 服务中的 KV Cache 管理和 CPU 请求调度。Mini-SGLang 提供推理、分词、调度和 Radix Cache。当前工程在上游之外提供环境检查、版本核对、CPU 测试和实验回传，尚未验证真实推理或性能收益。详见[项目说明](PROJECT_SPEC.md)、[进度](docs/progress.md)及[早期部署记录](docs/experiments/v01.md)。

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

固定版本 Mini-SGLang 与 Qwen/Qwen3-0.6B 已在共享服务器完成适配。`scripts/v01.py` 现在要求显式传入获授权的 GPU UUID，默认只监听 `127.0.0.1`，并在正常结束或异常退出时清理自己创建的服务进程组，随后核对显存是否回落。阶段分为 `env`（创建 `.venv-v01` 并安装固定依赖）、`prepare`（CUDA/FlashInfer 算子自检、下载并校验权重）、`run`（启动单卡服务并执行 3 组两轮请求）和 `all`。

```bash
export PATH="$HOME/.local/bin:$PATH"
export AGENTSERVE_CUDA_HOME=/usr/local/cuda-12.4
cd ~/projects/AgentServe
python3 scripts/v01.py all --gpu GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx \
    --out results/v01-server-$(date -u +%Y%m%dT%H%M%SZ)
```

`env` 阶段只在个人目录安装依赖，`prepare` 和 `run` 自动切换到 `.venv-v01` 的 Python 3.12。模型通过 `HF_ENDPOINT=https://hf-mirror.com` 下载到个人缓存，权重 SHA256 与固定修订不一致时立即停止。运行前必须确认该 GPU 已获单卡授权，并先用 `nvidia-smi`/`gpustat` 查看占用；`run` 阶段要求至少 8 GiB 空闲显存。结果目录包含 `env.json`、`prepare.json`、`dependencies.txt`、`gpu.csv`、`responses.jsonl`、`server.log` 和 `cleanup.json`，回传本地后核对提交号与文件哈希，原始日志和权重不提交仓库。

个人 RTX 3060 使用同一入口，但需传入本机对应 GPU 的 UUID，并在独立的 Windows/WSL 环境中运行。V0.1 验收通过前不进入 V0.2，也不做性能优化。
