# AgentServe 进度

**2026-12-13 · V0.1 进行中：跨主机 CPU 工作流已建立并通过验收。** 本轮不涉及 GPU 推理、模型下载、性能实验或功能开发。Windows 工位负责开发与发布，服务器只拉取并执行已发布代码。

## 本轮完成内容

本地 Windows 工程仍是唯一源码目录。GitHub 复用已有仓库 `HarryWeasley3/AgentServe`，首个提交为 `e235974bbccaa2392a6faac762fce06ff87084cf`，共 15 个项目文件。`AGENTS.md` 只保留在本地，`.local` 辅助配置、登录信息、原始日志、虚拟环境、上游源码和下载缓存均未进入仓库；`.gitignore` 覆盖这些内容以及模型权重、编译缓存和大型结果文件。Mini-SGLang 继续固定为 `9a91cfafe754aa85daee49998176275667eb58f2`，其来源、许可证和固定策略与上一轮一致，未因仓库初始化而改变。

SSH 使用本地私有别名 `agentserve-server`，配置保存在未跟踪的 `.local/ssh_config` 中。登录使用本机已登记的 Ed25519 公钥，`BatchMode=yes` 下可直接执行远程命令，未覆盖已有密钥或授权，也没有在代码、配置和日志中保存密码。服务器个人目录已安装 uv 0.9.30，项目克隆到 `~/projects/AgentServe`，由 uv 基于系统 Python 3.10.12 独立创建 `.venv`，没有复制 Windows 的虚拟环境。

## 验收结果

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

## 遗留问题与下一步

共享服务器的 GPU 使用适配尚未开始：仍需在获得单卡许可后核对 GPU UUID、资源占用、CUDA 依赖和显存采样方式。`scripts/v01.py` 仅面向个人 RTX 3060，完成上述适配前禁止在服务器运行。GPU 推理依赖和锁文件也未建立，按本轮范围要求没有安装或下载。

仓库目前为公开状态。若需要改为私有仓库，应在 GitHub 修改可见性，并在服务器上为仓库配置只读 Deploy Key，再以 `python scripts/workflow.py --deploy-key` 运行；现有脚本已支持该路径。工位 SSH 别名依赖未跟踪的 `.local/ssh_config`，换电脑时需按 README 重新填写。远端日志中的中文 Git 提示可能因服务器 locale 显示为乱码，不影响命令、退出码和校验和。

下一步仍是 V0.1：在共享服务器上完成单卡 GPU 选择、依赖隔离和资源检查，经许可后运行 Qwen3-0.6B 的真实请求验证，并分别记录服务器与个人 3060 的结果；未验证前不进入 V0.2。
