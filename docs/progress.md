# AgentServe 进度

**2026-12-14 · V0.1 尚未完成 GPU 验收。** 推理环境确定采用 CPython 3.12.x，已撤销自动回退。部署入口只查找已有的 3.12，缺失时先按 README 单独准备。运行前校验新建或现有虚拟环境，回传时复核实际 Python 版本。CPU 验收及启动脚本仍可使用系统 Python。

Windows 上 uv 锁定的 20 项 CPU 测试通过。另在临时目录中按 Windows 解释器路径离线验证，拒绝了 CPython 3.13.1，成功创建并复用 CPython 3.12.14 环境。本轮复测发现 Windows 上 `patch.dict(os.environ)` 恢复环境时会丢失 Git 需要的空值，改用独立字典模拟环境。

SSH 和两端的 GitHub 访问已恢复。安装前 Windows、GitHub、Ubuntu 均指向 `48d4dd066f79622f603bb693850580fc8b5e07ce`。服务器直连 GitHub Releases 下载缓慢，主动中止本次下载，按 README 备用流程在本地下载 Linux 包，经 SCP 回传并在两端核对 SHA256。uv 0.9.30 已在服务器个人目录离线安装 CPython 3.12.12，实测可导入 ssl，系统 Python 为 3.10.12。

实验机的 `gpustat --json` 输出进程列表，导致 JSON 解析失败。用个人环境的 gpustat 1.1.1 已验证可读出四张卡的 UUID 与利用率。部署入口将复核指定卡的利用率、计算进程和空闲显存。下一步发布修复，核对三端版本及 CPU 回传结果，再运行单卡验收。CUDA 兼容性和六次真实响应仍待实测。个人 3060 单独验收。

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
