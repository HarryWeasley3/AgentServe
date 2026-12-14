# V0.2 基线实验轻量快照

本目录是 `v02-server-20261214T074723Z-e8219d74` 这次远端运行的**轻量、可追溯副本**。完整的原始数据（客户端 JSONL、调度器探针 JSONL、`gpu.csv`、服务日志、Trace 重建计划等约 11.7 MB）保存在本地 `results/returned/v02-server-20261214T074723Z-e8219d74/`，不进入仓库；仓库只保留校验清单与聚合摘要。

- `run.json`：远端运行的入口信息，含 commit、GPU UUID、profile 列表、各场景退出码与失败项。
- `prepare.json`：模型与依赖准备结果，含权重 SHA256、依赖版本、GPU UUID。
- `model-path.txt`：远端服务器上的模型快照路径。
- `SHA256SUMS`：远端运行目录顶层文件在服务器上计算出的 SHA256 清单。
- `hashes.txt`：回传本地后对**所有**文件（含 profiles/ 与 trace/ 下的原始数据）重新计算的 SHA256 清单，可用它验证本地原始数据未被改动。
- `summary.json` / `summary.md`：由 `scripts/v02_analyze.py` 在本地重新生成的聚合摘要。远端原始的 `summary.regenerated.*` 同样保留在回传目录中；本地重新生成是因为修复了渲染与 idle 窗口统计，聚合数字不变。
- `trace/trace.json`：Mooncake Trace 重建计划的校验信息（条数、缩放、抽样）。

复现命令见 `docs/experiments/v02-baseline.md`。
