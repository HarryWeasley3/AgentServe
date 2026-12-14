# V0.3 GPU 端到端对照轻量快照

本目录是两次有效 GPU 运行的轻量副本，对应提交
`3d6ff599072acbfd53e126ffdc468e0c1791fdf0`。完整原始数据（各档位
`scheduler.jsonl`、`gpu.csv`、场景 `client.jsonl`、服务日志和失败运行）保存在本地
`results/returned/`，不进入仓库。

- `run1/` = `v02-server-20261214T172644Z-9c560d55`，7 个档位全部成功（exit 0）。
- `run2/` = `v02-server-20261214T174900Z-8ce3349c`，6 个档位成功；naive 因 GPU3
  被其他用户占用而失败（整轮 exit 1），候选与原版对照可用。两次运行都没有 naive
  以外的数据缺失；naive 只有 run1 一份正式窗口样本。
- `comparison.json` / `comparison.md` = `scripts/v03_aggregate.py` 对两轮结果目录的
  自动汇总（场景级逐次值、中位数比值、档位级淘汰统计与候选结构计数）。
- 每个 run 目录保留该轮顶层证据：`run.json`、`prepare.json`、`model-path.txt`、
  `summary.json`、`summary.md`、`correctness.json`、`correctness.md`、`commit.txt`、
  `exit.txt`、`run.remote.log`、远端生成的 `SHA256SUMS`、以及本地生成的
  `hashes.txt`。原始 profiles 不在此快照中。
- GPU3 的 UUID 为 `GPU-e4bfc7c6-f546-475b-0999-58541c9b1004`；正式测量窗口和
  吞吐口径见 `docs/experiments/v03-gpu.md`，候选实现与回退方式见
  `docs/design/v03-eviction.md`。

第三次完整重复原计划在上面的两轮之后执行，但 GPU3 持续被其他用户的
`finetune.py` 占用（已核实不属于本项目），按用户"继续等待 GPU3"的指示没有改用
其他显卡，也没有与其他用户共享实验窗口；因此本快照记录的是两次有效重复和一次
失败轮的阻塞，而不是三次完整重复。失败运行的目录后缀为：
`v02-server-20261214T141726Z-9bbf596c`（准备阶段网络失败）、
`v02-server-20261214T142011Z-1c98426a`（radix 完成、naive 被其他用户干扰、其余
档位 preflight 失败）。它们未进入本快照统计。
