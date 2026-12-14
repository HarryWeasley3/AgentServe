# V0.3 CPU 正确性与淘汰微基准轻量快照

本目录是远端提交 `14061c39fc06b5e23d54d4c8c8d53068a7c68349` 的
`v03-cpu-20261214T141309Z-dcae886d` 运行的轻量副本。完整回传目录（含远端日志）
在本地 `results/returned/v03-cpu-20261214T141309Z-dcae886d/`；仓库只保留顶层
证据文件。

- `commit.txt` / `exit.txt`：远端提交与总退出码（0）。
- `verify.exit` / `verify.json`：确定性差分测试与五个定向用例结果（passed=true）。
- `cpu.exit` / `cpu.json` / `cpu.md`：V0.3 淘汰分项微基准的原始结构与可读表。
- `verify.remote.log` / `cpu.remote.log`：运行日志。
- `SHA256SUMS`：远端生成的文件清单；回传后可用它复核本地文件未被改动。
- `hashes.txt`：本地重新计算的全部副本文件 SHA256（含 README.md）。

这次运行中，验证脚本本身在第一次尝试（`v03-cpu-20261214T140937Z-c11c3766`）
因叶子身份与跨实例 uuid 的使用错误而失败；错误在提交 `14061c3` 修复后重跑通过。
CPU 微基准在两次尝试里都成功执行；本文档采用重跑目录的数据。
