# 240 条新 Evidence 的在线配对测试

本批从 `compact_v22_overnight_20261210_0150` 复用冻结题单、权重、P2/P3、CPU 修复器和评价器。24 条开发集的结果随包保留。新集是 240 条受控合成 Evidence，包含 340 条构造参考命题。两套模型各生成 480 次，四个模型与 Prompt 组合共 960 次。每个组合从同一份输出计算两种修复条件。

先对预登记的 48 条逐条做 P2 和 P3，再对剩余 192 条先跑 P3 后跑 P2。输入原文逐题核验，Gold 仅用于离线评分。单卡 OOM 或超时会留下未完成项和日志。达到本批时限后只对已提交的记录评分。

在本目录查看进度：

```bash
watch -n 15 'python3 -B scripts/progress.py'
tail -F logs/8B_new.log logs/27B_new.log
```

tmux 会话为 `mcr_claim240_20261210`。进度中的“新集”以每个模型 480 次生成为分母，“开发”行是缓存。最终进程退出码在 `logs/queue_exit.json` 和 `logs/new_exit.json`。结束后读取 `reports/FINAL_REPORT.md`；配对差异见 `reports/paired_ablation_metrics.csv`，八组实际样本规模见 `reports/three_level_metrics_new_test.csv`。

## GPU0 接力

`mcr_claim240_gpu0_relay` 在独立 tmux 会话等待 8B 的 480 份记录通过核验及其进程退出。GPU0 通过项目锁和间隔 30 秒的空卡复查后，加载与 GPU1 相同的 27B。原 worker 保持正序，接力 worker 在当前阶段的尾部领取独占任务。完整输出通过链接交付；进度工具只计普通文件，运行中请用上述进度命令，避免直接读取尚未提交的 IPC 占位。

GPU1 日志在 `logs/27B_new.log`，GPU0 日志在 `logs/27B_gpu0_new.log`，GPU0 原始提交在 `outputs/27B_gpu0/commits/`。统一结果仍在 `outputs/27B/{P2,P3}/`。最终 `relay27/merged_480.json` 按冻结题单列出每条结果的来源 GPU、文件和 SHA256，并核对独立调用收据、原始 GPU1 日志与 480 个唯一键。
