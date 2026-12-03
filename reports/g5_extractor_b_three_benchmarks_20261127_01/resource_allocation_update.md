# 最新资源分配与运行入口

> 阅读整理版（2026-12-01）。历史过程快照，保留原记录日期和结论；当前医学最终成绩以docs/G1–G5总表为准。
> [原始归档与同目录数据文件](<../../artifacts/runs/02_research/g5_extractor_b_three_benchmarks_20261127_01/resource_allocation_update.md>) · [最终G1–G5总表](<../../docs/g1_g5_status_matrix.md>)
> 文内仅写文件名的JSON/CSV及命令路径仍指原始运行目录；原始归档保持不变。

2026-11-27 用户指定 GPU0 做 G5、GPU1 做 G4，覆盖此前双卡安排。

- 已停止本任务原双卡父进程及其 worker，保留 6 条已提交最终预测和所有半题 Trace。
- 独立 `g5_gpu0_resume.py` 绑定原实验 Manifest 与新启动器指纹，仅续剩余 715 题，不改变模型、Prompt、预算或评分。
- G5 当前仅使用 GPU0。HealthContradict 65/81 和 MedEvidence 135/284 已完整且符合 G5，直接复用。
- G4 两库构建采用原目录方案；既有 BGE 编码身份一致，无需重复编码，GPU1 无需加载模型。

实际启动命令：

```bash
artifacts/envs/inference/bin/python -B -u experiments/03_benchmark/tempomed/g5_gpu0_resume.py --run artifacts/runs/03_benchmark/tempomed/full_document_wise_g5_20261127_01
```

tmux socket：`artifacts/tmux/g5_gpu0_20261127_01/tmux.sock`；session：`g5_gpu0_20261127_01`。父 PID 2159668，worker PID 2159962（启动时记录）。日志：同目录 `run.log`；逐题 worker 日志和状态位于原 Run 的 `batches/full_gpu0_continuation_gpu0_*`。

实时状态以原 Run 的 `status.json` 为准。`execution_status.md` 是最近一次 CPU 报告快照。原报告模板中的旧双卡恢复命令已被本次 GPU0 资源策略取代，不应直接使用；关键故障须先审查并明确续跑，不能自动恢复或重新分配 GPU1。

完成后父进程自动合并 721 题、调用原评分器，刷新本目录三 Benchmark 报告，再关闭批准并退出。TempoMed 未完成前不生成三库总成绩。

原前 5 题单卡纯 QA 合计 334.02 秒，平均 66.80 秒；检查/加载约 93.31 秒。直接外推 721 题约 13.4 小时，首 5 题较少轮，不能保证代表全库。原 G1 轮次校正仅作规划，约 16–18 小时，仍有较大不确定性；本批不会因过夜窗口结束而截断，明早可能只有部分进度。
