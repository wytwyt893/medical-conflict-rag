# Compact V2.2 在线提取对照

仅评估单条 Evidence 生成 Claim。所有新输出均在本目录。原始24条是开发集，240条为锁定协议后的构造参考测试；自然医学研究泛化未测。首次 CPU 启动因本地 queue.py 与 Python 标准库重名停止，0次生成。改名为 orchestrate.py，通过预检后启动正式进程。

在本目录执行：

```bash
watch -n 15 'python3 -B scripts/progress.py'
tail -F logs/queue.log logs/8B_dev.log logs/27B_dev.log
cat outputs/queue_status.json
ls reports
```

tmux 会话为 `mcr_claim_v22_20261210`，主实验不依赖 SSH 保持连接。新集启动后日志为 logs/8B_new.log 和 logs/27B_new.log。按系统时间显示进度。单条生成限600秒；仅接受完整逐题提交；有 inflight 收据的调用须单独审查。GPU冲突等待，系统错误停止受影响的模型；不会自动重新生成失败项。

- run_manifest.json、configs/frozen_pipeline.json 和 configs/new_data_frozen.json 分别记录资产、评分协议和新数据身份。
- outputs/{8B,27B}/{P2,P3}/ 保存原始生成、token、耗时、显存、两种后处理结果以及精确原文位置。开发集 P2 的原始文本在历史 raw，history_P2 仅存新增 CPU 分析及指针。
- reports/three_level_metrics_*.csv 是各组实际完成样本的描述统计；reports/paired_ablation_metrics.csv 的 all_shared_ids 和 paired48 才适合比较组间优化收益。
- reports/FINAL_REPORT.md 在开发验收及收尾时更新，以标题和队列状态区分阶段快照与最终结果。身份识别、语义、字段支持及就绪率均需结合分母和代理定义阅读。
- 两组全跑时最多新增 1008 次生成：2×(24+2×240)。历史 P2 与每组的 Repair 分支不重复推理。每个任务状态保存在 stage1_status.json 和 stage2_status.json。

无活动 worker、无未审查调用，且仍在原预算内时，从本目录运行 `../../../artifacts/envs/treerag_qwen38/bin/python -uB scripts/orchestrate.py` 恢复。重复启动会被进程锁拒绝。仅对已有提交重新汇总可运行 `../../../artifacts/envs/treerag_qwen38/bin/python -B scripts/report.py`，运行结束时使用 `--close`。不延长原始截止时间。

