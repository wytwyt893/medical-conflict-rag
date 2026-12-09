# 实验过程报告入口

当前过夜任务：[G1 Reasoner四模型对照：运行与检查](G1_Reasoner过夜运行-2026-12-02.md)。

这里保存过程检查、Smoke、错误诊断与验收。正式成绩总表和汇报分析见 [docs/](../docs/README.md)。统一使用已有目录名 `reports/`，不另建 `report/`。

## G1–G5整理与G5过程记录

| 文档 | 说明 |
|---|---|
| [公开QA数据盘点](experiment_table_audit_20261128_01/qa_dataset_inventory.md) | 2026-11-28数据/索引/评分入口快照 |
| [缺项与CPU复算命令](experiment_table_audit_20261128_01/missing_experiments.md) | 同日审计的缺项，不代表当前实时进度 |
| [MedEvidence证据变化](extractor_b_vs_g123_medevidence_20261127_01/evidence_analysis.md) | G1→G5逐题证据诊断 |
| [G5配置检查](g5_extractor_b_three_benchmarks_20261127_01/g5_config_audit.md) | 已有Run复用与参数差异 |
| [G5证据变化](g5_extractor_b_three_benchmarks_20261127_01/evidence_analysis.md) | 三库过程证据统计，非Gold Recall |
| [G5补跑前成绩](g5_extractor_b_three_benchmarks_20261127_01/three_benchmark_comparison.md) | 历史542/721版本；最终成绩请看[最新总表](../docs/g1_g5_status_matrix.md) |
| [G5执行状态快照](g5_extractor_b_three_benchmarks_20261127_01/execution_status.md) | 历史运行状态 |
| [G5资源安排快照](g5_extractor_b_three_benchmarks_20261127_01/resource_allocation_update.md) | 历史安排，不能视作新任务授权 |
| [TempoMed原全量验收](g5_extractor_b_three_benchmarks_20261127_01/tempomed_acceptance_20261128_01/acceptance_report.md) | 原批次验收，保留其原统计口径 |

这些阅读版均链接原始归档；原始文件与同目录JSON/CSV保留原位。来源Hash及整理对应关系见[整理清单](document_organization_20261201.json)。

## 已有研究过程

- 证据评估：[指标检查](evidence_metrics_audit_v1.md)、[72题审计](72_questions_evidence_audit.md)、[Extractor归因](extractor_failure_attribution_audit.md)。
- Claim实验：[接口检查](claim_schema_interface_audit.md)、[V2](claim_v2_smoke_results.md)、[V3](claim_v3_smoke_results.md)、[V4](claim_v4_decoupled_results.md)、[V4.1](claim_v41_ledger_gate_audit.md)。
- Tree小库：[并行Smoke](tree04_parallel_smoke_results.md)、[T2-Direct对照](t2_direct_comparison.md)、[阶段决策](t2_final_decision.md)。
- 标注与Evidence State：[人工审核说明](human_annotation_guidance.md)、[Evidence State](evidence_state_v1.md)、[Trace案例](trace_replay_cases.md)。
- 多跳路线：[S2G阶段审计](multihop_s2g_phase0_audit_2026-11-23.md)。

过程报告描述对应批次，不自动代表当前方案或最终全量成绩；未来需要生成同类报告时直接放在本目录，不只写到运行目录。

- [A3B续跑与统一引用诊断（2026-12-02）](G1_Reasoner_A3B续跑与引用诊断-2026-12-02.md)

- [8B-Constrained：117题补充运行](G1_Reasoner_8B约束补充运行-2026-12-02.md)

- [C0医学条件与结论差异初筛 V2（2026-12-03）](C0医学条件与结论差异初筛-2026-12-03.md)：179题工作包；16题读审保留，163题自动待审，非Gold。
