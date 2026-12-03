# Benchmark实验记录

当前医学成绩总表：[G1–G5最终结果（含Tree G4、Document-wise G5及补跑）](../g1_g5_status_matrix.md)。详细对照：[MedEvidence G1–G5](../MedEvidence_G1-G5对照分析-2026-11-27.md)。完整阅读入口见[docs目录](../README.md)，过程报告见[reports目录](../../reports/README.md)。

分层证据评估基础：[Evidence Retrieval & Coverage v1](../../reports/evidence_metrics_audit_v1.md)，含G1/G2/G3逻辑冻结、来源代理指标、NA边界及72题人工标注准备。

最新三组横向汇报：[BGE＋原Judge / 合作方＋原Judge / 合作方＋S2G微调Judge](../三组Baseline总实验记录与后续方向-2026-11-18.md)，含修复终版成绩、公开参照模型、九组错因排序与后续讨论。

全局汇报见[科研阶段汇报：架构、三套结果、错因、进度与文献](../科研阶段汇报-2026-11-11.md)；正式轮次原记录继续按下表保留。

合作方检索后端的三套Full对照集中见[中科大脑端口评测：2026-11-16全量汇总](../中科大脑端口评测/全量评测汇总-2026-11-16.md)，包含全部历史轮次、公开参照差值、异常及耗时。

按`Benchmark/模型组合 × Benchmark - 轮次 - 月.日.md`保存。每次正式结果单独一份，主要用表格；脚本和原始运行记录仍留在原目录。

同一Benchmark的优化过程集中追加一份“优化记录”，不为每次小样本诊断另开文档。

正式实验记录统一用简短配置表＋全部历史轮次结果表（含较上轮、较明确公开目标的差值）＋几句结果分析。说明各类题数为什么可能变化、异常能否补救；已确认的原因和猜测分开，使用白话，可辅以短例子。不同评测条件注明，目标差值不直接代表同协议SOTA。只汇总正式轮次，不把Smoke混入。

| Benchmark | 记录 | 状态 |
|---|---|---|
| TempoMed | [medical_conflict_rag × TempoMed - r1 - 11.7](<TempoMed/medical_conflict_rag × TempoMed - r1 - 11.7.md>) | 原题721题与32K压力测试已完成；附8题真实过程查看页，公开结果作条件不同的参考 |
| TempoMed r2 | [medical_conflict_rag × TempoMed - r2 - 11.8](<TempoMed/medical_conflict_rag × TempoMed - r2 - 11.8.md>) | 冻结版shuffle_1，546/721、75.73%；23无效/9弃答均保留；多项配置与选项顺序同时变化，分开解释 |
| HealthContradict r1 | [medical_conflict_rag × HealthContradict - r1 - 11.9](<HealthContradict/medical_conflict_rag × HealthContradict - r1 - 11.9.md>) | 81题全库检索，57正确/15有效错答/9无效，ACC70.37%；首批52＋续跑29，完整保留 |
| MedEvidence r1 | [medical_conflict_rag × MedEvidence - r1 - 11.9](<MedEvidence/medical_conflict_rag × MedEvidence - r1 - 11.9.md>) | 284题全库检索，138正确/140有效错答/6无效，ACC48.59%；不确定性两类表现较弱，尚未定位全部原因 |
| TempoMed优化 | [medical_conflict_rag × TempoMed - 优化记录](<TempoMed/medical_conflict_rag × TempoMed - 优化记录.md>) | 全部202个未答对案例分类、四组Gap与来源说明；131/22题分析保留，当前暂停零散优化，推进冻结版全量评测 |
| 三套Benchmark公开参照 | [三个Benchmark公开SOTA参考与评测目标](TempoMed/三个Benchmark公开SOTA参考与评测目标.md) | 2026-11-08整理；按模型、给定文档/检索、顺序及评分条件分别记录，作为后续对标依据 |
