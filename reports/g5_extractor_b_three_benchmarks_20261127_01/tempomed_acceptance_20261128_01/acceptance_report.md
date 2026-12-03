# TempoMed G5 全量验收（2026-11-28，CPU-only）

> 阅读整理版（2026-12-01）。历史过程快照，保留原记录日期和结论；当前医学最终成绩以docs/G1–G5总表为准。
> [原始归档与同目录数据文件](<../../../artifacts/runs/02_research/g5_extractor_b_three_benchmarks_20261127_01/tempomed_acceptance_20261128_01/acceptance_report.md>) · [最终G1–G5总表](<../../../docs/g1_g5_status_matrix.md>)
> 文内仅写文件名的JSON/CSV及命令路径仍指原始运行目录；原始归档保持不变。

**721题已跑齐，原评分器复算为542/721，75.17%。工程运行完整，但未表现出相对G1的准确率收益。**

11月27日22:00:45完成。沿用原721个shuffle_1 Question ID；原数据中的idx并非连续0—720，验收按Manifest完整ID集合进行，不按最大idx判断漏题。5题Smoke＋旧分片已提交1题＋GPU0续跑715题，最终逐条合并一致，无漏题、无重复计分。没有重新运行模型。

## 1. 成绩及配置

| 指标 | 历史G1 | G5：Document-wise B |
|---|---:|---:|
| 正确／全部题目 | 546/721 | 542/721 |
| 主Accuracy，含无效题作分母 | 75.73% | **75.17%** |
| 有效错答 | 143 | 141 |
| 合法弃答E | 9 | 8 |
| 无效 | 23 | 30 |
| Macro-F1（A–D；E及无效作为漏答） | 77.21% | 77.17% |
| 平均检索轮次 | 2.30 | 2.35 |
| T1判充分题数 | 356 | 337 |
| 执行至T4题数 | 278 | 283 |
| 最终保留证据句均数（各有717题可观测） | 7.24 | 9.91 |
| Extractor调用数 | 1,649 | 3,388 |

G5组合：BGE-M3 → SetR602 → 按文档独立调用原Qwen3-4B Extractor → 原Qwen3-4B Judge → 原Qwen3-4B Reasoner。无LoRA、无27B、无Llama、无合作方API、无Tree。最大4轮、Top20、QA batch1、BF16/SDPA/greedy。

**不是严格单变量消融**：模型、BGE索引和SetR602沿用，但G1的Extractor/Judge输入32K、Reasoner16K；G5分别48K、32K。逐文档输入及调用数也是预期变化。不能把结果差异完全归因于分文档策略。

逐题配对：未答对→答对31题，答对→未答对35题，两组都对511题，两组都未答对144题。McNemar双侧精确检验p=0.7122；未发现显著差异，也不能据此证明两者等效。无效题仍计入“未答对”。

## 2. Extractor-B是否真实执行

| 调用所在轮次 | Document-wise调用数 |
|---|---:|
| T1 | 1,474 |
| T2 | 745 |
| T3 | 626 |
| T4 | 543 |
| 合计 | **3,388** |

逐文档记录与model_calls逐题逐轮对应：3,382次通过、6次严格拒收；Joint回退0。1691轮Trace中，6轮在SetR失败后未进入Extractor，另1轮明确跳过Extractor；不能把这些缺少extractor_mode的轮次误认为Joint。

核对9,127个实际候选的ID、正文Hash、文献来源与原语料一致；94,488处原句位置、10,977次提取原句逐字校验通过。这证明出处可追溯，**不证明它们都是答题所必需的医学证据**。Gold Evidence Recall仍为NA。

## 3. 30道无效题

| 阶段 | 数量 | 实际原因 |
|---|---:|---|
| SetR | 6 | 4次输出4096耗尽；2次最终选择格式错误 |
| Extractor | 6 | 5次句子ID越出当前文档调用范围；1次重复ID |
| Judge | 10 | 8次非法Gap类别；1次判充分却仍返回Gap；1次输入超预算 |
| Reasoner | 8 | 6次引用未知编号；1次重复引用；1次输入超预算 |

互斥汇总：24格式/编号/引用＋4输出耗尽＋2输入超限。SetR耗尽为idx289、553、597、691；输入超限为Judge idx201、Reasoner idx382。全部原始失败保留，未修答案或补跑。

## 4. 成本与结论

GPU0续跑段耗时69952.46秒，约19小时26分；不含此前Smoke和初始分片。最终题目平均97.48秒、中位72.35秒、P95为213.93秒。相应模型调用7457次，已记录输入37,035,738 Token、输出3,173,630 Token（7455次有输出Token字段，另外2次不填零）。最高allocated33.26GiB、reserved37.15GiB。

另外13次调用来自中止且未提交最终答案的旧尝试，未混进最终题目效果或上述有效批次成本；历史原件仍在。批准状态已关闭。本次验收不启动任何GPU或新补跑。

可以确定：B多留下了原句，最终答对题数没有增加。不能确定：新增原句是否关键，是否有噪声，以及损失应由Extractor、Judge还是Reasoner承担。下一步若要判断B本身，应固定同样预算做A/B对照；30道工程无效可另批修复，但补跑分数必须与本轮原始分数分开保存。

三库G5均已完成：TempoMed542/721、HealthContradict65/81、MedEvidence135/284；相对G1分别−4、＋8、−3题，没有跨三库一致收益。

## 5. 文件及复核

- `acceptance.json`：独立验收收据、调用/证据/错误统计。
- `invalid_cases.json`：30题原ID、失败轮次、阶段和原错误。
- `source_manifest.json`：本次使用文件的路径和SHA256。
- 原结果：`artifacts/runs/03_benchmark/tempomed/full_document_wise_g5_20261127_01/`。
- 原三库汇总：上一级`three_benchmark_comparison.md`与`metrics.json`，未覆盖。
- 验收脚本：`experiments/03_benchmark/tempomed/accept_g5_cpu.py`；现有验收目录存在时拒绝覆盖。
