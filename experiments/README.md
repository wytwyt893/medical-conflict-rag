# 实验目录导航

2026-11-20当前主线：算法暂挂，恢复07树/08图工程。07的tree_index.py/retrieve.py已补原章节树、分组协议和检索端口；08的source_ledger.py补图单元原文映射。Tree原章节结构和三套Graph来源目录仅CPU生成，尚无真实LLM树/医学图/增强Embedding；后续模型、数据库和GPU任务另行确认。

2026-11-20当前：[18 G2 Extractor流转检查](02_research/18_extractor_failure_attribution/README.md)完成CPU检查和28题复查队列；302题/840轮原文可追溯，旧22条不能算医学确认失败。V4.1暂停，下一先人工确认必要证据，不启动GPU/API/训练。详见[结果](../reports/extractor_failure_attribution_audit.md)。

2026-11-19当前：[17 Claim V4.1账本与Gate](02_research/17_claim_v41_ledger_gate/README.md)完成2次B，冻结A的4个Result全部有响应，仍0Claim。生成后汇总文件冲突已CPU独立恢复，未重跑GPU；774项检查通过、247旧文件不变，批准关闭。下一仅CPU职责/字段协议与人工复核，见plan的2.3.4.7—2.3.4.8。[16 V4](02_research/16_claim_v4_decoupled/README.md)、[15 V3](02_research/15_claim_v3_smoke/README.md)、[14 V2](02_research/14_claim_v2_smoke/README.md)、13及G2保持原样。

2026-11-19最新：qid3固定输入11次GPU调用结束，显存已释放；Claim接收和空证据问题见[提取报告](../reports/multispan_claim_extraction.md)，不追加调用。下一2.3.4.3人工审核及CPU改进。

2026-11-19此前CPU准备：[12题人工审核与Multi-span/Judge Pilot](02_research/12_multispan_review_pilot/README.md)已完成CPU准备、可编辑/导出工作台；人工语义pending，qid3 GPU Smoke待明确批准，不自动衔接X3。

2026-11-18最新：[72题Silver与Evidence State](02_research/11_medical_evidence_state/README.md)已完成独立预标注/CPU回放，未改在线Pipeline；下一2.3.4人工复核。下方带日期状态保留历史，以[plan](../docs/plan.md)文首为准。

2026-11-18最新：[Evidence Retrieval & Coverage v1](03_benchmark/evidence_audit_v1/README.md)完成CPU冻结、指标与72题标注准备；下一步人工筛查。下列带日期任务保留历史，当前队列看[plan](../docs/plan.md)。

当前任务（2026-11-16）：**2.2.4.3.2，合作方＋微调Judge Smoke已挂tmux。** [09_s2g_judge](02_research/09_s2g_judge/README.md)按“合作方Smoke→人工选全量→合作方Full→BGE Smoke→人工选全量→BGE Full”运行；两个Full均未批准。每套Smoke含单/双卡、batch1/2/4与long；旧三套全量和32题补跑结果不改，不重跑开发集或训练。树／图准备保留，当前队列以[plan](../docs/plan.md)为准。
`01_baseline`放工程基线，`02_research`放方法准备，`03_benchmark/<名称>`放各Benchmark的专用脚本/配置；`03_benchmark/common`放共用工具。模型、数据和结果放`artifacts/`。

## 当前主要看这些文件

以下文件均在`03_benchmark/tempomed/`，完整入口见[experiment.toml](03_benchmark/tempomed/experiment.toml)。

| 文件 | 用途 | 状态 |
|---|---|---|
| [benchmark.py](03_benchmark/tempomed/benchmark.py) | prepare准备排列；check检查文件；check-sources全库来源检查；simulate跑CPU循环；score独立计分 | CPU修复后167项测试/全库来源通过 |
| [diagnose_smoke.py](03_benchmark/tempomed/diagnose_smoke.py) | 用完成记录统计错题、逐轮新增证据、重复状态和耗时 | CPU；不重新推理或改原结果 |
| [run_smoke.py](03_benchmark/tempomed/run_smoke.py)、[smoke.toml](03_benchmark/tempomed/smoke.toml) | 真实索引、先1题再10题、独立计分；支持显式复用索引 | 同10题重测完成，当前批准清空；尚无全量入口 |
| [tempomed_evaluation.toml](03_benchmark/tempomed/tempomed_evaluation.toml) | 已确认的检索范围、固定种子、评分和记录要求 | 保留准备时状态；运行状态看run/status.json |
| [prepare_tempomed_context.py](03_benchmark/tempomed/prepare_tempomed_context.py)、[tempomed_context_chunking.toml](03_benchmark/tempomed/tempomed_context_chunking.toml) | 完整句、章节和表格上下文切块 | 已完成 |
| [prepare_tempomed.py](03_benchmark/tempomed/prepare_tempomed.py)、[tempomed_preparation.toml](03_benchmark/tempomed/tempomed_preparation.toml) | 初步整理问题、答案、原文和来源；提供切块函数 | 保留上游入口 |
| [fetch_tempomed_documents.py](03_benchmark/tempomed/fetch_tempomed_documents.py) | 下载557篇原文并记录来源 | 已下载；保留重建入口 |
| [../common](03_benchmark/common/experiment.toml)中的读取/统计/下载工具 | 多个Benchmark复用 | 与专用脚本分开保存 |

## 全部主题按用途分组

状态只说明当前用途，不表示历史文件可以直接删除。

| 状态 | 目录 | 用途 |
|---|---|---|
| **当前** | [03_benchmark/tempomed](03_benchmark/tempomed/experiment.toml) | 721题、三份排列、评分与CPU循环 |
| 共用工具 | [03_benchmark/common](03_benchmark/common/experiment.toml) | 多个Benchmark共用的下载、读取与统计 |
| 历史材料 | [02_research/01_conflict_benchmark](02_research/01_conflict_benchmark/experiment.toml) | 早期Benchmark结果、原文下载记录与训练数据重合检查 |
| 共用运行器 | [01_baseline/04_pipeline_qa](01_baseline/04_pipeline_qa/experiment.toml) | 历史完整问答入口、结果检查与CPU重放；TempoMed适配时复用 |
| 共用功能 | [01_baseline/03_bge_retrieval](01_baseline/03_bge_retrieval/experiment.toml) | BGE检索的真实/CPU测试 |
| 共用材料 | [01_baseline/01_assets_and_environment](01_baseline/01_assets_and_environment/experiment.toml) | 模型下载、版本和环境准备 |
| 共用材料 | [01_baseline/02_data_and_cpu_interfaces](01_baseline/02_data_and_cpu_interfaces/experiment.toml) | cpgQA准备、旧数据导入；统一cpu_smoke.py用loop/retrieval两种模式检查接口 |
| 共用工具 | [01_baseline/07_acceptance_and_replay](01_baseline/07_acceptance_and_replay/experiment.toml) | 中间过程查看页与历史重放入口 |
| 已完成 | [01_baseline/05_citation_transport](01_baseline/05_citation_transport/experiment.toml) | 保留短引用功能检查与配置；两份一次性诊断脚本已移除 |
| 已完成 | [01_baseline/06_document_order](01_baseline/06_document_order/experiment.toml) | A策略保留逐轮文档顺序的配置 |
| 已完成 | [01_baseline/08_repository_organization](01_baseline/08_repository_organization/experiment.toml) | 旧目录迁移、路径查找及本次清理备份 |
| 已完成探索 | [02_research/03_setr_order](02_research/03_setr_order/experiment.toml) | SetR候选顺序敏感性测试 |
| 暂缓 | [02_research/02_guideline_sources](02_research/02_guideline_sources/experiment.toml) | 先前NIH指南的清点、版本对照和原文搜索 |
| 后续准备 | [02_research/04_medgraph_interface](02_research/04_medgraph_interface/experiment.toml) | MedGraph源码接口检查；未接入正式流程 |
| 后续准备 | [02_research/05_treerag_interface](02_research/05_treerag_interface/experiment.toml) | TreeRAG遍历接口草案；不等于官方复现 |
| 后续准备 | [02_research/06_conflict_provenance](02_research/06_conflict_provenance/experiment.toml) | 原文位置和冲突记录接口草案 |
| **当前复现准备** | [02_research/07_treerag_reproduction](02_research/07_treerag_reproduction/experiment.toml) | 按TreeRAG论文自行复现，CPU检查和待定模型配置；完整后端未实现 |
| **当前复现准备** | [02_research/08_medgraphrag_reproduction](02_research/08_medgraphrag_reproduction/experiment.toml) | 固定MedGraph源码、独立建库及原文返回接口准备；完整后端未运行 |
| 历史运行 | [02_research/09_s2g_judge](02_research/09_s2g_judge/experiment.toml) | 最终epoch3独立Judge，全量及32题修复已完成冻结；剩7题停止追加 |
| 分层评估 | [03_benchmark/evidence_audit_v1](03_benchmark/evidence_audit_v1/experiment.toml) | 三组冻结、来源代理指标、72题初始模板、G2/G3配对诊断与SetR排序接口 |
| 已有交付 | [02_research/11_medical_evidence_state](02_research/11_medical_evidence_state/experiment.toml) | 72题Silver、Claim/关系/State、双模式历史回放与人工复核卡；已结束GPU，未在线启用 |
| 当前准备 | [02_research/12_multispan_review_pilot](02_research/12_multispan_review_pilot/experiment.toml) | 12题审核工作台、独立人工记录/裁决、多Span与qid3固定输入对照；新GPU未批准 |

## 结果与清理记录

| 项目 | 说明 |
|---|---|
| 每个主题的`experiment.toml` | 登记脚本、配置、环境和依赖 |
| 每个主题的`results/` | **链接**到`artifacts/runs/同阶段/同主题/`；展开看到的是同一份结果，不是副本 |
| 旧路径 | 用下面的`resolve`查询以前的目录迁移或本次移除文件的备份；移除脚本需先恢复原位置再重跑，不能直接执行备份路径 |
| 本轮清理 | 用户确认移除旧ConflictMedQA专用4脚本、一次性诊断2脚本和旧指标专用测试；两个CPU检查入口合并为cpu_smoke.py，保留loop/retrieval模式 |
| 可恢复备份 | `artifacts/runs/01_baseline/08_repository_organization/experiment_cleanup_20261106_01/backup/`，保持原相对路径；完整清单在同级manifest.json |
| Benchmark新目录 | 专用脚本在`03_benchmark/<名称>/`；新结果在`artifacts/runs/03_benchmark/<名称>/`。旧结果不搬，迁移清单与原代码在benchmark_layout_20261106_01 |
| 当前TempoMed数据 | `artifacts/data/derived/tempomed_mcq_v1/`；共享已有35906块，保留独立答案与选项映射 |
| 保留范围 | 模型、原始/派生数据、索引、历史结果、当前共享脚本和树图准备均保留 |
| 用卡 | 每批先报告并获用户批准；这些导航命令不会启动模型 |

```bash
artifacts/envs/inference/bin/python -I -B scripts/experiments.py list
artifacts/envs/inference/bin/python -I -B scripts/experiments.py show tempomed
artifacts/envs/inference/bin/python -I -B scripts/experiments.py check
artifacts/envs/inference/bin/python -I -B scripts/experiments.py resolve <旧路径>
```

统一CPU入口的完整参数例子见[根目录README](../README.md#cpu-初始化与检查)；`loop`为A/B脚本模拟，`retrieval`为cpgQA假向量检查，都不是TempoMed真实模型结果。
