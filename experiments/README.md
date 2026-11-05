# 按实验主题查找入口与结果

`01_baseline`对应第1节工程基线；`02_research`对应第2节研究准备。每个主题目录有`experiment.toml`，记录目的、脚本、配置、结果和依赖。`results`是指向本工程`artifacts/runs/同阶段/同主题`的相对符号链接，不复制数据。

| 实验目录 | 对应进度 | 用途 |
|---|---|---|
| [01_baseline/01_assets_and_environment](01_baseline/01_assets_and_environment/experiment.toml) | 1.0 | 模型下载、独立环境与资产完整性 |
| [01_baseline/02_data_and_cpu_interfaces](01_baseline/02_data_and_cpu_interfaces/experiment.toml) | 1.0–1.3 | 固定数据与CPU接口模拟 |
| [01_baseline/03_bge_retrieval](01_baseline/03_bge_retrieval/experiment.toml) | 1.2.1/1.4 | BGE编码与检索覆盖 |
| [01_baseline/04_pipeline_qa](01_baseline/04_pipeline_qa/experiment.toml) | 1.4–1.5.3 | 真实A/B完整问答 |
| [01_baseline/05_citation_transport](01_baseline/05_citation_transport/experiment.toml) | 1.5.3–1.5.4 | 引用长度诊断与短编号回归 |
| [01_baseline/06_document_order](01_baseline/06_document_order/experiment.toml) | 1.5.7 | A策略逐轮文档顺序视图 |
| [01_baseline/07_acceptance_and_replay](01_baseline/07_acceptance_and_replay/experiment.toml) | 1.5.6 | 夜间验收与跨批次重放 |
| [01_baseline/08_repository_organization](01_baseline/08_repository_organization/experiment.toml) | 1.5.8 | 实验目录整理与迁移核验 |
| [02_research/01_conflict_benchmark](02_research/01_conflict_benchmark/experiment.toml) | 2.1.2 | 冲突benchmark与历史重叠审计 |
| [02_research/02_guideline_sources](02_research/02_guideline_sources/experiment.toml) | 2.1.1–2.1.2 | 独立指南与版本来源复查 |
| [02_research/03_setr_order](02_research/03_setr_order/experiment.toml) | 2.2 | SetR候选顺序敏感性诊断 |
| [02_research/04_medgraph_interface](02_research/04_medgraph_interface/experiment.toml) | 2.3 | MedGraph官方源码接口准备 |
| [02_research/05_treerag_interface](02_research/05_treerag_interface/experiment.toml) | 2.3 | TreeRAG论文遍历接口准备 |
| [02_research/06_conflict_provenance](02_research/06_conflict_provenance/experiment.toml) | 2.3–2.4 | 结构原文溯源与claim冲突接口草案 |

查目录和用途（只读，不启动模型）：

```bash
artifacts/envs/inference/bin/python -I -B scripts/experiments.py list
artifacts/envs/inference/bin/python -I -B scripts/experiments.py show 06_document_order
artifacts/envs/inference/bin/python -I -B scripts/experiments.py check
```

例如A文档顺序回归位于`01_baseline/06_document_order/`：配置在该目录，`results/`直接打开本主题的CPU检查、历史重放和真实GPU结果。真实运行器、审计器、重放器由`04_pipeline_qa/`共享，准确路径列在`shared_entrypoints`，不为每个配置复制脚本。

环境由experiment.toml中的entrypoint_environments登记：指南PDF提取使用独立documents环境，模型检索使用inference环境；不因整理目录混装依赖。

新实验配置随实验目录保存；`configs/`只保留项目级资产、来源、数据、Pipeline及本机路径。新结果使用`artifacts/runs/<阶段>/<主题>/<运行ID>/`，保留运行内的生效配置与源码快照。

历史结果已经物理归档，原始JSON、预测、Trace、日志与源码快照均未改写。其内部路径仍是运行当时的记录；旧新映射保存在目录整理实验的`migration.json`。查询旧路径：

```bash
artifacts/envs/inference/bin/python -I -B scripts/experiments.py resolve artifacts/runs/pipeline_smoke_A_document_order_20261105_01/result.json
```

历史run里的launcher是原始记录；当前运行使用主题目录下的配置和现行入口，不直接重放已结束任务的旧启动器。

清理时以一个主题的`results/`为范围，先用`show`看`depends_on`、`used_by`和全局配置引用`project_references`：例如资产身份凭据被后续推理引用，不能与无依赖的诊断结果等同处理。模型、原始数据、派生数据、索引和共享运行器独立保存，不随运行结果一起删除。本次没有删除任何历史文件。

GPU任务仍须逐批先报告并获用户批准；此导航工具不会启动实验、安装环境或使用GPU。
