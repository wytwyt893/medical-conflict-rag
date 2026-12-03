# 尚缺实验与复算方式

> 阅读整理版（2026-12-01）。2026-11-28的缺项与复算说明，不据此自动启动任务。
> [原始归档与同目录数据文件](<../../artifacts/runs/03_benchmark/experiment_table_audit_20261128_01/missing_experiments.md>) · [最终G1–G5总表](<../../docs/g1_g5_status_matrix.md>)
> 文内仅写文件名的JSON/CSV及命令路径仍指原始运行目录；原始归档保持不变。

当前只做补表，不启动以下实验。

| 项目 | 状态/缺项 | 下一步前置条件 |
|---|---|---|
| 医学G1/G2/G3 | 三库终版已核验 | 可直接复用，保持混合修复协议说明 |
| G4 Tempo | 已完整并合并32题补跑 | 561/721；仍有1无效，未授权再补 |
| G4 Health/Med | 原目录浅树与原索引已准备；无全量QA | 先锁定Route A运行协议和模型，建树/40题Route B检索不能替代QA |
| G5三库 | Tempo补跑后561/721；Health65/81；Med135/284 | 本次直接列最终结果；剩余2/5/5无效留存，无新增补跑 |
| G1–G5公开S2G QA | 三库共15格缺失 | 统一命名、模型、题单、Retriever与预算后才安排Smoke；本轮不执行 |
| Hotpot全库 | 历史入库＋5题检索通过 | 实时连通、实际Embedding/索引版本及容量需后续验证，不由本轮CPU审计确认 |
| 2Wiki/Trivia合作方库 | 本地完整语料/导出就绪，未见入库完成 | 后续另行授权上传/建库；不复用医学Collection |
| 本地公开Retriever | 未找到三库BGE/E5/BM25正式索引 | G1/G4/G5需各自对应索引；不同Embedding不可混用 |
| 公开QA下游 | 开放式answer/EM/Token-F1代码已具备、5题计划未跑 | 现计划Llama3 8K，需明确是否迁移已选Llama3.1；与原Qwen G1–G5分开命名 |
| 支持证据过程指标 | Hotpot/2Wiki离线标签已有 | 实现title/句号到实际检索段/句的可验证映射；不按文章命中冒充事实召回 |

G5三库未表现出一致收益：Tempo对G1+15题、Health+8题、Med−3题；预算及修复不同，只能描述结果，不能证明Extractor-B有因果收益。G4与G5在Tempo均561正确，但题目结果不必相同。

## CPU复算

本次所有文件在新目录内；再次执行必须使用一个尚不存在的输出目录：

```bash
artifacts/envs/inference/bin/python -B experiments/03_benchmark/common/experiment_table_audit.py --output artifacts/runs/03_benchmark/experiment_table_audit_20261128_recheck_01
```

纯评分器检查（不加载模型、不访问网络）：

```bash
artifacts/envs/inference/bin/python -B -m unittest tests.benchmarks.test_open_qa_scoring -q
```

以后已有真实公开QA预测时可单独离线评分；下例文件占位符需替换为真实预测和新输出路径，本轮不执行：

```bash
artifacts/envs/inference/bin/python -B experiments/03_benchmark/common/score_open_qa.py   --derived artifacts/data/derived/hotpotqa/s2g_v1_20261123   --predictions <真实开放式预测.jsonl>   --expected-ids artifacts/data/derived/hotpotqa/s2g_v1_20261123/eval_first1000_ids.json   --answer-policy s2g_csv --output <新的评分目录>
```

provenance记录来源文件SHA、ID范围、合并规则、评分代码、数据版本和NA理由；模型权重本轮未重新加载或逐分片复验，沿用已冻结身份收据。未覆盖任何旧成绩、预测、Trace、Gold或Manifest。
