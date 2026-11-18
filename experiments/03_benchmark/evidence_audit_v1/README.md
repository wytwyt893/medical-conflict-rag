# 证据检索与覆盖评估 v1

仅CPU读取历史记录，不导入模型运行器、不联网、不改Pipeline。固定来源和9组期望计数见`experiment.toml`。

```bash
# 新建快照；目标目录或报告已存在则拒绝覆盖
artifacts/envs/inference/bin/python experiments/03_benchmark/evidence_audit_v1/run.py

# 校验已冻结的源文件及派生文件是否仍与SHA256一致
artifacts/envs/inference/bin/python experiments/03_benchmark/evidence_audit_v1/run.py \
  --verify artifacts/runs/03_benchmark/evidence_audit_v1/freeze_20261118_02

# 只运行CPU单元测试
artifacts/envs/inference/bin/python -m unittest discover -s tests/benchmarks -p test_evidence_metrics.py -v
```

报告：`reports/evidence_metrics_audit_v1.md`。正式使用`freeze_20261118_02`：Manifest、源文件校验、轻量最终预测/逐轮引用、机器指标、测试日志、72题标注包。只另存小份评估代码归档，没有复制权重、全文或完整Trace。`_01`保留首次预检，Health使用较广stance池导致来源指标分母不适用于固定库，相关指标停用；不删除旧记录。

| 文件/模块 | 职责 |
|---|---|
| `sources.py` | 只读数据、完整记录Hash连接、补跑合并和来源登记 |
| `trace_io.py` | 候选/原句映射、跨轮Query、调用日志及真实POST记录检查 |
| `metrics.py` | Recall/nDCG/MRR、保留/覆盖/冲突/跨轮指标，缺可靠标签返回NA |
| `checks.py` | 标准库Schema约束和实际模型输入评分字段隔离检查 |
| `annotations.py` | 确定性抽样、Schema、空表和人工说明；不生成临床Gold |
| `run.py` / `report.py` | CPU构建/校验与单一中文报告 |
| `paired_diagnosis.py` | G2/G3同题退化/改善、停止路径、Gap原JSON与进展检查；新目录输出 |
| `setr_ranking.py` | 固定已选集合的顺序nDCG/MRR、选择＋顺序、人工两两优先关系；缺标签NA |

来源代理不等于Gold。标注模板全部pending；不要将模板或模型Claim直接当作已完成标注。未来填写人工标签应复制到**新标注版本**，保持此快照不变；用`metrics.annotation_metrics()`先检查精确原句再算分层覆盖。

新增CPU诊断（不覆盖冻结02；输出已存在则拒绝重写）：

```bash
artifacts/envs/inference/bin/python experiments/03_benchmark/evidence_audit_v1/paired_diagnosis.py
```

结果：`results/g2_g3_diagnosis_20261118_01/`。`analysis.json`保存计数，`paired_cases.jsonl`保留全部1086同题对照与原Trace指针。`setr_ranking_schema.json`和`setr_ranking_blank_example.json`是排序接口示例，全部等级null，不是已完成标注。使用`ranking_template(turn)`创建新表、`evaluate_setr_ranking(turn, annotation, k=5)`计算；标注绑定原题/本轮完整Query/候选ID顺序，防止套错轮次。

排序只在本轮已选文段之间评估，跨轮不拼全局名次；不为每句证据设优先级。`order_only`固定已选集合，将SetR序列与Retriever在同一集合上的原顺序比较；`selection_and_order`以本轮候选池为参照，同时考察漏选。`strict_preferences`允许只标“A应在B前”，不强制排完整总榜；未知、无序输出或缺完整等级的指标返回NA。现有文档来源只能提供明确标注的Source Proxy，不能替代医学相关性等级。
