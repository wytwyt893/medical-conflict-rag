# Claim V4.1：结果账本与两级证据检查

固定V4已有Stage A的4个结果，不重跑A。B每篇输入完整13句，**包括原V4未送B的方法候选**；只允许原Qwen无LoRA，每篇最多一次B、总≤2次，需另获本批GPU批准。

| 文件 | 职责 |
|---|---|
| `ledger.py` | Gate 1登记、短B接口、Gate 2分类、共享13 Schema组装；不加载模型 |
| `run.py` | 默认CPU重放/准备；`--gpu`仅执行批准的2次B，关键错误停止、不重试 |
| `experiment.toml` | 独立配置、依赖和结果路径；正式G2与16目录保持不变 |

```bash
# 36项CPU回归：含真实旧输出重放与明确虚构的Adapter测试
artifacts/envs/inference/bin/python -m unittest tests.research.test_claim_v41_ledger_gate
# CPU准备；目标目录已有时拒绝覆盖
artifacts/envs/inference/bin/python experiments/02_research/17_claim_v41_ledger_gate/run.py
# 仅在本批明确获批、gpu_approval.json绑定Manifest后运行
artifacts/envs/inference/bin/python -u experiments/02_research/17_claim_v41_ledger_gate/run.py --gpu
```

当前包：`artifacts/runs/02_research/17_claim_v41_ledger_gate/qid3_20261119_03/`。01/02为未用卡CPU预检。03已完成批准的2次B，4个Result全部返回，但40字段漏写、2字段重复登记、2个literal links不合格，0Claim。旧V4诊断用`mode=historical_v4`，本轮用`mode=v41`。

生成后原汇总与CPU准备文件发生FileExistsError，失败日志/原始输出保留。**最终账本、阶段/字段/组装检查在03的`cpu_finalization_01/`；根目录同名文件为旧CPU准备草稿，未覆盖。** CPU恢复使用原两次输出，新增GPU调用0；当前GPU开关false，显存归零。运行后只把未来CPU准备文件改放`cpu_preflight/`，模型调用与解析逻辑不变；执行时源码见原归档。774项CPU检查及39项相关回归通过。

```bash
# 当前完成包的只读复核：不重新生成，不覆盖历史输出
artifacts/envs/inference/bin/python artifacts/runs/02_research/17_claim_v41_ledger_gate/qid3_20261119_03/verify_completed.py
```

`finalize_cpu.py`只用于这类两次原始生成齐全后的CPU汇总恢复，目标已存在即拒绝；本批恢复已完成，不重复运行。禁止重新`--gpu`或覆盖03；后续新批须独立配置/目录与批准。

B只输出每个Result ID的`links`、`unknown_fields`、`not_applicable_fields`、`unresolved_fields`与状态/理由。字段名、方向和统计枚举从13共享Schema读取。所有11字段须明确记账；漏写就是`missing_output_field`。原文短语用`text`，归一化另存`normalized_value`，不以改写代替原文。引用列表为空属于`missing_evidence_link`；有引用但无法确定条件归属属于`semantic_uncertainty`。

CPU仅对明确未知序列化null，不断言文献未报告；核心字段未知阻止组装，剂量/随访已有词面线索时也阻止以unknown跳过。其他未报告判断仍需人工，不能声称能自动检查所有医学字段缺失。即使共享Validator接收，组装状态仍是`needs_review`，医学正确性NA。

精确短语重复出现时保存全部真实位置，不猜一个位置；最终字段仍使用短语，原句作为证据引用。局部补查函数只在同篇原Chunk中查指定原文短语，每个Result至多一次，不应用修复、不调用模型或Retriever。本批默认0次补查，不在2次B外追加调用。

报告：[claim_v41_ledger_gate_audit.md](../../../reports/claim_v41_ledger_gate_audit.md)。尚未取得本批批准前GPU开关必须为false；不调用Judge/Conflict Analyzer/API、不训练、不Push。
