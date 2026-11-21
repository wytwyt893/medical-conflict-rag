# Tree04语义建树诊断与最小修复

只读审计原Tree04。原Chunk、BioC、索引、模型与正式Pipeline均不改；本目录不访问合作方API，不训练。

| 文件 | 职责 |
|---|---|
| audit.py | 先重放实际Prompt、原始响应、成员、树、编码输入身份和5条检索Trace；建立T1稳定绑定 |
| units.py | 复用原TempoMed的XML表格解析器恢复推荐行、rowspan、精确来源与跨Chunk映射 |
| grouping.py | T3有限字面规则、共享模型Schema/Prompt/逐单元验收、主题交叉关联和按原ID扩展 |
| metrics.py | 有完整人工Evidence Gold才计算Recall；区分unknown与条件不匹配，保持相同原文Token预算 |
| prepare.py | CPU生成T2/T3候选、对比CSV、指标状态、待审核查询及review_v2.html；只加载本地Tokenizer |
| run_smoke.py | 已绑定并明确批准后才运行固定Qwen小测；不编码、不检索、不调用SetR/QA |

## CPU重现

以下两条命令依次执行。输出目录必须是新的独立目录；若同名已存在，请换版本，不覆盖。

```bash
artifacts/envs/inference/bin/python experiments/02_research/07_treerag_reproduction/tree04_semantic_audit_v1/audit.py --output artifacts/runs/02_research/07_treerag_reproduction/tree04_semantic_audit_v1_20261121_01
```

```bash
artifacts/envs/inference/bin/python experiments/02_research/07_treerag_reproduction/tree04_semantic_audit_v1/prepare.py --output artifacts/runs/02_research/07_treerag_reproduction/tree04_semantic_audit_v1_20261121_01
```

```bash
artifacts/envs/inference/bin/python -m unittest discover -s tests/research -p test_tree_semantic_audit.py
```

旧`tree04_semantic_audit_v1_20261120_01`只保留首轮Phase0 CPU草稿，正式完整交付以11-21的01为准；无GPU结果。

## 结果怎么读

- `root_cause_report.md`及`root_cause_findings.jsonl`：哪些原因已确认、排除、怀疑或未知，包含实际代码行号及Trace路径。
- `group_bindings.jsonl`：25组的稳定成员与标题生成输入范围。旧模型未给标题支持句，`title_support_chunk_ids=null`，不把整组输入冒充标题支持证据。
- `evidence_units.jsonl`：106条推荐行＋4个导航图注；推荐行有53种不同正文，原重复位置全部保留。
- `source_mapping_checks.jsonl`：行级来源检查；supported只表示结构和原文可回溯，不表示医学准确。
- `tree04_semantic_comparison.csv`：每个原组分别列T0/T1/T2/T3 CPU候选，保留其不同统计单位。
- `retrieval_smoke_metrics.json`：历史真实成本、CPU成本、结构指标及NA原因。没有把CPU候选当成新模型实验。
- `review_v2.html`：旧标题、原Chunk、推荐行、字面条件、跨行继承和精确来源。
- `query_review.jsonl`：12条文献原始PICO问题＋4条明确标为研究者编写的条件探针。候选目标未获人工确认，不用于计算正式Recall。
- `decision_report.md`：是否扩库与下一步选择的白话说明。

## T2/T3的边界

T2只恢复**当前56块已包含**的XML文本；不能可靠恢复的内容记unresolved并保留原Chunk回退，不从未提供的全文补入信息。表头与栏目标题作为上下文，不能当独立推荐。原文推荐代码及证据等级保留原样，不自动翻译为疗效结论；完整表注仍保留在原Chunk。

T3 CPU候选只匹配有限的明确字面条件，不是Qwen输出，也不声称覆盖全部医学表达。没有识别到条件表示unknown，不等于文章没写。WHO数值原样保留，不从WHO编号推断疾病严重程度。不同表格行不合成一条医学结论；允许一个原Chunk通过不同推荐行关联多个主题/条件组。

T3模型接口同样引用单元内已有Span ID；CPU负责出处和允许值检查。某些语义无法被有限规则证明时标记待审，不猜测、不自动纠正模型。Schema和引用通过率不能当医学准确率。新表示是原树之上的轻量交叉关联适配，不是原论文严格复现或完整GraphRAG。

## 新GPU关口

CPU准备生成`gpu_approval.json`，默认`gpu_approved=false`，绑定CPU清单Hash。每批具体范围、卡数、预算及预计耗时仍按AGENTS.md获得明确批准；不能沿用旧04批准。

本次预留的任务仅为106条原推荐行的Qwen主题/条件识别，按文献每批至多8行，原Qwen3-4B无LoRA；16K输入/20K上下文/4K输出，单卡batch1、BF16/SDPA/greedy。严格空卡两次、间隔30秒；关键错误停止，普通单元输出错误保留，不自动重试。真实调用记录写入新的`qwen_smoke_01/`，CPU产物与旧结果保持不变。

获批后才可执行：

```bash
artifacts/envs/inference/bin/python experiments/02_research/07_treerag_reproduction/tree04_semantic_audit_v1/run_smoke.py --run artifacts/runs/02_research/07_treerag_reproduction/tree04_semantic_audit_v1_20261121_01
```

这条命令**不会**启动Flat BGE/T2/T3新编码或检索；这些对照还需独立明确预算、获得批准，并先确认目标证据标签。原SetR接口仍≤20个去重原Chunk。
