# 候选预选检查与X2接口修复

独立于11/12目录及G2。原72题、原12句、822条Silver、历史11次输出和人工记录不改；本轮只CPU，不加载模型。

| 材料 | 位置／用途 |
|---|---|
| 当前结果 | `artifacts/runs/02_research/13_preselection_x2_repair/cpu_repair_20261119_02/` |
| 预选复算 | `preselection_stats.json`、`preselection_by_question.jsonl`；原代码/公式检查，非新检索 |
| 补充审核 | `supplementary_candidates.jsonl`：72题、828条原12句之外候选；未判医学相关性 |
| 阅读副本 | `review_preselection_view.html`：原15页加“原12句”和补充候选标记；独立缓存、可导出，不覆盖原HTML或人工意见 |
| 逐条接收 | `reparsed_claims.jsonl`、`accepted_x2_claims.jsonl`；旧X2恢复1条可溯源Silver，不代表题目证据已充分 |
| 新输入准备 | `prepared_builder_inputs.jsonl`、`repaired_j2_request.json`；只备好消息，尚未调用模型 |
| 共享Schema | `claim_output.schema.json`供Prompt与逐条检查共同读取；不是约束解码已开启 |
| 接入函数 | `claim_interface.py`：`builder_messages`、`receive`、`judge_request`、可注入后端的`run_x2`；真实后端调用仍受本批GPU批准开关限制 |
| 四份报告 | `reports/{preselection_mechanism_audit,claim_schema_interface_audit,x2_repair_results,human_annotation_guidance}.md` |

01是本轮最初CPU预检，原生标题/日期映射补齐前的准备产物，保留不用；当前以02为准。没有覆盖11/12目录、历史评测或人工标注。

```bash
# 只读复算，检查72题旧顺序、32781条原分数和补充列表；不改文件
artifacts/envs/inference/bin/python experiments/02_research/13_preselection_x2_repair/audit.py --check

# 需要重新生成时写到新的独立目录，已有目录会拒绝覆盖
artifacts/envs/inference/bin/python experiments/02_research/13_preselection_x2_repair/audit.py --out artifacts/runs/02_research/13_preselection_x2_repair/recheck_01

artifacts/envs/inference/bin/python -m unittest discover -s tests/research -p test_preselection_x2_repair.py
```

逐Claim拒收保留错误，不猜原文/ID、不自动改unsupported字段。`no_valid_evidence`时不调用J2；有Claim时从其实际原文重建来源。保留可追溯不等于医学准确，Outcome可比性、同亚组/研究、冲突与充分性仍需人工，指标NA。当前未验证新Prompt的GPU生成稳定性，不自动X3、训练、API或全量QA。
