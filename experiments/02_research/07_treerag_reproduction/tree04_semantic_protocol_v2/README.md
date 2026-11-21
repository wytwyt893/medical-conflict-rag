# Tree04 T3 精简协议 V2

独立修复层；不修改旧 `tree04_semantic_audit_v1/grouping.py`、历史输出或原树。

- `protocol.py`：单一字段表→Schema/Prompt；短引用、明确unknown/不适用/漏写；逐行原文支持校验，CPU附完整来源。
- `prepare.py`：旧106行状态与44条拒收的CPU回放，8行选择、2/4行六次调用计划、Tokenizer成本估计与中文报告。
- `run_smoke.py`：默认只做CPU身份/Hash检查；`--execute`仍需新批准，绑定Manifest，不能沿用旧14次授权。没有任何自动全106行衔接。

```bash
# 输出目录必须不存在；不加载模型权重，不用GPU或网络
artifacts/envs/inference/bin/python -B experiments/02_research/07_treerag_reproduction/tree04_semantic_protocol_v2/prepare.py \
  --output artifacts/runs/02_research/07_treerag_reproduction/tree04_protocol_v2_20261121_02

artifacts/envs/inference/bin/python -B experiments/02_research/07_treerag_reproduction/tree04_semantic_protocol_v2/run_smoke.py \
  --run artifacts/runs/02_research/07_treerag_reproduction/tree04_protocol_v2_20261121_02

artifacts/envs/inference/bin/python -B -m unittest tests.research.test_tree_compact_protocol
```

条件的合法值必须来自该字段自己的枚举。临床条件只引用本行Population/PICO列，主题要引用确实写出主题的文本。WHO编号只按原文保留；WHO/ECOG体能状态单独字段，不由编号推断。真实小库没有明确体能状态示例，这项只用明确标为模拟的CPU测试覆盖，不能声称已由真实GPU验证。

每个临床字段恰好一个状态：`conditions`有值、`unknown_fields`未确定、`not_applicable_fields`有明确“不适用”原句。未声明状态是漏写，不能静默补未知。`null`或字符串`unknown`不能冒充观测值。只规范化英美拼写/横线排版，不自动改医学字段或补引用。

`legacy_regression.jsonl`是保守表示转换，不是新版真实生成。`cost_fixtures.jsonl`仅估Token：包括无效旧断言和占位unknown，禁止进入模型或作为接收结果。8条旧通过/任何新通过都只是结构与保守来源门控；医学准确率仍NA，人工审核前human_verified=false。
