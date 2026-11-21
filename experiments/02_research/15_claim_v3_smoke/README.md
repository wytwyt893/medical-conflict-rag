# Claim V3：完整当前文献 + Evidence-first

| 项目 | 设置 |
|---|---|
| 输入 | qid3原G2第1轮两块，各13句，完整26句；沿用原Span ID及块内位置 |
| Schema／Validator | 原13目录，不改字段、不另建格式；每次最多3条Claim |
| Prompt | 先识别Outcome结果及必要上下文，再列来源、填字段；只输出共享格式，不添加Step A字段 |
| 示例 | 明确虚构的偏头痛研究；与qid3无关，Schema和来源检查均通过 |
| 调用 | 每篇一次，共2次；原Qwen无LoRA，单张严格空闲A100 |
| 预算 | batch1/BF16/SDPA/greedy，输入16K／上下文20K／输出4K，硬上限20分钟 |
| 下游 | 不调用Judge/Conflict Analyzer/检索/API，不训练，不运行原Extractor新对照 |
| 当前状态 | 两次真实生成完成；第一篇JSON坏、第二篇引用失败且医生/患者指标串线，接收0。GPU已释放、`gpu_approval.json=false` |

## 当前材料

`artifacts/runs/02_research/15_claim_v3_smoke/qid3_20261119_01/`

| 文件 | 用途 |
|---|---|
| `preflight.log` | 打印两篇全部Span和完整实际Prompt，方便直接查看 |
| `preflight.json` | 26句覆盖、共享Schema Hash、字段模板与虚构示例验收、5586/5487输入token |
| `prepared_inputs.jsonl` | 仅两行实际模型输入 |
| `fixed_input.json` | 原固定素材白名单；旧窗口留作背景，不用于V3选句 |
| `run_manifest.json`／`source_snapshot.tar.gz` | 运行前代码和输入身份，不因批准状态而修改 |
| `gpu_approval.json` | 单独的本批运行开关，绑定Manifest及最多2次调用；无用户明确批准不启动 |

GPU获批后，执行`run.py --execute-approved`；开始即创建独占标记，成功或关键错误均关闭批准，不自动重启。原始调用保留在`model_calls.jsonl`，接收过程在`claim_validation.jsonl`。

首次生成验收记录时用CPU执行（本批已执行，之后按Manifest只读复核，不重新覆盖完成文件）：

```bash
artifacts/envs/inference/bin/python experiments/02_research/15_claim_v3_smoke/run.py --check-results
```

输出`per_claim_checks.jsonl`、`accepted_claims.jsonl`及`acceptance.json`。逐条接收仍完全复用13目录；不修JSON、不补ID、不改医学字段。生成结束后才检查历史诊断句。

本批成本：11073/3147输入/输出token，生成85.53秒，总137.97秒，allocated峰值8.74GiB。`cpu_diagnostics.json`另保留生成后原文对照：第23句clinician被命题改成participant；未过来源阶段的字段支持记未检查，不冒充医学判断。

CPU回归：`artifacts/envs/inference/bin/python -m unittest discover -s tests`。当前712项通过，不是712道医学QA答对。

**对照边界：** V3同时改变输入覆盖和Prompt，不能把V2→V3变化归为Claim方法的净收益。同26句的原Extractor/Claim-first真实对照尚未运行。未知医学完整性、医学Recall、Conflict F1均NA；最终接收项仍为未人工确认的Silver。

报告：[claim_v3_smoke_results.md](../../../reports/claim_v3_smoke_results.md)。
