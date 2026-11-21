# qid3 Claim V2：固定四窗口

只用 G2 第1轮实际选中的两篇文献；复用13目录的Schema、Prompt与逐条接收器，不改历史实验。

| 项目 | 设置 |
|---|---|
| 文献 | pubmed:15534239、pubmed:21519001 |
| 原始固定素材 | 2块、26句；送入模型的是旧X2的原4窗口，不新增句子 |
| 模型 | 原Qwen3-4B-Instruct-2507，无LoRA |
| 生成 | 4次Builder；无Selector、Judge或检索调用 |
| 预算 | 输入16384／总上下文20480／输出4096；batch1、BF16、SDPA、greedy |
| 设备 | GPU0/1任选一张A100；0MiB、0%及无计算进程，两次间隔30秒 |
| 停止 | 最长20分钟；关键错误停止，不自动重试 |
| 模型输入 | 原问题、当前窗口原句、共享格式规则；无答案、Pool B或人工标注 |

## 当前状态

- `qid3_20261119_01`：模型加载后、生成前，JSONL迭代器被误当列表；停止，实际调用0次。原日志和源码快照保留。
- `qid3_20261119_02`：修复后的CPU准备包，697项测试通过；不是第二次GPU尝试，原样保留。
- `qid3_20261119_03`：用户批准后4次生成已完成，GPU0／207.39秒／allocated峰值8.23GiB。7条Schema通过、5条出处通过、0条字段支持通过，最终接收0；Judge为`no_valid_evidence`，无新Judge调用。四窗口仅覆盖原26句中的13句，第9／25句未送模型。当前`gpu_approved=false`，显存已释放，不追加调用。

## 入口

```bash
# CPU回归；不加载模型
artifacts/envs/inference/bin/python -m unittest discover -s tests

# CPU准备：experiment.toml须指向一个不存在的新run目录
artifacts/envs/inference/bin/python experiments/02_research/14_claim_v2_smoke/run.py
```

仅在用户批准后设置本批开关、重新准备独立运行快照，再执行`run.py --execute-approved`。本批已在关闭开关前执行`check_results.py`完成CPU复算；运行时配置在`execution_config.toml`，源码在`source_snapshot.tar.gz`。当前活动配置仅有GPU批准从true变false，不用它冒充原运行配置。

关闭开关后可直接只读重放真实输出，不加载模型、不改批准：

```bash
artifacts/envs/inference/bin/python - <<'PY'
from importlib import import_module
import json
from pathlib import Path
I = import_module('experiments.02_research.13_preselection_x2_repair.claim_interface')
p = Path('artifacts/runs/02_research/14_claim_v2_smoke/qid3_20261119_03')
read = lambda name: [json.loads(s) for s in (p/name).read_text().splitlines()]
d = json.loads((p/'fixed_input.json').read_text())
corpus = {c['candidate_id']: c for c in d['selected_chunks']}
calls, saved = read('model_calls.jsonl'), read('claim_validation.jsonl')
assert len(calls) == len(saved) == 4
for call, row in zip(calls, saved):
    spans = json.loads(call['messages'][1]['content'])['source_spans']
    result = I.receive(call['raw']['text'], spans, corpus, call['raw']['finish_reason'])
    assert result == row['validation']
print('4/4 CPU replay matches; no GPU/API calls')
PY
```

| 文件 | 用途 |
|---|---|
| `prepared_inputs.jsonl` | 四次实际模型输入，保留原Span ID |
| `model_calls.jsonl` | 完整原始输出、输入、Token、耗时、显存 |
| `claim_validation.jsonl` | 每个窗口的逐条验收与整窗JSON错误 |
| `per_claim_checks.jsonl` | 每条候选单独一行，保留原候选与失败原因 |
| `accepted_claims.jsonl` | 精确ID去重后的Silver及完整出处，不自动合并近似命题 |
| `measurement_review.jsonl` | 患者自报／医生评价／SRT词面检查；不当作医学判定 |
| `judge_cpu_request.json` | 仅从当前有效Claim重建来源；不执行Judge |
| `acceptance.json` | 机器复算记录；医学准确率、Gold Recall与Conflict F1均NA |

引用预算仍为1024 token。所有接收Claim保留供检查；超过预算时，Judge准备结果标为`budget_blocked`，不偷偷删减。引用到某句不等于正确表达了那句的医学结果。

结果说明：[claim_v2_smoke_results.md](../../../reports/claim_v2_smoke_results.md)。
