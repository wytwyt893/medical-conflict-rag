# qid3 Claim V4：结果定位与条件关联分开

仅使用原G2第1轮两块、26句；不修改正式Pipeline。最终Claim仍由13目录共享Schema和Validator接收，中间接口在`interfaces.py`统一定义。

| 步骤 | 执行者 | 负责什么 |
|---|---|---|
| Registry | CPU | 固定S1—S26、原Span ID、原文和块内字符位置 |
| Stage A | Qwen，每篇1次 | 找实际结果句，提出测量方式分类；不生成PICO或引用 |
| 来源初看 | CPU＋当前原文检查 | 排除明显的方法/标题项；不改模型分类，不授予人工Gold |
| Stage B | Qwen，每篇至多1次 | 批量关联当前结果的条件、原文短语及句子ID |
| Assembly | CPU | 取回真实原句、合并明确引用、逐条运行共享Validator |

最小Adapter：CPU把B的字段值和语义枚举串成`atomic_proposition`，原Schema不变。它是字段记录，不是经过医学确认的自然语言命题。方向枚举通过且有引用，仅证明格式和出处存在，不能证明医学判断正确。原Schema每个输出包最多3条；V4逐Claim送审，不能把与V3的接收数量差异全归因模型能力。

```bash
# CPU准备，只能在配置所指结果目录不存在时执行
artifacts/envs/inference/bin/python experiments/02_research/16_claim_v4_decoupled/run.py
# 本批明确获批后才可运行；A结束释放显存
artifacts/envs/inference/bin/python experiments/02_research/16_claim_v4_decoupled/run.py --stage a
# 首次生成来源初看表，不调用模型
artifacts/envs/inference/bin/python experiments/02_research/16_claim_v4_decoupled/run.py --prepare-b
# 根据当前结果原句填写stage_a_source_review.json；不能添加目标句或修改分类
# 再次运行才生成真实B输入并检查Token预算
artifacts/envs/inference/bin/python experiments/02_research/16_claim_v4_decoupled/run.py --prepare-b
# 仅在同批授权和A来源检查通过后执行
artifacts/envs/inference/bin/python experiments/02_research/16_claim_v4_decoupled/run.py --stage b
# CPU汇总；只能在A/B完成或明确跳过B后执行
artifacts/envs/inference/bin/python experiments/02_research/16_claim_v4_decoupled/run.py --finish
```

当前结果：`artifacts/runs/02_research/16_claim_v4_decoupled/qid3_20261119_01/`。原始Prompt在`stage_a_inputs.jsonl`及实际生成后的`stage_b_inputs.jsonl`；`stage_b_preview.jsonl`只是空结果的CPU模板，不能作为真实B输入。每阶段独占启动锁；关键错误不自动重试。

本批已完成A2/B2共4次，GPU0、batch1/BF16/SDPA/greedy、无LoRA。A预算8K/10K/1K，B16K/20K/4K（输入/上下文/输出），实际输入931/931与2095/2044。A4条短Schema/ID通过，来源初看排除1条方法句；B2条均漏必填字段，0组装/接收。GPU阶段总118.79秒，生成21.19秒，allocated8.00GiB/reserved8.16GiB；批准已false，显存释放。无Judge/API/训练或其他题。

结果说明见[报告](../../../reports/claim_v4_decoupled_results.md)。完成后只读复核下面命令，不重新运行准备、GPU或`--finish`覆盖派生结果：

```bash
artifacts/envs/inference/bin/python artifacts/runs/02_research/16_claim_v4_decoupled/qid3_20261119_01/verify_completed.py
```

此命令重放原始响应与检查历史Hash，只生成当前字段诊断，不调用模型。`completion_manifest.json`保留本批交付文件Hash；新增推理须另批。
