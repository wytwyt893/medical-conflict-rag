# G2 Extractor流转检查

CPU只读检查冻结G2的302道未答对题。暂停V4.1开发；不运行模型、API或训练。

```bash
artifacts/envs/inference/bin/python experiments/02_research/18_extractor_failure_attribution/audit.py
artifacts/envs/inference/bin/python -m unittest tests.research.test_extractor_failure_attribution -v
artifacts/envs/inference/bin/python experiments/02_research/18_extractor_failure_attribution/verify.py
```

默认输出已有时拒绝覆盖。复跑用`--out artifacts/runs/02_research/18_extractor_failure_attribution/<新目录>`。

| 文件 | 内容 |
|---|---|
| `extractor_failure_cases.jsonl` | 全部302题；逐轮Query、候选引用、已选Chunk原文、原句坐标、提取/输入视图、调用来源及缺字段 |
| `extractor_audit_priority_review.jsonl` | 28题待人工复查；旧22条来源预警＋6条不同断点案例 |
| `manifest.json` | 冻结计数复算、来源代理分布、输入Hash、实际模型输入检查与人工标注状态 |
| [结果说明](../../../reports/extractor_failure_attribution_audit.md) | 三套数据的表格、典型原句与架构建议 |

`legacy_category`先分无效/弃答，再按累计召回、选择和最终摘录分互斥类别。
`source_proxy.per_document`逐来源保留多种断点，因此“某研究未留摘录”可以与“另一个研究已留摘录”并存。
这些均不是必要医学证据的Gold归因。

`rounds[].sentence_registry`来自真实Extractor输入分句表，ID由Chunk和原始坐标生成；不重新切块。
`retained_this_round/in_judge/in_reasoner`仅表示同一Chunk内原文范围完整覆盖。`null`表示未观察到该阶段，不记成空证据。
`actual_calls`对照真实调用消息；回答重放显式保留override来源，不能把旧失败调用当作最后回答输入。

人工工作台仍用12目录原网页，原包不改。先按question_id打开原题及Selected原文，再在本轮候选文件中查看12句外的原句；候选上的否定/结果等词面提示不是医学标签。只有原文位置合法＋人工确认相关性/必要条件＋独立复核后，才可形成Gold。现有Silver和程序检查不能替代这一步。
