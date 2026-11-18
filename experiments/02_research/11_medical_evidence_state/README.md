# 医学证据状态 V1：72题Silver与旁路回放

固定原72题，三组历史轨迹只用于同题诊断。所有新结果在独立目录；不改在线Pipeline或冻结Baseline。

2026-11-18已完成：72/72题、822条Claim候选、994处精确引用、71条关系候选；两次尝试共73.7 GPU分钟，GPU任务已结束。原72题150轮＋额外2例5轮，共310条双模式快照；602项全仓CPU测试通过。临床完整性全部未知，未新增Gold或QA成绩。

| 文件 | 作用 |
|---|---|
| `prepare.py` | Phase0；精确检查历史句子，合并Pool A，做离线全库/关联来源词面搜索Pool B |
| `annotate.py` | 单卡Qwen离线预标注；6题Smoke后继续72题，两次尝试累计最多4 GPU小时，无训练/API |
| `silver_validation.py` | 保留模型原建议；缺原句依据的字段拒收为未知，并列出原因 |
| `core.py` | Claim/关系Schema、原句/数值校验、保守可比性筛选；模型字段与题目条件分开 |
| `state.py` | Claim Builder、State Manager与`build_next_query`预览；不调用Retriever |
| `replay.py` | G2逐轮historical/enriched两种CPU旁路，额外回放Tempo5/Med3/Health117 |
| `report.py` | 72份复核卡、初筛优先队列和三份中文报告 |
| `verify.py` | 实际模型输入、原文行Hash、Claim→模型调用、逐轮时间隔离与版本化输入检查 |
| `schemas/` | Claim、Relation、State的数据结构；医学未知不填造 |

## 路径

| 材料 | 位置 |
|---|---|
| 冻结输入 | `artifacts/runs/03_benchmark/evidence_audit_v1/freeze_20261118_02/`，只读 |
| 本轮结果 | `artifacts/runs/02_research/11_medical_evidence_state/silver_replay_20261118_01/` |
| 全部候选/来源事件 | `candidate_pools.jsonl`：原句、多位置、三组/轮次/组件、Pool B身份 |
| 独立离线材料 | `offline_review.jsonl`：答案/原标签/关联来源/三组表现；不输入模型或State |
| 模型原始记录 | 首批在结果根目录；修订版在`annotation_02/`；均保留输入、输出、预算、token与耗时 |
| 最终Silver | `annotation_02/silver_annotations.jsonl`；标注均待人工复核、complete=false |
| 复核卡/队列 | `review_cards/`、`review_queue.jsonl`，审核队列分数不是医学错误概率 |
| 状态与事件 | `state_snapshots.jsonl`每轮before/after Judge；`state_events.jsonl`记新增/未解决/未保留；`state_claims.jsonl`、`state_relations.jsonl`为结束总表 |
| 未来Judge输入 | `state_input_views.jsonl`保存每轮当时版本，禁止用结束总表回填早期模型输入 |
| 出处与检查 | `silver_provenance_links.jsonl`连接原始模型调用/语料；`validation_checks.json`及`unit_tests.log`记录检查结果 |
| 报告 | 根目录`reports/{72_questions_evidence_audit,evidence_state_v1,trace_replay_cases}.md` |

## CPU入口

```bash
# 本轮已经完成；复查与重生成阅读报告不使用GPU/API
artifacts/envs/inference/bin/python experiments/02_research/11_medical_evidence_state/verify.py
artifacts/envs/inference/bin/python experiments/02_research/11_medical_evidence_state/report.py

artifacts/envs/inference/bin/python -m unittest discover -s tests/research -p test_medical_evidence_state.py
```

GPU脚本的`--execute-approved --attempt 02`只对应本次附件已授权范围，不是后续任意新任务的通用批准。首批6题质量门槛失败后正常停止，原19次调用/约311秒保留；修订版从总4小时扣掉首批消耗，达到预算立即存剩余队列。新OOM、身份、I/O、设备关键错误停止，不自动重启。

`prepare.py`、`replay.py`是重建入口，输出存在会拒绝覆盖，不应重复运行。`replay.py --input-views-only`只用于首次补齐版本化输入，并逐行检查与原快照一致；本轮也已完成。

## 如何避免泄漏

- 模型Requirements只读题目；文献Claim提取只读各自原句，不给题目年份/患者条件来补文献事实。
- Pool B可由发布方来源辅助离线搜索，保留双方来源；原文没有出现不等于负例。
- Pool B或整题未来语义Claim不进入历史Replay。Observed仅用当时已累计原句；Enriched仅加当轮已选块的原句，标posthoc。
- 当前Judge输出只附加到after_judge快照；before_judge不含当轮判定。充分不会自动完成所有Requirement。
- 词面出现只记mentioned_needs_review；CPU未知关系不伪装医学NLI结论。相反措辞、统计不显著、版本年份均不自动等于冲突。
- Quote偏移属于冻结渲染Chunk；原XML/段落/表格通过corpus的structure_refs追溯，不编造整篇偏移。自动Quote匹配不是临床正确性验证。

模型能力限制：608/822条Claim至少有字段没有满足原句子串约束，已置未知并留原建议；这不等于608条医学结论都错。本次57次关系输入含被拒收建议，因此全部关系只供复核。未来`ConflictAnalyzer.input_view`与逐轮Judge视图过滤这些字段，本轮不追加模型重测。MedEvidence 254/329篇的固定fulltext与abstract文本相同，不能假定已经有完整正文。

标注最多每题12句、关系有限筛选，完整性全部未知。不能把这些Silver当完整Gold Recall，也不能将本72题/答案用于医疗微调或选checkpoint。
