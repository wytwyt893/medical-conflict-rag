# 12题审核与Multi-span/Judge Pilot

2026-11-19本批qid3调用已结束：11次／247.46秒，峰值allocated8.32GiB，显存已释放；GPU批准开关已关闭。X1仍选句9，X0/X1及X2窗口未整体通过严格接收，X2最终0 Claim；J0_control充分、J1不充分，J2空证据不适合作效果对照。完整原始调用、源码快照和CPU验收保存在本轮`gpu_smoke_01`，不覆盖初始CPU交付Manifest，不追加调用。下方“未批准”表述为执行前准备时状态，当前按本段与实际报告为准。

本实验独立于冻结G2和上一阶段72题包。原72身份保持不变，从审核队列每套取4题作为12题Pilot；Tempo5、Med3、Health117另外作为开发诊断，共15个页面，开发例不算独立测试成绩。

| 材料 | 位置／作用 |
|---|---|
| 研究配置 | `experiment.toml`：GPU批准=false，X3=false；不训练、不检索、不改线上 |
| 当前结果 | `artifacts/runs/02_research/12_multispan_review_pilot/pilot_20261119_01/` |
| 人工工作台 | 结果下`annotation/review_pilot/index.html`：可下载Windows直接打开；含全部候选和上下文，默认隐藏答案 |
| 人工模板与说明 | 同目录`human_review_template.jsonl`、`review_guideline.md`；全部pending |
| 检查／合并 | 同目录两个薄入口复用`reviews.py`，原意见和自动Silver分开 |
| 原始qid3输入 | `qid3_fixed_input.json`：G2第1轮真实2块/26句、原调用消息与行Hash，不加Pool B |
| 显存前的准备 | `gpu_plan.json`：只加载tokenizer测长，不加载模型；最多11次新生成，当前未批准 |
| 候选记忆 | `candidate_memory.jsonl`：155轮/3100候选，Rank与阶段状态；医学相关性保持未知，不做Rank Fusion |
| 报告 | `reports/{human_annotation_pilot,multispan_claim_extraction,judge_grounding_pilot,pipeline_failure_map}.md` |

## 代码

| 文件 | 负责什么 |
|---|---|
| `domain.py`、`multispan_claim.schema.json` | 多Span/字段原文依据/原子Claim、同篇范围、候选记忆 |
| `prepare.py` | 复用已有候选；12题选择、全部候选HTML/卡片/模板、原句预选风险检查与qid3输入 |
| `workbench.html` | 静态模板；浏览器编辑，JSONL下载/重新导入；缓存不替代文件 |
| `reviews.py` | 检查引用与审核字段；保留不同审核者的分歧；只有两人审核＋明确人工裁决才导出Gold |
| `smoke.py` | 原G2 X0/J0历史复用；准备X0/X1/X2与J0_control/J1/J2，同证据预算和独立输出 |
| `report.py` | 四份短报告和工作包说明；未运行阶段保持待批准，不造实验结果 |

## CPU命令

```bash
# prepare已完成，存在时拒绝覆盖；不重复候选定位
artifacts/envs/inference/bin/python experiments/02_research/12_multispan_review_pilot/smoke.py
artifacts/envs/inference/bin/python experiments/02_research/12_multispan_review_pilot/report.py

# 初始模板应得到15 pending / 0 submitted / 0 Gold
artifacts/envs/inference/bin/python artifacts/runs/02_research/12_multispan_review_pilot/pilot_20261119_01/annotation/review_pilot/validate_reviews.py --reviews artifacts/runs/02_research/12_multispan_review_pilot/pilot_20261119_01/annotation/review_pilot/human_review_template.jsonl

artifacts/envs/inference/bin/python -m unittest discover -s tests/research -p test_multispan_pilot.py
```

用户导出JSONL后照工作包说明检查/合并。不要编辑原Silver或冻结标注模板。引用完整原句作为字段来源时可复制其原Span，不必手算短语偏移。多Span共同需要与等价替代不同，不能直接把source_spans映射为旧评估supports的任选命中；未完成医学标注与支持逻辑适配时Gold Recall/Relation F1为NA。

GPU尚未批准。计划仅qid3这一轮、单张空闲A100、原Qwen无LoRA、greedy/batch1；最多11次生成、预计5—15分钟、硬上限30分钟。原Extractor/Judge调用复用不重跑；J0_control增加同一ID/Requirements输入，与J1只改Prompt；J2另改证据与表示，不能混称纯模型能力收益。X3及Health117额外GPU调用不在此批。执行前必须获得本批明确批准，模型8文件/输入Hash复查，两次严格空卡检查；关键错误停止不自动重启。

程序能检查原句出处、引用ID和格式，无法据此确认医学语义。默认所有人工状态pending，不自动把Silver升Gold；测试中虚构审核者仅存在临时测试目录，不进入真实结果。
