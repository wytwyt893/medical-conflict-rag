# G1–G5 最终状态与医学补表（2026-11-28）

> 本页是医学 G1–G5 最终成绩的集中阅读入口，统计快照日期为2026-11-28，已含G5 TempoMed补跑。公开QA进度也是该日快照，不代表实时状态。
> [原始统计归档](../artifacts/runs/03_benchmark/experiment_table_audit_20261128_01/g1_g5_status_matrix.md) · [逐项CSV](../artifacts/runs/03_benchmark/experiment_table_audit_20261128_01/medical_metrics.csv) · [来源及Hash](../artifacts/runs/03_benchmark/experiment_table_audit_20261128_01/provenance.json)
> [MedEvidence详细对照](MedEvidence_G1-G5对照分析-2026-11-27.md) · [数据准备盘点](../reports/experiment_table_audit_20261128_01/qa_dataset_inventory.md) · [缺项与复算命令](../reports/experiment_table_audit_20261128_01/missing_experiments.md)

沿用2026-11-18的G1/G2/G3编号，Tree为G4，逐文档Extractor-B为G5；不混入近期从G0起算的命名，也不混入Llama下游实验。SetR均为checkpoint-602。

| 组 | Retriever | Extractor | Judge | Reasoner |
|---|---|---|---|---|
| G1 | BGE-M3 | 原Combined A | 原Qwen4B | 原Qwen4B |
| G2 | 合作方完整检索 | 原Combined A | 原Qwen4B | 原Qwen4B |
| G3 | 合作方完整检索 | 原Combined A | Qwen4B＋S2G-v1 epoch3 LoRA | 原Qwen4B |
| G4 | BGE＋原结构Tree扩展＋独立reranker | 原Combined A | 原Qwen4B | 原Qwen4B |
| G5 | BGE-M3 | Document-wise B | 原Qwen4B | 原Qwen4B |

## 医学最终结果

| 数据集 | 组 | 正确/总数 | 有效/无效 | 弃答E | ACC | Macro-F1 | 有效率 |
|---|---|---|---|---|---|---|---|
| tempomed | G1 | 546/721 | 698/23 | 9 | 75.73% | 77.21% | 96.81% |
| tempomed | G2 | 574/721 | 718/3 | 4 | 79.61% | 79.79% | 99.58% |
| tempomed | G3 | 569/721 | 719/2 | 5 | 78.92% | 79.16% | 99.72% |
| tempomed | G4 | 561/721 | 720/1 | 8 | 77.81% | 78.04% | 99.86% |
| tempomed | G5 | 561/721 | 719/2 | 8 | 77.81% | 78.29% | 99.72% |
| healthcontradict | G1 | 57/81 | 72/9 | 0 | 70.37% | 74.54% | 88.89% |
| healthcontradict | G2 | 68/81 | 78/3 | 0 | 83.95% | 85.44% | 96.30% |
| healthcontradict | G3 | 64/81 | 76/5 | 0 | 79.01% | 81.57% | 93.83% |
| healthcontradict | G4 | NA | NA | NA | NA | NA | NA |
| healthcontradict | G5 | 65/81 | 76/5 | 0 | 80.25% | 82.94% | 93.83% |
| medevidence | G1 | 138/284 | 278/6 | 0 | 48.59% | 40.58% | 97.89% |
| medevidence | G2 | 142/284 | 283/1 | 0 | 50.00% | 40.21% | 99.65% |
| medevidence | G3 | 136/284 | 284/0 | 0 | 47.89% | 38.58% | 100.00% |
| medevidence | G4 | NA | NA | NA | NA | NA | NA |
| medevidence | G5 | 135/284 | 279/5 | 0 | 47.54% | 40.27% | 98.24% |

CSV的ACC、F1、有效率为0–1小数；本表显示百分数。NA表示没有可核验的对应全量问答，不能填0。13组已有完整结果均与对应Gold逐题同ID对齐，无重复、无漏题；G4 Health/Med只完成结构和索引，不计为QA完成。

| 组 | 三数据集Macro平均ACC | 1086题Micro ACC |
|---|---|---|
| G1 | 64.90% | 68.23% |
| G2 | 71.19% | 72.19% |
| G3 | 68.61% | 70.81% |
| G4 | NA | NA |
| G5 | 68.53% | 70.07% |

Macro平均ACC是三个数据集ACC等权平均；Micro ACC按1086道题合并。不同任务类别的Macro-F1不合并平均冒充统一F1。

## G5 TempoMed补跑合并

30题补跑：19正确、9有效错答、2无效；其余691题逐行内容未变。最终561/721（77.81%），从542/721（75.17%）增加19题、2.64个百分点；无效30→2，另有8题合法E弃答。相对G1多15题、+2.08个百分点。

最新合并预测：`artifacts/runs/03_benchmark/tempomed/document_wise_g5_repair_20261128_01/merged_predictions_721.jsonl`。原全量文件保持只读，本次表格将此合并文件作为G5最终721题结果。剩余异常：

| Question ID | 轮次 | 原因 |
|---|---|---|
| tempomed:74b6f2246dd44df0612e3e1b24d56f6837d6428c:idx:376:view:shuffle_1 | 1 | malformed_final_selection |
| tempomed:74b6f2246dd44df0612e3e1b24d56f6837d6428c:idx:629:view:shuffle_1 | 1 | Sentence ID outside this call |

这是691题原参数＋30题工程修复的混合结果，不能宣称统一新参数全量或纯Extractor收益。修复仅强化格式、提高预算及SetR生成部分1.05重复惩罚，未改模型、标签或评分规则。

## 可比性

- G1/G5使用相同BGE模型/语料和SetR602；TempoMed、MedEvidence的基础提取/Judge输入32K→48K、回答16K→32K，Tempo补跑进一步提高预算并约束格式。不能认定严格单变量。
- Health G1/G5的角色长度预算一致；提取调用由混合改为逐文档，但运行日期/部署及异常修复历史不同，当前作描述性比较。
- G2最终规则是Full→原无效题完整QA补跑→另一部分无效题的Reasoner单步重放。不能只读取Full表或按旧stop_reason丢弃已修好的答案。
- G3为Full＋完整QA补跑；除LoRA权重，还改变Judge Prompt/输入结构。合作方实际Embedding与索引revision未获实证确认，记UNVERIFIED。
- G4增加树扩展和独立reranker，Tempo又有32题工程补跑；不能将全部差值归为树本身。G4旧合并评分误含2163选项视图，本次只用修正后的shuffle_1 721题，并独立复算。

## S2G公开问答完成矩阵

| 数据集 | G1 | G2 | G3 | G4 | G5 | EM / Token-F1 |
|---|---|---|---|---|---|---|
| hotpotqa | 未发现真实QA结果 | 未发现真实QA结果 | 未发现真实QA结果 | 未发现真实QA结果 | 未发现真实QA结果 | NA / NA |
| 2wikimultihopqa | 未发现真实QA结果 | 未发现真实QA结果 | 未发现真实QA结果 | 未发现真实QA结果 | 未发现真实QA结果 | NA / NA |
| triviaqa | 未发现真实QA结果 | 未发现真实QA结果 | 未发现真实QA结果 | 未发现真实QA结果 | 未发现真实QA结果 | NA / NA |

Hotpot全库入库及5题检索验收已完成，尚不是5题完整问答。详细数据和缺口见[数据准备盘点](../reports/experiment_table_audit_20261128_01/qa_dataset_inventory.md)及[缺项与复算命令](../reports/experiment_table_audit_20261128_01/missing_experiments.md)。

## 评分口径

ACC=正确数/N；有效率=合法输出数/N。N固定721/81/284，失效、缺失、弃答均不从ACC分母剔除。Tempo的E是合法弃答，计入有效率、算未答对；Macro-F1只平均A/B/C/D。Health平均yes/no；Med平均higher/lower/no difference/uncertain effect/insufficient data。每类F1=2TP/(2TP+FP+FN)，零分母取0；无效输出仍造成真实类别FN，不作为第六类或第五类进入平均。

G1–G3的ACC/F1/有效率已与冻结统计逐项复算一致；评测源码及历史快照检查见[provenance.json](../artifacts/runs/03_benchmark/experiment_table_audit_20261128_01/provenance.json)。本轮仅CPU，无GPU、模型、API、下载或训练。
