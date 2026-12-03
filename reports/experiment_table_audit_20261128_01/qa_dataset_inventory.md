# S2G三个公开数据集盘点

> 阅读整理版（2026-12-01）。2026-11-28的数据准备快照，不代表当前实时建库或运行进度。
> [原始归档与同目录数据文件](<../../artifacts/runs/03_benchmark/experiment_table_audit_20261128_01/qa_dataset_inventory.md>) · [最终G1–G5总表](<../../docs/g1_g5_status_matrix.md>)
> 文内仅写文件名的JSON/CSV及命令路径仍指原始运行目录；原始归档保持不变。

本轮只核对本地文件和历史记录，不请求合作方服务；“已入库”仅指保存的历史成功收据，不保证当前远端仍可用。

| 数据集 | Train题 | Validation题 | Test题 | 共享语料段数 | 合作方索引 | 本地BGE/E5/BM25索引 |
|---|---|---|---|---|---|---|
| hotpotqa | 90447 | 7405 | 未下载/本版本无test | 5233329 | 已入库（历史收据） | 未发现 |
| 2wikimultihopqa | 167454 | 12576 | 12576 | 398354 | 本地导出完成，未见入库结果 | 未发现 |
| triviaqa | 61888 | 7993 | 7701 | 1207801 | 本地导出完成，未见入库结果 | 未发现 |

原始文件在`artifacts/data/raw/{dataset}/`；派生数据统一在`artifacts/data/derived/{dataset}/s2g_v1_20261123/`。其`queries/`只含ID、题面、dataset、split；Gold、别名和Supporting Facts单独放`offline/`。每套`eval_first1000_ids.json`为原validation顺序前1000个唯一ID，已核对，不是全部validation。

三套queries/labels逐题检查了ID集合、重复、split、标签可用性；语料按既有Manifest复核SHA和行数。原始Parquet/JSON仅盘点路径、大小及下载收据，未重下载，也未重新解析全部原始语料；具体版本、Hash证据和检查层级见provenance。

| Validation | 有答案题数 | 有Supporting Facts题数 | 事实总条数 | 多答案/别名题数 |
|---|---|---|---|---|
| hotpotqa | 7405 | 7405 | 18005 | 0 |
| 2wikimultihopqa | 12576 | 12576 | 30687 | 0 |
| triviaqa | 7993 | 0 | 0 | 7989 |

- HotpotQA：distractor题面版本，检索语料为BEIR fullwiki的5,233,329段，不能用每题10段context代替全库。保存title＋sent_id，但Gold原句到BEIR段的可靠映射仍需单独实现；有标签不代表Supporting Fact Recall现在即可计算。原语料Manifest记录94段空正文，后续索引/检索需明确其保留和标题回退政策。
- 2Wiki：本地官方dev映射为validation；12576道test无公开答案，不能评分。train/dev/test的context合成共享语料，与固定S2G代码口径一致，不按每题Gold限制检索；这是题库上下文并集，不是无限维基。Supporting Facts及reasoning_evidences已在离线标签中保存。train/test有1个相同规范化题面、ID不重叠，需保留这一泄漏风险提示。
- TriviaQA：rc.wikipedia；61,888/7,993/7,701题均有答案。48,822来源页切为1,207,801段；只有答案别名和来源页，无句子级Supporting Fact Gold。不能拿来源页当必要证据Gold。正式S2G CSV仅单答案，benchmark_aliases另保留全部别名，两种成绩必须分列。

## 已有运行与索引

Hotpot历史53/53分片、5,233,329段入库成功，完成记录时间2026-11-25 00:58（北京时间）；随后5题×6候选检索映射通过，模型调用0。实际Embedding revision仍未知。2Wiki、Trivia已有完整本地导出和服务计划，未发现真实入库/QA完成收据。本地三套BGE/E5向量索引和官方BM25索引未找到；医学BGE索引不能用于维基问答。

G1–G5三套公开数据的15个QA成绩格均为NA。检索Smoke、Judge的300条开发状态评测和CPU fixture都不能填入QA EM/F1。

## 开放式评分入口与差异

已有`experiments/03_benchmark/common/score_open_qa.py`，不是缺评分函数。输入为question_id、status、文本answer；先按固定expected_ids对齐，拒绝重复/额外ID，缺失或无效按0分计入总分母。

- EM：小写、去标点/冠词、合并空白后，与任一允许答案完全一致。
- Token-F1：规范化后按词的多重集交集计算每题P/R/F1，多答案取最大，再按题平均。它不是医学分类Macro-F1。
- `s2g_csv`复用固定上游单答案口径；`benchmark_aliases`是额外别名口径。Hotpot官方yes/no/noanswer特殊处理、2Wiki官方别名/推理证据评分尚未完整接入，不能将现有通用评分称为三套官方原生全指标。
- 上游`evaluate_S2G-RAG.py`只取预测出现顺序前1000唯一ID，每ID最后一行；本地入口预先冻结题单，将缺失保留为0，因此与“只评分实际返回的前1000题”还有缺失处理差异。

固定上游commit：`a891e5652a8521e4ddbea1fa76771ff6819819e7`。现有5题准备入口仍为合作方＋SetR602＋原Qwen Judge＋Llama-3-8B提取/回答（7168输入/8192上下文），Top6、4轮、retrieval-first＋full_gap_v1。它不是官方Llama-3.2-3B LoRA Judge＋judge-first S2G，也不是医学G1–G5原模型组合。最近选择的Llama3.1长上下文入口尚未体现在这份公开QA计划里；正式跑前需要明确版本及统一预算，不能静默换名填表。
