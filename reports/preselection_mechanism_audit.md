# 12句预选机制：源码与实际统计

本次仅CPU复算。原72题、原12句、822条Silver、G2与Evidence State不变；补充候选不是Gold。计数单位是“题内去重句”，同句跨题出现分别计数。

**这里检查的是离线Silver预标注的12句截取，不是正式QA中的SetR/Extractor。** 它会影响标注候选覆盖，但这些比例不能直接当作G1/G2/G3答错的原因或模型偏好。

| 源码 | 具体逻辑 |
|---|---|
| [words / STOP](../experiments/02_research/11_medical_evidence_state/prepare.py:19) | 英文小写分词；not、no、higher、lower、guideline等在停用词中 |
| [LexicalIndex](../experiments/02_research/11_medical_evidence_state/prepare.py:23) | 全库Chunk词面BM25用于Pool B找块；不是BGE分数 |
| [prepare，Pool A/B](../experiments/02_research/11_medical_evidence_state/prepare.py:99) | A：G1/G2/G3所有历史召回及可见证据并集；B：全库Top12块＋发布方关联来源内Top12块 |
| [add](../experiments/02_research/11_medical_evidence_state/prepare.py:117) | 同文献＋逐字相同Quote合并，保留多处supports与进入路径；不同文献不合并 |
| [prepare，选12句](../experiments/02_research/11_medical_evidence_state/prepare.py:131) | 30—3500字符过滤、分数降序/Unit ID升序；B/A/B/A通道，再无文献上限回填 |

## 实际打分与截断

`块BM25 = Σ log(1+(N-df+0.5)/(df+0.5)) × tf×2.2 / (tf+1.2×(0.25+0.75×L/avgL))`。N是Chunk总数；df是含词Chunk数；k1=1.2、b=0.75。Pool B两份Top12取并集，不是24个互不相同文段。

`句分数 = Σ[t属于原题词集合∩原句词集合] log(1+N/(1+df(t)))`。每个重叠词只记一次，无句子TF、长度归一化、时间/版本/PICO/方向加分。此score不是历史Retriever分数，也不是SetR排名。

B/A/B/A每遍扫描同一降序列表；加入后“当前总数能被3整除”即结束该遍，因此只在正常足额时近似各3句，并非严格3:3:3:3配额。A通道仅接历史Extractor/Judge/Reasoner见过的精确原句，范围小于整个Pool A；共同属于A/B的句也可先在B通道入选。同篇上限3只作用于四遍扫描，fallback不再检查，最后chosen[:12]。没有随机抽样；配置seed没有参与这里。

例如B第一遍只找到2句，A第一遍只加1句就达到总数3并结束；并不是A再固定加3句。

源码的set词集合求和顺序未固定，重新运行可能有浮点末位差异；本次分数按原式在1e-10容差内逐条检查，选句使用保存的原score，72题顺序全部精确复现。没有重跑全库找候选。

## Pool贡献（互斥统计）

| 数据集 | 候选A独有 | 候选AB | 候选B独有 | 12句A独有 | 12句AB | 12句B独有 | 选句合计 |
|---|---|---|---|---|---|---|---|
| tempomed | 4391 | 2948 | 1402 | 44 | 200 | 44 | 288 |
| healthcontradict | 9882 | 3965 | 1899 | 41 | 206 | 41 | 288 |
| medevidence | 4782 | 2263 | 1249 | 25 | 223 | 40 | 288 |
| ALL | 19055 | 9176 | 4550 | 110 | 629 | 125 | 864 |

| 来源分区 | 候选数 | 入选数 | 该区入选率 | 占全部入选 |
|---|---|---|---|---|
| A_only | 19055 | 110 | 0.58% | 12.73% |
| AB | 9176 | 629 | 6.85% | 72.80% |
| B_only | 4550 | 125 | 2.75% | 14.47% |

| 成员口径（AB各自包含） | 候选数 | 入选数 | 占864句 |
|---|---|---|---|
| Pool A | 28231 | 739 | 85.53% |
| Pool B | 13726 | 754 | 87.27% |

AB只计一次，不能将A/B成员比例直接相加。Pool B的reference_document_search用到了离线发布方关联文献名单；这是人工候选发现辅助，不是盲检索效果或Gold证据。没有使用标准答案改写原句。

| 数据集 | 总候选句 | 长度合格 | 被长度过滤 | 最后入选 |
|---|---|---|---|---|
| tempomed | 8741 | 7193 | 1548 | 288 |
| healthcontradict | 15746 | 14560 | 1186 | 288 |
| medevidence | 8294 | 7419 | 875 | 288 |
| ALL | 32781 | 29172 | 3609 | 864 |

## 历史路径与集中度

| 数据集 | 历史可见句 候选→入选 | G2提取句 候选→入选 | 入选平均文献数 | 同篇>3题数 | fallback入选 |
|---|---|---|---|---|---|
| tempomed | 228→81 | 182→65 | 3.29 | 23 | 109 |
| healthcontradict | 2509→157 | 1201→88 | 7.29 | 5 | 30 |
| medevidence | 518→94 | 114→51 | 4.67 | 16 | 87 |
| ALL | 3255→332 | 1497→204 | 5.08 | 44 | 226 |

| 实际加入通道（不等于Pool互斥分区） | B第一遍 | A第一遍 | B第二遍 | A第二遍 | 回填 |
|---|---|---|---|---|---|
| tempomed | 72 | 48 | 54 | 5 | 109 |
| healthcontradict | 72 | 67 | 68 | 51 | 30 |
| medevidence | 72 | 51 | 57 | 21 | 87 |
| ALL | 216 | 166 | 179 | 77 | 226 |

有明确的历史已提取/已见原句优先通道，但没有直接按历史Retriever rank、score或SetR顺序加分。高原题词面重叠句和关联文献进入B池更有机会；同篇限制回填时放松。上述比例受分数、来源和资格同时影响，不能解释成模型自身偏好。

历史可见原句入选率为10.20%，其他候选为1.80%。这是本预选程序的分布，不是模型偏好或因果效应。

## 41题风险怎样得来

| 数据集 | 存在但12句无否定/不确定词面的题数 | 全部题数 |
|---|---|---|
| tempomed | 18 | 24 |
| healthcontradict | 13 | 24 |
| medevidence | 10 | 24 |
| ALL | 41 | 72 |

仅在30—3500字符候选上，用`no significant|not significant|did not|does not|insufficient|uncertain|inconclusive|no evidence`（忽略大小写）找词面命中；题内有命中、已选句零命中就计一题。没有医学相关性、Outcome或比较条件判断。

确实包含不能直接当反方结果的文本：Health118“Can dupixent treat eczema?”中，unit:978121d72f8486139da70afb与unit:bf29e386f8a854c95d23e09c命中公司“uncertainty of market acceptance and commercial success”风险声明；这是商业免责声明线索，不是湿疹治疗无效结论。41不是41道真实反方证据遗漏题。

## 分层词面保留（仅代理，非医学Recall）

| 数据集 | 线索 | 候选 | 入选 | 该类入选率 |
|---|---|---|---|---|
| tempomed | negative_uncertain | 114 | 4 | 3.51% |
| tempomed | version_year | 801 | 56 | 6.99% |
| tempomed | clinical_condition | 1293 | 80 | 6.19% |
| tempomed | outcome_measurement | 563 | 38 | 6.75% |
| healthcontradict | negative_uncertain | 364 | 22 | 6.04% |
| healthcontradict | version_year | 840 | 25 | 2.98% |
| healthcontradict | clinical_condition | 1349 | 46 | 3.41% |
| healthcontradict | outcome_measurement | 949 | 31 | 3.27% |
| medevidence | negative_uncertain | 425 | 26 | 6.12% |
| medevidence | version_year | 529 | 17 | 3.21% |
| medevidence | clinical_condition | 544 | 44 | 8.09% |
| medevidence | outcome_measurement | 981 | 56 | 5.71% |

没有硬编码偏爱某个文献ID，但Pool B的关联来源搜索和fallback会造成集中。机制没有覆盖版本变化、临床条件或多研究结论的保障：TempoMed可能按相同词面只留一类条件；Health可能混预防/治疗或声明；Med可能混自报/客观量表。能确认的是结构性盲点，是否“系统性忽略”及临床比例仍缺人工标签，记NA。年份命中可能只是参考文献，不自动代表指南更新。

## 独立补充审核列表

[artifacts/runs/02_research/13_preselection_x2_repair/cpu_repair_20261119_02/supplementary_candidates.jsonl](../artifacts/runs/02_research/13_preselection_x2_repair/cpu_repair_20261119_02/supplementary_candidates.jsonl)：72题、828条原12之外候选，按文献及Outcome/版本/条件/方向词面线索组织。每条保留全部supports、原score、原候选排序、进入Pool路径、原文与来源；每篇最多3条，先每类一条，再按原分数补足到最多12。无相关性Gold、无新增Qwen标注，不替换原12。

逐题统计：[artifacts/runs/02_research/13_preselection_x2_repair/cpu_repair_20261119_02/preselection_by_question.jsonl](../artifacts/runs/02_research/13_preselection_x2_repair/cpu_repair_20261119_02/preselection_by_question.jsonl)。只读复算命令：`artifacts/envs/inference/bin/python experiments/02_research/13_preselection_x2_repair/audit.py --check`；写入新结果可加`--out artifacts/runs/02_research/13_preselection_x2_repair/recheck_01`，已有目录拒绝覆盖。
