# T2-Direct：最终4K直接证据交付验证

**本轮只用CPU和冻结向量，未生成新Embedding或调用模型。决策：INCONCLUSIVE；保留T2原文单元，停止自动追加Tree实验。**

## 1. 比较口径

A=Flat-BGE原Chunk，B=T2行排序后回填原Chunk，C=T2-Direct原推荐行＋真实表头/栏目/表题/文章与章节标题＋全部真实表格脚注。C不改写、不翻译等级、不添加临床条件，不带同Chunk无关推荐行。106推荐行＋4图注、56Chunk、同BGE revision、同16Query及Qwen Tokenizer全部固定。

A/B缓存4K输出逐题重放完全相同。C复用同57组行向量和16个Query向量，排序不变；精确重复推荐行可逆归为53临床组，4个导航图注组单独标记并消耗预算。所有方法按分数前缀停，不跳过超长项、不切掉半行。A/B原20块上限在4K并未触发；C不设任意行数上限，主要比较最终Token。C将相同原文上下文按来源/文本精确共享，行内保留显式context引用；患者条件仍在每条完整原行中，未被省略。

预算包含实际返回文本、共享上下文以及C的Document/Unit/行号/上下文引用；全量XML偏移、重复位置及Chunk ID在JSON来源侧表保留，如同A/B的机器可读metadata。不是把引文去掉来省Token。无需为补齐脚注重新编码：这里只改输出层，原向量内容和排序冻结。

## 2. 同4096 Token的实际交付

“完整来源行”指行全部原文与本轮要求的原文上下文在交付结果中可回溯，按equivalence_id去重；不是临床上已经充分、可独立解读的人工判定。

| Query组 | 方法 | 平均实际Token | 平均完整来源行 | 平均可见整行但缺上下文 | 全部source hints交付题数 | 医学Recall |
|---|---|---:|---:|---:|---:|---|
| published_PICO | Flat-BGE | 3699.1 | 1.9 | 3.6 | 4/12 | NA |
| published_PICO | T2-Chunk | 3801.3 | 2.0 | 3.5 | 4/12 | NA |
| published_PICO | T2-Direct | 3879.2 | 8.0 | 0.0 | 12/12 | NA |
| authored_condition_probe | Flat-BGE | 3720.8 | 3.8 | 9.0 | 1/4 | NA |
| authored_condition_probe | T2-Chunk | 3979.8 | 2.2 | 11.5 | 1/4 | NA |
| authored_condition_probe | T2-Direct | 3921.0 | 14.2 | 0.0 | 4/4 | NA |

12条PICO在语料内出现，存在自匹配；4条条件探针单列，不把两组混算为真实用户收益。source hints仍是候选，不是医学Gold。人工确认充分证据集合为0，正式Recall、临床错误率、医学可独立理解数、无关上下文Token均为NA。

## 3. 四个条件探针与历史案例

下表是完整来源提示行交付数/预登记来源提示数，不是正确答案数。预登记候选与本轮结果无关，标注目录在加载分数前生成，并且向研究者展示全部53种医学行；没有从C的结果里倒选Gold。

| 探针 | Flat-BGE | T2-Chunk | T2-Direct |
|---|---|---|---|
| ambulatory | 8/8 | 0/8 | 8/8 |
| hospital_no_oxygen | 0/10 | 0/10 | 10/10 |
| hospital_oxygen | 0/10 | 0/10 | 10/10 |
| anticoagulation | 0/4 | 4/4 | 4/4 |

门诊、抗凝两例的真实原文及三路返回内容见HTML对应Query；每个候选保留精确XML节点位置、父Chunk与重复来源。HTML同时展示“原行在场”和“必要原文上下文在场”，不会把一篇文献命中当作整条证据已交付。

尤其是门诊例：B中8种患者条件/推荐原文已经在场，旧0/8是因为缺少真实“Antiviral or immunomodulatory treatment”栏目标题，不是8条疗法原文全丢了。C补齐标题确实改善了来源包装，但这一保守结构指标的提升不能直接换算成医学推理收益。抗凝例则不同：Flat未完整交付预登记的4条抗凝原行，B和C均保住4条；C在此并未新增目标来源行，只改变了交付的粒度与附带内容。

### ambulatory：固定来源提示的第一行

`eu:d3f506c86e4987f1ad32225e`，原表Row 6：

> C1: Ambulatory cancer patients with COVID-19 (WHO 1–2) | C2: To shorten time to recovery or increase survival | C3: Remdesivir | C4: D | C5: III | C6: 123

| 方法 | 该原行正文完整在场 | 尚缺原文上下文 |
|---|---|---|
| Flat-BGE | 是 | 无已知结构缺项 |
| T2-Chunk | 是 | topic_context |
| T2-Direct | 是 | 无已知结构缺项 |
### anticoagulation：固定来源提示的第一行

`eu:01912daa6404fcb3c5739f35`，原表Row 36：

> C1: Hospitalised cancer patients with mild COVID-19 (WHO 3–4) | C2: To prevent thromboembolic complications | C3: Prophylactic dose of LMWH | C4: A | C5: II_{t} | C6: 158

| 方法 | 该原行正文完整在场 | 尚缺原文上下文 |
|---|---|---|
| Flat-BGE | 否 | 无已知结构缺项 |
| T2-Chunk | 是 | 无已知结构缺项 |
| T2-Direct | 是 | 无已知结构缺项 |

## 4. 临床条件与上下文风险

以下只用原Population/PICO单元格的门诊/住院、吸氧/不吸氧、WHO原编号做有限字面检查。数字不被转换成严重程度或WHO/ECOG体能状态；相反条件可能是必要对照，**差异数不是错误数**。缺少条件或区间重叠保守记unknown。按可见完整原行的等价组计数，表格只覆盖这些有限字段，不代表临床可比性已验证。

| 探针 | 方法 | 字面条件匹配行 | 显式条件不同的行 | 条件不足/unknown |
|---|---|---:|---:|---:|
| ambulatory | Flat-BGE | 8 | 3 | 3 |
| ambulatory | T2-Chunk | 8 | 7 | 0 |
| ambulatory | T2-Direct | 8 | 7 | 0 |
| hospital_no_oxygen | Flat-BGE | 10 | 3 | 0 |
| hospital_no_oxygen | T2-Chunk | 10 | 5 | 0 |
| hospital_no_oxygen | T2-Direct | 10 | 4 | 0 |
| hospital_oxygen | Flat-BGE | 9 | 3 | 0 |
| hospital_oxygen | T2-Chunk | 10 | 4 | 0 |
| hospital_oxygen | T2-Direct | 10 | 4 | 0 |
| anticoagulation | Flat-BGE | 11 | 1 | 0 |
| anticoagulation | T2-Chunk | 8 | 1 | 2 |
| anticoagulation | T2-Direct | 8 | 4 | 2 |

原始表脚注包含抗凝剂在肾衰、血小板减少或出血风险下调整剂量的说明，以及缩写、推荐强度/证据等级说明。本轮C完整保留；A/B覆盖也按这些额外真实脚注重核，不沿用较宽松的旧计数。旧行向量未包含脚注，并不等于原始Chunk没有脚注。

两条重复位置的“Intermediate dose of LMWH (see before)”仍需前文才能解释，明确标记context_incomplete，不自动选择另一剂量行补全。其余单元只有原文结构完整性通过；SoR A/B/C/D、QoE等原编码原样保留，医学解释及所需额外图例由人审，不能声称原文完整就等于医学可独立理解。导航图注不计推荐行。

## 5. Token与去重收益拆分

CSV逐题记录实际Token、原ID映射、整行/上下文缺失、重复Chunk正文Token、条件字面差异及非hint候选数。非hint行可能有用或是对照，不能直接计“不相关”。重复Chunk正文占用按“原文本Token－去掉完全相同正文后的Token”诊断；这不是医学无关Token。

额外以相同顺序、同4K预算让C逐行重复全部上下文，以区分“直接行交付”与“共享上下文去重”的收益。该诊断也没有丢掉表头、条件或脚注：

| Query组 | C逐行重复上下文：平均完整来源行 | C共享上下文：平均完整来源行 |
|---|---:|---:|
| published_PICO | 4.7 | 8.0 |
| authored_condition_probe | 5.8 | 14.2 |

相同行集合重复上下文需要的额外Token也逐题记录，不能把这一部分全部称为BGE检索提升。全部原文位置的可逆别名仍保留，不按字面相似度合并临床条件。

## 6. 人工审核与结论

先审核4个探针，再看预先固定的第1/4/7/10条PICO。每题展示全部临床候选，标注“必要 / 可能有用 / 对照 / 不需要 / 不确定”，确认患者条件、脚注、等级含义和必要上下文；允许多组等价的充分证据。source hint标志只能提示来源，不能预填“必要”。没有完整医学Gold时，程序不会填写Recall。

[逐题三路原文与候选标注](../artifacts/runs/02_research/07_treerag_reproduction/tree04_t2_direct_20261121_03/t2_direct_review_with_delivery.html) · [逐题CSV](../artifacts/runs/02_research/07_treerag_reproduction/tree04_t2_direct_20261121_03/t2_direct_comparison.csv) · [待人审候选](../artifacts/runs/02_research/07_treerag_reproduction/tree04_t2_direct_20261121_03/evidence_gold_candidates.jsonl) · [最终决策](../artifacts/runs/02_research/07_treerag_reproduction/tree04_t2_direct_20261121_03/t2_final_decision.md)

## 7. 最后判断与本轮验收

**INCONCLUSIVE；工程交付方式有明显改进，医学有效性未验证。**C平均完整来源行从T2-Chunk的PICO 2.0、探针2.2，提高到8.0、14.2；但这里同一行排序没变，改进来自直接交付完整原行、补齐真实上下文及去重，不是BGE学会了新的医学检索。

门诊候选的8条推荐正文和患者条件在B已经保住，主要补的是栏目标题；不能把旧0/8解释成全漏关键结论。抗凝B/C都是4/4来源提示，其中“Intermediate dose of LMWH (see before)”需前文，等价去重后1条仍有已知上下文未解决，不能称4条均可独立解释。SoR/QoE原编码的医学含义也尚待人审。

建议冻结Tree主动开发，不追加模型或全库；保留T2和Direct作为可复用工程资产。如果研究者愿意再投入，只审核现有4探针＋4固定PICO，确认必要条件与证据组合，不再先跑更多实验。即使以后人审支持GO，也不会自动接MCR Pipeline。

20项新增测试、全仓927项CPU检查及离线审核页功能检查通过；161份既有产物Hash不变。A/B的32份4K结果与旧结果一致，16题行排序一致；56Chunk/106临床行/4图注、2346原Chunk来源片段均可回溯。2条重复位置的显式前文引用保留context_incomplete，未补猜。正式模型/Embedding/API调用均0。

本轮最终CPU产物约11秒生成，峰值RSS约0.95GiB；不是GPU推理耗时。模型/Tokenizer revision、源码和输入Hash、逐题统计及成本见结果目录acceptance.json及final_acceptance.json。
