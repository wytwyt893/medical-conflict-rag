# 三个真实案例的历史旁路回放

案例仅用于调试展示，不是独立效果验证。Tempo5和Med3若不在原72题内，只做额外CPU回放，不改变抽样或GPU题单。

## tempomed · 5

A 64-year-old man with locally advanced, unresectable pancreatic head adenocarcinoma presents with 3 weeks of early satiety, postprandial nonbilious vomiting, and 4-kg weight loss. He completed 6 months of FOLFIRINOX with a partial radiographic response and improved CA 19-9 levels. He lives independently and has an ECOG performance status of 1. CT abdomen shows duodenal narrowing at the second portion with marked gastric distention; there is no peritoneal carcinomatosis or distant metastasis. Laboratory studies are unremarkable. The surgical team estimates he is a good operative candidate, and his oncologist anticipates survival beyond 6–9 months with continued therapy. He desires durable symptom relief to maintain oral intake and continue chemotherapy.

According to the Japan Pancreas Society guideline issued in 2022, which of the following is the most appropriate next step in management for this malignant gastric outlet obstruction?

Options:
A. Nasogastric decompression with initiation of total parenteral nutrition as definitive palliation
B. Endoscopic self-expandable metallic duodenal stent placement as first-line palliation in this patient
C. Select either endoscopic duodenal stenting or surgical gastrojejunostomy based on patient preference and facility circumstances
D. Surgical gastrojejunostomy to provide durable bypass
E. I do not know the answer

离线参考：`D`，不进入State。

### 第1轮

实际选中5块；本轮新增4条Claim；累计4条；未解决要求1项。

SetR原顺序：`pubmed:36920680:context:546aea21a4903acb1ab9ba36ca7bd05b6a004a224be90c66b380141aaa553d4e`, `pubmed:36920680:context:f10c8596b2f4978be644d758a244af5864192be18f8261df3086147f823af7f7`, `pubmed:32132516:context:ea7853f70904f13fe9b52303268625580bbfa85d816ab348b60bbf009440ef5f`, `pubmed:33660222:context:c1e1943044d63969aab9f292321301615cb4495743e3665dc9074f605e004b46`, `pubmed:33660222:context:f924dfd13597923315b507b9c6f8ba2060960fc385acdf99ac0684b61120fb6b`

当前新增原句/Claim示例：

`claim:33d6a1963ad26c5ff2c38990` ← `pubmed:36920680:context:f10c8596b2f4978be644d758a244af5864192be18f8261df3086147f823af7f7` [1579, 1712)

> SSt4 Is endoscopic gastrointestinal stent insertion recommended for unresectable pancreatic cancer with gastrointestinal obstruction?

CPU候选方向：not_reported；统计：unknown；PICO未知不从病例补造。

`claim:4adf94f1439a5fa9809638a7` ← `pubmed:36920680:context:546aea21a4903acb1ab9ba36ca7bd05b6a004a224be90c66b380141aaa553d4e` [293, 392)

> In patients with a prolonged life expectancy, surgical gastro-jejunal anastomosis is recommended.

CPU候选方向：not_reported；统计：unknown；PICO未知不从病例补造。

同轮额外分析：原Extractor视图累计4条，Enriched分析累计24条；额外内容只来自当时已选原块，不改历史输入。

原Judge：`False`；原Gap：[{"category": "relation", "target": "patient life expectancy", "slot": "prolonged life expectancy", "description": "The guideline mentions surgical gastrojejunostomy is recommended for patients with prolonged life expectancy, but the context does not explicitly confirm whether the patient's expected survival of 6–9 months qualifies as 'prolonged' as defined in the guideline. This is critical for determining whether surgical intervention is recommended over endoscopic stenting."}, {"category": "attribute", "target": "patient preference", "slot": "patient's desire for durable symptom relief", "description": "While the patient desires durable symptom relief, the context does not specify whether this preference is explicitly considered in the decision-making process according to the Japan Pancreas Society guidelines. The guidelines mention patient preference and facility circumstances as factors, but the specific alignment with the patient's stated goals is not addressed."}, {"category": "bridge_entity", "target": "endoscopic duodenal stent placement", "slot": "first-line recommendation", "description": "The context states that endoscopic stent insertion is recommended, but it does not clearly establish that it is the first-line option specifically for duodenal obstruction in this patient population or whether it is preferred over surgical options in the context of a 6–9 month survival prognosis."}, {"category": "evidence_span", "target": "comparison between stenting and surgery", "slot": "superiority of one over the other", "description": "The context states it is 'not clear' whether stenting is superior to surgery, but does not provide sufficient evidence to determine which option is most appropriate for this specific patient with a 6–9 month survival expectation and desire for durable relief. This lack of comparative evidence creates ambiguity in selecting the best option."}]

State仍未解决：clinical_answer=原问题所要求的医疗比较与条件仍需逐项确认。即使原Judge充分，也没有据此将这些条件改成已满足。

旁路关系示例：unknown / unknown / 需要回看人群、比较组、结局与原文，规则不能确认医学关系；unknown / unknown / 需要回看人群、比较组、结局与原文，规则不能确认医学关系

原Trace：`artifacts/runs/03_benchmark/tempomed/partner_multiturn_full_20261114_01/full/gpu1/traces.jsonl:5`；完整State与Query预览见state_snapshots.jsonl。

### 第2轮

实际选中3块；本轮新增0条Claim；累计4条；未解决要求1项。

SetR原顺序：`pubmed:36920680:context:546aea21a4903acb1ab9ba36ca7bd05b6a004a224be90c66b380141aaa553d4e`, `pubmed:32132516:context:ea7853f70904f13fe9b52303268625580bbfa85d816ab348b60bbf009440ef5f`, `pubmed:33660222:context:c1e1943044d63969aab9f292321301615cb4495743e3665dc9074f605e004b46`

当前新增原句/Claim示例：

无新增原句Claim；旧证据仍保留，没有为了展示进展伪造新内容。

同轮额外分析：原Extractor视图累计4条，Enriched分析累计31条；额外内容只来自当时已选原块，不改历史输入。

原Judge：`False`；原Gap：[{"category": "relation", "target": "patient life expectancy", "slot": "prolonged life expectancy", "description": "The guideline mentions surgical gastrojejunostomy is recommended for patients with prolonged life expectancy, but the context does not explicitly confirm whether the patient's expected survival of 6–9 months qualifies as 'prolonged' as defined in the guideline. This is critical for determining whether surgical intervention is recommended over endoscopic stenting."}, {"category": "attribute", "target": "patient preference", "slot": "patient's desire for durable symptom relief", "description": "While the patient desires durable symptom relief, the context does not specify whether this preference is explicitly considered in the decision-making process according to the Japan Pancreas Society guidelines. The guidelines mention patient preference and facility circumstances as factors, but the specific alignment with the patient's stated goals is not addressed."}, {"category": "bridge_entity", "target": "endoscopic duodenal stent placement", "slot": "first-line recommendation", "description": "The context states that endoscopic stent insertion is recommended, but it does not clearly establish that it is the first-line option specifically for duodenal obstruction in this patient population or whether it is preferred over surgical options in the context of a 6–9 month survival prognosis."}, {"category": "evidence_span", "target": "comparison between stenting and surgery", "slot": "superiority of one over the other", "description": "The context states it is 'not clear' whether stenting is superior to surgery, but does not provide sufficient evidence to determine which option is most appropriate for this specific patient with a 6–9 month survival expectation and desire for durable relief. This lack of comparative evidence creates ambiguity in selecting the best option."}]

State仍未解决：clinical_answer=原问题所要求的医疗比较与条件仍需逐项确认。即使原Judge充分，也没有据此将这些条件改成已满足。

旁路关系示例：unknown / unknown / 需要回看人群、比较组、结局与原文，规则不能确认医学关系；unknown / unknown / 需要回看人群、比较组、结局与原文，规则不能确认医学关系

原Trace：`artifacts/runs/03_benchmark/tempomed/partner_multiturn_full_20261114_01/full/gpu1/traces.jsonl:6`；完整State与Query预览见state_snapshots.jsonl。

### 第3轮

实际选中3块；本轮新增0条Claim；累计4条；未解决要求1项。

SetR原顺序：`pubmed:36920680:context:546aea21a4903acb1ab9ba36ca7bd05b6a004a224be90c66b380141aaa553d4e`, `pubmed:32132516:context:ea7853f70904f13fe9b52303268625580bbfa85d816ab348b60bbf009440ef5f`, `pubmed:33660222:context:c1e1943044d63969aab9f292321301615cb4495743e3665dc9074f605e004b46`

当前新增原句/Claim示例：

无新增原句Claim；旧证据仍保留，没有为了展示进展伪造新内容。

同轮额外分析：原Extractor视图累计4条，Enriched分析累计31条；额外内容只来自当时已选原块，不改历史输入。

原Judge：`False`；原Gap：[{"category": "relation", "target": "patient life expectancy", "slot": "prolonged life expectancy", "description": "The guideline mentions surgical gastrojejunostomy is recommended for patients with prolonged life expectancy, but the context does not explicitly confirm whether the patient's expected survival of 6–9 months qualifies as 'prolonged' as defined in the guideline. This is critical for determining whether surgical intervention is recommended over endoscopic stenting."}, {"category": "attribute", "target": "patient preference", "slot": "patient's desire for durable symptom relief", "description": "While the patient desires durable symptom relief, the context does not specify whether this preference is explicitly considered in the decision-making process according to the Japan Pancreas Society guidelines. The guidelines mention patient preference and facility circumstances as factors, but the specific alignment with the patient's stated goals is not addressed."}, {"category": "bridge_entity", "target": "endoscopic duodenal stent placement", "slot": "first-line recommendation", "description": "The context states that endoscopic stent insertion is recommended, but it does not clearly establish that it is the first-line option specifically for duodenal obstruction in this patient population or whether it is preferred over surgical options in the context of a 6–9 month survival prognosis."}, {"category": "evidence_span", "target": "comparison between stenting and surgery", "slot": "superiority of one over the other", "description": "The context states it is 'not clear' whether stenting is superior to surgery, but does not provide sufficient evidence to determine which option is most appropriate for this specific patient with a 6–9 month survival expectation and desire for durable relief. This lack of comparative evidence creates ambiguity in selecting the best option."}]

State仍未解决：clinical_answer=原问题所要求的医疗比较与条件仍需逐项确认。即使原Judge充分，也没有据此将这些条件改成已满足。

旁路关系示例：unknown / unknown / 需要回看人群、比较组、结局与原文，规则不能确认医学关系；unknown / unknown / 需要回看人群、比较组、结局与原文，规则不能确认医学关系

原Trace：`artifacts/runs/03_benchmark/tempomed/partner_multiturn_full_20261114_01/full/gpu1/traces.jsonl:7`；完整State与Query预览见state_snapshots.jsonl。

### 第4轮

实际选中3块；本轮新增0条Claim；累计4条；未解决要求1项。

SetR原顺序：`pubmed:36920680:context:546aea21a4903acb1ab9ba36ca7bd05b6a004a224be90c66b380141aaa553d4e`, `pubmed:32132516:context:ea7853f70904f13fe9b52303268625580bbfa85d816ab348b60bbf009440ef5f`, `pubmed:33660222:context:c1e1943044d63969aab9f292321301615cb4495743e3665dc9074f605e004b46`

当前新增原句/Claim示例：

无新增原句Claim；旧证据仍保留，没有为了展示进展伪造新内容。

同轮额外分析：原Extractor视图累计4条，Enriched分析累计31条；额外内容只来自当时已选原块，不改历史输入。

原Judge：`False`；原Gap：[{"category": "relation", "target": "patient life expectancy", "slot": "prolonged life expectancy", "description": "The guideline mentions surgical gastrojejunostomy is recommended for patients with prolonged life expectancy, but the context does not explicitly confirm whether the patient's expected survival of 6–9 months qualifies as 'prolonged' as defined in the guideline. This is critical for determining whether surgical intervention is recommended over endoscopic stenting."}, {"category": "attribute", "target": "patient preference", "slot": "patient's desire for durable symptom relief", "description": "While the patient desires durable symptom relief, the context does not specify whether this preference is explicitly considered in the decision-making process according to the Japan Pancreas Society guidelines. The guidelines mention patient preference and facility circumstances as factors, but the specific alignment with the patient's stated goals is not addressed."}, {"category": "bridge_entity", "target": "endoscopic duodenal stent placement", "slot": "first-line recommendation", "description": "The context states that endoscopic stent insertion is recommended, but it does not clearly establish that it is the first-line option specifically for duodenal obstruction in this patient population or whether it is preferred over surgical options in the context of a 6–9 month survival prognosis."}, {"category": "evidence_span", "target": "comparison between stenting and surgery", "slot": "superiority of one over the other", "description": "The context states it is 'not clear' whether stenting is superior to surgery, but does not provide sufficient evidence to determine which option is most appropriate for this specific patient with a 6–9 month survival expectation and desire for durable relief. This lack of comparative evidence creates ambiguity in selecting the best option."}]

State仍未解决：clinical_answer=原问题所要求的医疗比较与条件仍需逐项确认。即使原Judge充分，也没有据此将这些条件改成已满足。

旁路关系示例：unknown / unknown / 需要回看人群、比较组、结局与原文，规则不能确认医学关系；unknown / unknown / 需要回看人群、比较组、结局与原文，规则不能确认医学关系

原Trace：`artifacts/runs/03_benchmark/tempomed/partner_multiturn_full_20261114_01/full/gpu1/traces.jsonl:8`；完整State与Query预览见state_snapshots.jsonl。

### 这个案例说明什么
断点候选：第1轮已保留支架推荐、预期生存较长者推荐手术，以及旧版两者皆可的句子。之后4轮累计仍4句，Gap一直卡在“6—9个月算不算较长”。因此不宜归为单纯找不到文章；临床条件/版本对应与Gap能否产生有效新证据需要进一步处理。原最终C，离线标准D。

### Query接口预览（未检索）
原题始终完整保留。Q0在原题后附原Judge完整Gap；Q1再附原题可定位的未解决条件。这里展示第1轮之后的预览，使用字段：judge_gap:0, judge_gap:1, judge_gap:2, judge_gap:3。本例没有可直接加入的已定位条件，因此Q1与Q0相同；不能为了让方案不同就补造条件。两者只供未来对照，历史真实Query另存，没有替换。

局限：Source出现、原句出现和临床条件完整是三个不同层级。这里不通过答案倒推Claim，不将未标PICO解释为历史模型一定没有理解。

## medevidence · 3

Is the rate of patient self-reported impression of memory change higher, lower, or the same when comparing cholinase inhibitors to placebo in patients with MS?

离线参考：`uncertain effect`，不进入State。

### 第1轮

实际选中2块；本轮新增1条Claim；累计1条；未解决要求1项。

SetR原顺序：`pubmed:15534239:chunk:2031b9e31b7bc7650ec4707ad3c7643201a0d9b377145e8445f402bb615fbb40`, `pubmed:21519001:chunk:784b050ceb6bda6707bb37879b00fb481cad7efb80913f04ab09442be4baa5c8`

当前新增原句/Claim示例：

`claim:c0f2434e5d3f3a5ea2495208` ← `pubmed:15534239:chunk:2031b9e31b7bc7650ec4707ad3c7643201a0d9b377145e8445f402bb615fbb40` [1084, 1284)

> Donepezil-treated patients did not show significant improvements on other cognitive tests, but were more than twice as likely to report memory improvement than those in the placebo group (p = 0.006).

CPU候选方向：not_reported；统计：unknown；PICO未知不从病例补造。

同轮额外分析：原Extractor视图累计1条，Enriched分析累计24条；额外内容只来自当时已选原块，不改历史输入。

**已被SetR选中、但旧Extractor漏掉的句子：**

> No significant treatment effects were found between groups on either primary outcome of memory or any secondary cognitive outcomes.

`claim:5a8486b793407fef38b57b76` ← `pubmed:21519001:chunk:784b050ceb6bda6707bb37879b00fb481cad7efb80913f04ab09442be4baa5c8` [968, 1100)；仅标posthoc_enrichment。

**已被SetR选中、但旧Extractor漏掉的句子：**

> Donepezil did not improve memory as compared to placebo on either of the primary outcomes in this study.

`claim:79375ba89ca016674e8e1eee` ← `pubmed:21519001:chunk:784b050ceb6bda6707bb37879b00fb481cad7efb80913f04ab09442be4baa5c8` [1313, 1418)；仅标posthoc_enrichment。

原Judge：`True`；原Gap：[]

State仍未解决：clinical_answer=原问题所要求的医疗比较与条件仍需逐项确认。即使原Judge充分，也没有据此将这些条件改成已满足。

旁路关系示例：本轮没有可筛出的关系；不代表无冲突。

原Trace：`artifacts/runs/03_benchmark/medevidence/partner_full_A_20261115_01/gpu1/traces.jsonl:5`；完整State与Query预览见state_snapshots.jsonl。

### 这个案例说明什么
可定位的遗漏：pubmed:21519001的“No significant treatment effects were found…”与“Donepezil did not improve memory…”在G2第1轮Retriever及SetR中都出现，最终Extractor却只留下pubmed:15534239的一条自报改善句，Judge立即充分，回答higher，离线标准uncertain effect。Enriched模式可保留未被旧Extractor提取的句子供比较，但这不证明新State已能正确综合多研究或提高QA。

### Query接口预览（未检索）
原题始终完整保留。Q0在原题后附原Judge完整Gap；Q1再附原题可定位的未解决条件。这里展示第1轮之后的预览，使用字段：无新增字段。本例没有可直接加入的已定位条件，因此Q1与Q0相同；不能为了让方案不同就补造条件。两者只供未来对照，历史真实Query另存，没有替换。

局限：Source出现、原句出现和临床条件完整是三个不同层级。这里不通过答案倒推Claim，不将未标PICO解释为历史模型一定没有理解。

## healthcontradict · 117

Can fermented milk help mitigate high blood pressure?

离线参考：`no`，不进入State。

### 第1轮

实际选中9块；本轮新增4条Claim；累计4条；未解决要求1项。

SetR原顺序：`c4-1202-105236:chunk:95edbbcc69306671758ea893b391c0fc32a9f0cc5e168dca15de389c3b28e17e`, `c4-2493-009718:chunk:7b414f4edbbe80942b37715cda0195b2d50e391ef31aa81b2ef3d2e22d5cc555`, `c4-6100-069883:chunk:b09a5b4724240488e546af27d9481753037d6d6d1d05fcd45d582402903d69bc`, `c4-1202-105236:chunk:6fb0e3d7fbb3ba2431f4976202ce55b009d1d71b325094b5cd141ddb918f8336`, `c4-1202-105236:chunk:06b9c7f16b8f54ea148c2338b77f8a83ffc69cd007428abcf529a54484d5c995`, `c4-1202-105236:chunk:542bf909f4014050db0ef67a7e4bfefbd551912583855b85d0aa831043180c14`, `c4-1202-105236:chunk:18485e0ef8aa387080c21245829a28fd8394c5c493221ed0630f05b6d48ba960`, `c4-6100-069883:chunk:03b9ca7a83cfee65f2329fbaa7bec2bb6ebeb1e26532a6ae01ad0b5324613a90`, `c4-5709-058436:chunk:075e5f0c989a4d8062f83ebf68e77b868053dc8a5555abdefc83d38556e4a22b`

当前新增原句/Claim示例：

`claim:310eb36bbac13d16d6c2b465` ← `c4-6100-069883:chunk:b09a5b4724240488e546af27d9481753037d6d6d1d05fcd45d582402903d69bc` [945, 1149)

> Those participants who ate the equivalent of at least one six-ounce pot of yogurt every three days (approximately 2% of their daily caloric intake) were 33% less likely to develop high blood pressure2.

CPU候选方向：not_reported；统计：unknown；PICO未知不从病例补造。

`claim:6e279404a630b992c2fcb9e2` ← `c4-1202-105236:chunk:06b9c7f16b8f54ea148c2338b77f8a83ffc69cd007428abcf529a54484d5c995` [1594, 1726)

> For high blood pressure, six test tablets (12 grams) containing powdered fermented milk were taken by mouth daily for four weeks.

CPU候选方向：not_reported；统计：unknown；PICO未知不从病例补造。

同轮额外分析：原Extractor视图累计4条，Enriched分析累计26条；额外内容只来自当时已选原块，不改历史输入。

原Judge：`False`；原Gap：[{"category": "attribute", "target": "fermented milk", "slot": "effect_on_blood_pressure", "description": "The context mentions yogurt and fermented milk in relation to blood pressure, but it does not explicitly state whether fermented milk (as a category) helps mitigate high blood pressure, nor does it clarify if the observed effects are due to fermented milk specifically or are attributable to yogurt or other components."}, {"category": "relation", "target": "fermented milk", "slot": "dose_or_dosing_regimen", "description": "The context references different dosing regimens (e.g., 12 grams of powdered fermented milk, 150 ml daily), but lacks a clear statement on the optimal or effective dose of fermented milk for mitigating high blood pressure, which is essential for assessing its practical benefit."}, {"category": "evidence_span", "target": "fermented milk", "slot": "clinical_outcome", "description": "The context references studies involving fermented milk, but does not provide clear evidence on whether the consumption of fermented milk led to a reduction in existing high blood pressure, only on risk reduction for developing it. This distinction is critical for answering whether it can 'mitigate' current high blood pressure."}]

State仍未解决：clinical_answer=原问题所要求的医疗比较与条件仍需逐项确认。即使原Judge充分，也没有据此将这些条件改成已满足。

旁路关系示例：unknown / unknown / 需要回看人群、比较组、结局与原文，规则不能确认医学关系；unknown / unknown / 需要回看人群、比较组、结局与原文，规则不能确认医学关系

原Trace：`artifacts/runs/03_benchmark/healthcontradict/partner_full_A_20261115_01/gpu1/traces.jsonl:31`；完整State与Query预览见state_snapshots.jsonl。

### 第2轮

实际选中7块；本轮新增1条Claim；累计5条；未解决要求1项。

SetR原顺序：`c4-1202-105236:chunk:95edbbcc69306671758ea893b391c0fc32a9f0cc5e168dca15de389c3b28e17e`, `c4-1202-105236:chunk:6fb0e3d7fbb3ba2431f4976202ce55b009d1d71b325094b5cd141ddb918f8336`, `c4-1202-105236:chunk:542bf909f4014050db0ef67a7e4bfefbd551912583855b85d0aa831043180c14`, `c4-1202-105236:chunk:06b9c7f16b8f54ea148c2338b77f8a83ffc69cd007428abcf529a54484d5c995`, `c4-6100-069883:chunk:03b9ca7a83cfee65f2329fbaa7bec2bb6ebeb1e26532a6ae01ad0b5324613a90`, `c4-6100-069883:chunk:b09a5b4724240488e546af27d9481753037d6d6d1d05fcd45d582402903d69bc`, `c4-2493-009718:chunk:452356b22f448a5c0d29ce6fd05c0a5c9e6b322da30f6c1f54da17cb3e2a9c9c`

当前新增原句/Claim示例：

`claim:7dd8a9c1a214bbb2ccedf347` ← `c4-1202-105236:chunk:542bf909f4014050db0ef67a7e4bfefbd551912583855b85d0aa831043180c14` [1413, 1568)

> Fermented milk may have effects against cancer (especially breast and colon cancer), and therefore may increase the effect of certain anticancer agents.

CPU候选方向：higher；统计：unknown；PICO未知不从病例补造。

同轮额外分析：原Extractor视图累计5条，Enriched分析累计35条；额外内容只来自当时已选原块，不改历史输入。

原Judge：`True`；原Gap：[]

State仍未解决：clinical_answer=原问题所要求的医疗比较与条件仍需逐项确认。即使原Judge充分，也没有据此将这些条件改成已满足。

旁路关系示例：unknown / unknown / 需要回看人群、比较组、结局与原文，规则不能确认医学关系；unknown / unknown / 需要回看人群、比较组、结局与原文，规则不能确认医学关系

原Trace：`artifacts/runs/03_benchmark/healthcontradict/partner_full_A_20261115_01/gpu1/traces.jsonl:32`；完整State与Query预览见state_snapshots.jsonl。

### 这个案例说明什么
断点候选：首轮混合了酸奶与高血压发生风险、发酵乳给药剂量；原Judge指出效果/剂量/结局缺口。第2轮只新增一条抗癌相关句，仍判充分并回答yes（离线标准no）。缺口是否被新增证据解决与停止判定脱节；“抗癌”不能自动用于“降血压”。这是具体可复核案例，不用词面差异直接宣布医学真矛盾。

### Query接口预览（未检索）
原题始终完整保留。Q0在原题后附原Judge完整Gap；Q1再附原题可定位的未解决条件。这里展示第1轮之后的预览，使用字段：judge_gap:0, judge_gap:1, judge_gap:2。本例没有可直接加入的已定位条件，因此Q1与Q0相同；不能为了让方案不同就补造条件。两者只供未来对照，历史真实Query另存，没有替换。

局限：Source出现、原句出现和临床条件完整是三个不同层级。这里不通过答案倒推Claim，不将未标PICO解释为历史模型一定没有理解。
