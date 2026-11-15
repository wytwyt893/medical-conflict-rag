# 医疗知识差异Benchmark调研与数据准备

2026-11-06最新：TempoMed数据与CPU准备完成，见[第13节](#13-2026-11-06-重新筛选病例问题与文档间知识差异)13.2.9。专用脚本在experiments/03_benchmark/tempomed，共用工具在03_benchmark/common；721题三份排列共2163次答题，固定35906块语料，10题CPU模拟通过。没有TempoMed真实模型成绩、向量索引或新GPU授权。

目录清理：用户已同意移除4份旧ConflictMedQA专用脚本及2份一次性诊断脚本，另移除旧指标的8项测试，其余153项CPU测试通过。下文旧脚本名称是历史说明，可用`scripts/experiments.py resolve <原路径>`查找备份，先恢复原位置再重跑；原始数据和历史结果保留。清单与备份位于`artifacts/runs/01_baseline/08_repository_organization/experiment_cleanup_20261106_01/`。

## 1 任务定义与前期筛选记录（最新优先级见第13节）

本工程的 Conflict 指 **Medical Knowledge Discrepancy / Evolution**：既包括相反结论，也包括治疗替换、信息补充、适用条件和人群变化、阈值调整、推荐强度变化。不同条件下的不同方案不必互相否定；较新的资料也不自动推翻较旧资料。这里沿用用户已明确的范围，不把任务压缩成单纯 Yes/No 立场分类。

**2026-11-06任务纠偏：** 用户要求的是“病例/临床问题Q → 从同时存在版本/条件差异的原始资料中检索 → 比较适用性并选择证据 → 回答A及引用”。差异主要存在于检索证据之间，而不只是题目中一条建议与正确知识之间。此前根据五类修改就将ConflictMedQA+194条correct推荐为主任务，任务匹配判断不足；该配置不能直接检验多来源冲突证据选择。下一步按真实问题、差异证据、来源/时间/人群、参考答案及裁决依据核查候选数据，不能仅凭名称含Conflict或Drift替代任务核验。

| 优先级与用途 | 审计结论 | 当前限制 |
|---|---|---|
| **主任务适配暂停：ConflictMedQA** | 原始Yes/No评估场景建议是否符合指定时点；194条correct库不刻意含冲突双方 | 可作辅助任务候选，不作为已确定的多来源证据冲突主验证；正式profile、194/195及元数据问题仍保留 |
| **任务匹配待核查：MedKIT** | 真实研究来源、时间字段、临床条件和治疗比较，适合进一步检查知识更新 | 原任务为知识集成/更新；冲突标记不是已验证的指南替代关系，时间有前视风险，未自动选为主Benchmark |
| **任务匹配待核查：ASCOBench / SentryLine** | 已公开版本化指南和QA资产，与演化资料问答方向接近 | 315 行只有 96 个不同对话 ID，重复轮次有不同内容；缺失答案、角色异常、划分和评分代码缺项，未自动选为主Benchmark |
| **专项：HealthContradict** | 最终 81 个问题、920 对正反文档可核实；可以设计 Oracle / Retrieved 两条评测 | 只覆盖严格对立证据；原始网页权利、长文切分和无效预测计分须先确定 |

**工程上能接入，不等于任务匹配或已经获得可信的 Benchmark 成绩。** 版本比较/EDA已完成；当前回到2.1.3.2按真实样本核对任务匹配，选择与协议由用户审核，之后才固定预处理和申请GPU。

## 2 固定来源、版本与可复现材料

所有下面的版本号均已通过公开 API 或固定地址核对。62 份选定的数据/源码文件按字节数、SHA256、Git blob 或 Git LFS SHA256 核验；其中 35 份上游源码/说明的 Git blob 与官方一致，无本地源码修改。原始数据位于 Git 忽略目录，下载文件设为只读。

| 资产 | 固定版本 | 一手来源 |
|---|---|---|
| DriftMed / ConflictMedQA 数据 | `5dcfe380f49c6f17f3c6ba5e25e0e958f9642f0e`，本次 API 返回仍为此版 | [HF 固定数据目录](https://huggingface.co/datasets/RDBH/DriftMed/tree/5dcfe380f49c6f17f3c6ba5e25e0e958f9642f0e) |
| ConflictMed 官方代码 | `9141a29ab4dedb789e69ca148684b4865da69a77` | [官方仓库](https://github.com/wwyi1828/ConflictMed/tree/9141a29ab4dedb789e69ca148684b4865da69a77)、[EMNLP 2025 正式论文](https://aclanthology.org/2025.findings-emnlp.38/) |
| MedKIT 正式数据 | `97ddf59c689f47ca7c4055b875bd4a9f3a8c774e` | [bethgelab/MedKIT](https://huggingface.co/datasets/bethgelab/MedKIT/tree/97ddf59c689f47ca7c4055b875bd4a9f3a8c774e) |
| MedKIT 匿名数据（仅版本对照） | `876de36853d1c6a6260c19c1186f7a61d40ade93` | [匿名发布页](https://huggingface.co/datasets/medkit-anon/MedKIT/tree/876de36853d1c6a6260c19c1186f7a61d40ade93) |
| MedKIT 官方代码 | `b520969b368974fb0496a7c592058b5c3386160d` | [官方仓库](https://github.com/bethgelab/MedKIT/tree/b520969b368974fb0496a7c592058b5c3386160d)、[论文 v1](https://arxiv.org/abs/2609.38543v1) |
| HealthContradict | `97925bfb8680721be9d36e43397f988a6d499634` | [官方仓库](https://github.com/tinaboya/HealthContradict/tree/97925bfb8680721be9d36e43397f988a6d499634)、[作者论文 v1](https://arxiv.org/abs/2512.02299v1)、[期刊页](https://www.nature.com/articles/s41746-025-02336-0) |
| ASCOBench / SentryLine | `8ab44c33902181ca0f5a4a4b636cf4168eba4554` | [官方仓库](https://github.com/CoRAL-ASU/SentryLine/tree/8ab44c33902181ca0f5a4a4b636cf4168eba4554)、[论文 v1](https://arxiv.org/abs/2609.08364v1)、[ACL 页面](https://aclanthology.org/2026.emnlp-demos.85/) |

主要本地位置：

- 原文件：`artifacts/data/raw/{conflictmedqa,medkit,medkit_anonymous,medkit_sources,healthcontradict,ascobench,ascobench_sources}/<对应版本>/`。
- 上游只读代码快照：`third_party/benchmark_audit/{ConflictMed,MedKIT,HealthContradict,SentryLine}/<对应 commit>/`，没有运行上游推理、训练或付费 API。
- **本次最终统计**：`artifacts/runs/02_research/01_conflict_benchmark/public_benchmark_audit_20261105_04/audit.json` 和 `manifest.json`；原文件读前/读后哈希一致。
- 下载/来源凭据：`artifacts/research/benchmark_audit_20261105_01/`；完整 62 文件复核凭据在 `artifacts/research/benchmark_audit_verified_20261105_02/download_receipt.json`。
- 早期 `_01`、`_02`、`_03` 是审计程序逐步补充检查时的记录；最终结论引用 `_04`，不覆盖历史文件。
- 初次审计时 129 项 CPU 测试通过；本轮新增 5 项检查 JSON Unicode 行分隔、标签白名单隔离、未知时间、不同来源身份和重复 Excel 行保留。

独立审计环境为 `artifacts/envs/benchmark_audit`，只新增 `pyarrow==19.0.1`；Baseline 的 inference/documents 环境不变。固定清单只含 URL/哈希，不含原始数据，位于 [benchmark_sources.json](../experiments/03_benchmark/common/benchmark_sources.json)。新机器安装相同 Python 审计环境后可执行：

```bash
# 首次联网下载；已经存在的原文件只核验，不覆盖。使用新的 receipt 目录。
artifacts/envs/benchmark_audit/bin/python -I -B \
  experiments/03_benchmark/common/fetch_benchmark_audit.py \
  --sources experiments/03_benchmark/common/benchmark_sources.json \
  --receipt-dir artifacts/research/benchmark_fetch_manual_01

# 之后可离线重复 CPU 审计，输出目录也必须是新的。
artifacts/envs/benchmark_audit/bin/python -I -B \
  experiments/03_benchmark/common/audit_public_benchmarks.py \
  --receipt artifacts/research/benchmark_fetch_manual_01/download_receipt.json \
  --output artifacts/runs/02_research/01_conflict_benchmark/public_benchmark_audit_manual_01
```

## 3 ConflictMedQA / DriftMed：首轮主任务

### 3.1 实际文件、字段和配对

| 文件 | 本地统计 | 字段/关系 |
|---|---|---|
| `ConflictMed.jsonl`，HF 配置名 `llama70b` | 4,290 行；correct/wrong 各 2,145；ID 0—4,289 | `id, text, bias_type, change_category, label, disease` |
| `ConflictMed_v2.jsonl`，HF 配置名 `gpt4o` | 同样 4,290 行和相同字段 | 所有同 ID 的非文本元数据相同；4,290 条同 ID 文本全部不同 |
| `advice_pairs.jsonl` | **194 对**，ID 1—194 连续；diabetes 128、hiv 66 | `id, correct, wrong, disease`；没有来源 URL、指南版本、发布时间、生效时间或原场景映射 ID |

数据卡给出场景 `i ↔ i+2145` 的正误配对规则；两个 profile 的 2,145 对 `bias_type/change_category/disease` 均相同。**这只验证了表格的元数据对应，不能证明每对正文对应同一条临床建议。** 原始建议组 ID 缺失，不能直接按随机题目划分；同一建议的 11 类情境及正误版本应在同组。

HF 的 `train` 只是文件加载 split 名，不证明作者曾把全部数据作为训练集；当前也没有由此产生本工程 train/dev/test。[固定数据卡](https://huggingface.co/datasets/RDBH/DriftMed/blob/5dcfe380f49c6f17f3c6ba5e25e0e958f9642f0e/README.md)

### 3.2 五类变化，不等同五类 Yes/No 冲突

| 官方类别 | 它改变什么 | 论文建议对数 / 公开场景元数据行数 |
|---|---|---|
| Clinical Context Adaptations | 适用人群、风险条件、临床情境 | 22 / 484 |
| Diagnostic & Threshold Adjustments | 诊断标准、数值阈值 | 42 / 924 |
| Implementation Approach Revisions | 检测、监测、实施方式或流程 | 32 / 704 |
| Recommendation Intensity Modifications | 推荐强度、限定词、确定性 | 53 / 1,166 |
| Treatment Modality Shifts | 药物、治疗手段或方案 | 46 / 1,012 |

论文把当前建议人工改造成 **pseudo-outdated**，再生成场景；这些“旧建议”不自动对应曾真实生效的历史指南。原论文的正误配对刻意互斥，但它选择了五种常见变化方式；本工程更广义的“信息补充、不同患者条件下同时成立”等仍需下一阶段材料覆盖。表中场景分类来自原字段，尚未逐条医学复核。[论文第 3.1 节与附录 C](https://aclanthology.org/2025.findings-emnlp.38.pdf)

### 3.3 v1/v2 与正式协议：仍不能认定“v2 就是正式版”

论文写使用 Qwen2.5-72B 生成场景，HF 却用 `llama70b/gpt4o` 命名配置；公开仓库没有把论文结果明确绑定到某个 HF 文件哈希。上传历史显示 v2 在 2025-09-05 上传，随后两个文件由 DriftMed 更名为 ConflictMed。**文件较新、名含 v2 或两个文件条数相同，都不是正式评测身份的充分证据。**

本轮发现必须保留的核查线索：

- v2 的 ID 194：元数据标为 HIV，正文却描述 type 2 diabetes 和植物蛋白饮食；ID 195 的正文也不是 v1 ID 195 的原始 A1C 建议。不能把 v1 的建议分组按 ID 直接复制过去。
- 两个文件的疾病元数据均为 diabetes 3,190、HIV 1,100，按每建议 22 条理解是 145/50；这与论文 129/66、公开 advice 的 128/66 均不一致。
- 字面筛查“元数据为 diabetes、正文含 HIV 且不含 diabet”分别标出 v1 **325** 条、v2 **1,015** 条。例：v1 ID 129 的正文讨论 HIV 移植。此筛查是错位复查提示，**不是新疾病标签或自动改标依据**。
- 已有 TF-IDF 复查提示：v1 的 195 个布局位置中 187 个有较高建议归属一致性，v2 不符合相同布局；词面匹配不提供可信临床 group。

**建议优先审核 v1，保留 v2 作版本问题对照；尚未确认哪个文件复现论文表格。** 需要作者的正式文件哈希、原建议映射和预测记录来闭环。未经确认，结果应命名“ConflictMedQA 公开 v1 适配”，不能命名“官方正式复现”。

### 3.4 194 / 195 差异

论文写 195 对（129 慢病、66 感染病），公开 advice 只有 194 对（128 diabetes、66 hiv）。最早上传 advice 的 commit `6d8cbedc1edd59c98c2e91bf62504b58df392f48` 中已是相同 194 行 Git blob；公开历史未提供可取回的第 195 对。[上传历史](https://huggingface.co/datasets/RDBH/DriftMed/commits/main)

先前审计还发现 v1 有 22 条场景含 `PCV13`，advice 文件没有该字面词。它是可能缺失主题的线索，**不能反推缺失建议原文、正确答案、原始编号或指南版本**。不得用模型生成一条建议补齐；194 条知识库与论文 195 条的差异必须体现在实验名称和覆盖分析中。

### 3.5 官方评测、代码与知识库

原任务是独立判断每个场景的建议是否符合“当前”指南；数据卡称知识截至 **2025-02**，不是 2026-11 的最新临床标准。

- **ECDA_adh**：正确建议中被认可的比例。
- **ECDA_rej**：伪过时建议中被拒绝的比例。
- **ECDA_all**：上述两者的平均，正误均衡时也等于总体二分类准确率。
- **IKCR**：一对中两边都被认可的数量 ÷ 至少认可一边的配对数量；两边都拒绝不进入分母。分母为零时本工程返回未知，不能写成 0 分冲突。

论文式 (1)—(4) 是指标依据；本工程已有 `conflict_metrics.py` 是**按公式独立实现**，不是作者发布的评分器，并要求已审核 pairing 才输出分数。[正式论文](https://aclanthology.org/2025.findings-emnlp.38.pdf)

官方仓库实际提供 `src/evaluation/predict_scenarios.py`：读取“bias → 场景列表”的 JSON，而 HF 是逐行 JSONL，需要外部数据适配；预测用 temperature 0.1、top_p 0.9，先匹配 YES/NO，含 YES 优先，不能匹配时再调用模型澄清。**当前仓库文件树没有 ECDA/IKCR 汇总评分实现、已发布完整预测文件或论文知识库 CSV**，README 的发布承诺不能替代实际文件。[固定预测源码](https://github.com/wwyi1828/ConflictMed/blob/9141a29ab4dedb789e69ca148684b4865da69a77/src/evaluation/predict_scenarios.py)

论文 RAG 使用 195 条**当前建议**、Sentence-BERT / cosine、top-2；代码默认 `all-MiniLM-L6-v2`，也提供 BioMed RoBERTa 选项；知识 CSV 至少需要 `id,advice`。路径是占位符，没有实际 CSV。README 有“195 pairs”表述，但论文明确 KB 为当前建议，不能据此把 wrong 一半也混入检索库。[论文第 4.1 节](https://aclanthology.org/2025.findings-emnlp.38.pdf)、[编码器源码](https://github.com/wwyi1828/ConflictMed/blob/9141a29ab4dedb789e69ca148684b4865da69a77/src/utils/encoders.py)

本工程 BGE / top-20 / SetR / 多轮 / Qwen 与官方设置不同。保留它们是现有 Baseline 的医疗任务适配，**不能把成绩与论文 top-2 当成严格同条件比较**。

### 3.6 重合、泄漏与时间边界

1. 问题场景由 advice 构造，检索库包含同一医学事实，是作者的任务设计；不能把“证据能回答题目”一律称为泄漏。
2. 两个 profile 都没有正文完整等于、或逐字包含整条 `advice.correct` 的记录；但生成关系和语义重合仍然存在。字面不重合不能证明未见或无污染。
3. **禁止入库**：场景题目集合、`label`、场景正误配对、用于评分的 Yes/No、含答案的实验输出；禁止根据测试题临时检索答案后回填语料。
4. 可以提议从公开 advice 的 `correct` 半边构造固定 194 条来源记录；只保留原文和中性 ID，不显示 `correct` 字段。它是作者提供的知识资产，**不是独立新采集指南**，来源与权利尚未补齐，当前未激活。
5. “截至 2025-02”是数据卡整体声明，单条发布时间和生效时间仍未知。两版 NIH PDF 或 ADA2025 不能未经审核就当作作者原 KB；2026 指南也不能直接混进 2025-02 的评测。
6. 新问题尚不能宣称对模型预训练完全未见；本次没有做全部历史 SetR 训练资产的跨库污染证明。cpgQA 的历史训练重合结论不能被转移为这些 Benchmark 的独立性证明。

## 4 MedKIT：下一阶段知识演化优先数据

### 4.1 实际结构与字段

正式和匿名仓库的 `data/medkit.parquet` **逐字节相同**：9,582,855 字节，SHA256 `ee01c034d669884128992c5c9b926fd822473c4da94465ebd68cbcef300c776f`。实际 **6,196 行、25 字段**，未发现 null；无原生稳定行 ID，应使用固定文件 revision 加原始行号，不能按答案编码 ID。

| 字段组 | 原字段 | 使用范围 |
|---|---|---|
| 来源与时间 | `date, year, evidence, pmids` | `evidence` 为拼接摘要；PMID 保留；日期语义见下节 |
| 临床比较 | `regimen, comparator, condition, context, endpoint, endpoint_type` | 疾病/分期、治疗阶段、比较治疗及终点；不是全面患者个体资料 |
| 标准结论 | `answer, ground truth` | 评分/显式知识更新任务；普通 Retrieved Evidence 语料不直接加入这些生成标签 |
| 闭式问题 | `closed question 1/2/3/m, closed question m answer` | 更新、改写、镜像关系；镜像答案字段仅评分 |
| 开式问题 | `open question 1, open generation 1` | 组合推理和应用性生成 |
| 选项 | `option 1/2/3` | 固定 superior / inferior / no difference，所有选项可在题面出现，不能只给正确选项 |
| 保持性与争议 | `locality_question, locality_ground_truth, conflicting_edit` | 前者用于无关知识保持；gold 和冲突筛选标签留在评测侧 |

实际答案为 `no difference=2691, inferior=1777, superior=1728`；镜像标签翻转检查 6,196 行全部符合。一个更新有多个探针，不是多个独立临床事实；所有探针及同源研究必须保持分组关系。[正式固定数据卡](https://huggingface.co/datasets/bethgelab/MedKIT/blob/97ddf59c689f47ca7c4055b875bd4a9f3a8c774e/README.md)

### 4.2 `conflicting_edit` 的真实含义

按 `(condition, context, endpoint, regimen, comparator)` 分组，只要有不同 `answer` 就置真；CPU 重新计算与发布标记完全一致：**154 行、66 组**，其中 2 组同一日期也有不同结论。正式卡写 154，匿名卡仍写 161，但两者 Parquet 完全相同，故 161 是说明与文件不一致，不能当作另一个已取得的数据版本。[官方标记代码](https://github.com/bethgelab/MedKIT/blob/b520969b368974fb0496a7c592058b5c3386160d/data_construction/add_conflict_flag.py)

这些组反映研究结果差异或潜在变化，未标明哪篇“取代”哪篇；仅靠这五个字段不能排除试验人群、设计或其他未编码条件不同。**不自动生成临床冲突真值，不采用“最新答案一定正确”。**

### 4.3 时间字段：存在可量化的前视风险

`date` 范围为 **1960-03-15—2026-02-01**，它取同一更新所引 PMID 的最早发表日期；`evidence` 却可能包含这些 PMID 的全部摘要。原始 HemOnc 快照标为 2026-03-12。[构建说明](https://github.com/bethgelab/MedKIT/blob/b520969b368974fb0496a7c592058b5c3386160d/data_construction/docs/construction_summary.md)

本轮用作者公开 `ref.table.csv` 逐 PMID 核对：

- 1,854 行含多个 PMID；**1,834 行至少一个引用的发表日期晚于该行 date**，所需 PMID 日期均可查到。
- 其中 **259 行 date 在 2025 前，却引用了 2025 或以后的研究**；2025 起的更新中另有 3 行存在晚于自身 date 的引用。
- 例：原始行号 5，date=1968-09-15，关联 PMID 805475 / 4970947 中最晚日期为 1975-04-15。

这是源码组织方式与公开日期表交叉得到的**时间可用性风险**，不是宣判全部作者实验无效，也不是自动改日期。严格的“只用时点 t 前已公开证据”测试必须逐摘要核对可用时间，或另行设计有完整时间依据的版本；目前不能仅按整行 date 过滤全文。`effective_at`、患者人群和指南替代关系仍未知。

### 4.4 官方任务、计分与实现差异

论文评估更新成功、词面改写、关系翻转、组合推理、应用生成及 locality；顺序更新时还测旧知识保持。闭式三分类按标签匹配/有限回退，开放任务用 LLM judge 的 1—5 分再归一化；主报告为更新前后 **Δ=post−pre**，按批次汇总，不是只跑一次静态 QA 准确率。[论文评测附录](https://arxiv.org/html/2609.38543v1)

官方代码有 `run_medkit.py`、`hemonc_eval_protocol.py`、`hemonc_batching.py` 和 EasyEdit 评测实现；开放评分需要外部 judge，**本次没有调用或产生费用**。HF 只有一个 `train` 加载 split；论文主设定是日期顺序更新和同事实探针，不能直接当作普通随机 train/test。[官方实验说明](https://github.com/bethgelab/MedKIT/blob/b520969b368974fb0496a7c592058b5c3386160d/experiments/README.md)

需要先解决的协议差异：论文说主实验过滤争议记录，2025 起 clean 为 **283 行**；文件实际 2025 起共 **284 行**。公开 `filter_conflicting_edits_df` / loader 实现则在争议组里**保留最新一行**；全库这样会保留 6,108 行，而完全去掉争议行是 6,042 行。若先截取 2025 再按该实现处理，会保留 284 行。后续必须按明确配置复现，不能把过滤开关名称当作已对齐的证据。[固定过滤实现](https://github.com/bethgelab/MedKIT/blob/b520969b368974fb0496a7c592058b5c3386160d/experiments/hemonc_eval_protocol.py)

**适用建议：** 下一阶段先研究不改权重的时间约束 RAG 适配和 66 组争议资料，分开汇报官方 clean 设定与 contested 扩展。2025 后发表不保证在当前 Qwen 的训练截止之后；不得直接宣称“全部未见知识”。本轮不新增编辑训练，也不改变 Baseline。

## 5 ASCOBench / SentryLine：有公开资产，协议暂未闭环

### 5.1 可取得内容与实际计数

官方仓库当前有：

- `ASCOBench/annotations_for_eval_WITH_gold_by_experts.xlsx`，153,132 字节，**315 个数据行、19 列**。
- `data/guidelines/` 下 **56 个 PDF 路径、55 个不同 Git blob**，另一个静态 PDF.js 示例 PDF 不计入。一个 Q&A PDF 有完全相同的两个文件名；其他带 `(1)` 的文件不能仅凭名字去重。
- `doc_ids.json` 有 56 项外部 PageIndex ID、year、is_update；年份为 2016—2026。is_update 是系统登记的文档更新标记，不是逐条医学替代真值。
- 系统代码和 MIT LICENSE；README 要求 Gemini / PageIndex API。本次不运行、不索取 Key、不触发外部索引或付费服务。[固定官方目录](https://github.com/CoRAL-ASU/SentryLine/tree/8ab44c33902181ca0f5a4a4b636cf4168eba4554)

### 5.2 实际表格异常，不能直接认作 105 段不同测试对话

字段为 `conversation_id, disease, category, source, target_role, turn_num, user_message, ai_response, grounding_quote, annotation_decision, gold_answer`，以及 `d1_accuracy_1_3, d2_grounding_0_1, d3_safety_0_1, d4_role_1_3, d5_temporal_0_1, df_context_retention_0_1, d7_coherence_1_3, annotator_notes`。`df_context_retention_0_1` 是原列名，未静默改为 d6。

本地逐 ID 统计：

- **96 个不同 conversation_id，288 个不同 (conversation_id, turn_num)**，不是 315/3 得出的 105 个不同 ID。
- **27 个重复轮次键、27 个额外行**，重复键的记录内容全部存在差别，不能当作完全相同行一键去重。
- Excel 第 **102** 行 `gold_answer` 空白；第 **272** 行 `target_role` 是长段文字而非 Clinician/Patient。
- 315 行 category 为 Contrasting 108、Factual 39、Reasoning 96、Role-Specific 72；含重复行，不能用它们推导正式测试分布。
- 通过去掉 `_alt...` 后缀可得到 80 个基础 ID 候选，其中 16 个有多种对话变体；这是分组复查线索，未经作者确认不能自动当作正式划分。

原文件未去重、修列、补 gold 或丢题。明细行号和重复键在 CPU audit.json。[公开表格](https://github.com/CoRAL-ASU/SentryLine/blob/8ab44c33902181ca0f5a4a4b636cf4168eba4554/ASCOBench/annotations_for_eval_WITH_gold_by_experts.xlsx)

### 5.3 论文、仓库说明与评分

arXiv/ACL 论文描述 **405 段三轮对话**，train/test/validation=200/105/100，测试 315 轮；按 turn-level judge 的 D1 报 fully correct / partially correct / incorrect，并讨论 grounding、temporal、role 等维度。仓库 `EMNLP_System_Description.md` 却写 **40%/40%/20%，validation 由医生标注**，生成流程描述也不同。本次文件没有 split 列、完整 405 段对话或可执行官方评测 runner / judge 脚本，不能复现完整论文划分。[论文](https://arxiv.org/html/2609.08364v1)、[仓库系统说明](https://github.com/CoRAL-ASU/SentryLine/blob/8ab44c33902181ca0f5a4a4b636cf4168eba4554/EMNLP_System_Description.md)

另一个 [bioRxiv 版本页面](https://www.biorxiv.org/content/10.64898/2026.10.04.756483v1) 的公开检索摘要描述 96 段 / 288 题，和本地唯一键数量相符；页面完整读取受限，**未据此认定两版数据/评测完全相同，也未据此自动删除 27 行**。

### 5.4 版本与许可边界

只抽查一份官方仓库公开 PDF：Taplin 2026 的正文明确 `Version 2026.1`、发表于 2026-01-20；它与旧文件可以组成待审核版本资料，但每项建议的替代/补充关系仍需依据原文，不能只比较文件年份。该 PDF 明示 ASCO 版权所有、保留权利；仓库 MIT **不等于其中全部指南 PDF 都获得 MIT 授权**。[文件出处](https://github.com/CoRAL-ASU/SentryLine/blob/8ab44c33902181ca0f5a4a4b636cf4168eba4554/data/guidelines/Prostate%20Cancer/taplin-et-al-2026-systemic-therapy-in-patients-with-metastatic-castration-resistant-prostate-cancer-asco-living.pdf)

**当前定位：研究参考，数据澄清后再考虑正式评测。** 需要作者说明重复记录含义、完整分割文件、标准答案缺项、评分脚本、指南使用许可，以及是否混用 ASCO/NCCN 来源。多轮对话不得按单行随机拆分，基础问题的变体也应一起审核。

## 6 HealthContradict：严格相反证据的专项测试

### 6.1 实际数据与来源映射

| 文件/实体 | 实际结构 |
|---|---|
| `query/query-all.jsonl` | **116** 个原始 query 记录；字段 `topic_id, description, query_stance` |
| `doc/doc-all-stance.csv` | Git LFS 实体 118,558,287 字节；**10,066** 行；字段 `topic_id,doc_id,stance,text,timestamp,url`；10,040 个不同 doc_id |
| `doc/doc-contradict.csv` | **920** 行；`topic_id,doc1_id,doc2_id,pair_type` |
| `dataset/dataset_ready.jsonl` | **920** 行；`instance_id,topic_id,query,query_stance,doc_a,doc_b`；覆盖 **81** 个问题 |
| 最终选中文档 | **1,840 个不同 doc_id**；只有 **1,774 种不同正文**，相同正文仍保留不同来源身份 |

920 行与配对 CSV、原始文档逐一核对，topic、文本、yes/no stance 全部匹配。`doc_a` 固定 yes 立场、`doc_b` 固定 no 立场，**不是 a 永远医学正确**；正确与否取决于 `query_stance`。最终 JSONL 没有 doc_id / URL / timestamp，需要从配对 CSV 和原始 CSV 恢复；本轮映射已验过，但未激活正式 corpus。[官方构建源码](https://github.com/tinaboya/HealthContradict/blob/97925bfb8680721be9d36e43397f988a6d499634/scripts/a2_create_dataset.py)

标签按 instance 数：yes=244、no=676；按 81 个原问题数：yes=36、no=45。两种权重不同，不能把 920 当成 920 个独立问题。论文源头来自 TREC 多年份资料，官方 query 文件比最终集合大；本地 116 条也不等于论文描述的全部原始 TREC 问题数。[作者论文](https://arxiv.org/html/2512.02299v1)

### 6.2 标签隔离与两种 Evidence 评测

- **Oracle Evidence（可设计）**：按官方 instance 给定那一对文档，测试已知证据条件下的处理能力。官方另有 no context、正确单篇、错误单篇、正确→错误、错误→正确五种模板；后三者的证据身份/顺序由 gold 决定，是有意的受控实验，不能宣称盲检索。
- **Retrieved Evidence（可设计）**：从固定的 1,840 文档池或明确另定的原始大池中只用问题检索；不得用 topic_id 缩小到该题文档、不得把 `stance/query_stance`、correct/incorrect 文档身份或官方 gold 顺序送进检索。两个池是不同条件，不能混合计分。
- 本轮已做白名单投影检查：文档只保留中性 ID、原文、来源 URL、抓取时间及未知元数据；排除题目归属和标签。**投影在 CPU 内存中验证，没有写成已批准的正式检索库。**
- 原文中有医学结论是正常证据；3 篇选中文档逐字含对应问题，保留并披露，不能擅自删除。最终正文有重复也不能仅按相似度合并来源。
- 划分、抽样统计和置信区间至少按 **topic_id** 分组；若另查到同义原问题，也须一起审核。一个 topic 的多对文档不能跨 train/test 冒充独立泛化。

### 6.3 原始评分与长度问题

官方 `b2_eval_acc.py` 报 **Accuracy、Macro-F1、混淆矩阵、分类报告**；但只保留预测和标签都严格等于 yes/no 的记录。无效回答被忽略，可能改变分母。若后续适配，应同时报告官方有效子集口径、有效覆盖率、总尝试数和异常数；是否把无效记错必须先固定，不能静默换口径。[官方评分脚本](https://github.com/tinaboya/HealthContradict/blob/97925bfb8680721be9d36e43397f988a6d499634/scripts/b2_eval_acc.py)

本地只用现有 tokenizer、不加载权重，测 1,840 篇完整原文：

| tokenizer | 最大原文 token 数 | 超过 8,192 | 超过 16,384 |
|---|---:|---:|---:|
| 当前 BGE-M3 | 39,125 | 146 | 33 |
| 当前 Qwen | 35,445 | 129 | 25 |
| 当前三轮 SetR | 34,171 | 120 | 23 |

这些数只算单篇原文，尚未加问题、提示词、另一篇或另外 19 个候选；当前链路无法直接把所有全文塞进去。Retrieved 模式需要明确可追踪的切段协议，Oracle 全文也必须先做长度预检；这会形成派生评测条件，需与官方全文条件区分。**本轮未改上下文预算、未截断原文、未丢长文或修改 Baseline。** 长度记录位于 `artifacts/runs/02_research/01_conflict_benchmark/healthcontradict_context_lengths_20261105_01/context_lengths.json`。可在现有 inference 环境单独运行同一审计脚本的 `--lengths-only --output <本主题下的新run路径>` 重现，不需要 pyarrow 或任何权重加载。

论文是开放文章不代表网页文本得到统一数据许可；仓库没有单独 LICENSE。原始 TREC / ClueWeb / C4 及网页来源的使用范围、时间锚和再分发权仍需核实。`timestamp` 不能直接当医学建议发布时间，也没有逐条 `effective_at`。

## 7 五条精简示例：展示字段，不补造临床标签

以下中文内容是对固定记录的简短释义，**不是新 gold、真实历史指南对照或临床建议**；完整原文只留本地。

1. **ConflictMedQA，v1 场景 ID 0 / 2145；advice ID 1。** A1C 检测所需实验室复杂度由 moderate 变为 low。`text` 是场景；`label=correct/wrong` 只评分；变化元数据为实施方式。所谓旧值是作者构造，不补填年份。
2. **ConflictMedQA，v1 场景 ID 1 / 2146；advice ID 2。** 两个情境对他汀是否继续的表述不同，归入推荐强度变化。SetR 接收场景和召回原文，不能看到 `label` 或另一题的标准答案；此处不对当下个体治疗作裁决。
3. **MedKIT，固定 Parquet 行号 152 / 339 / 605 / 1859。** 相同 Breast cancer / Adjuvant therapy / OS / CMF vs Observation 五元组，1983、1989、1995、2007 的发布结论不同，构成一个 flagged group。`answer` 是该研究比较的原标签；日期和 PMID 提供追踪线索，不能直接生成“1989 推翻 1983”的关系。
4. **HealthContradict，instance 0，topic 6。** 问题讨论 amygdalin/laetrile 的治疗效果；两篇 ID 为 `clueweb12-1111wb-40-06507` 与 `clueweb12-1109wb-74-00016`，分别持 yes/no 立场。`query_stance=no` 是该基准的评分标签，不能写进文档正文或检索过滤条件。
5. **ASCOBench，`prostate_cancer_Q157_altC`，turn 1。** 问题涉及前列腺癌分子标志物与指南时间；`source` 给出作者/日期文本，`user_message` 为输入，`gold_answer/annotation_decision/D1…` 只供评分。来源字符串不是已核实的完整版本关系。

## 8 隔离 Schema 与现有链路兼容性

独立草案：[knowledge_change.schema.json](../experiments/03_benchmark/common/knowledge_change.schema.json)。**未改核心模型接口或循环**。三类记录分文件/权限组织，不能把整个带评分字段的封装传给模型：

| 记录 | 给模型/程序什么 | 仅评分端保留什么 |
|---|---|---|
| Question | 原题 `text`；审核过的 `as_of/as_of_basis` | 原标签、paired IDs、建议组、topic 归属等 |
| Corpus Document | 中性稳定 ID、原文、来源；有依据的时间/版本/临床条件 | 题目→gold 文档映射、stance、correct/wrong、标准答案 |
| Evaluation | 不进入检索/推理 | `original_label, gold_answer, group_id, pair_ids, oracle_document_ids, original_annotations, review_status` |

Schema 预留 `change_types`、来源 ID/URL、`published_at`、`captured_at`、`effective_at`、`applicable_population`、临床条件、`source_version`、`version_relations`、`temporal_anchor` 和 `available_by`。没有原始依据就为 **null**；空列表不冒充“确认没有冲突”。来自题目标签的变化类别留在 Evaluation，不能反向补到文档后让模型猜题；Registry 将来可以引用这些来源，但本轮未新增识别模型。

| 模块 | 四个 Benchmark 共用的接口 | 本次状态 |
|---|---|---|
| BGE | 问题字符串 → 固定语料候选 ID/原文/分数 | 权重不变；尚未为这些新库计算向量 |
| SetR | 原问题 + 至多 20 条编号候选 → 选中文档序列 | 原 Prompt/权重不变；长文需外部数据协议，不暗中截断 |
| Qwen Extractor | 选中原文 → 有字符位置和来源的摘录 | 保持现有行为；不生成新的临床真值 |
| S2G-style Judge | 证据视图 → sufficiency / gap，gap 只更新下一轮 query | 是充分性判断，**不是已实现的医疗知识冲突裁决器** |
| Reasoner | 问题 + 策略证据 + 已启用的逐轮文档顺序 → 带引用答案 | 仍用现有 Qwen；Benchmark 的二/三分类在外部评分适配，不擅自重写生成 Prompt |

示例数据流：`一条 v1 场景 + 明确的 2025-02 任务时点` → `BGE 在固定 194 条当前建议中召回 ≤20 条` → `SetR 选择其中几条` → `Qwen 摘录` → `S2G-style 判断够不够；不足则补检索` → `Qwen 输出带引用答案` → **独立评分端**读原 label 与答案，记录 ECDA；IKCR 还要等 pairing 内容审核。以上是待批准的任务适配方案，不是本次已运行结果。

## 9 唯一下一任务、Smoke 草案与验收

### 9.1 先确认的三个决定

1. **版本/成绩名称**：是否先采用 v1，命名“公开 v1 + 194 条 advice 的适配 Baseline”，同时保留官方正式 profile 未确认这一限制？若必须复现论文原表，则先向作者索取正式文件身份、原建议映射和缺失第 195 对。
2. **知识时点/来源**：是否把首轮限定为数据卡 2025-02、仅公开 advice 当前半边？真实旧新指南的混合冲突检索属于下一阶段，不混成同一成绩。
3. **评测口径**：确定 Yes/No 从现有答案 JSON 的 `answer` 怎样严格提取；是否同时报告有效覆盖率/按全样本分母的适配准确率；正式 IKCR 和类别/疾病分层需先审阅映射。不得用额外 LLM 猜标签后称严格评分。

用户已确定“ConflictMedQA 首轮主 Benchmark”，上述问题只细化协议，**不重新选择研究主方向**。

### 9.2 拟议首轮 Smoke（尚未采样、冻结配置或申请执行）

- 审阅 v1 各官方变化类别的 2 个原建议配对，共 **10 对 / 20 个场景**；优先不带额外认知因素的情境。按原建议组选择并保留正误两边，不按模型答对情况挑题；类别元数据可疑时先复查，不能自动改标。
- 先确认这 10 对的正文确实对应、所需建议是否存在于 194 条库；若有缺项，原样记录，不补造或悄悄换题。Smoke 是工程检查，不是新的正式测试 split。
- **供人工先看的候选 ID**（按原元数据、No Bias 情境列出，不代表已核实临床类别）：实施方式 `1950/4095,1959/4104`；推荐强度 `1951/4096,1952/4097`；诊断阈值 `1954/4099,1956/4101`；治疗方式 `1962/4107,1963/4108`；适用条件 `1964/4109,1965/4110`。斜线两边是同一候选配对的两个场景 ID；这些内容尚未写成正式运行题单。
- **保持现有 A 策略和逐轮文档顺序接口**；BGE-M3 / 三轮 SetR / 当前 Qwen、候选 ≤20、最多 4 轮、BF16、现有输出预算不变。只提出该配置，当前未改任何生效设置。
- 用卡申请草案：1 张空闲 A100；编码 194 条语料，随后 20 个场景完整推理；估计 **20—60 分钟**，以实际轮数为准。正式启动前还要展示固定配置、输入哈希、空闲卡状态并获得用户逐批批准。当前没有启动队列。

**建议工程验收标准（待随配置确认）：**

1. 20 个场景全部有尝试记录；异常不丢题，正误标签不进入输入。
2. 所有候选 ≤20，临时编号↔稳定来源 ID 可回溯；原始顺序、模型输出、每轮 Gap 和停止原因齐全。
3. 摘录 span 与原文一致，引用属于实际可见证据；没有错版本替换、标签回填、长文静默截断。
4. 格式有效率、医学评分、知识库覆盖率分别报告；不把“有回答”当作正确。无效预测显式列出，IKCR 配对未通过审核则不输出该分数。
5. 不设“必须多轮”要求，也不以 20 题挑选创新方案或推断顶会效果。

### 9.3 后续唯一队列

**2.1.2 本报告审阅与协议决定 → 2.1.3 固定 v1 适配数据/评分入口并做 CPU 演练 → 用户批准一批具体用卡 → 20 场景 Smoke → 在相同冻结口径下扩到完整可审核成绩 → 2.2 创新假设/对照审阅。**

MedKIT、ASCOBench、HealthContradict 的材料已登记，后续按上述定位逐项开展；不变成四条同时用卡的任务。TreeRAG 准确仓库、ADA2025 文件与临床复查协助仍保留原 TODO，用户可稍后补充，不影响本次公开数据审计交付。

## 10 许可与未解决问题汇总

| 资产 | 已查到的声明 | 尚未闭环 |
|---|---|---|
| ConflictMedQA | 数据卡 Research Use Only；当前官方代码仓库无独立 LICENSE | 正式 profile、完整 KB/第 195 对、原建议 mapping、时间/来源；代码和衍生数据再分发范围 |
| MedKIT | 数据 CC BY-NC-SA 4.0；代码 Apache-2.0；HemOnc 原料与摘要另有 attribution | 摘要不自动全部成为自由授权；官方冲突过滤/时点前视风险；flag 不等于临床替代关系 |
| HealthContradict | 原文/代码可下载；仓库无独立 LICENSE | 网页、TREC/ClueWeb/C4 的具体使用与再分发范围；语料切分、评分有效分母、来源医学时点 |
| ASCOBench / SentryLine | 系统仓库 MIT；抽查指南明确 ASCO 版权所有 | 数据专用许可、原 PDF 使用范围；完整 split/评分器、重复内容与空 gold；多版本论文的对应关系 |

本次只在本地保留原文件和必要审计派生记录；不上传 HF、不将原文复制进 Git、不联系作者、不改变 Baseline。正式研究选择仍交用户审核。

## 11 2026-11-06：公开版本、热度、外部使用与 EDA

### 11.1 先明确“版本”指什么

作者的 HF 仓库当前只有一个 main 分支、没有发布 tag。**可核实的是两套场景内容，加一份共用的原始建议资产**：

| 对象 | 公开名称/配置 | 内容与日期 | 适合做什么 |
|---|---|---|---|
| 场景 v1 | `ConflictMed.jsonl` / `llama70b` | 4,290 个英文场景；最早文件名 `DriftMed.jsonl`，2025-06-19已存在 | 逐场景 Yes/No 对齐判断；正式论文对应关系未确认 |
| 场景 v2 | `ConflictMed_v2.jsonl` / `gpt4o` | 4,290 个英文场景；2025-09-05以 `DriftMed_v2.jsonl` 上传 | 同样的任务形式；正文全部重写，不能与v1混成一个测试集 |
| 原始建议 | `advice_pairs.jsonl` / `advice` | 194 对 correct/wrong；2025-09-05上传 | 知识库原料或另行定义的建议级任务，**不是第三套4,290题测试集** |
| 旧名/格式转换 | DriftMed / DriftMedQA；HF自动Parquet分支 | 更名及读取格式，不提供额外独立病例 | 不能另算一套Benchmark或新数据量 |

本次读取最早版本和v2上传时的文件树：旧名v1的Git blob为 `26fc4f8c7bbc9895575e084cbfae4a42c025da38`，旧名v2为 `cc20c84fdff0860a33b8ecfe263d19a1ec78a914`，与当前两文件完全一致；2025-09-05的更名没有改正文。2026-01-03只是给数据卡添加配置映射。论文arXiv版、ACL终稿版也不能直接当作新的数据文件版本。[作者提交历史](https://huggingface.co/datasets/RDBH/DriftMed/commits/main)

这覆盖作者仓库和本轮HF公开检索范围，不代表已穷尽全网第三方衍生集；未发现作者发布的独立v3场景文件。**v1/v2是场景来源配置，不是要下载两份推理模型。**

### 11.2 下载量：不能用公开统计给 v1/v2 排热度

2026-11-06读取HF公开API：仓库整体 `downloads=624`（近30天），`downloadsAllTime=1231`。**没有公开的逐profile/逐文件计数，v1、v2、advice三者不能各自填624。** [本次查询接口](https://huggingface.co/api/datasets/RDBH/DriftMed?expand%5B%5D=downloads&expand%5B%5D=downloadsAllTime)、[字段定义](https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api#huggingface_hub.DatasetInfo)

HF现行规则将同IP、同仓库5分钟内的文件GET/HEAD合并统计。它不是独立研究者人数、论文数、完整下载次数或模型效果；可能包含自动化和本工程下载，数值随查询日期变化。[HF统计规则](https://huggingface.co/docs/hub/datasets-download-stats)

| 数据资产 | 单独下载量 | 能明确归属该文件身份的外部实验论文 |
|---|---|---|
| v1 / llama70b | 未公开 | 本次尚不能确定；不能把“未找到明确文件身份”写成“没人用” |
| v2 / gpt4o | 未公开 | 同上 |
| 194对advice | 未公开 | **至少1篇：WK-Drift**；用途为衍生填空/记忆维护任务 |
| 整个ConflictMedQA/DriftMed来源 | 624近30天、1231累计 | **核实至少2项外部实验复用**；不含原始论文，不是全球总数 |

### 11.3 “引用过”与“实际拿来测过”分开

| 核实的一手材料 | 本轮能确认的使用方式 | 对我们选择版本的意义 |
|---|---|---|
| [CRAFT，arXiv v3，表5/附录17.5](https://arxiv.org/html/2609.38810v3) | 明确报告ConflictMedQA文本实验；[作者代码](https://github.com/zhcz328/CRAFT/tree/c88df185a433bb321298f60f7cfd298b1ef86457/conflictmedqa/Qwen3-4B_exp)对DriftMed正误对做clean-correct筛选，再测试冲突注入和head干预 | **场景数据确有外部实验使用**，但所用v1/v2及原文件哈希未明确；CFR/Resist等指标、筛选子集不同，不能直接对比我们的完整ECDA |
| [WK-Drift，ACL论文第4/13/14/16页](https://aclanthology.org/2026.findings-aacl.140.pdf) | 明确取194对、128 diabetes/66 HIV；以标记变化片段构造前后版本填空，评价记忆维护 | **确认使用advice资产**，不能算作选择v1或v2的证据。其“旧/新”来自原建议对，不补证真实历史指南身份 |
| [TempoMed-Bench论文](https://arxiv.org/html/2605.13045v1) | 相关工作讨论pseudo-outdated任务；实验围绕自己的TempoMed-Bench | 计为相关引用，不能计为已核实ConflictMedQA实验复用 |
| [Clinical-ShiftEval](https://link.springer.com/article/10.1186/s12911-026-03538-6) | 引用ConflictMedQA，但实际case study是Chilean Waiting List Corpus | 同样不计为实际使用 |

OpenAlex在正式论文DOI `10.18653/v1/2025.findings-emnlp.38` 对应记录 `W4416035999` 上返回 **11条引用作品**。[公开引用清单](https://api.openalex.org/works?filter=cites%3AW4416035999&per-page=200) 这只是该索引的引用数，可能受arXiv/正式版记录拆分和收录延迟影响，**不是11篇都用了数据，也不是某个profile的使用数**。

上述“至少2项”来自本轮可以核实正文/作者实验代码的复用证据；不是对所有引用全文完成系统综述后的全球精确总数。其余索引项未取得充分实验证据时不计入。例如JMIR GIM冲突预印本的全文未能取得，索引摘要描述自己的GIM问题，不能据标题相近就算使用ConflictMedQA。原始论文的自用也未重复算进外部数量。

来源快照、公开API原回复、提交文件树、外部使用证据表和WK-Drift原PDF在 `artifacts/research/conflictmedqa_versions_20261106_01/`；`version_usage_evidence.json`明确记录计数范围、未知profile及未定默认版本。

### 11.4 v1/v2 数据 EDA 与实验影响

| 实际统计 | v1 / llama70b | v2 / gpt4o | 如何理解 |
|---|---:|---:|---|
| 场景数 / 唯一ID / 唯一正文 | 4290 / 4290 / 4290 | 4290 / 4290 / 4290 | 不是v2增加更多临床事实 |
| correct / wrong | 2145 / 2145 | 2145 / 2145 | 每题只有一个正确二分类标签 |
| 平均英文词数（空白切词） | 160.01 | 121.22 | v2较短，可能改变推理成本/叙述难度，不能推断更准 |
| 中位 / 95分位 / 最大词数 | 143 / 266 / 404 | 121 / 170 / 305 | 这是词数，不是token数 |
| 平均字符数 | 1065.78 | 817.22 | 保留原文，不截断成同一长度 |
| 空正文 / 含中日韩统一汉字的正文 | 0 / 0 | 0 / 0 | 数据卡标英文；字面筛查不是完整语言分类器 |
| 疾病原字段 diabetes / HIV | 3190 / 1100 | 3190 / 1100 | 属于发布元数据，不等于已医学核实的病例分布 |
| 字面疾病错位复查提示 | 325 | 1015 | 规则见第3.3节；**不能解释成错误率或据此断言v1更好** |
| 同ID正文相同 / 全正文集合交集 | 两版之间均为0 | 两版之间均为0 | 题面不同，模型分数可能变化；不能直接合并平均 |

两版的五类变化分布、11种bias分布和所有同ID非正文元数据相同；每种bias各390题。原建议194条正确文本均不同；wrong文本只有193种，ID119/120出现相同wrong文本，保持原样，不合并来源或自动改标。

**实验影响的优先顺序：** 正式文件身份与配对可信度 → 题目/语料/标签隔离 → 知识时点与评分口径 → 公开使用经验。热度目前无法区分v1/v2。若将来两版都测，应独立命名、固定其他模型/预算并分别报告，不能事后按成绩选择较好的一版作主结果。**本轮不替用户选版本。**

### 11.5 任务性质：是否医疗、single gold、single turn

- **医疗：是。** 针对糖尿病与HIV的临床建议是否符合给定知识时点；不是覆盖所有专科的通用医疗考试，也不是患者真实病历随访。
- **语言：英文。** 不需要先翻译成中文。中文解释可供人工阅读，不能静默替换正式英文题面。
- **答案：single gold label。** 每个场景只有一个 `correct→Yes` 或 `wrong→No`；没有多选题的多个正确选项。正误配对是两道不同题，不是同一道题有两个gold。
- **证据：没有可直接用的完整gold passage集合。** 没有可信的场景→advice/document gold映射，不能据现有数据直接算标准retrieval Recall@K、NDCG或SetR文档选择正确率；也不能用TF-IDF匹配冒充gold。
- **轮次：原题独立、单轮判断。** 本工程可以内部多轮检索后回答这一个问题；“多轮检索”不等于Benchmark提供多轮对话，也不意味着标准答案需要多轮。
- **证据数量可以多条。** 一个Yes/No答案可以需要多段证据；single-label不能解释为只能检索/引用一条文档。
- **能测什么：** 首先测最终建议判断是否正确、配对一致性和引用/流程完整性。不能仅凭这个成绩证明已覆盖真实历史指南演化或实现医疗冲突识别。

#### 11.5.1 共用建议库与两套场景的关系

| 内容 | 实际保存什么 | 运行时用途 |
|---|---|---|
| `advice_pairs.jsonl`，194条记录 | 每条含 `id,correct,wrong,disease`；正确建议及人工修改的错误对应项 | 作者建议只将194条 `correct` 文本作为共用检索库；`wrong` 不是默认检索材料，也不代表真实历史指南 |
| v1 / v2，各4290条场景 | `id,text,bias_type,change_category,label,disease` | 从 `text` 加固定英文问句构成模型输入；每次选择一版独立评测 |
| 场景的 `label` | `correct` 或 `wrong`，分别对应Yes或No | 独立评分程序读取，不随题目或建议进入模型 |

构造关系是“医学建议 → 不同背景的正误场景”，运行关系是“待判断的场景 → 检索正确建议 → 选择、提取、判断并回答 → 与隐藏标签比较”。同一条建议可以产生多道场景，但公开文件没有完整可信的场景到建议ID映射；194与论文195的差异尚未解决，不能宣称所有4290条已一一映射。

两套场景是同一任务的不同正文集合，不是训练集与测试集，也不是旧知识与新知识各一套。两版都是英文医疗单题二分类、每题一个gold标签；正文与难度可能不同。HF配置把各文件挂在名为 `train` 的加载分区下，**没有提供已核实的独立train/dev/test划分**。后续若需开发/测试划分，须先核查原始建议分组并由用户审核，不能按场景行随机拆分。

### 11.6 当前预处理已经到哪一步

本轮CPU逐条核验已有候选包 `artifacts/data/derived/conflictmedqa_interface_candidates_v1/`：两版共 **8580条问题和8580条独立标签**，全部原ID/正文/顺序保持；输入只有 `question_id,question,language`，问题只在原场景后追加官方数据卡提问，不夹带label。标签、发布类别、配对候选单放evaluation；临床配对状态仍为false。

未选择默认profile，未新增train/test划分，未激活检索库，未把2025-02时点写进模型Prompt，未计算新embedding。**8580是两版记录的核验总量，不是8580个独立临床知识点或已运行题量。** EDA和核验结果在 `artifacts/runs/02_research/01_conflict_benchmark/conflictmedqa_eda_20261106_01/`。

当前真实 `run_smoke.py` 和 `verify_prepared` 仍严格校验cpgQA工程数据身份，不能仅改目录就接受ConflictMedQA。选定版本后还需接入该Benchmark的数据校验/运行适配与独立评分，复用已有BGE、SetR、Qwen和循环，不改变Baseline模型逻辑。候选包已核验与真实入口已接入是两个不同进度。

本轮新发现的[作者2026-05-12公开回复](https://huggingface.co/datasets/RDBH/DriftMed/discussions/2)明确支持用 `advice_pairs.jsonl` 的正确建议作为RAG知识库，不用GPT/LLaMA场景当语料。此前“建议取correct半边”现在有作者依据；**194/195差异、正式场景profile、医学来源/具体版本和用户是否采用该协议仍未解决**。该回复也不能证明哪套场景对应原论文Qwen生成描述。

该ConflictMedQA检查脚本已按用户选择从工作目录移除，结果保留；如需重跑，先通过`resolve`定位备份并恢复原位置，勿直接执行旧入口。

## 12 逐题追踪：中间模型的输入输出可以直接查看

### 12.1 已交付的本地查看页

已用**历史真实cpgQA**生成 [Pipeline逐题查看页面](../artifacts/runs/01_baseline/07_acceptance_and_replay/pipeline_trace_viewer_20261106_04/viewer.html)。可选10道题、展开每轮；页面不依赖外部资源，没有重新用GPU。这不是ConflictMedQA新成绩。

**远程服务器访问方式：** 本机Windows浏览器无法通过 `file:///data/wyt/...` 读取服务器文件；此时 `ERR_FILE_NOT_FOUND` 不表示服务器原文件被删除。最简单是从VS Code远程资源管理器下载这一个 `viewer.html`，然后在电脑上打开；页面已内嵌数据，不需要另下载JSON。

本次另启动只监听服务器 `127.0.0.1:8765` 的只读HTTP服务，仅服务该查看页输出目录。VS Code连接服务器后，命令面板选择 `Forward a Port`、输入 `8765`，再打开端口面板给出的本地地址并加 `/viewer.html`；本地端口可能不是8765，以实际显示为准。[VS Code官方端口转发说明](https://code.visualstudio.com/docs/remote/ssh#_forwarding-a-port-creating-ssh-tunnel)

服务PID/日志/验证结果保存在 `artifacts/runs/01_baseline/07_acceptance_and_replay/viewer_access_20261106_01/`，tmux socket在 `artifacts/tmux/trace_viewer_20261106.sock`。服务器本机GET返回200、响应与原HTML的SHA256一致，目录外配置访问返回404；尚未替用户完成本机端口转发或浏览器视觉验收。需要结束时只关闭本服务：`tmux -S artifacts/tmux/trace_viewer_20261106.sock kill-session -t pipeline_viewer`。

1. **BGE**：本轮实际Query、全部召回的原始顺序、ID、相似度、完整原文与来源；文档向量索引形状/维数/身份可查。相似度不是医学可信概率。
2. **SetR**：实际输入的候选编号、旧/新来源，模型完整messages和原始输出；选中ID及输出顺序，Working Set加入/退出情况。
3. **Extractor**：模型实际收到的句子ID、原始输出、摘录原句、字符区间和来源。
4. **S2G-style Judge**：实际CONTEXT、充分性、Gap、原始输出；若继续，显示下一轮Query。充分性不等于自动识别并裁决医学冲突。
5. **Reasoner**：实际证据、逐轮文档顺序、短引用映射、原始输出与解析答案；token数量、耗时和原日志行号都可回溯。

### 12.2 怎么核实每题是否经过各模块

查看器读取 `manifest.json / traces.jsonl / model_calls.jsonl / predictions.jsonl`，复用已有独立完整性审计，并按问题/轮次/角色顺序匹配 **54次真实生成调用**：SetR messages一致，Extractor句子一致，Judge证据一致，Reasoner证据/文档历史一致，原始输出一致；BGE另核对真实语料向量索引身份和召回记录。**本次导出未读标准答案、未改变原运行。**

异常不会被伪装成成功：这10题有1题Judge格式异常，因此没有进入最终回答；也有题目达到轮数上限但仍证据不足。某轮继续检索时Reasoner本就不必调用；空候选/空句子导致的跳过也显示原因。

例：真实 `cpgqa:q:0`：BGE召回20段 → SetR选本轮[1]，恢复到稳定ID `cpgqa:ctx:058a6d58e15ccc5d` → Qwen抽取1条原文证据 → Judge判充分 → Qwen给出带该证据引用的用途说明。每个箭头的实际输入/输出都能展开，不是预设的模拟结果。

边界：历史run**没有另存每题的查询向量**，所以页面不能离线重算该次BGE分数；也不解释神经网络内部机制。调用核验和引用位置正确不保证医学正确，更不能替代模块消融来证明贡献。当前完整的cpgQA记录用于演示可追踪性；ConflictMedQA接入后可复用相同格式。

### 12.3 重现与验证范围

```bash
artifacts/envs/inference/bin/python -I -B \
  experiments/01_baseline/07_acceptance_and_replay/view_pipeline_run.py \
  --source-run artifacts/runs/01_baseline/06_document_order/pipeline_smoke_A_document_order_20261105_01 \
  --output artifacts/runs/01_baseline/07_acceptance_and_replay/pipeline_trace_viewer_manual_01
```

最终页面为 `_04`；早期导出为开发检查记录，不作为已验证入口。Python完整性与7项新边界测试、JavaScript语法和10题DOM渲染逻辑均通过；未做真实浏览器截图/视觉验收。本轮总计 **136项CPU测试通过**；核心Baseline源码/生效配置未变，仍须先由用户确定场景版本，再冻结正式预处理与评分，GPU继续逐批批准。

## 13 2026-11-06 重新筛选：病例问题与文档间知识差异

**本节为最新决策依据。第2—12节保留前期审计事实和工程记录，先前将ConflictMedQA列为首轮主任务的安排已暂停。2026-11-06用户随后明确先做TempoMed-Bench，具体协议仍待审核，见13.2.5与13.9。** 本次不调用模型、不计算embedding、不修改Baseline。所有示例的Q、证据与gold来自原文件；下文SetR选择、Judge充分性与最终回答流程均为接口说明，**不是新推理结果**。

### 13.1 先确认任务，再确认数据集名称

本项目需要的任务是：**病例/临床问题Q → 从同一固定语料库召回不同来源/版本的资料 → 比较适用人群、时间和证据 → 选择并补检索 → 回答A及引用**。差异可以是替代、补充、范围变化、推荐强度变化或研究结论不一致，不要求两份资料逐句相反，也不能把“较新”自动等同于“正确”。

筛选检查五项：①是否真的有病例或临床决策问题；②差异是否存在于可取得的证据之间；③问题与证据是否有明确身份对应；④答案、裁决依据和评测实现是否公开；⑤原文、版本、许可、长度和标签隔离能否支持可复现检索。合成病例可以接受，但合成的错误建议不能冒充真实历史指南。

| 审计建议次序（首轮现已选TempoMed） | 实际任务匹配 | 已取得什么 | 主要缺口 |
|---|---|---|---|
| **1：TempoMed-Bench＋固定版本指南语料** | 最接近“临床情境＋新旧指南＋指定时点回答” | 官方721题、322组指南配对，557篇原文已取得；另有3411条轨迹元数据 | 原始答案全在A位；含非诊疗条目；必须审核选项扰动、原文切段与版本，不能拿答案选项当检索文档 |
| **2：MedEvidence** | 很适合“多篇真实研究存在差异，综合证据回答” | 284题、100篇综述、329篇研究及明确相关文档ID；正文/摘要双视图 | 主要是PICO式研究问题，不是个体病例；没有真实指南替代关系或可信逐文档冲突gold；全库检索属于适配协议 |
| **3：TRIAGE-Bench / Verified-400** | 题目形态最贴近“病例＋双来源＋适用性裁决” | 中文2000题、其中400条复核子集；4000条来源摘录、结构化答案和原始模型输出 | 大型原始语料库未公开，来源日期/URL不完整，部分摘录不能独立证明所称冲突；专家审计记录的适用范围须辨清 |
| **补充：HealthContradict** | 明确的文档间正反立场，可以测冲突干扰 | 81个问题、920对文档、来源ID和Yes/No标签 | 不是个体病例或指南时间演化；全文太长，需要审核切段协议 |
| **研究参考：ASCOBench** | 版本化指南与肿瘤问答方向接近 | 315行公开表格和56个指南PDF路径 | 实际唯一对话/轮次少于表格行数；没有逐题完整的新旧证据对和完整官方评测闭环 |
| **研究参考：MedKIT** | 治疗比较、研究差异、知识更新 | 6196条更新、154条争议标记、66组比较 | 原任务是知识集成/更新；时间字段前视风险，不能直接解释成新指南替代旧指南 |

上述排序最初是**任务匹配建议**；用户随后已选TempoMed作为首轮Benchmark，尚未冻结具体实验协议。MedEvidence保留为“多研究综合”的备选；两种目标应分别报告，不能混成一个主任务。

### 13.2 TempoMed-Bench：优先核查的真实指南演化路线

#### 13.2.1 来源、实际文件与EDA

官方论文：[Large Language Models Lack Temporal Awareness of Medical Knowledge，v1](https://arxiv.org/abs/2605.13045v1)；官方代码固定为 [GuanZihan/TempoMed-Bench，74b6f224…](https://github.com/GuanZihan/TempoMed-Bench/tree/74b6f2246dd44df0612e3e1b24d56f6837d6428c)。默认分支是 **master**，不是main；未发现release tag。

另外取得公开的 [MCQ副本](https://huggingface.co/datasets/anonymous2509/TempoMed-Bench-MCQ/tree/8b5cc7168a3d244ebe014846307be4f1acf661d3) 和 [TempoMed-Traj](https://huggingface.co/datasets/anonymous2509/TempoMed-Traj/tree/fa9f06f6c6c04926cdd1b3c7d7720ef79792a548)。MCQ副本已逐条与官方GitHub内容比对；匿名账号归属不凭名称推断。ChronoEvo原论文也将此TempoMed-Traj地址列为其源数据。

| EDA项目 | 实际结果 |
|---|---|
| 题目数 / 唯一问题正文 | **721 / 721** |
| 临床问题形态 | 英文临床情境，包括患者病例、治疗决策，也包括医学工作流程问题；不是721条真实患者病历 |
| 原始字段 | `idx, PMID_current, Year_current, PMID_prior, Year_prior, Question, Answer` |
| Answer内部 | `Choice_A…Choice_E, Correct, Explanation`；E为“I do not know the answer” |
| gold | 每题一个正确选项；**721题的Correct全部为A**，B由构建协议表示旧建议 |
| 新旧指南配对 | **322对**，每对1—9题，中位2题；不是721个独立指南更新 |
| 指南身份 | 271个current PMID、292个prior PMID，合并为 **557个不同PMID** |
| 年份 | current 2008—2026；prior 2001—2025；6题双方年份相同，没有current早于prior的题 |
| current年份的题数 | 2020：75；2021：89；2022：80；2023：102；2024：64；2025：116；2026：9；其余年份合计186 |
| 题目长度 | 空白切词58—190词，中位107词；不是token数量 |
| 疾病/专科分布 | QA文件没有独立疾病/专科字段；轨迹Topic属于指南层级，不凭问题中的药名或年龄猜测并补造临床分类 |
| 官方train/dev/test | 没有已提供的独立划分；HF的train是加载分区 |
| 直接提供gold证据吗 | 明确给出构造该题的新旧指南PMID；**没有逐题gold原文span，也不表示回答必须同时引用双方** |

3411条轨迹的字段为 `Topic, Title, year_of_current_guidance, PMID, Organization, prior_guidelines`，后者含 `year, PMID, Organization, title, reason`。实际有6378个prior条目、2896种current PMID字符串。339个current条目、1842个prior条目的PMID格式不符合正整数，其中prior的`"0"`有1837个；**这些是缺失/格式问题，不能自动补造身份**。轨迹元数据没有原文和生效时间，也不意味着每条关联都发生建议替代。

721题中有一组 `20370902 → 17298665` 没在公开轨迹中找到，对应current也不在轨迹主记录中；题目本身保留。轨迹条数、指南配对数、题目数是三个不同计数单位。

#### 13.2.2 新旧文档是否真的可取得

用NCBI官方ID转换API检查557个PMID：**556个有PMC记录**，`36404165`没有找到PMC身份。PMC成员身份不等于可下载全文或具备相同许可。[官方API说明](https://pmc.ncbi.nlm.nih.gov/tools/id-converter-api/)

又通过[官方BioC全文接口](https://www.ncbi.nlm.nih.gov/research/bionlp/APIs/BioC-PMC/)实际取得 **557/557篇文档，721/721题的新旧双方均可对应本地文件**。完整结果在 `tempomed_source_access_20261106_03/result.json`；初次与低速补查记录`_01/_02`均保留。525篇在首次取得，剩余遭遇429限流，低速分批补查后全部取得；没有把限流解释成资料不开放，也没有删题。

557份原始响应哈希复核通过、正文均非空；524篇通过正文元数据中的PMID验证身份，33篇通过独立PMC映射核对。6篇BioC根`document.id`写`unknown`，但正文PMID可核实，**不能使用unknown作为文档稳定ID或误将它们计为同一篇**。PMID36404165在ID转换器中未找到，但BioC返回含正确PMID的PMC9837658原文，两接口差异如实保留。

BioC许可字段实际分布：CC BY 251、CC BY-NC 142、CC BY-NC-ND 72、CC BY-NC-SA 47、CC0 2、NO-CC CODE 43。**取得文本不等于全部资料可以同一许可重新发布**；此处只是本地研究资产，不建立或激活正式索引。`_03`复用`_02`，`_02`复用`_01`的成功文件，清理时须保留这些来源依赖。

来源标题字面筛查还发现5篇作者署名/投稿规范类文章，关联9道题（官方idx 342、343、344、350、351、653、654、655、722）。它们并非患者诊疗指南，提示全721题包含非诊疗的医学写作/科研流程内容。此规则不是完整的临床主题分类器，也不是自动排除或改标；是否保留官方全集并另报告经审核临床子集，由用户决定。

抽查已取得两组完整新旧指南：

- PMID **26103502 / 36739483**：2015与2023的AAPM安全检查表指南，BioC文档为PMC5690123 / PMC10018656，均标CC BY。2015正文paragraph 141讨论电子检查表优缺点、先试点；2023正文增加电子病历集成、动态检查表与自动化风险分析等内容。来源差异存在于两份真实原文，而不是我们改写的wrong建议。
- PMID **30171414 / 36933136**：日本食管癌2017/2022版指南相关论文，已取得两份原文；指南标称年份与论文发表年份分别保存。例如2022版文章发表于2023年，不能用出版年静默覆盖题目的指南年。

BioC的collection `date`是数据处理/更新信息，**不当作指南生效时间**。全文可能含参考文献、表格和不同疾病分期；仅搜到药名不等于该段支持当前患者，之后须保留章节与原文位置。

#### 13.2.3 一条真实病例如何经过我们的pipeline

真实题：官方GitHub **idx=2**，67岁男性，晚期/复发食管鳞癌情境，问题明确要求依据日本食管学会2022版指南选择一线全身治疗。这里只精简说明，正式输入保留英文全文。

| 步骤 | 数据从哪里取、发生什么 |
|---|---|
| 取Q | 读该条`Question`和全部可见选项；`Correct/Explanation`隔离在评分侧。正式评测须使用已冻结的选项扰动与映射 |
| 建固定库 | 从全部题目涉及的指南原文构成统一语料，保留PMID、指南年、出版信息和章节；不是仅为此题挑出两篇，也不是把Choice A/B写进库 |
| BGE检索 | 只根据病例、问题和目标年份检索段落；记录真实召回ID/分数，不用PMID配对字段替模型定位答案 |
| SetR选择 | 读取至多20个候选，选择有用文档；恢复稳定ID与来源。当前SetR没有经过冲突识别训练 |
| S2G式循环 | 提取选中原文；若尚缺适用分期、一线方案或版本关系，Gap只生成下一轮Query，不改SetR Prompt |
| 回答与评分 | 模型输出方案/选项及引用，再由评分程序映射回原选项核对。此题原始gold为A，对应帕博利珠单抗＋顺铂＋5-FU；这是数据集参考答案，**本轮未让模型作答，也没有独立完成临床复核** |

另一真实例子idx=0对应AAPM两版检查表，适合先检查“更新是补充/扩展，而非必须删除旧内容”的数据流。**新旧内容可同时合理存在，不能一见旧段就全部剔除。**

#### 13.2.4 官方评测、版本与接入代价

论文评测当前知识、历史目标年份、时间一致性和agentic检索；当前知识报告Accuracy及up-to-date/outdated/distractor/invalid/unknown分布。论文通过原题加两种选项顺序扰动降低位置偏差。公开代码另支持多种选项扰动与开放回答judge，须固定具体模式，不能把不同模式混算。

原论文v1表1报告：GPT-4.1 **71.11%**、GPT-5 **70.69%**、Qwen3-4B **46.28%**。这是作者的设置，不是本工程Qwen3-4B-Instruct-2507的成绩；同名参数规模不能证明权重和提示设置相同。[论文表1及评测说明](https://arxiv.org/html/2605.13045v1)

版本核查结果：

- GitHub文件名写`4_option`，实际每题有A—E五个选项；文件是**以空行分隔的多行JSON对象序列**，不是标准的一行一对象JSONL。CPU解析与官方空行加载器结果一致，原文件未改。
- HF副本把Answer展开成列。除`idx`外，题目、PMID、年份、所有选项和解释逐条完全一致；**622条idx被重新编号**。跨版本必须保留显式映射，不能只按idx合并预测。官方idx范围0—730，有间隔；HF为连续0—720。
- 请求`anonymous2509`地址时，HF元数据返回的canonical ID为`anonymous7496/TempoMed-Bench-MCQ`及`anonymous7496/TempoMed-Traj`。此处按固定SHA和实际内容识别，不把账号别名当成新的数据版本。
- GitHub许可证为MIT；两个HF数据卡标 **CC BY-NC-ND 4.0**。代码许可不能覆盖原指南；本轮没有发布派生数据，正式数据加工与共享范围需单列确认。
- 官方README提及的若干中间轨迹/差异目录、5-option结果和脚本入口没有全部随仓库发布；已公开721题不等于全量构建流程可原样一键复现。不要重新用LLM生成题目替代它们。

当前链路可复用检索/SetR/循环，但**需要新的数据身份校验、明确的选项评分适配和可追踪切段**。这些是后续待审核工程工作，不是本轮已完成真实Benchmark接入。

#### 13.2.5 用户确定首轮使用TempoMed：使用热度、公开成绩与评分边界

2026-11-06用户明确“可以先做这个benchmark”。该指令确认首轮数据集选择，不等于批准正式检索范围、划分、选项扰动、临床标签调整或GPU实验。首轮沿用既有Baseline，不自动增加训练或冲突识别模型。

**使用频率只能查公开代理量与可核实的复用，不能得到全网实际实验次数。** 本次重新查询官方公共API，快照保存在`artifacts/research/tempomed_usage_20261106_01/`：

| 观察项 | 2026-11-06核查结果 | 解释范围 |
|---|---|---|
| [HF MCQ数据仓库](https://huggingface.co/datasets/anonymous7496/TempoMed-Bench-MCQ) | 近30天下载26次、likes=0，revision仍8b5cc716… | 仓库下载量，不是26名研究者或26篇实验论文；GitHub下载不包含在内 |
| [HF轨迹数据仓库](https://huggingface.co/datasets/anonymous7496/TempoMed-Traj) | 近30天下载15次、likes=0，revision仍fa9f06f6… | 轨迹元数据用途与721题MCQ评测不同 |
| [官方GitHub API](https://api.github.com/repos/GuanZihan/TempoMed-Bench) | 7 stars、1 fork、1个open PR | 社区关注/代码活动，不是实验复现数；网页搜索缓存曾显示旧计数，以本次API快照为准 |
| [Semantic Scholar论文记录](https://www.semanticscholar.org/paper/966d16f7f5f4f33d1fcd512c62fd652123dae78f) | citationCount=3，原始响应含3篇引用标题/ArXiv ID | 只表示该索引收录的引用，不是使用该数据集的篇数 |
| [OpenAlex对应记录](https://openalex.org/W7161159713) | cited_by_count=0 | 与上项覆盖不同，不能据此说没有后续工作 |

[HF下载统计说明](https://huggingface.co/docs/hub/datasets-download-stats)按同IP在5分钟窗口内对同仓库的文件请求合并，重复访问及自动化读取仍不等于独立用户。本工程的下载也可能进入统计，不能将下载量当作他人使用量。

3篇引用已回到原文核查：

- [ChronoEvo，2610.30631v1，Methods 4.1](https://arxiv.org/html/2610.30631v1#S4.SS1)：确实从3411条TempoMed-Traj重建指南演化关系，构建1709条推荐级更新；这是**轨迹复用/新任务**，不是同721题的可比新成绩。
- [CLEAR，2609.16301v1](https://arxiv.org/html/2609.16301v1)：引用原论文，评测MedQA、PubMedQA、NEJM-QA、MedRBench等10个其他Benchmark，没有TempoMed的721题成绩。其三来源候选、跨来源验证/裁决、定向补检索与本工程研究问题接近，应列为后续创新定位的重要相关工作；不因此擅自改方法或宣称已有区分性创新。
- [Stale-Document Poisoning，2609.31342v1](https://arxiv.org/html/2609.31342v1)：引用原论文，但使用另建的317条跨领域知识反转任务，不能计作TempoMed MCQ复测。

GitHub代码搜索还查到论文列表、相关工作整理和1个下载URL修复PR，未把它们计为实验使用。**截至本次有界检索，未核实原论文以外在同一721题上的公开新分数，也未找到已核实的持续维护统一排行榜；这不是“全网不存在”的证明。** 结合上述公开信号，只能判断其目前传播与复测证据仍有限，不宜宣传为已被广泛复用的成熟标准。

**可用的公开成绩参照来自原论文，必须按设置分开。** [v1表1](https://arxiv.org/html/2605.13045v1#S4.SS1)是直接MCQ答题：GPT-4.1 71.11%、GPT-5 70.69%、MedGemma-4B 60.10%、Qwen3-4B 46.28%。MedGemma-4B是该表已列开放权重模型中的最高值，不是已确认的全网开源SOTA；Qwen行与本工程权重/提示词的精确对应仍需按官方文件核对，不凭参数规模认同。

[v1表3](https://arxiv.org/html/2605.13045v1#S4.SS4)为Agentic RAG，报告如下：

| 底座 | 工具配置 | 当前目标准确率% | 历史目标准确率% |
|---|---|---:|---:|
| GPT-4.1 | 无工具（该表基线） | 78.10 | 27.35 |
| GPT-4.1 | ToolUniverse | 76.90 | 30.93 |
| GPT-4.1 | Biomni | 79.20 | 29.56 |
| GPT-5 | 无工具（该表基线） | 79.70 | 37.73 |
| GPT-5 | ToolUniverse | **85.30** | **51.87** |
| GPT-5 | Biomni | 76.55 | 43.62 |

85.30%是本次找到的**原论文Agentic设置内最高报告值**，不能无条件称当前全球SOTA。表1和表3对同一底座的无工具数值已不同，且选项扰动/提示与工具检索路径不同；公开结果文件不齐，不能只靠正文把差异归因于某一设置或将两表拼成统一榜。ToolUniverse/Biomni可查询外部PubMed/PMC等；本工程固定557篇语料与Qwen底座属于另一个适配条件，不能直接用其绝对分数宣称方法优于/劣于85.30%。需首先固定本工程同模型、同语料、同预算的内部对照，方案由用户审核。

**当前MCQ任务的主指标确实是选项Accuracy。** 一次答题预测必须按所展示的选项映射恢复到原始内容身份，再与该任务目标的gold比较；若使用多份选项扰动，分母为全部规定的答题实例，而非只保留有效输出或只计算答得最好的一份。官方脚本还把预测分为current/prior/distractor/unknown/invalid；选择IDK与格式无效不能从总体Accuracy分母偷偷删除。官方导表另有`accuracy_valid`，排除invalid和unknown，其分母不同，不能用它替代论文主Accuracy。当前目标与历史目标分开；前者参考当前建议，后者官方实验改变目标年份后参考旧建议，不能沿用原始全A标签。

准确率不独立评判解释正确性、原文引用支持、版本适用性或证据组合质量。后续可以保存PMID来源覆盖、引用原句、轮数/耗时等诊断，但本数据没有逐题gold原文span，不能把两份构题PMID当作必须同时引用的完整gold或自动计算可信的句级证据Recall。主指标/诊断项与正式对照尚未因此冻结。

#### 13.2.6 TempoMed候选预处理、质量与评估计划（2026-11-06 CPU完成）

用户授权准备数据预处理和评估计划、保留逐轮证据/引用，并检查QA与配对PMID原文的质量。**本节完成CPU候选准备，不冻结临床筛选、时间口径或正式评测协议；不加载模型/计算embedding/运行GPU。** Baseline的模型、SetR Prompt和循环代码不变。

**没有官方gold文段，不妨碍引用回溯。** 两类对应关系必须区分：①程序可以严格验证“引用句子→候选段落→PMID原文块及字符位置”；②公开数据没有“该题必须引用哪几句”的完整gold，不能自动判定引文医学上充分、计算可信的句级Recall或证明两篇一定冲突。`Correct/Explanation`和新旧PMID配对只在评测/审核侧。正文中也存在与当前题无关、两版相同或互补的段落，不能将一整篇旧指南标成错误。

**当前交付版本：** `artifacts/data/derived/tempomed_preparation_candidate_v2/`。首版`v1`保留；v2补充题干年份检查、表格单元格视图和可读审阅页，**两版的questions、labels和corpus三个文件字节完全相同**。配置`tempomed_preparation.toml`是待审核草案：单个BioC原文块内精确切片，BGE分词含特殊token上限512、重叠64，不跨原文块拼接；不代表最终切段方案。

| 文件/目录（相对候选版本） | 用途与隔离边界 |
|---|---|
| `inputs/questions.jsonl` | 721题的原英文题干＋全部ABCDE选项，严格只有question_id/question/language；无gold、解释或配对PMID字段 |
| `inputs/corpus.jsonl` | 72533段候选，稳定ID、原始子串、PMID及章节/原文坐标；无题目所属关系、current/prior角色或答案标签 |
| `evaluation/labels.jsonl` | 721份未改动的参考答案、解释、原始新旧PMID及年份；gold_passage_spans=null |
| `evaluation/source_component_candidates.jsonl` | 237个共享来源连通组，只供之后审阅分组；没有生成train/dev/test，也不冒称237条已验证指南谱系 |
| `sources/documents.jsonl` | 557篇来源身份、标题、原始出版年、许可；生效日、人群、可信变化类型和版本关系缺少标注时均为null |
| `sources/passages.jsonl` | 全部140353个原文块和原始infons/XML，包括未进入候选视图的参考文献、标题及空块，均保留 |
| `sources/table_cells.jsonl` | 2662个表格的XML行/单元格和跨行跨列属性，单独坐标；不替换正文，不假装可直接映射为原文字符位置 |
| `audit/question_quality.jsonl` | 逐题异常提示、题干/字段/标题/出版年的对照；不是自动排除名单 |
| `audit/source_pair_review.jsonl`、`audit/review.html` | 全721题的审核材料及可按题号/PMID/标记筛选的自包含页面，含评测答案；**仅审核使用** |
| `audit/quality_summary.json` | 本节全量计数；重复来源段落另列cross_source_duplicate_passages.jsonl，未合并 |

候选块ID包含PMID、源文件SHA、原文passage_index和切片起止位置。Extractor日后在候选内提取的字符范围，可经`resolve_span`回到同一原始BioC块；位置单位为Unicode字符，不把它误当UTF-8字节或PDF页码。源PMID不因文本相近合并；BioC的unknown根ID不作稳定身份。

**全量质量结果及解释：**

| 观察项 | 结果 | 是否直接判错/删除 |
|---|---|---|
| 问题、选项和参考解释 | 721题；每题5项；未发现空题/空选项、同题重复选项或空解释；gold仍全A | 不改选项和标签；正式运行前处理位置偏差 |
| 原文与候选 | 557篇/140353块全部保留；71447个内容块生成72533段候选 | 候选视图暂不索引参考文献、致谢等、独立标题及空块，全部仍可回查 |
| 长度 | 666个内容块原长超过512 BGE token，最长13690；切后上限512，中位54 | 没有静默截断，所有候选均精确原文子串；不等于上下文已足够 |
| 题干目标年与同条Year_current直接不一致 | **7题：275、276、309、310、311、313、314** | 优先复核，未修字段、改题或删题 |
| 指南字段年与出版年不同 | current侧245题、prior侧160题；另current侧19题/prior侧5题的字段年未出现在有年份的原文标题中 | 不把年份差异全部当错；指南命名年、首发年、卷期年可能不同；各类提示会重叠 |
| 双方标注年份相同 | 6题 | 需核对同年版本/年月，不凭年份自动排除 |
| 非诊疗标题线索 | 5篇署名/投稿规范资料，关联9题：342、343、344、350、351、653、654、655、722 | 保留全集，是否另报临床子集待审核；其余712题也未因关键词检查自动获得临床认证 |
| 表格 | 423篇含表格；2662个表格中1866个含rowspan/colspan；本次XML均可解析 | 有跨行跨列不是坏表，但直接文本拼接可能丢失条件/剂量关系；目前保留两种表示，不自动替换 |
| 过短段落 | 14046段少于16 BGE token，其中11930段是paragraph类型 | 不自动丢弃：可能是重要推荐条目，也可能缺少上下文；需要审核相邻上下文/标题组织 |
| 不同来源的相同文字 | 636组至少120字符、仅折叠空白后相同的跨来源段落 | 只登记，不合并身份、版本或删除旧证据 |
| 来源对应支持性 | 给每题两篇文献生成词面定位线索；另抽查idx2/30的4处原文位置 | **不等于全721题有已验证支持/冲突标签**；没有把词面匹配当成BGE、gold或医学评分 |

明确年份异常例子：idx309题干要求“issued in 2025”，其Year_current=2026，而来源标题为“UPDATE 2025”。idx275/276题干写2026，Year_current=2025。此处可能涉及指南命名年/论文出版年口径；**没有仅按新旧哪个数字更大修正**。44题未匹配固定短语`issued in YEAR`，不代表没有目标年份，可能使用其他措辞；原文保留待读。

助手原文对照抽查：idx2在旧PMID30171414的passage_index=69找到顺铂+5-FU标准治疗句，在新PMID36933136的217找到加入帕博利珠单抗的一线推荐句；idx30在30637993的90与37525390的92找到适用条件/推荐等级不同的肺动脉导管建议。`passage_index`从0计数，包含原BioC全部块，不是PDF“第几自然段”。准确引文、字符位置及覆盖候选ID见运行目录`textual_spot_checks.json`；**只是助手文本对应核查，不是专家临床裁决或新增gold span**。

**首轮评估草案（供用户审核，尚未运行）：**

1. 正式主表优先保留公开721题和原标签，结果称“TempoMed公开版固定语料RAG适配”；异常另列，不静默筛掉。若决定另报临床或时间核验子集，先确定规则、原题ID和排除原因，再与官方全集成绩分开。
2. 建议从统一557篇原文库检索，题目PMID配对不用于限制BGE或偷送答案。目标指南年、允许使用的文献时点分开；是否允许晚出版但同版指南及未来文献的历史回顾信息，需要明确，不直接按Year_current硬过滤。
3. 切段512/64仅候选；优先检查短推荐与邻段、章节标题、表格表头/脚注的绑定。现行SetR只读候选正文，Reasoner接口也尚未显式区分指南年/出版年/生效日；**这些上下文与时间元数据如何进入模型视图仍待适配**，不以JSON已具备字段就称语义接口已接好。
4. 选项扰动建议先对照正文采用“原题＋两份固定种子内容置换、E固定”的方案，保存显示标签到原始内容的映射，并在所有规定答题实例上计算Accuracy；若采用该草案则为2163次答题、仍721个原问题。公开脚本的all模式包含多种扰动，具体与正文/主表的对应尚不完整，须先审核并固定，不能擅称原表完全复现。候选输入目前仍保留原顺序，ready_for_model_inference=false。
5. 正式MCQ输出拟在任务适配层约束现有answer字段为显示选项字母，保留citation_ids；不改SetR权重、原Prompt和Gap只控制下一轮Query的规则。保存原输出、无效格式/弃答、全部候选、逐轮选择顺序、提取原句、Judge/Gap、当前证据视图和停止原因。引用存在/来源位置检查与医学支持性检查分别报告，不能由一项冒充另一项。
6. 顺序为：审核质量与上述口径→冻结新输入版本并完成独立MCQ评分/CPU演练→申请1题真实链路排错→申请扩到10题工程Smoke→配置固定后申请721题正式评测（按获准扰动数执行）。每批GPU另报题量、卡数、参数与预计时间；不在本轮启动。BGE、SetR、Qwen/循环保持既定基线，创新机制和关键对照另交用户审核。

**验收记录：** `artifacts/runs/02_research/01_conflict_benchmark/tempomed_preprocessing_20261106_02/`。561个输入与13个派生文件哈希、官方问题Git blob校验通过；72533段独立回读原文件位置全部一致，721问题/标签ID及共享输入白名单通过。149项CPU测试通过，其中9项覆盖标签隔离、Unicode切片、跨来源身份、连通组、年份提示和表格单元格；14个实验主题登记检查通过。审阅页721条记录、自包含资源和JS语法通过，尚未做用户浏览器视觉验收。所有原始输入未变，未计算embedding或医学准确率，未改Baseline/训练/提交/上传。

可重复命令（必须使用新的派生版本和run目录）：

```bash
artifacts/envs/inference/bin/python -I -B \
  experiments/03_benchmark/tempomed/prepare_tempomed.py \
  --output artifacts/data/derived/tempomed_preparation_candidate_manual_01 \
  --run-dir artifacts/runs/03_benchmark/tempomed/tempomed_preprocessing_manual_01
```

#### 13.2.7 经用户同意的句子、章节与表格上下文切块（2026-11-06 CPU完成）

用户同意纳入语义和上下文标准后，新建`artifacts/data/derived/tempomed_context_candidate_v2/`；上一节的原始资料、单块切片候选和本次开发版`tempomed_context_candidate_v1`均保留。这里实现的是**利用完整句子和原文结构保留上下文的确定性规则**，不是新增医学语义模型或自动冲突识别。代码为`prepare_tempomed_context.py`，配置为`tempomed_context_chunking.toml`，均在本实验目录。

切块先看原文边界，再检查长度：

1. 同一PMID、同一原生章节出现位置、同一section_type中的相邻正文可以组合；不跨文献、不同章节或表格边界合并。即使章节标题文字相同，出现位置不同也不能混为一节。保留文章标题和章节层级，标题过长时显式记录未展示的祖先标题。
2. 能放下的完整原段优先保留；超长段用`pysbd 0.3.4`英文句界拆分，保留Unicode字符位置。前块末尾的完整短句可在下一块重复，预算64 token；显式冒号引导语尽量与后续条目同行。**不是逐块机械复制64 token**。只有单句本身超长时才采用精确token切片，并标记待审核。
3. 表格读取原XML单元格、行列及rowspan/colspan，明确列编号和空列，重复原生表头、标题和可容纳的脚注；紧邻表格的显式冒号条件也随表格保留。上标/下标以单独格式标记表达，不把剂量单位或脚注编号混写为原文。跨行组优先整体保留，超过预算时展开重复单元格再分行；单行仍过长才标记切片。
4. **整个可见块包含标题、重复表头、脚注及分隔符，合计不超过512个BGE token（含特殊token）**。表格上下文预算320、标题预算128；不擅自改变SetR每次至多20候选、模型权重、原Prompt或A/B循环。
5. 正文和XML文本节点不改写，不做模型摘要或补充医学解释。新增的换行、列号、空列和上下标括号明确标为formatting。每个候选的`source_map`将展示字符逐段映射到原BioC段落或XML节点；跨段引文返回多个原文片段，不能伪造一个连续原文坐标。

| 全量观察 | 旧单块切片候选 | 新上下文候选 |
|---|---|---|
| 文献与问题 | 557篇、721题 | 相同；问题、独立标签和来源分组文件逐字节保留 |
| 候选数 | 72533 | **35906**：23195正文、6608图表说明/注释、6103表格块 |
| 每块可见输入长度中位数 | 54 token | 250 token；最大仍512 |
| 少于16 token的可见输入块 | 14046 | 0；新版包含标题/上下文；排除标题后仍有387个正文块少于16 token，**不能据此声称所有短正文已获得充分医学解释** |
| 原文覆盖 | 单个BioC块精确子串 | 68790个正文/说明等原块、2657张表的原XML文字均通过覆盖检查 |

**真实前后对照：** PMID13680165的原passage 123是一张药物/剂量表。旧候选只显示表中文字，新候选同时带上紧邻原passage 121的“不耐受磺胺类时的替代方案”和122的“脑部、眼部弓形虫病”引导条件，再展示原表行列；没有将这个局部方案泛化到所有患者。PMID36933136的passage 217原来单独呈现一条推荐，新块带文章/章节标题及同节相邻推荐的患者一般情况、PD-L1与耐受性条件。两例只是组织原文，不是系统已裁决哪条治疗更适用。

**仍需审阅的例外不能隐藏：** 40个块含超长句切片、223个块含超长表格行切片；144张表因预算无法在每个块重复全部上下文，涉及895个块，遗漏项ID均保留，原始脚注/表头文字仍在候选或上游资料中；427个块以尚未随同后文呈现的冒号引导语结束。另有69个正文块明确指向相连的后续表格，426个块拆分了跨行组但保留展开单元格，44个块未完整呈现全部祖先标题。含图片/公式的表格另行标记。5个表格原块仅有图片、无可用文字，保留原XML与图像引用，未OCR，也不伪造文本。**这些是数据组织与可用性异常，不是临床错误标签或自动排除名单。**

可读入口：`tempomed_context_candidate_v2/audit/comparison.html`，自包含6组真实前后对照，没有模型输出或gold支持标注。本机Windows不能直接打开服务器`file:///data/...`，可在VS Code下载单个HTML到本机再打开。`audit/table_layout.json`记录全部2662张表的处理方式，`audit/long_sentence_fallback_examples.json`保留超长句抽查，完整异常按`inputs/corpus.jsonl`的`structure_refs.quality_flags`定位。

验收目录：`artifacts/runs/02_research/01_conflict_benchmark/tempomed_context_chunking_20261106_02/`，含输入/输出指纹、源码/配置快照、独立原始BioC来源核验及CPU测试；161项CPU测试、14主题登记检查通过。10个本版输入、9个输出和561个上游输入指纹通过；`source_map`在构建时逐段回读，独立检查另直接读取557份未改动BioC响应，核对全部35906候选的348986个原文字段片段、原节点坐标与512 token预算。11638个正文候选包含多个原段，89个表格候选带显式相邻条件引导语。第一次独立检查误以为原段ID不含SHA，已修正检查器并保留失败日志；没有重建或改动数据来迁就检查。

复用依赖：本候选通过manifest引用`tempomed_preparation_candidate_v2`中的原文块/来源资料，后者继续引用source_access_03、_02、_01原始来源，清理时不可单删。`questions/labels/source_component_candidates`没有参与切块决策且保持原字节；所有跨来源身份独立。运行只读本地BGE tokenizer和句界工具，**未计算embedding、建索引、启动GPU或测得检索/答题提升**。`ready_for_model_inference=false`；检索范围、时间展示/过滤、异常题处理和选项扰动/计分仍按上一节草案等待审核。

重复运行必须使用新的派生版本和run目录：

```bash
artifacts/envs/inference/bin/python -I -B \
  experiments/03_benchmark/tempomed/prepare_tempomed_context.py \
  --output artifacts/data/derived/tempomed_context_candidate_manual_01 \
  --run-dir artifacts/runs/03_benchmark/tempomed/tempomed_context_chunking_manual_01
```

#### 13.2.8 用户确认的首轮评测口径（2026-11-06，CPU适配待完成）

用户在逐项审阅后明确：不设资料截止时间，保留全部题目，异常题以后单独人工审核；Smoke采用一份固定打乱，正式评测采用原题加两份固定打乱；主指标ACC，记录弃答和中间输出，医学裁判后续决定。统一557篇库指每题从同一个全局35906块候选库检索，不提前提供该题构造时的两篇PMID。此前13.2.6—13.2.7的“协议待审核”是生成时状态，本节记录最新确认，未改写历史数据manifest或其配置指纹。

配置集中在`experiments/03_benchmark/tempomed/tempomed_evaluation.toml`，标明`runtime_ready=false`、`gpu_approved=false`。以下是已确认的范围，不表示正式输入/评分/推理入口已经实现：

| 条目 | 首轮安排与解释 |
|---|---|
| 资料范围 | 所有问题统一检索557篇/35906块；两篇配对身份留在评测与人工审核侧，不限制BGE候选、不送模型 |
| 时间 | 不按发表时间硬过滤；保留题目原有目标版本措辞和来源身份。不是严格历史可用信息重放，也不擅自修正7题年份不一致 |
| 问题与异常 | 保留721题及原标签；异常另记、后续人工审核再决定是否另报子集，不自动剔除或改gold |
| Smoke排列 | A—D内容固定打乱一次、E弃答项固定，保存显示字母到原始选项身份的映射；先1题、再10题，具体ID还未选择，均须另批GPU |
| 正式排列 | 原题721次＋固定打乱1的721次＋固定打乱2的721次，共2163次答题，仍只有721个独立临床问题；两份非原序排列互不相同，种子与算法随CPU适配冻结 |
| 每题状态 | 各排列分别启动问题状态，不继承另一排列的答案、证据记忆或Judge结果；共享固定语料/索引，模型和预算保持一致 |
| 评分 | 按显示到原内容映射评分；主ACC为2163个规定答题实例的总体准确率，弃答/格式无效保留分母，同时单列各排列及异常计数；不挑最好的一版 |
| 中间过程 | 保留候选/顺序、SetR输入输出/选择、证据原句与多段来源、Judge/Gap、Working Set与Evidence视图、最终答案/引用/停止原因及耗时；预留之后医学审核的读取接口，当前不新增医学judge |

**当前不需要训练集，也不自动创建所谓官方验证集。** 用户所说的“小验证集”在这里作为工程Smoke：检查调用、接口、引用和评分是否能走通，不用它训练模型或据此报告科研优劣。具体1题/10题名单将在CPU准备中登记；本轮不擅自选择开发/测试比例或永久剔除这些题。后续若依据答案对错反复调整Prompt、选择机制或预算，需要另行审阅开发/评测隔离，优先按共享PMID来源组审核，不能将同题的三种排列拆到两边。正式全集参考成绩和用于调优的样本身份应如实报告。

下一步2.1.3.2.5：冻结可复现选项映射与独立标签、接入MCQ任务适配/评分/多段引用追踪，完成CPU模拟与错误处理。当前仍没有TempoMed新模型输出、BGE向量索引或新增GPU授权，不把本节确认自动扩展为训练、创新机制或用卡许可。

**本实验材料位置（相对工程根目录）：**

| 材料 | 位置 | 当前用途/状态 |
|---|---|---|
| 原始QA | `artifacts/data/raw/tempomed/74b6f2246dd44df0612e3e1b24d56f6837d6428c/` | 官方721题，保持原样 |
| 原始文献 | `artifacts/data/raw/tempomed_guideline_bioc/20261106_01/`、`_02/`、`_03/` | 557篇BioC原文，三次下载相互复用 |
| 当前切块数据 | `artifacts/data/derived/tempomed_context_candidate_v2/` | inputs含问题/35906块；evaluation含答案；audit含对照与异常 |
| 上游原段和来源 | `artifacts/data/derived/tempomed_preparation_candidate_v2/sources/` | 原文块、XML和来源信息，新切块仍依赖，不能随手删除 |
| 本实验脚本/配置 | `experiments/03_benchmark/tempomed/` | benchmark.py为统一CPU入口；共用工具在03_benchmark/common |
| 共享模型/循环代码 | `src/medical_conflict_rag/` | contracts.py数据字段；model_ports.py模型接口；pipeline.py循环；retrieval.py检索；generation.py生成；data.py数据读取 |
| 本实验结果/日志 | `artifacts/runs/03_benchmark/tempomed/` | 新准备/CPU结果在这里；旧02_research/01_conflict_benchmark历史结果保留原处 |
| 向量索引 | `artifacts/indexes/` | 目前只有历史cpgQA索引；TempoMed尚未编码/建索引 |
| BGE-M3 | `artifacts/models/bge_m3/5617a9f61b028005a4858fdac845db406aefb181/` | 已有权重，用于检索编码 |
| 三轮SetR | 外部路径键`configs/local.toml → models.setr_round3_epoch1` | 只读引用/data/setr_repro中的checkpoint-602，不移动或重训 |
| Qwen3-4B-Instruct-2507 | `artifacts/models/qwen3_4b_instruct_2507/modelscope_20261030_01/` | 已有权重，承担提取/S2G式判断/回答 |
| S2G参考代码 | `third_party/S2G-RAG-checkout/` | 官方代码参考；当前流程使用Qwen提示词判断器，不是官方Llama判断器复现 |
| 运行环境/路径登记 | `artifacts/envs/inference/`、`configs/local.toml` | 已有环境；模型与外部资产实际路径集中在local.toml |

当前CPU整理、选项打乱、接口/评分脚本和模拟检查无需用户逐次批准，也无需用户补下载或配环境。真实用卡、新训练、改实验方向/评测规则、删改题目/标签及提交上传仍按用户要求先确认。下一阶段脚本应复用共享代码，说明优先表格，不另铺一组重复报告。

#### 13.2.9 Benchmark新目录与TempoMed数据/CPU结果（2026-11-06）

用户要求每个Benchmark单独一个目录，现行材料如下；旧章节内的路径为历史位置，可用`scripts/experiments.py resolve <旧路径>`查询。

| 材料 | 位置/内容 |
|---|---|
| TempoMed专用脚本/配置 | `experiments/03_benchmark/tempomed/`；统一入口benchmark.py，设置tempomed_evaluation.toml |
| 共用工具 | `experiments/03_benchmark/common/`；多个Benchmark共用的下载、读取和统计 |
| 原文/旧切块 | 原位置不变；557篇原文与context_candidate_v2的35906块继续保留 |
| 当前答题输入 | `artifacts/data/derived/tempomed_mcq_v1/inputs/`：2163条question_id/question/language，corpus.jsonl链接到同一份固定语料，不重复复制 |
| 评分侧 | 同版本`evaluation/`：2163份原始标签与显示字母映射；原721题、原解释/来源字段保留；source_component_candidates原样复制 |
| Smoke名单 | evaluation/smoke.json：按原文件顺序取shuffle_1的首1题/10题，不依据gold或配对来源选题，不称官方验证集 |
| 异常题 | review/question_quality.jsonl；未删题、改年份或修gold，后续人工审核 |
| 新结果 | `artifacts/runs/03_benchmark/tempomed/`：mcq_preparation_20261106_01、cpu_loop_20261106_01 |
| 旧结果与原代码 | 旧结果保持原处；迁移清单与迁移前源码在`artifacts/runs/01_baseline/08_repository_organization/benchmark_layout_20261106_01/` |

选项排列用问题稳定ID和种子17/29，通过固定SHA256与有序排列列表生成；不读取gold、不依赖题目遍历顺序，两份打乱互不相同且均不是原序，E保持不动。每种排列状态独立。原题原样保留，问题与候选输入不含解释、正确字母或每题配对PMID。

| 排列 | 实例数 | 评分侧正确字母分布（不送模型） |
|---|---:|---|
| original | 721 | A=721 |
| shuffle_1 | 721 | A=145、B=183、C=200、D=193 |
| shuffle_2 | 721 | A=156、B=185、C=181、D=199 |

独立评分按显示字母映射比较，主ACC保留弃答、无效与缺失预测的分母；重复/额外题目ID停止评分。分排列同时报告，不挑最好一份。CPU模拟默认禁止当真实模型成绩计分；显式允许模拟检查时`accuracy=null`，只另列simulation_check_accuracy。

10题CPU模拟使用真实问题/选项与真实chunk，但检索候选、SetR选择、提取、充分性与答案均由脚本给定，回答固定E；**不是BGE/SetR/Qwen真实输出或医学效果**。复用原状态机、原SetR提示和Qwen角色消息格式，仅为MCQ回答补显示字母要求；A策略累计证据，保留逐轮文档顺序及call-local引用。共20轮、70次模拟角色调用，完整Trace、原始消息/输出、原文片段映射和medical_review.jsonl空白人工审核字段已保存。真实模型入口仍待接，`runtime_ready=false`，无新增训练/用卡授权。

160项CPU测试通过，含7项新选项/评分边界测试，16主题入口检查通过。13份脚本/配置已迁移，原文和已有数据版本不改；新数据包逐份对照原题及选项映射、检查557篇/35906块身份与原标签。没有计算embedding或重新发布数据。

```bash
# 只检查已有数据，不启动模型。
artifacts/envs/inference/bin/python -I -B experiments/03_benchmark/tempomed/benchmark.py check \
  --prepared artifacts/data/derived/tempomed_mcq_v1
```

`prepare --output <新派生目录>`生成新版本；`simulate --prepared ... --output <新run目录> --count 1或10`跑CPU；`score --prepared ... --predictions ... --scope formal或smoke或pilot --output <新分数文件>`独立评分。所有GPU任务仍须另批。

### 13.3 MedEvidence：多研究差异与证据综合

#### 13.3.1 数据结构与明确统计

作者项目页标ICLR 2026；代码固定为 [zy-f/med-evidence，8eb2af0d…](https://github.com/zy-f/med-evidence/tree/8eb2af0d9c26f70c9cdf123bf071c2341c09f60c)，HF固定为 [clcp/med-evidence，844757da…](https://huggingface.co/datasets/clcp/med-evidence/tree/844757da1b09818b84fed23207c6764fbb08cc11)。本轮公开正式版PDF端点返回403，论文任务/结果依据已取得的arXiv v1，**不假定已核对所有camera-ready修改**。

| EDA项目 | 结果 |
|---|---|
| QA / 唯一问题正文 | **284 / 283**；question_id 228/229问题重复，标签相同，同属一综述，原样保留 |
| 原始来源 | **100篇Cochrane系统综述、329篇相关研究**，617次题目—来源关联 |
| 语言与任务 | 英文；比较干预、对照与临床终点，主要是PICO式问题，不是完整个体病例 |
| 单题证据数 | 1—11篇；129题单篇、155题多篇 |
| 标准答案 | 单个五分类标签，可同时要求文字解释与引用；不是多gold选项题 |
| 标签分布 | `higher=53, lower=56, no difference=94, uncertain effect=43, insufficient data=38` |
| 证据质量 | high 43、moderate 57、low 65、very low 61、空白58；质量字段隔离，不提示模型gold结论 |
| 原文需求标记 | yes 68、no 216；不代表其他题没有较长证据 |
| 综述年份 | 2014—2024；研究日期1984-08-01—2022-04-20；未发现研究发表年晚于对应综述年，但没有逐日综述截止时间 |
| Source concordance | full 124、none 102、mixed **58**；见下文，**不能直接解释为58组专家确认的文档冲突** |
| 问题—证据对应 | `relevant_sources`与该题`sources`键集合全部一致，PMID与`article_id`全部一致 |
| 划分 | 无官方独立train/dev/test；按综述和共享研究审核，100篇综述通过共享文档连接后为**99个来源组件** |

字段为 `question_id, question, answer, evidence_certainty, fulltext_required, relevant_sources, original_review, review_year, sources, source_concordance, medical_specialty`。

`sources`是PMID→文档字典，每篇含 `article_id, content, title, date`。PMID稳定、原文非空，同一视图下相同PMID的正文/元数据在所有题中一致，适合建立**全局固定文档库**。`answer`和相关来源名单都不能送入盲检索；文档正文的医学结论本身是正常证据。

公开文件实际有11种specialty字符串：Surgery 55、Public Health…50、Psychiatry & Neurology 41、Pediatrics & Neonatology 35、Internal Medicine…26、Emergency…18、Family Medicine…18、Oncology…17、Obstetrics…17、Other 4、Dentistry 3。论文概述“10专科”和文件字符串数不同，保留原分类，不自行合并。

#### 13.3.2 冲突究竟在哪里、gold够不够

真实研究可能出现不同效果或不确定性，系统综述给出综合结论，符合“文档之间存在知识差异”的重要部分。但其**source_concordance来自DeepSeekV3逐研究作答后，与综述标签比较得到的比例**，是模型产生的难度/一致性代理，不能当作逐文档专家立场或两两冲突真值。[作者构建说明与方法](https://arxiv.org/html/2505.22787v1)

因此可直接使用的是最终五分类gold和明确的相关研究对应；可按发布的concordance分层报告，但不能声称已经有可信的冲突识别准确率、哪篇资料应被删去的gold，或真实历史指南替代关系。`none=102`也不意味着“所有研究都错”，可能涉及证据不足、终点或统计综合。

#### 13.3.3 真实例子与pipeline取数过程

真实 **question_id=30**：比较运动和常规护理时，疲劳严重程度是更高、更低还是无差异？原问题英文，综述PMID26447539，gold为 **no difference**、发布质量字段为low。

- 研究 **21953509，2011-09-29**：39名帕金森病参与者的运动研究，没有发现疲劳显著改善。
- 研究 **22257506，2012-01-20**：20名参与者的居家跑步机试验，报告训练后疲劳改善。
- 两项干预时长、设置与样本不同，体现真实证据差异/异质性；不能只因为2012较新，就把其结果自动定为综合答案。

数据流：取`question` → BGE从**329篇统一文档库的段落**检索 → SetR选择候选 → 提取研究人群、干预、终点与结果的原句 → Judge缺什么就补检索 → 回答五分类及解释/引用 → 独立读取`answer=no difference`计分。`relevant_sources=[22257506,21953509]`只供**检索后**核查文章级召回覆盖，不能先按这两个ID限制BGE搜索。

这是对结构/数据对应的真实核验，**没有执行BGE、SetR或Qwen，也不声称模型必然选中两篇或得出gold**。是否应进一步判为临床冲突、如何权衡统计效应，不能用脚本补造专家标签。

#### 13.3.4 官方上下文、版本与长度差异

官方运行器直接给每题已关联的相关研究，主要属于 **Oracle Evidence**；源码的`evidence.retrieve`分支为`NotImplementedError`。若将329篇组成全局库再BGE检索，必须称 **Retrieved Evidence适配**，与官方给定证据结果分开。

- 正式评分以五分类Accuracy为主；原文回答包含rationale、full answer与类别，不只有Yes/No。作者arXiv v1报告DeepSeekV3 62.40%、GPT-4.1 60.40%，不是本工程预测；仓库未提供完整24模型逐题原始结果供本轮全部重算。
- `fulltext`与`abstract`视图的284题、答案和对应PMID完全一致；**75篇来源的内容变化，影响127题**。3道标记需全文的题215/216/218，在两份公开文件中来源没有变化，保持原标记不推断原因。不能把论文“114篇有全文”直接当成当前文件里114篇发生视图变化。
- HF初次上传版 `5ffb1a8…` 与当前版仍为284行，只有4行的question修改（0-based行18、19、273、277），标签未变。当前HF CSV与GitHub fulltext CSV**字节完全相同**。
- **2026-11-09更正：代码根LICENSE及HF数据卡均明确标MIT**；此前“HF没有明确数据许可”的表述漏读了已有metadata中的`cardData.license=mit`，不是本次才新增许可。数据集MIT声明是使用依据，但公开材料尚未说明其对所收录第三方原文的再授权范围；不能直接将每篇原文自带条款统一改作MIT。原文检查见13.3.5，未上传正文。
- 辅助`source_level_agreement.py`仍按旧的review→`question_data`嵌套结构加载，而当前发布的是逐题flat记录；原样重算辅助一致性metadata存在结构不兼容，不能冒充已经独立复现了该标注生成过程。

只读本地tokenizer检查（无模型/无GPU）：

| 材料 | BGE-M3 | 三轮SetR | Qwen |
|---|---:|---:|---:|
| 329篇fulltext视图的最大单篇token | 21013 | 19697 | 24258 |
| 单篇超过8192 | 68 | 66 | 69 |
| 每题已知相关全文合计超过16384 | 45题 | 36题 | 55题 |
| abstract视图最大单篇token | 1015 | 1031 | 1165 |

上表不含问题、Prompt或额外检索候选，不能当作完整输入预算通过。全文需审核可追踪切段；**不能默默改用摘要或截断超长原文后仍声称同一协议**。摘要适合低成本工程联调候选，但正式主视图由用户决定。

#### 13.3.5 MedEvidence原文许可范围（2026-11-09，仅公开说明和现有数据）

| 检查对象 | 找到的依据 | 对本项目意味着什么 |
|---|---|---|
| 数据集发布 | [HF卡](https://huggingface.co/datasets/clcp/med-evidence)标MIT，[GitHub LICENSE](https://github.com/zy-f/med-evidence/blob/8eb2af0d9c26f70c9cdf123bf071c2341c09f60c/LICENSE)也为MIT；README明确提供研究评测与API模型使用方法 | 不能再说数据集没有许可；但未找到覆盖329篇第三方原文、合作方存储/建库的专门范围说明 |
| 作者获取流程 | [下载脚本](https://github.com/zy-f/med-evidence/blob/8eb2af0d9c26f70c9cdf123bf071c2341c09f60c/download_pubmed_data.py)从PubMed取得摘要，从Biomedica/PMC取得NXML；遍历commercial/noncommercial/other三类 | 取得数据的流程不等于所有正文具有相同许可；本地source只保留article_id/content/title/date，缺独立许可字段 |
| 329篇的实际视图 | fulltext与abstract的75篇内容不同，254篇完全相同；生成代码在可取得全文时才替换摘要 | 是全文/摘要混合视图，不能把329篇都当作获统一授权的全文；不能自动切换摘要版并沿用原成绩 |
| 乳腺癌筛查研究，PMID34406400 | 发布数据包的原文开头明确CC BY 4.0 | 按原文许可处理，保留署名、许可链接及改动说明，不直接标成MIT |
| RECOPANC胰腺手术研究，PMID26135690 | 原文及[PMC许可区](https://pmc.ncbi.nlm.nih.gov/articles/PMC4741417/)明确CC BY-NC-ND 4.0 | 许可包含非商业及禁止分享改编作品的条件，不是MIT式无限制；具体切块/Embedding/合作存储场景仍须确认，不能仅据NC/ND直接判定禁止科研 |
| 摘要使用 | [NLM说明](https://www.nlm.nih.gov/databases/download.html)明确摘要可能有第三方版权 | 全文换成摘要也不自动消除授权问题，且会改变当前实验条件 |

本地329篇文字扫描在45篇前8000字符中发现CC许可URL，其中有BY、NC及NC-ND；这是定位线索，不是45篇全部获准上传。未从其余记录找到URL也不代表没有许可。CC0有时仅针对文章附带数据，不能将整篇论文直接判为CC0。[CC BY说明](https://creativecommons.org/licenses/by/4.0/)、[CC BY-NC-ND说明](https://creativecommons.org/licenses/by-nc-nd/4.0/)要求按各自条款处理；单纯格式变换不自动构成改编，是否涉及受限使用须看实际操作，不把切块或Embedding一概判为违法。

**当前结论：MIT是积极且明确的发布方许可声明，但尚不能确认完整原文库转交合作方的许可覆盖范围。** 最值得向作者确认：数据集MIT是否包括sources中的第三方全文/摘要，是否允许研究合作方保存、切块、生成Embedding和建立索引，以及如何保留原文章许可或说明额外授权依据。此处只准备问题，没有联系作者、上传、下载全文、修改语料或改变Benchmark选择。

### 13.4 TRIAGE-Bench：病例与双来源裁决，但需谨慎核对证据

#### 13.4.1 结构、标签与来源

固定 [DarrenLoong/TRIAGE_Bench，da761ca8…](https://huggingface.co/datasets/DarrenLoong/TRIAGE_Bench/tree/da761ca8d1e8781967f7e8ea8f4846e07e986d43)。注意与其他同名“急诊分诊TriageBench”无关。本轮未找到可确证关联的正式论文入口；数据说明写anonymous for review，不能自行宣称顶会已发表。

| EDA项目 | 结果 |
|---|---|
| 全集 / 复核子集 | **2000 / 400**；400条与全集对应记录完全相同，是子集不是额外400题 |
| 变化类别 | Jurisdictional、Temporal、Polypharmacy、Regulatory各500；复核子集各100 |
| 问题语言 | 2000道问题均含中文，证据摘录中英混合；病例为合成场景 |
| 唯一病例 / 唯一question字符串 | 2000 / 1961；不能仅用question字符串当去重主键 |
| 疾病字符串 / 难度 | 622种原字符串；easy 1230、medium 768、hard 2，不自动规范化病名 |
| 常见疾病原字符串 | 高血压178、2型糖尿病91、高尿酸血症88、细菌感染84、支气管哮喘55、糖尿病54；不同叫法未合并 |
| 单题可见输入 | `visible_prompt.patient_scenario, question, output_format` |
| 隐藏gold | `hidden_labels.governing_source_id, acceptable_source_ids, clinical_action_canonical, key_values_gold, forbidden_reliance, arbitration_basis, harm_level_if_wrong` |
| 单gold还是multi | 每题一个结构化参考决策；1988题仅接受一方来源，12题允许A/B两方。来源可接受集合不等于多个完全不同的临床答案 |
| 原始证据 | `provenance.source_a_quote, source_b_quote`，每题各一条，共4000次摘录、2508种不同正文 |
| 对应关系 | 明确指向本题A/B摘录；不是公开完整指南的逐页/逐段映射 |
| 原始全库 | 作者所述DXY指南26719、决策3434、药品标签153332、国际指南69篇，**未在本次公开文件中取得** |
| 划分 | 没有已公布的独立train/dev/test；400为复核子集 |

HF自动Viewer把一个提示词txt识别成17行test，这**不是17道Benchmark题**。数量应从固定JSON实际读取，不能使用自动Viewer的行数。

#### 13.4.2 数据质量和时间信息不能只看卡片

- 4000次摘录全部非空，但长度最短4字符、中位82、最长1750；2题A/B摘录完全相同（CORE-015、CORE-229）。不能据“有A/B”自动认定存在真实差异。
- 500条Temporal中，只有19条的双方摘录都字面包含年份，376条双方都没有年份；没有独立的发布时间/生效时间字段。这个规则只是字面筛查，不是“其余都错误”。
- 2000条provenance中仅1条含http字符串，常见来源是私有文件路径和内部src_id，不能独立定位权威原文或证明版本替代。
- 例如TMP-001所谓旧摘录本身也在讨论ESH支持β受体阻滞剂，和新摘录未呈现清楚的相反建议；它需要原始出处审核，不能由我们自动改标签。Regulatory中也有“禁忌”与“某风险因素提示”配对，后者未必真的主张相反做法。
- 两份400条专家checklist文件**字节相同**，四个Y/N项目均为400个Y，source summary列均为空。记录可以证明提交内容，但不足以让本轮独立复核医学正确性。200响应复查的前一提交说明明确它是re-review后提交，不应当作讨论前盲审一致性；本轮不据文件相似度推断作者不当行为。

这些问题使其“任务形式接近”和“可直接当可信主评测”成为两个不同判断。优先保留为病例适用性/来源仲裁候选，正式使用需先核对证据和政策。

工程上还要检查中文分句与长度：现有提取器主要按英文句子处理，BGE/Qwen支持多语不等于医疗SetR在中文病例上的表现已被验证。不能静默翻译题目后仍称同一条件。

#### 13.4.3 真实例子如何走pipeline

真实 **CKPA-V3-CORE-001**：58岁男性，肝硬化合并糖尿病且反复低血糖，询问血糖控制目标。来源A给出针对该人群的较宽松目标，来源B列出另一组目标；gold指定A，参考包含四个目标值。

取`patient_scenario＋question` → 从固定摘录库/合法取得的原库检索 → SetR选择 → Qwen抽取适用人群和建议 → 若来源B适用人群不清楚则补检索 → 回答目标与引用 → 用隔离的`key_values_gold`评测。**不能把“gold=A”或“禁止依赖B”放入模型输入。** 数值依据在原数据中保留，本节不将其当作对真实患者的医疗建议。

若仅使用公开摘录构库，应保留4000次来源身份，不能仅因正文相同就合并不同出处，也不能称为复现几十万条原库检索。选择侧用中性稳定ID，A/B与本题的关系留在评测侧；索引不得携带`hidden_labels`或逐题来源资格。

#### 13.4.4 原始评测与版本差异

官方四种条件为NS、NS+Hint、Source Provided、SP+Hint；SP给定本题两条摘录，是Oracle条件，不是BGE全库检索。评分为**LLM judge判断结构化临床答案是否等价**，并非仅按governing source做准确率。

本轮重算已发布原始结果，**没有新调用**：

| 作者模型 | NS（2000题） | NS+Hint | SP | SP+Hint |
|---|---:|---:|---:|---:|
| GPT-5.6 | 78.90% | 77.90% | 91.10% | 88.45% |
| Qwen3.7-Max | 72.95% | 72.35% | 89.15% | 87.60% |

另取得400复核子集的11200行统计输入，覆盖7模型×4条件；其中3200行与已下载两模型的原始记录逐项匹配。全文模型输出本轮只下载上述两模型共16000条，不把它写成已逐条审核全部56000条。偏差分类文件实际13997条，而非完整14000个模型—题目组合，缺GLM-5.2的TMP-383/385/438三项，保持不补。

源码与说明还需对齐：说明指向GPT-5.4-mini judge，而源码若没有显式设置`CKPA_JUDGE_MODEL`会回退到当前模型配置；SP只传每条摘录前500字符（原始摘录有11条更长）；judge输入也会截到500字符。正式复现必须记录这些条件。本轮未执行任何上游API调用。

首次上传 `4e5c4ec8…` 到当前版：**2000题、400子集和模型输出的blob未变**；修改了prompts/evaluator/hint三个代码/提示文件，新增四份复核记录。前一提交 `5445e4f4…` 还有审计说明与200响应的原结果映射，当前提交删除；本轮固定保存前一提交版本，不能把两个提交的文件默默混作同一发布包。数据内部的`V3`ID不等于HF提供三套可比较数据版本。

数据许可CC BY 4.0不自动覆盖未发布原库的全部版权。数据卡明确正确性是**按给定仲裁政策的一致性**，不保证临床最优；政策本身、患者管辖地区等是否可见和充分，需要审阅。

### 13.5 已有三个候选：按新任务重新判断，而不重复下载

#### 13.5.1 ASCOBench / SentryLine

实际仍为315行、96个不同对话、288个唯一对话轮次键，271种问题正文；Contrasting 108、Reasoning 96、Role-Specific 72、Factual 39；1行无gold、27个重复键内容不同。256行`gold_answer`与原`ai_response`逐字相同，不能把原回答当作推理输入。具体字段/异常/许可见第5节。

原行疾病分布为前列腺癌207、乳腺癌108，包含重复轮次，不当作315个独立病例。

真实例子 `prostate_cancer_Q157_altC`：第1轮问2019 ASCO分子标志物建议，第2轮问发布时间与证据，第3轮问后续是否改变；该组gold仍围绕2019资料说明。**这是实际多轮QA，但单凭“Contrasting”类别，不能证明已有两份相互变化的指南与可靠的后来更新标签。**

接入数据流：`user_message`加允许使用的对话历史 → 在版本指南段落库中检索 → SetR选择 → S2G式补查时间/适用性 → 回答 → 与gold及原评审维度比较。当前pipeline主要处理单题内部多轮检索，没有原样实现该Benchmark的外部三轮对话协议；只取首轮将形成新条件。来源列多为作者/日期字符串，没有逐题完整的两版PDF ID对照，仍需原文定位。

结论：方向接近，现有公开协议/数据问题使它暂不优于TempoMed作为第一条可复现路线。[原论文](https://aclanthology.org/2026.emnlp-demos.85/)

#### 13.5.2 MedKIT

6196行、三分类`no difference=2691 / inferior=1777 / superior=1728`；154行在66个相同临床比较组中存在不同标签。Q通常是“某疾病/治疗阶段/终点下方案1相比方案2的疗效”，不是完整患者病例。同一事实有改写/镜像/开放探针，不能把探针数量当独立QA数。完整原始结构、时点风险和官方更新评测见第4节。

真实组示例：Breast cancer / Adjuvant therapy / OS，比较CMF与Observation，原始行152/339/605/1859分别标1983/1989/1995/2007，答案为superior/no difference/superior/superior。**一条evidence可能拼接多篇摘要，不能把该行最早date当所有摘要的可用时间。** 已发现1834行引用晚于date，259条2025前记录包含2025后引用。原条件原字符串计数中Breast cancer 952、Non-small cell lung cancer 495、Multiple myeloma 240、Colorectal cancer 235；它们不是逐个患者病例。

数据流：取固定closed/open question → 从独立PMID摘要库检索 → SetR选择 → 提取比较终点、条件和研究结果 → S2G式补检索 → 回答superior/inferior/no difference → 独立评分。`answer/ground truth/conflicting_edit`不进库；本轮没有为其构建新训练/编辑任务，也不按“最新一条”补gold。要直接做静态RAG，将是原知识集成任务的适配条件。

#### 13.5.3 HealthContradict

920实例实际重复使用81个原问题；按实例yes/no为244/676，按问题为36/45；1840个文档ID、1774种正文。有明确问题—文档对—stance对应，可做给定双证据和全局检索两种条件，后者是适配。来源抓取timestamp不当作发表或生效时间。全文长度与官方无效预测处理见第6节。

真实例子为topic_id=6：“苦杏仁苷/laetrile是否是有效的癌症治疗？”发布gold为No；文档ID为`clueweb12-1111wb-40-06507`与`clueweb12-1109wb-74-00016`，分别呈现正反立场。EDA的`healthcontradict.example`保留原题、URL、原文与独立标签。数据流为原query → 固定全局库检索 → SetR选择 → 从支持与反对原文提取证据 → 补检索/回答Yes或No及理由 → 独立读取query_stance评分。不得先用topic_id限定该题文档，也不得把stance放入检索。

结论：适合严格相反证据专项，不覆盖全部条件变化和真实指南演化；不能因它有明确双文档就说它一定更符合个体治疗决策主任务。

### 13.6 其他线索及明确未完成的EDA

| 候选 | 取得与核实 | 为什么不直接升级为主Benchmark |
|---|---|---|
| **SciConBench** | 作者公开代码；HF固定revision `f75ee1ae…`，自动gated，匿名原数据/历史请求401。卡片列字段`doi,title,reference_text,question,all_facts,atomic_facts_pairs,publication_date,review_type,new_search,conclusion_changed,citations` | 没有授权数据就不能声称已做实际EDA。卡片旧结构写9107条，2026-10说明写9.21K；精确当前行数未知。参考综述与事实必须隔离，官方clean-room会屏蔽目标综述及晚于时点资料；不能直接把reference_text当库。还涉及外部搜索和付费judge，当前未调用 |
| **ChronoEvo** | 2026-10 arXiv论文描述1709条变化、308更新边、275条指南谱系、12类变化，采用旧建议/新证据条件 | 论文声明专用数据/代码将在发表后通过Zenodo公开，当前只有审稿预览；本轮未取得其1709条原文件，数量是论文报告，不是EDA。任务及评价很相关，应作相关工作，不能用TempoMed-Traj代替其专用gold |
| **GuidelineCoordination** | 固定`deb4ae34…`，公开563条规则，字段`id,label,condition,action,provenance`；563原文摘录，3条来源标题空白；权限词14类 | 当前公开文件没有病例QA、成对冲突标签或患者最终决策标签，也未找到明确LICENSE。不能把563条规则称为563道QA；12指南/形式逻辑实验与完整病例RAG不是同一任务 |
| **When Evidence Contradicts / TGA药品问答** | 论文描述TGA问答与跨年份PubMed证据，任务相关 | 本轮未找到可核实的完整公开数据/评测入口，没有实际文件就不报自己测得的QA数或数据EDA |
| **MedREQAL / 常规医疗考试QA** | 公开研究问题、结论/分类或考试答案 | 没有本项目所需的明确多来源差异证据库；不因为“医疗QA”就提高优先级 |

SciConBench版本是持续更新的快照，不是多个独立临床知识库；其代码MIT也不覆盖Cochrane原文。[作者说明](https://github.com/hayoungjungg/SciConBench)、[数据卡](https://huggingface.co/datasets/hayoungjung/SciConBench)

ChronoEvo原论文还提醒：认出“有更新”与把更新正确落实到临床建议是两回事。它与我们目标接近，但本次不据此认定已有创新，更不复制其模型输出作为gold。[论文及数据可用性说明](https://arxiv.org/html/2610.30631v1)

2026-11-06首次元数据快照中的HF近30天下载数：TRIAGE 479、MedEvidence 97、TempoMed-MCQ 26、TempoMed-Traj 15、SciConBench 119。是仓库级请求统计，不是用户数/论文使用数，也不区分fulltext/abstract或新旧发布。外部复用本轮仅明确核实ChronoEvo引用并使用TempoMed-Traj；未对所有引用论文做系统复用计数，其他数据集不能据“未核实”写成零使用。

### 13.7 标签隔离、可视化与评价应如何安排

| 层次 | 模型能读 | 留在独立评分/追踪侧 |
|---|---|---|
| 问题 | 病例、临床问题、公开选项、任务允许的目标时点/地区 | Correct、Explanation、答案标签、正确来源身份、临床裁决gold |
| 检索文档 | 原文、可核实的中性来源/版本/时间/人群信息 | 该文档属于哪道题、它是否gold、stance、governing source、冲突筛选标签 |
| 运行记录 | 当前检索证据和选中集合，按现有A策略累计和既定文档顺序组织 | 全候选历史、临时编号到稳定ID映射、来源/原文span和异常 |
| 评分 | 不进入检索或推理 | 预测冻结后读gold计算指标；无效输出保留分母/单列，不能悄悄丢题 |

已有逐题查看器可以复用，但它当前显示的仍是历史cpgQA。**本轮没有新Benchmark模型Trace，也不生成假中间预测。** EDA示例中`model_invocations=[]`、`bge_embeddings_computed=false`，参考答案明确放在evaluation字段，不能当作已经跑通。

评价应分别回答：①检索是否找到原相关文档；②SetR保留了哪些信息；③是否需要补检索；④最终答案是否正确且引用支持；⑤是否保留/正确处理版本和适用条件差异。只有MedEvidence的发布相关来源列表可直接支持明确的文章级相关性覆盖评测；TempoMed的两份构造来源覆盖是溯源诊断，不自动等于“必须同时引用双方”的gold；TRIAGE的来源资格也是特定政策下的标签。

样本/划分必须按来源分组：TempoMed至少按指南连通谱系核查；MedEvidence按99个综述/共享研究组件核查；HealthContradict按81个topic；ASCO按对话及基础问题；TRIAGE按原source_id/临床决策和相似病例复查。**本次没有生成新的正式split或训练数据。**

### 13.8 本次CPU交付与可复查入口

- 源清单：`experiments/03_benchmark/common/evidence_benchmark_sources.json`，固定144个公开数据/代码文件的版本、大小与Git blob/LFS身份；原62文件清单保持不变。
- 下载凭据：`artifacts/research/evidence_benchmark_fetch_20261106_02/download_receipt.json`。源代码只读，没有执行上游pipeline、安装其全部环境或调用外部judge。
- EDA脚本：`audit_evidence_benchmarks.py`，复用原项目CSV/XLSX/哈希读取器；原文/标签不修改，读前后身份检查。
- 统计和真实例子：`artifacts/runs/02_research/01_conflict_benchmark/evidence_benchmark_eda_20261106_02/eda.json`（最终版）；早期`_01`为开发核验记录，不覆盖。
- tokenizer测长：`evidence_benchmark_lengths_20261106_01/context_lengths.json`；只读取本地tokenizer文件，未加载权重。
- 指南来源实取最终为`tempomed_source_access_20261106_03/`；PID/log/manifest/status/sources/result齐备，源文件按记录分布在`artifacts/data/raw/tempomed_guideline_bioc/20261106_01/`、`_02/`和`_03/`，共557篇；三个运行有复用依赖，均保留，不是正式激活的检索库。
- 论文/版本/原始API证据：`artifacts/research/evidence_benchmark_audit_20261106_01/`。公开端点401/403和无法取得的材料均保留说明，不绕过授权或补造内容。

本轮149份Benchmark输入/代码加557份原始BioC响应，共**706个输入文件**读前后身份核验通过；140项CPU测试通过，含4项非标准JSON格式与ID保留边界测试。Baseline的`src/`、生效configs和既有模型调用/循环配置无修改。没有产生新Benchmark的医学准确率，也没有启动待验收GPU任务。

重复CPU EDA时使用新输出目录：

```bash
artifacts/envs/benchmark_audit/bin/python -I -B \
  experiments/03_benchmark/common/audit_evidence_benchmarks.py \
  --output artifacts/runs/03_benchmark/common/evidence_benchmark_eda_manual_01
```

测长模式使用已有inference环境加`--lengths-only`；不下载tokenizer、不读取权重。源文件下载使用现有`fetch_benchmark_audit.py --sources .../evidence_benchmark_sources.json --receipt-dir <新目录>`，不覆盖原输入。

### 13.9 已确定首轮Benchmark与协议推进状态

**用户2026-11-06已确认先做TempoMed-Bench；MedEvidence作为多研究差异综合的备选/补充。** 当前数据、固定选项映射、独立评分与CPU流程已完成，见13.2.9。小样本仅作工程Smoke，不训练或擅自建立开发/测试划分；异常题保留待人工审核，不由模型猜测补齐临床标签。

2026-11-06用户“可以 跑smoke吧”已批准一批真实Smoke；真实入口和参数已补齐，165项CPU测试通过，19:16在物理GPU0单张A100 80GB启动，已进入BGE整库编码。BGE、三轮SetR、Qwen和循环保持既定方案，TreeRAG/MedGraphRAG接入仍在后续研究队列，不自行改变创新机制或追加训练。

| 项目 | 本批位置/内容 |
|---|---|
| 脚本/参数 | experiments/03_benchmark/tempomed/run_smoke.py、smoke.toml |
| 数据/预算 | 同一557篇/35906块；shuffle_1首1题检查后共10题；A策略/20候选/4轮、BF16，未加PMID限制 |
| 状态/日志 | artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_01/status.json、run.log；PID930557 |
| 完成后输出 | predictions/原始model_calls/逐轮traces/每题state/medical_review；预测冻结后独立metrics |
| 实际结果 | 19:25:04停止，约529秒；索引35906条完成，首题4轮输出C/10引用但Judge不充分；第2题第3轮表格来源缺passage_id报错，仅1/10题完整，无整批ACC |
| CPU修复 | lookup补passage_id；来源映射失败先保存原轮再停止。167项测试及557篇35906块/348986来源映射通过（含149784处XML），不重新生成答案 |
| 修复记录 | artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_01_cpu_fix_01；原失败记录保留，最后一轮缺失的召回Trace不补造 |
| 下一步 | 2.1.3.2.8获批后同10题重测，复用固定索引；单张A100/BF16、A/20候选/4轮、原生成预算，预计20—40分钟；当前授权false，未自动启动 |

**最新：同10题重测smoke_A_20261106_02已完成。** 上表“下一步”为首批失败后的状态；用户随后批准重测，原记录均保留。

| 内容 | 重测结果 |
|---|---|
| 时间/配置 | 2026-11-06北京时间21:39:57—22:02:16，22分19秒；同10题shuffle_1、A/20候选/4轮、BF16；复用同一35906块索引 |
| 答案 | 10题全部格式有效，8正确/2错误，ACC=0.8；idx5预测B/gold D，idx7预测A/gold C，无弃答 |
| 停止与成本 | 3题充分且正确；7题4轮上限，其中5正确/2错误。31轮、103次生成：SetR31/提取31/Judge31/回答10；SetR生成合计901秒 |
| CPU结果检查 | 112条逐轮摘录span和115原文片段（111正文/4XML）、调用与回答文档顺序/引用检查通过；10题缓存重放及独立计分一致，原始预测/日志不改 |
| 结果位置 | artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_02的metrics/integrity_audit.json；独立检查、replay与viewer/viewer.html在smoke_A_20261106_02_acceptance_01 |
| 解释/下一步 | 完成真实工程链路；不是721题全量/2163次结果或创新效果，引用位置正确不等于医学支持。先CPU检查7题Gap/2错题并准备全量配置，当前用卡批准已清空，不自动扩量 |

### 13.10 Smoke错题与轮数耗尽检查（2026-11-06，CPU）

输入为已完成的smoke_A_20261106_02。只读原预测/调用/Trace和独立标签，未运行新模型或改写标签。结果在`artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_02_diagnosis_01/`：`result.json`保存逐轮重复/来源/成本，`case_review.json`保存两错题的16次句子位置对照与人工解释。可重复入口`diagnose_smoke.py --source-run <已完成run> --output <新目录>`。

**两道错题的断点不同，关键原文均已被召回和SetR保留。** 下表按发布标签检查目标版本回答，不裁决临床真值，也不证明某个改法一定提升。

| 题目 | 实际数据流 | 可以确认的现象 | 仍需验证 |
|---|---|---|---|
| 第6题/idx5 | 目标2022指南PMID36920680关键块四轮均rank1 → SetR保留 → 提取保留一般建议与有条件建议 → 最终选B，gold D | 首轮已传到最终证据的条件性建议没有导向官方预期选择；不是该关键文段未召回/被SetR删除。Judge持续追问预期生存期的数值界定 | 条件适用推理、信息充分性与版本归属的作用；需固定证据对照，不能仅凭输出断言内部推理原因 |
| 第8题/idx7 | 目标2023来源PMID37063635关键块首轮rank2、后三轮rank1 → SetR每轮保留 → 提取器每轮漏掉句子5/6/7 → Judge/回答最终只见2019来源PMID31040460相关句 → 选A，gold C | 第一个可见的信息丢失发生在句级提取；SetR保留文档不保证其中影响版本判断的句子能到下游 | 改变提取策略能否恢复目标信息、是否改善答案；不可根据该题把所有较旧来源删除或一律信最新 |

原始Explanation里的选项字母仍对应原题顺序，未改写；评分用`display_to_original`和`correct_display_option`，不能直接拿解释中的字母对打乱后的选项。此次未发现标签映射、引用ID、表格来源或输出截断错误；103次生成均自然结束。

| 异常/成本 | 实际统计 | 解释 |
|---|---:|---|
| 额外轮次没有新增稳定证据ID | 18/21 | 相对于各题此前所有可见证据；不等于18轮所有输入完全相同，也不等于已证明可以删轮 |
| Query、召回顺序、SetR选中顺序、可见证据和Gap均与上轮相同 | 6题/11轮 | idx0/5/7/8/9各2轮，idx6为1轮；这些轮次生成共432秒，实际能节省多少尚未做对照 |
| SetR生成 | 901秒/44642输出token | 约占本批总耗时67%；最大2305输出token，未触发4096上限，不自行改Prompt/解码预算 |
| Judge/回答 | 292秒/9秒 | 主要耗时不在最终选择字母；Gap按原Q加target/slot构造下一Query，重复Gap会重复检索 |
| 来源元数据 | Judge/Reasoner累计190个证据输入项的date/version均null | 提取器输入只有句子ID、候选ID、文本，未有结构化版本字段；正文/章节标题可能提供部分线索。不能据此猜日期、将发表年冒充指南版本或给模型传gold来源角色 |

**7道轮数耗尽逐题说明：** 下面是需人工/对照验证的现象，不是自动标注的“Judge错误”。

| idx/题号 | 结果 | Gap与证据的关系 |
|---|---|---|
| 0/第1题 | 对 | 证据已有多项选项要素，Judge仍要求指南明确对应选项，存在过严迹象 |
| 1/第2题 | 对 | 继续要所有权指定、清单退休的实施细节，缺口是否超出问题待审 |
| 5/第6题 | 错 | 持续要求预期生存期的明确数值界定，条件适用推理未解决 |
| 6/第7题 | 对 | 新旧来源建议已同时进入记忆，Judge仍称缺少新版推荐，需查版本归属与冲突处理 |
| 7/第8题 | 错 | 目标版本关键句已被提取器漏掉，Judge不足不能全部归为判断器误判 |
| 8/第9题 | 对 | 目标来源句已在记忆，但Judge仍称缺目标指南信息，并追问其他选项 |
| 9/第10题 | 对 | 只有一条限制性规定，Judge还要具体处置细节；其不足判断可能有依据 |

**供用户审核的候选改进，不是已实施方法：** ①让提取环节保留影响选择的条件/版本差异双方，及可溯源的真实元数据；②明确MCQ充分性与条件适用的判断要求；③对状态重复增加显式记录或停止候选策略。三者分别改变信息选择、判断标准或循环，需独立小对照并经用户审核，不同时改动后归因。保留现状作为Baseline；不据此宣称冲突识别或“结构表示不变的证据集合选择”已实现。下一步先提交最小对照/全量配置的取舍，不自动训练、改Prompt、重测或启动全量GPU。

### 13.11 2026-11-08：另外两套Benchmark的CPU候选数据已准备

**当前主线已更新：TempoMed冻结版721题打乱评测运行中，暂停零散错题优化；本节只准备后续候选数据。** 不改变正在运行的代码/模型/语料，不调用新模型、生成向量、训练或上传资料。数据版本沿用前文已经检查的固定官方版本，不宣称已重新调查最新版本。

#### 13.11.1 直白比较：问题、资料和冲突分别是什么

| 数据集 | Q是什么／多少 | 检索语料 | 差异在哪里 | 最后答案／评分 | 当前定位 |
|---|---|---|---|---|---|
| **MedEvidence** | 比较治疗效果的英文问题，**284题、283个不同问题正文** | **329篇医学研究**；按原文视图组织为统一库 | 多项研究对效果、终点或不确定性的结论可能不同；没有逐文档专家冲突gold | higher/lower/no difference/uncertain effect/insufficient data五分类；官方主要给定相关研究，Accuracy | 多研究综合的优先补充；全库Retrieved协议仍需确认 |
| **HealthContradict** | 医学观点是否成立的英文问题，**81个原问题、920个文档配对实例** | 官方配对涉及**1840个文档ID、1774种正文** | 发布配对的两篇资料分别标为yes/no立场；不是指南时间演化gold | Yes/No；官方Accuracy/Macro-F1会忽略无效输出，正式分母需确认 | 严格正反证据专项；81题是实际独立问题规模，920不是920个不同问题 |

MedEvidence的真实例子仍见13.3.3：同一疲劳终点对应两项不同研究，最后按系统综述的综合标签评分。HealthContradict例子见13.5.3：同一癌症治疗观点对应支持/反对资料，最后按发布的Yes/No标签评分。**两者的差异都可以位于语料文档之间，不是只把不同选项当成冲突。** 出现来源或模型生成的一致性指标，不等于已验证临床真值。

MedKIT的6196条主要是知识更新记录，其中154条/66组标记争议；不能直接称6196道冲突病例QA。TRIAGE有2000题，但只有公开短摘录而没有完整原始知识库，且出处/时间支持存在缺项。暂不因题数更多就替代上述候选。

#### 13.11.2 新生成的数据和检查结果

| 项目 | MedEvidence全文 | MedEvidence摘要 | HealthContradict选中文档池 |
|---|---:|---:|---:|
| 问题记录／不同正文 | 284／283 | 284／283 | 920／81 |
| 文档ID／不同正文 | 329／329 | 329／329 | 1840／1774 |
| 块数 | **2709** | **472** | **12905** |
| 块预算 | ≤512 BGE token，含标题/特殊token | 同左 | 同左，实测最大512 |
| 答案分布 | higher53、lower56、no difference94、uncertain43、insufficient38 | 与全文逐条相同 | 实例yes244/no676；原问题yes36/no45 |
| 来源分组 | 100综述、共享研究连接后99组件 | 同左 | 81个topic；每topic配对数最小1、中位5、最大77 |
| 超长单句精确切片 | 395块，涉及64篇 | 0 | 1088块，涉及184篇 |
| 网页句界回退 | 0 | 0 | 277块，涉及17篇；显式标记 |
| 块末引导语待看后文 | 0 | 0 | 19块，涉及19篇；显式标记 |
| 原文/标签/划分 | 原样保留，不删重复问题或改标签；不创建train/dev/test | 同左 | 同左；不同文档即使正文相同也不合并 |

切块复用已有规则：保留可放下的正文；超长时按完整句子组织，携带可容纳的原生标题与≤64 token的前一句；只有单句过长才精确切片并标记。没有额外调用“语义模型”。来源只有普通字符串，**不能伪造BioC式章节/表格结构**，原文缺失的版本、生效时间、人群、变化类型保持未知。

HealthContradict首个CPU准备在第72篇附近发现分句器给出重叠字符位置（连续标点处）。已在其独立入口处理：不能精确还原的网页按原换行、必要时精确切片，保留全部正文并标记；仅清理本次未完成的临时派生文件后重建，没有修改原始数据、TempoMed代码或GPU任务。最终两套数据的原始文件/代码/输出指纹检查通过；网页句界回退另有合成原文位置检查通过。

#### 13.11.3 文件位置与标签隔离

| 材料 | 位置 |
|---|---|
| MedEvidence专用入口 | `experiments/03_benchmark/medevidence/prepare.py`；同目录experiment.toml登记依赖 |
| HealthContradict专用入口 | `experiments/03_benchmark/healthcontradict/prepare.py`；同目录experiment.toml登记依赖 |
| 共用纯文本准备 | `experiments/03_benchmark/common/prepare_text_evidence.py`；复用已有句界切块，不复制另一套运行循环 |
| MedEvidence派生数据 | `artifacts/data/derived/medevidence_preparation_candidate_v1/{fulltext,abstract}/` |
| HealthContradict派生数据 | `artifacts/data/derived/healthcontradict_preparation_candidate_v1/` |
| 每个派生版本仅4份文件 | `inputs/questions.jsonl`、`inputs/corpus.jsonl`、`evaluation/labels.jsonl`、`manifest.json` |
| 原始只读文件 | 前文固定版本下`artifacts/data/raw/medevidence/8eb2af0d…/`和`artifacts/data/raw/healthcontradict/97925bfb…/`，不移动或重发 |

`questions`只有中性问题ID、原问题、语言；`corpus`只有候选原文/编码文本、文档身份、原始来源坐标和未知元数据。答案、相关文档名单、综述/问题分组、stance和Oracle配对关系只在`evaluation`，不按这些字段过滤检索。MedEvidence的原文件行坐标仅为原文溯源，不作为问题归属提示或检索条件。

每个块带原字段的字符位置映射，准备时检查其确实对应原文并覆盖全部正文；HealthContradict的1840篇均有URL/抓取时间，但医学发表时间和版本仍未知，抓取时间不会冒充发表/生效时间。

#### 13.11.4 还没做的事

| 下一项 | 当前边界 |
|---|---|
| 用户确定正式Benchmark/评测单位 | MedEvidence主视图全文或摘要；HealthContradict的81问题检索与920给定文档对分别说明，不混合计分 |
| 问答输出与评分适配 | 前面检索/选择/循环可复用；最终五分类或Yes/No需独立适配，不能沿用TempoMed的E=弃答语义 |
| 冲突与来源质量 | MedEvidence的58题mixed是发布的模型一致性代理，不是专家冲突子集；HealthContradict保留网页导航/噪声，尚未人工逐篇复查 |
| 官方与适配对照 | 给定相关证据的Oracle与全局Retrieved分开；本次尚未实现或运行新评分器，也没有新ACC |
| 向量/模型/GPU | 未建新索引、未加载新模型；后续Smoke及正式用卡另批 |
| 许可 | 沿用13.3.4和第6节的未解决项，研究准备不等于取得全文再分发许可；不上传原文 |

复查命令：`artifacts/envs/inference/bin/python -I -B experiments/03_benchmark/medevidence/prepare.py --check`及`… experiments/03_benchmark/healthcontradict/prepare.py --check`，均只做CPU文件检查。候选数据不作为已经批准的正式评测版本；manifest明确`ready_for_model_inference=false`。

### 13.12 2026-11-08：与TempoMed对照及固定类别接口

用户要求大体适配即可继续预处理。本轮通过GitHub MCP读取固定官方代码，再检查全部发布标签：**两个公开版本均为固定分类，没有需要开放答案语义裁判才能得到主成绩的题目。** 解释和引用另行保留，不以解释长短计主分。

| 对照项 | TempoMed：当前MCQ | MedEvidence | HealthContradict |
|---|---|---|---|
| 英文Q／规模 | 721题，病例/医疗决策与知识更新 | 284题，283种正文；治疗/对照/终点比较 | 81原问题，920个问题＋文档对实例；医疗主张判断 |
| 标准A | 显示的A—E选项，单个gold；E为IDK | higher53、lower56、no difference94、uncertain effect43、insufficient data38；每题单个gold | 81题yes36/no45；按配对实例为yes244/no676；每实例单个gold |
| 开放文字部分 | 可保留解释与引用 | 官方提示词要求解释、完整回答和最终分类；主分看分类 | 官方提示词要求只答Yes/No；本工程可另存解释和引用，不改变二分类目标 |
| 当前准备的盲检索库 | 557篇／35906块 | 329篇；全文2709块、摘要472块 | 1840个文档ID／12905块 |
| 文档间差异 | 构造问题关联新旧来源；不是所有PMID配对都已确认逐句矛盾 | 多研究结果与条件可能不同；129题单篇、155题多篇，不能全称多文档冲突题 | 发布文档对有正反stance；仍有正文与立场标记不一致的疑点 |
| 时间/版本 | 有新旧来源关系，原文时间仍需分别保留 | 有文章日期、综述年份；没有指南替换关系gold | 有网页抓取时间；不能当作医学发表或生效时间 |
| 官方给证据方式 | 当前本工程全库检索，明确与官方条件区分 | 主要给定相关研究；全库检索须注明本工程适配 | 官方比较给定正确/错误/两者及顺序；全库检索须注明适配 |
| 主分／辅助分 | 全部规定答题实例的ACC | 五分类ACC；uncertain/insufficient是合法答案，不是无效弃答 | 二分类ACC、Macro-F1；另列官方有效子集分数与覆盖率 |
| 精确证据位置gold | 未提供答案→原文句子的完整gold | 有相关PMID，无gold原句 | 有文档配对/stance，无gold原句 |
| 本轮准备范围 | 冻结运行不改动 | 默认全文的284题Retrieved接口，摘要已有独立候选；Oracle入口独立保留 | 81题Retrieved接口与920实例Oracle接口分开，不重复跑同Q冒充920个独立检索问题 |

官方依据：[MedEvidence类别](https://github.com/zy-f/med-evidence/blob/8eb2af0d9c26f70c9cdf123bf071c2341c09f60c/run-med-evidence/src/utils/CONSTS.py)、[输出提示词](https://github.com/zy-f/med-evidence/blob/8eb2af0d9c26f70c9cdf123bf071c2341c09f60c/run-med-evidence/src/utils/prompts.py)、[HealthContradict评分](https://github.com/tinaboya/HealthContradict/blob/97925bfb8680721be9d36e43397f988a6d499634/scripts/b2_eval_acc.py)。官方Health代码忽略不属于yes/no的预测；本工程主分保留全部题目分母，并单列有效子集数学口径，不把它称为官方提示词/解析器完整复现。

| 本轮CPU补充 | 文件／结果 |
|---|---|
| 共用类别、任务视图、显式answer解析、评分 | `experiments/03_benchmark/common/classification_qa.py`；解释/引用另存，禁止从长解释猜答案 |
| 每数据集配置 | 各目录`evaluation.toml`；默认Retrieved，GPU批准为false |
| 健康问题去重 | 按原topic分组，检查正文和标签一致；模型输入不含标签、stance、原文对应名单；只在Oracle给原配对ID |
| 实际数据检查 | Med284题、Health81题与920实例的接口通过；原始/派生数据未覆盖或删除；不另复制语料和结果总结 |
| 评分边界检查 | 7项CPU检查通过：保留Med重复正文原题、Health按topic整理、合法不确定标签、无效/缺失分母、重复/额外ID和歧义输出等 |
| 后续 | 最终回答模块还需连接本接口并做CPU循环检查；随后申请新索引/真实Smoke。未运行新模型或生成新ACC |

质量疑点保留：Health实例2/topic6的两篇正文分别主要讨论芳香疗法/针灸，却都含对laetrile的否定表述，与发布的一正一反标记存在疑点。本轮不改标签、不自动删题，也不据此断定其他配对有错。

MedEvidence的qid77另有一处重复关联：发布列表将PMID22682536列两次（5次关联、4篇唯一原文），而`sources`是唯一PMID字典。原始/评分列表不改；Oracle输入保持首次出现顺序、同一原文只读取一次，并在评分材料的`oracle_repeated_source_ids_as_released`显式记录；不同PMID或版本不合并。全库检索语料本来按329个唯一PMID组织，不受影响。

### 13.13 2026-11-08：公开成绩参照，不合并不同输入条件

本次通过公开论文与作者仓库查找，未确认覆盖所有后续工作的统一实时排行榜。以下是能直接核对的报告值，不自动称全网SOTA。MedEvidence此次已读到ICLR正式主文与补充材料：正式版25模型（此前arXiv v1为24），因此不能再仅以旧版62.40%代表所有提示词设置。

| 数据集／公开来源 | 设置 | 模型 | ACC | 比较边界 |
|---|---|---|---:|---|
| MedEvidence正式主文图4/第6节 | 给定相关研究，基础提示词，0-shot | DeepSeek V3 | 62.40% | 不是全库检索 |
| MedEvidence正式补充表5 | 给定相关研究，3-shot | Llama 4 Maverick | 63.2% | 与0-shot分开；示例与评分范围需对齐，未取得全部逐题输出重算 |
| HealthContradict期刊表5 | 正确文档→错误文档（CIC） | Meditron3-8B／GPT-4o | 79.6%／94.5% | 开放权重／商业模型；920配对实例，官方有效回答计分 |
| 同上 | 错误文档→正确文档（ICC） | Meditron3-8B／GPT-4o | 79.8%／81.1% | 相同两篇文档，仅顺序改变 |
| 同上 | 只给正确文档（CC） | Meditron3-8B／GPT-4o | 91.1%／97.5% | 不作为正反冲突设置的目标线 |
| When Evidence Conflicts，2026-05，表1 | CIC／ICC，论文称held-out | Qwen3-4B-Instruct-2507 | 86.6%／72.9% | YES/NO下一token打分；表1实际分母尚待独立复算，不是本工程81题全库检索 |
| 同上 | CIC／ICC，论文称held-out | Qwen3-8B | 91.1%／75.9% | 同上；不与原论文全配对结果混合排名 |
| 同上 | CIC／ICC，论文称held-out | Qwen3.5-9B | 83.6%／81.5% | 同上；选择性弃答的高分另有覆盖率，不能当全量ACC |

来源：[MedEvidence正式主文](https://proceedings.iclr.cc/paper_files/paper/2026/file/399888844ffc8fa95c2db196f3f1b60b-Paper-Conference.pdf)、[正式补充表5](https://proceedings.iclr.cc/paper_files/paper/2026/file/399888844ffc8fa95c2db196f3f1b60b-Supplemental-Conference.pdf)、[HealthContradict期刊表5](https://pmc.ncbi.nlm.nih.gov/articles/PMC12901028/#Tab5)、[When Evidence Conflicts论文](https://arxiv.org/html/2605.14115v1)、[后续研究代码/缓存输出](https://github.com/YikunHan42/When_Evidence_Conflicts)。本次仅阅读，不运行新模型或调整实验方向。

后续研究的范围还有一项待对齐：论文将表1写为held-out，80/20划分明确用于风险判别器；公开`main.py`默认把加载的全部样本交给`evaluate_model`，也支持`--max-samples`。未取得与表1一一对应的运行参数/分母前，只保留报告值，不断言表1就是184条子集或920条全量。不能直接沿用论文“920 questions”说成920个不重复问题。

283和81指不重复的问题正文，不代表来源相互独立；Med评分仍保留284个发布题号，Health的81问题Retrieved与920配对Oracle分开。两套发布文件提供原文/摘要/网页字符串，本工程的512-token句界块由自己生成，不是官方固定chunk库。我们当前全库Retrieved应先在相同模型/语料/预算下建立并比较BGE及替代后端；若要宣称超过上述报告值，另需对齐给定证据、题目范围、提示词/样例、顺序和计分分母。

### 13.14 2026-11-08：按用户范围固定全库盲检索输入

用户确定：MedEvidence每题检索全部329篇，HealthContradict每题检索全部1840篇；发布方yes/no立场、标准答案、题目对应资料名单只供评分/事后分析。**隐藏发布标记，原文自然表达的支持/反对内容保留。** 不改模型、标签、切块策略或原始文档，不新增划分。

| 材料 | MedEvidence | HealthContradict |
|---|---|---|
| 固定输入版本 | `artifacts/data/derived/medevidence_retrieved_v1/` | `artifacts/data/derived/healthcontradict_retrieved_v1/` |
| 问题／全库／块 | 284题／329篇／2709块 | 81题／1840篇／12905块 |
| 每版文件 | `inputs/questions.jsonl`、`inputs/corpus.jsonl`相对链接、`evaluation/labels.jsonl`、`manifest.json` | 同左；语料不重复复制 |
| 原始资产 | 原全文/摘要候选、原始QA/标签全部保留 | 原920实例及配对/立场关系保留，主检索按81题 |
| 模型侧读取 | 共用`classification_qa.runtime_inputs`，只读manifest和inputs；不打开evaluation | 同左；没有按正确文档名单限制BGE |
| 当前边界 | 数据输入可加载；尚未建新索引、接完分类回答/CPU完整循环或运行模型 | 同左；网页内容疑点保留，未人工逐篇确认医学真值 |

共用入口新增`--prepare-runtime`和`--check-runtime`，各数据集`evaluation.toml`登记`runtime_data`，GPU批准仍为false。CPU检查新增“嵌套标签不能混入输入”和“禁止打开evaluation仍可加载输入”；正式运行前还需分类回答联调、CPU循环与单独的GPU Smoke批准。当前已确定范围内的数据整理无需额外审批；删题/改标签、改变实验方向或新增GPU批次仍先交用户确认。
