# Multi-hop RAG 路线调整与 S2G 基线检查（Phase 0）

日期：2026-11-23。结论：**可以进入 HotpotQA 基线准备，但当前尚不能直接启动官方复现。** 已有官方代码、可复用的 SetR 与详细日志能力；缺正式 QA 数据、语料索引、官方 Llama Judge/Reasoner 权重和部分运行依赖。先恢复 S2G，再只插入 SetR；医学、树图与复杂 Claim 暂缓。

本轮仅查文件、配置、已有预测和公开论文/代码，未加载权重、使用 GPU、训练、生成教师标注或下载大型数据。项目检查起点 Git SHA：`6efdb3a97d43ff53a48c53a2882bd055effdd61e`。外部 SetR 项目 SHA：`b2e30f078712a4ff0559d5d45ede2f97ae2f4bd5`。外部工作区只读，不替其他对话改配置或终止任务。

## A. Current Assets Inventory：现有资产

### A1. 官方材料与本地实现是什么关系

已核对 [ACL 论文](https://aclanthology.org/2026.acl-long.1185/)及[官方仓库](https://github.com/nianaaa/S2G-RAG)。2026-11-23 GitHub commit API 返回的 main 为 `a891e5652a8521e4ddbea1fa76771ff6819819e7`，与本地 checkout 一致；27个已登记文本文件的 Git blob 全部匹配，checkout 无修改。浏览器的 commits 列表曾返回旧缓存，未据其判定版本。

| 材料 | 真实位置与状态 | 可复用程度 |
|---|---|---|
| 官方推理、数据处理、BM25/E5、评估 | `third_party/S2G-RAG-checkout/`，固定上述 commit | 高；先独立包装运行与补日志，不改官方原件 |
| 官方选定文本快照 | `third_party/S2G-RAG/`，`SOURCE_SNAPSHOT.json` | 高；用于身份和协议对照，不是运行结果 |
| 当前真实医学循环 | `src/medical_conflict_rag/pipeline.py::_run_loop` | Trace/身份检查可借用；循环不能冒充官方流程 |
| 原始 Qwen 三角色 | `model_ports.py::QwenRoles`，`generation.py` | Extractor/Judge/Reasoner 均用 Qwen3-4B-Instruct-2507；并非官方 Llama Reasoner |
| 独立 LoRA Judge | `s2g_judge.py::JudgeRouter / prepare_input / QwenJudgeBackend` | 可切底座/LoRA，LoRA只服务Judge；适合后续受控扩展 |
| 医学实验入口 | `experiments/03_benchmark/common/run_classification.py` 等 | 现有正式入口只支持 bge/partner；不应塞入假属性把 BM25/E5 冒充 BGE |
| 多层证据评估 | `experiments/03_benchmark/evidence_audit_v1/` | 来源映射、逻辑冻结、成本检查可复用；医学分类 ACC 不能代替开放问答 EM/F1 |

### A2. 模型、Checkpoint 与训练数据

下表“存在”指本次检查到配置、权重分片与训练状态；不表示本轮加载验收。未重新对数十 GB 的模型全部做哈希或恢复测试。

| 角色/资产 | 路径 | 查到的实际版本与用途 |
|---|---|---|
| Qwen底座 | `artifacts/models/qwen3_4b_instruct_2507/modelscope_20261030_01/` | Qwen3ForCausalLM，3分片约8.04GB；当前医学提取/回答及Judge底座 |
| 本地BGE | `artifacts/models/bge_m3/5617a9f61b028005a4858fdac845db406aefb181/` | 已有医学索引；不能复用为 E5 索引 |
| S2G Qwen通用LoRA | `/data/wyt/S2G-finetune/checkpoint/qwen_full_gpu1_20261116/adapter/` | epoch3、564步，rank16/alpha32；最终产物，未称最佳 checkpoint；独立adapter未合并 |
| S2G官方Llama LoRA | `third_party/S2G-RAG-checkout/LoraCheckpoint/` | 只有配置，**缺权重**；底座 Llama-3.2-3B-Instruct，不可装到Qwen |
| 官方Judge底座/Reasoner | Llama-3.2-3B-Instruct / Llama-3-8B-Instruct | 在本次检查范围未找到；本地 Llama-3.1-8B 不能直接当成 Llama-3-8B |
| 本地通用Llama底座 | `/data/setr_repro/models/Llama-3.1-8B-Instruct/` | 约16.06GB；可用于另列受控实验，不能静默替代官方 Reasoner |
| “原SetR”复现权重 | `/data/setr_repro/models/SetR-QwenTeacher-Llama3.1-8B-final/` | Llama-3.1-8B学生、Qwen教师，本地首轮复现，对应历史checkpoint-345；**未确认作者发布的现成权重** |
| 英文医学SetR | `/data/setr_repro/outputs/medical_setr/checkpoints/e1_medical_replay_70_30/checkpoint-287/` | 完成1轮；医学6219＋通用回放2951＝9170训练，医学验证328；eval loss 0.364402 |
| 英文追加epoch | `…/checkpoints/e1_medical_replay_extra_epoch_v1/checkpoint-287/` | 从上述英文权重再训1轮；同名287是局部步数，非同一模型；eval loss 0.358087 |
| 中文医学SetR | `…/checkpoints/round3_zh_e1_parent_ep1_v1/checkpoint-602/` | 从英文epoch1初始化；17064医学＋2184回放＝19248训练，验证1385；602步完成。当前医学G1/G2/G3均使用它 |

SetR记录存在过期静态状态：部分 README 仍写“三轮尚未训练”，早期 manifest 也保留 `training_started=false`。本次以实际 `checkpoint-602/trainer_state.json`（epoch1、602/602）及评估汇总为准；不回改历史文件。三轮回放实际占目标Token约8.52%，不是草案的30%。

现成 SetR 公开数据评测摘要如下，指标为 **NDCG@10（0—1）**，均来自外部项目 `outputs/medical_setr/external_evaluation/round3_summary_v1/summary.json`；只作资产能力背景，不能据此挑选 HotpotQA 测试表现最好的模型。

| 数据/题数 | 原SetR复现 | 英文epoch1 | 英文追加epoch | 中文epoch1 |
|---|---:|---:|---:|---:|
| cpgQA / 55 | .7583 | .7477 | .7940 | .7620 |
| BioASQ / 273 | .8333 | .8353 | .8357 | .8372 |
| NFCorpus / 323 | .4293 | .4346 | .4330 | .4295 |
| SciFact / 300 | .7986 | .8055 | .8039 | .8054 |
| TREC-COVID / 50 | .8588 | .8654 | .8658 | .8631 |

中文三轮另有1385题公开医学留出评测：cMedQA2/webMedQA/CMedTEB。以上是选择/排序指标，**没有证明多跳QA增益**。合作方评测仅保留本地原目录，此报告不摘录私有正文、接口或结果。

### A3. Judge训练与医学资产冻结

| 内容 | 本次可确定的状态 |
|---|---|
| 官方通用监督 | `/data/wyt/S2G-finetune/data/raw/hotpotqa/a891e…/`：3000训练状态、300开发状态；分别来自2263/227个问题。两边问题ID、题面和uid交集均0；共有的context哈希只有空字符串 |
| 与正式HotpotQA QA开发集的关系 | **尚不能检查**：本地没有原始QA开发集。3300条监督不是3300道独立QA，300条Judge开发状态也不是最终QA测试 |
| 现成Qwen开发验收 | `experiment/judge_greedy_20261116/{comparison,acceptance}.json`：严格macro-F1 .6155→.9153，充分性辅助F1 .8342→.9153；仅300个开发状态，含格式对齐收益；不重新推理 |
| 医疗候选与审核 | 外部 `experiment/medical_review_20261119/`：52条候选；累计侧表`decisions_20261120_08.json`有28条完整已确认目标（13充分/15不足），正式训练采纳/导出均0；后续审核卡仍保留。暂停扩量和新训练 |
| 医学三组结果 | 逻辑冻结在 `artifacts/runs/03_benchmark/evidence_audit_v1/freeze_20261118_02/`；本次回读3258条最终结果，无重复计分，7333轮记录 |

用户本次所称医学“G0/G1/G2”，与历史实际“G1/G2/G3”存在编号偏移。为避免串组，**历史文件不重命名**，按下表构成识别；每组1086题，三组共3258次评测。

| 历史组名 | Retriever / Judge | TempoMed | HealthContradict | MedEvidence |
|---|---|---:|---:|---:|
| G1 | BGE / 原Qwen | 546/721 | 57/81 | 138/284 |
| G2 | 合作方 / 原Qwen | 574/721 | 68/81 | 142/284 |
| G3 | 合作方 / Qwen通用LoRA | 569/721 | 64/81 | 136/284 |

G2/G3是历史修复合并版，输入输出预算混用；G3还更换Judge提示词和输入格式，不能作为纯LoRA消融。剩余7个无效题仍保留，不补跑。279个历史依赖文件约30.50GB已在旧Manifest登记；本轮不物理复制或重新冻结。

## B. Benchmark Readiness Matrix：准备情况

检查范围：主项目 `artifacts/data`、`third_party/S2G-RAG-checkout/{data,bm25_search}`，以及 `/data/setr_repro/{data,cache/huggingface/hub}` 和独立Judge工作区。未扫描所有用户的全局缓存，故“未找到”不等于服务器绝无其他副本。

| 优先级 | 数据集 | 已有 | 缺项/注意 | 预计工程工作量（依赖获准后） |
|---|---|---|---|---|
| P0 | HotpotQA | 官方处理/推理代码；Judge监督 | 缺QA原题、Supporting Facts、BEIR Wikipedia语料、BM25索引和官方模型；处理脚本读distractor题目，但检索是全库，不能只搜每题10段 | 2—3人日，语料下载/索引与用卡等待另计 |
| P1 | 2WikiMultiHopQA | 官方下载、处理、索引代码 | 缺原始train/dev/test和索引；作者代码把三划分的context文段并成共享库，需如实记录，不称无限全维基 | Hotpot跑通后1—2人日＋建库 |
| P2 | TriviaQA | 官方处理、索引及专用Prompt | 缺`rc.wikipedia`数据和索引；语料由entity_pages/search_results并集切段，默认800字符。当前转换只留一个答案形式，原alias须离线另存 | 1—2人日＋建库与答案别名检查 |
| P3 | MuSiQue | SetR方法相关历史线索 | 本次范围未找到可用原始数据/索引；S2G无原生入口。`MultiHopRAG`旧文件是另一数据集，不可替代 | 至少2—3人日；不放第一周 |
| 后续 | 三套医学/EI2 | 医学原数据/结果；EI2官方txt、4454作者XML；Med新增20份XML样本已保存 | 双数据集适配只有下载/解析草稿，**没有标准化派生/EDA交付**；当前暂停，不继续做Tree任务 | 保存现状，不占主线 |

建议首条恢复路径为 **BM25**，减少全库Embedding开销；E5待A/B有可信结果后另列Retriever复现。不是用现有BGE替代官方Retriever。

当前主推理环境仅CPU探测：Python环境`artifacts/envs/inference`含 torch2.8.0、transformers4.57.1、peft0.18.0，以及pandas/numpy/sklearn/accelerate/pysbd/openai；缺datasets、pyserini、beir、faiss，PATH未见Java。FAISS对官方E5可选，但Java/Pyserini是BM25前置。**未安装或改环境**；后续独立环境锁版本，先核对Java与Pyserini兼容性。

## C. Evaluation Protocol：官方协议、差异与公平比较

### C1. 两条路线严格分开

| 项目 | A：Official Reproduction | B：Controlled Extension |
|---|---|---|
| 基线 | 固定官方commit，使用发布的Llama Judge LoRA、Llama-3-8B提取/回答和BM25 | 从A的同一已验收版本复制独立配置，只插入SetR |
| 允许的替代 | 必须列为偏差；缺官方模型时暂停A，或另列Qwen适配版 | 若选择Qwen路线，A/B双方必须同一Qwen模型/Prompt/格式；不能与官方Llama分数相减宣称收益 |
| 数据与评估 | 官方dev；先锁1000题ID及原顺序，明确这是脚本兼容子集，不称全dev | 使用完全相同题单与评分器，开发调参和最终报告样本分开 |
| 结论 | “公开发布代码/重训LoRA的复现”；作者说明LoRA重新训练且性能相近 | 只回答SetR是否带来QA或效率收益；不预设是创新 |

论文主表的公开参照（EM/F1，%，非SOTA承诺）：HotpotQA BM25 **43.3/56.5**、E5 **42.0/53.5**；2Wiki BM25 **41.7/48.6**；TriviaQA BM25 **72.0/77.9**，均对应Llama-3-8B Reasoner。论文附录也有Qwen Judge对照，Reasoner仍固定Llama；不能把“用了Qwen Judge”理解成全链都用Qwen。[论文表1、表7](https://aclanthology.org/2026.acl-long.1185.pdf)

### C2. 实际调用链对照

```mermaid
flowchart LR
    Q[问题与累计证据] --> J[S2G Judge]
    J -->|不充分：Gap| R[BM25或E5检索]
    R --> S[可选SetR：首版A绕过]
    S --> E[官方句子Extractor]
    E --> M[累计原句证据]
    M --> J
    J -->|充分或耗尽检索预算| A[固定Reasoner回答]
```

| 环节 | 官方固定代码实际行为 | 当前医学实现 | 处理意见 |
|---|---|---|---|
| 循环顺序 | 先Judge；空证据首次判充分会强制检索；最多4次检索 | 先检索→SetR→提取→Judge；最多4轮 | 官方路线保留judge-first，不直接复用医学主循环 |
| Judge次数/轮次 | 4次检索最多5次Judge；CSV Turn=1…5 | 通常检索轮与Judge轮同号 | Average Retrieval Turns直接数真实检索，不能照抄CSV最后Turn |
| 检索宽度 | 每轮top_docs=6；BM25先搜索max(k,50)再过滤取k | 每轮Top20、医学Chunk库 | A/B首版都6；另做Top20必须双方都20，不能单独给SetR更多候选 |
| 去重 | `--remove_repeat_docs`默认关闭、示例显式开启；按已见doc_id过滤；累积证据块另做精确子串去重 | 医学采用retrieval_batch池，仍可重返同ID | 固定开启并记录；去重控制与MMR语义多样性不是一件事 |
| Gap→Query | 原题＋前3条Gap的target/slot，缺两者才用description；Trivia只前1条 | `full_gap_v1`把全部target/slot/description拼入 | 恢复官方构造，不混用此前完整Gap改动 |
| Gap→Extractor | 前3条的同类短提示；每篇最多看40句，每轮提示最多选6句 | 完整Gap、实际选中Chunk句子及JSON来源 | 官方A/B保持同Prompt、句数和输入预算 |
| 提取/回答模型 | 共享LLAMA_PATH；提取输出64 token，最终回答128；均greedy | Qwen4B，通常1024，工程补跑2048；独立SetR为4096/8192 | 不继承医学长预算；新增费用单列 |
| Judge输入/输出 | QUESTION＋文本CONTEXT，输出256 token、greedy | G1/2证据JSON；G3官方训练Prompt＋来源文本，1024/2048 | 官方与Qwen适配分别固定；别把输入格式更换藏进权重消融 |
| 证据记忆 | 原句块累计，Reasoner任务中还保留Query文字 | 医学有独立Evidence ID/原文位置、来源元数据和文档选择历史 | 日志能力可借用；不得借补日志顺手改变模型看到的内容 |

需明确记录的**论文与发布代码差异**，本轮只检查、不修改：

| 差异 | 已核实事实 | 后续做法 |
|---|---|---|
| 标题去重 vs ID去重 | 论文写标题去重；代码按doc_id，同标题不同段仍可能出现 | 先复现代码；另做标题去重须独立变体 |
| Gap条数 | 论文附录表6的主参照K=1；发布代码Hotpot默认K=3 | 报告标“发布代码K=3”；如补K=1，仅开发对照，不按测试选最佳 |
| 语料描述 | 论文概述Wiki dumps；代码Hotpot用BEIR fullwiki，2Wiki/Trivia用各自context/page并集 | 以实际下载版本与库ID/hash登记，不能用小候选库复现全库成绩 |
| 输入预算 | 官方Tokenizer使用truncation=True、未在调用处显式锁max_length | 先记录实际tokenizer限制与截断，正式A/B锁同预算；改成医学无截断大上下文属于新协议 |
| 宽松输出处理 | Judge的bool转换并不严格区分字符串false；非法JSON会判不足；提取器限6主要靠Prompt，Parser不强制裁到6 | 先留原始行为与诊断，不静默修复。若修，A/B共同换成标明的新工程版 |

对应源码：`inference/inference_bm25.py`的`main_batch`、`build_query_from_missing`、`bm25_search_batch`、`concat_and_pick_sentences_batch`；`inference_e5.py`默认E5长度512，平均池化＋L2归一化，NumPy点积或FAISS；查询query前缀、文段passage/title/context模板也须锁定。

### C3. SetR插入的最小方案

`Retriever的6个候选 → SetR选集合 → 同一个官方Extractor → 同一个Judge/Reasoner`。

复用 `adapters.py::build_setr_messages / parse_selection`：候选有稳定ID、位置和原文，接口支持1—20个候选，6个可以进入；最终返回的是集合/输出顺序，不是逐段相关性分数。第一组建议用本地**原SetR复现权重**，不先引入医学中文checkpoint；提前固定选择，避免按测试成绩挑模型。原论文作者权重若之后取得，则另列身份。

公平性要分两种实验：

| 实验 | 固定什么 | 可以回答什么 |
|---|---|---|
| 固定输入回放 | 同一问题、Gap、候选及原顺序，比较全6段与SetR子集；Extractor上限一致。先按原检索相对顺序投递子集，保留SetR原输出顺序作诊断 | SetR有没有保住支持事实、是否减少Extractor输入；不声称闭环QA收益 |
| 闭环配对QA | 同题、语料、Retriever、模型、Prompt、4轮/6候选、上下文上限；SetR是唯一主要变化 | 最终EM/F1及总成本。加入SetR后Gap和后续Query可能改变，因此不能声称每轮候选仍完全相同 |

首版新增一次SetR生成/检索轮，必须计入LLM calls、Token、延迟与显存。**少了Extractor Token，不代表总成本更低。** 不强迫两臂实际用满相同Token，只固定同样上限并报告真实消耗。空选择/格式失败不悄悄回退到全6段；先记录，回退策略若需要则预先共同声明。

### C4. QA评分与效率指标

官方 `evaluate_S2G-RAG.py`只保留预测文件中**按出现顺序前1000个唯一ID**，然后按每ID最后一行评分。推理入口默认end_index=5000，因此可能“跑5000、只报1000”；正式题单必须在运行前锁定，不能评后挑样本。缺失/无效答案留在固定分母，不能仅对成功题算EM/F1。

| 指标 | 公式/统计口径 | 当前可用性与要补的内容 |
|---|---|---|
| QA EM | 每题规范化后与任一合法Gold答案完全相等记1，再对固定N题平均 | 官方现成；须从保存答案独立复算，别只信CSV的Correct Answer |
| Token F1 | 规范化后分词；重复词按Counter交集，P=交集/预测词数、R=交集/Gold词数；F1=2PR/(P+R)，多答案取最大，再平均 | 官方现成；不能用医学类别macro-F1替代 |
| 平均检索轮/调用 | Σ每题实际检索事件数/N；实际后端请求数另计 | 官方Turn多1，须补retrieval_event；BM25内部取50不等于50次调用 |
| 平均LLM调用 | Σ每题每角色真实尝试数/N，含SetR及失败尝试；批量generate次数另报 | 医学call日志可算；官方CSV缺逐调用账本，需旁路记录 |
| 输入/输出Token | Σ真实各角色token数/N，失败有已测长度则保留；padding计算量单列 | 医学`calls.jsonl`有；官方脚本尚未保存 |
| 平均延迟 | Σ逐题起止墙钟耗时/N；批次吞吐N/总墙钟另报，等待/建库成本单列 | 医学逐题耗时与call耗时可复用；官方需计时，不能用批时/N冒充逐题延迟 |
| 轮数分布 | 实际检索次数0/1/2/3/4的题数和比例 | 需要正确关联Judge与检索事件；首次空证据保护也记录 |
| Gold文档覆盖 | 每题累计文档集合与Gold supporting titles交集/Gold标题数；另报全覆盖题率 | Hotpot原始Gold下载后可算；当前医学仅Source Proxy，不能移作多跳Gold |
| Gold事实覆盖 | 离线用原title＋原sent_id识别，分别算Retrieved/Selected/Extracted累计覆盖 | 需把官方分句指针映射回数据集原句；无法确认时NA，不按相似文本猜Gold |
| No-Progress Turn Rate | 无新增证据ID的检索轮数/实际检索轮数；“无新文档”另列 | 是进展代理，重复内容可新ID，需同时按内容hash诊断；不等价医学无价值 |
| Gap Repetition Rate | 第2次起非空Gap状态与上个非空状态的规范化签名相同次数/可比较状态对数 | 字面签名用category/target/slot/description、去首尾空白、集合排序；语义相似版本后续单列 |
| Premature Stop | 在有可信充分性标注的状态中，预测充分但标注不足的比例，明确分母 | 原QA Gold不能直接提供此真值；“停止时缺Gold支持事实”只能报代理，真正过早停止率NA |
| 重复文献率 | 已在更早轮出现的真实doc_id返回次数/全部非空返回次数 | 官方过滤后通常接近0；仍需返回ID日志及同标题/同正文的辅助统计 |

评分差异也要公开：S2G通用F1没有Hotpot原评分器的yes/no/noanswer不匹配归零特例；Trivia转换丢失其余别名。因此先报 **S2G发布代码口径**，另外保留Benchmark原生答案评分作为辅助，名字分开。[Hotpot原评分器](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py)

### C5. Trace与泄漏检查

| 内容 | 现有医学Trace | 官方S2G CSV | 最小补充 |
|---|---|---|---|
| 题ID、问题、逐轮Gap、是否充分 | 有；原始响应可回看 | 有处理后结果 | 两者均加query_id/判断序号/检索序号明确关联 |
| 实际Query | 医学逐轮完整保存 | Reasoner任务中仅在有证据时间接保留，不保证所有请求 | 单独保存每次实际Query，含无命中/空提取轮 |
| 候选ID、原文、排名、分数 | 医学retrieval_hits有；合作方真实分数按原记录 | 累计标题/原文，**不保存完整逐次ID、排序、分数** | Retriever边界记录raw hits与去重后候选 |
| SetR及句子证据 | 原始SetR输出、句子映射/偏移、提取、Judge/Reasoner视图 | 没SetR；保存累计证据，但未持久化完整指针和原始Extractor输出 | 保存逐句source/title/sent_id、每步输入hash及原始输出 |
| 调用、Token、耗时 | generation日志有角色/配置/token/elapsed；只执行到最终回答的轮才有Reasoner视图 | 不足 | 独立旁路账本，不能改变实际Prompt或模型顺序 |

本轮回读7333条规范化记录；字段中存在空占位，不把“键存在”当“该阶段已执行”。未答题的中间轮没有Reasoner输入是正常情况。正式多跳Trace不依赖医学ConflictRegistry。

已确认/尚未排除的风险：

1. **没有发现把医学Gold直接送入当前模型的代码路径**：Gold在独立评分文件，Judge适配器限制输入字段；这不等于对全部历史自由文本做完语义泄漏证明。新多跳入口需让Gold只进离线评分，官方循环虽然持有Gold变量，也只在回答后算分。
2. Judge训练/开发的问题ID交集为0；但与即将下载的HotpotQA QA dev交集仍未知。下一先核对训练2263问题、开发227问题及SetR训练题面/ID；命中时保留官方全子集成绩，并额外报明确预登记的无监督重合子集，不能暗删难题。
3. 公开全文出现在Retriever库不自动等于答案泄漏。2Wiki把train/dev/test的公开context并库属于其发布代码协议，必须披露；答案、supporting标记、每题文档白名单不能作为推理输入或限定检索。
4. SetR原通用验证在历史训练曾见过，不能当独立泛化证据；英文/中文医学模型都带通用回放，也要检查测试题重合。缺少完整核对时写“未排除”，不保证完全无污染。
5. `official_text_sources_v1`和原证据JSON、修复预算、采样/greedy、E5/BGE索引不可混用后声称纯算法增益。
6. 官方发布LoRA是重训版本，不保证逐数值重现；公开仓库未见明确根LICENSE，Llama获取及各数据用途需按来源确认。仅本地准备，不上传合作方材料或密钥。

## D. Task Migration：继续、冻结与暂缓

| 任务 | 当前决定 | 保留位置/下一动作 |
|---|---|---|
| 官方S2G HotpotQA | 新主线P0 | 优先复用官方checkout；下一阶段独立 `experiments/03_benchmark/hotpotqa/`，本轮未创建运行器 |
| SetR插入 | P0后重点对照 | 原SetR及医学Checkpoint均保留，只读引用；先固定输入回放，再闭环A/B；不重训 |
| 2Wiki / Trivia / MuSiQue | P1 / P2 / P3 | Hotpot基线可信后逐套适配；第一周不并行开四套 |
| 医疗Judge二次微调 | 暂缓扩大 | `/data/wyt/S2G-finetune/`所有训练/审核/候选/Checkpoint保留；本项目只记录迁移，不修改外部批准记录或继续审核扩量 |
| Claim / Conflict / Evidence State | 暂停新框架 | `experiments/02_research/11_*`至`18_*`及对应reports保留；不作多跳依赖 |
| TreeRAG / MedGraphRAG | 暂缓集成 | `07_treerag_reproduction/`、`08_medgraphrag_reproduction/`和Tree04历史run保留；不扩库或重跑 |
| EI2 / MedEvidence结构适配 | 当前进度挂起 | `07_treerag_reproduction/dataset_adapters/`及独立raw下载保留；未完成EDA/统一派生，不能写已验收 |
| 医学三Baseline | 冻结、后续域外分析 | 原`freeze_20261118_02`、原Trace和修复来源不覆盖、不追改、不追加7题 |

**Tree后续待办（只登记）**：按用户计划以后尝试 **qwen3.8-27b** 做离线建库，暂不改配置或下载/加载。已查到 `/data/setr_repro/models/Qwen3.8-27B/`，目录/模型卡如此命名，实际config是`Qwen3_5ForConditionalGeneration`/`qwen3_5`、记录transformers5.8.0.dev0，18权重分片约55.56GB。该命名与架构标识的对应、原始revision及运行环境兼容性须在未来批次先核对，不据目录名猜成普通Qwen3文本接口；当前环境4.57.1未测试兼容。后续建库也不加载S2G LoRA。

## E. 7-Day Execution Plan：获准开始后的七天

以下是计划，不是自动任务队列或GPU批准；天数从准备阶段获准开始算，网络/模型许可/共享资源等待另计。

| 天 | 只做的主要工作 | 交付与Go/No-Go |
|---|---|---|
| D1 | 锁官方commit、BM25协议、HotpotQA dev题单/训练排除检查；列准确模型下载与存储预算 | **G0**：题目/模型/语料版本和权限明确才进入。Llama缺失则先解决资产，不把3.1或Qwen悄悄替代 |
| D2 | 经单独同意获取缺失数据/模型，独立环境、BEIR语料和BM25索引；保存doc_id/title/原句映射 | 先CPU验证索引身份、Gold隔离、去重与同一Query确定性；不同时做E5全库编码 |
| D3 | 最小旁路日志与QA评分，固定8—16题覆盖bridge/comparison/yes-no；另批GPU Smoke | **G1**：无身份错位、截断隐藏、丢题或错误轮数；完整保存Judge/Extractor/Answer与成本。未过则停在工程修复 |
| D4 | 单独授权后跑原S2G小规模100—200题，选开发诊断与不调参的配对评估集合；固定输入回放SetR | **G2**：先确认QA/证据覆盖瓶颈；若原S2G异常率高，暂停SetR。不按这批的最佳Checkpoint反选测试版本 |
| D5 | 同一题单、模型和预算的A/B闭环；首版仅一个已锁SetR，不加医学微调/树图 | 报EM/F1差、配对对错迁移、实际轮次、总Token/LLM调用/延迟；单独计SetR成本 |
| D6 | 分析重复Gap、无新证据、支持链丢失与停止错误；必要时追加预登记配对题单，须另批 | **G3**：小样本仅趋势。若无QA收益且总成本明显增加，先停SetR；若候选多样性确实不足才考虑MMR；No-progress先离线，不部署停止 |
| D7 | 固定协议与失败归因，确定下一周是否扩大到锁定1000题、接2Wiki，或换一个有证据支持的算法切口 | 用户审核Go/No-Go；不因7天到期自动跑全量或训练 |

建议预登记两条实用目标：①同预算EM/F1提升；②以F1为主、EM同报，性能差不超过约1个百分点且总Token或延迟至少下降10%（**讨论阈值，待确认**）。配对bootstrap按问题采样报告置信区间；100—200题不足以证明1个百分点的非劣效，不能凭“不显著”宣布性能持平。冷启动/建库与在线成本分开，同硬件/并发才能比较延迟。

12月底交付优先保证：一套可信公开基线、一套干净SetR对照、完整成本与错误Trace；随后选择一个可解释的改进，不强求四套数据集和全部候选模块齐上。

## F. 本轮检查与停止点

| 检查 | 实际结果 |
|---|---|
| 官方版本 | main API SHA＝本地checkout SHA；27个登记文本Git blob一致 |
| 无模型CPU行为检查 | 提取官方4个纯函数AST、6项断言通过：Gap构造、空证据保护、证据去重、Reasoner输入；未import其推理脚本 |
| 历史成绩 | 3258条结果、9组计数全部匹配冻结报告，重复身份0；7333轮存在；本轮未重算模型预测 |
| 模型身份 | 小配置/训练状态/权重文件目录检查；未加载、未重新验完整权重SHA，不声称恢复测试通过 |
| 代码/数据改动 | 本轮只新增本报告并同步Markdown路线说明；正式Pipeline、旧配置、预测、原数据未修改 |
| 新增资源调用 | GPU/LLM/Teacher/合作方API/训练/大型下载均0；仅浏览公开论文/代码及小型GitHub commit元数据 |

冻结记录本次读到的SHA256：`manifest.json`=`9ab67c678caa8fcdd41f8df9341a27cd1915363b959f2d93c7047305340b23a6`；`metrics.json`=`9f594d4e00e3b34d87c4dfbbdaa3047de3104a174bc6b550e329abc8961541f7`；`final_predictions.jsonl`=`64309b363afb9a8d6e4ef8a4ae163601c1a48d71367ec6070df6b6250eb48c0b`。

**停止点：Phase 0完成。下一步只建议确认官方模型/数据获取及HotpotQA协议，之后才实施独立运行器和申请小批Smoke；本轮没有任何待自动执行的模型任务。**
