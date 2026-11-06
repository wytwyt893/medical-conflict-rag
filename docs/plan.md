# 系统搭建与研究的唯一任务队列

2026-11-06更新。后续只按第1→2→3节推进，每节内部按小节顺序验收。第4节仅存资产/接口/历史调研参考，不是第二条任务队列。旧字母阶段编号不再用于当前进度汇报；循环策略A/B的名称保留，与阶段编号无关。

**最新用卡约束：后续GPU任务逐批事先批准，覆盖历史夜间宽授权。** TempoMed同10题重测已完成：8/10正确、3充分/7轮数上限；来源/调用/CPU重放与独立计分检查通过。当前批准已清空，不授权后续重跑或全量；2.1.3.2.10.1已完成错题/异常检查，下一2.1.3.2.10.2提交对照与全量配置取舍。

汇报格式：开头加粗“【当前小节编号】本次任务内容”，结尾加粗“【下一小节编号】下一步工作”；编号随进度更新。第1节工程基线已完成；2.1.3.2.5已准备TempoMed的721题/2163答题实例、557篇/35906块、独立评分和10题CPU循环。脚本按用户要求放experiments/03_benchmark/tempomed，共用工具放03_benchmark/common，目录编号不代表论文进入第3阶段。当前2.1.3.2.9已完成Smoke结果检查，2.1.3.2.10.1已完成Gap检查，下一2.1.3.2.10.2提交后续取舍。MedEvidence备选、ConflictMedQA主任务暂停；2.2—2.4仅研究草案。TreeRAG链接、ADA指南和临床协助TODO暂缓；训练未授权，提交上传仍由用户审核。

目标：顶会论文导向的医疗RAG Agent，以医疗数据冲突判断/推理为研究入口，结合TreeRAG/MedGraphRAG与SetR-S2G思路，尽快完成搭建、测试和实验。以导师/师兄方式帮助科研初学者逐步理解输入输出、假设和证据；创新/实验思路由用户审核，机械工程工作自主完成。系统需支持来源可追踪、预算可控制、实验可复现、模块可替换。功能跑通和创新成立分别验收；**优先候选 A：结构表示不变的证据集合选择。** 具体定义、机制和有效性未定稿，不以模块拼接或统一JSON代替创新验证。

## 1 搭好真实可运行的完整基线

### 1.0 已完成的准备

| 小节 | 已有交付 | 验收范围 |
|---|---|---|
| 1.0.1 | 项目目录、配置、只读资产引用与操作约束 | 工程检查通过，不改旧项目 |
| 1.0.2 | BGE/Qwen本地下载、三轮SetR资产、独立环境 | CPU文件/依赖检查；Qwen固定HF版本核对转入1.2.4 |
| 1.0.3 | 三状态、A/B循环、外部Conflict Registry、逐轮Trace | CPU预设返回值通过，无真实模型调用 |
| 1.0.4 | 固定cpgQA的190段/1097题/独立标签；真实单题脚本示例 | 36项CPU测试通过，未新增划分或改写答案 |
| 1.0.5 | PID753015的单次CPU文件校验 | 已完成并验收：134文件/30,327,218,881字节；仅文件完整性和本地身份 |

1.0.5运行于北京时间2026-11-05 00:48:41—00:49:51，约71秒。99个历史数据文件、13个BGE文件、14个Qwen文件核对既定内容清单，8个三轮SetR文件建立本地完整指纹；没有加载模型。原始结果保留在artifacts/runs/01_baseline/01_assets_and_environment/cpu_readiness_20261105_01，不重复启动。Qwen与HF相等性仍待办，pipeline_ready=false。

### 1.1 明确模型分工、解读模拟结果并统一任务队列

本次交付：说明BGE/SetR/Qwen三份权重与S2G式流程的关系；解释真实cpgQA示例result.json；验收后台CPU结果；将当前计划统一为数字小节。完成本次交付后，下一步是1.2，不能把它当作真实模型已接入。

模型与流程：BGE编码和召回→三轮SetR选候选→Qwen提取原文证据→Qwen按S2G式充分性/Gap规则判断→不足则Query再次检索、充分或到预算则Qwen回答。S2G提供的是方法/控制流程来源，首版由本工程适配实现；未直接运行官方推理入口或加载官方Llama/LoRA。当前示例中所有召回顺序和模型返回均为预设，不是模型预测。

示例字段阅读：status只表示CPU接口演示通过；question/tracked_candidate是真实题目/原文；candidate_history_size=40是两轮所有不同候选的历史，不是单次输入40条；example_config的old_max=6/new_min=4是上限/保底而非固定6+4，实际演示旧2+新18；本轮[3]通过稳定ID映射原文[0:228]；ev:…及source保存引用身份。illustrative_ideal_answer是人工说明性答案，actual_mock_answer是模拟端口的占位回答，二者都不是Qwen实测或新gold。gpu_used/model_weights_loaded/embedding_computed均为false；各SHA用于复现同一批输入和代码。version/date=null表示来源未登记，不推断。

### 1.2 接入真实模型调用（首版完成，下文保留各步交付记录）

以下1.2—1.4中的“待运行/已启动”为当时记录；最新真实结果以1.5.4—1.5.6为准。

#### 1.2.1 实现BGE编码与检索接口

**接口与CPU验收已完成，BGE真实推理尚未运行。** 新增retrieval.py：BgeM3Encoder延迟加载本地固定权重，CLS/归一化/无查询前缀，输入超长停止、不静默截断；DenseIndex绑定语料原文/来源版本/顺序、编码器/精度/配置信息，保存vectors.npy及manifest；DenseRetriever返回至多20条含稳定ID/原文/来源/rank/score的RetrievalHit。同分保留语料原序，不混用不同模型/版本/假真向量，不合并相近或相同文本的不同版本。模块导入不加载torch/Transformers，真实加载仅由显式from_local调用。

当前190段采用已有NumPy，不新增索引服务。retrieval_cpu_smoke.py使用明确标识的SHAKE256假向量：190段/1097题/21940条候选，来源/排序/预算/索引存取映射检查通过；未评价语义检索。结果artifacts/runs/01_baseline/03_bge_retrieval/bge_interface_cpu_20261105_02，假索引仅存该run的fake_index，不写入正式artifacts/indexes。新增16项检索边界测试，总52项通过；未加载模型、训练或使用GPU。真实BGE向量和编码质量仍按1.4检验，完整问答尚不可执行。

用户要求对示例result.json逐字段中文注释，因标准JSON不支持注释，原文件保持字节不变；同目录result.zh.jsonc为阅读版，69个字段/数组元素及所有行均附中文说明，去注释后与原值完全一致。说明覆盖null缺失、模拟值、配置上限/保底、证据位置和代码指纹，不把理想答案当模型实测或gold。

#### 1.2.2 实现SetR真实调用适配

连接只读三轮checkpoint-602、历史Prompt、临时编号与稳定ID映射、原始生成记录及严格解析。每次至多20候选，选中数量由模型决定，不改权重/Prompt、不继续训练、不因格式错误改用另一排名。

**接口与CPU检查完成，真实生成待夜间验收。** generation.py提供显式离线Transformers加载、SDPA/BF16、原始prompt/输出/token/finish reason/耗时与显存记录，超长显式标记不截断。model_ports.py的SetRSelector调用完全相同的历史模板；EOS合并模型配置和tokenizer终止ID，不把输出耗尽当自然停止。没有运行旧工程脚本或训练。

#### 1.2.3 实现Qwen三项职责及循环调用

同一Qwen分别实现句级提取、充分性/Gap判断、回答引用；按原文字符位置定位句子，不让模型改写证据。用共享生成调用器和不同prompt，接入已有三状态、A/B策略和Trace。Gap仅下一轮Query，不进入SetR；Judge/回答读取同一策略视图。原simulation入口保留模拟限制，新增真实入口独立控制运行，不能去掉限制后把示例冒充实测。

**接口与CPU检查完成。** QwenRoles使用pysbd英文分句并校验原文span，190段/956句的位置通过；SUFF_SYSTEM_PROMPT与固定S2G原文逐字相同。提取提示按已定接口不接Gap、不固定句数；回答采用已定answer/citation_ids JSON。pipeline.run_pipeline与run_simulation保留独立入口，共享同一状态转移实现；模拟入口仍拒绝真实ports，真实入口拒绝假向量/未加载后端。是否真实生成正确JSON、提前停止或保留足够证据，须读夜间实测，不以CPU测试替代。

#### 1.2.4 完成Qwen版本核对及运行配置草案

**运行文件身份与本次配置已核实。** 2026-11-05 HF公共API恢复可达，取得固定commit的blobs清单；scripts/verify_qwen_revision.py重新核验本地14文件，10个推理所需文件全部匹配HF LFS SHA256/Git blob。仅.gitattributes不同、configuration.json为ModelScope附加文件，均非当前Transformers推理读取项；不声称整包14文件完全相同，不更换/重下载模型。证书与官方元数据在artifacts/runs/01_baseline/01_assets_and_environment/launch_preflight_20261105_01，资产改为local并登记原下载路径。

experiments/01_baseline/04_pipeline_qa/smoke.toml为显式工程配置，不是生产默认：1张A100物理0/cuda:0，BF16，BGE批8/长度8192，20候选/4轮，B策略old_max6/new_min4/old_first/retrieval_batch，首10道原顺序问题不按标签挑选。文本输入上限16384、总上下文20480，SetR最多输出4096，其余各1024；greedy仅为工程smoke口径，不是官方S2G/Qwen质量设置。未引入新训练或科研对照，A/B选择及比例仍可配置，不决定研究赢家。GPU估计20–60分钟，代码准备另计，实际由日志记录。

### 1.3 在CPU上验收真实运行入口的工程规则

固定同一批题、只用假模型后端检查完整入口、句子位置、输入长度规则、标签隔离、编号/来源、当前证据视图、停止分支、原始输出/Trace和关键错误停止行为。先补齐工程问题，再准备GPU运行计划。代码可导入/测试通过不等于模型推理通过。

**首版CPU验收完成：64项测试通过**，新增12项模型端口/调用边界检查；原52项继续通过。另核验190段分句位置与离线tokenizer输入测长；未在CPU检查中加载模型。新真实入口experiments/01_baseline/04_pipeline_qa/run_smoke.py保存独立manifest/status/模型调用/逐轮Trace/逐题预测/review/指标；格式/长度异常不丢题继续其余题，OOM/身份/引擎/I/O关键错误停止，不自动重启。

### 1.4 按既定方案逐模块进行GPU小样本检查

用户已授权既定方案内的例行GPU测试，无需逐次确认；运行前报告目的、题量、卡数、参数和预计时间并检查资源。依次验证BGE编码/真实索引、SetR编号输出、Qwen提取/判断/回答，记录解析、长度、耗时和显存。若需改变模型、资料、实验假设或对照口径，先交用户审核；出现OOM、引擎/I/O/身份错误停止报告，不自动重启。

**2026-11-05 02:00（北京时间）已启动既定后台队列**：artifacts/runs/01_baseline/04_pipeline_qa/pipeline_smoke_20261105_01，tmux session=pipeline_smoke，socket=同目录tmux.sock，PID757543，物理GPU0单卡。启动确认时state=running/stage=preflight/0题完成，未把启动当模型成功；随后脚本自动核验文件、加载BGE建库、加载SetR/Qwen，先处理1题，再处理剩余9题，共10题。已确认当前不需要用户审批、找数据或登录HF。代码/config在运行中保持冻结，不持续轮询，明早用户要求时验收状态与结果。

```bash
cat artifacts/runs/01_baseline/04_pipeline_qa/pipeline_smoke_20261105_01/status.json
tail -n 40 -f artifacts/runs/01_baseline/04_pipeline_qa/pipeline_smoke_20261105_01/run.log
```

### 1.5 按既定方案运行完整多轮问答

使用固定cpgQA小题单，先运行一种显式演示配置，再核验另一策略的状态和证据视图；并不据此决定科研赢家。保存从实际Query到最终答案的全部逐轮Trace，检查自然充分停止、缺口检索、预算耗尽、引用和异常。正常单轮能回答的题不强制多轮，人工审核一批真实结果后才能称完整基线已跑通。

本次后台工程smoke采用B策略，A策略继续保留，不追加科研比较。验收文件：status.json、manifest.json、environment.json、model_calls.jsonl、traces.jsonl、predictions.jsonl、review.jsonl、result.json/metrics.json。格式/长度异常保留该题并继续；正常结束也可能是completed_needs_review，不能把“脚本结束”当“全部答案正确”。未做答案质量/论文方法优劣评测，训练/commit/push/HF上传均不执行。最终状态由明早验收，不预先保证10题全部有效。

#### 1.5.1 首批真实B策略结果与独立核验（已完成）

北京时间02:00:03—02:08:34，单卡约512秒：10题都有带引用的回答，9题判充分，1题达到4轮上限；2题自然进入多轮，共15轮、55次模型调用。190段真实BGE向量索引已生成。audit_smoke.py不读取标签，独立检查102条摘录的原文span/来源/ID、候选预算、SetR历史Prompt/解析、退出文档证据隔离、Judge/回答视图及引用成员关系，结果通过。原run内已归档14份经哈希验证的源码/config快照；结果与原预测不改。没有评估医学正确率、引用的语义充分性或创新优劣。

真实q:0第一轮已召回目标原文，SetR只选该段，提取完整228字符句，Qwen判充分并回答；与旧脚本示例“第二轮才召回”不同。真实q:2共3轮，工作集有加入和退出文档，最后充分；q:9共4轮仍要求更详细的检查清单，须分析缺口是否超出原问题。

#### 1.5.2 扩展A/B工程回归（已完成，不选科研赢家）

队列artifacts/runs/01_baseline/04_pipeline_qa/overnight_regression_20261105_01，PID758900/物理GPU0：先A策略原序前10题，再B策略原序后40题（q:10—49）。复用同一真实索引和权重，其余预算不改；旧新名额仅工程配置。run_smoke.py支持显式question_start/count与受身份校验的索引复用，每题完整state及源码快照新增保存；原10题结果保持不变。关键错误停止，无自动重启。

A子任务已完成（pipeline_smoke_A_20261105_01）：8个有效回答，q:2在第3轮因Judge返回非法category=action停止，q:9在第4轮因回答输出1024 token耗尽停止。两题未丢弃、未自动修复或替代排名；95条证据与54次调用的完整性审计通过。B后40题也已完成：35条有效回答，4条回答length异常、1条Judge异常；31题充分、4题轮数耗尽、9题多轮，共59轮/216调用，386条span完整性审计通过。不能据此称B优于A。

#### 1.5.3 逐项处理工程异常（保留原结果）

非法类别保持严格解析并登记；判断器是否过度扩大缺口需人工语义审核。长引用数组耗尽输出预算可用同一证据/原始消息单独测更大回答预算，作为工程诊断另存，不能覆盖原预测或悄悄改对照条件。回答正确性和语义引用支持未自动验收。

原输入长度诊断已完成（answer_budget_20261105_01）：复用A/q:9原始消息与同一证据，仅把回答输出预算改为2048/4096，两次均自然结束、18条引用通过严格成员检查；原A失败记录不替换。原非法category保持无修复。cpgqa_reference_flow.py在预测冻结后独立检查参考段/原文span保留，首批B的最终参考span覆盖8/10、A为9/10；两者不能当作答案正确率，也不据此判A/B赢家，未标注的替代原文可能同样能支持答案。5项span边界测试新增，总87项CPU测试通过。

全部1097题的BGE查询已实际编码，独立CPU评测前1/5/20条可接受参考段命中658/912/1030题（总分母1097）；不读标签做编码或排序。详细结果cpgqa_retrieval_evaluation_20261105_01，非独立冲突任务或QA准确率。GPU1后续回放队列overnight_followup_20261105_01已全部完成，无需重启。

#### 1.5.4 可选短引用接口与真实回归（已完成）

回答模型可显式接收E1/E2等短引用编号，输出后由严格双射恢复稳定证据ID；映射保存在Trace，原输出、历史候选/证据及来源身份均不改。旧stable接口仍为默认，call_local只在显式配置中启用；SetR Prompt/权重、Judge Prompt和检索缺口规则不变。

| 同题同模型预算的工程回归 | 原稳定ID | 可选短ID | 回答length异常 |
|---|---:|---:|---:|
| A首10题 | 8条格式有效 | 9条格式有效 | 1→0 |
| B后40题 | 35条格式有效 | 39条格式有效 | 4→0 |

两个新run分别为pipeline_smoke_A_short_ids_20261105_01、pipeline_regression_B_short_ids_20261105_01，均已结束。citation_transport_comparison.json确认各自回答前的所有轮次输入输出相同；A物理卡0→1、B均卡0，不据此作速度基准。输出token合计A3337→727/B11846→3303；编号变化也可改变措辞和引用子集，不宣称语义等价或质量提升。A的q:2和B的q:28 Judge异常仍完整保留，另有A1题/B4题达轮数上限仍不充分。

#### 1.5.5 工程与研究诊断（已完成探索，不定稿方法）

三轮/二轮分别在相同10题冻结候选上做原序重放/反序/两次洗牌，各40次调用全部格式有效。各自原序重放10/10一致；三轮其他三种顺序仅1/2/0题选中集合完全一致，二轮为1/1/1。说明候选顺序可能影响选择，仍需区分重叠等价段落和医学关键信息损失；没有证明树图不变性、医学错误或某checkpoint更优。

只读训练来源审计确认首50题33条历史训练、17条历史验证；因此所有cpgQA结果均是工程检查，不能作为独立泛化成绩。190段BGE真实索引及1097题查询已完成；Top20可接受参考段命中1030/1097，仅为该资料上的检索覆盖。

#### 1.5.6 本次验收结论与统一入口（已完成）

汇总artifacts/runs/01_baseline/07_acceptance_and_replay/overnight_acceptance_20261105_01/result.json及result.zh.jsonc。5批110次题目执行覆盖50道不同问题，101条格式有效回答；595次生成调用。5批均通过不读标签的原文span/候选预算/历史视图/引用身份完整性审计；113项CPU测试通过，110次历史缓存输出在当前状态机重放通过，未重写原预测。当前engineering_pipeline_executable=true、research_pipeline_ready=false。所有后台夜间任务已结束；验收未启动新GPU任务。

可验收范围是“真实多轮基线可执行、接口与来源映射可追踪”。医学正确性、引用是否支持答案、Judge缺口是否过度扩张和正式冲突创新效果仍待审核。二轮/三轮候选保留、训练暂停；无commit/push/HF上传。下一主任务2.1.2，不先穷举更多模型或自动定稿冲突机制。

#### 1.5.7 A策略的文档顺序视图与接口回归（2026-11-05用户确认）

**已完成GPU/CPU工程验收：** 15:19:19—15:27:16约477秒，10题/9条格式有效回答、8充分/1轮数耗尽/1Judge异常；15轮54调用。95条span及9次回答的文档顺序输入审计通过，新10次CPU缓存重放通过。同旧A短引用对照的45次回答前调用及证据payload完全一致；未评估医学质量。新增精确run/config授权门控及3项测试，当前124项CPU通过；本次已结束，后续GPU批准已清空，不能重复启动。以下保留接口和启动前范围。

用户澄清只保留每轮SetR输出的文档顺序，不给证据句子加排名或优先级。新增显式generation.document_order_mode="per_turn"，默认none保持旧接口。回答输入独立附document_selection_history，每轮仅含turn及按SetR原输出排列的selected_candidate_ids；证据正文/身份/来源/顺序均不变，不新增selection_events到单句、不设跨轮全局排名。系统提示只解释此字段含义，不能据文档历史ID添加不在EVIDENCE中的事实。Judge/SetR/Extractor输入、A累积及B当前证据视图不变；本次使用A回归，不据此选定最终科研策略。

121项CPU测试通过；旧5批110次预测经当前代码CPU缓存重放通过，原始预测不改。新配置experiments/01_baseline/06_document_order/smoke_A_document_order.toml继承原A短引用10题及全部模型/预算，显式增加文档顺序；拟在空闲物理GPU1单卡运行pipeline_smoke_A_document_order_20261105_01。结果以该run的status/result/integrity_audit为准，不能把CPU通过视作新接口GPU通过。字段展示与解释改变最终回答输入，后续质量结论须与旧A短引用同题比较，当前仅工程验收。

#### 1.5.8 实验目录整理（已完成，CPU操作）

按01_baseline/02_research和14个主题归档：24个脚本、8份实验配置移入对应实验目录；49个历史运行目录移入相同阶段/主题的artifacts/runs目录。各主题有experiment.toml及results相对链接，主运行器/审计/重放复用一份，configs根目录仅保留6份全局/本机配置。导航和依赖查询用scripts/experiments.py list/show，旧路径用resolve；详情见experiments/README.md。

历史507个常规文件/85,355,750字节迁移前后SHA一致，原始预测/Trace/日志/源码快照不重写；6批真实run的完整性审计及120次缓存CPU重放、124项CPU测试均通过。没有用GPU、删除数据、改模型或提交上传。迁移清单与整理前源文件在artifacts/runs/01_baseline/08_repository_organization/repository_organization_20261105_01。下一主任务仍2.1.2正式benchmark与独立资料审阅。

## 2 把可运行基线变成支撑创新的研究系统

### 2.1 准备正式任务和独立医疗资料

审计ConflictMedQA官方数据/代码/输出与评测定义；问题/标签与可检索知识库分离，按原始建议及变体分组审核划分。准备来源、日期、版本明确的多来源医疗资料，登记缺失和使用权限。历史cpgQA只作工程回归，不升格为独立泛化或多来源冲突benchmark。所需资料和权限缺失时先问用户，不编造标签或文献版本。

**原始数据已下载并核验，但正式benchmark尚未就绪。** 官方RDBH/DriftMed固定revision=5dcfe380f49c6f17f3c6ba5e25e0e958f9642f0e，5份原文件Git blob/字节/SHA校验通过，位于artifacts/data/raw/conflictmedqa/<revision>。数据卡限定Research Use Only，不自动分发。两个场景profile各4290条，correct/wrong各2145；配对offset2145的元数据均匹配，但场景内容/原建议归属仍需核查，不能只凭编号认定。纸面195建议对与发布194条（128 diabetes/66 hiv）不一致；原建议缺来源URL/日期/版本，不当作独立可溯源临床知识库。数据卡知识时点为2025-02；后续更新指南不应直接替换此时点的评测标准。

audit_conflictmedqa.py及artifacts/runs/02_research/01_conflict_benchmark/conflictmedqa_audit_20261105_01保存了全量计数、两个profile的2145配对复查表与词面建议匹配线索：v1有187/195位置槽位在22变体中至少18次匹配同一建议，v2为0/195，提示不能把v1位置分组照搬v2。词面匹配不是临床标签或自动纠错，不据此合并、重标或正式划分。独立conflict_metrics.py按论文Eq1—4实现ECDA/IKCR，8项合成边界测试通过；没有官方可执行评测源码，不能称官方代码复现。缺失/非严格布尔预测阻止出分，IKCR无active pair返回null，不能把全部拒绝当完美结果。

#### 2.1.1 独立指南与版本材料准备（已完成CPU首版）

[NIH官方档案目录](https://clinicalinfo.hiv.gov/en/guidelines/archived-guidelines/adult-and-adolescent-guidelines)确认两版HHS指南：2023-12-06/607页和2024-09-12/647页。原页面旧下载路径404，已由同一官方主机迁移目录取得PDF，URL/完整SHA/版本登记experiments/02_research/02_guideline_sources/corpus_candidates.toml。原始PDF位于artifacts/data/raw/guideline_candidates，1254页原文plain/layout两种提取及199项原生书签目录位于artifacts/data/derived/hhs_guideline_inventory_v1。原生目录不是TreeRAG算法；语料未进入正式QA，未标注临床冲突，未合并版本。另guideline_source_search_20261105_01已为来源复查建立两种提取的独立页级BGE索引，40条仅输入问题返回候选页，不读评测标签、不做回答或冲突标注。

独立artifacts/envs/documents（Python3.11.15/pypdf6.21.4，PyPI wheel哈希锁定）仅做CPU文档准备，不覆盖inference环境。run guideline_inventory_20261105_01约90秒完成。两种提取的非空白字符多重集1254页全部相同，但阅读顺序均有差异，不能凭“字符没少”认定医学文本/表格已正确；需选定提取方式并视觉审阅。guideline_version_review_20261105_01准备40对唯一同名书签的目的页供人工对照；未匹配/有歧义项保留，不把文字差异自动标成医疗冲突。

官方HF数据7次公开提交历史已保存，建议文件在首次上传commit=6d8cbedc…即与当前相同Git blob=d9242d52…，因此194条并非本工程漏下载，也没有在已公布历史中找到另一份195条建议文件。两个公开profile的命名不能证明实际生成模型；最终采用哪版、如何审核原始建议分组以及独立指南范围，仍需用户审阅。不生成猜测的第195条建议或答案。

#### 2.1.2 审阅正式任务、来源范围和分组（待用户判断）

**2026-11-05 Benchmark专项审计已完成，协议待确认：** [docs/benchmark_audit.md](benchmark_audit.md)。用户明确Conflict为广义医疗知识差异/演化，涵盖条件、人群、阈值、推荐强度、治疗替换和补充；ConflictMedQA仍是首轮主Benchmark，MedKIT提高为下一阶段优先，HealthContradict只作严格相反证据专项，ASCOBench/SentryLine先审计可获取性。现有Baseline权重、A/B循环和配置均未改，未启动GPU。

- 固定62份公开数据/源码文件并校验，35份上游源码Git blob一致；最终CPU结果为本主题results/public_benchmark_audit_20261105_04。新增独立审计环境仅pyarrow19.0.1，129项CPU测试通过。
- ConflictMedQA两个profile各4290条，但正式论文对应版本仍未确认；公开advice194条vs论文195，v1/v2有疾病元数据错位线索。先审阅v1+194来源的公开版适配提案，不擅自升级为官方复现或修标签。
- MedKIT6196条、154冲突行/66组，匿名/正式Parquet相同；1834行引用日期晚于行date，259行2025前锚点含2025后引用。论文clean与代码保留最新的过滤需对齐，不能自动拿最新研究当临床真值。
- HealthContradict最终81题/920对，可恢复1840来源ID；完整长文超当前输入预算，未切段或截断。ASCOBench315行实际96对话ID/288唯一轮次键，27重复键均有内容差异，1空gold、1异常role；暂列协议澄清参考。
- **下一唯一任务2.1.3（待本节审阅后）：固定获准的Benchmark适配、来源时点与独立评分口径，CPU演练后再逐批申请GPU；拟议Smoke为10对/20场景。** 当前未冻结正式样本/划分或激活corpus；正式IKCR须先审核配对。

**TODO（用户2026-11-05要求先暂缓，稍后手动检查；不以等待时间代替答复）：**

- [ ] 补充师兄使用的TreeRAG准确仓库链接，确认是否作者源码或团队复现；不使用未确认同名仓库替代。
- [ ] 有空时尝试手动下载ADA2025官方指南，告知本工程内文件路径；PMC PDF验证码/官方CDN403记录为待处理，不绕过、不用其他非官方权重或来源充当替代。
- [ ] 确认是否可请老师、师兄或医学背景同学协助核对少量来源/冲突样本；40行空白表在artifacts/runs/02_research/02_guideline_sources/guideline_version_review_20261105_01/annotation_template.csv，尚无临床标签。

先审阅两个profile的内容/建议归属差异，确定正式任务版本与原建议分组；再选定截至时间、独立指南范围及少量临床正确性审核方式。已准备的原始资料不等于已批准知识库，不预先划分训练/验证/测试，不把合成wrong建议充当历史权威指南。TreeRAG团队仓库精确链接仍待补充；无需重复下载已经核验的基线权重。

prepare_conflictmedqa_interfaces.py已把两个profile各4290题整理为严格白名单的问题输入，标签与offset配对候选独立保存，位于artifacts/data/derived/conflictmedqa_interface_candidates_v1。原始标签值保留，Yes/No布尔表示仅按官方卡的一一映射转换；没有选择profile、生成可信原建议group、划分train/dev/test或创建检索corpus，manifest.ready_for_model_inference=false，正式指标入口仍拒绝未审核pairing。官方卡的“current”相对于2025-02知识时点该怎样写入模型任务提示，须明确后再跑正式任务。

audit_question_overlap.py核查历史训练provenance：1097题有1040训练/55验证/2未找到记录；当前前10题全部在二轮训练记录中，前50题33训练/17验证。179个原来源组未跨其原split，不改历史划分。结果training_overlap_20261105_01；“未找到记录”不能当作证明未见过。所有cpgQA工程及顺序诊断均不宣称独立泛化。另已定位22条v1场景涉及PCV13而194建议文件无此词项，记录advice_gap_observation.json，作为195/194差异的复查线索，不重建缺失建议或改标签。

#### 2.1.3 固定Benchmark适配、独立评分并申请首轮Smoke（待2.1.2审阅）

##### 2.1.3.1 比较公开版本、完成EDA和可追踪性检查（CPU已完成）

**此前版本调研记录：当时曾讨论将ConflictMedQA作为首个Benchmark，最新任务纠偏已暂停其主任务适配，见2.1.3.2及审计第13节。** 本步完成版本比较/EDA、双版本候选输入核验与离线逐题查看，未冻结正式语料/评分或使用GPU。报告第11—12节保留说明；EDA核验8580条双版本候选记录，不是推理题量或独立事实数。

- HF有两套4290场景profile和共用194对建议；更名未改Git blob，无发布tag。近30天624/累计1231为全库统计，没有逐profile下载数。核实外部实验复用至少2项：CRAFT场景（profile未知）、WK-Drift194建议衍生任务；OpenAlex11条引用不等于11篇实验使用。
- 作者HF社区2026-05-12明确支持correct建议作为RAG KB，解决原料用途疑问，未解决194/195、论文正式profile和临床版本问题。用户仍未选择默认方案。
- 本地离线viewer在experiments/01_baseline/07_acceptance_and_replay/view_pipeline_run.py；已生成pipeline_trace_viewer_20261106_04/viewer.html，原10道真实cpgQA/54调用的输入输出和来源匹配通过，无新推理或读标准答案；未保存的查询向量不能离线重算。JS语法/10题DOM逻辑及136项CPU测试通过，未做浏览器视觉验收。
- 远程网页访问已补：下载自包含HTML或VS Code转发8765；本机只读HTTP服务GET200/原文件SHA一致，状态记录viewer_access_20261106_01。用户本机浏览器仍需执行下载或端口转发，不把服务器连通性当视觉验收。两版场景均无官方独立train/dev/test划分，共用advice关系见审计11.5.1。

##### 2.1.3.2 按病例问题与多来源差异证据重新核对主Benchmark（进行中）

###### 2.1.3.2.1 明确冲突位于检索证据侧（已按用户澄清修正）

Q为患者病例或临床问题；检索语料包含同一/相似情境下不同版本或条件的方案。系统需依据患者条件、来源、发表/生效时间和替代关系选择证据，给出适用于指定时点的答案及引用；不能仅按年份选新或无依据拼接。ConflictMedQA+194条correct主要测试场景建议与正确知识对照，不能直接证明该能力，暂停主Benchmark适配。此前选公开v1保留为历史选择，原数据/EDA/候选包不动；既有Baseline与优先候选A方向不变。

###### 2.1.3.2.2 用真实样本核查任务匹配（CPU已完成）

从已审计的ASCOBench/MedKIT/HealthContradict检查真实“问题—有差异的原始证据—来源/版本/时间/条件—参考回答或裁决依据”。逐项说明是否完整：是病例/临床决策还是事实分类，差异是否真实、能否盲检索、是否有可核查答案与证据支持、哪些缺项需要人工信息。ASCOBench的版本指南、MedKIT的治疗比较更新、HealthContradict的相反文档各作候选核查，不自动把任何一个定为替代主Benchmark，也不自动生成冲突gold或修复时间。

2026-11-06新一轮已完成：docs/benchmark_audit.md第13节统一报告TempoMed、MedEvidence、TRIAGE-Bench的实际EDA、来源/版本/标签与真实样本数据流，并复核原三候选及受限线索。TempoMed721题/322配对/557原文全部取得并核对身份；MedEvidence284题/100综述/329研究；TRIAGE2000/verified400和16000已发布预测重算。最终evidence_benchmark_eda_20261106_02核验706个输入、140项CPU测试；无新推理/embedding/正式划分。建议首选审核TempoMed，未替用户定稿。

###### 2.1.3.2.3 首轮TempoMed候选预处理与质量审计（CPU已完成）

用户2026-11-06明确先做TempoMed-Bench，首轮数据集选择已确认。已补核公开使用情况与成绩：HF MCQ近30天26次下载、轨迹15次，GitHub 7 stars/1 fork；Semantic Scholar收录3条引用，OpenAlex为0。已确认ChronoEvo复用轨迹，CLEAR与Stale-Document Poisoning仅相关引用，尚未核实外部721题复测分数。原论文表1直接答题与表3Agentic结果分开；表3 GPT-5+ToolUniverse当前85.30%不当作与本工程直接可比的统一SOTA。详细依据见审计13.2.5，公共API快照tempomed_usage_20261106_01。

用户授权继续预处理、质量检查与评估计划。prepare_tempomed.py和tempomed_preparation.toml已生成artifacts/data/derived/tempomed_preparation_candidate_v2：721问题/独立标签、557来源、140353原始块全部保留；71447内容块按草案512/64 BGE token切为72533段，不静默截断。另有2662表格XML单元格视图、逐题质量/词面定位线索、自包含audit/review.html；词面线索不是BGE输出、临床支持标注或gold证据。v1为前期版本，两个版本的输入/标签/corpus字节相同。原数据不修改，不激活索引，ready_for_model_inference=false。

发现7题题干显式目标年与Year_current不一致（275、276、309、310、311、313、314）；9题关联非诊疗标题，6题双方同年，1866表格有跨行/列，14046候选少于16 token；不同来源相同文字636组未合并。出版年与指南命名年不一致不能全算错误，没有自动筛题/修标签。idx2/30四处原文文字及引用坐标已抽查，不扩大为721题全临床复核。无官方gold span也能验证引用回原文，但不能自动算可信的句级证据Recall。审计13.2.6给出质量、数据字段和待审核评估草案。

最终结果tempomed_preprocessing_20261106_02：561输入/13输出指纹与官方题目Git blob、全部72533候选回原文、721问题/标签及共享白名单通过；149项CPU测试、14主题登记通过。无模型加载、embedding、GPU、训练、commit/push或上传。优先候选A保留。

###### 2.1.3.2.4 上下文切块与首轮评测口径确认（已完成，异常保留待人工审核）

用户同意纳入语义和上下文标准后，prepare_tempomed_context.py与tempomed_context_chunking.toml已完成CPU全量重建：artifacts/data/derived/tempomed_context_candidate_v2共35906块，保留同文献同章节原段/完整句、表格原生表头/脚注及紧邻显式条件引导语，整块展示仍≤512 BGE token。逐段来源映射支持多个原文段落/XML节点，不伪造单一原文坐标。问题、标签和来源分组字节不变，原72533段及上游资料保留；新版本依赖旧资料不能单删。161项CPU测试与14主题登记检查通过；结果tempomed_context_chunking_20261106_02，前后对照audit/comparison.html和集中报告13.2.7。超长句/表格行、未能重复的全部脚注/标题、5张无文字图片表格等显式登记；规则保留上下文不等于医学语义保证或检索收益。未用GPU/加载权重/建索引。

用户随后逐项确认的首轮口径见审计13.2.8及tempomed_evaluation.toml：统一557篇/35906块检索，不提前给每题两篇PMID、不设资料截止时间；721题及原标签保留，异常以后人工审核决定是否另报子集。Smoke用一份固定打乱；正式原题＋两份A—D固定打乱、E固定，共2163次答题/721原问题，保存映射，全部规定实例ACC包含弃答/无效。保留完整中间Trace，预留医学审核接口，不新增医学judge。不训练、不强行建立训练/验证/测试划分；小样本只是工程Smoke，若后续按答题结果调整方法再审阅开发/评测隔离。GPU仍逐批另批，创新机制和对照分歧仍由用户判断。

###### 2.1.3.2.5 固定输入、MCQ评分与CPU演练（已完成）

用户要求先清理experiments，已确认移除6份旧ConflictMedQA/一次性诊断脚本及专用测试；另按“能合并的合并”将两个CPU检查入口合成cpu_smoke.py的loop/retrieval模式。当前TempoMed、共用函数和数据依赖保留。入口清单已整理，153项CPU测试与14主题检查通过；可恢复备份在experiment_cleanup_20261106_01，旧文件可用scripts/experiments.py resolve定位。清理完成后继续下列CPU适配，不另开实验方向。

用户随后要求按Benchmark分目录，13份专用/共用文件已迁到03_benchmark/tempomed及common；历史结果留原处，旧路径可resolve，原代码和指纹在benchmark_layout_20261106_01。新入口benchmark.py统一prepare/check/simulate/score，原始数据不改，核心模型/循环代码不变。

| 内容 | 当前交付 |
|---|---|
| 数据版本 | artifacts/data/derived/tempomed_mcq_v1；721题×原序/打乱1/打乱2=2163实例 |
| 语料 | 557篇/35906块，通过链接复用context_candidate_v2，不复制大文件或按题限制PMID |
| 选项 | 固定种子17/29与问题稳定ID；A—D两份不同非原序排列，E固定，映射仅评分侧 |
| Smoke | 原文件顺序的shuffle_1首1题/10题，名单已记录；不是训练或官方验证集 |
| 评分 | 全实例ACC，弃答/无效/缺失保留分母；重复/额外ID停止；分排列报告 |
| 接口 | MCQ回答格式沿用现有Answer/citation_ids；复用A循环与逐轮文档顺序，保留多段来源和空白医学审核字段 |
| CPU结果 | 10题/20轮/70次模拟角色调用，完整消息/Trace/引用；不是模型预测，accuracy=null |
| 检查 | 160项CPU测试、16主题登记通过；原标签/解释/语料不变 |
| 仍待做 | 真实模型运行入口和GPU参数配置；runtime_ready=false，未建TempoMed索引，无GPU授权 |

集中说明见benchmark_audit.md 13.2.9；结果在artifacts/runs/03_benchmark/tempomed/mcq_preparation_20261106_01与cpu_loop_20261106_01。

###### 2.1.3.2.6 运行TempoMed真实Smoke（已停止，1/10题完成）

| 项目 | 本批内容 |
|---|---|
| 授权 | 用户“可以 跑smoke吧”；只批准本批，不包含重跑、训练或正式全量 |
| 入口/参数 | experiments/03_benchmark/tempomed/run_smoke.py、smoke.toml；复用现有模型/循环和逐批授权门控 |
| 数据 | 557篇/35906块整库索引；固定shuffle_1首1题排错，再共10题；不按gold挑题 |
| 模型/预算 | 物理GPU0单张A100 80GB、BF16；BGE批8/长度8192；A策略、每轮至多20候选、最多4轮；原有生成预算不变 |
| CPU检查 | 165项测试、16主题及数据检查通过；10题BGE输入最大400token，未加载模型检查 |
| 运行位置 | artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_01；status.json和run.log记录实际阶段，PID930557 |
| 后台 | 2026-11-06北京时间19:16:14—19:25:04，约529秒；进程已退出、GPU释放 |
| 验收 | 保存候选/原始调用/逐轮证据与多段来源、文档顺序和引用；冻结预测后独立计分；首题无有效选项或关键错误停止，不重试 |

没有改Baseline权重、SetR Prompt或循环逻辑，没有增加冲突识别模型。35,906条真实向量已保存；首题4轮达到上限，输出C/10条引用，但Judge仍判不足。第2题第3轮来源映射KeyError('passage_id')，未完成10题、没有整批ACC。原记录不改，原授权快照在该run/source_snapshot；当前smoke.toml清空授权，准备复用索引重测。

###### 2.1.3.2.7 检查失败原因并完成CPU修复（已完成）

| 内容 | 结果 |
|---|---|
| 原因 | 运行接口只读出BioC的text/infons，漏了表格解析需要的passage_id；准备阶段的完整block未触发此问题 |
| 修复 | benchmark.evidence_sources补字段；save_trace在映射错误时先留原轮记录再抛错；不跳过异常、不修医学标签 |
| CPU检查 | 167项测试；557篇35906块、348986处来源（含149784处XML）全部通过真实接口映射检查；未加载模型 |
| 新入口 | benchmark.py check-sources --prepared <版本> --output <新结果.json> |
| 记录 | artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_01_cpu_fix_01；失败原run与索引不覆盖 |

###### 2.1.3.2.8 复用索引重测同10题（已获批、已启动）

| 项目 | 本批内容 |
|---|---|
| 授权 | 用户本次“批准”；smoke.toml仅批准smoke_A_20261106_02，不含后续重跑/全量 |
| 数据 | 721题中按原文件顺序取idx0—9，使用shuffle_1；不按答案挑题；每题仍检索557篇/35906块完整库 |
| 资源/参数 | 物理GPU0/A100 80GB单卡、BF16、同权重、A/20候选/4轮、原生成预算；启动前GPU0为0MiB/0% |
| 复用 | 已完成的真实索引，经DenseIndex身份检查后使用；不重新编码语料，仍用BGE编码逐轮Query |
| 启动 | 北京时间2026-11-06 21:39:57，PID935394；run=artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_02 |
| 后台/进度 | tmux socket=artifacts/tmux/tempomed_smoke_02.sock，session=tempomed_smoke_02；status/run.log记录实际阶段，启动确认时preflight/0题 |
| 预计 | 20—40分钟，先1题再共10题；停止规则不变，不自动重试；启动不代表通过 |

###### 2.1.3.2.9 检查重测结果和下一批评测范围（已完成）

检查10题完整调用、逐轮证据/表格来源、文档顺序、引用和独立ACC；格式/预算异常保留，不把Smoke正确率当全量成绩。不自动扩大到2163次、改Prompt或选择新的对照，后续GPU逐批另批。

| 项目 | 实际结果 |
|---|---|
| 运行 | smoke_A_20261106_02，北京时间21:39:57—22:02:16，22分19秒；10/10有格式有效答案 |
| 评分 | 8正确/2错误（idx5、7）；ACC=0.8，仅shuffle_1工程Smoke |
| 停止 | 3题充分（3正确）；7题4轮上限（5正确/2错误），不是7题全错 |
| 调用 | 31轮、103次真实生成：SetR31/提取31/Judge31/回答10 |
| 检查 | 112条逐轮摘录原文span、10次回答文档顺序/引用、103次调用对齐、115原文片段（含4XML）检查通过；10题CPU缓存重放及独立计分一致 |
| 位置 | 原run的metrics/integrity_audit.json；独立结果与viewer在smoke_A_20261106_02_acceptance_01 |
| 限制 | completed_needs_review；没有医学引用支持判定或全量/创新结论。原结果不改，批准已清空 |

等待期间按用户要求整理tests：共用检查放common（100项）、Benchmark专用放benchmarks（44项）、研究预备接口放research（23项）。19份/167项完整保留并通过，全量和分组命令均可运行；不是医学题正确率，未改变本批Smoke源码或参数。原件与映射在tests_layout_20261106_01，说明见README的CPU检查部分；此项不新增研究队列。

###### 2.1.3.2.10 检查Gap与错题，准备全量Baseline配置（检查已完成，待审核后续安排）

先用已有记录检查7题轮数耗尽、idx5/7错误的候选/选择/证据/Gap，不调用新模型、不擅改Prompt/预算/标签。再准备721题×3排列=2163次答题的固定配置、分批保存与CPU入口检查、耗时和用卡计划，用户逐批批准后执行。小样本耗时仅供粗估，不直接承诺全量时间；不因已见10题表现自行选方法或划分。

**2.1.3.2.10.1 错题与异常检查：已完成。** diagnose_smoke.py及smoke_A_20261106_02_diagnosis_01记录10题逐轮统计；集中说明benchmark_audit.md 13.10。idx5条件性建议已传到回答模型但选错；idx7目标版本文档已召回/选中，提取环节漏关键句。21额外轮18轮无新证据，6题11轮状态重复；未改原结果、模型、Prompt或循环，未用GPU。7道不足不自动认定全部Judge误判，具体临床充分性与因果仍待验证。

**2.1.3.2.10.2 提交最小对照与全量配置的取舍：下一步。** 将信息保留、MCQ充分性和重复状态处理作为独立候选，用户审核后再决定是否先做小对照；保留现状Baseline，不自行把多个改动捆绑或定稿创新。全量入口/分批配置仍待准备，后续每批GPU另批。

### 2.2 定义创新假设、方法与预先验收指标

围绕“结构表示不变的证据集合选择”核查最接近工作，明确哪些变化只改变呈现、哪些改变事实/候选，定义稳定性、信息覆盖、冲突保留和来源引用指标。提出可实现的选择机制和对照，先交用户审核，发生分歧由用户决定，再扩建系统。把结构字段丢掉后相同输入得到相同输出，不能直接当作有意义的新不变性机制；现有相关性SetR未实现冲突识别。

已启动探索性顺序诊断selection_order_probe_20261105_01，PID760673/物理GPU1，10题冻结首轮候选×原序重放/反序/seed0/seed1，共40次SetR调用。原问题、20条候选内容、三轮权重、Prompt、BF16和输出4096预算保持不变；不读标签，恢复稳定ID后记录集合完全一致/Jaccard与异常。它只诊断顺序敏感性，不是树图不变性验证或新方法。结果待读status/result，不能预设稳定。

三轮40调用现已完成：原序重放10/10集合一致，反序/seed0/seed1分别仅1/2/0题集合完全一致，平均Jaccard约0.532/0.621/0.623，无格式异常。是顺序敏感性的初步信号，不是医疗准确率；等价/重叠原文可能解释部分集合变化。已另启动保留的二轮E1同候选40次诊断selection_order_round2_20261105_01，PID762491/物理GPU1；本地10个运行文件16,077,915,701字节完整指纹已先核验，不训练、不换工程默认版本。新诊断按同一模型原序重放比较顺序变化，不把权重差异和顺序效应混为一项；最终模块版本仍待决定。

初步相关工作边界（需继续读全文，不代表系统综述已完成）：

| 已核实一手来源 | 与本方向接近的部分 | 我们仍须明确的区别 |
|---|---|---|
| [SetR](https://aclanthology.org/2025.acl-long.861/) | 针对问题信息需求选择证据集合 | 已有能力不算我们的新方法 |
| [Stable-RAG](https://aclanthology.org/2026.acl-long.1188/) | 文档顺序变化与生成稳定性 | 仅做顺序一致/投票不足以定义新颖性 |
| [FRESCO](https://aclanthology.org/2026.findings-emnlp.54/) | 时间变化和语义冲突下的重排 | “优先较新文档”已有直接相关工作；临床适用性不只由新旧决定 |
| [CARE-RAG](https://arxiv.org/abs/2507.01281) | 提炼外部证据、冲突驱动摘要 | 新增摘要/Judge不自动构成区别；其QA Repair不照搬修改本项目gold |
| [(D)RAGged Into a Conflict](https://research.google/pubs/dragged-into-a-conflict-detecting-and-addressing-conflicting-sources-in-retrieval-augmented-llms/) | 冲突类型及相应回答行为 | 需区别真实版本冲突、适用条件差异、错误干扰及证据不足 |

待用户审阅的研究定义草案：在同一批原始事实/来源/版本/适用条件不变时，改变树路径、图节点命名/遍历顺序或组织方式，选择与回答必需的证据应尽量一致，且不能把冲突另一方无意删除；事实、来源、时间、版本、适用人群改变则允许合理改变选择。需同时测试稳定性和医学有用性，避免恒选全部/空集取得虚假稳定。跨后端改变实际召回内容属于检索质量差异，不能混作表示不变性。

#### 2.2.1 不变性的可检验边界（研究草案，待用户审阅）

不变性的对象是最终指向原始来源的证据集合，不能只比较每轮临时[1]/[2]编号，也不能只要求最终答案字面相同。先固定问题、同一批原文及来源/版本/适用条件、模型与预算，再规定允许的表示变换。

| 变换 | 是否作为首版不变性测试 | 原因 |
|---|---|---|
| 节点别名更换、同内容序列化顺序变化、同一父子关系用等价容器表示 | 可以准备候选测试 | 应保留同一事实、来源及关系语义；先恢复稳定原文身份 |
| 树节点搬到另一个适用人群标题下 | 不能直接要求不变 | 标题可能改变药物/建议的适用条件 |
| 图关系方向/关系类型变化、删除事实边 | 不能视作纯表示变化 | 可能改变医学关系或推理所需信息 |
| LLM摘要/压缩后文本变化 | 不能默认等价 | 可能丢失否定、阈值或例外，须另审摘要保真 |
| 平面/树/图召回到不同原文 | 分开测检索质量 | 已改变可用事实集合，不只改变呈现方式 |
| 日期、指南版本、适用条件或原文事实改变 | 应允许合理响应变化 | 不能通过强制一致使系统忽略真实知识更新 |

顺序Jaccard/集合一致率只作稳定性指标，必须搭配有来源标注的信息覆盖、冲突双方保留、证据可追溯、回答依据与成本。恒选全部、空集或稳定地选错都不能算成功；没有相关标注就不伪造相应Recall/临床正确率。相同文本的不同版本仍保持独立，段落边界或重叠内容导致的ID差异需与真正信息丢失区分。

#### 2.2.2 方法验证的两层设计（研究草案，未作为正式对照启动）

先做选择器层：同一批冻结候选/同题/同预算，比较表示变换前后的原文选择和临床关键信息保留；标签只供独立评测。再做完整循环层：同语料与模型、同最大候选/轮数/token等约束，允许S2G自然决定下一Query和停止，报告实际总召回、调用、token、耗时和异常。不能为了展示多轮强制Judge“不充分”，也不能把额外调用带来的收益都归因于结构机制。

医学冲突需先区分真实指南版本变化、适用条件差异、推荐强度差异、合成错误干扰和单纯证据不足；新日期不自动代表对某个患者更适用。SourceRef中的文档日期不能冒充每条建议的最后更新日期。当前Registry只登记外部已标注的潜在冲突；新增自动识别、保留另一方或停止门控均应清楚定义，最终方案由用户审阅。今晚没有训练/发布新的冲突识别模型。

### 2.3 接入研究必需的结构检索后端

按2.2已确定的方法需求，先复现并接入一个结构后端，核验官方源码、固定版本、建库过程和原文溯源，再做另一结构的受控对照。TreeRAG作者仓库仍需确认；不拿同名项目替代，也不把来源不完整的图摘要当原文。结构后端返回同一候选契约，编码器与建库身份单独记录，保留不同版本冲突来源。当前不先展开树图优劣比较或所有模型组合穷举。

准备已有进展：MedGraphRAG独立sparse Git checkout固定既定commit，206文件blob一致、188份Python AST通过；未导入执行、未安装旧依赖、未连接Neo4j。上游Python3.10.9/torch2.4/Transformers4.44等旧环境不覆盖当前Qwen推理环境。seq_ret只给gid，ret_context/link_context生成关系描述，须从建图阶段补原文锚点；merge_similar_nodes覆盖属性，three_layer_import.main会调用清库，不能直接接现有数据库。快照、完整审计和排除项见configs/upstreams.toml。TreeRAG论文/ACL/标题检索仍未确认作者源码，等团队提供准确链接，不用同名仓库替代。

structure_contract.py实验性CPU原文溯源适配器已准备，10项边界测试通过：恢复原始段落、保留同文本不同版本、无原文锚点拒绝、图描述不冒充原文、查询遍历变化不改变候选身份、完整扩展留History而SetR池≤20。静态结构关系由索引目录固定，动态命中路径另记Trace，避免同一候选ID因每轮路径不同而身份漂移。真实190段的章节归属fixture可恢复190段；这只是接口检查，未建临床实体图、未复现TreeRAG或MedGraph算法，也不是不变性创新。当时82项CPU测试通过；当前总113项，见1.5.6。

audit_medgraph_contract.py对固定源码的4个纯函数节点做了假数据库/假LLM评分的CPU执行检查（不导入上游模块、无真实数据库/API/GPU）：确认seq_ret给gid，ret_context/link_context给关系描述、不含原文及位置。result在medgraph_contract_20261105_01。该结果进一步说明接入需要建图阶段原文锚点，不能称完整官方复现；源文件保持原样。

#### 2.3.1 TreeRAG论文接口的准备边界

已从原PDF第15页提取并视觉核对Figure9/10的原始JPEG（非改写/生成图，路径及SHA在source_audit_20261105_01）。其分块要求为连续同主题段落组织、添加层级标题，同时保留正文与原顺序；embedding使用上级标题作为上下文。未来必须分别保存原文及位置、LLM生成标题、用于embedding的派生文本和建树轨迹，不能把生成标题/摘要当原文证据或静默修复丢失内容。当前cpgQA输入reader限定embedding_text=原文，新Tree数据需要明确的新schema，不能去掉旧数据保护后混用。

tree_traversal_contract.py仅准备Algorithm1在“已提供group/leaf索引＋已知intent标记”下的CPU分支；6项测试通过，真实190段的章节fixture有5组。它没有实现LLM Tree-Chunking、意图判断、标题前缀编码、作者reranker或完整官方检索。遍历扩展后可超过20段，必须另定候选预算/重排策略并保存完整扩展历史；不能把任意完整子树算作1个短候选，也不让SetR一次读超过20段。需要的reranker及局部LLM适配属于后续明确配置，不自动下载或把本地Qwen替换Qwen-max后称官方复现。

### 2.4 实现创新机制及配套数据接口

已准备独立claim_conflict_contract.py接口草案及7项CPU测试：用原文精确位置标记claim，允许同一段落内两条不同claim登记外部潜在冲突，记录来源/版本/处理状态与历史；退出当前证据视图不删历史。最新fixture结果claim_registry_contract_20261105_02。此草案未接主循环，不自动识别/裁决冲突，不改变Judge停止规则，正式机制仍须审核。

在已通过的候选/证据/记忆接口上加入2.2定义的机制，记录与基线不同的部分。Conflict Registry由仅登记外部冲突逐步扩展，但新增识别/保留/停止规则必须明确标注，不默认已解决医疗真假判断。知识库自动写回与训练不列为当前必做步骤；确需训练另行论证、报告并获批准。

## 3 形成可审核的科研证据

### 3.1 固定条件运行基线与创新方法对照

顺序为普通RAG→S2G式循环→加入SetR的A策略→B策略→创新方法。固定任务/资料范围、模型和评测口径；比较选择器时固定候选，比较检索结构时控制编码器和预算；多轮报告总检索量、token、调用与时间，不能把额外预算收益归为创新。实验设计和对照变更交用户审核，通过后的机械执行及GPU测试不重复请求批准。

### 3.2 做消融、稳定性、冲突和成本分析

拆开验证旧新重选、证据视图、句级提取、结构信息及创新机制各自贡献；检查回答质量、充分性误判、冲突双方覆盖/保留、版本适用性、引用与开销。有标签才计算相应指标，不伪造Recall；按来源组和有效统计单位分析结果，不把小差值直接称显著。

### 3.3 固定结论、版本和复现材料

依据结果决定最终模块版本；二轮E1与三轮checkpoint均保留，没有默认三轮最好。汇总复现范围、异常、数据/源码/权重/prompt/环境/预算身份和关键限制，保留原始输出。准备用户可手动审核的提交和正式结果，不自动commit/push/HF上传。MemFit或自动知识更新仅在已有结论支持确有需要后再单独规划。

## 4 资产、接口和历史调研参考

以下保留原有方案、出处和演进记录，供上述唯一队列查阅；其中带日期的早期状态/授权不覆盖第1节和AGENTS.md的当前事实。循环A/B继续表示两种策略，非阶段编号。当前52项CPU测试通过，BGE接口已写好但未实际推理；完整真实pipeline仍不可执行，Qwen HF身份与真实模型验证未完成。

### 4.0 首版组合与优先级参考（2026-10-30）

当前先搭建一套可运行的完整多轮 QA pipeline，不优先比较 TreeRAG 与 MedGraphRAG，也不等待两者复现完成。它们和更大范围的模型比较延后到首版跑通之后；下文候选调研保留为参考，不是首版必须执行的实验队列。

| 首版职责 | 基线组合 | 决定状态 |
|---|---|---|
| 文本编码和普通检索 | `BAAI/bge-m3` 的 dense（稠密向量）模式，加平面向量索引，每次候选预算20 | 已下载，固定HF内容身份核验通过；未加载模型或生成索引 |
| 检索结果 → SetR | 确定性候选数据适配器：文本、编号、稳定ID、来源版本和结构字段 | CPU循环接口候选池/编号/解析已有CPU实现；真实检索模型适配仍待完成，不新增embedding |
| 证据集合选择 | `setr_round3_epoch1`，即三轮 `checkpoint-602` | **用户已确认作为工程起点**；二轮 E1 保留，最终科研版本仍未定 |
| S2G式充分性与缺口判断 | 复用 `Qwen/Qwen3-4B-Instruct-2507`，以独立提示词输出充分性和缺口 | **用户已确认提示词判断器，不新增训练**；不加载原Llama LoRA，不是官方微调判断器复现 |
| 句级提取与最终回答 | 与判断器共用同一份 `Qwen/Qwen3-4B-Instruct-2507` | 官方ModelScope分发14文件已下载并校验；与既定HF commit逐文件对齐待完成，尚未加载或验证职责效果 |
| 记忆、循环、引用和记录 | 共享代码实现逐轮证据累计、预算、原始输出持久化和独立评测 | 不额外引入 MemFit 或训练新模型 |

这里有两种完全不同的“适配器”：**候选数据适配器**是普通代码，用来衔接检索结果和 SetR；**S2G LoRA adapter**是作者提供的训练权重，依附于指定3B底座。两者都不是另一个 embedding 环节。BGE 本身已承担查询与文档的向量编码。

最新替代决定：Llama申请被拒后，首版不再依赖其底座或官方LoRA。Qwen是[公开且无需受控访问申请的模型](https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507)，一份权重按三个独立提示词承担判断、提取、回答。保留S2G多轮机制与接口设计，不将通用模型的提示词判断等同于作者训练过的S2G-Judge；判断质量、解析率和停止行为都需单独验证。此决定不授权GPU运行或任何训练。

Qwen3-4B-Instruct-2507 的选择理由是纯文本、4B、仅非 thinking 模式，便于首版接口和输出预算管理；这是工程建议，不代表已证明医疗任务表现最好。[官方模型卡](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
BGE-M3 首版仅使用 dense 向量，不同时增加 sparse/ColBERT 混合检索或额外 reranker；原理和接口见[官方模型卡](https://huggingface.co/BAAI/bge-m3)。BGE、Top20、医疗 SetR 和 Qwen reasoner 的组合属于本工程适配，不宣称为逐项对齐的官方 S2G 复现。

若后续优先复用已有回答权重，`Llama-3.1-8B-Instruct` 可作为备选。2026-10-30 已只读核对其本地 config、tokenizer 与4个非零权重分片，未加载权重或验证推理；不等同于 S2G 官方 `Llama-3-8B-Instruct`，当前没有把它选为首版回答模型。

现有 `configs/pipeline.toml` 同步为上述**不可执行的首版草案**：SetR 三轮选择来自用户明确指令，BGE/Qwen 仍是推荐组合。`status=draft_not_executable` 和 GPU 未授权状态保留；写入草案不表示模型已部署或用户已批准 GPU 实验。

后续换为树/图检索时，替换的是**平面检索后端**，BGE 编码器可以继续作为其中的部件。只要返回相同候选契约，SetR、S2G 和回答循环应可大体复用；仍需重新建树/图及索引、定义候选单位、恢复来源、适配查询和验证预算，不能承诺只改模型名或几行接口。

最近的工作顺序：收敛基线草案与必需模型 revision/环境 → 明确小样本和独立可检索语料 → CPU 接口及循环模拟 → 用户批准后分模块和完整链路 GPU smoke。树/图作者仓库和完整复现不作为这一条普通检索基线的前置阻塞项。

### 4.1 模型下载与复现清单

本节为下载与接入计划；最新实际执行进度见4.3。先准备模型与独立环境，再用已移植的历史数据做工程联调，完整链路跑通后才准备正式ConflictMedQA评测和优化。下载成功、文件完整、模型能推理、pipeline能运行是四个不同状态，分别核验。

#### 4.1.1 模型安排结构图

这张图展示资产如何准备以及每项的后续动作，箭头不是在线QA的数据流。绿色为已有只读资产，蓝色为本工程已下载的新权重，黄色为需要复现/实现的代码，灰色为延后项目。

```mermaid
flowchart LR
    EXIST["已有权重"] --> SETR["三轮医疗 SetR<br/>checkpoint-602"]
    SETR --> SETR_NEXT["保留旧工程原位，只读引用<br/>接入 prompt、输出解析与编号映射"]

    DOWNLOAD["已下载的新权重"] --> BGE["BGE-M3<br/>向量编码与普通检索"]
    BGE --> BGE_NEXT["固定HF内容身份已核验<br/>后续验证编码与 Top20 检索"]
    DOWNLOAD --> QWEN["Qwen3-4B-Instruct-2507<br/>提示词判断、证据提取与最终 QA"]
    QWEN --> QWEN_NEXT["官方分发14文件已校验<br/>HF版本对齐后分别验证三项职责"]

    CODE["需要复现或实现的代码"] --> S2G["S2G-RAG 官方流程参考<br/>固定源码及CPU依赖检查通过"]
    S2G --> S2G_NEXT["接入Qwen提示词判断器<br/>保留循环与缺口接口，明确适配范围"]
    CODE --> OURS["候选适配器、证据记忆<br/>循环、引用与运行记录"]
    OURS --> OURS_NEXT["我们编写共享衔接代码<br/>CPU 模拟，再做完整链路联调"]

    LATER["首版跑通之后"] --> STRUCTURE["TreeRAG / MedGraphRAG"]
    LATER --> OFFICIAL_JUDGE["官方Llama＋S2G LoRA<br/>访问被拒，严格判断器复现延后"]
    STRUCTURE --> STRUCTURE_NEXT["准备官方代码、环境和资料<br/>复现检索，再替换平面检索后端"]
    LATER --> MEMFIT["MemFit"]
    MEMFIT --> MEMFIT_NEXT["先研究长期证据记忆适用性<br/>再决定是否复现与接入"]

    classDef existing fill:#dcfce7,stroke:#16a34a,color:#14532d;
    classDef download fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e;
    classDef code fill:#fef3c7,stroke:#d97706,color:#78350f;
    classDef later fill:#f1f5f9,stroke:#64748b,color:#334155;
    class EXIST,SETR,SETR_NEXT existing;
    class DOWNLOAD,BGE,BGE_NEXT,QWEN,QWEN_NEXT download;
    class CODE,S2G,S2G_NEXT,OURS,OURS_NEXT code;
    class LATER,OFFICIAL_JUDGE,STRUCTURE,STRUCTURE_NEXT,MEMFIT,MEMFIT_NEXT later;
```

对应存放位置：已有权重继续由 `configs/local.toml` 引用旧路径，新权重放 `artifacts/models/<资产ID>/<revision>/`，官方源码在 `third_party/`，我们实现的代码在 `src/medical_conflict_rag/`。二轮SetR和已有embedding等备选同样原位保留，不自动移动或复制。

首版准备顺序是：**固定模型版本/访问条件与独立环境 → 下载及CPU文件检查 → CPU接口模拟 → 获批后的单模型GPU验证 → 用现有cpgQA少量问题验证完整循环**。图中的“验证编码、加载、推理、生成索引”等实际模型计算仍需事先报告并取得GPU授权；当前未执行这些步骤。复现优先使用公开权重验证论文流程，本轮不重训SetR或S2G。三轮SetR是工程起点，BGE/Qwen是当前推荐组合，最终科研模型尚未定型。

#### 4.1.2 首版资产清单

| 项目 | 用途 | 权重下载 | 源码 clone / 安装 | 当前状态与验证目标 |
|---|---|---|---|---|
| [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | 文档/查询编码、普通dense检索 | **已下载**；13文件约2.30GB，主权重约2.27GB | 共用环境CPU检查通过；dense首版不要求clone整个FlagEmbedding仓库 | 固定HF身份已核验并登记本机路径，后续验证编码与Top20召回 |
| 三轮医疗SetR，`setr_round3_epoch1` | 选择证据集合 | **不需要重新下载**，只读引用旧checkpoint | 复用已审计的历史prompt与解析思路，记录来源；不重新启动旧训练/评测脚本 | 用户已选为工程起点；接入编号映射与解析，二轮E1仍保留 |
| [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | 原官方S2G-Judge底座，当前不使用 | **不下载**，账号申请被拒 | 不认证或绕过访问拒绝 | 来源记录保留，首版改为Qwen提示词判断器 |
| [S2G发布的HotpotQA LoRA](https://github.com/nianaaa/S2G-RAG/tree/a891e5652a8521e4ddbea1fa76771ff6819819e7/LoraCheckpoint) | 原官方微调判断器，当前延后 | **未下载权重**；下载任务在配置请求时超时，已停止 | 已有静态配置文本，不能把原LoRA加载到Qwen | 历史清单和失败日志保留，首版不再需要，不自动重试 |
| [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 共用提示词充分性判断、句级提取与最终QA | **已下载**；官方ModelScope分发14文件约8.06GB | 共用环境CPU检查通过；无需clone整个Qwen源码仓库 | 分发SHA256已核验，固定HF版本对齐仍待完成；一份权重按三种prompt调用，尚未实际验证 |
| [S2G-RAG官方源码](https://github.com/nianaaa/S2G-RAG/tree/a891e5652a8521e4ddbea1fa76771ff6819819e7) | 原始控制流程、证据提取、prompt和评测参考 | 源码与权重分别获取；不默认下载其训练集 | 固定commit稀疏Git检出完成，27文本blob/24 Python AST检查通过，旧快照保留 | 未执行上游；官方推理入口强制LoRA，不能只改环境变量就实现Qwen提示词判断，需在本工程适配；许可说明待确认 |
| 候选适配器、索引、记忆与运行器 | 把上述模型连接起来 | 不属于待下载权重 | 在共享包中实现；FAISS/NumPy等检索依赖按规模和环境确定 | 候选适配器是代码，S2G LoRA是权重，不能混淆 |

表中容量来自固定文件清单和下载记录；不是显存占用，也不包含下载缓存、环境、编译或索引开销。当前首版BGE与Qwen文件合计约10.36GB，Llama/LoRA移出首版；仅下载选定格式，不重复下载ONNX等格式。权重下载不等于必须git clone模型仓库。

Llama账号申请已被拒，当前不再等待其审批，不尝试认证、下载或绕过访问限制。首版Qwen不需要受控访问申请。下载和静态校验可用CPU进行，首次GPU加载/推理须另外汇报并获批准。

#### 4.1.3 延后资产

| 项目 | 已有情况 | 后续动作 |
|---|---|---|
| TreeRAG | 原论文已核对，作者仓库尚未确认 | 首版跑通后再确认官方代码、固定commit、复现检索并接入；不随意选择同名项目 |
| MedGraphRAG | 已有固定commit的11份文本快照 | 后续补齐源码/Neo4j及资料准备、复现图检索，再接入候选接口；不作为当前基线前提 |
| [MemFit](https://github.com/mitchellpiehl/MemFit) | 已核实论文及作者代码 | 首版之后研究长期证据记忆；当前不下载模型或复现全部基准 |
| 二轮SetR、已有Qwen3-Embedding-4B、已有Llama-3.1-8B | 旧工程只读资产；本地小型元数据检查已做 | 保留备选，不复制到新工程，不覆盖checkpoint |
| 官方S2G的E5/Meta-Llama-3-8B | 当前医疗适配首版不使用 | 需要严格官方设置对照时再准备，当前不加入下载队列 |

### 4.2 工作目录规划

模型权重集中在已有的 `artifacts/models/`，每个模型资产一个目录，下面按不可变revision分版本；不再建立第二套根目录 `model/` / `models/`。官方源码、我们自己的代码和运行产物分别存放。以下包含未来命名示例，不代表这些文件或模型已经存在；不为规划批量创建空模块。

```text
medical_conflict_rag/
├── configs/                        # 模型登记、实验配置、上游版本、本机路径
├── src/medical_conflict_rag/        # 我们实现的共享模块
│   ├── data.py                     # 拟：数据结构、语料/问题读取
│   ├── retrieval.py                # 拟：BGE检索、候选适配及后续树/图接口
│   ├── selector.py                 # 拟：SetR调用、解析、编号映射
│   ├── controller.py               # 拟：S2G判断与缺口解析
│   ├── generation.py               # 拟：句级提取与最终回答，共用加载器
│   ├── pipeline.py                 # 拟：多轮循环、预算、状态和轨迹
│   └── evaluation.py               # 拟：独立读取标签、计算指标
├── third_party/                    # 官方源码快照/固定版本检出，不混入本工程实现
│   ├── S2G-RAG/
│   └── Medical-Graph-RAG/           # 当前仅部分源码，首版延后
├── data/                           # 已搬来的历史SetR/RAG数据，保持原样
├── artifacts/                      # 大文件、本机环境和可再生运行产物，Git忽略
│   ├── models/
│   │   ├── bge_m3/<revision>/
│   │   ├── s2g_judge_base/<revision>/
│   │   ├── s2g_judge_adapter/<s2g_commit>/
│   │   └── qwen3_4b_instruct_2507/<revision>/
│   ├── data/raw/                   # 后续新下载的原始数据
│   ├── data/prepared/<version>/    # 派生联调/正式数据版本，问题与标签分离
│   ├── indexes/<corpus_version>/<retrieval_config_id>/
│   ├── runs/<run_id>/             # 一次运行的配置、版本、日志、轨迹、预测和指标
│   ├── envs/inference/             # 安装的独立环境；兼容时先用一个
│   └── cache/                     # HF、pip、编译、下载临时文件与本机认证缓存
├── envs/                           # 环境安装说明和验证后的依赖锁，进入Git
├── experiments/                    # 现有00_data/10_baselines/20_pipeline/30_evaluation入口
├── scripts/                        # 项目检查、后续模型获取等少量工具
├── tests/                          # 必要的CPU接口、标签隔离和状态恢复检查
└── docs/                           # plan.md、handoff.md及正式结果
```

存放规则：

1. **按模型资产存权重，按职责写代码**：一个模型目录保存该revision的权重、config、tokenizer、模型卡/许可；官方源码留在third_party，加载与适配代码在src。Qwen同时承担判断、提取、回答三项职责只保留一份权重；原S2G的3B底座与LoRA来源单独保留记录，首版不使用。
2. **版本不能覆盖**：资产目录名复用 `configs/assets.toml` 中的稳定ID，下一层记录HF revision或上游commit。下载清单/校验等本机记录可放同级 `download_manifest.json`，保留全量revision、选定文件及身份；文件存在不等于可用模型。
3. **配置只指向完整资产**：`configs/assets.toml`登记来源/revision/计划位置；`configs/local.toml`登记实际可用路径，尚未下载时保持空。旧SetR和embedding继续只读引用原路径，不建立新副本。
4. **数据与结果集中**：现有data不重排；新下载和派生数据放artifacts/data。索引绑定语料版本、编码器revision、分块与聚合配置；更换编码器/配置产生新索引。每次运行独立run_id，日志和结果不散落进模型/源码目录。
5. **环境定义和安装体分开**：envs保存小型说明/锁文件；artifacts/envs保存安装后的环境。是否再拆CPU环境由实际兼容性决定，不预先安装多套。长任务的tmux socket/PID放对应run目录。

当前只增加上述目录约定与资产的计划位置，既有数据、权重和源码快照保持原位。先完成下载/依赖计划，再做CPU接口与获批后的GPU验证；模型缺失时不由加载器悄悄联网下载。

### 4.3 实际执行进展：固定来源与准备独立环境

| 资产 | 已固定revision | 当前真实状态 |
|---|---|---|
| BGE-M3 | `5617a9f61b028005a4858fdac845db406aefb181` | 13文件约2.30GB下载完成，通过固定HF LFS/Git blob身份校验；本机路径已登记，未运行模型 |
| Qwen3-4B-Instruct-2507 | HF参考 `cdbee75f17c01a7cc42f958dc650907174af0554`；ModelScope各文件revision见下载清单 | 官方ModelScope分发14文件约8.06GB下载完成、SHA256通过；与HF参考版本逐文件对齐待完成，不冒充已核验HF版本 |
| Llama-3.2-3B-Instruct | `0cb88a4f764b7a12671c53f0838cd831a0843b95` | 用户报告申请Rejected，不认证、不下载、不绕过访问拒绝；移出首版 |
| S2G LoRA | `a891e5652a8521e4ddbea1fa76771ff6819819e7` | 下载任务在adapter_config.json请求时TimeoutError，二进制未下载；0字节partial和失败记录保留，首版不需要，已延后 |
| S2G源码 | 同上commit | 固定版本稀疏Git检出完成，27文本blob/24 Python AST检查通过；未执行上游代码 |
| 三轮SetR | 现有checkpoint-602，沿用旧资产身份 | 原位只读引用，无下载、搬迁或重训；二轮E1保留 |

**判断器替代已由用户确认**：复用Qwen3-4B，以提示词输出证据充分性和缺口；与提取、回答共享一份权重，不加载原Llama LoRA、不新增训练。configs/pipeline.toml已记录prompt_only与s2g_inspired_engineering_baseline。原官方推理入口强制加载LoRA，适配需要本工程实现与验证；不能仅改模型路径或把官方生成训练轨迹入口当作等价推理入口。官方微调判断器复现另行规划。

独立环境 `artifacts/envs/inference/` 已完成CPU依赖检查，Python3.11.15、PyTorch2.8.0+cu128、Transformers4.57.1、PEFT0.18.0等，完整锁见 `envs/inference-requirements.lock`，结果见环境内environment.json。验收包含pip依赖检查、库/类导入和CPU张量运算，不包含模型加载或GPU推理；未修改旧工程、全局Conda/CUDA。

| 后台任务 | 最终检查状态 | 日志 |
|---|---|---|
| environment_setup_20261030_01 | completed，CPU依赖和稀疏源码检查通过 | artifacts/runs/01_baseline/01_assets_and_environment/environment_setup_20261030_01/run.log |
| public_model_download_20261030_01 | failed：BGE/Qwen已完成，随后LoRA配置下载超时；未自动重启 | artifacts/runs/01_baseline/01_assets_and_environment/public_model_download_20261030_01/run.log |

原下载清单 `experiments/01_baseline/01_assets_and_environment/public_downloads.json` 保留为下载来源记录；每份完成资产的DOWNLOAD.json保存文件大小与内容哈希。`scripts/download_public_models.py`默认只做离线检查，当前默认排除deferred/unavailable资产，因此不再将LoRA列入首版下载；不含Llama认证/下载路径。

HF直连失败与账号Rejected分别记录；当前首版不需要再等Meta访问批准。Qwen[官方公开API](https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507)确认gated=false；从官方ModelScope分发取得模型不需要受控访问申请。模型名称相同不自动证明两个分发版本逐文件一致，HF版本对齐仍保留为待办。

此处为早期版本与环境准备记录。最新进度按第1节执行：CPU数据与模拟已完成，真实模型接口仍待接入；GPU加载/推理均需另行报告批准。

### 4.4 CPU模块复查与接下来要衔接的接口

以下为实现前的复查记录；最新CPU循环接口实现与CPU验证见4.6。

2026-10-30实测结果在 `artifacts/runs/01_baseline/01_assets_and_environment/cpu_asset_audit_20261030_01/`：13项第三方库导入和pip check通过，BGE/Llama/Qwen具体模型类导入通过，三个现用资产的离线tokenizer检查通过，SetR/Qwen对话模板检查通过；没有实例化模型或加载权重，CUDA未初始化。环境和库位置详见envs/README.md。本工程包未做本地安装，src仅初始化文件，不能将库齐全视为pipeline代码已完成。

“版本对齐”是确认来源、固定版本和实际文件对应：BGE已核对固定HF内容身份，S2G源码已核对固定Git commit，SetR工程版本明确为三轮并保留二轮，依赖已锁定；Qwen官方ModelScope分发已校验，但与原HF参考commit逐文件一致性尚未确认，本次用于逐文件核对的HF接口仍未取得清单。不重新训练，也不默认重新下载全部权重；若有差异先报告。

“CPU接口衔接”是让前一模块的输出成为后一模块的合法输入，并先用预设的合法/异常模型输出检验流程，不调用真实LLM或生成embedding：

| 接口 | 需要实现和检查的内容 |
|---|---|
| 语料/问题读取 | 问题、可检索正文、评测标签分别读取；固定ID、来源、版本和文件身份 |
| 检索→SetR | 至多20候选，固定文本/分数/顺序；编号与来源ID双向映射，结构字段可保留 |
| SetR→证据集合 | 解析选中编号、恢复原文/来源，保存原始输出；重复、越界、格式异常显式记录，不用另一排名替代 |
| 证据提取→累计记忆 | 句子与原文位置对应，跨轮累计保留来源/版本，不静默合并冲突资料 |
| Qwen判断→下一轮 | 严格解析充分性布尔值与缺口列表；解析失败单独标记，不能伪装为正常“不充分” |
| 循环→最终回答 | 充分则回答，不足则用缺口再检索；最大轮数沿用4轮草案，预算耗尽与正常充分分别记录 |
| 记录/评测 | 持久化候选顺序、原始模型输出和引用轨迹；评测器单独读取标签，核对题数与输入身份 |

数据只读复查：99个登记文件共约3.89GB全部存在、大小与清单一致，manifest SHA256与配置一致；cpgQA实际读取190语料/1097问题/1097标签，ID唯一且问题标签匹配、证据chunk引用均存在。此次未重算全部99个原始文件的内容哈希。当前没有派生联调数据或索引；cpgQA用于历史工程联调，不是新盲测，正式ConflictMedQA尚未下载审计。

当前没有必须交给用户手动完成的模型下载/环境安装步骤；本地包安装和CPU接口实现由Agent在授权范围内推进。GPU模型加载与真实推理仍需事先汇报并另行批准。

### 4.5 接口审阅：先明确格式，再实施对齐（2026-10-30）

以下保留早期设计推导。当时“未实现/待选择”等状态已由4.6的最新用户要求及CPU实现覆盖；旧A/B指文档转发选项，当前循环策略A/B定义见4.6，勿混用。当前统一只转发SetR选中的Working Set，完整排名仅供指标。

用户最新要求先弄清各模型输入/输出，再决定对齐和人工处理。这一轮是CPU循环接口接口审阅：只读源码、数据和tokenizer测长；未生成固定联调数据、未编写运行模块、未改变原始数据或模型、未执行embedding/LLM/GPU。SetR传递策略尚未选定：用户在选项回复中要求先看具体例子，不能视为已同意只传选中项。复查记录位于artifacts/runs/01_baseline/02_data_and_cpu_interfaces/interface_review_20261030_01。

#### 4.5.1 cpgQA在当前阶段的作用

本地这份副本有190段语料、1097道英文问题，document_id均来自同一份指南。可用固定小题单检查字段、编号、来源、循环和记录，也可在获批GPU后检查真实模型调用；不以它证明多来源冲突识别或最终泛化表现。CPU模拟还要用预设模型返回值覆盖“不充分、充分、达到轮数预算、格式异常”等分支，不能假定少量自然题一定触发全部情况。

190段的content与embedding_text逐条相同，BGE tokenizer计数最长855 token，当前无须为BGE的8192上限再拆段。原证据1097个span均能按context范围的字符位置回到evidence_text；6条历史大小写差异已有resolved_by_context_slice记录，原始答案和对应原文都保留，本轮不重标。语料未登记日期/版本的字段保持缺失，不虚构。用原有问题/标签，不用SFT的Teacher输出充当QA正确答案。

#### 4.5.2 模型调用接口与工程记录分开

BGE读取文本；SetR/Qwen读取各自tokenizer格式化的聊天文本。我们保存的JSON记录用于管理ID、来源和状态，不要求所有模型原生输出同一种JSON，也不在不同模型之间传递彼此的token ID。

| 模块 | 输入 | 模型/代码输出 | 当前约束与来源 |
|---|---|---|---|
| BGE-M3 dense编码 | 文档embedding_text或本轮retrieval_query的文本列表 | 取CLS并归一化后的N×1024向量 | 本地config.hidden_size=1024、1_Pooling/config.json与modules.json；README说明M3无需query instruction。只使用dense |
| 检索代码（非额外模型） | 问题向量、语料向量、行号到chunk_id映射 | 按分数排序的至多20条候选，含原文/稳定ID/来源/分数/原始顺序 | 向量只留在检索环节，不直接送SetR；逐轮保存完整候选 |
| 三轮SetR | 原问题＋编号[1]..[N]候选文本，system/user两条messages | 推理文本，最后独立一行 `### Final Selection: [3] [1]` | 沿用旧训练模板，不为方便改成JSON；按本次候选实际数量检查编号，解析状态区分合法空集与非法输出 |
| Qwen句级证据提取（拟复用S2G选择语义） | 原问题＋选定段落内的编号句子；初期Gap不直传提取器 | `{"evidence_global_ids":[2,5]}` | 编号仅在这次句子列表内有效；代码映射回chunk/句子/字符位置并复制原文，模型不改写证据；K尚待实验配置 |
| Qwen充分性判断（提示词基线） | 原问题＋累计证据文本 | `{"sufficient":false,"gap_items":[...]}` | gap对象含category/target/slot/description；充分时gap_items=[]。这是提示词与解析约定，不保证通用Qwen天然严格遵守，需后续实际验证 |
| 缺口→下一查询（代码） | 原问题＋结构化gap_items | 下一轮检索字符串，再交同一个BGE编码 | 可沿用S2G的target+slot或description拼接逻辑，不需要另一个embedding模型 |
| Qwen最终回答 | 原问题＋带证据ID的累计原文 | 官方S2G约定为Answer:/Rationale:文本；本工程还需确定引用输出 | 建议拟定带answer/citation_ids的结构输出或显式引用段；当前格式未锁定，不能声称引用已实现或已验证 |

S2G的句子提取、充分性与回答语义来自固定源码utils/prompt_template.py和inference/inference_e5.py；本工程Qwen为替代底座，不能据此宣称官方微调判断器已复现。底层模型调用统一保存原始生成文本，再分别解析三种职责。

#### 4.5.3 SetR两种传递方式：待用户选择

格式示例（非模型实测）：BGE原顺序[1,2,3,...,20]，SetR输出[3][1]。

| 方式 | 下一步实际读到什么 | 可能影响 |
|---|---|---|
| A，只传选中段落 | [3,1]两段 | 直接体现集合选择，减少下游文本；本轮未选中的关键或相反证据不可读，后续重新检索可能找回但不保证 |
| B，完整20段重排 | [3,1,2,4,...,20] | 原候选都还在，主要改变先后顺序；输入量仍接近20段，下游句子提取可能继续过滤、也可能受干扰 |

两者都完整记录原20候选、原始SetR输出和选中ID。旧严格解析器同时给出selected_candidate_ids和final_candidate_ids：后者为排名指标补全完整列表；二者是不同结果。当前pipeline.toml的ranking_rule=selected_then_retrieval_tail只写了旧完整排名规则，没有单独写下游forward_policy。实现前应明确传哪一份，不能因沿用指标规则就自动把20段全部喂给下游，也不把选中顺序[3,1]偷偷改为原检索顺序[1,3]。

建议A作为集合选择工程基线，同时保留完整排名供日志/指标/后续B对照。用户目前要求先解释，尚未选择；本轮不改ranking_rule或写入forward_policy，不假定A一定效果更好。SetR相关性选择也不自动等于冲突识别。**优先候选 A：结构表示不变的证据集合选择。**

##### 4.5.3.1 多轮：每轮追加证据与旧新候选联合重选是两个方案

用户进一步询问：是否能在第一轮SetR选出的三段基础上，通过S2G缺口检索继续优化下一轮结果。其描述更接近“旧选中候选＋新检索候选联合重选”；这是新的设计意向，尚未确认最终传递/记忆策略，不视为已选择A/B或授权固定Top3。本轮仅解释与记录，不改pipeline配置，不实现运行代码。

已核对固定S2G源码：inference/inference_e5.py的main_batch用evidence_context_so_far给judge，缺口转查询后重新检索，句级提取结果经append_evidence_context追加到既有上下文。官方框架不含SetR，不会自动重新选择旧SetR结果；我们的Qwen提示词judge也不会仅因更换底座自动获得这种状态管理能力。

需要分开决定两件事：

1. 本轮SetR之后，是只把选中段落送句级提取器（A），还是把完整20段重排后送提取器（B）。这影响judge最终能看到的证据范围；有提取器时，judge并非必然看到全部原段落。
2. 下一轮SetR之前，是仅选择本轮新检索结果，还是把旧选中结果放回候选池，与新结果联合选择。A/B都能多轮，二者都需要代码显式实现循环和记忆，不自动决定这一项。

两种循环示例（非实测，三段仅作示意）：

| 循环方式 | 第一轮 | 第二轮 | 记忆含义 |
|---|---|---|---|
| 每轮选新资料、累计证据 | 新20段→SetR选A/B/C→提取证据 | 缺口检索新20段→SetR选D/E→提取并追加 | judge看A/B/C与D/E中累计的证据，旧段落不自动回到SetR重选 |
| 旧新候选联合重选 | 新20段→SetR选A/B/C | A/B/C＋新候选→SetR可能选A/C/D→提取当前证据 | 若目标是用当前集合替换旧工作集合，judge/回答必须读更新后的当前证据视图；完整历史另存 |

推荐供用户审阅的具体数据流：原问题→BGE召回20→SetR选择→句级证据与来源→judge判充分性/缺口；不足时生成新查询→BGE召回→合并上一轮选中与本轮新候选→SetR重新选择→更新当前证据→再次judge。缺口首版可先影响检索查询，SetR仍读原问题和候选、沿用旧训练模板；若后续把缺口或历史角色显式加入SetR提示词，应作为独立适配/实验记录。

联合候选池仍须至多20条，例如旧选中3条＋新候选中取17条。3/17仅为说明，尚未固定策略；须明确旧候选名额与新候选最低名额，避免旧候选占满20导致无新信息。保留所有原始检索结果、合池截取顺序和入池原因，不把20旧＋20新直接当作原20预算。相同chunk/version可识别重复，不因正文相近合并不同来源/版本；重复检索策略还需显式配置，不能直接删除所有曾检索但未选中的候选的再进入机会。

接口需区分：

- 完整历史：逐轮完整候选、原文/来源、raw_text、选中与未选中、judge输出，始终保留。
- 当前工作集合：这一次供judge/回答使用的段落与证据，可按明示规则保留或替换。若B被SetR移出当前集合，不能仍把旧B证据无条件追加给judge却宣称B已从工作集合淘汰；如选择继续累计旧证据，也需明确它仍属于judge输入。
- 下一轮候选池：保留的旧候选和新检索候选，记录稳定candidate_id、origin_turn、previous/new角色与本轮临时编号映射。不同轮的[3]不保证是同一资料，不能直接跨轮复用位置编号。
- judge_result与下一查询：充分性、结构化缺口、本轮实际检索字符串和停止原因；跨查询检索分数保留各自查询身份，不直接当成同一尺度全局排序。

“三段”不等于当前SetR固定输出Top3；其训练接口允许可变数量选择，固定3条或额外截断须单独决定。仅在原三段内重复排序不引入新事实，不保证弥补信息缺口。联合重选也不能保证逐轮效果单调提升，迭代的是证据/候选而非模型权重；不继续SetR训练。多轮策略属于本工程组合设计，不能归为已完成的官方S2G复现或已实现的医疗冲突识别。**优先候选 A：结构表示不变的证据集合选择。**

#### 4.5.4 哪些是自动对齐，哪些需要人工决定

| 现有文件/输出 | 拟对齐后 | 操作性质 |
|---|---|---|
| queries的qid/query，corpus的chunk_id/content/embedding_text | 分开形成问题记录、语料记录和独立评测标签，保留原始ID | 代码字段映射，不修改问题/正文/标签 |
| 向量检索的数组行号和分数 | 用行号表取回chunk_id、原文、source_refs、retrieval_rank | 代码映射，向量不送LLM |
| SetR输出[3][1] | 通过本轮编号表恢复chunk_C、chunk_A及原文/来源 | 代码解析和映射；下游只传两段或全20段需要先定规则 |
| 提取器输出句子编号[2,5] | 用本次句子编号表恢复对应原文span与证据ID | 代码分句/定位；保留与原始正文的偏移，不能丢掉来源 |
| Judge输出JSON文本 | 校验true/false与缺口字段，得到明确的充分性状态 | 代码校验；字符串"false"不能按bool()当成true，解析失败也不能伪装为正常不充分 |
| 原始生成/解析异常 | 保存raw_text、题号、轮数、候选顺序与异常状态 | 不人工重写输出、不丢题、不改标签、不用另一排名替代 |

当前未发现需人工逐条改cpgQA正文或重标证据的格式问题。人工先决定SetR传递方式、最终答案/引用形式等规则，后续再审核异常与医学效果。首版保持原语言、原文本、原段落粒度；20候选prompt还需按实际检索结果扫描长度后明确上下文/输出预算，不默默截断。长度示例：同一问题搭配语料文件前20段约3984个SetR token；搭配单段长度最大的20段约7992 token，均只是输入测长示例，不是BGE检索结果或性能实验，也不设定正式token上限。

#### 4.5.5 确认接口后主要处理哪些文件

- data/cpgqa/rag/{corpus,queries,eval_labels}.jsonl：只读输入，原位保留。
- artifacts/data/prepared/<联调版本>/：拟生成固定问题清单、语料/标签引用或副本、来源与版本manifest；不编造QA答案。
- src/medical_conflict_rag/{data,retrieval,selector,controller,generation,pipeline}.py：拟实现共享记录、候选映射、SetR模板与解析、三项Qwen提示/解析、循环和持久化。当前尚未创建这些实现文件。
- experiments/01_baseline/02_data_and_cpu_interfaces/与experiments/01_baseline/04_pipeline_qa/：拟提供准备固定输入与CPU模拟检查入口；必要测试覆盖来源映射、标签隔离、正常/异常输出和停止条件。
- artifacts/runs/<run_id>/：保存模拟轨迹、检查结果；模拟输出明确标识，不冒充真实模型生成。
- artifacts/indexes/：本轮CPU接口阶段仍不生成真实向量，获GPU授权后运行BGE另行建立。

### 4.6 三状态、双策略接口与CPU模拟

2026-10-30用户明确要求同时支持两种循环，区分Candidate History、Working Set、Evidence Memory，预留Conflict Registry，保留稳定ID/来源/版本及逐轮Trace。已实现可运行的标准库CPU原型；它只接收scripted simulation ports，不加载模型、不使用GPU或新增训练。以下A/B均指循环策略；两者下游都读取SetR选中的文档，不把指标用完整排名自动传下去。

#### 4.6.1 三个状态及一个登记接口

| 名称 | 保存什么 | 更新规则 |
|---|---|---|
| Candidate History | 所有原始召回候选、稳定ID、原文、来源/版本、结构引用、每次召回query/rank/score | 追加召回事件；同ID内容/来源身份变更停止。未入SetR的候选、后续不再选中的文档也保留 |
| Working Set | 本轮SetR实际选中的文档ID及其顺序 | 每轮更新；数量由模型决定，允许合法空集，不固定Top3 |
| Evidence Memory | 从原文提取的句子/字符span、稳定证据ID、来源/版本、提取轮次、激活/退出/重新激活事件 | 提取记录和历史永远留档；当前Evidence View按策略生成 |
| Conflict Registry | 外部登记的潜在冲突双方候选ID、来源/版本、报告者、说明、处理状态及变更 | 不运行冲突模型，不因某方退出Working Set就自动判冲突已解决；额外记录双方在当前视图中的可见性 |

Evidence View是Evidence Memory的读取视图，不是把Working Set改名。一个选中文档可提取0句或多句；Working Set的文档数不等于证据句数。Judge和Reasoner接收同一当前视图，不能从完整历史“顺便读到”未激活证据。Registry当前按段落级登记，具体证据可通过Evidence Memory追溯；未来声明级识别/裁定属于另行扩展。

#### 4.6.2 同接口支持两种循环

| 策略 | SetR输入池 | Working Set | 当前Evidence View | 优点/代价 |
|---|---|---|---|---|
| A：新增选择、增量累计 | 仅本轮检索批次中的合格候选，不主动回填旧Working Set | 本轮新选择 | 旧可见证据＋本轮新提取证据，去重只按相同稳定证据ID | 接近S2G证据累加流程，适合作基线；证据会增长、早期不合适证据也可能继续影响判断 |
| B：旧新联合重选 | 上轮Working Set中获名额的旧候选＋本轮检索批次中的合格新候选 | 重选结果可替换旧集合 | 本轮Working Set上重新提取出的证据快照；历史句子未在本轮提取即不在当前视图 | 可替换/精简工作资料；可能丢失过去有用证据，需审计替换和冲突双方可见性 |

B的首版视图是current_extraction：即使文档仍选中，它上一轮某句若未再提取，也仅留档，不自动混入当前输入。另一种“保留当前文档的全部历史提取句”可作为未来单独命名的消融，当前没有暗中启用。A保留老证据是明确的accumulate规则，不把“本轮未选旧文档”误当作自动撤销历轮证据。

示例（全部为虚构CPU数据）：第一轮选甲、乙；第二轮检索丁并再次召回未选中的丙。A第二轮Working Set只有丁，Evidence View为甲/乙/丁的摘录；B第二轮Working Set是甲/丁，当前视图只有甲/丁的摘录，乙的文档与证据仍完整留档。预置“乙v1—丁v2潜在冲突”后，两种策略的Registry都保持potential，B额外显示乙当前不可见，不自动裁定丁正确。

A/B是组合策略比较：候选池和证据视图两处都变化。后续若要分离每处贡献，需要固定其他条件做额外消融，不能把CPU示例当性能结论。A已经插入SetR和Qwen替代底座，也不是严格官方S2G复现。

#### 4.6.3 参数与输入边界

- candidate_limit：至多20；root配置仍为20。old_max、new_min、pool_order、novelty由每次运行显式提供，无3+17或其他生产默认比例，也未选唯一策略。
- B先根据可用新候选预留最多new_min名额，再按上轮选择顺序保留不超过old_max条旧候选；余位给本轮检索候选。新资料不足时记录实际数量/shortfall，不编造填充。重复召回的旧Working Set成员不能绕过旧名额上限。
- pool_order支持old_first/new_first，必须记录；不把不同Query的检索分数直接混成统一排名。原始检索结果可多于20，History全部保存，SetR只见显式入池的至多20条。
- “新增”有两个显式定义：retrieval_batch表示本轮召回来源，可包含历史未选中资料再次出现；first_seen表示只允许整个问题中首次出现的召回项。当前CPU示例使用retrieval_batch，避免历史漏选资料永久失去进入机会。两者都保留完整召回历史，没有偷偷删除。
- Gap仅由build_query消费。Selector和Extractor接口都不接收gap，原问题保持不变。SetR system/user模板及严格解析器从旧工程纯代码复用，来源SHA已记录并经冻结指纹测试；未导入或运行旧GPU脚本，不改Prompt或权重。
- 稳定candidate_id不能在不同来源/版本间复用；临时[1]..[N]和句子编号每次调用重新映射。相近/相同文本的不同来源版本保持独立。
- SourceRef允许缺失版本/日期，不虚构。Evidence必须等于对应原文[start:end]，稳定证据ID包含来源、版本、位置和正文身份。

#### 4.6.4 端口与状态转移

| 端口/函数 | 输入→输出 | CPU循环接口行为 |
|---|---|---|
| retrieve | Query、turn→原始有序RetrievalHit列表 | 假数据脚本；先全部进入History，保留被候选预算截取的项 |
| select | 原问题、入池Candidate→原始SetR文本 | 原格式Final Selection，严格映射编号；数量可变 |
| split/extract | 原文→带位置Sentence；原问题＋编号句子→evidence_global_ids JSON | 代码从原文取回被选句子，构造Evidence；Gap不直传 |
| EvidenceMemory.update | 本轮Extracted Evidence、Working Set、视图策略→变更事件＋当前视图 | A累计，B本轮快照；提取验证成功后再提交Working Set/Memory，避免半更新 |
| judge | 原问题、当前Evidence View→sufficient/gap_items JSON | JSON布尔值严格校验，字符串false不当true；空证据不能充分停止 |
| answer | 原问题、同一Evidence View→answer/citation_ids JSON | CPU接口草案；引用仅可指向本次可见证据，真实Qwen提示词尚未部署验证 |
| ConflictRegistry.apply | 外部明确提供的双方/来源/状态更新→Registry事件 | 默认空，无自动检测、自动恢复冲突方或医学真假判断 |

```mermaid
flowchart LR
    QUERY["原问题＋上一轮Gap构成Query"] --> RET["检索端口"]
    RET --> HIST["Candidate History：全部留存"]
    RET --> POOL["按策略与名额组成候选池 ≤20"]
    WS["上一轮Working Set"] --> POOL
    POOL --> SETR["SetR选择"]
    SETR --> NEXTWS["本轮Working Set"]
    NEXTWS --> EXT["句级提取与原文位置校验"]
    EXT --> MEM["Evidence Memory：记录及变更留档"]
    MEM --> VIEW["A累计视图 / B本轮提取视图"]
    VIEW --> JUDGE["S2G式Judge"]
    JUDGE -->|不足且未达轮数| QUERY
    JUDGE -->|充分或预算耗尽| ANSWER["Reasoner读取同一视图"]
    HIST --> REG["Conflict Registry：外部登记"]
```

Trace逐轮包含question_id、turn、生效配置、实际Query、完整召回、候选池ID/旧新角色/首次或再次出现、SetR messages/raw/选中ID/解析状态、句子位置映射、Extracted Evidence、Working Set前后及增删、Evidence Memory事件/当前视图、Judge raw/充分性/Gap、Registry及双方可见性、Reasoner输入与raw、最终停止原因。未执行/解析失败用null，与合法空列表区分。

正常停止为sufficient或max_turns。格式错误保留该题和raw，以invalid_<stage>_output标记，不改用原检索排名、不把错误当空选择/不充分、不自动补跑。身份、后端或I/O错误停止并抛出，Trace写入失败不重试。Registry当前record_only：未处理冲突不会自动变resolved，也未默认变成停止门控；后续冲突保留/停止策略需单独显式实验。

#### 4.6.5 文件与CPU验收

- src/medical_conflict_rag/contracts.py：稳定来源/候选/证据/Gap等值对象、显式LoopConfig和模拟端口协议。
- adapters.py：沿用旧SetR Prompt/严格解析，句子JSON/充分性JSON/答案引用校验，Gap→Query。
- pipeline.py：三状态、Registry、候选组池、原子提交、两种视图、停止条件与逐轮Trace。
- simulation.py：明确标识虚构数据的scripted ports，未接模型。
- tests/test_pipeline.py：26项测试，含60组分配组合、历史保留、B退出隔离/重新激活、版本身份、Gap仅Query、Prompt冻结、合法空与非法输出、原文span、引用范围、I/O不重试等。
- experiments/01_baseline/02_data_and_cpu_interfaces/cpu_smoke.py：双策略模拟入口，显式要求old_max/new_min/order/novelty参数，默认演示两种策略，不设唯一生产策略。
- configs/pipeline.toml：登记supported A/B、空default_strategy、selected_only下游、ranking_metrics_only排名作用及Gap仅Query；保留真实pipeline的draft_not_executable/GPU未授权。

26项测试通过。已完成双策略两轮CPU示例：artifacts/runs/01_baseline/02_data_and_cpu_interfaces/c0_loop_smoke_20261030_01/，含manifest.json、生效示例参数、源码指纹、traces.jsonl、A_state.json、B_state.json、result.json和run.log。6/4仅为显式CPU演示参数，不是科研配置默认值。全部输出为预设脚本，不是BGE/SetR/Qwen实测，不使用真实QA标签，没有导入torch/Transformers、加载权重、生成向量索引或训练。

CPU循环原型与固定cpgQA工程材料已完成，接口仍可迭代。下一步按1.2接入真实模型端口与分句适配；Qwen固定HF身份对齐仍待完成，GPU实际加载/embedding/问答另行报告批准。不把统一接口/Registry视为已实现医疗冲突识别或创新验证。**优先候选 A：结构表示不变的证据集合选择。**

### 4.7 最新进度与真实cpgQA数据流（2026-11-05）

#### 4.7.1 当前在数据接口准备：数据和循环已准备，模型尚未真正连接

| 步骤 | 当前状态 | 还缺什么 |
|---|---|---|
| 1.0.2：资产/环境/源码 | BGE/Qwen下载完成，三轮SetR只读引用，共用环境CPU检查通过 | Qwen与既定HF版本逐文件对齐；不是模型推理验收 |
| 1.0.3：循环/状态/解析 | 三状态、外部冲突登记、A/B双策略和逐轮Trace通过CPU模拟 | 保留策略可配置，不固定Top3或旧新比例 |
| 1.0.4：固定工程材料 | 本次完成190段/1097题全量冻结、独立标签、读取接口 | 历史开发/回归数据，不作为新盲测 |
| 1.2：真实模型端口 | BGE接口/CPU检查已完成；其余待接 | SetR生成、Qwen三种prompt/调用、真实分句、完整入口与运行配置 |
| 1.4/1.5：真实推理验证 | 未开始；例行测试已授权 | 先完成接口，报告数据量/卡数/参数/耗时及检查资源，再按既定方案执行 |
| 2/3：创新与正式对照 | 未开始 | 独立benchmark、多来源版本语料、树图复现、创新定义和消融 |

**目前有CPU模拟链路和BGE加载适配代码，没有真实模型端到端问答。** 模型文件在磁盘不表示已部署推理服务；尚未运行BGE向量编码、SetR或Qwen生成。新增检索接口的进度与52项测试结果见1.2.1；下文保留首版材料准备过程。

#### 4.7.2 固定联调材料本次完成的内容

版本artifacts/data/prepared/cpgqa_engineering_v1/，身份登记在configs/data.toml：

```text
inputs/corpus.jsonl          190条原文/embedding_text/稳定ID/来源/原文范围
inputs/questions.jsonl       1097条，仅question_id/question/language
evaluation/labels.jsonl      原标签逐字节副本，只供审计/评测
evaluation/duplicate_question_groups.jsonl  原12组重复题，不能进入推理
manifest.json / audit.json   来源/输出SHA256、规则、检查结果
```

没有新增训练/测试划分、删重复题、重写答案或用Teacher输出补正确答案。1097条主证据、1121条可接受证据的原文位置检查通过，历史1091条original_exact/6条resolved_by_context_slice记录照旧。缺失的日期/版本保持缺失；全库仅一份指南，不承担多来源冲突验证。

共享data.py使用标准库；load_inputs只读取inputs两个文件并返回Candidate/CorpusItem/Question，评测另用audit_evaluation读取evaluation。问题字段白名单拒绝混入答案字段。prepare_cpgqa拒绝覆盖已有版本；verify_prepared核验输出身份。新增10项数据边界测试＋原26项循环测试，共36项通过。

```bash
artifacts/envs/inference/bin/python -I -B experiments/01_baseline/02_data_and_cpu_interfaces/prepare_cpgqa.py \
  --output artifacts/data/prepared/cpgqa_engineering_v1 --verify
artifacts/envs/inference/bin/python -I -B -m unittest discover -s tests
```

#### 4.7.3 跟踪一条真实原文：各模型怎样衔接

真实问题cpgqa:q:0：What is the purpose of Opioid Taper Decision Tool?（该工具的用途是什么？）

真实语料cpgqa:ctx:058a6d58e15ccc5d，来自cpgqa:source:opioid-therapy-guideline的Features and overview章节：

> The Opioid Taper Decision Tool is designed to assist Primary Care providers in determining if an opioid taper is necessary for a specific patient, in performing the taper, and in providing follow-up and support during the taper.

以下问题/原文是真的；**召回顺序和所有模型返回均为CPU预设示例，不是模型实测。** 特意设置首轮证据不足，以演示第二轮；真实首轮若证据充分，应直接回答。

| 环节 | 由谁处理 | 数据怎样变化 |
|---|---|---|
| 离线建库 | BGE-M3（待真实运行） | 把190段原文各编码为1024维向量，保存向量行号与原文ID的对应表；原文/来源仍保留 |
| 首轮召回 | BGE-M3＋检索代码（本例预设） | 问题编码后匹配语料向量，取20段；本例先不召回跟踪原文，不读取标签指定候选 |
| 首轮选择 | 三轮SetR（本例预设） | 输入原问题＋[1]..[20]编号文本，示例选[1][2]；代码恢复稳定ID，更新Working Set |
| 提取/判断 | 同一个Qwen的两种prompt（本例预设） | 从选中原文取证据；示例sufficient=false，缺口target=工具名/slot=purpose |
| 第二轮检索 | 缺口转Query代码→同一个BGE | 原问题＋缺口构成新查询；再召回20条，本例含目标原文。Gap不改SetR Prompt |
| 联合重选 | 候选池代码→同一个三轮SetR | 演示旧2＋新18合为20，目标对应本轮[3]；示例输出Final Selection: [3]。新召回未入池2条仍全留档 |
| 原文映射 | 代码 | [3]→该稳定chunk ID及原文；Working Set换为这段，旧资料留在Candidate History |
| 再次提取 | 同一个Qwen（本例预设） | 目标是单句，示例提取句1；代码取原文[0:228]，形成带来源/位置的ev:…证据ID |
| 再次判断 | 同一个Qwen（本例预设） | 例中返回sufficient=true、gap_items=[]；B当前视图只有本轮提取，旧证据仅留档 |
| 最终回答 | 同一个Qwen的回答prompt（尚未实测） | 读取原问题＋Judge刚读过的相同证据，生成答案和该证据ID引用 |

理想答案示例（不是新增gold或真实模型输出）：It helps primary care providers decide whether an opioid taper is needed, carry out the taper, and provide follow-up and support during it. 引用回到上述原文、章节和位置。

结果在artifacts/runs/01_baseline/02_data_and_cpu_interfaces/cpgqa_dataflow_example_20261105_01/：可复放replay.py、两轮traces.jsonl、result.json及run.log。CPU断言通过：40条曾召回候选全部留档、目标第二轮编号3、当前证据为对应原文、Judge/Reasoner视图相同。演示old_max=6/new_min=4不是生产比例；SetR选择数不固定。模型端口未接真实模型，示例理想答案只存run，不写入标签。若实际到轮数预算仍不足，记录max_turns，不能称证据充分。

#### 4.7.4 基线与研究方向

首版基线：BGE初检→SetR选择→Qwen提取→S2G式充分性/缺口循环→Qwen回答。组合本身尚未证明创新性或效果。

**优先候选 A：结构表示不变的证据集合选择。** 待细化的研究问题是：在事实和来源相同、树/图组织或呈现变化时，如何仍选择稳定、可追溯、覆盖所需信息的证据集合，并核验冲突双方是否保留。统一JSON并不实现不变性，相关性SetR也不等于冲突识别器。正式定义、机制、最接近工作和消融尚待设计。

TreeRAG/MedGraphRAG后续替换前端检索，可能继续用BGE编码，但需要各自建结构与索引；不把完整树图系统依次串在BGE后。MemFit延后。当前Conflict Registry仅登记外部潜在冲突，不自动检测/裁决，也没有启用冲突停止门控。

#### 4.7.5 CPU文件校验已完成验收

已完成并验收scripts/audit_local_assets.py：单进程nice10，只读校验99个历史数据文件、BGE/Qwen固定下载清单的完整SHA256，并登记三轮SetR四份权重及小型元数据的完整本地指纹。无模型加载、联网、GPU或自动重启；不重复安装/下载。SetR本地指纹不等于上游版本证明，Qwen本地校验也不解决HF相等性问题。

运行目录artifacts/runs/01_baseline/01_assets_and_environment/cpu_readiness_20261105_01/，原tmux session=cpu_readiness，socket=同目录tmux.sock，PID753015。现已按用户指令复查验收：status.state=completed、result.status=passed，134条checksums数量/路径唯一性/字节总数与结果一致，配置和校验脚本SHA匹配。北京时间2026-11-05 00:48:41开始、00:49:51结束，用时70.747秒；无需继续等待或重复启动。验收只覆盖文件完整性与本地身份，不代表模型能推理或Qwen已与HF参考版本对齐。

```bash
tail -n 30 artifacts/runs/01_baseline/01_assets_and_environment/cpu_readiness_20261105_01/run.log
cat artifacts/runs/01_baseline/01_assets_and_environment/cpu_readiness_20261105_01/status.json
```

当前唯一任务队列见第1—3节；下一步为1.2，先做1.2.1的BGE编码/检索适配代码和假向量CPU测试，不加载模型。真实索引、推理和端到端问答分别到1.4/1.5获批后执行。正式数据和创新工作按第2/3节推进。

### 4.8 模块怎样衔接（2026-10-30架构参考）

#### 4.8.1 早期推进顺序参考

先明确任务、可检索资料和模块职责，同时检查官方代码、权重和资料的可获得性；据此确定首版候选组合与接口，再固定上游版本、准备独立环境、做模块验证和组合实验。具体模型的最终选择还要依赖验证集结果，不在下载之前一次定死。读取或获取小型上游源码属于前期审计，不必等全部模型选定；当前不批量下载权重或开始训练。

| 环节 | 需要完成的工作 | 当前状态 |
|---|---|---|
| 上游源码审计 架构与可获得性 | 明确基线每步输入输出、必需代码/权重/资料和许可 | 架构草案已有；树/图代码确认延后，不阻塞首版 |
| 基线组合 候选组合 | 先收敛普通检索+SetR+S2G+回答组合 | 用户指定三轮 SetR 为工程起点；BGE-M3/Qwen4B 为当前推荐，任务与资料范围待确认 |
| 版本与环境准备 版本与环境 | 固定代码/权重 revision，准备工程内环境，检查模型接口与依赖 | CPU依赖、具体模型类、tokenizer和S2G源码检查通过；Qwen固定HF版本对齐待完成 |
| 数据与CPU接口 | 冻结问题/标签/语料版本，验证来源和候选映射，用模拟组件验证循环 | CPU循环接口首版协议/双策略状态与CPU模拟已通过；固定联调材料真实联调材料和模型适配待完成 |
| 模块与组合smoke | 使用已发布权重，逐模块推理，再做少量端到端运行 | 未开始，GPU 须另行批准 |
| 受控对照 | 固定其他条件比较检索结构、selector、reasoner，依据验证结果定型 | 未开始，最终测试预先隔离 |

功能跑通、官方设置的小样本验证、正式复现论文结果分别记录；少量样本能运行不代表复现论文分数。优先用作者发布权重验证官方流程，是否重训另行论证并取得授权。独立复现也不要求先跑完所有论文的全部训练和全部基准。

#### 4.8.2 离线准备：先把资料变成可以检索的索引

```text
独立的、带来源与版本的原始医疗资料（不含评测标签）
  → 分块和稳定来源 ID 登记
  → 选择索引后端
      平面：文本块 → 对应 embedding → 向量索引（或 BM25）
      TreeRAG：层级分块/知识树 → 节点文本 embedding + 树关系索引
      MedGraphRAG：实体/关系提取、三层链接/标签 → 图与相似度匹配所需表示
  → 各后端分别保存索引版本和建库轨迹
```

建树、实体关系提取、标签/摘要生成可能调用生成式 LLM，需要单独登记所用模型、prompt、成本和原始输出。embedding 是检索后端内部的编码能力；它不替代树/图关系，也不意味着每个关系或每个模型都需要配一个独立编码器。各向量索引的文档编码与查询编码必须匹配。

#### 4.8.3 在线问答：一轮数据怎样流动

```text
问题 / 上一轮缺口查询
  → 一个检索后端：平面、TreeRAG 或 MedGraphRAG
      （需要语义向量匹配时，在这里调用该索引对应的 embedding）
  → 候选适配器：恢复来源原文、保留结构和版本、组织至多20个候选单位
  → SetR：读问题 + 编号候选文本，输出选中编号
  → 证据提取与累计记忆：保留证据原文及原始位置
  → S2G-Judge：读原问题 + 累计证据，判断充分性与缺口
      不足且还有预算 → 缺口转查询，回到同一检索后端
      充分或预算耗尽 → 回答 LLM 生成答案及引用
  → 独立评测器读取标签，评价答案、轨迹和成本
```

这是我们拟建的医疗适配架构。S2G 官方循环可以在每次检索前检查现有证据（首次强制检索）；上图从首轮召回开始展示同一循环的数据流。S2G 是多轮控制框架，SetR 是其中每轮候选选择环节，两者共同服务于循环。QA 的生成职责必须存在，但可以复用 S2G-RAG 已有的 reasoner；证据提取与回答也可共用底座，不必每项职责都加载一套新权重。

TreeRAG 与 MedGraphRAG 在本工程中拟作为同一位置的两个可替换后端；不默认把两套完整系统依次串联。若研究双路融合，需要另外规定候选合并、重复处理和总预算。原论文使用的资料并不相同；完整 MedGraphRAG 还引入书籍/论文和 UMLS。控制检索结构效应时，两条路线应访问同一登记的资料范围；增加外部知识或替换三层结构须另列配置，不能把资料收益归因于结构。

#### 4.8.4 论文能力与适配边界

| 环节 | 可复用的论文能力/实现 | 仍需本工程完成 | 是否需要另外选模型 |
|---|---|---|---|
| 资料与划分 | ConflictMedQA 提供任务参考；不直接充当检索知识库 | 审计独立语料、来源/版本和标签隔离 | 主要是数据工程 |
| 树/图索引与召回 | TreeRAG 的树形分块/遍历；MedGraphRAG 的图构建/检索 | 官方复现、知识库适配、保留原文溯源；提取检索阶段 | embedding 与建库 LLM 需明确配置 |
| 检索向量编码 | 各论文已有对应编码配置，工程已有 Qwen3-Embedding-4B | 审计前缀、聚合、长度、向量/索引身份；固定实验配置 | E5/BGE-M3/Qwen 等候选选择 |
| 检索结果 → SetR | SetR 已有编号文本接口 | 候选单位、稳定 ID、结构/版本保留、预算适配 | 通常是确定性代码适配，不新增 embedding |
| 证据集合选择 | 已有医疗 SetR 二轮 E1/三轮候选 | 提示和输出解析、局部编号映射、异常记录、实际任务比较 | 不重新选底座，不继续训练 |
| 句级证据提取 | S2G-RAG 的 Evidence Extractor | 原文位置/来源映射、反方与版本保留检查；与 SetR 的双重筛选消融 | 可与回答模型共享，尚未定型 |
| 证据累计与循环 | S2G 的 Evidence Context 和充分性/缺口控制 | 医疗元数据、持久化、预算、续跑和错误处理 | Judge 先保留官方3B+LoRA为复现候选 |
| 最终 QA | S2G-RAG 已包含 answer reasoner，树/图整套系统也含生成 | 统一最终回答入口、模型适配、任务输出和引用核验 | 需选具体回答底座，可沿用官方模型 |
| 长期记忆 | MemFit 提供长期会话存储/检索参考 | 是否适配证据记忆和知识更新需后续研究 | 首版未列为必需组件 |
| 统一评测/轨迹 | 各论文有各自口径 | 建立独立评测入口，固定官方/医疗适配配置、保存原输出和候选 | 主要是工程与实验设计 |

SetR 选择段落集合，S2G 的 extractor 选择段落内句子，两者层级不同但可能重复过滤；不能预设二者一起使用一定有效。先固定一种明确的证据输入策略，再做有/无句级提取的对照，检查冲突另一方是否被删掉。

##### 4.8.4.1 树/图与SetR之间的具体接口

候选适配器把后端结果整理为同一容器，字段草案为：`candidate_id`、`text`、`source_refs`（资料版本、原文块/位置、日期可缺失）、`retrieval_rank`、可缺失的 `retrieval_score`、`structure_refs`（树路径/节点或图节点/边）与后端身份。

对于图结果，优先恢复可引用的原文块；若只能取得三元组/摘要，须显式标为派生表示，并保留支持它的原文引用，不能把生成的图描述当作原文。缺乏溯源时记录缺口，不声称已实现可追溯医疗证据。

SetR 接收的是编号文本，不是稠密向量：

```text
输入：原问题 + [1]候选原文甲 + [2]候选原文乙 + ...
映射：1 → evidence_A，2 → evidence_B，...
输出：Final Selection: [2][1]
传递：恢复为 evidence_B、evidence_A，连同来源与结构记录交给证据记忆
```

不在这一步额外运行 embedding 或用一个新 LLM 改写证据。一个候选单位是什么、如何由扩展后的树/图结果截取20条、总文本量如何约束仍需显式规定；完整子图不能悄悄算作一个短段落。后端扩展池和截取次序都须保存。
统一容器和保留结构元数据只构成接入基础，不代表现有 SetR 已使用图结构、识别冲突，或已实现结构表示不变的选择。**优先候选 A：结构表示不变的证据集合选择。**

##### 4.8.4.2 源码核对及边界

- [TreeRAG 论文 Algorithm 1 与附录 A.6](https://aclanthology.org/2025.findings-acl.20.pdf)：检索输出是 chunks；论文使用 embedding、LLM 意图判断及 reranker，完整复现需保留其配置。作者代码入口仍未确认。
- [SetR 论文 Figure 2 / 3.3](https://aclanthology.org/2025.acl-long.861.pdf)：模型读取问题和编号 passage 文本，输出选中编号；QA 另用 generator。把树/图候选整理后送入该接口是本工程的组合设计，尚未证明组合效果。
- [MedGraphRAG 固定源码](https://github.com/ImprintLab/Medical-Graph-RAG/tree/d8040c7485ffbc74ef3cce07492beabb68ae150b)：`run.py` 的 `seq_ret` 返回图 gid，随后 `get_response` 调用 `ret_context` / `link_context` 并生成、修订回答；`utils.py:get_embedding` 默认调用 `text-embedding-3-small`。因此完整入口不会直接返回20篇原文候选。接入时需拆出生成之前的证据并补来源映射。把 API 编码器换为开源模型属于适配，不是仅改路径。
- 本次仅保存该 MedGraphRAG commit 的11份文本文件，校验 Git blob 与9份 Python 的 AST 语法，未执行源码；`three_layer_import.py` 等扩展入口与主入口的路径、嵌入的 CAMEL/nano_graphrag 版本仍需分别审计。根目录 MIT 不代替其内嵌组件、资料与模型的许可。
- 源码 `merge_similar_nodes` 使用相似度合并并覆盖部分属性；本工程的不同来源/版本身份不能直接沿用这一处理，需先定义保留规则。原上游快照保持不改。
- [S2G 论文 4.2](https://aclanthology.org/2026.acl-long.1185.pdf) 与固定源码：官方使用 Llama-3.2-3B+LoRA 判断充分性，Llama-3-8B 同时负责句级提取和最终回答。原始循环没有我们拟插入的医疗 SetR，该组合须单独验证。

#### 4.8.5 早期首版路线参考

当前目标是跑通“普通检索 → 三轮SetR → 证据提取/记忆 → S2G循环 → 回答”的完整基线。实现时先用普通检索+回答排查基础数据接口，再接入SetR与S2G；不提前开展树/图复现或比较。原始 S2G 每轮6条与医疗 SetR 每轮20条分开配置，并对齐或报告预算；正式对照放在首版跑通之后。

当前已完成职责和接口的资料核对与书面草案，已选三轮SetR为工程起点；最终科研模型、语料和接口实现未确定，也未运行实际问答。后续接口代码优先放共享包，避免为每套后端重写整个循环。

### 4.9 上游早期审计与复现边界（历史）

- **上游源码审计 上游身份与源码**：S2G 已固定 `a891e5652a8521e4ddbea1fa76771ff6819819e7`，保存27份文本并检查24份Python语法；MedGraphRAG 固定 `d8040c7485ffbc74ef3cce07492beabb68ae150b`，保存11份文本并检查9份Python语法。均为 GitHub MCP 获取、Git blob 校验通过的部分源码快照，不是完整 Git checkout，也未运行上游代码。S2G 固定树中未发现许可文件，许可状态待澄清；MedGraphRAG 根目录 MIT、内嵌组件另行审计。
- **基线组合 首版组合**：先普通检索完整跑通，多模型/树图比较延后。用户已选三轮SetR为工程起点；推荐BGE-M3 dense + 官方S2G判断器 + Qwen3-4B-Instruct-2507共用提取/回答，尚未部署或完成正式选型。
- **版本与环境准备 独立环境**：已创建Python3.11.15独立venv，依赖安装和CPU验收待后台任务完成；GPU设备在当前执行环境不可见，未做GPU验证。工具元数据见envs/README.md，不修改全局配置。
- **可审核方案 可审核方案**：聚焦上述基线的模型 revision、访问条件和依赖兼容性，准备独立环境和 数据接口准备接口；TreeRAG 作者仓库及 MedGraphRAG 完整源码审计均延后，不阻塞普通检索首版。

用户最新说明：TreeRAG、MedGraphRAG、S2G 在团队中已有实验经验，但无法直接移植，本工程需自行复现官方实现。用户此前亲自完成的是医疗 SetR 微调；不再将团队结果视为本工程已有可用模块。

[TreeRAG 原论文](https://aclanthology.org/2025.findings-acl.20.pdf) 附录 A.6 使用 BGE-M3、bge-reranker-large 与 Qwen-max；替换为 Qwen embedding 或 SetR 属于适配配置。论文和 ACL 页面中尚未确认作者源码地址，已向用户询问师兄使用的仓库；不能用同名项目代替。
[MedGraphRAG 官方 README](https://github.com/ImprintLab/Medical-Graph-RAG) 的 PubMed 网络检索 demo、简单 Graph RAG 和完整三层图流程需要分别审计；完整流程的 MIMIC、书籍和 UMLS 访问条件尚未准备。

### 4.10 模型职责与首轮调研（2026-10-29，未实测、未定型）

树/图负责知识结构与遍历，embedding 负责将查询和节点/段落编码到检索空间，两者共同构成检索后端。BM25 路线可不用神经 embedding；图检索是否还需实体链接、相似度匹配或图专用表示，要由对应官方实现决定。现阶段不额外引入图神经网络 embedding。

```text
知识资料 → 分块及来源/版本登记 → 平面、树或图索引
问题/缺口查询 → 对应检索后端（需要向量检索时调用 embedding）
  → 每次最多20条候选 → SetR 选集合 → 句级证据提取与累计
  → S2G 判断充分性
      不足：构造缺口查询，回到检索
      充分或达到预算：生成式回答模型 → 答案与证据引用
```

这是拟建医疗适配链路，不是已经跑通的系统。S2G 是控制框架，其判断器也是生成式语言模型；最终回答无需另配一个“推理 embedding”。证据提取与最终回答初期可以复用一个生成模型，但具体共享方式待对照方案确认。离线建树、抽实体/关系、生成摘要可能额外调用生成模型，其模型、成本和缓存应独立记录。

#### 4.10.1 检索编码器候选

| 模型 | 参数档位 / 向量维度 / 官方长度 | 调研中的用途 | 官方资料 |
|---|---|---|---|
| intfloat/e5-base-v2 | 约0.1B / 768 / 512 token | S2G 官方 dense 路线；仅英文，查询与文档需对应前缀 | [模型卡](https://huggingface.co/intfloat/e5-base-v2) |
| BAAI/bge-m3 | 参数总量待元数据复核 / 1024 / 8192 token | TreeRAG 论文使用；多语言，可做 dense、sparse 和多向量检索，初期须明确使用哪一路 | [模型卡](https://huggingface.co/BAAI/bge-m3) |
| Qwen/Qwen3-Embedding-0.6B | 0.6B / 1024 / 32K token | 小编码器成本对照候选 | [模型卡](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) |
| Qwen/Qwen3-Embedding-4B | 4B / 2560 / 32K token | 已有只读资产，多语言工程候选；尚未选定 | [模型卡](https://huggingface.co/Qwen/Qwen3-Embedding-4B) |

Qwen 官方模型卡的 MTEB English v2 检索列分别为 0.6B：61.83、4B：68.46；这是作者报告的通用基准值，不是本工程或医疗冲突任务结果，也不是当前榜单排名。BGE/E5 不在此表中强行拼接不同版本指标。
Qwen 的 query instruction 与 last-token pooling（词元聚合）不能直接套用 S2G 中 E5 的 query/passage 前缀与 mean pooling。更换编码器、revision、维度、分块或前缀/聚合配置后，需要独立版本的文档向量与索引；即使维度相同，也不能混用不同模型的查询与文档向量。

#### 4.10.2 充分性判断器与SetR

[S2G 官方实现](https://github.com/nianaaa/S2G-RAG/tree/a891e5652a8521e4ddbea1fa76771ff6819819e7) 的发布 LoRA 基于 Llama-3.2-3B-Instruct、使用 HotpotQA 重训，作者称性能相近；不能把这份 adapter 装到 Qwen 上。更换判断器底座需要独立的提示式基线或重新适配/训练，尚未授权训练。医疗任务还需验证提前停止、缺口有效性及冲突证据条件下的充分性。
SetR 二轮 E1 与三轮均为约8B档位的候选 selector；用户已指定三轮作为工程起点，最终科研版本仍未定、不继续训练；它们不承担最终回答职责。

#### 4.10.3 最终回答模型候选

| 模型 | 官方参数与上下文 | 初筛定位与需核实点 | 官方资料 |
|---|---|---|---|
| Meta-Llama-3-8B-Instruct | 8B / 8K | S2G 官方 reasoner 对照；与已有 Llama-3.1-8B 不同；需核实访问与许可 | [模型卡](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) |
| Qwen2.5-3B-Instruct | 3.09B / 32768 | 用户所举3B档位的明确型号；较早版本，qwen-research 许可 | [模型卡](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) |
| Qwen3-4B-Instruct-2507 | 4.0B / 262144 | 纯文本、仅非 thinking，作为较简单的工程候选；Apache-2.0 | [模型卡](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) |
| Qwen3.5-2B / 4B / 9B | 语言部分名义2/4/9B / 原生262144 | 较新的规模梯度候选，带视觉编码器；需分别核对完整权重规模、纯文本加载与引擎依赖；Apache-2.0 | [2B](https://huggingface.co/Qwen/Qwen3.5-2B)、[4B](https://huggingface.co/Qwen/Qwen3.5-4B)、[9B](https://huggingface.co/Qwen/Qwen3.5-9B) |
| Qwen3-8B | 8.2B / 原生32768 | 纯文本8B对照备选，thinking 模式须显式固定；Apache-2.0 | [模型卡](https://huggingface.co/Qwen/Qwen3-8B) |
| Phi-4-mini-instruct | 3.8B / 128K | 非 Qwen 家族的小参数候选，支持中英文；MIT；需核对加载代码与依赖 | [模型卡](https://huggingface.co/microsoft/Phi-4-mini-instruct) |
| medgemma-4b-it | 4B型号档位，完整规模/上下文待复核 | 医疗领域模型补充候选，需用户处理访问条款后再下载；不因医疗命名预设胜出 | [模型卡](https://huggingface.co/google/medgemma-4b-it) |

所有条目是调研候选，不是待自动下载或逐一运行的队列；模型 revision 尚未固定。上下文数字来自模型卡，不能直接当作本工程输入预算或部署承诺。Qwen3.5 的混合注意力及视觉组件使旧 Transformers/vLLM 环境不可直接假设兼容；2B 模型卡还指出 thinking 模式可能进入循环，需要记录长度异常。总参数、MoE激活参数与量化大小分别记录，不能把 A3B 当作只需存储3B权重。

#### 4.10.4 早期选型与对照建议

1. 先确认首版目标语言、ConflictMedQA 官方输出形式与独立可检索资料；最终测试预先隔离。语言问题已向用户提出，未答复前不锁定语言相关选择。
2. 源码/模型卡初筛：参数总量、语言、上下文、许可、下载权限、thinking、依赖、已有资产与公开指标。公开通用/医学指标只能作初筛；不同评测口径不合并为总排名。
3. 先固定语料、分块和检索预算比较少量 embedding；无逐文献标注时不伪造 Recall。树/图与平面检索的编码器效应和结构效应分开验证。
4. 固定同题、同一最终证据包比较少量回答模型；固定 prompt 语义、输入/输出预算、精度、可比的解码与 thinking 策略，记录任务分数、引用依据、冲突处理、异常率、token、耗时和峰值显存。可增加各模型官方推荐设置的独立对照，不能与同预算实验混报。
5. 初期复用同一证据提取器，避免更换 reasoner 同时改变前面证据；确定组合后再测完整闭环，并统计S2G的过早停止、查询质量及总成本。先逐模块选型，避免所有编码器×后端×回答模型穷举。

上述实测属于 GPU验证与正式评测，任何 GPU 任务仍须逐次先汇报并获用户批准。既有 Qwen3.8-27B 可保留为后续强模型参照，不默认部署。结论选择需用户审核，不擅自把候选写入正式运行配置。

#### 4.10.5 MEMFIT的位置

已核实 [MemFit: Efficient Long-Term Agentic Memory（arXiv:2610.00872v1）](https://arxiv.org/abs/2610.00872v1)，论文指向[作者代码](https://github.com/mitchellpiehl/MemFit)。核心为逐轮原文追加保存、词法/语义检索、交叉编码器重排，以及不替代原文的段摘要索引；段摘要仍有 LLM 调用，并非全流程无生成模型。其基准是长期会话记忆，不是医疗指南冲突裁决。可研究其来源保留和检索扩展是否适合本工程证据记忆，但尚未选为必需组件，也没有据此实现自动知识更新。

### 4.11 接口检查参考

1. 问题与标签分离；来源组、资料版本和候选身份可追踪。
2. Retriever 返回稳定文献 ID、文本、来源、版本、检索分数和排名。
3. SetR 使用本次调用的候选编号，并保存编号到稳定文献 ID 的映射。
4. 证据记忆保留每轮候选与选择，避免不同资料版本因正文相近被合并。
5. S2G 接收问题与累计证据，返回充分性和信息缺口。
6. 最终回答携带证据引用；逐题结果由独立评测模块读取官方标签。

目前尚未下载 ConflictMedQA 或构建检索知识库。它们需要分别审计和版本管理。

### 4.12 初始对照参考

固定回答模型、prompt、数据划分和预算，逐步比较模块。
官方 S2G 与 Top20 医疗适配分开命名；固定轮数、总召回量、输入 token 和调用次数等预算差异均须记录。
SetR 二轮 Epoch1 和三轮作为可切换资产；三轮已选为工程起点，暂未选择最终科研模型。

优先候选 A：结构表示不变的证据集合选择。相关性排序、冲突识别与版本取舍分别验证，不混为已有能力。

### 4.13 仓库与资产边界

代码/config/小型正式结果进入 GitHub。允许分发的数据版本按需进入 HF Dataset。
HF Model 延后，按选定 checkpoint 单独归档。原 SetR checkpoint 和完整训练状态继续保留。
新项目使用本机配置引用旧项目，不移动模型、不复制训练目录、不改现有环境。
