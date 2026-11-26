# Medical Conflict RAG — 当前科研路线与历史计划

2026-11-23最新主线：**优先研究Multi-hop RAG检索性能与效率，S2G-RAG为主基线，SetR为可插拔增强。** 当前只完成Phase 0文件/协议检查，结果见[基线检查与七天计划](../reports/multihop_s2g_phase0_audit_2026-11-23.md)。顺序为HotpotQA → 2Wiki → TriviaQA → 可选MuSiQue；先恢复官方流程，再固定模型、语料及预算比较SetR。医学三套1086题/历史G1—G3和全部Trace冻结；医疗Judge扩量、复杂Claim、Conflict及树图集成暂缓。Tree离线建库资产原样保留，未来尝试qwen3.8-27b仅登记待办，先核对本地模型身份/环境，不改配置或启动。下方带日期的旧计划为历史；当前队列以第2节本次更新为准。本轮无GPU/训练/大型下载/Teacher/合作方API授权。

2026-11-20最新主线：**先集中TreeRAG，算法与图RAG推进暂挂**。保留Claim/Conflict、医疗微调、28题审核和图来源准备的已有材料。按2.1.15.4—.12依次推进：**模型/预算确认 → 小样本建树/索引 → Tree专用端口与小库QA → 全库建树 → 全库Smoke → 获批721题评测**；验收后再确认扩另两Benchmark或转图的顺序。首版固定既有Chunk，图后续也不加外部医学资料。本轮仅规划，不自动GPU/API、下载模型或数据库写入。

2026-11-20当前：**2.3.4.8 G2 Extractor流转CPU检查完成，暂停V4.1继续开发**。302道未答对题（291错/7无效/4E）、840轮/45,204句与实际调用对应，旧14＋3＋5＝22条来源预警复现；另37道有效错题只留下部分已选关联来源，均不等于已证明的医学遗漏。没有发现已提取原句从可用视图丢失；人工Gold0，真实关键证据漏检率NA。独立18目录保留逐题表及28题人工复查队列，786项CPU测试通过，无GPU/API/训练/历史改动。见[检查结果](../reports/extractor_failure_attribution_audit.md)。下一**2.3.4.9 人工确认必要结果与条件，再决定Extractor-first局部回查或高召回Claim-first对照**；本轮不自动实现/运行新模块。

2026-11-09，按用户最新规划更新。第1节保留已完成的搭建过程；**当前只按第2节P0→P1→P2推进**，第3节是实验规则，第4节只作历史与资产参考。P0等待外部许可时，可继续P1/P2不加载模型的准备，不自动启动另一批实验。聊天使用2.1、2.2等当前编号；旧长编号在4.14保留定位。

2026-11-19当前：**2.3.4.7 Claim V4.1两次B结束，4个Result全返回、仍0Claim**。冻结A不重跑；40字段缺失、2字段重复、2个literal links不合格，不能把“有状态”当提取成功。生成后汇总文件冲突，已仅CPU原始输出重放在03/cpu_finalization_01恢复，未GPU重试；失败状态/原输出保留。774项CPU检查、247旧文件Hash通过，GPU释放/批准false。详见[V4.1](../reports/claim_v41_ledger_gate_audit.md)。下一2.3.4.8先CPU厘清逐字段职责与人工复核，不改G2/历史，不自动新GPU/训练/Conflict Analyzer。

2026-11-19此前GPU：**2.3.4.2 qid3单卡11次Smoke完成**。qid3固定输入Smoke已结束：GPU0、原Qwen无LoRA、11次生成共247.46秒，峰值allocated8.32GiB，结束后显存归零；无API/训练。X1仍只选原句9；X0/X1 Builder和四个X2窗口都未整体通过严格接收，X2空Claim，不能计提取成功或有效J2证据对照。CPU逐条检查窗口1有1条可单独通过，但未回填给Judge。J0_control充分→J1不充分，仅证实Prompt改变决策，医学依据和Gap仍待人工确认。J2为空证据且继承旧来源元数据，明确标不适用。原72包和G2不改；本批GPU开关已关闭，不追加调用或X3。下一**2.3.4.3 人工语义审核＋字段/引用/空集合CPU改进**；没有新的GPU授权。详见[提取对照](../reports/multispan_claim_extraction.md)、[Judge依据](../reports/judge_grounding_pilot.md)。

2026-11-19此前CPU准备：**2.3.4.1 人工审核工作台与Multi-span/Judge CPU准备完成**。12题每套4题，另放3个开发诊断，共15页；原72身份和旧包保持不变。工作台支持全部候选/上下文展开、默认隐藏答案、多Span/字段/关系/充分性审核、JSONL导出导入及独立审核合并；人工状态全pending，Gold0。新增40项、全仓642项CPU测试通过，原冻结与72包Hash检查通过。qid3固定2篇/2块/26句，X0/X1/X2与Judge依据对照已准备；任意单张空闲A100、原Qwen、最多11次生成/30分钟的本批GPU尚未批准，配置开关false。见[审核入口](../reports/human_annotation_pilot.md)、[提取对照](../reports/multispan_claim_extraction.md)、[Judge依据](../reports/judge_grounding_pilot.md)、[断点图](../reports/pipeline_failure_map.md)。下一**2.3.4.2 收集人工意见；获本批批准后做qid3固定输入Smoke**，不训练、不调用Retriever/API、不自动X3。

2026-11-18前阶段：**2.3.3 72题Silver与Evidence State旁路完成**。72题全部处理，822条Claim候选/994处精确引用、71条待复核关系；原72题150轮及额外2例5轮，共310条双模式State。602项CPU测试通过，307次模型输入/310份逐轮输入视图、279冻结源文件/11派生文件Hash检查通过。按本次附件授权用单卡Qwen做预标注，两次尝试累计73.7分钟，已结束，不追加GPU/API。608条Claim至少有字段因无本句字面依据被拒收，57次关系输入含原建议，均明确标待复核；完整性全部未知。MedEvidence固定329篇中254篇与摘要相同。见[72题结果](../reports/72_questions_evidence_audit.md)、[State说明](../reports/evidence_state_v1.md)、[三个回放案例](../reports/trace_replay_cases.md)。下一**2.3.4 人工复核少量高优先案例，再讨论独立医疗监督/单因素接入**；不把正式测试题或答案转训练。

2026-11-18前阶段：**2.3.2 G2/G3退化表现统计与SetR排序接口完成**。冻结02保持原样，独立诊断在`artifacts/runs/03_benchmark/evidence_audit_v1/g2_g3_diagnosis_20261118_01`；33题对→未对、18题未对→对，净少15题。退化中21题仍不充分跑满、8题判充分但未对、4题工程无效；不能将路径计数当因果错因。3462次原始不充分JSON与Trace的Gap一致，G3的1653次全为单Gap且描述明显短于G2；官方不充分训练2000条/验证200条也全单Gap，仅属分布线索。新增`paired_diagnosis.py`、`setr_ranking.py`；排序接口可比较同一已选集合的顺序、全池选择＋顺序及人工两两优先关系，缺Gold返回NA，已有文档来源只算代理。新增17项/全仓567项CPU测试通过，详见[证据评估v1第9—10节](../reports/evidence_metrics_audit_v1.md)。下一**2.3.3 筛查72题并补本轮排序/充分性标注，讨论独立医疗监督方案**；不把测试题或评估Gold转训练，未批准新GPU/API/训练。

2026-11-18完成记录：**2.3.1 Evidence Retrieval & Coverage Evaluation v1 CPU完成**。三组终版已逻辑冻结于`artifacts/runs/03_benchmark/evidence_audit_v1/freeze_20261118_02`，计数与[三组总报告](三组Baseline总实验记录与后续方向-2026-11-18.md)一致。3258条记录/7333轮/25197条实际调用日志检查、279源文件/11派生文件Hash复查通过；新增40项及当时全仓550项CPU测试通过。只算明确标为Source Proxy的来源指标，关键句/冲突/完整覆盖缺Gold均NA。72题每Benchmark24题的空白标注包准备好，尚无新增医学Gold；Health代理只用官方920配对/1840篇，首次较广stance池预检01保留停用。剩余7题保持停止，不再加预算或补跑。

2026-11-18补跑验收历史：**2.2.4.3.35 32题完整补跑及CPU验收完成**。partner_repair_20261118_03于11:35—12:51在GPU0完成；32题中16对、8错、1E、7无效。替换原32题后Tempo569/721=78.92%、Health64/81=79.01%、Med136/284=47.89%，是工程修复混合成绩，不是统一新配置全量或纯LoRA收益。102轮/2040候选/332调用及794项保护文件CPU检查通过。剩余Tempo227/386、Health151/159/179/184/197：6题输入超长、1题重复编号，本批无输出耗尽/OOM/断线。此前紧凑格式/7题修复建议仅作历史，最新已停止追加，详见上段。

2026-11-18 01:10当前：**2.2.4.3.30 断线后已获批续跑，累计369题保留，仅新增717题**。Full03在11-17 21:21由GPU1检索RemoteDisconnected停止，两卡各新增86条；与Full02合计187/182条，共369条完整逐题结果（含普通异常）。用户说明梯子断线并明确续跑；01:07 healthz及原失败Query均HTTP200，20候选映射通过。旧进程均退出、双卡归零，原模型/代码/语料/预算/题单/入库权限CPU检查通过。新root=`artifacts/runs/02_research/09_s2g_judge/partner_full_20261118_01/`，full.toml；tmux父PID1582017，日志=`artifacts/tmux/s2g_judge_partner_full_20261118_01/run.log`。01:10:54/01:11:24双卡0MiB/0%/无进程，两次检查通过；队列running，已进入TempoMed双卡初始化，不把启动算新题完成。369旧题按原字节串接为有来源指纹的派生前缀，不改旧记录；仅Tempo剩352（174/178）→Health81→Med284，共717新题，最多2868次retrieve/9321条生成尝试。双卡QA batch1、原模型/提示词/4轮Top20/主QA预算不变，Med结束停止，新关键错误仍停不自动重启。无batch Smoke/BGE/上传/训练/提交；Tree设计分支仍待确认。下一2.2.4.3.31检查新续跑进度。

2026-11-17 19:42历史：**2.2.4.3.28 用户批准续跑，Full03已挂tmux，复用197条、仅跑剩余889题**。19:36原失败Query返回HTTP200/20候选，原文映射通过；用户随后明确“续跑即可”。原模型/代码/语料、题号顺序、预算与既有入库范围CPU检查通过。新root=`artifacts/runs/02_research/09_s2g_judge/partner_full_20261117_03/`，配置full.toml；父PID1574248，日志=`artifacts/tmux/s2g_judge_partner_full_20261117_03/run.log`，session=s2g_judge_partner_full。19:42:16/19:42:46双卡均0MiB/0%/无进程，两次检查通过；队列running，已进入TempoMed双卡任务，尚未把启动当作新题完成。只读复用Full02的101/96条连续前缀（含普通异常），Tempo剩260/264题→Health81→Med284；共889新题，最多3556次retrieve/11557条生成尝试。原双卡每卡QA batch1、4轮Top20及主QA预算不变，Med结束停止；新关键错误停且不自动重启，无新batch Smoke/BGE/训练/上传/提交。旧结果、部分Trace与失败状态不改；断在中间的题从第1轮重新执行。下一2.2.4.3.29按新目录检查续跑进度；TreeRAG设计分支仍待确认。

2026-11-17 19:31历史：Full02在19:28检索断连后停止，保存197条。GPU0 idx205第1轮RemoteDisconnected，父按关键错误保护停止；两卡101/96条，385次检索尝试中384成功、1断连。三个旧进程均退出，GPU1残留running不是活跃状态。本记录与17:29启动记录保留；最新续跑看上段Full03。

2026-11-17 17:29当前：**2.2.4.3.25 合作方实际检索恢复，按原范围新开三套Full；TreeRAG暂停**。原失败Query单条0.827秒、两条并发0.426/0.463秒均HTTP200/各20候选，60条原文映射通过；证据在09_s2g_judge/connection_check_20261117_04。新root=`artifacts/runs/02_research/09_s2g_judge/partner_full_20261117_02/`，父PID1566768，tmux日志=`artifacts/tmux/s2g_judge_partner_full_20261117_02/run.log`。原代码/模型/三套完整题单/预算/入库范围CPU检查通过；仅合作方＋epoch3 LoRA Judge，Tempo721→Health81→Med284，双卡每卡QA batch1、原4轮Top20，Med结束停止。17:29:30已running、首次两卡严格归零，继续30秒第二次确认；实际完成数看新worker预测，不把启动当QA成功。中午01的0题超时与所有旧记录不改；batch Smoke保持取消，新的关键错误停且不自动重启。无训练、上传、BGE或Commit/Push；恢复根因未确认。

11-17后续用户要求继续TreeRAG：**当前CPU工作看2.1.15的细化计划，下一2.1.15.3结构/分组Schema/遍历实现**；07目录仍仅CPU准备，GPU/API等执行批准均false。后台Full按原独立队列运行，其代码/配置/数据不改；上段“TreeRAG暂停”为17:29时状态，已由本条后续指令更新。

研究场景：医学证据冲突、知识更新与多轮检索决策。Conflict包括真实矛盾、指南变化、适用人群/条件变化、治疗替换、阈值和推荐强度调整；不能把所有差异当成同条件下的相反立场，也不能只因年份更新就判定更适用。

已运行：**BGE-M3 → SetR → Qwen Evidence Extractor → S2G-style Sufficiency Judge → Qwen Reasoner**。SetR使用三轮checkpoint作为工程起点，二轮E1继续保留；Qwen3-4B-Instruct-2507分别承担提取、Judge和回答，当前Judge为Prompt-only。

| 冻结对照 | 成绩 | 记录 |
|---|---:|---|
| TempoMed r2 | 546/721，75.73% | [r2](<benchmark实验记录/TempoMed/medical_conflict_rag × TempoMed - r2 - 11.8.md>) |
| HealthContradict r1 | 57/81，70.37% | [r1](<benchmark实验记录/HealthContradict/medical_conflict_rag × HealthContradict - r1 - 11.9.md>) |
| MedEvidence r1 | 138/284，48.59% | [r1](<benchmark实验记录/MedEvidence/medical_conflict_rag × MedEvidence - r1 - 11.9.md>) |

这些是**自建全库检索适配协议**，并非全部官方协议的严格复现。三次原配置、权重身份、输入、Trace、评分和运行快照均保留，不覆盖、不追改。Gap传递、输入预算及来源标注的调整尚未证明系统性解决主要瓶颈；不继续按正式测试错题逐题调参。

当前材料：三套Baseline保持冻结；合作方完整35906块已在11-10入库，后续Smoke通过。11-14已获本批721题GPU/API明确批准并挂tmux；无需重新上传，许可旧记录与未决状态保留，训练未获本批授权。项目整理及更早进展见[handoff](handoff.md)，实验配置按experiments、数据按Benchmark归类。

## 1 搭好真实可运行的完整基线

本节为已完成搭建的过程记录，保留当时状态；不把早期“待运行”等文字作为当前任务。最新成绩见文首，下一步只看第2节。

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

## 2 后续科研与开发的唯一队列

2026-11-25本批更新：**M1.5 GPU1的15题Llama3.1医学Smoke已获批并挂tmux**。正式bge_medical_llama31_smoke_20261125_02，plan SHA256 543791620908dcb29ef04157a7ab7abbcb6f8c0fe81e23ffbe0bf84db6a59607；启动PID2044549，确认存活、正在CPU启动身份检查，随后严格GPU1空闲/UUID检查再加载。预计30—90分钟，最多60检索/195生成；结束即停止，不衔接Full/其他组。下方较早“GPU1只准备/批准false”为历史准备状态，已由本次同范围授权更新，GPU0 Tree补跑继续独立运行。

2026-11-25最新：用户指定**GPU0补跑Tree32题**，本批具体预算已获批准、tmux已启动；**GPU1只准备BGE＋SetR602＋原Qwen Judge＋Llama下游的三医学Smoke**。原Llama3的8K在固定45题137次历史提取/回答输入中有36次超出7168输入预算，涉及18题；不外推全量率或新QA成绩。按用户允许替换长上下文8B的方向，新增Llama3.1独立配置，已核对本地12推理/许可文件及291个BF16张量，与Meta固定版本一致，原生128K。原Llama3及公开多跳计划不改。GPU1未批准新推理，Tree结束不自动衔接。

2026-11-23后续更新：用户已授权下载Llama3-8B及CPU接口准备，并要求先做**合作方Retriever＋原SetR＋原Qwen Judge＋Llama Extractor/Reasoner**；同时准备S2G三个公开Benchmark。下表覆盖较早的Phase 0顺序，其后旧2.1—2.4小节保留历史定位，不自动恢复执行。[独立准备入口](../experiments/02_research/19_llama_downstream_ablation/README.md)。GPU/API/多跳语料上传尚未批准；官方S2G配置仍独立保留，不能把当前Qwen-Judge适配称官方复现。

| 顺序 | 当前任务 | 状态与完成条件 |
|---|---|---|
| M0 / Phase 0 | 官方代码、资产、协议与迁移检查 | 已完成；已有代码不等于正式数据/索引/官方模型已就绪 |
| M1.1 / 已完成 | Llama3原版下载与CPU核验 | 16.07GB固定13文件、全Hash/291张量/80.30亿参数/BF16/8K及Tokenizer均通过，下载和CPU检查进程已正常退出，无GPU任务 |
| M1.2 / CPU准备完成 | 文字答案评分、Llama测长、分片上传/查进度及5题问答脚本 | 新增共用上传脚本和独立文字问答运行器，复用原SetR/完整Gap/来源包装，Judge保留原Qwen无LoRA。983项CPU检查通过，上传/API/GPU均0；三套5题计划及所有批准false已保存。原Llama输入7168＋输出1024为待批准草案；极长输入记无效，不自动删句或拆批 |
| M1.3 / Hotpot全库建库及5题检索检查完成 | 下一步待批固定5题完整QA GPU Smoke | partner_full_import_20261124_01于11-25 00:58:55正常结束，53/53片、5233329/5233329段成功，耗时9小时52分7秒、604次API调用；tmux退出、API批准关闭。本任务未用本地GPU、模型生成0。5题各Top6共30候选ID/原文/来源/顺序核对通过，5份SetR输入已保存，未调用SetR或下游QA；qa_plan GPU批准仍false。请求Embedding qwen3-embedding-0.6B，实际revision仍未知，不当成合作方容量/服务版本已确认。用户先全库再5题的选择已满足建库部分，不自动启动GPU或正式QA |
| M1.4 / 后续 | HotpotQA官方S2G，优先BM25 | 数据已准备；BM25/E5索引和官方Llama-3.2-3B Judge LoRA仍待准备，与当前固定Qwen Judge受控路线分开记录 |
| M1.5 / GPU1 CPU Smoke准备 | BGE＋原Judge＋Llama3.1提取/回答 | 独立19/run_medical_smoke.py与bge_medical_smoke.toml；Tempo/Health/Med各前5题，共15题，只读复用三库BGE索引、原4轮/Top20、原SetR/Judge和每库预算。长上下文不自动开到128K；无API/LoRA/新语料编码/Full。新GPU批准false，正式CPU包bge_medical_llama31_smoke_20261125_02，01保留CPU草稿。固定题单/模型/代码Hash及未批准阻止设备加载均检查；1062项CPU测试通过 |
| M2 / P0 | 同条件S2G＋SetR | 原基线可信后先固定输入回放，再同题闭环；记录SetR新增调用/Token/延迟，不扩大单臂候选池 |
| M3 / P1、P2 | 2Wiki、TriviaQA泛化 | Hotpot验收后依次接入；MuSiQue为后续P3，不放第一周 |
| M4 / 其余挂起 | 医学Judge二轮、Claim/Conflict、图及EI2结构适配 | 原代码/审核/Checkpoint/Trace保留，不扩量、不训练或自动衔接；本次用户单独恢复的Tree27B准备见M4.1 |
| M4.1 / 四条已完成，停止待审 | TreeRAG Qwen3.8-27B的4条对照 | 原批use_model_defaults参数错误保留；修复后995项CPU检查通过，获批同4条于16:28:36完成。格式/ID/来源门控4/4（旧4B来源0/4），原Parser/Validator的CPU重放一致；不是医学准确率，未人审指标NA。输入4891/输出595、生成45.55秒、worker306.38秒、allocated/reserved51.53/51.74GiB，两卡释放、批准关闭。qwen38_repair_20261124_01/cpu_finalization_01有逐条表与review.html；不自动扩106行/索引/QA/训练，不干预合作方Full |
| M4.2 / 已完成并关闭批准 | 原106条位置，复用4条＋新102条 | qwen38_rows_20261124_03于17:51结束102次，格式102/102、96来源通过/6拒收；合并原4条为100通过/6拒收，不丢题。输入128819/输出17012、生成1243.72秒、worker1505.86秒、reserved峰值52.00GiB，无截断/OOM/超时；两卡释放、批准false/closed。不自动追加索引/检索/QA/训练 |
| M4.3 / CPU复核完成 | 区分6条规则误拒收、3条条件遗漏及Schema缺项 | review_rows.py只读重放106条及原XML/Chunk，100历史Hash不变；6位置/4组引用确实是rapid antigen test/tests或detection testing，仅旧规则过窄，原100/6统计不改。有限清单发现3位置/2组漏提（症状2、风险1）；53组等价原文52组标签一致，风险漏提组已计入3条，不另相加。癌症人群、插管/ECMO、部分年龄等当前Schema未容纳，原文保留，不算模型漏提。cpu_review_01有全部106卡片及28条重点样本（23组）、逐条原文证明；1015项CPU检查通过，human_verified=false、医学Recall/准确率NA。新GPU/API/生成0。下一仅建议准备保留原文的标签辅助检索对照，具体索引与GPU批次另定 |
| M4.4 / Route A全库CPU检查完成 | 用户选原目录适配版，优先全量 | tree04_full_v1独立实现，不改旧运行器/数据。全557篇/35906块、348986原文片段、557源文件及原章节树通过；原BGE索引复用，无新语料编码。2657表格记录中8个符合已验证格式，恢复120行，其余6047表格Chunk原样保留；106旧标签全可映射。33篇BioC缺PMID用既有Hash绑定PMCID清单定位，不新作外部认证。16缓存Query查全库，SetR输入均≤8540；整章扩展41—76块，13题超过旧56，故提议种子20保留/结构候选按BGE限额128/独立重排后20，未纳入ID明记Trace。V2导航词面检查106通过，但原100/6不改，条件标签不硬筛。4个本地模型Hash及1031项CPU检查通过，新模型/GPU/API调用0 |
| M4.5 / 5题完整QA已完成并CPU验收 | 复用全库与原BGE模型，验证Tree→SetR→原Qwen链路 | tree_a_qa_smoke_20261124_04于23:10:33 GPU0正常结束：5正确/0错/0无效，轮次1/4/1/1/1；8检索、29生成、257重排对，worker497.08秒/QA301.95秒，allocated峰值27.58GiB、reserved NA，无截断/OOM/超时/格式异常。160候选、35选中ID、433句位置、47摘录/51出处片段、8 Gap链、5答案引用及29生成预算CPU验收通过，原输出Hash未改；receipt在原run/cpu_acceptance_01。候选池24—49块、种子外最终候选4—12块/次；无128限额丢弃，未触发表格主题导航，不能宣称27B标签或医学召回收益。两卡释放、tmux退出、批准关闭；721仍false，不自动衔接 |
| M4.6 / 双卡721题完成并CPU验收，保持停止 | TempoMed Tree A正式QA | tree_a_qa_dual_20261124_01于11-25 10:54:19正常结束：537正确/145错/32无效/7E，ACC74.48%，较G1少9题/−1.25百分点；新增正确37、原正确退步46，其中18转无效。总10小时3分38秒、1717检索/5818生成/81014重排对，最高allocated31.45/reserved36.76GiB，两卡已释放、tmux退出、批准关闭。32无效＝10输入超长＋10SetR输出4096耗尽＋12格式/引用/枚举；单列工程候选，未补跑。CPU合并/评分/34340候选/6588选中ID/原句与来源/Gap/角色预算验收通过，原文件Hash不变；6条展示格式不算医学证据，医学Gold指标NA。真实组合为BGE＋原结构Tree＋独立重排器＋SetR602＋原Qwen4B提取/Judge/回答，无LoRA/运行时27B/API。用户先要求暂停、此轮只验收，不自动补跑、重启或扩其他Benchmark |

**M4.7 / 正在GPU0补跑**：tree_a_repair_20261125_01仅原32无效题从第1轮完整QA，单A100/batch1/BF16/SDPA/greedy，原Tree检索栈/模型不变；SetR32K/40K/8K、提取/Judge64K/68K/2K、回答32K/36K/2K，仅SetR新生成内容惩罚1.05及共享格式说明。最多128检索/416生成/16384重排对，预计1.5—3小时、硬6小时；用户已明确批准。两次归零/项目锁和加载前复查通过，12:36:36开始实际QA，完成后只合并评分并停止，不改原721输出。

接下来按这个顺序汇报，写清实际动作和资源，不只写缩写：

| 顺序 | 要做什么 | 当前情况 | 用不用我方GPU |
|---|---|---|---|
| 1 | 整理题目、正文、上传分片，并确认ID能找回原文 | Full本地已完成；仅20段接口小库成功，523万段全库尚未上传 | 不用 |
| 2 | 保存模型文字答案后，自动对照标准答案算EM/F1 | 评分脚本已补；Trivia单标准答案/别名两套口径显式分开，正式采用哪套需锁定 | 不用 |
| 3 | 数清提示词＋题目＋证据占多少Token，避免Llama装不下 | CPU预览已完成，原生上限8192；实际检索/选句后的长度仍需小测，超限不自动丢证据 | 不用 |
| 4 | 补齐三套文字问答的运行脚本、分片上传和查询建库进度的脚本；确认合作方能装下三套库 | 脚本和CPU模拟已完成；断线不重复上传、计数不符停下，三套5题问答计划已备。容量、英文设置/版本/截断、上传等仍待确认 | 本地CPU完成；真正建库使用合作方服务 |
| 5 | 全库完成后，再用5题跑完整问答 | 用户选择等523万段全库建好；5题配置及8K硬上限已备，执行批次待Full条件及具体批准；保留原Qwen Judge和SetR，Llama只提取/回答 | 完整问答要用，当前不占卡 |
| 6 | 小测通过，再让Qwen和Llama在同题、同输入/预算下配对比较 | 不自动衔接全量；先锁定题目范围及评分口径 | 要用，另批 |

### 历史任务表（保留，不再作为当前执行顺序）

| 原顺序 | 工作与科研方向 | 历史状态 | 当时交付目标 |
|---|---|---|---|
| 2.1／P0 当前 | Retriever替换：先完成树/图工程 | 合作方评测及修复已冻结；本轮恢复树/图CPU结构与端口 | 2.1.15.4确认Tree建库模型/重排预算；2.1.16推进同语料图建库适配 |
| 2.2／P1 暂不追加 | S2G Judge微调/替换 | G3通用LoRA接入及补跑已完成；主项目暂不追加医疗算法优化 | 不干预另一工作区/对话的任务；等工程对照准备好再讨论后续微调 |
| 2.3／P2 暂挂 | Claim Builder、Conflict/Coverage Analysis | CPU检查与人工复查材料保留，未接主循环 | 先不继续V4.1、Conflict或28题审核；工程完成后再恢复 |
| 2.4 | 检索或Judge单独验证后，再研究组合 | 尚未开始 | 独立消融、成本和失败分析，再决定正式架构 |

上述方向A/B与循环策略A/B、历史“优先候选A”不是同一组编号。**优先候选A：结构表示不变的证据集合选择继续保留**，作为C/D可评估的研究目标，尚未证明有效，不取代用户对创新机制的审核。

### 2.1 P0：合作方Full单轮检索与公平对照

#### 2.1.1 已有材料与本次范围

| 材料 | 位置/状态 |
|---|---|
| TempoMed原文 | artifacts/data/raw/tempomed/；557篇，原文不重下、不重新切块 |
| 固定语料与题面 | artifacts/data/derived/tempomed/{context_v2,mcq_v1,preparation_v2}；35906块、721道shuffle_1题，保留可见选项 |
| Windows包 | artifacts/data/exports/partner_rag/tempomed/v2/windows/；smoke与full分开，Full网络执行仍锁住 |
| Linux来源映射 | 同级linux_only/chunk_sources.jsonl；原ID、正文、PMID和XML节点位置保留 |
| 自动许可清单 | artifacts/data/derived/tempomed/license_audit_20261109_01/{license_audit.csv,manual_review.csv}；旧upload_review.csv不覆盖 |
| 独立适配脚本 | experiments/03_benchmark/tempomed/partner_rag/；[说明](../experiments/03_benchmark/tempomed/partner_rag/README.md) |

已有离线路径：Linux准备→用户在Windows VPN调用完整RAG→回传原始响应/候选→Linux按稳定ID恢复来源并接SetR。2026-11-09用户已建立反向隧道，并授权Linux经127.0.0.1:18191查询已有Smoke集合；在线结果见2.1.3.1。不创建/修改隧道或全局网络，不把此授权扩大为Full上传或GPU多轮QA。独立Embedding API与完整检索工具仍分开。题面和选项可传，正确答案、Explanation、用于评分的每题新旧PMID名单不传。

#### 2.1.2 Full上传前条件表

| 条件 | 已确认 | 还需要什么 |
|---|---|---|
| 文献许可 | 242篇可按明确条款准备；238篇许可类型明确；77篇需逐篇看，原记录保留 | 用户暂停逐篇复查；先确认学校/项目统一审批或其他使用依据及第三方存储范围。17篇NO-CC、自定义等未明依据不自动放行，也不直接判禁止；Full不删减 |
| 合作方存储与处理授权 | Windows VPN的20块Smoke已成功 | 明确Full语料可否在其服务存储、编码、记录日志、备份/留存及作其他用途；不自动推定已获Full授权 |
| 新Collection与删除 | Smoke使用独立新集合 | 提供的OpenAPI未列出Collection删除接口；确认创建/删除权限、删除方式与数据残留处理，不使用生产/开发集合 |
| 服务容量及超时 | Smoke20块/5题成功 | 约90.34MB、35906块的导入上限、并发、轮询/检索超时、失败恢复；不以Smoke推断Full性能 |
| 模型与配置身份 | 已能显式关闭附加检索功能 | 固定完整RAG实际Embedding及索引版本、默认开关；不能仅凭单独Embedding API的模型名推定检索服务配置 |
| ID、正文及来源 | Smoke100条候选对应正确；原位置在Linux恢复 | Full同样逐条检查；char_ranges=[]仅在window_radius=0验证，窗口扩展另确认，不编造位置 |
| 上传执行 | 尚未执行 | 条件满足后仍由用户确认Full范围并手动执行；不自动删文献或生成删减版正式Benchmark |

#### 2.1.3 单轮对照准备

先固定同一语料、shuffle_1题面/选项、Query、Top-K≤20、SetR/Extractor/Judge/Reasoner及各自预算。合作方显式关闭Rerank、Query Fusion、Sub-question、BM25与窗口扩展，debug=true；保存最终候选顺序、分数和原始响应，检查ID和正文，不能按数组下标猜配。

**需要另备同口径BGE单轮对照**；冻结r2为多轮链路，不能把两者的分差解释为纯检索器收益。单轮下游调用与评分配置在正式运行前单独确认。文段召回只能在有可信支持文段标注时算Recall；命中题目关联PMID不等于找到了关键句。后续TreeRAG/MedGraphRAG、混合或自适应检索用独立配置，先确认作者源码/原文锚点和建库成本，不同时改下游。

##### 2.1.3.1 Linux在线接口Smoke（已完成）

复用Windows已入库20块集合，经环境变量指定loopback Base URL及集合；独立`partner_rag/online_retriever.py`与`online_smoke.toml`，不改BGE入口。3个非敏感请求（普通/人工完整Gap/另一问题）均HTTP200，各20候选；60条ID/正文/分数/来源/最终顺序对应正确，SetR输入5184/5279/5184 token，未加载模型。请求显式关闭额外功能；接口逐轮原样传Query，未来可交原SetR/Qwen端口，实际Judge多轮尚未运行。356项CPU检查通过。

结果集中`artifacts/runs/03_benchmark/tempomed/partner_online_smoke_20261109_02/`。配置路由返回401，服务模型/索引版本未确认；初次停在401的`_01`保留，没有检索。18191仅监听127.0.0.1、UID1000；未验证本机按用户隔离，其他本机用户通常仍可连接。未改网络、上传、启动Full/GPU或提交。

##### 2.1.3.2 3题真实完整链路Smoke（2026-11-09已结束，输出异常待处理）

用户确认3题包含Judge及最终Qwen回答，最多4轮。原Windows Smoke前三题idx0/182/365、原20块集合；独立`partner_rag/run_online_pipeline.py`和`online_pipeline_smoke.toml`，原BGE不改。下游权重/Prompt/完整Gap/来源说明/A策略及预算与冻结r2一致，最多12次API检索和39次生成，无训练、上传或正式ACC。逐题保存原始API/模型输入输出、引用、XML来源、候选顺序及停止原因；早停自然发生，不为展示强制多轮。CPU两轮预设模型/HTTP分支通过，不冒充真实模型测试。

360项CPU检查通过。配置路由401保留未知、不绕过；实际Embedding/Reranker/策略、服务版本/索引设置及隧道访问范围的待确认表集中在[partner README](../experiments/03_benchmark/tempomed/partner_rag/README.md)，按用户最新要求不阻塞非敏感小规模Smoke。18191只监听loopback，同机用户可能访问，不改SSHD/iptables/路由/VPN。用户随后明确“卡空了可以跑smoke了”，两卡均0MiB/0%后，本批GPU0单卡batch1/BF16/SDPA/greedy于北京时间23:23启动，预计10—25分钟另计CPU权重指纹检查；GPU1不使用。tmux socket为`artifacts/tmux/partner_pipeline_smoke_01.sock`，session为`partner_pipeline_smoke_01`，PID1192539；日志为`artifacts/runs/03_benchmark/tempomed/partner_online_pipeline_smoke_20261109_01/run.log`。启动检查health200、config401，当前进入权重身份检查，尚无QA结果；不自动重启或扩至Full。许可事项按用户最新要求暂挂起，既有记录和Full上传边界保留。

运行于北京时间23:23:14—23:32:55结束，9分41秒，状态completed_needs_review。8次在线请求全部200，160条候选逐项重查ID/正文/分数/顺序/完整来源与原响应及Trace一致；5次相邻轮完整Gap正确传到查询、SetR和提取上下文。idx0第三轮SetR末行输出[C]（应为文段数字编号）而停止；idx182跑满4轮、无提取证据，最终E且无引用，完成完整职责；idx365首轮SetR达到4096输出上限、没有最终选择而停止。SetR/提取/Judge/回答实际8/6/6/1次，共21次；没有输入超限或OOM，峰值已分配28.54GiB，检查时两卡均0MiB/0%。20块topk20不评检索质量，也不把弃答当模型性能结论；本批不能称3题全链路全部通过。原始记录和运行前后输入/源码SHA检查通过；随后仅清空本批配置批准字段，不重跑或上传Full。

##### 2.1.3.3 下一步：准备SetR输出异常处理方案，再申请小批重测

用户同意先加编号/精简输出要求。检查idx365的4096 token原文确认反复讨论“是否选[4]”，同一句长句出现3次，尚无最终选择；不是持续增加新证据。独立`partner_rag/online_pipeline_output_smoke.toml`已准备，只在SetR消息末尾加数字编号/A—E区分、分析300词以内及及时结束的提示；硬输出仍4096，其他预算/题面/候选/Gap/下游均不改，不同时加重复惩罚或提上限。复用原runner，实际消息和模式写Trace，严格解析不放松、不补写或重试；原配置及运行记录字节保留。363项CPU检查和真实8消息长度检查通过，新增144 token后输入5869—7212，未加载权重、联网或启动GPU。新批授权false，待单独批准同3题/GPU0/最多4轮、预计10—25分钟另计权重检查；正式检索效果仍需完整语料，不能用20块Smoke判性能。若提示约束无效，再讨论单独的轻度重复惩罚对照；语义循环不保证由token惩罚解决，暂不扩至Full。

##### 2.1.3.4 同3题输出稳定性重测（已获批，后台等GPU0空闲）

只运行上述新配置，GPU0单卡、原20块集合、最多4轮/每轮20候选，batch1/BF16/SDPA/greedy；保留原输入/上下文/输出预算，预计10—25分钟另计权重检查。逐题检查是否仍输出字母、是否到达4096上限、实际执行职责及停止原因；没有新批准不启动，不自动追加惩罚、提高上限或跑Full。原3题结果作只读对照，不能称正式Benchmark成绩。

用户随后明确“等卡空重测”，授权本批等待后启动一次。北京时间23:57已建立tmux等待任务，PID1208903，socket=`artifacts/tmux/partner_output_smoke_01.sock`，session=`partner_output_smoke_01`；日志=`artifacts/runs/03_benchmark/tempomed/partner_online_output_smoke_20261109_01/run.log`。当前GPU0有611MiB/0%，尚未加载模型或请求API；每30秒只读检查，显存和利用率归零后才进入原runner，仍有两次启动前资源检查。run目录launch.py绑定68份输入/源码/config指纹，等待前后不一致就停止；网络/模型/OOM等错误不自动重启。等待时间不计入预计运行时间，Windows VPN/隧道需持续在线。

##### 2.1.3.5 下一步：检查本批状态与原3题逐题对照

2026-11-10北京时间00:14:16—00:30:07运行结束，15分51秒（不含此前约17分钟等卡），completed_needs_review。idx0从第三轮字母编号异常变为4轮后回答C/无引用，Judge仍不足；idx182从4轮回答E变为第4轮空集合只写`### Final Selection:`、缺少`[]`而异常；idx365从首轮4096耗尽变为第3轮4096耗尽，仍反复分析。完整回答仍1/3，字母误选1→0、空集合格式异常0→1、输出耗尽1→1，没有证明整体稳定性提高。8→11轮、21→29生成调用，不能把9分41秒→15分51秒全归于单次生成速度变化。

11次在线检索全200、220候选与raw/Trace/原来源逐项一致，8次相邻轮完整Gap传递通过；API总耗时2.02秒。输入/源码/旧批和本批原始记录SHA检查通过，无输入超限/OOM，峰值已分配24.18GiB。检查后只清空本批配置批准字段，不重跑。数字格式约束有局部作用，300词提示未可靠阻止长分析；20块语料仍不评检索或QA性能。

##### 2.1.3.6 下一步：确定空集合格式与长输出的最小处理方案

用户明确20块Smoke只证明服务器接通，停止据此调准确率；授权处理空集合及Full脚本，许可讨论暂挂。空选explicit_empty_v1已实现于独立runner：只处理自然结束、末句明确空选且最终裸标题漏括号的情况，原始输出、解析文本、动作/原因分别留Trace；合法[]原样接受，字母/越界/截断/含糊空标题不自动修复。A策略保持此前Evidence Memory。历史19条SetR输出CPU重放只1条可整理，不补写旧回答/评分。本次不增加重复惩罚或8192预算，不再对20块小库做性能判断。

#### 2.1.4 Full单轮入口与同口径BGE准备（CPU完成，本批仅导入建库）

复用`partner_rag/run_online_pipeline.py`，两份配置`partner_single_full.toml`/`bge_single_full.toml`使用同557篇/35906块/721道shuffle_1、单轮/20候选、冻结权重/原预算及同numeric_concise_v1＋explicit_empty_v1。只更换Retriever；BGE复用旧索引，不覆盖r2四轮记录。两份实际Full CPU准备和369项检查通过，候选顺序及内容SHA与旧BGE索引一致。API Retriever扩展Full范围，执行前绑定批准记录和完整入库日志（35906新增、0跳过），不混服务/集合/请求Embedding型号；预测关闭后才读标签评分，普通异常继续，关键错误停止，不自动重试。

完整步骤集中在[Full准备说明](benchmark实验记录/TempoMed/partner_rag_full_readiness.md)，不再新增报告。默认未批准的操作记录在`artifacts/cache/partner_rag/full_approval.json`；v2记录许可讨论deferred_by_user，不伪造旧审查完成状态。旧v1/许可成果/原导出包均保留；本次没有Full上传、API、GPU或提交。

##### 2.1.4.1 本批Full导入完成（35,906条全部入库）

2026-11-10用户在明确“上传文段→合作方Embedding→Milvus存储、不用本地GPU”后回复“可以继续”，仅批准本批一次Full导入及状态查询。16:42北京时间启动项目tmux，集合`smk_tempomed_full_v2_20261110_test`；隧道healthz=200/ready=true、仅监听127.0.0.1，集合不存在检查返回404。运行目录`artifacts/runs/03_benchmark/tempomed/partner_full_import_20261110_01/`，日志run.log，socket=`artifacts/tmux/partner_full_import_01.sock`，session=`partner_full_import_01`。复用90,339,678字节/35,906块原文件，不上传721题/标签、不用GPU；本批操作批准仅import/status，许可讨论仍deferred_by_user。脚本只提交一次，最多轮询7200秒；关键错误停止，不自动重传。

结果：北京时间16:46:17正常结束，含上传共4分12秒；一次上传53.1秒、HTTP200，task_id=`892ee721c671471f9cfc43d06e0ba1d8`，最终succeeded、total=inserted=35906、skipped=0、error=null、exit_code=0。本地重新检查数据SHA及同服务/集合/模型的完整入库记录通过，未重复上传、未发送721题或使用GPU。尚未验证Full集合的真实候选返回；下一少量Query/API另明确范围。

##### 2.1.4.2 Full集合5题检索检查通过（CPU/API，不用GPU）

用户明确“可以下一步”，本批仅查此前Smoke同5题idx0/182/365/547/730，shuffle_1题面/选项与Full包一致。复用PartnerRetriever，使用独立本批retrieve批准记录及既有完整入库凭据，max_requests=5；所有开关与单轮Full准备相同。5次HTTP200、每题20条，共100条ID/原文/分数/顺序/来源与原响应一致；SetR原生模板加数字输出提示的CPU输入6017—8861 token，全部≤16384。API总1.399秒/均0.280秒，仅本批5次测量，不外推全量QA耗时或准确率。保存于`artifacts/runs/03_benchmark/tempomed/partner_full_retriever_smoke_20261110_01/`，raw_responses含原响应/SetR输入，retrieval_results含标准候选及原XML来源；launch/approval保存本批固定5题范围。未上传、加载权重、用GPU或修改冻结BGE；实际服务修订版本仍未知，未再访问需认证的config。

##### 2.1.4.3 完整语料5题单轮问答准备完成，本批因隧道断开停止

用户明确“先准备5题单轮完整问答配置与CPU检查，现在GPU在用等空我们就跑”。本批复用run_online_pipeline.py，新增full_pipeline_smoke.toml：同idx0/182/365/547/730及shuffle_1选项、35,906块Full集合、单轮/20候选、GPU0单张A100、batch1/BF16/SDPA/greedy，原SetR/回答16K、提取/Judge32K输入，输出SetR4096/其余1024、原来源及空选规则；最多5次API和20次生成。预计5—15分钟，另计等待和CPU权重身份检查。不训练、不重传、不跑721题；普通逐题异常保留继续，关键故障停止，不重试。

373项CPU检查及真实5题/全库准备通过，单轮CPU模拟确认Judge判不足仍到最终回答；输入只缩小到原5题，不缩小语料库，标签仅在预测关闭后评分。原20块Smoke、Full导入/5题API记录、共享src与冻结配置共48份文件SHA不变。新配置本批runtime已按用户等空指令绑定对应run，Full API使用另一本批固定5题批准；两份721题配置仍false。后台等待只查GPU0，归零后核对指纹并运行一次；Windows VPN/隧道需在线，运行期间不要改本批绑定代码/config/输入。

北京时间17:28:08已启动等待，PID155116，socket=`artifacts/tmux/partner_full_pipeline_smoke_01.sock`，session=`partner_full_pipeline_smoke_01`；目录`artifacts/runs/03_benchmark/tempomed/partner_full_pipeline_smoke_20261110_01/`，run.log/launch.py/pid集中保存。604份输入/代码/config绑定；每30秒只查GPU0，启动确认时43,078MiB/100%，尚无API/模型调用或status。不是已开始推理，不挤占、不自动换卡或重启。

##### 2.1.4.4 已完成：完整库同5题单轮Smoke，下一准备同口径全量对照

GPU1于16:54:15—17:00:39完成，共6分24秒含检查/加载，5题问答合计3分44秒；5题选项全对，各执行一次检索及SetR/Extractor/Judge/Reasoner，共5次HTTP200和20次生成。100条候选ID/正文/顺序/分数/来源、47句原文位置及引用独立检查通过；无格式、空集、输入输出超限或OOM，无格式补写，峰值已分配25.12GiB。Judge充分2题、不足3题，后者按单轮上限回答，不等于证据支持已验证。原记录及输入/源码SHA不变，exit_code=0、进程退出；只清空当前配置GPU批准，未启动全量。5/5仅工程Smoke，不能与原BGE四轮r2直接归因比较。下一固定两后端相同单轮配置、确认全量范围与资源后另批申请；/config401及许可待确认项仍保留。以下为本批等待/启动过程。

用户随后明确“不用指定GPU0”。旧01等待任务未加载模型/检索，已安全退出（130）；新02于北京时间16:53:11启动，PID673585、socket=`artifacts/tmux/partner_full_pipeline_smoke_20261112_02.sock`、session同名，日志=`artifacts/runs/03_benchmark/tempomed/partner_full_pipeline_smoke_20261112_02/run.log`。每30秒同时检查两卡，任一连续两次完全空闲才选一张，同时空闲选0；选定后只更新实际物理卡号和CUDA可见卡，其他配置不变。82项相关CPU检查通过，605份文件绑定；首次检查GPU0忙、GPU1空闲1/2。原5题/全库/单轮/预算不变，不双卡、不重试、不自动追加721题。以下16:38记录为已结束的前一等待任务。

16:53:42 GPU1连续两次完全空闲，16:53:43选定物理GPU1进入原runner启动检查，physical_gpu=1/CUDA_VISIBLE_DEVICES=1/device=cuda:0。此时尚无status或模型调用；后续按实际日志检查，不把选卡成功当问答完成。

用户先授权30秒空卡监测，随后明确回复“批准同5题空卡后运行”。healthz=200/ready=true；79项相关CPU检查通过（含8项空卡监测），实际准备5题/35906块及605份文件绑定通过。原idx0/182/365/547/730、单轮/Top20、GPU0单张A100、BF16/SDPA/greedy/batch1、SetR/回答输入16K、提取/Judge32K、输出SetR4096/其余1024，最多5次检索/20次生成；预计5—15分钟另计等待/权重检查。关键错误停止，不训练、不重传或追加721题。

北京时间16:38:52启动新tmux等待，PID671239；socket=`artifacts/tmux/partner_full_pipeline_smoke_20261112_01.sock`，session同名；日志=`artifacts/runs/03_benchmark/tempomed/partner_full_pipeline_smoke_20261112_01/run.log`。复用`scripts/watch_gpu.py`每30秒只读检查，连续两次显存0、利用率0且无计算进程后再次核对身份并进入runner；启动确认时47251MiB/74%、仍在等待，未加载模型。仅本新run获批，原失败目录保留。此前独立只读监测已交给本启动器，不重复后台等待。

以下为11-10旧批背景：

用户最新要求“先别监听了，等我手动检查卡吧”，覆盖此前等空启动指令。已确认等待tmux/PID退出，并清空本批配置GPU批准/绑定字段；没有新建等待任务、查询GPU、访问API或修改SSH监听。等用户通知后再明确下一批范围，不自动排队。

用户说明VPN短断；本批18:15:17等到GPU0空闲，18:18:03在GET /healthz遇ConnectionResetError，尚处preflight，完成0/5、gpu_used=false，未加载模型或发出检索Query。任务正常按关键故障规则停止、exit_code=1，无自动重启。检查时18191无监听，健康请求ConnectionRefusedError(111)；需Windows恢复VPN及原SSH反向隧道，工程不改路由/SSHD。先复查健康状态，再明确同5题新run及本批GPU批准；保留失败记录，不重复上传全库或覆盖原run。

先看每题API/SetR/提取/Judge/回答是否实际执行、编号与引用能否恢复、空选/超长异常如何记录及单题时间；不要求5题必须全对，不凭5题定论检索器优劣。真实停止原因与原始输出保留；本批完成后不自动跑721题。全量仍需固定两组同口径并单批确认。

##### 2.1.4.5 当前：四轮全量与多组测速CPU准备

按用户最新要求，全量使用r2相同721题shuffle_1/35,906块、A策略、最多4轮/每轮20候选、原权重/Prompt/完整Gap/来源与预算；只替换Retriever。新增partner_multiturn_full.toml、bge_multiturn_full.toml；原单轮配置和历史结果保留。正式对照恢复原SetR提示和严格解析，不将Smoke额外编号精简提示/补空括号混入检索器收益。

统一入口`partner_rag/run_multiturn.py`，参数集中`multiturn_smoke.toml`：single同8题单卡→dual同8题双卡4+4→long四角色各2个最长历史正常输入→batch_single同32个固定输入按1/2/4/8及4个预热。最多64次retrieve/348个生成序列，预计45—90分钟另计等待与文件检查；不含Full。问答始终每卡batch1，固定输入batch测速不等于完整多轮并发；全量时间从真正单/双卡问答估算，区分加载开销。长输入提取器31,812/Judge30,240 token，不伪造、截断或宣称覆盖未来全部合作方输入。双卡全量361+360、最大2,884检索/9,373生成，须另批确认。

399项CPU检查及20组实验登记通过；实际721题/原索引/数据身份、模型路径、固定调用及最长输入准备通过。用户要求等空卡：已启动只读监测`partner_gpu_watch_20261112_02`，每30秒查GPU0/1，17:38两卡连续空闲后正常退出，未加载模型/API。获批后的实际队列使用`--wait-for-idle`，单卡组等任一卡、双卡组等两卡，每组重新检查；关键错误停止整批，不重试或自动下一档。新API批准与GPU批准仍false，不沿用旧5题授权。说明/命令集中[Full准备说明文首](benchmark实验记录/TempoMed/partner_rag_full_readiness.md)，不另开报告。

##### 2.1.4.6 多组Smoke执行记录（已完成）

11-14 21:28检查：`partner_multiturn_smoke_20261114_03`已在严格0MiB/0%/无计算进程/连续两次确认后完成dual与batch_single，20:24:42正常退出；加上此前完成single与long，已批准Smoke无剩余组。dual同8题6对/2错、逐题最终选项与single一致，未见格式/length异常；batch1/2/4/8全部完成，较大batch未加速。持续监测仍在，执行队列因完成退出；未启动721题或训练。详细原始结果在对应run，常规汇报在聊天中说明。以下为历史过程。

11-14 15:19最新：用户要求显存完全空，已撤回16MiB容差并停止正在运行的batch。long原8次已完成且保留，batch仅6条输出为中止记录；新run `partner_multiturn_smoke_20261114_03`只等dual/batch_single，严格0MiB/0%/无计算进程/两次确认，不限时。监测PID1269947、队列PID1269958同时启动，日志monitor.log/run.log，416项CPU检查通过；当前GPU1仍6MiB，不算空卡，不自动清理或重置GPU。以下16MiB记录为已撤回历史。

11-14 15:09最新：用户要求单/双卡按可用资源直接跑。已切换新run `partner_multiturn_smoke_20261114_02`，队列PID1266847、独立持续监测PID1266837；日志集中run.log和monitor.log。只续原dual/long/batch_single，有单卡先做单卡组，不被dual阻塞；不限时等卡，本批允许≤16MiB残留但仍须0%利用率/无计算进程/两次确认。415项CPU检查通过，原single不重跑；旧等待队列和旧监测已在确认身份后安全退出，旧结果不改。详见handoff最新条目。

11-14最新：原03队列昨晚22:49因默认12小时等待上限退出，0新增推理；纯监测仍在。已补runtime.idle_wait_hours=0不限时等待，408项CPU检查通过；12:58启动新run `partner_multiturn_smoke_20261114_01`（tmux同名、PID1233620），只续排dual→long→batch_single/最多32次retrieve，不重跑single。严格空卡标准与原模型/预算不变，旧结果保留，OOM/身份/引擎/I/O仍停，不自动Full。日志在新run/run.log。

11-13最新：02的single已完成8题（6对/2错/0无效），问答607.29秒/组耗时736.22秒，峰值25.49GiB，单卡721题粗估15.24小时。dual因CPU准备期间被其他任务占卡，在模型加载前停止；long/batch未跑。已补仅用卡前的资源等待和suite原顺序后缀，405项CPU检查通过。10:49新run `partner_multiturn_smoke_20261113_03`（tmux同名、PID935802）只续排dual→long→batch_single，状态waiting_dual；原single不重跑、旧记录不改、新API至多32次。用户已授权空卡后自动执行，不重复申请；OOM/身份/引擎/I/O等关键错误仍停，不自动Full。

2026-11-13用户明确批准启动suite，并允许已明确范围并排队的任务等空后直接执行，不重复询问。401项CPU检查及实际输入准备通过；两卡空闲、healthz通过。10:14:52启动tmux `partner_multiturn_smoke_20261113_02`，PID930114，socket在artifacts/tmux，日志在同名run/run.log；独立运行配置绑定suite/GPU0、1，最多64次retrieve，不含721题/训练/上传。启动确认处于CPU准备阶段；每组自动等所需卡空闲，关键故障停整批、不重试或降档。原准备与Full配置不改，历史记录保留。前01目录仅授权字段固定值填写错误，在用卡前停止；新02修正配置，未放宽代码门控。以下未批准描述为11-12历史。

用户随后要求保持监测：18:40新tmux`partner_gpu_watch_20261112_03`持续检查GPU0/1，PID714087，宿主确认存活；每30秒记录，**空闲后也不退出**，不设等待超时，直到手动停止。日志在同名run下run.log；原只读02已结束。新增--continuous通过28项相关CPU检查，仅监测、不加载模型/API，4组GPU批次仍未批准。新队列获批后再处理本监测，避免重复启动。

拟本批run=`partner_multiturn_smoke_20261112_01`。CPU检查、实际数据/索引/固定输入准备通过后汇报具体参数，取得批准再登记runtime与仅64次retrieve范围并启动tmux。只读监测不等于GPU实验已排队；批量档位有OOM风险，OOM停止，不自动降档续跑。Smoke完成后先汇报速度、显存、普通异常与输出漂移，再单批申请721四轮Full；原r2及所有许可成果保持不变。

##### 2.1.4.8 721题双卡batch1配置检查（已完成）

2026-11-14用户选择每卡batch1并要求复核全量。独立目录`artifacts/runs/03_benchmark/tempomed/partner_multiturn_full_20261114_01/`已有config.toml、pipeline.toml与尚未批准的approval.json，复用run_multiturn.py的full模式，不新增执行器。416项CPU测试通过；实际全量准备绑定608份文件，721题ID/题面/选项与冻结r2逐字相同，557篇/35906块与旧BGE索引身份一致，下游配置与归档r2一致；计划双卡361+360题，每卡batch1、A策略、4轮/20候选，最多2884次retrieve/9373次生成。原SetR提示/严格解析，不混入Smoke的精简提示或空选补括号。GPU/API批准均false，未检索或加载模型；healthz=200/ready=true。下一步明确本批执行批准后才等双卡严格归零运行，不自动追加其他实验。

##### 2.1.4.9 首批721题全量因网络故障停止，已保留45条

23:35进度检查：GPU0在22:38对idx50第2轮retrieve收到RemoteDisconnected，父队列按关键故障停止两worker；宿主两卡已空、tmux与三个进程均已退出，无自动重试。已有45/721条预测（GPU0 25、GPU1 20；43条有最终答案、2条格式异常也保留），剩余676题须独立续跑；不重跑已保存异常、不补造评分。GPU1状态文件残留running不代表进程存活。当前healthz已恢复200/ready=true，仅说明健康接口恢复，不确定是VPN/隧道还是服务端暂时断开。以下为本批启动记录。

用户明确“开始挂tmux跑，非意外不停全量”。本批独立GPU/API批准已绑定`partner_multiturn_full_20261114_01`，不沿用Smoke授权。北京时间21:55:18启动，tmux session同名、socket=`artifacts/tmux/partner_multiturn_full_20261114_01.sock`、父PID1364698；目录`artifacts/runs/03_benchmark/tempomed/partner_multiturn_full_20261114_01/`保存config/pipeline/approval/launch及run.log，启动确认仍在CPU文件检查，不冒称已完成推理。执行模式仅full，双卡361+360、每卡batch1、最多4轮/20候选，预算与2.1.4.8一致。两卡严格0MiB/0%/无计算进程/两次确认后用卡，不限时等卡；普通样本异常保存后继续，关键故障停整批且不重试。未新增上传、训练或后续实验。独立纯监测PID1269947仍活跃。

##### 2.1.4.11 剩余676题续跑（04:25超时中断，新增保存359题）

用户明确“续跑一下”，沿用原模型/参数/评分规则，无需重复询问同批范围。复用run_multiturn.py新增完整题目记录续跑：检查来源运行停止、题面/下游配置/来源文件一致，保留已保存普通异常，跳过45条记录；只将剩余676题分到双卡各338，最后合并成721题后读标签评分。旧45条及原Trace/运行快照字节不改；仅调度入口增加续跑逻辑，原模型调用/Prompt代码保持一致。419项CPU测试及实际618文件准备检查通过，API仅批准剩余676题/最多2704次retrieve，最多8788次生成。模型/精度/输入输出预算/4轮/Top20保持原样，预计约10—12小时另计等待与加载。

北京时间23:44:31在新目录`artifacts/runs/03_benchmark/tempomed/partner_multiturn_full_20261114_02/`挂tmux启动，session同名、socket在artifacts/tmux、父PID1369246。主日志run.log，分卡日志full/gpu0/run.log和full/gpu1/run.log；启动时CPU文件检查，后续严格等双卡0MiB/0%/无计算进程/连续两次，不限时等卡。普通样本异常保留继续，网络/OOM/设备/身份/I/O关键错误停，不自动重试、上传或追加实验。

##### 2.1.4.12 剩余317题续跑（已完成）

2026-11-15用户明确再次续跑。前两批累计404条（45+178+181），原记录及普通异常不重跑；仅剩317题双卡159+158，原batch1/模型/Prompt/4轮/Top20及输入输出预算不变，最终合并721题后评分。现有续跑代码直接复用，419项CPU测试及628文件/无重复遗漏/配置身份检查通过；本批API上限1268次，生成上限4121次，预计约4—5小时另计等待与加载。

07:10:22挂tmux启动`partner_multiturn_full_20261115_01`，新run在artifacts/runs/03_benchmark/tempomed、socket在artifacts/tmux、父PID1392548；run.log及full/gpu0/run.log、full/gpu1/run.log分别记录。启动时CPU检查，严格等两卡归零两次后加载模型，普通异常继续，网络/OOM/设备/身份/I/O关键故障停止，不自动重试或追加其他实验。

##### 2.1.4.13 721题已完成并通过CPU合并与评分检查

2026-11-15 11:13:22，`partner_multiturn_full_20261115_01`正常完成，exit_code=0；三批原预测45+359+317合并721题，行内容与原记录一致，无重复遗漏，题面/选项与BGE r2一致。按本批shuffle_1的721条标签独立复算通过：559正确、136错误、22无效、4弃答E，ACC77.53%；BGE r2对应546/143/23/9、75.73%，净增13正确、+1.80个百分点。51题改善、38题退步，后续可对照具体证据，不预先归因于某模型。异常保留、不自动补跑；原始Trace与模型调用仍在三批run中，最终有序预测为新run/full/predictions.jsonl，总评分为manifest/groups.full.score。两卡已释放，未启动其他实验。常规结果在聊天汇报，不额外创建报告。

##### 2.1.4.14 22条异常检查（建议保留Baseline，不补跑）

SetR 9条：输出到4096上限8条、最终选择格式1条；Judge 9条：非法Gap类别8条、判充分却列缺口1条；回答4条：引用ID不合规3条、输入18053超过16384的1条。异常共3.05%，BGE r2为3.19%。原参数补跑不能解决预算/格式问题；改规则后只补失败题会改变对照条件，因此建议冻结77.53%、保留全部异常与分母，继续下一Benchmark。

#### 2.1.5 当前：HealthContradict与MedEvidence合作方测速队列

| 材料/步骤 | 当前状态 |
|---|---|
| 原冻结输入 | Health 81题/1840篇/12905块；Med 284题/329篇/2709块。全库盲检索，答案/发布立场/配对名单不传 |
| 数据包与独立库 | artifacts/data/exports/partner_rag/{healthcontradict,medevidence}/v1/；52.89MB/10.46MB；两套smk_<dataset>_full_v1_test均已succeeded，全数插入、无跳过 |
| 授权 | 原approval.json不覆盖；本批suite_approval_20261115_01.json记录用户明确批准传输及小规模检索，许可状态仍not_reviewed，不伪造已审查 |
| 共用入口 | common/partner_suite.py；每套partner_smoke.toml。复用分类QA、原API客户端及批生成器，不套用ABCDE评分 |
| 队列 | 单/双卡及长输入已完成；用户已取消batch8。Health batch1/2/4结果保留；Med如补测只考虑1/2/4，未启动新批次。长输入/batch不产生新QA成绩 |
| 原预算 | Health提取/Judge49152、回答32768；Med32768/16384；SetR16384。BF16/SDPA/greedy，4轮/20候选，输出SetR4096、其余1024 |
| CPU检查 | 429项通过；补充在线端口无需本地encoder的连接点检查。原文/ID/来源不变；Health首题CPU检索20条映射通过，尚无新QA答案 |
| 运行状态 | _02单/双卡及长输入6组完成；Health batch1/2/4完成，batch8提取器OOM于20:29停止全队列，Med batch未开始，不自动重启。_01初始化错误记录保留 |
| 日志与结果 | 当前artifacts/tmux/partner_suite_20261115_02/run.log，status.json记队列；逐组结果artifacts/runs/03_benchmark/<dataset>/partner_suite_20261115_02/；旧_01日志保留 |

用户已授权此队列空卡自动运行：GPU0/1任一卡或双卡按任务需要满足0MiB/0%/无计算进程，30秒连续两次确认；单卡任务不被双卡等待阻塞。普通格式异常记录继续，OOM/网络/身份/I/O等关键错误停止，不自动重试。不自动追加正式81/284题或训练，结果优先聊天汇报。

用户已明确“批准修复后的8组队列，空卡自动跑”，两套_02父manifest已登记本批授权。原独立Collection与Health已完成CPU检索只读复用，不增加API上限；未来若再次遇到关键错误仍停止，不自动重试。

20:58检查：OOM后本批进程均退出、两卡空闲，只有原持续只读资源监测仍运行。已保存的6组和Health batch1/2/4不重跑；建议QA仍每卡batch1，后续如补Med batch须另批批准，不重试Health batch8。单/双卡答案存在差异，原因待检查；10题测速成绩不当正式Benchmark结果。

用户随后明确取消batch8：Health不重试、Med不再测8；未来配置和共用入口已限制为1/2/4。旧_02计划及结果保持原样，未重启GPU。

#### 2.1.6 已完成：Health合作方双卡batch1全量

用户在Health Smoke讨论后明确“那就batch1全量”，本批只执行Health，不延伸Med或训练。

| 项目 | 本批配置 |
|---|---|
| 数据 | 全81题、1840篇/12905块全库盲检索；复用现有独立Collection，不上传、不切块 |
| 模型与循环 | 只将BGE换为合作方Retriever，原SetR/Qwen/Prompt/完整Gap/来源标注；策略A、4轮/Top20，含Smoke题但不复用答案 |
| GPU与预算 | GPU0/1各41/40题，每卡batch1/BF16/SDPA/greedy；提取/Judge49152/53248、回答32768/36864、SetR16384/20480；输出SetR4096、其他1024 |
| API范围 | full_approval_20261115_01.json单独绑定81题、现有集合、原数据哈希；最多324次retrieve，无额外上传权限 |
| CPU准备 | 432项通过；全81题身份/原预算/Prompt及41＋40分卡检查通过；10题×预设2轮接口模拟通过，不当作医学正确率 |
| 配置/入口 | experiments/03_benchmark/healthcontradict/partner_full.toml；共用run_dual_classification.py --wait-for-idle |
| 运行记录 | artifacts/runs/03_benchmark/healthcontradict/partner_full_A_20261115_01/；总run.log，gpu0/gpu1各有run.log、Trace、调用与预测 |
| 后台/规则 | tmux=health_partner_full，socket在artifacts/tmux/health_partner_full_20261115_01/；21:38挂起，双卡0MiB/0%/无计算进程连续30秒两次确认后启动；普通异常继续，关键错误停止不重试 |

22:41:24正常完成，62分34秒；正确61、正常错答9、无效11，ACC75.31%，较冻结BGE70.37%高4.94个百分点。50项保护文件、81题合并身份及复算评分检查通过，两卡已释放；没有新MD或追加GPU批次。

#### 2.1.7 已完成：验收Health全量，比较BGE

按全部81题分母报告正确/错误/无效、与BGE 57/81（70.37%）的差值、耗时与显存；保留逐轮结果和异常，不为改善分数自动补跑。完成后再安排Med及其他模块对照，不自动追加。

#### 2.1.8 当前：Med后续Smoke与全量CPU准备就绪

| 工作 | 范围、位置与状态 |
|---|---|
| 已完成，不重复 | 合作方单卡10题5/10、双卡同10题4/10，均无格式异常；8次历史长输入通过。原记录partner_suite_20261115_02不改 |
| 剩余批量Smoke | 单卡GPU0/1任选空卡，同32份真实保存输入测batch1/2/4（另4次角色预热），约20—40分钟；无API、无新QA成绩 |
| Smoke准备 | common/partner_suite.py --prepare --batch-only --dataset medevidence；结果准备在artifacts/runs/03_benchmark/medevidence/partner_suite_med_batch_20261115_01/；execution_groups只含batch，11-16本批GPU批准已登记 |
| 全量 | 原284题、329篇/2709块、独立测试Collection；双卡142＋142、每卡batch1，预计4—6小时。原Prompt/SetR/Qwen/Gap/来源/评分不变，不复用Smoke答案、不重新上传 |
| 预算 | Med提取/Judge32768/36864，SetR/回答16384/20480；输出SetR4096、其余1024；BF16/SDPA/greedy，4轮/Top20 |
| 配置与API模板 | experiments/03_benchmark/medevidence/partner_full.toml；同包full_approval_20261115_01.json精确绑定284题、最多1136次retrieve；GPU及API执行批准均false |
| CPU检查 | 436项通过；284题142＋142分卡、同BGE预算/题目/来源及32份重放消息身份通过，10题×预设2轮接口通过；待批准模板检查不会写成批准或发送API |
| 后续顺序脚本 | artifacts/tmux/med_partner_next_20261115_01/start.sh，先单卡batch对照，再等双卡跑全量；脚本语法已检查，未启动tmux。任一步关键错误停止，不自动重试或执行后一步 |

#### 2.1.9 已完成：Med剩余批量Smoke

用户11-16明确“可以跑smoke”。仅执行同32份固定历史输入的batch1/2/4、另4次预热；原SetR/Qwen、BF16/SDPA/greedy及预算不变，预计20—40分钟。不调用API、不追加完整QA或全量。使用独立artifacts/tmux/partner_suite_med_batch_20261115_01/start.sh；run.log/status.json在同目录。严格按0MiB/0%/无计算进程、30秒两次确认任选空卡，关键错误停止不重试。旧顺序脚本本批不使用。

00:53:22全部完成：batch1/2/4各260.31/414.12/624.64秒、峰值25.67/29.82/37.14GiB，均无格式异常/输出耗尽/OOM。53项保护文件及同32份角色＋请求身份检查通过，原始token输出较batch1变化19/18份，不能当作QA准确率变化；batch1最快。进程已退出，两卡释放，未调用API或追加全量。

#### 2.1.10 已完成：运行Med合作方全量

用户11-16明确“可以启动全量”。Med原284题、329篇/2709块现有独立库；双卡142＋142、每卡batch1，策略A/最多4轮/Top20、BF16/SDPA/greedy，原SetR/Qwen/Prompt/Gap/来源/分类评分及角色预算不变，预计4—6小时。仅retrieve最多1136次，不重复上传、不复用Smoke答案、不追加其他任务。partner_full.toml及同包full_approval_20261115_01.json已登记本批批准；CPU题目/语料/模型/预算检查通过，healthz返回ready=true。独立启动器artifacts/tmux/med_partner_full_20261116_01/start.sh，严格双卡完全空闲两次确认后运行；普通异常保留继续，关键错误停止不重试。

结果目录artifacts/runs/03_benchmark/medevidence/partner_full_A_20261115_01/（沿用准备时名称，实际启动11-16），总日志run.log及gpu0/gpu1各run.log，原BGE及Smoke记录不变。Windows VPN/SSH隧道是实时检索依赖。

#### 2.1.11 已完成：验收Med全量

实际01:03:08—04:14:30，双卡142＋142全284题保存，50项保护文件、身份/有序合并/预测指纹与独立复算通过。合作方140正确/137错答/7无效、ACC49.30%、Macro-F1 40.09%；BGE138/140/6、ACC48.59%、Macro-F1 40.58%。ACC+0.70个百分点、Macro-F1低0.49个百分点，收益很小；两卡已释放。异常3条输入超长、2条SetR输出问题、1条Judge未知类别、1条回答缺引用数组，全部计入分母，不自动重跑。

#### 2.1.12 已完成：汇总三套Retriever对照

按用户要求，新目录docs/中科大脑端口评测/集中保存[全量评测汇总-2026-11-16](中科大脑端口评测/全量评测汇总-2026-11-16.md)：包含三套本轮及历史结果、与BGE/公开参照差值、类别变化、异常和正确计时口径。只新增文档，未改历史记录、配置或评分。

#### 2.1.13 已完成目录和CPU入口：树／图Retriever独立复现准备

目标流程：**树或图检索 → 恢复原文ID/正文/来源 → 每轮至多20候选 → 原SetR → 原提取器 → 原Prompt-only Judge → 原回答模型**。S2G微调消融由另一对话负责，先单独测检索后端，再研究组合，不能同时更换两个模块后把收益归给某一个。

| 模块 | 复现工作目录 | 已有内容 | 尚缺什么 |
|---|---|---|---|
| TreeRAG | [07_treerag_reproduction](../experiments/02_research/07_treerag_reproduction/experiment.toml) | 用户确认按[论文](https://aclanthology.org/2025.findings-acl.20.pdf)自行复现；prepare.py只读检查、配置及旧遍历草案 | LLM建树、标题编码、意图判断、真实遍历/重排与索引；不是作者代码复现 |
| MedGraphRAG | [08_medgraphrag_reproduction](../experiments/02_research/08_medgraphrag_reproduction/experiment.toml) | [官方仓库](https://github.com/ImprintLab/Medical-Graph-RAG)固定d8040c7485ff；206文件内容、188份Python语法与假DB函数检查通过 | 独立环境、Neo4j、建图模型/Embedding，以及图节点到原文的映射 |
| 共用来源接口 | [06_conflict_provenance](../experiments/02_research/06_conflict_provenance/experiment.toml) | 复用稳定ID、原文恢复与版本保护；新retriever_preflight.py不读标签、不写结果 | 真实后端的建库时来源绑定；CPU示例不能算实际语义召回 |

论文中的TreeRAG仍用BGE-M3做Embedding，另用Qwen-max与bge-reranker-large；这些只是论文配置记录，未批准下载或调用。MedGraph固定环境为Python3.10.9/torch2.4/Transformers4.44，不能直接覆盖现有Qwen推理环境；其代码调用外部LLM/Embedding，完整三层方案还需要MedC-K/UMLS等额外资料。先区分原论文复现与固定Benchmark语料的适配，不能默认两者相同。

本次复查38项相关CPU检查通过；独立prepare.py支持--check和--dataset，读取现有三套输入并检查Schema、数量及少量原文往返。两份reproduction.toml的GPU/API/数据库写入/训练均为false，模型选择与建库协议保留待定；未修改原始语料、切块或冻结配置。

#### 2.1.14 当前：先检查合作方异常，准备独立补跑

用户11-16要求优先统计本轮无效题，判断能否处理工程原因后重跑。只读复查三套最终预测及各自采用的原始调用/Trace：TempoMed22、Health11、Med7，共40道；其中10道输入超限、13道输出耗尽，另17道编号/Gap/引用或充分性逻辑未通过。输出耗尽中4道明显重复、5道SetR分析较长、4道提取列表截断，不能统一认为增加长度即可解决。另7道有效回答为空引用警告，不改其原评分。具体统计本次在聊天汇报，不新增报告或改原结果。

##### 2.1.14.1 已完成：独立格式与长度修复（CPU）

入口[repair_generation.py](../experiments/03_benchmark/common/repair_generation.py)，配置[partner_generation_repair.toml](../experiments/03_benchmark/common/partner_generation_repair.toml)。追加格式说明并保留严格解析，不自动补引用/改Gap类别/猜最终选择；SetR仅对新生成内容加1.05重复惩罚，其他角色不加。题目、候选/原句顺序、完整Gap及来源不变；这不是保证合法输出的语法约束解码。

| 角色 | 新输入上限 | 新输出上限 | 总上下文 |
|---|---:|---:|---:|
| SetR | 32768 | 8192 | 40960 |
| 提取器 / Judge | 65536 | 2048 | 69632 |
| TempoMed、Med回答 | 32768 | 2048 | 36864 |
| Health回答 | 49152 | 2048 | 53248 |

只选40道无效题原来失败的那次调用：Tempo22/Health11/Med7，对应SetR12/提取5/Judge15/回答8。40份原始消息长度可复现，新增格式说明后最长输入分别9174/43357/57156/42415 token，全部完整容纳，不截断；444项CPU检查通过，不加载权重或使用GPU。独立准备目录artifacts/runs/03_benchmark/common/partner_repair_calls_20261116_01已保存必要请求、代码快照和输入指纹；逐任务原始输出将分存各Benchmark同名新目录，尚无GPU运行状态。

##### 2.1.14.2 已完成：获批后重放40次失败调用

单张A100 80GB，GPU0/1任选严格空卡（0MiB/0%/无计算进程，间隔30秒两次确认），batch1/BF16/SDPA/greedy，预计20—45分钟另计等卡和权重检查。没有合作方API请求、不继续整题QA、不训练；普通格式错误留存继续，关键错误停止不重试。用户明确“批准本批40次GPU重测”，已在本批配置与manifest登记；40份请求、代码与原记录指纹再次检查通过。13:18:53启动tmux监测，session=partner_repair_40，socket/log位于artifacts/tmux/partner_repair_calls_20261116_01/；首个启动器在加载模型前收到SIGHUP，未产生调用，仅调整自有会话挂断处理后进入监测。验收恢复多少次合法输出、是否仍超长/重复、耗时和显存，不报告新QA准确率。

##### 2.1.14.3 已验收：40次均可解析，仅8次最终回答可独立评分

北京时间13:20:50—13:35:02，GPU0、40次调用全部完成；Tempo22/22、Health11/11、Med7/7经原解析器独立复查可用。原问题分别为10次输入超限、13次输出耗尽、17次格式/逻辑异常，均未再阻断；没有新输入超长、输出耗尽或OOM。79项保护文件、40次请求与原调用来源/顺序/消息/参数/自然EOS逐项检查通过。原9次SetR耗尽现1445—2732 token结束，4次提取耗尽现1102—1409；不能分离归因于提示、惩罚或预算中的某一项。

剩余提醒：Health topic187两次最终选择顺序完全一致，原解析器允许且给warning，未完全满足新增“只输出一次”的提示；4次Health提取仍选234/259、297/313、257/267、242/270句，格式可用不代表过滤质量好。回答引用ID均合法，但未判断语义支持或医学正确性。峰值已分配34.59GiB/缓存39.86GiB；进程退出，两卡归零。验收后仅清空当前配置本批GPU批准，原run/预测/Trace/评分和授权快照不改。

固定调用通过不代表最终答对；其中8次最终回答评分为Tempo3正确／1错、Health2正确、Med2错，其余32次没有最终答案。历史成绩与分母不改，工程修复版另列，不能把正常错答或达到轮数上限自动列为工程失败。

##### 2.1.14.4 已完成：32题从第一轮完整补跑

用户另行批准后，partner_repair_qa_20261116_01于北京时间16:49—18:12在GPU0完成，沿用已测修复格式／重复惩罚／预算，A策略4轮／Top20，303次生成、93次检索。Tempo18题12正确／3错／3无效，Health9题5正确／1错／3无效，Med5题2正确／2错／1无效；无OOM或网络中断。当前GPU/API开关已关闭，不自动重试7题。

##### 2.1.14.5 已验收：补跑与汇总完成，原Full保持冻结

32题完整QA与8次最终回答重放分开记录；仅内存替换原40道无效题，得到Tempo79.61%、Health83.95%、Med50.00%的修复后混合统计，不能作为统一新配置全量或微调Judge收益。7道仍无效为4输入超长、1Judge类别错误、1句子编号越界、1SetR重复耗尽输出。CPU离线回放93轮，1860条候选及303条调用记录（299次生成／4次超限拦截）、来源、停止和评分逐项一致；691项保护文件按运行时版本通过。结果、配置与下一Judge对照集中在原汇总文档，不回写旧预测或评分；本次无新GPU/API。

#### 2.1.15 当前主线：TreeRAG固定Chunk适配（11-20恢复）

用户确定“先固定Chunk做适配版，再补论文分块版”。三组Baseline现已冻结；恢复树/图的独立CPU工程，不占GPU、不请求合作方或教师API。真实建库模型、索引和实验配置仍待确认。

##### 2.1.15.1 先说清楚要复现什么

依据[论文3.1/3.2、Algorithm 1、附录A.5/A.6](https://aclanthology.org/2025.findings-acl.20.pdf)自行实现；作者源码尚未确认，不用同名无关仓库替代。论文提示图Figure9/10与PDF已有本地副本。

| 论文做法 | 固定Chunk首版怎么对应 | 不能混淆的地方 |
|---|---|---|
| LLM划分段落、生成分层标题和编号 | Chunk正文及ID固定；先恢复原章节，再让LLM给已有块分组/补标题 | 原章节树只算工程起点；LLM分组完成前不能称Tree-Chunking已复现 |
| 把上层标题加到编码文本前 | 新建`index_text`，原正文仍从原语料取回 | 当前Chunk已带部分标题，要比较实际增加了什么，避免重复加标题 |
| 判断Query是否需要总结/列举 | 输出0或1，决定是否沿树补文段 | “证据不充分”不等于“需要列举”；不能直接用S2G verdict代替意图判断 |
| 命中组节点向下展开；命中叶子回到直接父组再向下展开 | 按Algorithm1做多层树遍历，明确直接父节点 | 不是每次回到整篇文献根节点、拿回整篇原文 |
| 扩展后重排 | 重排后返回至多20个原始Chunk | 重排器与树的收益要分开比较，生成标题不能当医学证据 |

论文主要评测中文单文档；本工程为英文多文献。TreeRAG改善同篇资料的信息衔接，不自动识别跨文献冲突或裁决新旧指南。第二阶段才单独实现论文分块，另存语料与同切块对照。

##### 2.1.15.2 当前材料与代码位置

| 材料 | 已有状态／位置 |
|---|---|
| 原语料 | `artifacts/data/derived/tempomed/mcq_v1/inputs/corpus.jsonl`；557篇、35906块，ID/正文/来源不变 |
| 问题 | 同级`questions.jsonl`，正式采用721道shuffle_1；建树不读题目、标签、Explanation或题目关联PMID |
| 只读检查 | 07目录现有`prepare.py --check`；并非真实建树或检索 |
| 旧遍历草案 | 05目录；仅预先给定分组与意图的CPU示例，不是多层树或LLM建树 |
| 来源映射 | 复用06目录原文恢复契约；旧source_path经现有迁移规则找真实文件，不重建旧软链接 |
| 已补工程 | 07目录`tree_index.py`恢复原章节/分组Schema并检查，`retrieve.py`提供种子→意图→扩展→重排→Top20端口；真实编码、意图模型、重排器尚未选择/调用 |
| 索引与结果 | 分别写`artifacts/indexes/treerag/<版本>/`和`artifacts/runs/02_research/07_treerag_reproduction/<run_id>/`，不覆盖BGE索引 |

11-17仅CPU读语料：35906块均有章节路径，路径长度2—8；35868块正文已以文章标题开头，所有块的`embedding_text == text`；单篇2—795块，同一文献同一路径最多91块。这些是输入特点，不代表标题层级的语义质量已确认。

##### 2.1.15.3 CPU结构与输入输出检查（11-20已实现）

本轮新增原章节树、局部编号分组协议、独立index_text、任意层级遍历和严格重排端口。TempoMed纯CPU恢复**557根/35,906叶、70,506节点**，原文Hash不变；6,969个章节节点只有路径元数据定位，明确不冒充精确XML标题位置。结果在`07_treerag_reproduction/native_structure_20261120_01`。这只是原章节结构，未做LLM分组、Embedding或语义效果实验。图端补充`08/source_ledger.py`，三套语料的来源目录独立生成；图节点/关系仍为0。

3篇输入预览已保存`grouping_preview.jsonl`：全文16/51/119块，本次仅展示其中4/26/26块的一个完整原章节组，不把预览当全文建树。新增17项、全仓803项CPU测试通过；树结构回读与来源Hash通过；图源码固定206文件/188份Python语法检查通过。无模型、API、数据库或训练调用。

| 顺序 | 具体实现 | 怎么验收 |
|---|---|---|
| 2.1.15.3.1 | 每篇文献独立建根，原章节作父节点，固定Chunk作叶子；保留原顺序 | 所有35906块各有一个归属；无环/孤儿/重复挂载；跨文献、跨版本不合并 |
| 2.1.15.3.2 | 定义LLM分组接口：输入已有块的局部编号＋正文＋章节；输出分组/父节点/标题，程序恢复稳定ID | 越界、漏块、重复归属、跨来源或打乱顺序一律报错；原文由程序读取，不接受模型重写原文 |
| 2.1.15.3.3 | 定义独立编码文本；保存原生与生成标题的区别 | 只补未有的上层信息；原`corpus.jsonl`和`embedding_text`不改，不放宽共享数据读取器的原文约束 |
| 2.1.15.3.4 | 用三层以上预设树测试意图0原样、意图1按直接父组扩展；去重后进入重排 | 检查叶子、组节点、单叶组、重叠种子、超过20块、缺失节点和稳定同分顺序；假模型结果只算工程检查 |
| 2.1.15.3.5 | 独立Adapter输出`RetrievalHit(Candidate, rank, score)` | Candidate ID/正文/来源可逐字恢复，rank连续；SetR只收到原文与本轮编号，生成标题不是候选证据 |

节点字段至少为`node_id / parent_id / document_id / kind / title / title_origin / source_locator / chunk_id / order`。原生章节和LLM组分开标明；节点ID需绑定文献、结构版本与原文位置，同名标题不能直接合并。时间/版本未知继续为空，不从题面补造。

静态树与节点来源固定在索引内；每轮走过的路径另写Trace，不能随检索改同一Candidate的身份。先运行CPU结构检查，再审批真实模型调用；不以CPU假向量测试冒充语义效果。

##### 2.1.15.4 当前：确定首版模型和预算，补真实调用准备

目标分开看：**工程可替换**＝Tree能独立返回Top20原文，接SetR并完成Gap驱动的多轮问答；**效果可比较**＝同语料、同题目、同下游设置实际评测。能接上不代表准确率已超过合作方。

目前已有原章节树、分组Schema和CPU检索端口；**尚缺真实建树总控、增强向量索引、意图/重排模型接入、正式Tree运行端口与Benchmark入口**。图RAG先保留已有材料，等Tree这条链路跑通再推进。

首版仍叫“TreeRAG固定Chunk适配版”，不重切35,906块。Tree内部继续用Embedding找种子，并不是取消BGE后只靠树搜索。Tree用本地树文件/向量索引，**不需要Neo4j数据库**；按建议的本地模型方案也不依赖合作方VPN。

**11-20三套语料只读检查：都有原Chunk和来源映射，但不是都有原文章节。** 检查对象为各Benchmark的`inputs/corpus.jsonl`，并回看MedEvidence发布的title/content和HealthContradict发布的text字段；不读取答案来构树。

| Benchmark | 文献／Chunk | 现成结构 | 仍需的数据处理 |
|---|---|---|---|
| TempoMed | 557／35,906 | 557篇均有标题以外的章节路径及原文heading来源；现有树的6,969个章节节点只有路径元数据，不能假装有精确标题位置 | 复用原章节，在同章内分组/补标题；检查整篇覆盖、分批连接及未知位置 |
| MedEvidence | 329／2,709 | 所有Chunk的section_path都只有文章标题，没有结构化章节；163篇仅1块 | 多块文献可按原文顺序生成逻辑组；单块保留单叶，不为凑树重新切块；是否采用该结构策略待用户确认 |
| HealthContradict | 1,840／12,905 | 所有Chunk的section_path为空；发布数据是网页纯文本，没有可直接复用的HTML标题树；123篇仅1块 | 在同文献内生成逻辑组、保留原顺序与URL；不能把生成标题标成原网页章节，策略待确认 |

补充限制：MedEvidence的329篇中，254篇“fulltext视图”的content与发布方abstract视图完全相同；其余75篇也不能只凭视图名称断言是完整全文。按冻结语料做适配，不自动补下载全文或HTML。单块文献沿树无法补出更多原Chunk；逻辑分组可行不等于能带来检索提升。原始标题、路径元数据、模型生成标题分别标明来源。

**工程按6个板块依次完善。前3项主要是一次性建库，后3项在每轮查询时使用。**

| 板块 | 实际准备内容 | 检查/对照重点 |
|---|---|---|
| 1 原文与树底座 | 固定Chunk身份；文献→原章节→原Chunk；没有章节则保留文献根和原Chunk，不造原章节 | 每块恰好归属一次；同名/新旧版本不混合，原位置可回溯；当前Tempo底座已有 |
| 2 分组与标题 | 分组Prompt由现有GROUP_SCHEMA生成；模型只返回组标题与原位置编号，CPU组装父子关系；补总控、分批、失败记录与回读 | 同章内、连续且保持原顺序；不漏/重复/改写正文；全篇与单个预览章节组分别验收。跨原章分组属于待审分支 |
| 3 Embedding与索引 | 为每块生成独立index_text（新增组标题＋原文，不重复原生标题），沿用固定Embedding身份另编码 | 编码文本变了就重编码；旧向量不混用。索引绑定语料/树/模型/Prompt版本，生成标题不是证据 |
| 4 种子召回 | 本轮完整Query（原题/选项＋最新完整Gap，保持基线拼接方式）→向量检索 | 先按Top20种子草案；记录实际Query、ID/排序/分数；在无树扩展的配置下也可运行 |
| 5 意图判断与树扩展 | 判断是否需要更广上下文；意图0保留种子，意图1从叶子回直接父组、取其原Chunk后代 | 去重、完整记录路径和扩展池；只补同篇关联上下文，不能保证找到另一冲突来源。扩展规模与溢出处理待实测确认 |
| 6 重排与Pipeline端口 | 独立重排器按Query给扩展候选打分，取至多20块；TreePorts送入原SetR/Extractor/Judge/Reasoner | 重排器与SetR职责不同；保留原文及两阶段分数，不改下游。按题/轮保存Trace，不只保存last_trace |

真实建树配置需写明：语料/结构版本、生成模型revision、分组范围、每批Token、最大组大小/层数、Prompt/Schema版本、失败与恢复规则。检索配置另写：Embedding revision/编码方式、index_text规则、种子数、意图模型/Prompt、扩展上限、重排器revision/输入长度、最终Top20。**这些目前是待确认字段，不是已启用参数。**

| 待定项目 | 首版建议（尚未定稿） | 谁处理/何时确认 |
|---|---|---|
| 分组/补标题、Query意图模型 | 先用已有原Qwen3-4B，不用S2G LoRA；Prompt与下游Judge分开 | 用户确认模型路线；我准备Prompt、共享Schema、实际Token测长 |
| Embedding | 继续用本地BGE-M3，增强文本另建索引 | 用户确认后准备；旧BGE索引不覆盖、不混用 |
| 重排器 | 论文的bge-reranker-large分词器长度配置为512；可另选长输入bge-reranker-v2-m3（配置8192），但这属于适配选择；本地未查到已确认权重 | 用户选择更贴论文或优先保留长Query/Chunk。先固定版本和精确测长，不能静默截断，不自行下载或拿SetR替代 |
| 输入与输出预算 | 按完整原章节和Token分批；标题长度、分组深度、意图输出、扩展/重排上限显式配置 | 先CPU测长，再提交具体方案；不预设能把795块整篇一次喂入 |
| 下游对照版本 | 建议先沿用原Qwen Prompt Judge；SetR/Extractor/Reasoner不变 | 正式矩阵前确认统一预算和Prompt，不能把修复混合成绩当成统一配置 |
| GPU运行 | 先按单卡batch1规划，每批说明范围/卡数/参数/时间 | 本节只是计划；每批实际用卡仍单独批准 |

我可以先做不加载模型的代码、Schema、Token测长与CPU模拟。上述模型选择、重排/扩展策略分支交用户确认；确认后再准备可审核的小批执行配置，不自动启动GPU。

长度检查：三套现有Chunk保存的BGE分词长度均≤512，但“Query＋Chunk”的重排输入以及“新增标题＋Chunk”的Embedding输入会更长，不能沿用512直接截断。每个模型用各自Tokenizer重新测长；最大长度不等于运行时必须填满。重排器长度依据：[large配置](https://huggingface.co/BAAI/bge-reranker-large/blob/main/tokenizer_config.json)、[v2-m3配置](https://huggingface.co/BAAI/bge-reranker-v2-m3/raw/main/tokenizer_config.json)。只核对公开配置，未下载权重或实际运行。

决策分两次：**现在**确认首版分组/意图模型、Embedding和重排器、是否限于原章内分组；**Tempo验收后**再确认无原章节的两套语料是否采用生成逻辑组，以及先扩Benchmark还是转图。分批覆盖、原文映射、共享Schema、记录/回读等CPU机械工作无需逐项审批；新增GPU仍按本批具体范围单独批准。

##### 2.1.15.5 真实建树小样本：先章节组，再完整文献

11-21最终小规模关口已结束：2026-11-21 Tree04最终T2-Direct CPU验证完成：独立tree04_t2_direct_v1，正式run tree04_t2_direct_20261121_03；01缓存指纹读取CPU错误/02初版保留，03完整源路径与逐上下文缺失审计。复用原56Chunk、106临床行＋4图注、57向量组及16Query，新增BGE/Query编码、GPU/Qwen/API/SetR/QA/训练均0。三路48份4K对照，A/B32份与旧输出一致、16题行排序一致；2346原Chunk片段、772处行级上下文及原文脚注校验，161份历史Hash不变。C平均完整来源行PICO8.0/探针14.2，对比B2.0/2.2；预登记source hints全部交付为12/12及4/4，A/B各4/12及1/4，均不是医学Gold。门诊B已保8条条件/推荐，只缺topic_context；抗凝B/C均4提示，1种see before仍不完整（2重复位置）。新增20项、全仓927项CPU测试与离线HTML切换/草稿不升级Gold检查通过。最终INCONCLUSIVE：原文交付效率改善，医学必要性/独立可理解性未人工确认，Recall/临床错误率NA；冻结Tree主动扩大开发，保留T2/Direct资产，若研究者愿意仅人审现有4探针＋4固定PICO。不自动追加模型、数据、训练、全库或完整Pipeline，T3继续冻结。报告reports/t2_direct_comparison.md、reports/t2_final_decision.md。

11-21 12:43本批最终状态：2026-11-21 Tree04双路线GPU已完成：A在GPU0仅BGE编码129段、16Query×3方案×2预算共96份结果，worker51.32秒、编码0.59秒，allocated/reserved1.16/1.24GiB。B在GPU1完成4/4单行原Qwen4B无LoRA调用，4899输入/566输出、生成16.44秒、worker73.29秒，显存7.82/7.89GiB；JSON/Schema/ID均4/4，来源门控0/4：4主题误引C1而非T1，门诊行无据加重症、COVID住院行无据填uninfected，未被CPU修引用或删错后接收。无截断/OOM/超时，两批正常退出、批准false/closed、两卡0MiB/0%/无进程。A的4K来源提示全覆盖PICO4/12、探针1/4，与Flat相同；16K/20块时T2为12/12、4/4，Flat12/12、3/4，均为未人工确认的Source Proxy、非医学Recall。12PICO自匹配，T0仅旧标题控制；保守完整Unit含上下文，不能把未完整覆盖当无相关正文。907项CPU检查/100历史Hash通过。报告reports/tree04_parallel_smoke_results.md，正式run tree04_parallel_20261121_02/final_audit_01有逐行审核/成本/产物Hash。建议A先人工核查、不直接接QA；B暂冻语义标签，不扩106行、不组合A/B、不追加8B/新GPU/API/训练。

11-21最新CPU任务切为两条独立路线：`07/tree04_parallel_v1`、结果`tree04_parallel_20261121_02`。A为106推荐行＋4图注回退、57去重向量输入、原文层级/56Chunk映射及16查询同预算检索准备；Flat/冻结旧标题控制/T2共用原文4096/16384Token，完整旧T0的5题另列。B为4固定旧失败Unit的单行稀疏observed协议；不强制列unknown，WHO量表分开，有限字段之外的医学内容不算模型漏检。903项CPU检查和100历史Hash通过。两支Manifest与审核页已交付，gpu_approval各false，新GPU/API0；下一独立申请A的BGE129段编码（单A100/batch8、2—5分钟、600秒硬限）及B的Qwen4B原权重4次（单A100/batch1、8K/10K/512、3—6分钟、600秒/单次120秒）。A检索价值/B语义可靠性尚未实证，Gold指标NA；不自动组合、扩106行语义或接SetR完整QA。

11-21 03:48本批停止验收：固定8行小测实际只2次/4行次，首批JSON错误，次批2行均拒收且触发疑似跨行条件串用（门诊行被填邻行不吸氧），剩4次取消；4行组未执行，一致率NA，0有效接收。不是OOM/截断/超时；两卡已归零、批准关闭，876项CPU检查/历史Hash通过。报告`tree04_protocol_v2_20261121_02/qwen_smoke_01/smoke_results_reviewed.md`、审核页`review_with_raw.html`。当前不建议完整106行；下一仅讨论降低无据填值/状态冲突的CPU任务设计，不自动改Prompt或重启剩余调用。

11-21 03:46本批已获批启动：仅原Manifest固定8行、2行×4次＋4行×2次、最多6调用；原Qwen4B无LoRA、单空闲A100、原16K/20K及1024/2048输出、活动900秒不改。tmux tree_protocol_v2_20261121_01，执行保护在截断/疑似跨行污染等停止；结束CPU输出两臂逐行对照和人工审核页后退出。原Schema/Prompt/Manifest不改；全仓876项CPU检查通过。当前是启动状态，不作完成/语义通过；完整106行及其他后续批次仍未授权。

11-21最新CPU关口：`07/tree04_semantic_protocol_v2/`完成字段枚举配对、短引用与明确缺失状态；结果`tree04_protocol_v2_20261121_02/protocol_repair_audit.md`。旧44条全有主题引用问题、41同时有字段错放，确定性拼写规范化不新增接收；不是44条已确认医学错误。869项CPU检查和56份历史文件Hash通过。下一仅准备同8行的2/4行对照6次生成，原Qwen无LoRA、单严格空闲A100、16K/20K、输出1024/2048，总8192，预计5—10分钟/硬限15分钟；**未批准、未启动**。此方案替代“重启14次”建议，不改旧批次，不自动全106行或检索/QA。

11-21本批已停止：已批准的14次原Qwen主题/条件任务在03:15:08达到20分钟硬上限，第12次中断，后2次未开始；11次返回中4次输出4096截断。84行已有诊断＝8接口/来源通过、44字段/引用未接收、32批次截断，另22行未完成。CPU回放`qwen_smoke_01/cpu_replay_01`保留8条Silver及106行状态，原文件不改；两卡归零、批准关闭，不自动续跑。确认Schema全局枚举未表达字段对应关系，另外存在拼写/unknown/主题来源引用问题；先CPU修协议和缩批方案，再另批有限GPU。不扩展为BGE编码、检索/QA、全库或训练。

11-21当前插入验收关口：`07/tree04_semantic_audit_v1/`已完成25组/5检索Trace只读重放，映射错位0，T1与T0行为等价；T2恢复106条推荐行（53种正文）＋4图注，56/56原块保留、104处rowspan列继承，来源检查通过。T3仅为有限字面规则的25组候选、10块多关联，不是新版Qwen结果或检索改善。完整结果`tree04_semantic_audit_v1_20261121_01`含根因/决策报告、CSV、行级来源和review_v2；844项CPU检查通过，旧数据不改。下一先批准并运行已准备的14次原Qwen主题/条件小测，以及人工审核16条诊断查询的目标证据；Gold0时Recall/医学准确率均NA，不直接扩库或接完整QA。后续BGE编码/检索对照另定具体预算、另批；不能把规则分组或人工修正当纯模型收益。

11-20当前：用户已明确Embedding继续BGE-M3，并选择`bge-reranker-v2-m3`长输入适配版。分组和意图暂按原Qwen3-4B无LoRA准备，本批模型/范围随GPU审批一并确认。新增`07/pilot.py`和`pilot.toml`：先以原3个章节组的4/26/26块建56块小库，固定shuffle_1前5题（保留选项、不读标签），仅建树/编码/单轮检索/SetR输入格式检查；不是3篇全文，也不运行SetR/下游QA。原章节树、G1/G2/G3及算法实验不改。

脚本先CPU准备原文/节点/Prompt/查询/Hash；分组Prompt复用GROUP_SCHEMA，意图独立boolean Schema，不把Judge判不充分当意图。拟真实调用为分组3次＋意图5次，BGE另建增强索引，真实重排后Top20，扩展上限56（本小库总量），不以BGE排名或SetR替代重排。若分组不合法，保存错误，不静默退回原树宣称通过；不自动重试。`gpu_approval.json`绑定Manifest，初始false；新模型仅保存官方6文件清单/校验信息，约2.29GB，下载和GPU执行仍待本批明确确认。`pilot.py assets`默认只列计划；显式下载不加载模型。

CPU预检当前包：`07/small_library_20261120_02`（artifacts/runs同主题下；01为此前CPU草稿，原样保留）。56块逐字段对应原语料，5题Query保持原始选项，3分组输入835/13,728/14,273 token，5意图输入371—448 token；Prompt/源码/输入Hash回读通过。22项树图相关、全仓808项CPU检查通过，实际新GPU生成0次、模型下载0次、合作方API0次，批准仍false。只读资源检查两张A100当时均0MiB/0%，运行前仍需两次30秒严格空闲确认，不把此刻空卡当作资源预留。

后续授权更新：用户已批准本批固定重排器下载与上述56块/5题小库GPU试跑，范围绑定02 Manifest；不扩大到完整QA或全文小库。用户同时明确：**S2G LoRA只用于Judge，Tree分组/标题/意图、Extractor和Reasoner全部使用未加载该LoRA的原模型**。下载和GPU状态以本批日志为准，前段为批准前CPU记录。

11-20 15:27北京时间已挂tmux：`tree_small_library_20261120_02`，socket/log/PID均在`artifacts/tmux/tree_small_library_20261120_02*`，父PID1715106。启动检查时为`downloading_reranker`、GPU尚未加载；6文件下载校验→280个Query/Chunk对CPU测长→严格空卡两次检查→原范围GPU小库。Manifest/输入/源码Hash复查通过，源码快照不含local凭据；任一阶段失败停止并关闭批准，不自动重启。结果仍在`07/small_library_20261120_02`，不把后台启动或下载完成当作建树/检索验收通过。

11-20修复重跑：02在15:52停止，官方6文件已下载/校验，280对最长912 token；3次分组中前2次合法，第3次将非相邻块归到一起，重复4、漏7/8/9/11/12并改序。不是OOM、长度或下载故障；没有编码/重排/下游QA结果。按用户“修复重跑／继续任务”，新`small_library_20261120_03`仅强化原顺序连续分区提示和错误明细，不补造编号、不放宽校验；原56块/5题与全部模型、预算不变。24项相关、全仓810项CPU检查及旧3条输出重放通过；旧12文件Hash不变。分组输入1036/14095/14640 token，意图仍371—448；03独立配置/源码快照/批准/日志在结果目录与`artifacts/tmux/tree_small_library_20261120_03/`，不重新下载，仍只做至多8次生成的技术检索试跑。运行状态以03日志为准；失败不自动再试。

03于21:36:09北京时间在tmux启动，父PID1731172，session=`tree_small_library_20261120_03`，socket在`artifacts/tmux/`同名前缀下。启动确认状态为校验模型身份与严格空卡检查，尚未加载GPU；后续不持续轮询，按用户指令验收。下一仅验收本次3组分组、56块增强索引和5题Top20来源映射，不自动接SetR/QA或追加全库。

03最终于21:37:26停止：前两组通过，第3组虽没有漏编号，却在4个标题下重复登记26块，共100次位置引用，仍违反连续且唯一归组。3次均自然停止，输入29,771/输出541 token、生成18.19秒、allocated峰值10.65GiB；非OOM/长度故障。没有执行意图、BGE编码、重排或SetR，不能报告检索通过。两卡显存/利用率均0、批准已false，旧02文件Hash不变；不自动再试。下一建议先审核“Qwen只给分界点和标题、CPU按边界展开原编号”的接口方案，尚未实施，也没有新的GPU批准。

后续用户“可以”同意边界接口，04已做CPU准备：`boundaries_v1`只输出标题和每组结束块位置，CPU验证整数/递增/末端完整后展开原位置，再复用原GROUP_SCHEMA及tree.grouped。模型不再抄所有编号；不自动补末端、不猜缺失边界、不放宽原文映射。旧positions_v1保留历史回放；04的56块/5题/原节点与03 Hash相同，分组Prompt1000/13897/14442 token，生成预算不变。30项树图、全仓816项CPU检查通过；GPU批准false，无新模型调用。下一先申请此协议的同范围真实Smoke，未授权自动运行。

授权更新：用户明确继续服务器原Qwen4B并“批准本批04小库试跑”。22:09:36挂tmux `tree_small_library_20261120_04`，父PID1734175，日志`artifacts/tmux/tree_small_library_20261120_04/run.log`；启动确认处于权重身份/严格空卡检查。沿用原56块/5题、3分组＋5意图≤8次、单空闲A100及全部原预算，编码56＋5、重排≤280对；不加硬约束解码或自动纠错，不运行SetR/QA/API/训练。结果在04独立目录，旧03全部文件Hash保护；错误停止、完成关闭批准，按用户后续指令验收，不自动追加。

04于22:11:02正常结束，GPU0实际8次原Qwen生成；3组均通过，56块完整唯一归属25个生成组。独立BGE索引56×1024回读通过，5题各返回20条；2题扩展到26/33块，3题不扩展，共119重排对。CPU重放边界/树/遍历、100条候选ID/原文/来源/分数/顺序与SetR输入消息、原文件Hash全部通过；没有SetR/QA调用或成绩。输入31,338/输出565 token、生成18.51秒、活动阶段32.44秒（启动至结束约86秒，含校验/30秒空卡确认）；Qwen allocated10.60GiB/reserved12.22GiB、检索allocated2.14GiB。两卡归零、批准false。新接口仅在这3组解决了结构完整性错误；标题/边界的医学合理性和检索效果仍待检查。下一先CPU核查分组内容，再推进完整文献及Tree专用端口，不自动新增GPU。

内容检查更新：`content_audit.py`对25组逐组原文比较，独立结果`content_audit_20261120_01`；2346来源片段逐字回溯、41条审查引文及04全部文件/原文Hash通过，33项相关CPU测试通过。CONSORT4组标题贴合简单图注；检测指南16组中14组具体条件与实际块不符/无就地依据、1宽泛、1过窄；癌症COVID指南5组中3组将门诊/住院/吸氧条件混在特定人群标题下，2组未见明显错配。19组需处理/复查仅为assistant来源对照，不是医学Gold准确率。另确认同一BioC文件内3张表各重复两次（同table ID/file/XML），56块只有30种正文，26对重复中21对标题不同；5题Top20分别只有10/15/12/11/13种正文。未删数据、改索引或重跑模型。建议下一先确认CPU按真实表格来源及重复登记整理建树输入，再做“定边界→仅看组内内容起标题”的分步小测，以区分边界错和标题绑定错；方案待用户确认，不直接扩全库或自动去重/重新切块。

最新分组取舍：用户明确允许同一原Chunk涉及多个主题并进入多个聚类。原04连续唯一分区仅保留为历史，不追改；新语义组需要各关联对应原文依据，例如37088423位置6的Row8/Row9分别支持“>7天”和“儿童<12”，不能推成两条件同时成立。现有单父节点TreeIndex尚不支持多归属，需另设计关联表示及扩展预算，不直接关闭重复检查。原Chunk正文/ID/来源版本保留，最终候选仍按ID去重且≤20；未授权新GPU/API。先用标题错配、多主题块、不同临床条件混组3类真实样例设计对照，再决定实现。

论文核对：[§3.1.1和附录图10](https://aclanthology.org/2025.findings-acl.20.pdf)让LLM按段落及相邻主题划分、生成层级标题/编号，要求保持顺序和全部原文，程序据编号建索引；实验使用Qwen-max。固定已有Chunk、章内单层分组、只返边界并由CPU展开是本项目适配，不能称原论文的原样输出协议；接口合法也不能证明医学分组质量。后续允许主题重叠也是新的适配取舍，不预先声称严格复现或检索收益。

| 小节 | 要补的工作 | 通过标准 |
|---|---|---|
| 2.1.15.5.1 | 建树总控：任务分批、逐篇状态、Prompt/原始输出/解析保存、完成后回读 | 原文身份与覆盖可验证；新语义组允许多归属，具体协议待设计；跨文献/版本不合并，不静默退回平面树 |
| 2.1.15.5.2 | 先用3个预览章节组真实生成分组/标题；共4/26/26块 | 按显式协议验证覆盖、合法引用及顺序；多主题各有原文依据，标题不补造条件；旧04唯一连续协议保留回放 |
| 2.1.15.5.3 | 再覆盖3篇完整文献：16/51/119块，分批或多层组织 | 不只处理预览组；整篇覆盖、跨批连接、父子关系和稳定ID都通过 |
| 2.1.15.5.4 | 记录生成Token、耗时、显存、失败与人工查看结果 | 有实测成本再估557篇；不因JSON合法就认定分组质量合格 |

三篇为`pubmed:21686296 / pubmed:37088423 / pubmed:33068941`，只按语料规模选，不按QA答案挑。最多795块的长文先做CPU分批/覆盖压力检查；真实长输入需另批。章节组和三篇全文是不同数据范围，各批批准明确后执行，不自动扩张。

现有`grouped()`只处理同一父节点下的原始叶子分组；全篇任务组织、跨批连接与多层合并还要补。若需要跨原章节重新分组，属于额外结构策略，先交用户决定。

##### 2.1.15.6 小库检索：标题编码、意图判断、树扩展与重排

**11-20最新取舍：优先保留SetR，前级重排降为待验证的可选项，不把双阶段重排预设为最终方案。** 已批准02小库的配置/Prompt/Manifest保持原样，仅检查包含前级重排的技术路径，不等于证明其必要。后续设计固定SetR，比较是否需要前级重排；暂不采用“删除SetR”的路线。若去掉前级，扩展池大于20块时如何进入SetR仍需单独确定，不能偷偷截断、改回原BGE排名或自动扩大SetR接口。

当前02小库技术路径：`完整Query → BGE种子召回 → 意图0/1 → 沿树扩展 → 去重/前级重排 → Top20原始Chunk`。其中沿树扩展按父子关系补原Chunk，本身不打相关性分数；前级重排仅给当前候选打分/排序/筛选，不负责发现新块。BGE当前为独立编码后L2向量点积，前级为query-passage联合输入的相关性分数，两者不是同一次Embedding相似度运算。

| 小节 | 要补的工作 | 通过标准 |
|---|---|---|
| 2.1.15.6.1 | 生成独立index_text，按固定BGE身份编码，保存向量/树/语料共同Manifest | 原正文/embedding_text不改；不重复堆已有标题；增强后超编码长度要显式处理，不截掉正文 |
| 2.1.15.6.2 | 真实意图模型：本轮完整Query（包括当前Gap）→0/1 | 保存Prompt/原始输出和解析；不拿Judge的“不充分”冒充“需要扩展” |
| 2.1.15.6.3 | 接真实重排器与明确扩展预算 | 叶子只回直接父组，再取叶子后代；按Chunk ID去重；原始扩展池完整记录，溢出不静默截断 |
| 2.1.15.6.4 | 小库单轮检索Smoke，检查ID/正文/来源/排序/分数 | 最终至多20块；组标题/生成描述不作证据；种子分数与重排分数分开，不相加 |

只用3篇的小库主要验证通路和成本，不能评价正式检索准确率。扩展可能只补同一篇文献，无法保证找到另一篇冲突来源；不要为了获得预期答案加新版优先或冲突权重。

##### 2.1.15.7 接真实Pipeline：补Tree专用端口与小库完整问答

这一步不能省。目前`run_classification.real_ports()`只接受`bge/partner`；`ModelPorts.__init__()`直接读取`retriever.encoder.spec.simulation`，而现有TreeRetriever没有该属性。因此**方法签名一致，不代表现在可直接换配置运行**。

| 工作 | 怎么验收 |
|---|---|
| 独立Tree真实端口 | 检查种子编码器、意图/重排及生成后端身份；不假造encoder属性绕过检查，不改原G2/核心循环 |
| 独立Benchmark配置/入口 | 方法在07目录；TempoMed专用配置/入口在`experiments/03_benchmark/tempomed/`，复用共用评分/来源工具，原入口和历史配置保留 |
| 每题状态与Trace | 每题重置临时状态；按question_id/round保存Query、种子、意图、扩展路径、重排及最终候选；不能只存last_trace而覆盖以前轮次 |
| 小库少量完整QA | 建议5题、每卡batch1、最多4轮；检索→SetR→Extractor→Judge→回答跑通，Gap能进入下一轮Tree查询 |
| 故障处理 | 普通逐题格式/长度错误保留后继续；OOM、设备、原文/索引身份变化、I/O等关键错误停止，不自动重试 |

小库答错不用于判断正式效果。此节通过后达到**小范围完整链路可替换**，还没有准备好721题全量。

##### 2.1.15.8 建557篇全库：覆盖检查、断点与成本

小样本方案确认后，单批申请全库建树与编码；先建一次索引，后续问题复用，不为每个Query重新建树。

| 工作 | 完成条件 |
|---|---|
| 557篇/35,906块分批建树 | 每篇状态明确，未完成/坏输出单列；禁止丢块或用生成摘要替换正文 |
| 全库增强向量索引 | 索引身份绑定原文、树版本、标题策略、Embedding权重/精度；CPU回读和来源恢复通过 |
| 长文/长标题/大组检查 | 记录最坏输入和扩展规模，确定内存/显存预算；不因某篇超过上限而偷偷删掉 |
| 重启与成本 | 已完成产物只有Hash一致时复用；关键故障停止，修复续跑需重新确认；分别统计建库一次性成本与每题检索成本 |

这一步完成后，全量语料才真正可检索。不得仅凭已有557个原章节根节点就认为全库TreeRAG已经完成。

##### 2.1.15.9 全库少量多轮Smoke与压力检查

建议固定5—10题，使用完整35,906块库；题目预先确定，不按答对与否挑选。先batch1，不重复铺开1/2/4/8批量测速队列。

| 检查重点 | 要得到什么 |
|---|---|
| 多轮闭环 | 证据不足时，最新完整Gap＋原题进入下一轮Tree，直到充分或4轮；原下游输入方式不变 |
| 来源与预算 | 原文/ID/排名/引用可追踪；Top20、扩展池、单文献占位及意图1触发率有记录 |
| 压力与成本 | 最长Query/Gap、大扩展组、增强文本接近上限、下游最长证据输入；记录峰值显存、每题耗时和无效原因 |
| 对照 | 与预先确定、同下游配置的BGE/合作方结果比较；没有人工证据Gold的指标仍NA，不用PMID命中率冒充关键句Recall |

通过后达到**工程上可替换合作方Retriever并准备正式全量**：本地完成检索，不依赖合作方VPN/API；但性能是否相当要看下一节。

##### 2.1.15.10 TempoMed721题正式评测与公平对照

用户根据Smoke选择单/双卡及预算，单独批准后运行721题shuffle_1；其他模块和Query构造固定，原题/标签/语料与冻结记录一致。

下表是前级重排路径的早期矩阵草案，保留作参考，不自动全跑。最新原则为SetR固定保留；需先确认“有/无前级重排”的候选池和预算对照，再定正式矩阵，不能用旧矩阵预设前级必须存在。

| 组（待确认执行） | 设置 | 用来区分什么 |
|---|---|---|
| T0 | BGE，Top20，无新增重排 | 同配置工程参照；旧冻结成绩单独保留 |
| T1 | BGE＋同一重排器 | 重排器本身的影响 |
| T2 | 标题辅助Embedding＋同一重排器，不沿树扩展 | 标题信息的影响 |
| T3 | 标题辅助Embedding＋意图/树扩展＋同一重排器 | 在T2基础上看树扩展 |
| P | 合作方Retriever＋同一套下游 | 回答“替换合作方后整套效果怎样”；协议不同只作有条件比较 |

先跑通T3不代表已完成全部消融。T1—T3要统一并说明重排候选上限；树比平面召回处理更多候选时，另记录成本/考虑等候选量对照，不宣称计算预算相同。若只有旧混合修复版P结果，只能列历史参照，不能把分差全归Retriever。

结果至少汇报ACC、正确/错误/无效/弃答、平均轮次、延迟、Token、显存和建库成本；新增块被SetR保留情况及来源覆盖单列。实验MD保留历轮结果、较上轮/公开参照差值及比较限制。

##### 2.1.15.11 TempoMed验收后：确认扩展另两套Benchmark或转图的顺序

建议TempoMed链路及配置稳定后，再为MedEvidence/HealthContradict准备各自树和独立索引；不能把TempoMed章节恢复规则直接当另两套数据也有相同层级。保持284/81题全库盲检索和标签隔离，分别小样本→全库→Smoke→获批全量。**先扩另两套还是先转2.1.16图RAG，由用户在TempoMed验收后决定**，不现在锁死或自动衔接。论文重新切块版及算法模块继续后置。

##### 2.1.15.12 本阶段唯一执行队列

| 顺序 | 工作 | 是否需用户操作 |
|---|---|---|
| 当前 .4 | 选择分组/意图模型、Embedding、重排器；CPU测长与配置草案 | 用户确认设计分支；CPU机械准备可直接做 |
| .5—.6 | 小样本真实建树＋小库索引/检索 | 每批GPU前批准范围/模型/卡数/预算；不自动扩到全库 |
| .7 | Tree专用端口＋小库完整QA | CPU接口可先做；真实问答需GPU批准 |
| .8 | 557篇全库建树与编码 | 看实测成本后批准 |
| .9 | 全库5—10题多轮/压力Smoke | 具体批次批准；结束后选正式运行配置 |
| .10 | 721题正式评测与对照 | 全量前明确批准，不自行排全量 |
| .11 | TempoMed验收后，选择先扩另两Benchmark或转图RAG | 顺序再确认；每套按相同步骤确认，不一口气启动全部 |

计划集中本节，不新增进度报告；本轮只规划，未选择待定模型、下载权重、加载模型、启动GPU或请求API。

#### 2.1.16 图RAG：同Benchmark语料适配（用户11-20已确认范围）

| 顺序 | 当前状态/下一步 |
|---|---|
| 1 来源目录 | 已为TempoMed35,906块、Health12,905块、Med2,709块准备独立目录；不读题目/答案，不加外部资料 |
| 2 图单元接口 | `source_ledger.py`检查Unit ID、Chunk、真实Quote/Span，复用06来源Adapter恢复原文；无映射、假引用、超预算直接报错 |
| 3 检索输出 | 独立`GraphRetriever`端口：图单元→原Chunk→显式重排→Top20；生成描述不是原文证据，分数不混加 |
| 4 待确认 | 建图LLM/Embedding、独立Neo4j的部署方式与写入范围、每批生成预算；不自行新建数据库或调用官方API |
| 5 后续 | 接固定源码的建图步骤并保存构建时来源；先少量真实建库/检索，再接同配置SetR，最后全量对照 |

树/图均是Retriever替换。初期继续固定原SetR、Extractor、Judge和Reasoner；算法机制的调整等工程对照准备好后再讨论。

### 2.2 P1：S2G Qwen Judge独立接入与消融准备

**2026-11-16最新交接：最终epoch3 LoRA及原始/LoRA各300条greedy开发评测已完成。** 本项目已只读检查同一底座三个分片、LoRA两个文件/504张量、600条预测及greedy参数指纹；主F1 0.6155→0.9153，仅sufficient辅助F1 0.8342→0.9153。前者包含类别命名对齐收益；无医疗监督，不证明医疗pipeline收益。旧采样结果不作为当前结论，不重复训练、教师API或开发集推理。

当前工作为2.2.4；11-09准备过程保留在下表。合作方接口消融及32题补跑已验收，按最新授权启动四板块Judge对照队列；两个全量仍需各自选择配置并批准。资产、输入方案与队列集中在[09_s2g_judge说明](../experiments/02_research/09_s2g_judge/README.md)，不改冻结Baseline。

#### 2.2.1 工作区职责边界

| 工作区 | 负责 | 与主项目的连接方式 |
|---|---|---|
| /data/wyt/medical_conflict_rag/ | Benchmark、检索后端、SetR、Extractor/Judge/Reasoner调用、证据状态、Trace和评分 | 保留三套冻结Baseline；候选Judge以独立配置接入，不覆盖原Prompt-only版本 |
| [/data/wyt/S2G-finetune/](/data/wyt/S2G-finetune/README.md) | 官方通用监督、已完成训练和开发评测；未来医疗监督另议 | 最终epoch3独立LoRA只读引用，不复制/合并底座；本项目不改该工作区或重复已完成批次 |
| 未来交付回主项目 | Judge adapter及其底座revision、训练/验证数据来源、Prompt/Schema、环境、参数与指标 | 主项目通过本机路径引用；先独立CPU/小样本验收，再单批申请GPU，不自动复制/合并/替换权重 |

2026-11-09按用户授权建立独立工作区，含configs、scripts、tests、third_party、data、envs、runs；官方文件只读，派生版本保留完整来源和处理指纹。工作区AGENTS沿用逐批GPU/训练批准、输入只读、无自动提交/上传规则；未安装环境或开始训练。只准备Judge，Extractor/Reasoner及SetR保持原状。

#### 2.2.2 S2G官方资源与Qwen接口准备

官方源码固定为nianaaa/S2G-RAG的a891e5652a8521e4ddbea1fa76771ff6819819e7，现有third_party/S2G-RAG-checkout只读引用，不称为最新版本或完整复现。当前主项目接口见[src/model_ports](../src/medical_conflict_rag/model_ports.py)、[解析器](../src/medical_conflict_rag/adapters.py)；官方[训练脚本](../third_party/S2G-RAG-checkout/training/train_s2g_judge_lora.py)和[README](../third_party/S2G-RAG-checkout/README.md)已可本地阅读。

| 顺序 | 已检查内容 | 当前结果与剩余工作 |
|---|---|---|
| 2.2.2.1 官方资产与许可 | 固定版本8个文本文件及HotpotQA train/validation约3.8MB，大小、Git blob、SHA检查通过 | 工作区third_party及data/raw保留来源；固定树未见根LICENSE，训练/再分发用途仍需确认；不下载Llama adapter |
| 2.2.2.2 底座与LoRA | Qwen36层均有官方7类LoRA目标；原生模板、pad/eos已检查 | 结构匹配不等于训练通过；只读复用已有Qwen。现有推理环境缺Datasets/TRL，不向其安装，后续新建训练环境 |
| 2.2.2.3 输入与Prompt | prepare.py支持official_text及pipeline_evidence_json两种CPU预览，后者对齐ORIGINAL QUESTION/CONTEXT/来源字段及主项目Judge Prompt | 原证据和顺序不变、未知来源时间保持空；坐标仅指发布context内部。两种格式标签相同，尚未选择正式训练格式 |
| 2.2.2.4 标签和输出 | train3000条：充分1000/不充分2000；validation300条：100/200；全部输出通过主项目严格解析 | 不强制转换字符串布尔、不猜标签或未知Gap类别；保留target/slot/description，10项CPU检查通过，不是模型判断正确率 |
| 2.2.2.5 训练目标与长度 | Qwen模板含监督输出：官方文字最长1093，全部≤2048；证据JSON最长5932，365/3300超过2048、10条超过4096 | 两种均无截断。首次通用方案建议先以官方格式为起点，最终格式/长度、loss/mask及独立验证方案另审；短监督不代表32K/48K或医疗场景已覆盖 |
| 2.2.2.6 数据划分与污染 | 保留发布train/validation：2263/227个原问题组，跨split Question ID重叠0；三套正式Benchmark规范化题面精确重合0 | 不执行原脚本的随机行重分；精确重合0不代表近重复/来源已全面排除，正式测试标签与题面不进入监督 |
| 2.2.2.7 独立验收设计 | 已派生data/prepared/hotpotqa_qwen_v1，原标签、问题组、逐句来源与指纹保留 | 下一确定通用输入/用途和验证指标，准备独立环境与训练入口；训练后再测JSON合法率、充分性混淆矩阵、过早判充分、Gap质量和成本，不能据正式错题选模型 |

当前严格输出：sufficient必须为JSON布尔；为true时gap_items必须为空；每项含category、target、slot、description，category限bridge_entity/attribute/relation/evidence_span/other。接口接得上不代表训练目标、证据分布或医学语义已对齐。

#### 2.2.3 医疗监督的后续顺序

用户最新明确：**暂不处理医疗数据，先验证官方通用监督。** 当前不等待医疗标签，也不设置通用/医疗混合比例。医疗阶段以后另议：历史SetR选择标签不是充分性标签，选中某段不能推出“足以作答”；缺失的充分性/Gap不能自动猜填。新教师API、人工标注、数据划分和训练都要另审。

训练/验证材料与三个正式Benchmark隔离，检查Question ID、题面近重复和文献/来源组重叠；来源重叠先登记并隔离，交用户决定，不自动放行。历史错题分析可用于说明系统失败，不能直接变成训练监督或验证集。

#### 2.2.4 当前：Judge回接的CPU方案与可审查代码

| 步骤 | 状态 / 下一步 |
|---|---|
| 2.2.4.1 资产及调用链 | 同底座、最终epoch3、已完成greedy产物核对通过。原调用仍是证据JSON＋来源→parse_verdict→充分停止／完整Gap补检索 |
| 2.2.4.2 输入与路由 | 新s2g_judge.py支持原JSON逐字保留，或官方QUESTION/CONTEXT外层＋无损原句/来源；独立Judge模型，Extractor/Reasoner不装LoRA；输出不修复。训练2048、实际最长1069，长证据未验证 |
| 2.2.4.3 四板块顺序已确定，合作方Smoke运行中 | workflow.py/toml控制顺序，复用smoke.py；本次13组获批，BGE12组在合作方Full完成后自动衔接。每个Smoke后退出释放GPU，等待用户选择全量配置；两个Full无批准 |
| 2.2.4.4 后续候选：两种Retriever的Judge消融 | BGE＋最终epoch3 LoRA Judge、合作方＋同一LoRA Judge；其他组件固定。输入格式或预算若改变，须设同格式同预算的原Qwen对照；不直接拿修复后混合分数归因于Judge |

12个历史长度状态CPU检查显示文字格式基本不缩短输入：中位Tempo1957／Health5552／Med1333 token，最长约5.7万。2K是训练设置，不是推理硬上限；不截断、不只缩短LoRA组、不用正式题和答案选checkpoint。医疗题无逐轮充分性Gold，不能把“判充分但答错”全部归为Judge错误。原JSON与文字格式是独立变量；base/LoRA必须同输入、同预算，长输入单独验收。

##### 2.2.4.3.1 已完成：两种Retriever的Smoke队列与真实输入检查

独立目录`artifacts/runs/02_research/09_s2g_judge/smoke_20261116_01/`保存126条必要请求（每套32固定＋8长＋2接口状态）、688项文件指纹及源码快照；不读取评分标签、不重建索引、不联网或加载模型。原BGE索引与合作方三套语料的ID/正文/来源一致。完整QA沿用原冻结预算，扩大预算仅用于压力组；只换独立Judge，不把修复提示或1.05惩罚带进主对照。新增10项CPU检查、全472项通过，包含两检索入口三答案格式两轮循环、Gap/来源、LoRA独立路由、batch显式生成参数、超限/OOM不重试及严格归零等卡。详见09 README第6节。

##### 2.2.4.3.2 当前：四板块自动衔接，两个全量各自停下选配置

| 顺序 | 板块 | 当前授权与停点 |
|---|---|---|
| 1 | 合作方检索＋微调Judge Smoke | 已批准并于22:54挂tmux；13组，60次QA、最多240次retrieve/1122条生成尝试。先接口，再三套single/dual/long/batch，GPU0/1严格归零两次确认 |
| 2 | 合作方检索＋微调Judge Full | **Smoke后停**；用户根据实测选择单/双卡，另行批准。全量721＋81＋284题，每卡QA仍batch1；当前不生成或批准全量配置 |
| 3 | BGE＋同一Judge Smoke | 板块2正常完成后自动执行，无需重复批准；12组、60次QA、1104条生成尝试、0合作方请求，不重复接口组 |
| 4 | BGE＋同一Judge Full | **第二个Smoke后再次停**；用户独立选择配置并批准，不沿用合作方Full批准 |

队列根`artifacts/runs/02_research/09_s2g_judge/workflow_20261116_01/`；两个Smoke独立配置/运行目录，旧CPU准备保持不变。477项CPU检查通过，包含全量关口不越过、合作方Full完成后自动进入BGE Smoke、关键错误不重试。tmux session=s2g_judge_workflow_01，socket/log在`artifacts/tmux/s2g_judge_workflow_20261116_01/`。父PID1525180，已产生真实接口输出。普通逐题格式/超长异常保留继续；OOM/连接/身份/写盘等关键错误停止，不自动降档重试或跳过板块。Smoke报加载/QA/总时间、API数、轮数和显存，再粗估各套全量时间；模块batch测速不等于完整QA支持batch>1。

**23:18更新**：原队列已因VPN断线停止，接口组及单卡6题完整保留，healthz现已恢复。监测session=`s2g_judge_error_monitor`，同tmux目录`monitor.log`每30秒检查，不启动实验。续跑CPU准备在`workflow_20261116_02`：跳过原接口组和已完成6题，本组剩4题＋其余Smoke共54次QA；最多216次retrieve/1026条生成尝试，原参数不变。GPU/API/recovery_decision均false，等待本批批准；488项CPU检查通过。恢复后的单卡组注明中断，不当作连续测速；后续完整双卡和固定输入组照常单列。

##### 2.2.4.3.3 当前：剩余Smoke已批准并恢复，监测结束条件已加入

23:26已启动新队列，root=`workflow_20261116_02`，tmux socket/log在`artifacts/tmux/s2g_judge_workflow_20261116_02/`，session=`s2g_judge_workflow_02`、父PID1528081。监测session=`s2g_judge_error_monitor`、PID1528085，每30秒检查；记录发现时间与原状态可提供的结束时间，均用北京时间；Smoke结束进入全量确认处或关键错误停止后自动退出。旧监测已退出。490项CPU检查通过；仅恢复已确认剩余范围，严格归零两次再加载，不自动重试或开始全量。

##### 2.2.4.3.6 当前：VPN恢复并复查实际检索后，继续原剩余Smoke

02批23:29再次断线，未新增完整题；监测自动退出。11-17重连VPN后healthz及原失败Query单次CPU检索均成功，用户明确“继续任务队列”。00:58已挂`workflow_20261117_01`，root在09_s2g_judge结果目录，tmux socket/run.log/monitor.log在`artifacts/tmux/s2g_judge_workflow_20261117_01/`；父PID1530904、监测PID1530908。接口及6题沿用01原结果，02与复查记录也保留身份；剩余范围/参数不变，严格两次归零后执行。30秒监测仍随Smoke完成或关键错误停止而退出。全量仍停下选择配置，不自动进入BGE Smoke或新增实验。

##### 2.2.4.3.10 当前：合作方三套全量已批准双卡、每卡QA batch1

11-17用户明确等batch结束后直接跑三套全量，并选定双卡×每卡batch1。独立`auto_full.py/auto_full.toml`等待原Smoke、父进程及监测正常结束，再串行TempoMed721（361/360）→Health81（41/40）→Med284（142/142），共1086题；原4轮/Top20、权重、提示词和主QA预算保持不变。Smoke失败不启动Full；Full关键错误停止，不自动重启。到Med结束停止，本夜不继续BGE。

新root=`artifacts/runs/02_research/09_s2g_judge/auto_partner_full_20261117_01/`，实际全量在`full/`；tmux日志=`artifacts/tmux/s2g_judge_auto_partner_full_20261117_01/run.log`。已通过499项CPU检查，包含前置失败拦截、监测退出、固定双卡/QA1、全量预算/题数与顺序；当前Smoke保护文件不修改。粗估三套全量分别8.3/1.1/4.4小时，合计约14小时，另计等卡及剩余batch。

### 2.3 P2：Claim Builder与Conflict/Coverage研究准备

#### 2.3.1 分层评估基础：2026-11-18完成

独立入口[Evidence Audit v1](../experiments/03_benchmark/evidence_audit_v1/README.md)，不改Pipeline。正式使用`freeze_20261118_02`：完整记录Hash连接原预测与真实Trace，固定Query/Gaps/候选/选择/原句/累计证据/最终答案；逻辑快照保留原模型、Prompt、预算、补跑规则及来源Hash，未大量复制原数据。缺历史Git SHA记null；评估代码小份归档。Source Proxy、Silver、Gold分开，医学标注未完成前不编造句级Recall。40项新增与550项全仓CPU检查通过，全文见[报告](../reports/evidence_metrics_audit_v1.md)。

#### 2.3.2 已完成配对诊断；人工证据标注仍待进行

每Benchmark24题：8个三组均正确、8个证据使用错题、4个上游断点、4个无效/弃答。先不看模型答案/Explanation，从完整固定语料确认PICO/时间/条件、精确Quote、等价/替代充分组合及医学关系；优先确认各类型和无明显冲突对照是否覆盖。标注在新版本填写，原模板与快照不改；未找齐关键证据保持complete=false。完成独立人工标注后，再设计Claim Builder/Conflict Analyzer旁路检查，不自动微调或执行新推理。

#### 2.3.3 72题Silver与Evidence State V1：2026-11-18完成

独立入口[11_medical_evidence_state](../experiments/02_research/11_medical_evidence_state/README.md)。先完成原72题候选汇总，再用原Qwen单卡预标注，最后只用当时历史证据做双模式CPU回放。原始问题身份不变，额外两个CPU展示案例单列。822条Claim候选、994处精确引用、71条待复核关系，72份复核卡及优先队列已生成。310条逐轮State与版本化输入通过来源/时间/跨题检查；602项CPU测试通过。历史Baseline、原标注模板及冻结包未改。

两次GPU尝试合计73.7分钟后停止；没有训练、检索API或新QA评测。自动语义全部Silver，完整性全部未知；模型字段不满足本句字面依据则显式置未知，不用答案补造。MedEvidence固定视图254/329篇与摘要相同；来源存在不代表临床证据齐全。详见文首三份报告。

#### 2.3.4 下一步：人工复核与最小接入讨论

按review_queue先看少量比较条件不匹配、相反证据遗漏和G2/G3路径不同的案例。确认部分Claim与临床可比关系后，再决定先改Extractor/Claim保留、Judge停止还是查询约束，固定其他组件做单因素对照。完整证据未知的题保持complete=false；这些正式测试题及答案不可转训练。尚未批准新GPU/API、训练或在线消融。

以下为此前方法准备背景，不是自动并行的实验任务。

11-12导师反馈后，优先转向三个医疗问题：临床比较条件错位、关键条件/不同研究结论丢失、充分性与不确定性混淆。四组算法候选为G1条件检查、G2覆盖驱动集合选择、G3临床缺口停止控制、G4版本适用性；已检查Evidence Inference、BeliefRAG等实际代码，BioConflict完整官方代码尚未确认。简短依据与组合对照集中在[调研第0节](Medical_Conflict_RAG_C_D_相关工作调研与阅读优先级_2026-11-11.md)，先固定模型研究算法，再单独评估医疗适配；只调研，不自动实现或训练。

| 模块 | 候选最小设计 | 暂时不做什么 |
|---|---|---|
| C：Evidence Claim Builder | 将证据整理成人群、干预、比较对象、结局、方向/强度、时间/版本/条件/限制；每项回指Sentence ID、Document ID、原文位置；未知保持空 | 不改写原文，不把结构化或上下文压缩本身视为创新效果，不立即替换Extractor |
| D：Conflict/Coverage Analysis | 区分真实矛盾、指南演化、结果不一致与因人群/对照/时间不同导致的表面冲突；分别记录冲突与必要条件覆盖 | 不把冲突存在等同证据不足；不把“没有发现冲突”当“已经充分”，不自动裁决新旧孰真 |

先做公开方法调研及既有Trace分析，逐阶段定位：原语料→BGE候选→SetR选中→Extractor证据→Judge输入→Reasoner输入。已命中文档仍可能缺关键句，不能把所有未答对题归为推理问题；既有131题/22题分析保留在TempoMed优化记录，两套新Benchmark错因仍见各自r1。

提出一个最小、固定输入的可验证对照，再交用户审核。候选输出可用于SetR/Extractor保留关键条件与相反证据、Judge充分性/停止、下一轮Gap/检索、最终回答一致性检查，但首次只选一个接入点；不一次实现四处门控。优先候选A还需验证结构变化下的信息保留与任务质量，不能只测集合稳定或恒选全部。没有可信证据标注就不伪造冲突Recall或临床正确率。

##### 2.3.4.1 2026-11-19：可用人工审核包与CPU对照入口

独立[12_multispan_review_pilot](../experiments/02_research/12_multispan_review_pilot/README.md)不改G2和上一包。先从原队列每套4题，并将三个开发案例独立呈现；HTML与JSONL模板分离，自动Silver不升级Gold。检查/合并工具保留不同审核者意见与差异，人工裁决前不导出Gold，未审核项不能自动升级。多Span共同需要与旧supports等价替代分开，未确认医学证据/支持逻辑前不计算Gold Recall/Relation F1。

##### 2.3.4.2 2026-11-19：qid3固定输入单卡Smoke已完成

qid3固定输入Smoke已结束：GPU0、原Qwen无LoRA、11次生成共247.46秒，峰值allocated8.32GiB，结束后显存归零；无API/训练。X1仍只选原句9；X0/X1 Builder和四个X2窗口都未整体通过严格接收，X2空Claim，不能计提取成功或有效J2证据对照。CPU逐条检查窗口1有1条可单独通过，但未回填给Judge。J0_control充分→J1不充分，仅证实Prompt改变决策，医学依据和Gap仍待人工确认。J2为空证据且继承旧来源元数据，明确标不适用。原72包和G2不改；本批GPU开关已关闭，不追加调用或X3。

##### 2.3.4.3 2026-11-19：预选源码检查与逐Claim修复已完成

候选12句真实源码与32781条原分数已复算，72题原顺序全部复现；独立补充828条原12外候选，未判Gold。历史11次输出逐Claim接收后，X2由0恢复1条可溯源Silver（SRT客观量表，不能代替题目患者自报结果）；其余格式/ID/JSON/字段依据错误保留，不自动修复。J2空集合返回no_valid_evidence，有Claim时从当前原文重建标题/日期/来源。686项CPU测试、独立页面导出导入与旧包Hash通过；新GPU/API/训练0，医学指标NA。新代码和结果独立放13目录，不改11/12及G2。共享原始Schema生成Prompt并验证，逐条接收可溯源Claim；剩余语义与可比性仍需人工。

##### 2.3.4.4 qid3 Claim V2：4次真实生成与CPU复算完成

用户批准修复后同4窗口重启，独立03复用13接口和原输入。GPU0两次严格空闲检查后生成4次，7条候选Schema通过、5条出处通过、0条字段支持通过，接收0；2条首次拒收于来源清单不一致、5条于字段依据。原4窗口只含13/26句，第9/25句不在输入，第22句在原输出但字段未过；不宣称关键证据完整保留或医疗准确率提高。GPU阶段207.39秒、allocated峰值8.23GiB，已释放，开关false；无Selector/Judge/API/训练。697项CPU检查、真实4次复算和165项旧包Hash通过。01零调用错误和02 CPU包保留，见[完整对照](../reports/claim_v2_smoke_results.md)。

##### 2.3.4.5 Claim V3：完整输入与Evidence-first两次生成完成

原13 Schema/Validator不变，15目录生成字段说明和无关虚构Few-shot（Schema/出处检查通过）；两篇各13句完整输入，原Span/Quote/块内位置不改。用户明确批准2次，GPU0原Qwen无LoRA/单卡batch1/BF16/SDPA/greedy、16K/20K/4K已完成。第一篇JSON坏，候选NA；第二篇1条Schema通过、来源失败，且把clinician结果写成participant。接收0，不能作为Conflict Analyzer输入。第9句已提供并被原始文字提及但Quote改写，22/25未引用。总137.97秒、输入11073/输出3147token、allocated8.74GiB，均自然结束，不是预算或OOM。712项CPU检查、真实重放及183旧文件Hash通过，批准关闭，不重试。详见[原文例子与成本](../reports/claim_v3_smoke_results.md)。

##### 2.3.4.6 Claim V4：解耦定位、条件关联与CPU组装

用户批准“ A两次＋条件满足时B至多两次”，16目录GPU0实际完成A2/B2。A每篇13句，4条短Schema/ID通过，初看S19是方法定义而排除；S9/S10/S22共3项进入B，分类不改、非人工Gold。B原始2条JSON可解析，但缺dosage/guideline_version等必填项，0组装/接收；字面扫描15字段7匹配/8不匹配，不能用CPU补字段来伪装有效。A找到医生结果但B未处理，SRT遗漏；临床语义/Recall/F1仍NA。CPU原文26/26及原Span/偏移不改，13共享Schema/Validator不改，没有约束解码。735项CPU检查、真实4次逐条重放与204旧文件Hash通过；输入6001/输出733token，生成21.19秒、活动118.79秒，allocated8.00GiB，显存归零/批准false。无Judge/API/训练/72题扩展，正式G2和历史不改。

##### 2.3.4.7 Claim V4.1：Result Ledger与两级Evidence Gate

17目录固定qid3原26句/V4 A全部4结果，Gate 1校验身份并登记；B只关联字段，Gate 2区分漏字段/无可靠引用/语义不确定，CPU复用13共享Schema。用户批准本批两次B，GPU0原Qwen无LoRA、batch1/BF16/SDPA/greedy、16K/20K/4K；4Result均返回，0Claim。模型只处理Outcome/方向，40字段未处理、2字段重复登记、2个literal links不合格；S10以医生结果不符合患者题目而不继续关联。当前直接阻断是输出完整性/职责履行，跨句医学条件能力尚无法评价；A方法误识别/SRT遗漏未修正。3635输入/842输出、生成23.61秒、allocated7.94GiB；reserved缺日志NA。生成后汇总与CPU草稿冲突，失败记录保留，未GPU重试，仅CPU在03/cpu_finalization_01恢复最终四份JSONL；未来CPU草稿独立目录。774项检查和247旧文件Hash通过，批准关闭，GPU归零。无Judge/API/训练，原G2/V4及人工数据不改。

##### 2.3.4.8 G2 Extractor流转与错因检查完成（CPU）

按用户最新任务暂停V4.1开发，重建302题/840轮，从16,800候选、3,600选中Chunk到45,204输入句及Judge/回答实际输入。旧22条来源预警复现；另37道有效错题存在部分已选关联来源未摘录。源文件42份Hash匹配，未发现累计视图丢失，人工Gold0，真正医学漏检率NA；28题待人工复查。786项CPU测试与原V4.1只读复查通过。独立代码/逐题输出在18目录，详见[结果](../reports/extractor_failure_attribution_audit.md)，不修改G2、V4.1或旧人工模板。

##### 2.3.4.9 暂挂：人工确认必要结果与条件，再选同输入对照

按11-20最新指示先补树/图工程，本节暂挂。恢复后先核对28题的原句必要性、条件、等价证据和最早断点；不要把文章关联/词面否定或Silver当Gold。再根据分布选择Extractor-first轻量结构＋原文回查，或高召回结果定位＋Claim-first；不因单例成功/失败定架构，也不把246题有来源仍错叫纯推理错误。无新的模型/API/训练授权，不自动执行Conflict Analyzer。

### 2.4 后续组合的进入条件

单独完成Retriever或Judge受控对照后，再讨论Tree/Graph检索、Judge LoRA、Claim/Conflict模块的组合和消融。正式创新选择、损失/奖励设计及分歧由用户审核。SFT/RL都不是默认下一步；先根据独立验证结果决定是否需要训练及训练哪一部分。

## 3 形成可审核的科研证据

### 3.1 每次实验固定其他因素

一次只改一个主要因素。Retriever对照固定语料/Query/Top-K/下游；Judge对照固定问题/证据/Prompt及生成预算中不属于对照的部分。变换后的证据视图、循环A/B、模型大小、长度和选项排列分别登记，不把多个变化的总收益归为单个模块。

先CPU格式与固定输入检查，再单批获准的小规模实验，再考虑完整Benchmark。记录代码版本及本地差异、模型/adapter、数据与索引、Prompt、预算、停止原因、完整原始输出、token/耗时/显存或API成本。官方复现与医疗适配分别命名；判断工程通过、实验结论与候选假设，不相互替代。

### 3.2 数据、评测与报告

| 约束 | 执行要求 |
|---|---|
| 冻结结果 | TempoMed r2、Health r1、Med r1的配置/输入/Trace/快照/评分原样保留；新模块新配置、新run目录 |
| 数据隔离 | 训练/验证与正式Benchmark分开；标签/Explanation/评分文献名单不进检索或推理输入；不自动改标签、删异常题或补造Gold |
| 受控分析 | 区分召回、集合选择、句子提取、充分性、回答和工程异常；固定证据对照才能进一步判断是否纯推理问题 |
| 输出记录 | 普通异常留原输出、计入分母后继续；OOM/设备/身份或写盘等关键错误停止，不自动重启 |
| 实验MD | 本轮及所有正式旧轮、较上轮/明确公开目标的百分点差；表后白话说明错误、无效、弃答及变化原因；异协议只作数字参照，不宣布超过官方SOTA |
| 复现与保留 | 实验材料按experiments与artifacts/runs分主题；日志/PID/启动记录随run，artifacts/tmux只留在用socket；来源时间和版本未知不猜填 |

### 3.3 执行授权与最终选择

本路线是规划，**不授权GPU、训练、Full推理、大规模API调用、医疗语料/模型/训练数据上传或commit/push**。每批运行先明确目的、数据量、卡数、模型/参数、成本/时间及异常策略，由用户单独确认；主项目和新工作区均遵守。CPU整理与不加载模型的接口检查可以继续；创新机制、数据划分、监督标签与正式对照口径交用户审核。

主项目、S2G-finetune与旧SetR工程解耦；只读复用权重，不改全局Conda/CUDA、系统配置或其他工程环境。最终SetR版本、树/图后端、Judge训练方案和C/D机制均不预先选定；以受控结果决定，不因规划中出现模块名就立即实现。

## 4 资产、接口和历史调研参考

本节全部为带日期的背景、资产和接口出处；其中早期状态、默认配置及授权不能覆盖文首、第2—3节和用户最新指令。循环策略A/B不表示当前阶段。原长编号与旧研究队列在4.14折叠保留，不另行启动。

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

### 4.14 旧编号、前期队列及研究草案

<details>
<summary>展开2026-11-09 v1.0更新以前的队列与思路（仅参考）</summary>

以下保留旧规划过程，旧“下一步/已批准/进行中”均不构成当前授权；当前工作以第2节为准。


2026-11-09更新。后续只按第1→2→3节推进，每节内部按小节顺序验收。第4节仅存资产/接口/历史调研参考，不是第二条任务队列。旧字母阶段编号不再用于当前进度汇报；循环策略A/B的名称保留，与阶段编号无关。

**最新主线：三套BGE Baseline全量已完成→合作方Windows Smoke已验收→确认Full上传条件→返回Linux接SetR→后续树/图后端比较。暂停零散错题优化。** TempoMed r2为546/721、75.73%；Health r1为57/81、70.37%；Med r1为138/284、48.59%，详见[正式实验记录](benchmark实验记录/README.md)。11-09已验收用户回传Smoke：20块入库、5题100候选全部对应原文，恢复SetR输入且CPU长度检查通过；没有运行SetR/GPU或上传Full。同日557篇许可检查完成：242篇可按条款准备、238篇待集中确认用途、77篇待逐篇复核；合作方授权及正式单轮对照口径仍待确认，Full保持锁住；131/22题分析保留。

当前待办只按下表推进；后文旧细项保留此前过程，不作为并行优化队列。

| 当前顺序 | 工作 | 状态 |
|---|---|---|
| 2.1.3.2.10.3.19.8.6.3 | 冻结当前BGE链路及准备完整批次 | 已完成；第四组完整Gap＋来源说明，242项CPU检查及721名单/来源检查通过；不覆盖r1 |
| 2.1.3.2.10.3.19.8.6.4 | 双卡跑721题shuffle_1并验收 | 已完成；546/721、75.73%，23无效/9弃答保留；9小时35分，简短r2记录已写，原始结果不改 |
| 2.1.3.2.10.3.19.8.6.5 | 准备另两套Benchmark的EDA/全库预处理 | 已生成Med284题/329篇/2709块、Health81题/1840篇/12905块的盲检索输入及真实BGE索引；原候选/摘要/920配对保留，不向模型提供标签或配对名单 |
| 2.1.3.2.10.3.19.8.6.6 | 第二/第三Benchmark接口及性能Smoke | 已结束并验收：Med双卡592.04秒/1.58倍，Health926.89秒/1.51倍；103/99次调用输入输出与单卡一致，已清空批准。Med10题无长度异常，Health保留3异常。单卡均值外推全量6.9/3.0小时；双卡按整批速度保守外推4.7/2.1小时，两卡分题耗时不均、样本仅10题，非全量实测 |
| 2.1.3.2.10.3.19.8.6.6.13 | 准备两套正式全量 | 已完成；Health41/40题→Med142/142题，保持各自Smoke预算、模型/Prompt/索引；268项CPU检查及两套10题×2轮模拟通过；不复用旧预测、不删异常题 |
| 2.1.3.2.10.3.19.8.6.6.14 | 按批准范围启动Health→Med全量 | 原_01批在20:00停止，Health30＋22题保存；Med未启动；旧批准清空、原始记录不改 |
| 2.1.3.2.10.3.19.8.6.6.15 | 检查并修复中止 | 已完成：重复标点坐标修复；两库15614块位置检查及52题101轮原分句对照通过，287项CPU检查通过；模型/提示词/预算不变 |
| 2.1.3.2.10.3.19.8.6.6.16 | 保留52题续跑Health→Med | 已完成：Health续跑29题于11-08 20:48结束，Med284题于23:59结束；队列正常退出，本批批准清空，不自动重跑 |
| 2.1.3.2.10.3.19.8.6.6.17 | 汇总两套完整Baseline成绩 | 已完成：Health57正确/15错/9无效；Med138正确/140错/6无效。365题无遗漏，834轮及最终证据/引用、固定输入/索引与源码归档检查通过；各自r1已写入正式实验记录 |
| 2.1.3.2.10.3.19.8.6.6.18 | 分类解释两套未答对题并按占比排优先级 | 已完成CPU复盘；各自r1第4节记录分类规则、降序比例、逐类1—2个实例及建议。区分文档命中与关键句到达，不把所有错题认定为纯推理错误；未实施优化或新增GPU任务 |
| 2.1.3.2.10.3.19.8.6.7 | 接合作方完整检索工具并与BGE比较 | 先Windows VPN离线检索→返回Linux接SetR，不要求本阶段Linux接VPN；暂不接多轮。完整RAG与单独Embedding接口分开 |
| 2.1.3.2.10.3.19.8.6.7.1 | 独立适配目录、数据归类和CPU准备 | 已完成：partner_rag内3脚本＋说明；Smoke20块/5题、Full35906块/721题，本地格式通过。raw/derived按数据集归类，未用数据集中“暂时不用”；699文件字节未变、未删除；19项新检查/全套306项通过，当前Med41个保存指纹的文件未变 |
| 2.1.3.2.10.3.19.8.6.7.1.1 | 删除TempoMed四个raw外层旧入口 | 已在Med结束后完成：4个软链接删除，6份路径读取更新，557篇正文SHA及319项CPU检查通过；layout.json登记前后指纹，真实数据与历史结果未改 |
| 2.1.3.2.10.3.19.8.6.7.2 | 对齐合作方上传字段及实际响应 | 已读OpenAPI和40736条成功样例，按六字段准备；/retrieve实际result[][]而非旧说明results/chunks，已更新独立脚本，未真实调用 |
| 2.1.3.2.10.3.19.8.6.7.2.1 | char_ranges=[]及本地XML映射适配 | v2完成：Windows Smoke20块/5题、Full35906块/721题；linux_only完整保留35906条来源映射，CSV标记304篇许可待确认；32项相关/全套319项CPU检查、映射往返及5题假响应→SetR格式通过；Full网络操作锁住 |
| 2.1.3.2.10.3.19.8.6.7.2.2 | Windows少量入库与单轮检索检查 | 已验收真实Smoke：20条入库/0跳过，5题各20候选；100条ID/正文/分数/来源标识/顺序一致，Query含选项且与r2首轮一致；radius0下[]可用。恢复文件partner_smoke_20261109_01/setr_inputs.jsonl，SetR CPU输入5655—5901 token；未加载权重或用GPU |
| 2.1.3.2.10.3.19.8.6.7.2.3 | 确认Full上传条件与单轮对照口径 | 格式/返回映射/SetR接口具备；许可清单已更新，合作方处理授权、服务模型版本/容量待确认。Full仍锁住，后续须独立新集合；7题年份差异及表格上下文提示保留，不自动删改题。单轮与BGE保持同Query/语料/预算，不拿四轮r2当纯后端对照 |
| 2.1.3.2.10.3.19.8.6.7.2.3.1 | 逐篇检查557篇许可证 | 已完成：只读原BioC及PMC前置元数据；242篇可按条款准备、238篇集中确认用途、77篇逐篇复核。新CSV在derived/tempomed/license_audit_20261109_01；旧清单/557原文SHA不变，337项CPU检查通过，无上传/删减/GPU |
| 2.1.3.2.10.3.19.8.6.7.2.3.2 | 人工复核特殊条款与合作用途 | 待用户看manual_review.csv的77篇；238篇NC/ND/SA集中确认项目用途与处理条件。17篇NO-CC包含在77篇内，需确认其他依据或补充授权，不直接判禁止。保留完整Benchmark，不自动生成删减版或开放Full |
| 2.1.3.2.10.3.19.8.6.7.2.3.3 | 等待人工复核期间清理其余数据旧入口 | 已完成：11个冗余目录链接删除，3个共享corpus文件链接保留；35份代码/配置仅调整路径读取，历史路径仍可解析。739数据文件/1267运行文件SHA不变，339项CPU检查、三套数据读取及Med/Health两轮模拟通过；无GPU/上传/提交 |
| 2.1.3.2.10.3.19.8.6.7.2.3.4 | 合并tmux残留与实验启动日志 | 已完成：宿主检查后删除27个失效socket，保留运行中网页会话；9份日志/启动记录去重、5份独有记录归入原实验。原1267运行文件SHA不变、14旧路径可resolve、20组登记通过；以后日志/PID随run保存，tmux目录仅留临时连接入口 |
| 2.1.3.2.10.3.19.8.6.7.3 | Windows结果回传后接Linux独立评测 | Smoke5题已恢复原来源/XML位置并通过消息构造；后续Full返回后再准备独立单轮评测，任何新增GPU仍单批批准；不修改当前多轮Baseline |

本步性能Smoke：按输入文件位置均匀取10题（含首尾、不看标签）；Med建2709块索引、Health建12905块索引。沿用v2的4轮/20候选、完整Gap、来源与引用、BF16/greedy及32K提取/Judge；仅最终回答格式改为发布任务类别。逐题/逐轮/模型原始输入输出保留，预测关闭后才评分，不额外生成结果总结JSON。旧TempoMed测过batch1/2/4/8，当前引擎batch1最快且大batch会改变选择序列；本次先测完整问答，不直接宣称支持多题批循环。CPU通过不等于真实模型已跑通。

本批Health→Med队列已正常结束，日志保留在Health `v2_full_A_20261108_02/queue.log`；同目录`gpu0.log/gpu1.log`最终指向Med逐卡日志。Health首批52题原记录在_01，后29题在_02；不能只看_02逐卡文件就当作漏了52题。全部成绩已合并复算；以下旧Smoke会话及启动时间仅供历史定位。

本批tmux socket=`artifacts/tmux/classification_smoke_20261108_01.sock`，session=`classification_smoke_20261108_01`，windows=`medevidence`/`healthcontradict`；各自结果目录的`run.log`/`worker.pid`/`status.json`保存进度。启动确认后不持续轮询；正式全量分卡/时间等Smoke结束再按实测给出。

当前按用户新要求顺序推进：①Health原10题单卡长度重测，配置`experiments/03_benchmark/healthcontradict/smoke_48k.toml`，拟结果`v2_length48k_smoke_20261108_01`；提取/Judge输入49152/上下文53248、回答32768/36864，SetR16384/20480，输出4096/1024不变。原97次已记录调用均落在新输入预算内，不保证新增后续轮也不超长；普通异常继续、OOM等停止。②重测后汇总两套单卡全量估时：Med按87.75秒×284约6.9小时，Health原2.8小时估算受7异常影响，须重测后更新。③再分别做两套同10题的双卡5+5测速，每卡batch1；各自单/双卡保持相同长度、模型、题目和索引，比较实际墙钟耗时、加载开销及输出差异，不把双卡时间直接假设成一半。双卡另批批准，不直接启动正式全量。

合作方接入更新：用户已在Windows＋企业VPN验证Embedding返回1024维、RAG健康检查ready=true；**Linux服务器尚未测试，不建立隧道/公共代理**。实际地址放被Git忽略的configs/local.toml，调用开关false。新增remote_embedding.py及独立adapter.toml，默认候选仍为bge_m3；可显式选择已加载的本地BGE/Qwen或远程Adapter，当前Benchmark运行器不切换。远程模型/地址/维度/服务版本/查询与文档前缀绑定索引；未知版本保留未知，不因同为1024维复用BGE索引。281项CPU检查通过，未请求服务、上传数据、加载模型或增加GPU任务。

合作方当前按用户最新两阶段安排：先Windows＋VPN单轮检索，结果带回Linux；Linux联网与多轮属于后续阶段。独立入口`experiments/03_benchmark/tempomed/partner_rag/`，数据包`artifacts/data/exports/partner_rag/tempomed/v1/{smoke,full}`，不含正确答案/Explanation/题目关联PMID名单；复用现有上下文切块和冻结版shuffle_1可见题面（含选项），不加时间截断。请求显式关闭rerank、query_fusion、sub_question、BM25和window，debug=true，最多20候选。完整11字段和正文上传范围待补，网络执行默认关闭，不自动上传。保留完整响应，ID回查本地原文或唯一完全相同文本；不按位置猜配，匹配失败不能作为有效SetR输入。此阶段不能据单轮结果宣称完成合作方多轮RAG。

数据新位置：raw/tempomed/{github,guideline_bioc,hf,traj,source_probe}；derived/tempomed/{mcq_v1,context_v1,context_v2,preparation_v1,preparation_v2}。Med/Health同样集中在各自目录，其他候选及ConflictMedQA放raw/暂时不用和derived/暂时不用；用户最新要求为暂存，本次不删。旧路径通过当前数据相对链接或`scripts/experiments.py resolve`＋artifacts/data/layout.json定位；历史manifest和原始结果不改。

汇报格式：开头加粗“【当前小节编号】本次任务内容”，结尾加粗“【下一小节编号】下一步工作”；编号随进度更新。第1节工程基线已完成；2.1.3.2.5已准备TempoMed的721题/2163答题实例、557篇/35906块、独立评分和10题CPU循环。脚本放experiments/03_benchmark/tempomed，共用工具放03_benchmark/common，目录编号不代表论文进入第3阶段。当前按2.1.3.2.10.3中的单一队列推进；2163实例是已准备的数据，不代表全部已运行。MedEvidence备选、ConflictMedQA主任务暂停；2.2—2.4仅研究草案。TreeRAG链接、ADA指南和临床协助TODO暂缓；训练未授权，提交上传仍由用户审核。

目标：顶会论文导向的医疗RAG Agent，以医疗数据冲突判断/推理为研究入口，结合TreeRAG/MedGraphRAG与SetR-S2G思路，尽快完成搭建、测试和实验。以导师/师兄方式帮助科研初学者逐步理解输入输出、假设和证据；创新/实验思路由用户审核，机械工程工作自主完成。系统需支持来源可追踪、预算可控制、实验可复现、模块可替换。功能跑通和创新成立分别验收；**优先候选 A：结构表示不变的证据集合选择。** 具体定义、机制和有效性未定稿，不以模块拼接或统一JSON代替创新验证。

#### 历史编号2 把可运行基线变成支撑创新的研究系统

#### 历史编号2.1 准备正式任务和独立医疗资料

审计ConflictMedQA官方数据/代码/输出与评测定义；问题/标签与可检索知识库分离，按原始建议及变体分组审核划分。准备来源、日期、版本明确的多来源医疗资料，登记缺失和使用权限。历史cpgQA只作工程回归，不升格为独立泛化或多来源冲突benchmark。所需资料和权限缺失时先问用户，不编造标签或文献版本。

**原始数据已下载并核验，但正式benchmark尚未就绪。** 官方RDBH/DriftMed固定revision=5dcfe380f49c6f17f3c6ba5e25e0e958f9642f0e，5份原文件Git blob/字节/SHA校验通过，位于artifacts/data/raw/conflictmedqa/<revision>。数据卡限定Research Use Only，不自动分发。两个场景profile各4290条，correct/wrong各2145；配对offset2145的元数据均匹配，但场景内容/原建议归属仍需核查，不能只凭编号认定。纸面195建议对与发布194条（128 diabetes/66 hiv）不一致；原建议缺来源URL/日期/版本，不当作独立可溯源临床知识库。数据卡知识时点为2025-02；后续更新指南不应直接替换此时点的评测标准。

audit_conflictmedqa.py及artifacts/runs/02_research/01_conflict_benchmark/conflictmedqa_audit_20261105_01保存了全量计数、两个profile的2145配对复查表与词面建议匹配线索：v1有187/195位置槽位在22变体中至少18次匹配同一建议，v2为0/195，提示不能把v1位置分组照搬v2。词面匹配不是临床标签或自动纠错，不据此合并、重标或正式划分。独立conflict_metrics.py按论文Eq1—4实现ECDA/IKCR，8项合成边界测试通过；没有官方可执行评测源码，不能称官方代码复现。缺失/非严格布尔预测阻止出分，IKCR无active pair返回null，不能把全部拒绝当完美结果。

#### 历史编号2.1.1 独立指南与版本材料准备（已完成CPU首版）

[NIH官方档案目录](https://clinicalinfo.hiv.gov/en/guidelines/archived-guidelines/adult-and-adolescent-guidelines)确认两版HHS指南：2023-12-06/607页和2024-09-12/647页。原页面旧下载路径404，已由同一官方主机迁移目录取得PDF，URL/完整SHA/版本登记experiments/02_research/02_guideline_sources/corpus_candidates.toml。原始PDF位于artifacts/data/raw/guideline_candidates，1254页原文plain/layout两种提取及199项原生书签目录位于artifacts/data/derived/hhs_guideline_inventory_v1。原生目录不是TreeRAG算法；语料未进入正式QA，未标注临床冲突，未合并版本。另guideline_source_search_20261105_01已为来源复查建立两种提取的独立页级BGE索引，40条仅输入问题返回候选页，不读评测标签、不做回答或冲突标注。

独立artifacts/envs/documents（Python3.11.15/pypdf6.21.4，PyPI wheel哈希锁定）仅做CPU文档准备，不覆盖inference环境。run guideline_inventory_20261105_01约90秒完成。两种提取的非空白字符多重集1254页全部相同，但阅读顺序均有差异，不能凭“字符没少”认定医学文本/表格已正确；需选定提取方式并视觉审阅。guideline_version_review_20261105_01准备40对唯一同名书签的目的页供人工对照；未匹配/有歧义项保留，不把文字差异自动标成医疗冲突。

官方HF数据7次公开提交历史已保存，建议文件在首次上传commit=6d8cbedc…即与当前相同Git blob=d9242d52…，因此194条并非本工程漏下载，也没有在已公布历史中找到另一份195条建议文件。两个公开profile的命名不能证明实际生成模型；最终采用哪版、如何审核原始建议分组以及独立指南范围，仍需用户审阅。不生成猜测的第195条建议或答案。

#### 历史编号2.1.2 审阅正式任务、来源范围和分组（待用户判断）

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

#### 历史编号2.1.3 固定Benchmark适配、独立评分并申请首轮Smoke（待2.1.2审阅）

#### 历史编号2.1.3.1 比较公开版本、完成EDA和可追踪性检查（CPU已完成）

**此前版本调研记录：当时曾讨论将ConflictMedQA作为首个Benchmark，最新任务纠偏已暂停其主任务适配，见2.1.3.2及审计第13节。** 本步完成版本比较/EDA、双版本候选输入核验与离线逐题查看，未冻结正式语料/评分或使用GPU。报告第11—12节保留说明；EDA核验8580条双版本候选记录，不是推理题量或独立事实数。

- HF有两套4290场景profile和共用194对建议；更名未改Git blob，无发布tag。近30天624/累计1231为全库统计，没有逐profile下载数。核实外部实验复用至少2项：CRAFT场景（profile未知）、WK-Drift194建议衍生任务；OpenAlex11条引用不等于11篇实验使用。
- 作者HF社区2026-05-12明确支持correct建议作为RAG KB，解决原料用途疑问，未解决194/195、论文正式profile和临床版本问题。用户仍未选择默认方案。
- 本地离线viewer在experiments/01_baseline/07_acceptance_and_replay/view_pipeline_run.py；已生成pipeline_trace_viewer_20261106_04/viewer.html，原10道真实cpgQA/54调用的输入输出和来源匹配通过，无新推理或读标准答案；未保存的查询向量不能离线重算。JS语法/10题DOM逻辑及136项CPU测试通过，未做浏览器视觉验收。
- 远程网页访问已补：下载自包含HTML或VS Code转发8765；本机只读HTTP服务GET200/原文件SHA一致，状态记录viewer_access_20261106_01。用户本机浏览器仍需执行下载或端口转发，不把服务器连通性当视觉验收。两版场景均无官方独立train/dev/test划分，共用advice关系见审计11.5.1。

#### 历史编号2.1.3.2 按病例问题与多来源差异证据重新核对主Benchmark（进行中）

#### 历史编号2.1.3.2.1 明确冲突位于检索证据侧（已按用户澄清修正）

Q为患者病例或临床问题；检索语料包含同一/相似情境下不同版本或条件的方案。系统需依据患者条件、来源、发表/生效时间和替代关系选择证据，给出适用于指定时点的答案及引用；不能仅按年份选新或无依据拼接。ConflictMedQA+194条correct主要测试场景建议与正确知识对照，不能直接证明该能力，暂停主Benchmark适配。此前选公开v1保留为历史选择，原数据/EDA/候选包不动；既有Baseline与优先候选A方向不变。

#### 历史编号2.1.3.2.2 用真实样本核查任务匹配（CPU已完成）

从已审计的ASCOBench/MedKIT/HealthContradict检查真实“问题—有差异的原始证据—来源/版本/时间/条件—参考回答或裁决依据”。逐项说明是否完整：是病例/临床决策还是事实分类，差异是否真实、能否盲检索、是否有可核查答案与证据支持、哪些缺项需要人工信息。ASCOBench的版本指南、MedKIT的治疗比较更新、HealthContradict的相反文档各作候选核查，不自动把任何一个定为替代主Benchmark，也不自动生成冲突gold或修复时间。

2026-11-06新一轮已完成：docs/benchmark_audit.md第13节统一报告TempoMed、MedEvidence、TRIAGE-Bench的实际EDA、来源/版本/标签与真实样本数据流，并复核原三候选及受限线索。TempoMed721题/322配对/557原文全部取得并核对身份；MedEvidence284题/100综述/329研究；TRIAGE2000/verified400和16000已发布预测重算。最终evidence_benchmark_eda_20261106_02核验706个输入、140项CPU测试；无新推理/embedding/正式划分。建议首选审核TempoMed，未替用户定稿。

#### 历史编号2.1.3.2.3 首轮TempoMed候选预处理与质量审计（CPU已完成）

用户2026-11-06明确先做TempoMed-Bench，首轮数据集选择已确认。已补核公开使用情况与成绩：HF MCQ近30天26次下载、轨迹15次，GitHub 7 stars/1 fork；Semantic Scholar收录3条引用，OpenAlex为0。已确认ChronoEvo复用轨迹，CLEAR与Stale-Document Poisoning仅相关引用，尚未核实外部721题复测分数。原论文表1直接答题与表3Agentic结果分开；表3 GPT-5+ToolUniverse当前85.30%不当作与本工程直接可比的统一SOTA。详细依据见审计13.2.5，公共API快照tempomed_usage_20261106_01。

用户授权继续预处理、质量检查与评估计划。prepare_tempomed.py和tempomed_preparation.toml已生成artifacts/data/derived/tempomed_preparation_candidate_v2：721问题/独立标签、557来源、140353原始块全部保留；71447内容块按草案512/64 BGE token切为72533段，不静默截断。另有2662表格XML单元格视图、逐题质量/词面定位线索、自包含audit/review.html；词面线索不是BGE输出、临床支持标注或gold证据。v1为前期版本，两个版本的输入/标签/corpus字节相同。原数据不修改，不激活索引，ready_for_model_inference=false。

发现7题题干显式目标年与Year_current不一致（275、276、309、310、311、313、314）；9题关联非诊疗标题，6题双方同年，1866表格有跨行/列，14046候选少于16 token；不同来源相同文字636组未合并。出版年与指南命名年不一致不能全算错误，没有自动筛题/修标签。idx2/30四处原文文字及引用坐标已抽查，不扩大为721题全临床复核。无官方gold span也能验证引用回原文，但不能自动算可信的句级证据Recall。审计13.2.6给出质量、数据字段和待审核评估草案。

最终结果tempomed_preprocessing_20261106_02：561输入/13输出指纹与官方题目Git blob、全部72533候选回原文、721问题/标签及共享白名单通过；149项CPU测试、14主题登记通过。无模型加载、embedding、GPU、训练、commit/push或上传。优先候选A保留。

#### 历史编号2.1.3.2.4 上下文切块与首轮评测口径确认（已完成，异常保留待人工审核）

用户同意纳入语义和上下文标准后，prepare_tempomed_context.py与tempomed_context_chunking.toml已完成CPU全量重建：artifacts/data/derived/tempomed_context_candidate_v2共35906块，保留同文献同章节原段/完整句、表格原生表头/脚注及紧邻显式条件引导语，整块展示仍≤512 BGE token。逐段来源映射支持多个原文段落/XML节点，不伪造单一原文坐标。问题、标签和来源分组字节不变，原72533段及上游资料保留；新版本依赖旧资料不能单删。161项CPU测试与14主题登记检查通过；结果tempomed_context_chunking_20261106_02，前后对照audit/comparison.html和集中报告13.2.7。超长句/表格行、未能重复的全部脚注/标题、5张无文字图片表格等显式登记；规则保留上下文不等于医学语义保证或检索收益。未用GPU/加载权重/建索引。

用户随后逐项确认的首轮口径见审计13.2.8及tempomed_evaluation.toml：统一557篇/35906块检索，不提前给每题两篇PMID、不设资料截止时间；721题及原标签保留，异常以后人工审核决定是否另报子集。Smoke用一份固定打乱；正式原题＋两份A—D固定打乱、E固定，共2163次答题/721原问题，保存映射，全部规定实例ACC包含弃答/无效。保留完整中间Trace，预留医学审核接口，不新增医学judge。不训练、不强行建立训练/验证/测试划分；小样本只是工程Smoke，若后续按答题结果调整方法再审阅开发/评测隔离。GPU仍逐批另批，创新机制和对照分歧仍由用户判断。

#### 历史编号2.1.3.2.5 固定输入、MCQ评分与CPU演练（已完成）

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

#### 历史编号2.1.3.2.6 运行TempoMed真实Smoke（已停止，1/10题完成）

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

#### 历史编号2.1.3.2.7 检查失败原因并完成CPU修复（已完成）

| 内容 | 结果 |
|---|---|
| 原因 | 运行接口只读出BioC的text/infons，漏了表格解析需要的passage_id；准备阶段的完整block未触发此问题 |
| 修复 | benchmark.evidence_sources补字段；save_trace在映射错误时先留原轮记录再抛错；不跳过异常、不修医学标签 |
| CPU检查 | 167项测试；557篇35906块、348986处来源（含149784处XML）全部通过真实接口映射检查；未加载模型 |
| 新入口 | benchmark.py check-sources --prepared <版本> --output <新结果.json> |
| 记录 | artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_01_cpu_fix_01；失败原run与索引不覆盖 |

#### 历史编号2.1.3.2.8 复用索引重测同10题（已获批、已启动）

| 项目 | 本批内容 |
|---|---|
| 授权 | 用户本次“批准”；smoke.toml仅批准smoke_A_20261106_02，不含后续重跑/全量 |
| 数据 | 721题中按原文件顺序取idx0—9，使用shuffle_1；不按答案挑题；每题仍检索557篇/35906块完整库 |
| 资源/参数 | 物理GPU0/A100 80GB单卡、BF16、同权重、A/20候选/4轮、原生成预算；启动前GPU0为0MiB/0% |
| 复用 | 已完成的真实索引，经DenseIndex身份检查后使用；不重新编码语料，仍用BGE编码逐轮Query |
| 启动 | 北京时间2026-11-06 21:39:57，PID935394；run=artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_02 |
| 后台/进度 | tmux socket=artifacts/tmux/tempomed_smoke_02.sock，session=tempomed_smoke_02；status/run.log记录实际阶段，启动确认时preflight/0题 |
| 预计 | 20—40分钟，先1题再共10题；停止规则不变，不自动重试；启动不代表通过 |

#### 历史编号2.1.3.2.9 检查重测结果和下一批评测范围（已完成）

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

#### 历史编号2.1.3.2.10 检查Gap与错题，准备全量Baseline配置（检查已完成，待审核后续安排）

已有Smoke错题检查、吞吐测试和原序721题已完成；当前按下方2.1.3.2.10.3继续长度测试。721×3排列是数据准备范围，后续打乱版仍单独讨论与批准；不因已见表现自行更换方法或划分。

**2.1.3.2.10.1 错题与异常检查：已完成。** diagnose_smoke.py及smoke_A_20261106_02_diagnosis_01记录10题逐轮统计；集中说明benchmark_audit.md 13.10。idx5条件性建议已传到回答模型但选错；idx7目标版本文档已召回/选中，提取环节漏关键句。21额外轮18轮无新证据，6题11轮状态重复；未改原结果、模型、Prompt或循环，未用GPU。7道不足不自动认定全部Judge误判，具体临床充分性与因果仍待验证。

**2.1.3.2.10.2 双卡推理吞吐测试：已完成。** 用户批准每卡batch=1/2/4/8。throughput.py/toml使用已完成Smoke前8题各角色的首次真实消息；每卡每档SetR/Extractor/Judge/Reasoner各8输入，BGE查询8条，另每角色1次预热。两卡各驻留BGE/SetR/Qwen完整副本，BF16/greedy/原提示词和长度预算不变。各档工作量相同，保存显存、同步计时、原始输出、与batch1及历史单条输出的差异。175项CPU检查通过；这不是完整问答重测或新ACC。

本批北京时间2026-11-06 23:11:59—23:42:09，父PID945906；结果throughput_20261106_01，socket=artifacts/tmux/tempomed_throughput_01.sock/session=tempomed_throughput。每档双卡同量输入耗时依次327.47/487.27/448.77/458.35秒；单卡最高分配显存26.04/28.94/34.31/45.05GiB，缓存峰值26.90/30.55/37.51/50.63GiB。无OOM/截断/格式异常，两卡已释放显存。每卡batch1的32条输出与历史完全一致；batch2/4/8每卡分别5/6/5条SetR选择序列变化，两卡相同档位128/128条token一致。当前实现下batch1最快，建议各卡独立处理不同题；不能直接推出端到端提速或ACC不变。throughput.toml授权已清空，原始日志不改，无新GPU任务。

**2.1.3.2.10.3 首轮原题与长度检查：已完成，当前解释真实中间过程。** 原结果不覆盖，详细设置、成绩和公开参考统一放在[实验记录](benchmark实验记录/README.md)。信息保留、MCQ充分性、重复停止仍是待审核的方法候选，不在长度测试中加入。

| 当前顺序 | 工作 | 状态 |
|---|---|---|
| 2.1.3.2.10.3.1—2.1.3.2.10.3.9 | 原序全量、普通异常留存、逐角色长度统计和独立输入预算接口 | 已完成；原预算不变 |
| 2.1.3.2.10.3.10 | 取全部16次输入超长＋8次最长正常调用，固定24次消息；准备32K配置和CPU检查 | 已完成；192项CPU检查通过 |
| 2.1.3.2.10.3.11 | 单卡重放，检查显存、耗时、自然结束和输出ID | 已完成；24次固定调用通过，非新ACC |
| 2.1.3.2.10.3.12 | 解释结果、展开真实中间数据，检查少量完整调用与来源位置 | 已完成；8题CPU查看页已准备 |
| 2.1.3.2.10.3.13 | CPU检查完整结果中的来源路径、重复与错题；先详细解释idx=5 | 已完成来源路径检查；不把文章级来源出现当作正确证据已到达 |
| 2.1.3.2.10.3.14 | 区分固定证据对照与缺口定向检索，检查辅助文献在查询、SetR和提取接口中的保留问题 | 已完成说明；方法变更未定稿 |
| 2.1.3.2.10.3.15 | 用户优先要求idx5“原三句／新版两句”固定证据对照；两次Reasoner调用 | 已获批并完成；均回答C，原三句token与历史一致，199项CPU检查通过 |
| 2.1.3.2.10.3.16 | 用户确定先完善Gap→下一查询；新增完整描述传递及逐轮来源记录，CPU检查 | 已完成；旧模式默认保留，新模式full_gap_v1显式选择；不改SetR/提取器/Judge提示词、权重或停止规则 |
| 2.1.3.2.10.3.17 | 展开idx5真实轮间输入，准备同题小样本的旧／新查询对照 | 已准备；207项CPU检查通过，名单为原文件前10原题，组间仅query_mode不同；没有用卡 |
| 2.1.3.2.10.3.18 | 用户已批准两组各10题，运行旧／完整Gap查询对照 | 已停止；旧组10题完成，完整Gap组资源检查停止、未加载模型；不自动重启 |
| 2.1.3.2.10.3.19 | 补跑完整Gap组；完成后比较首轮、候选、新增证据、重复、答案与耗时 | 已完成；两组均7/10、26轮，首轮完全一致；完整Gap新增证据ID2→9，完整重复轮9→7，尚不等同医学有效性提升 |
| 2.1.3.2.10.3.19.1 | 用户已选“先只给SetR补完整Gap”；独立准备输入草案并用历史候选做CPU检查 | 已完成；212项检查通过，idx5/7第二轮的20候选内容/顺序保持不变；未接入正在运行的程序 |
| 2.1.3.2.10.3.19.2 | 固定完整Gap检索，再给SetR补完整Gap；第三组同10题 | 已完成；6正确/3错/1超长，220项CPU检查通过；仅改SetR接口，没有提取器Gap改动 |
| 2.1.3.2.10.3.19.3 | 三组完成后检查逐题答案、候选/证据、重复、首轮一致性和成本 | 已完成；三组10题首轮均一致，第三组26次SetR实际消息/16次相邻轮Gap逐项对上；原始结果不改 |
| 2.1.3.2.10.3.19.4 | 使用既有提取器/Judge 32K预算，单独重跑第三组同10题 | 已完成；GPU1、原模型/Gap策略/输出预算不变；7正确/3错误/0异常，原16K结果保留 |
| 2.1.3.2.10.3.19.5 | 检查idx9恢复、其余9题一致性及新增长度/显存异常 | 已完成；idx9正确A，其余9题81调用逐字/token一致；94调用无异常，峰值已分配27.45GiB，无新用卡 |
| 2.1.3.2.10.3.19.6 | 固定第三组32K设置，给提取器补同题上轮完整Gap | 已完成；10题7正确/3错误/0异常，无OOM；原始记录和授权快照保留 |
| 2.1.3.2.10.3.19.7 | 比较第四组与第三组32K的关键句、逐轮证据、答案和成本 | 已完成；26轮实际SetR/提取消息与Gap逐项对应，三错题证据不变；idx1轮数4→2，全部选项不变 |
| 2.1.3.2.10.3.19.8 | 暂缓721题；针对六类问题逐项准备优化和小样本对照 | 用户已明确先优化；优先查第四组选句，再比较Gap内容/版本条件应用；具体方法先讨论，新GPU逐批批准 |
| 2.1.3.2.10.3.19.8.1 | 来源字段的固定输入草案与CPU检查 | 已完成；235项检查通过，9组消息均未超长；不读标签/配对，不改正式Baseline |
| 2.1.3.2.10.3.19.8.2 | 原样/加来源的18次Qwen固定调用 | 已完成；23:03:58—23:05:50，共18/18正常，无OOM，未训练或重跑QA |
| 2.1.3.2.10.3.19.8.3 | 对照选句、Gap内容、充分性和引用/选项，再定下一项改进 | 已完成；选句3/3不变、选项C/B/B不变，Judge仍均不足但反馈变化；9原样控制完全一致 |
| 2.1.3.2.10.3.19.8.4 | idx7混合/分来源提取方案 | 按用户最新要求暂缓，先依据全量错题分布决定优先级；尚未新增该方案脚本或GPU批次 |
| 2.1.3.2.10.3.19.8.5 | r1全部721题的来源路径与错误占比 | CPU统计完成；166错答按1/12/22/131分层，另33无效/3弃答；只用构题来源作事后文章级线索，不补造gold关键句 |
| 2.1.3.2.10.3.19.8.6 | 131题分层/接口检查，集中保存优化过程及所有未答对案例分类 | 已完成CPU检查和优化MD：131题49充分/82四轮，72含两构题来源/59无配对prior；202题六类题号无遗漏、无重复；临床原因仍未知 |
| 2.1.3.2.10.3.19.8.6.1 | 131题批量统计、四分层20题文本检查和断点定位 | CPU完成；131原始字母均与预测一致，28未引用current、64完整重复；20题初分12规则使用/5特定条件句未留下/3待查上下文，非医学标签或总体比例；另读48/53/70；结果集中优化记录2.4—2.7 |
| 2.1.3.2.10.3.19.8.6.2 | 确认固定证据的回答对照，区分条件使用与模型能力 | 11-08用户调整优先级，暂停本项零散优化；方案保留，转冻结版评测和其他Benchmark准备，当前顺序见文首 |

idx=5候选思路：检索能解释已有证据适用条件的辅助文献，并记录它解释哪条证据。当前build_query在target/slot均非空时不使用description；SetR与Extractor只看原问题，不接Gap。固定S2G源码会向句子提取器传缺口提示；当前差异是早期确认的适配范围，不能归结为原方法不支持。辅助资料的疾病、干预、时间和适用条件须对应；未知阈值保持未知，不用其他场景的数值补造原指南定义。“只给新版E1/E2”对照仅检查最终回答受附加旧版上下文的影响，不检验下一轮Query质量。以上均为待讨论方案，不代表新机制已实现或创新成立；优先候选A保留。

用户批准的`evidence_contrast_20261107_01`于北京时间15:03:10—15:03:45完成，单张GPU0，仅加载原Qwen/BF16/greedy/batch1/原16384输入、20480上下文与1024输出预算。原三句输出C并引用E1/E2/E3；只删E3后仍输出C，仅引用E1。两次自然结束、格式/引用有效，峰值已分配8.01GiB；问题、提示词、文档顺序记录、其余证据和预算不变。删除E3未纠正本题，不证明数值定义一定缺失或唯一成因；不产生新全量ACC。原输入/输出和批准在该run，当前配置授权清空。

全量CPU统计：721题中347题进入多轮；235题至少一次完整状态重复，400个重复轮；931个追加记录轮次中674轮无新增可见证据，包含14个异常题轮次。重复也出现于154道正确题，不能直接等同答错。用户提出“直接文档靠前、辅助文档靠后”作为待研究方案；[SetR原论文3.2](https://aclanthology.org/2025.acl-long.861.pdf)明确最终集合不强制排序，当前输出顺序不是已校准的重要性等级。先讨论按本轮缺口选择互补资料，再独立比较展示顺序，不把新增排序要求当成原SetR已有保证。

Gap传递：`LoopConfig.query_mode`默认legacy_keywords保持旧查询；full_gap_v1保留原问题并逐项追加target/slot/完整description，不生成新事实或数字、不增加模型调用。Trace新增query_gap_items/query_mode，区分“本轮查询用的上轮Gap”和“本轮Judge输出的Gap”；SetR/Extractor仍只接原问题。`diagnose_smoke.py --check-gap-transport`只读输入与历史Trace，不读标签、不检索或写新报告。已逐字复现721题1652轮旧查询；931次衔接涉及3226条Gap描述，均完整传入新查询，BGE分词检查最长1068/8192 token、0条超长；201项CPU检查通过。仅证明文本传递，尚无召回或ACC改善证据。新模式不能混入旧benchmark_baseline配置；32K长度配置与其他方法改动需分别标明，后续每项先小样本、再冻结全量，不按测试标签构造查询。

小样本对照准备：`experiments/03_benchmark/tempomed/gap_query.toml`＋共用`run_smoke.py`，目的为gap_query_comparison。原文件idx0—9，每题两组各一次；GPU0单张A100、两组顺序运行、BF16/greedy/batch1、A策略/20候选/4轮、原16K输入/20K上下文/SetR输出4096与其余1024；复用35906块索引，不同时引入32K或Gap到SetR/提取器，预计40—70分钟。原始结果按legacy_keywords/full_gap_v1两个目录保存，根目录只存一份源码归档；两组预测冻结后父进程统一计分，普通异常保留分母，关键错误停止不自动重启。不新增供阅读的result/metrics JSON报告。额外检查首轮同一查询下的候选和生成是否一致，再解释后续差异；记录稳定ID新增数与重复轮次，不把重复提取算新证据。CPU名单/参数/授权门控、真实worker的假后端检查、父进程计分隔离和关键失败停止共207项通过。planned_run为artifacts/runs/03_benchmark/tempomed/gap_query_20261107_01，批准仍为false，尚未创建真实运行或加载模型。

本批启动与停止：按UTC记录换算为北京时间2026-11-07 15:32:30启动（此前写16:32是换算错误），父PID984270，旧组worker PID984274；tmux socket=artifacts/tmux/tempomed_gap_query_01.sock，session=tempomed_gap_query。旧组15:50:56完成，耗时1104.48秒；10题7正确、3错误（idx5/6/7），26轮、88次生成调用，无格式异常。完整Gap组15:50:58在preflight因“指定GPU已有占用”停止，gpu_used=false、0/10，未加载模型，整批停止且进程均已退出。检查时两卡均0MiB/0%、无计算进程；旧检查未保存失败时显存/利用率数值，不能确定是组间退出的瞬时状态还是当时真实占用，无OOM记录。运行期间21份源码/config指纹均未变化。旧组原始预测/Trace和原授权快照保留；当前配置授权已清空，不修改原run、不自动重启。两组未完成，根日志没有组间评分；旧组7/10是停止后单独读取已冻结预测计分，不是完整Gap的效果。

续跑02：用户明确“现在是空的可以接着跑”后，于北京时间2026-11-07 16:06:31启动，父PID987519、完整Gap worker PID987525；socket=artifacts/tmux/tempomed_gap_query_02.sock，session=tempomed_gap_query_02。启动前GPU0为0MiB/0%；216项CPU检查通过。共用运行器新增只读复用完整旧组，逐项检查题目/状态/模型路径、数据/索引和原源码快照，允许变更仅限运行器及本批配置；旧预测包含异常也不筛除。两组均冻结后再统一评分，原组文件不搬动、不修改。资源报错补充实际显存/利用率；正常组间交接最多等10秒空闲读数，发现计算进程立即停止，不自动重试模型任务。该续跑仅完整Gap→BGE，不给SetR或提取器补Gap，保持原16K输入/20K上下文/SetR4096及其余1024输出；预计20—35分钟。新日志为gap_query_20261107_02/full_gap_v1/run.log，根run.log在完成后打印两组评分/重复统计；当前只确认启动，未宣告效果。

第三组运行：用户明确“可以先把第三组用GPU1跑”后，gap_setr_20261107_01于北京时间2026-11-07 16:26:22启动，PID989293；socket=artifacts/tmux/tempomed_gap_setr_01.sock，session=tempomed_gap_setr_01。入口run_gap_selection.py/config gap_selection.toml位于experiments/03_benchmark/tempomed；通用输入适配器仍在02_research/07_gap_selection。第三组复用run_smoke的原加载/问答/计分实现，只在本进程装配GapAwarePorts；首轮/空Gap消息逐字保持原样，从第二轮给SetR附同题上轮完整Gap，实际消息覆盖Trace中旧模板的预填消息，并与model_calls相对应。提取器/Judge/回答不接新字段；A策略/20候选/4轮、原模型/16K输入/20K上下文/SetR4096及其他1024输出保持不变，物理GPU1映射进程内cuda:0。220项CPU检查及17主题登记通过，未改第二组21份冻结源码/config；没有新训练或临床标签。前两组已于16:25:29完成，ACC均7/10，完整Gap增加原始证据ID且减少重复，不预设第三组结果。第三组结束前，共享源码、参考的gap_query.toml及新gap_selection.toml保持原字节；结束后再清空两份精确单批授权。原始记录不改。第三组主日志为artifacts/runs/03_benchmark/tempomed/gap_setr_20261107_01/run.log，逐轮/预测在其full_gap_v1目录。

三组结果检查（CPU）：第三组于16:45:01全部结束，10题分母保留，6正确/3错误/1无有效答案；已有9道有效选项均与前两组相同，idx5/6/7仍错。idx9第二轮SetR选择11块/163句，提取输入18381 token超过本轮沿用的16384，调用在生成前报OutputFormatError；未截断、修答案或重试，属于普通题异常，其他题均保留。组1/2/3各26个记录轮次，新增证据ID2/9/10、完整重复轮9/7/2，耗时约18分24/18分54/18分37秒（worker含加载）；第三组含异常提前停止，少重复不能当作更准确或更省时。新增证据以稳定ID计，可能包含重叠块同句，未作为医学有效性标签。idx5第三组后续每轮选4块（前两组3块），最终仍原3句/答案C。已核对三组每题首轮消息、候选和输出完全一致；第三组26次实际SetR消息与Trace一致，16个追加轮的完整Gap来自同题相邻上轮，输出位置到原文候选映射仍受20预算约束。清空授权前，第二组21份/第三组23份源码/config指纹无变化；之后仅清空当前两份配置的授权字段和更新计划，原run字节不改，原授权/代码在source_snapshot。两卡均0MiB/0%，PID989293已退出；没有启动第四组、新全量或训练。后续复用参考配置时以原manifest/源码快照为准，不能把授权清空当作科学参数变化。

第三组32K重跑：用户要求“用之前压力测试的32K试试重跑”后，gap_setr_32k_20261107_01于北京时间2026-11-07 16:54:26启动，PID991143；socket=artifacts/tmux/tempomed_gap_setr_32k_01.sock，session=tempomed_gap_setr_32k_01。仍为原文件idx0—9全部10题，GPU1/A100/BF16/batch1/A策略/4轮/20候选、原BGE/三轮SetR/Qwen和Gap策略。唯一预算变化为extractor/judge输入32768、上下文36864，与已完成24调用压力测试一致；SetR/Reasoner仍16384输入/20480上下文，SetR输出4096，其余输出1024。提取器仍不接Gap，不混入第四组改动。配置gap_selection_32k.toml单独登记，入口复用run_gap_selection.py；原16K三组及其原始记录不改。参考兼容检查验证原归档字节，仅允许当前运行器的预算/身份检查更新和原配置清空四项授权字段，其他核心接口/提示词仍核对原SHA；预算不能改输出或扩展到其他角色。原16K第三组8份manifest/原始调用/预测/状态记录的指纹随新批保存，并在结束时再次检查。222项CPU检查和17主题登记通过，未加载CPU模型；启动前GPU1为0MiB/0%，预计20—40分钟。本批只确认启动，未宣告异常恢复或ACC改善。日志在artifacts/runs/03_benchmark/tempomed/gap_setr_32k_20261107_01/run.log；结束后先与16K第三组对照，再决定后续实验。

32K重跑结果检查（CPU）：北京时间2026-11-07 17:14:45结束，worker耗时1217.46秒/20分17秒；10题7正确/3错误/0无效/0弃答。idx9原18381 token提取消息（prompt SHA一致）在32K内成功，输出原句编号[33]；第二/三轮仍仅1条可见证据，第四轮累计18条，最终回答正确A，停止原因仍max_turns/Judge未判充分。其他9题的81次调用逐项比较role/messages/prompt SHA/input_tokens/output_token_ids/raw全部一致，原idx5/6/7仍分别C/B/B。全批28轮、94次生成（SetR/提取/Judge各28、回答10），均自然EOS，无格式/输入超长或OOM；记录的最大已分配显存27.4547GiB，实际最长输入SetR8847/提取18381/Judge4529/回答5815，不能当作已测试所有32K长度。新增证据ID27、完整重复轮2，其中idx9补齐两轮，不与原16K异常提前停止的26轮成本直接判优劣。当前预算提高只消除了本批输入上限阻断，没有证明Gap能纠正医学错误；不启动训练。清空授权前23份新批源码/config和8份16K参考记录指纹均保持不变；之后只清空gap_selection_32k.toml本批授权并更新计划，原run字节不改。两卡0MiB/0%，PID991143已退出；尚未运行提取器接Gap第四组。

第四组启动（2026-11-07）：用户明确“可以，准备好脚本就跑”，仅本批同10原题/GPU1。配置为experiments/03_benchmark/tempomed/gap_extraction_32k.toml，入口复用run_gap_selection.py；新增ExtractorGapPorts继承原SetR适配器，其他核心代码与第三组32K参考快照逐份匹配。首轮/空Gap提取输入逐字保持旧版；第二轮起额外传同题上轮完整Gap和最小选句说明，不把需求当已知事实，不改原句、编号或固定选句数量。实际提取消息写入Trace，与sentence_map逐项对应；长度/输出格式异常保留消息，不重试、不替换句子。提取器/Judge输入32768、上下文36864；SetR/Reasoner仍输入16384、上下文20480；SetR输出4096，其他输出1024。模型、语料、索引、候选20、A策略、4轮、BF16/greedy/batch1均固定；与第三组32K比较只增加提取器Gap。226项CPU检查及17主题登记通过；参考组8份原始文件指纹保存并在结束后再查。北京时间22:15:46已启动，PID1003827；tmux socket=artifacts/tmux/tempomed_gap_extractor_32k_01.sock，session=tempomed_gap_extractor_32k_01；结果/日志在artifacts/runs/03_benchmark/tempomed/gap_extractor_32k_20261107_01。启动前两卡0MiB/0%，预计20—40分钟；当前仅确认启动，不预报ACC，不自动启动新全量或训练。

第四组结果检查（CPU）：北京时间2026-11-07 22:35:24根任务结束，worker耗时1175.85秒/19分36秒；10题7正确/3错误/0无效/0弃答，全部选项与第三组32K相同。idx5/6/7的最终证据文本、引用及C/B/B输出均不变；idx1由4轮变2轮，仍A，证据8→4且引用有变化；idx8/9仍A，最终证据5→3/18→6，不能据数量减少认定更好。总28→26轮，SetR/提取/Judge各26＋回答10，共88次均自然结束；最大输入8847/18790/4100/4832 token，峰值已分配27.54GiB，无OOM或格式异常。10题首轮三角色的消息/prompt SHA/input tokens/output tokens/raw均与第三组32K一致；26轮实际SetR/提取消息与Trace、原句编号一致，16次相邻轮完整Gap可回溯同题原始Judge。清空授权前23份源码/config与8份参考记录指纹未变，计分/检查不改4份原始JSONL。之后仅清空gap_extraction_32k.toml授权字段；两卡0MiB/0%，PID1003827已退出，没有新GPU任务。用户明确不急721全量，先继续优化六类问题；不为睡眠窗口自动排队全量。后续CPU来源检查发现557篇均有BioC附带年份，225篇标题含年份候选；当前提取器无独立标题/年份字段，Judge/Reasoner的source.date/version为空。标题年份候选不是确认的指南版本，发表年也不自动当作生效年；先准备输入对照，不直接改正式Baseline或补造版本关系。

来源信息CPU准备（2026-11-07）：source_context.py/toml已放experiments/03_benchmark/tempomed，登记到现有主题；没有生成额外阅读报告。取第四组已冻结的idx5/6/7，提取器固定第二轮、Judge固定末轮、Reasoner固定最终输入，各自原样/加SOURCE_METADATA，共18次调用；不传播新输出、不重检索或重排，三角色分开定位。SOURCE_METADATA仅取对应输入中出现的文档/候选，包含指纹匹配BioC原文的标题/年份、标题年份字面值和原章节，confirmed_guideline_version/effective_date/version_relationship保持null；不把标题年份或发表年份自动升级为已确认版本。7份实际原文逐一检查，与来源表/保存调用等共15份只读文件绑定；消息SHA=2719868ce77fa9812218fbb945d66e59d51dbd6016f72c4df25f16a86134b590。原问题、句子/证据文本、编号/引用、Gap、逐轮文档顺序和system均不变；历史模板及token数复现通过。加来源后最大输入提取9197/Judge4917/回答5968，均在原角色预算内。9项新检查覆盖版本未知/来源身份/标签字段隔离、退出资料不进入当前视图、跨来源同文不合并、普通异常继续/设备与写盘错误停止和单批用卡门控；全235项及17主题登记通过，未加载权重或访问GPU。cfg批准false，待明确批准18调用/GPU0/约3—8分钟；不含721全量、训练或自动重试。

来源说明批次启动（2026-11-07）：用户在听取直白说明后明确“ok可以启动”，仅本批source_context_20261107_01；启动前两卡0MiB/0%，再次复现18条固定请求SHA与CPU准备一致。23:03:58进入运行，PID1007678，tmux socket=artifacts/tmux/tempomed_source_context_01.sock/session=tempomed_source_context_01；日志在artifacts/runs/03_benchmark/tempomed/source_context_20261107_01/run.log。GPU0单张A100，仅加载原Qwen3-4B-Instruct-2507；BF16/SDPA/greedy/batch1，提取/Judge输入32768/上下文36864、回答16384/20480，各输出1024，预计3—8分钟；普通格式错误记录后继续，关键错误停止不重试。idx5/6/7各取第二轮提取、末轮Judge、最终回答，原样/加来源各一次，不继续QA循环，不输出新ACC；原样控制记录历史token漂移，实际消息与原始输出保存。用户同时指出目前只是给模型增加信息：本批保持已批诊断范围，不扩展字段；来源若有效应成为所有受控对照的共同输入，不宣称为核心创新。后续应在相同资料/来源/模型/预算下检验证据集合选择机制；具体创新和新实验由用户审核，不自动训练或排队721题。

来源说明结果检查（2026-11-07，CPU）：source_context_20261107_01于23:05:50结束，111.19秒；18次均自然结束/格式有效，9次原样重放的messages/config/raw/prompt SHA/input tokens/output token IDs与历史逐项一致。9组仅新增SOURCE_METADATA，原问题、句子/证据/Gap、引用映射与system不变；15份源码/config、15份原始输入指纹保持不变。idx5/6/7提取编号分别仍[4,5,43]/[5]/[13,14,15,23]，最终选项仍C/B/B；idx6回答引用由5条变13条，idx7由4条变3条，不据引用数认定更好。三题Judge仍不充分，但反馈均改变；idx7开始明确指出现有证据来自2019出版物、问题要求2023版，idx5描述恢复beyond 6–9 months。后者只表明反馈使用了来源信息，不证明医学判断改善。固定职责独立调用，没有把新Gap传下一轮，不能当完整QA或新ACC。生成共78.24秒，峰值已分配9.50GiB/缓存10.71GiB，无OOM；两卡0MiB/0%。检查后仅清空source_context.toml四项授权字段，原始运行不改；不自动重测或启动721题。下一步先讨论不加医学资料的选句/条件对照，避免持续堆输入字段。

用户在运行间隙明确选择下一项只给SetR补完整Gap。独立CPU草案放`experiments/02_research/07_gap_selection/preview_inputs.py`，不修改本批冻结的21份源码/配置，已逐份确认指纹未变。新输入保留原问题与至多20段候选，将同题上一轮Gap完整附在问题部分；标明需求不是已证实事实、不预设一定存在数值定义，不补外部文献、不新增直接／辅助排序或固定选中数量。只接相邻轮、核对Judge原始输出与Trace一致，额外标签字段与跨题目标会被拒绝；空Gap返回原消息。idx5/7第二轮的原SetR消息均逐字复现；仅用只读SetR分词文件检查新输入，分别6948→8019、5928→6871 token，均小于16384，未加载权重或调用GPU。212项CPU检查及17个实验主题登记通过；没有生成新选择或临床判断。此时SetR补Gap仍未接入运行中两组，现有GPU对照始终只改变BGE查询。后续实际接入、用卡对照另行安排。

本批`artifacts/runs/03_benchmark/tempomed/length_stress_20261107_01`已于14:07:59结束；只调整Extractor/Judge输入预算，其他预算保持原值。原始数据、原序全量预测和模型不变；完整结果集中在实验记录。查看页为`original_A_20261107_02_viewer_01/viewer.html`，下载到本机打开；没有新模型调用，也不等于医学支持度检查通过。

#### 历史编号2.2 定义创新假设、方法与预先验收指标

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

#### 历史编号2.2.1 不变性的可检验边界（研究草案，待用户审阅）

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

#### 历史编号2.2.2 方法验证的两层设计（研究草案，未作为正式对照启动）

先做选择器层：同一批冻结候选/同题/同预算，比较表示变换前后的原文选择和临床关键信息保留；标签只供独立评测。再做完整循环层：同语料与模型、同最大候选/轮数/token等约束，允许S2G自然决定下一Query和停止，报告实际总召回、调用、token、耗时和异常。不能为了展示多轮强制Judge“不充分”，也不能把额外调用带来的收益都归因于结构机制。

医学冲突需先区分真实指南版本变化、适用条件差异、推荐强度差异、合成错误干扰和单纯证据不足；新日期不自动代表对某个患者更适用。SourceRef中的文档日期不能冒充每条建议的最后更新日期。当前Registry只登记外部已标注的潜在冲突；新增自动识别、保留另一方或停止门控均应清楚定义，最终方案由用户审阅。今晚没有训练/发布新的冲突识别模型。

#### 历史编号2.3 接入研究必需的结构检索后端

按2.2已确定的方法需求，先复现并接入一个结构后端，核验官方源码、固定版本、建库过程和原文溯源，再做另一结构的受控对照。TreeRAG作者仓库仍需确认；不拿同名项目替代，也不把来源不完整的图摘要当原文。结构后端返回同一候选契约，编码器与建库身份单独记录，保留不同版本冲突来源。当前不先展开树图优劣比较或所有模型组合穷举。

准备已有进展：MedGraphRAG独立sparse Git checkout固定既定commit，206文件blob一致、188份Python AST通过；未导入执行、未安装旧依赖、未连接Neo4j。上游Python3.10.9/torch2.4/Transformers4.44等旧环境不覆盖当前Qwen推理环境。seq_ret只给gid，ret_context/link_context生成关系描述，须从建图阶段补原文锚点；merge_similar_nodes覆盖属性，three_layer_import.main会调用清库，不能直接接现有数据库。快照、完整审计和排除项见configs/upstreams.toml。TreeRAG论文/ACL/标题检索仍未确认作者源码，等团队提供准确链接，不用同名仓库替代。

structure_contract.py实验性CPU原文溯源适配器已准备，10项边界测试通过：恢复原始段落、保留同文本不同版本、无原文锚点拒绝、图描述不冒充原文、查询遍历变化不改变候选身份、完整扩展留History而SetR池≤20。静态结构关系由索引目录固定，动态命中路径另记Trace，避免同一候选ID因每轮路径不同而身份漂移。真实190段的章节归属fixture可恢复190段；这只是接口检查，未建临床实体图、未复现TreeRAG或MedGraph算法，也不是不变性创新。当时82项CPU测试通过；当前总113项，见1.5.6。

audit_medgraph_contract.py对固定源码的4个纯函数节点做了假数据库/假LLM评分的CPU执行检查（不导入上游模块、无真实数据库/API/GPU）：确认seq_ret给gid，ret_context/link_context给关系描述、不含原文及位置。result在medgraph_contract_20261105_01。该结果进一步说明接入需要建图阶段原文锚点，不能称完整官方复现；源文件保持原样。

#### 历史编号2.3.1 TreeRAG论文接口的准备边界

已从原PDF第15页提取并视觉核对Figure9/10的原始JPEG（非改写/生成图，路径及SHA在source_audit_20261105_01）。其分块要求为连续同主题段落组织、添加层级标题，同时保留正文与原顺序；embedding使用上级标题作为上下文。未来必须分别保存原文及位置、LLM生成标题、用于embedding的派生文本和建树轨迹，不能把生成标题/摘要当原文证据或静默修复丢失内容。当前cpgQA输入reader限定embedding_text=原文，新Tree数据需要明确的新schema，不能去掉旧数据保护后混用。

tree_traversal_contract.py仅准备Algorithm1在“已提供group/leaf索引＋已知intent标记”下的CPU分支；6项测试通过，真实190段的章节fixture有5组。它没有实现LLM Tree-Chunking、意图判断、标题前缀编码、作者reranker或完整官方检索。遍历扩展后可超过20段，必须另定候选预算/重排策略并保存完整扩展历史；不能把任意完整子树算作1个短候选，也不让SetR一次读超过20段。需要的reranker及局部LLM适配属于后续明确配置，不自动下载或把本地Qwen替换Qwen-max后称官方复现。

#### 历史编号2.4 实现创新机制及配套数据接口

已准备独立claim_conflict_contract.py接口草案及7项CPU测试：用原文精确位置标记claim，允许同一段落内两条不同claim登记外部潜在冲突，记录来源/版本/处理状态与历史；退出当前证据视图不删历史。最新fixture结果claim_registry_contract_20261105_02。此草案未接主循环，不自动识别/裁决冲突，不改变Judge停止规则，正式机制仍须审核。

在已通过的候选/证据/记忆接口上加入2.2定义的机制，记录与基线不同的部分。Conflict Registry由仅登记外部冲突逐步扩展，但新增识别/保留/停止规则必须明确标注，不默认已解决医疗真假判断。知识库自动写回与训练不列为当前必做步骤；确需训练另行论证、报告并获批准。

#### 历史编号3 形成可审核的科研证据

#### 历史编号3.1 固定条件运行基线与创新方法对照

顺序为普通RAG→S2G式循环→加入SetR的A策略→B策略→创新方法。固定任务/资料范围、模型和评测口径；比较选择器时固定候选，比较检索结构时控制编码器和预算；多轮报告总检索量、token、调用与时间，不能把额外预算收益归为创新。实验设计和对照变更交用户审核，通过后的机械执行及GPU测试不重复请求批准。

#### 历史编号3.2 做消融、稳定性、冲突和成本分析

拆开验证旧新重选、证据视图、句级提取、结构信息及创新机制各自贡献；检查回答质量、充分性误判、冲突双方覆盖/保留、版本适用性、引用与开销。有标签才计算相应指标，不伪造Recall；按来源组和有效统计单位分析结果，不把小差值直接称显著。

#### 历史编号3.3 固定结论、版本和复现材料

依据结果决定最终模块版本；二轮E1与三轮checkpoint均保留，没有默认三轮最好。汇总复现范围、异常、数据/源码/权重/prompt/环境/预算身份和关键限制，保留原始输出。准备用户可手动审核的提交和正式结果，不自动commit/push/HF上传。MemFit或自动知识更新仅在已有结论支持确有需要后再单独规划。


</details>
