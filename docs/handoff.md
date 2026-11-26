# Medical Conflict RAG：新会话交接

### 2026-11-25：GPU1的15题Llama3.1医学Smoke获批并启动

用户明确“可以先跑smoke”，仅bge_medical_llama31_smoke_20261125_02，plan SHA256 543791620908dcb29ef04157a7ab7abbcb6f8c0fe81e23ffbe0bf84db6a59607；批准前JSON独立保留，新批准绑定该plan及三库各5题名单。当前源码/数据/角色预算CPU复查再次通过，原1062项测试及cpu_acceptance保留。单GPU1 A100、batch1/BF16/SDPA/greedy、原4轮Top20，原BGE索引与SetR602/原Qwen4B Judge不变，仅提取与回答换Llama3.1-8B，无LoRA/Tree/独立reranker/API/训练。原各库预算不变；最多60检索/195生成，预计30—90分钟、活动含加载硬3小时、单操作600秒；关键错误停止不自动重试，15题结束离线评分关闭批准，不衔接Full或其他组。

tmux=bge_medical_llama31_smoke_20261125_02，PID2044549；socket/PID/run.log在同名artifacts/tmux目录。启动确认时进程存活，正在执行前的CPU数据/源码身份复查，尚未将它当作已开始模型推理或已完成QA；执行器随后检查GPU1两次严格空闲、项目锁及加载前UUID/占用，现有GPU0 Tree32题补跑独立继续。运行状态最终以正式run/gpu_run_01/status.json及逐题预测为准。launch_receipt已保存，启动确认后不持续轮询，按用户请求查进度。

### 2026-11-25：GPU0 Tree32题补跑已启动；GPU1只准备Llama3.1医学Smoke

用户已明确“批准GPU0本批32题补跑”。tree_a_repair_20261125_01 manifest SHA256 80814870d2aefbf7505369d300a6528b218204803244d9e1d951c690cffdb9b4，原32无效全部从第1轮重新检索到回答，其余689题和原721结果只读。单GPU0原BGE/Tree/独立重排器/SetR602/原Qwen4B，无LoRA/运行时27B/API；4轮/Top20、QA batch1/BF16/SDPA/greedy。SetR32K/40K/8K，提取/Judge64K/68K/2K，回答32K/36K/2K；仅SetR新生成内容惩罚1.05，复用已有格式约束，不放宽Parser。32原失败输入加入说明后均能放下；1056项本批启动前CPU检查通过。最多128检索/416生成/16384重排对，估1.5—3小时/含加载硬6小时/单操作600秒，关键错误停止、不重试。原批准false另存，新批准绑定manifest。tmux tree_a_repair_20261125_01，socket/PID/run.log在同名artifacts/tmux目录；严格空闲检查及加载前复查通过，12:36:36进入真实QA。之后按用户请求查进度，不持续轮询，完成32仅离线合并评分并停止。

GPU1任务按用户要求先准备脚本。用户进一步询问是否可用长上下文同系列8B，允许替换；CPU核查已有/data/setr_repro/models/Llama-3.1-8B-Instruct，12个推理/许可文件与Meta官方revision 0e9e39f249a16976918f6564b8830bc894c89659匹配，291张量/8030261248参数/BF16/原生131072，未下载或加载模型。只读外部资产路径新增在configs/local.toml，原路径不变。验证收据19/llama31_validation_20261125_01，HF只读取公开文件元数据，不代表账号已获访问。原Llama3 8K资产和19/ports.py/公开多跳运行器均不改。

新独立run_medical_smoke.py/bge_medical_smoke.toml：BGE→SetR602→Llama3.1提取→原Qwen Judge→Llama3.1回答，无Tree/额外reranker/合作方API/LoRA。TempoMed、Health、Med模型输入顺序前5题，15题；原shuffle_1/全库语料/既有索引、4轮/Top20及各数据集原角色预算保留：SetR16K/20K/4K；Tempo/Med提取与Judge32K/36K/1K、回答16K/20K/1K；Health48K/52K/1K及回答32K/36K/1K。拟GPU1单A100 batch1/BF16/SDPA/greedy，最多60检索/195生成，粗估30—90分钟、含加载硬3小时/单操作600秒。正式CPU包bge_medical_llama31_smoke_20261125_02，01为保留的CPU草稿；GPU批准false、无gpu_run。1062项CPU检查通过，实际未批准CLI在设备/输出目录前拒绝；不要沿用Tree批准或自动运行GPU1/Full。后续新GPU仍按本批具体预算另批。

历史上下文CPU检查在19/medical_context_audit_20261125_01：冻结G1/G2/G3每库前5题，共45题137次Extractor/Reasoner调用，使用原Llama3 Tokenizer与7168输入+1024输出预算，分别17/48、10/44、9/45次超限，共涉及18题，最长41030；这不是Llama模型成绩，也不是全量发生率，原Qwen成绩不受新8K限制影响。长上下文版是新的模型版本消融，不能将差异只归因于扩容。

### 2026-11-25：Tree A全量721题已完成，CPU验收已完成，保持停止

用户前条要求先停、明早再挂，随后要求验收结果；实际日志显示本批未停在中途，于10:54:19正常跑完721题，当前两卡均0MiB/0%/无计算进程、tmux退出、gpu_approval=false/closed。不推断停机请求与结束的先后原因，不把当前验收当作重启授权；无任何新GPU/API/补跑或后续自动任务。

正式tree_a_qa_dual_20261124_01：537正确/145错答/32无效/7E，ACC74.48%；两卡361/360均完成，原顺序合并及评分重算一致。总10小时3分38秒、1717检索/5818生成/81014重排对，输入33042926/输出3212696Token；GPU0 allocated31.29/reserved36.76GiB，GPU1 allocated31.45/reserved35.31GiB。无OOM/超时/批次关键中止，普通异常按批准要求保留。

CPU独立产物仅原run/cpu_acceptance_01/audit.py、receipt.json及invalid_cases.jsonl。复核34340候选原ID/正文/来源/排序分数、6588选中ID、89315句位置、6878摘录原文及9452来源片段、1717完整原题＋最新Gap链、5818角色预算与689份有效回答引用；6条仅格式展示的摘录单列，不算医学原文支持。源文件/GPU输出Hash未改，医学支持正确率及Gold Recall仍NA。

32无效：10输入超长（Reasoner7/Extractor2/Judge1），10SetR达到4096输出上限；12格式错误＝SetR越界/畸形或冲突最终选择各1、Extractor重复句ID1、Judge非法Gap类别5、Reasoner引用原Chunk ID而非当前E编号3。互斥原因与角色位置已在invalid_cases保留全部32题。7E为合法弃答。当前不要自动补跑、加预算或放宽引用校验。

与冻结G1比较：546→537，净少9（−1.25个百分点）；37题从未答对变正确、46题原正确变未答对，其中18转无效。G2/G3修复后574/569，较本轮分别多37/32，但其补跑协议不同，不视为纯树因果比较。Tree本轮未补跑，旧G2/G3与历史预测保持不变。

真实组合：BGE-M3→原章节结构/既有106行27B标签辅助导航→128池限额→bge-reranker-v2-m3→原SetR医学checkpoint602→原Qwen3-4B提取/原Judge/回答，无S2G LoRA、运行时不加载27B、不调用合作方服务。10次检索触发128池限额/共470邻居未纳入，10次实际使用辅助主题导航；不能将模型组合或来源命中当医学召回改进。

### 2026-11-25：Hotpot合作方全库建库已完成，固定5题检索检查通过

本次用户要求查s2g_hotpot进度，仅只读本地日志/收据及tmux，无新增API/GPU。partner_full_import_20261124_01于00:58:55正常结束：53/53片、5233329/5233329段，任务状态全部成功；completion.status=full_import_and_retrieval_passed，总35526.86秒（9小时52分7秒）、604次API调用。本任务gpu_used=false、model_calls=0；后台tmux退出、approved_api=false/closed。随后固定5个原问题检索全部成功，各Top6共30候选，ID/正文/来源/顺序映射通过，5份SetR消息已保存但model_invoked=false。未启动5题GPU问答或全量QA；qa_plan/gpu_approval仍false，不沿用导入批准启动模型。

事实边界：以上为API任务成功及5题候选映射，不是检索医学/QA正确率、也不是新做的Collection持久化全量核验。请求Embedding为qwen3-embedding-0.6B，实际revision仍null，不补造服务配置确认。正式结果见原run/completion.json、status.json、retrieval_check/retrieval_results.jsonl和setr_inputs.jsonl；原始响应与逐片任务过程在session下，未改原输出。

### 2026-11-25 00:50：Tree A双卡721题全量已获批并挂tmux

用户明确“可以启动全量 预估双卡时间为？”。已核对tree_a_qa_dual_20261124_01原manifest SHA256 99a1220482a95203c4ff96e369cd20a41dbc0b1aecefbaf1dfa2a53c7ae08b97、721原题/361+360分片和完整语料及旧SmokeHash；00:50:01绑定批准并保留批准前JSON。沿用原提交全部参数：双A100每卡QA batch1、原SetR602/Qwen4B无LoRA、4轮/20种子/128池/重排后20、16K/32K输入及4096/1024输出；最多2884检索/9373生成尝试/369152重排对。估8—16小时、整批硬36小时/单操作300秒、等卡最多12小时。无新语料编码、27B运行时、API、训练或另Benchmark授权，721结束停止，不自动重试关键错误。

宿主初查两卡均0MiB/0%/无计算进程，仍由父进程双次30秒检查/项目锁及worker加载前复查决定启动；尚未把批准登记视为开始推理。准备使用artifacts/tmux/tree_a_qa_dual_20261124_01/start.sh，socket同目录tmux.sock，session tree_a_qa_dual_20261124_01；两卡具体进度在正式run/gpu_run_01/gpu0、gpu1/run.log与status.json，总进度在gpu_run_01/status.json。

00:50:41北京时间已由宿主tmux单次启动，父PID2009912，启动确认存活、state=running/stage=waiting_for_both_gpus、0/721；两卡通过第1/2次严格空闲检查，尚未加载权重、无报错。此为已启动队列，不是已完成GPU推理；之后自动完成第二次检查并分卡执行。启动确认后不持续轮询，按用户请求检查；预计8—16小时，若立即开跑约当日09:00—17:00完成，受全量实际轮次/长度影响。

00:51:11两卡完成第2/2次严格空闲检查，父进程持锁后实际启动两个worker PID2010015/2010016；总stage=workers，GPU0=0/361、GPU1=0/360，均在prepare_inputs且无报错。之后各自权重检查、加载前复查及QA由原脚本执行，不自动追加任务。

### 2026-11-24 23:35：Tree A双卡721题全量CPU配置完成，未启动

用户要求“继续全量配置”。新增独立tree04_full_dual_v1/run_full.py及full.toml，不修改已通过Smoke的full_v1源码/旧结果；正式包tree_a_qa_dual_20261124_01，manifest SHA256 99a1220482a95203c4ff96e369cd20a41dbc0b1aecefbaf1dfa2a53c7ae08b97，gpu_approval=false。721题原顺序交错GPU0 361/GPU1 360，5题重新完整作答；同557篇/35906块、原BGE索引、结构扩展/128池/reranker/原ID Top20，原SetR602及原Qwen4B Extractor/Judge/Reasoner，无LoRA/27B运行时调用。原Prompt、完整Gap、4轮、输入输出预算保持Smoke配置。

拟双A10080GB每卡QA batch1/BF16/SDPA/greedy，总最多2884检索/9373生成尝试/369152重排对；粗估8—16小时（5题均值线性双卡约6小时，但样本4题只1轮，不当作全量预测），双卡就绪后硬36小时，单次检索/生成300秒，等卡最多12小时。父进程两卡严格空闲两次30秒后持本项目GPU锁，worker校验权重后加载前复查UUID/占用。逐卡原始输入输出/Query/Trace/Token/allocated及reserved/耗时落盘、父进程总进度；普通逐题异常保留继续，关键错误终止本批自建worker且不自动重试；正常完成后按原721顺序合并并离线评分。不会调用合作方API，不编码新语料、不训练、不衔接其他Benchmark。

新增17项及全仓1048项CPU测试通过；真实721题/全语料/原始输入指纹一致、题目输入只含ID/原题/语言，原问题BGE长度177—541；此测长不代表未来多轮上下文都可容纳。旧Smoke文件Hash未改、真实CLI未批准拒绝在GPU/执行目录之前通过。cpu_preflight.json/cpu_tests.log/cpu_unapproved_guard.log及源码快照均在正式包；所有新增模型/GPU/API调用0。artifacts/tmux/tree_a_qa_dual_20261124_01/start.sh仅准备、尚未启动tmux或监测，也无gpu_run_01。下一步向用户提交明确双卡预算，获批后绑定本manifest并单次启动；不可批准或启动旧单卡full_04代替此批。

### 2026-11-24 23:22：Tree A全库5题完整QA验收通过，721尚未批准

正式run tree_a_qa_smoke_20261124_04于23:10:33在GPU0正常结束：5正确/0错误/0无效；idx0—4分别C/D/D/C/A，轮次1/4/1/1/1，4题sufficient、1题max_turns。8次检索、29次生成、257重排对，worker497.08秒（其中QA301.95秒）、163197输入/13303输出，记录的PyTorch allocated峰值27.58GiB；reserved未落盘，记NA。无格式/长度异常、截断/OOM/超时。两卡均已0MiB/0%/无计算进程、tmux正常退出、gpu_approval=false/closed。

CPU验收仅新增原run/cpu_acceptance_01/receipt.json，不修改模型调用或旧结果。160候选ID/原文/来源/排序分数、35选中ID、433句位置、47摘录原文及51出处片段、8次原题+完整Gap传递、5答案引用和29生成预算均通过；离线评分重算一致，原运行文件Hash不变。8次池24—49块、0限额丢弃，最终Top20每次含4—12个种子外候选；这些只是结构扩展进入结果，不是已确认关键证据收益。5题未触发27B辅助表格主题导航分支，因此不声称已验证该分支效果。医学支持正确性/Recall仍NA。Smoke技术链已通过，721正式执行仍需选卡/预算并新批准，不自动衔接；基于5题平均1.6轮的耗时外推有明显样本局限。

### 2026-11-24 23:01：Tree A全库前5题完整QA Smoke已获批并挂tmux

用户明确“可以继续GPUsmoke”，批准刚提交的tree_a_qa_smoke_20261124_04固定5题及128池策略；manifest SHA256 b0b90612f98ebc9b121e2b5cd9a2bf3379123196cbd5a636505ca25ea3be2e04。gpu_approval已绑定原manifest/题ID，批准前JSON另存；完整721模板仍false。本批单张严格空闲A100、4轮/20候选、原SetR602及Qwen4B无LoRA，最多20检索/65生成/2560重排对、含校验加载硬2700秒、单次及相邻处理300秒。运行时无27B、合作方API、新语料编码或训练，结束不衔接全量；关键错误停、不自动重试。宿主nvidia-smi初查GPU0/1均0MiB/0%/无计算进程，真实选卡仍由双次30秒检查及加载前复查决定。受限终端不见驱动，使用宿主执行权限，未改驱动/网络或其他进程。启动状态以对应tmux日志及gpu_run_01/status.json为准，不把获批当成已完成。

23:01:45北京时间已在宿主tmux tree_a_qa_smoke_20261124_01单次启动，PID2000082；socket/start.sh/run.pid/run.log均位于artifacts/tmux/tree_a_qa_smoke_20261124_01。启动确认时两卡通过第1/2次空闲检查，尚未加载权重；进程存活，无报错。后续自动完成空卡确认并执行本批5题，不持续轮询，按用户后续请求查进度；721仍未批准。

### 2026-11-24：用户选Tree A，完整语料/索引/模型CPU检查通过，5题GPU与721均未批准

用户要求尽快推进全量前检查；解释A原目录适配/B正文27B语义分组后，用户明确选“A：原目录适配版，优先全量”。只恢复本地TempoMed557篇/35906块：正文沿用原Chunk与章节，已验证表格按行组织，其他表格保持原块，27B已有标签仅辅助导航；不做全篇27B语义分组，不同时改下游。

独立tree04_full_v1有preflight/source_reader/cached_wire_check/labels/retriever/pipeline，旧Tree/ModelPorts/bge/partner运行器及Baseline不改。正式数据检查tree_a_full_readiness_20261124_03：557源文件/348986原文片段/原章节树/BGE索引均一致，旧35906×1024向量可复用；23195正文＋6103表格＋6608图注注释全留。2657表记录中8个完全匹配已验证表头，恢复120行并保留全部原位置，覆盖56表格Chunk，其余6047表格Chunk回退原文，106旧行全找到。01因旧recover返回4项却接3项的CPU错误、02因旧读取器假设首段有PMID停止，均保留；新FullSourceReader只按既有来源清单的原文件Hash/明确BioC ID兜底33篇缺PMID文献，不猜文件名、不接受冲突/多义ID、不改原文或声称新外部认证。03最终47.12秒CPU完成。

tree_a_cached_contract_20261124_01复用16真实历史Query向量查全库，回放旧小库ID/分数一致；SetR输入均在原16K内、最大8540。整父章节池41—76，13题超旧56；新StructuredRetriever提议种子20保留、原父级及同来源主题补候选、按同BGE分数明示限额128、独立bge-reranker-v2-m3后原ID/原文Top20交SetR，超额ID记录而不静默截断。无标签/条件不全不排除，版本/来源检查严格，不用标签合并医学结论；运行时不用27B意图模型。独立V2标签只修真实主题词面变体，tree_a_navigation_20261124_01有106来源检查通过，旧100通过/6拒收及原输出不改，3条件遗漏仍标记，医学指标NA。

pipeline.py复用原循环、SetR602、原Qwen4B Extractor/原Judge/Reasoner（无LoRA）、完整Gap/来源包装及离线评分。5题与721正式CPU包为tree_a_qa_smoke_20261124_04、tree_a_qa_full_20261124_04；01—03是CPU草稿不执行，两份gpu_approval均false且无gpu_run_01。4模型完整Hash检查、1031项CPU检查通过；无新编码/模型/GPU/API/训练。5题拟单空闲A100、QA batch1/BF16/SDPA/greedy、4轮20候选，20检索/65生成/2560重排对，估10—25分钟/含检查加载硬45分钟，单次及相邻处理≤300秒。全量模板的单卡不是最终选择，需先实测再选卡并另批721；不自动衔接另Benchmark。实际策略需在GPU批次中明确批准（含128限额）。正式原Baseline不覆盖。

artifacts/tmux/tree_a_qa_smoke_20261124_01/start.sh已备但未启动；批准后先核对批准绑定，再30秒监测任意严格空卡（最多等12h），随后独立单次execute；运行器两次30秒空卡后做CPU权重检查，并在首次GPU加载前再查一次，变忙则停、不抢占。普通逐题格式/长度异常留存继续，OOM/超时/设备/身份/I/O停止不重启。结束关闭批准，无新的GPU授权前不得启动。方法含新增重排器，正式成绩不能声称是纯树因果收益；同重排器Flat控制仍是后续消融。

### 2026-11-24：102条已完成，M4.3只读CPU复核完成

GPU批在17:51:43正常结束：新增102条全部格式合法，96来源通过/6拒收；加复用4条为106条唯一身份、100通过/6拒收。输入128819/输出17012、生成1243.72秒、worker1505.86秒、reserved峰值52.00GiB；无截断/OOM/超时。批准false/closed，两卡已释放，无自动下一阶段。

用户同意继续CPU复核。独立qwen38_local/review_rows.py逐条重走原Parser/Validator，并从原T2/XML恢复引用；未修改旧grouping、Prompt、Schema、Validator、输出或接受决定。6拒收均为rapid antigen test/tests/detection testing的精确原文变体（6位置/4组），旧主题规则仅匹配rapid antigen testing；这是已定位的词面规则误拒收，不是已证明医学错误，原统计仍100/6。有限字面清单发现3位置/2组未输出可表达的条件：37088423一推荐两位置漏symptomatic，另一推荐一位置漏with_risk；相同原文53组有52组标签一致，1组风险标签差异已计入上述3条。癌症人群、原文明确感染、插管/ECMO、具体年龄等是当前字段边界，不能把没有枚举解释成模型漏提或临床不适用；未自动添加任何字段或标签。

结果仅在原run独立cpu_review_01：unit_review.jsonl、review.html、receipt.json及CPU测试日志；全106卡片、28重点样本覆盖23组，助手检查/有限词面候选均非人工Gold，human_verified=false，医学Recall/准确率NA。2346原Chunk片段、100历史文件及原6运行文件Hash通过；1015项CPU检查及HTML卡片/无外链检查通过。新模型/GPU/API调用0，无新增MD报告，不重跑6条、不建索引、不接QA/训练；当前建议下一阶段小库检索对照保留原文、标签仅辅助，不直接硬筛，尚未实施或获得新GPU批准。

### 2026-11-24 17:26：102条新增GPU已获批并挂tmux，复用原4条

用户明确“批准这批102条GPU抽取”。再次通过正式包CPU检查、读取原锁定预算与源文件Hash后，17:26:36登记gpu_approval（scope=remaining_102_single_unit，manifest SHA256=46554b204c4ac6e86abf5b51cf483c168ac691500b6638628ca89bacc6f7cfe3，保留批准前JSON），在独立tmux tree_qwen38_rows_20261124_01启动原start.sh。运行前瞬时两卡均0MiB/0%；真正选卡仍由脚本两次30秒检查和项目锁完成。启动不是完成，不连续轮询或自动追加。

仅qwen38_rows_20261124_03的剩102条，复用旧4条，最多102次原27B单行生成；模型/revision/Prompt/Schema/Validator、8K/10K/512、BF16/SDPA/greedy/关闭thinking及整批3600秒/单次180秒均按提交预算。普通格式/无据标签/截断留存继续，OOM/超时/身份/设备/I/O停、不重试；无索引/检索/API/SetR/QA/训练或后续阶段授权。socket/start.sh/run.pid/run.log在artifacts/tmux/tree_qwen38_rows_20261124_01；进度及原始调用在该run/gpu_run_01，最终账本覆盖106行，结束自动关闭批准。合作方Full不改、不停。

### 2026-11-24：106行完整抽取已完成CPU准备，102次新GPU仍待批准

用户在原4条完成后同意继续。仅准备原小库106条推荐行：pubmed:33068941为76条、pubmed:37088423为30条，53组等价正文保留全部原位置，不含4图注；原4条生成/Prompt/参数/来源经原Parser及Validator重放一致后只读复用，另102条单行。原Backend及T3-Lite的messages/schema/parse不变；新独立入口qwen38_local/run_rows.py，包qwen38_rows_20261124_03；01/02是CPU草稿，保留不执行。发现并修正不同实验run_smoke同名模块缓存冲突，使用完整包名；未修改原4条运行器或原后端。

CPU原2346个Chunk片段、3074行级上下文片段及100历史Hash通过；新102条共128819输入Token，单条1200—1577，完整原文不截断。全仓1008项CPU及新环境20项专项通过，包括无权重/无GPU的102次模拟循环、普通长度异常保留继续、第三次超时停止并保留99条未执行、4条复用及全部106身份账本。模拟结果不进入真实语义结果。真实执行批准拒绝检查在GPU探测/加载和输出目录创建前停止；当前gpu_approval=false，无新GPU/API/模型调用、无tmux监测。脚本和bash语法检查已备在artifacts/tmux/tree_qwen38_rows_20261124_01/start.sh，但未启动。

拟申请102次、原27B BF16无LoRA/关闭thinking/SDPA/greedy/batch1、GPU0/1任一严格空闲A10080GB两次30秒确认；输入8192/上下文10240/输出512，总输出52224；估20—40分钟、含权重校验加载整批硬60分钟、单次180秒。普通格式/不支持标签/截断逐行拒收留存后继续，不改引用/字段、不重试；OOM/超时/身份/设备/I/O关键错误停止，结束关闭批准。不沿用原4次授权，不接Embedding/索引/检索/SetR/QA/API/训练；合作方Full独立导入未改。最终验收需区分有限字段来源通过和医学完整性，医学Recall/准确率NA。

### 2026-11-24 16:28：27B原4条修复重跑已完成，来源门控4/4

用户询问是否卡在Loading weights。实际修复批在GPU0完成4次，16:28:36北京时间结束；run.log只打印加载，逐条生成写入JSONL而未打印进度，故终端停留在加载行。completion=completed/calls4/source_gate_passed4，批准false/closed；宿主检查两卡0MiB/0%。无截断/OOM/超时，不自动追加。

固定4条新27B与旧4B的输入、Prompt及Validator未变：Schema/ID/来源门控均4/4，旧4B来源0/4。主题本次均引用T1；未重复旧门诊行无据加重症、住院COVID行无据加未感染的问题。按原文能定位未感染WHO0、门诊WHO1–2、住院且不吸氧WHO3；这是有限字段/原文字面门控，不是完整医学正确率。癌症人群、正向COVID感染等不在当前字段枚举中，原文仍保留，不宣称已完整结构化；human_verified=false、医学Recall/准确率NA。

输入4891/输出595 Token，生成45.55秒、worker306.38秒（含空卡检查、权重校验和加载），allocated/reserved峰值51.53/51.74GiB。新cpu_finalization_01仅CPU重放4条原始输出，Parser/Validator结果与运行时完全一致，8份相关源/输出/旧4B/批准Hash不变。结果、逐条表及只读review.html在`artifacts/runs/02_research/07_treerag_reproduction/qwen38_repair_20261124_01/cpu_finalization_01/`。没有修改运行器或新增GPU调用；本批结束，不衔接106行、索引、QA或训练。合作方Full独立导入不受影响。

### 2026-11-24：27B原4条在生成接口前停止；CPU修复后同范围重跑已获批并启动

用户询问“4条样本报错？”。实际原smoke_plan/gpu_run_01/failure为Transformers5.8 ValueError：use_model_defaults不被generate接受。权重已加载到GPU，首次generate在参数校验处失败，1次尝试/0次成功生成/0输出Token，后3条未执行；不是医学语义或JSON失败，无OOM。原native日志中快速算子缺失是Torch回退提示，未造成这次参数拒绝。原批准已false/closed，宿主nvidia-smi确认两卡0MiB/0%；沙箱内驱动查询失败不当作宿主故障。

只修改qwen38_local/backend.py：移除旧版use_model_defaults，集中显式greedy参数，保持do_sample=false/num_beams1/温度等显式禁采样；Prompt/4条输入/长度/模型均不改。真实5.8 GenerationConfig重放旧参数为unused，修复后unused={}、generation_mode=greedy_search；新环境7项专项及全仓995项CPU检查通过。新`07_treerag_reproduction/qwen38_repair_20261124_01`保存failure_attribution、原失败6文件Hash、cpu_acceptance及新smoke_plan；4条jobs逐字节与旧批一致，旧输出/批准/快照不改，资产仍复用原已验收55GB，不下载或训练。

用户明确“批准修复后同4条重跑”。新smoke_plan已绑定更新代码快照并登记仅最多4次、同非思考原27B BF16/SDPA/greedy/单严格空闲A100/8K10K512、硬限20分钟单次180秒。tmux tree_qwen38_repair_20261124_01已启动，socket/start.sh/run.pid/run.log在同名artifacts/tmux目录；先两次30秒空卡与权重校验，再加载并生成，不自动扩大/重试。结果在新smoke_plan/gpu_run_01，不把启动当通过；后续按指令验收。合作方Full仍在原导入tmux继续，未改其源码或数据。

### 2026-11-24：TreeRAG Qwen3.8-27B已准备，用户批准4次GPU小测并启动

用户要求并行准备本地27B替代旧4B的Tree语义尝试，覆盖原“Tree只登记27B、不下载/运行”的停止点，仍不恢复Claim/医疗训练或图。发现`/data/setr_repro/models/Qwen3.8-27B`已有18片权重，官方Qwen/Qwen3.8-27B当前固定revision37561816e66b5b9153b1b64c10968c18c1e6f4a0；官方config确实沿用qwen3_5/Qwen3_5ForConditionalGeneration，不是错把3.5当3.8。CPU官方元数据通过已有网络取得，ModelScope清单独立核对。旧配套LICENSE/模板/Tokenizer配置与当前revision不同，未改旧目录；项目新`artifacts/models/qwen3_8_27b/<revision>/`只链接旧18分片、按固定版本补齐少量小文件，18片55563006776字节及1199 BF16张量全Hash/头部通过，0权重下载。初次metadata检查失败和Tokenizer LFS校验修正记录保留，不放宽一致性。

新独立`artifacts/envs/treerag_qwen38`使用Transformers5.8.0、HF Hub1.5.0，仅新增9个已锁Hash小包，readonly复用原环境Torch2.8.0；原Baseline仍4.57.1/Hub0.36.0，不更改原env。新代码`07_treerag_reproduction/qwen38_local/`含asset/stage/backend/run_smoke，原Tree/S2G/SetR代码不改。Native配置/模型类/Tokenizer仅CPU通过，模板显式thinking开关，读取嵌套text_config EOS；后端只准tree_semantic_unit，禁止承接Judge/Extractor/Reasoner/SetR或S2G LoRA。

记录`02_research/07_treerag_reproduction/qwen38_preparation_20261124_01`：asset_validation_02/asset_identity、native_compatibility、staging、依赖锁、cpu_acceptance；全仓994项CPU检查通过。smoke_plan复用原T3-Lite四条Unit/Prompt/来源及严格R.parse校验器不变，原生输入1202/1218/1223/1248 token，配套全代码Hash绑定；来源门控不等于医学正确。

用户明确“批准这批4次27B小测”。仅原27B BF16/无LoRA/关闭thinking/greedy，任一严格空闲A10080GB，0MiB/0%/无进程两次30秒，batch1，输入8192/总上下文10240/输出512，总输出≤2048；本批复查/加载含在1200秒硬限、单次180秒，最多4次，无API/BGE/重排/QA/训练或106行。批准与源码快照已绑定smoke_plan；tmux tree_qwen38_smoke_20261124_01已启动，socket/start.sh/run.pid/run.log在`artifacts/tmux/tree_qwen38_smoke_20261124_01/`。启动不等于已完成，先空卡确认/55GB身份复查再加载。结束自动释放GPU/关闭本批批准，关键错误停不自动重启；后续按指令验收，不持续轮询。合作方Full导入仍在原tmux继续，未改其保护源码或数据；最近读取4片完成、第5片入库82944，非最终状态。

### 2026-11-24 15:06：用户暂缓外部询问，已启动Hotpot全库建库

用户明确“可以参考G1G2用合作方库的形式…来不及问了”，覆盖上条等待合作方回复的停止点，授权按已准备范围继续Full导入。仅Hotpot5233329段/53片/新独立Collection，语料不改、不重新切块，先全库后5题GPU的选择保持。新增s2g_partner_service的显式user_deferred_for_this_batch分支：用户决定和所有未知检查名必须齐全且绑定精确包/地址/集合/操作/配置，未知事实仍false/null；不把历史未出错当成实际容量或版本已确认。默认Full严格策略保留，新增5项相关测试后全仓988项CPU检查通过。

新共用run_s2g_full_import.py复用Session/导入/规范化，单片串行、60秒轮询、每片6小时/全批48小时硬限、总HTTP≤3200，上传600秒、其他120秒、health15秒。错误即停、不自动重试，不训练/下载/删除Collection。结束Full后仅5次Top6检索与SetR输入CPU检查，不自动GPU。完整代码和数据身份、原始输出、任务进度及用户暂缓记录保存在`03_benchmark/hotpotqa/partner_full_import_20261124_01/`，同run的qa_plan已刷新源码Hash且gpu批准false；旧Full readiness的qa_plan仅历史CPU准备，不用旧代码指纹开跑。

15:06:48 tmux后台运行并health ready=true，BEGIN shard1/53、首片上传请求已发出；启动确认时尚未取得task_id，不能记作首片完成。tmux session=`s2g_hotpot_full_import_20261124_01`，socket/start.sh/run.log/run.pid在`artifacts/tmux/s2g_hotpot_full_import_20261124_01/`；宿主pane PID1947128为本worker。按长任务要求启动确认后不持续轮询；后续检查先看日志/status/session事件，严禁再启动第二个导入进程。完成前不加载GPU，GPU新增批次仍按明确范围/预算要求确认。可用`tail -n60 -F artifacts/tmux/s2g_hotpot_full_import_20261124_01/run.log`看进度。

### 2026-11-24：Hotpot全库及Full库5题GPU Smoke的本地准备完成

用户要求继续全量建库准备和5题GPU Smoke；随后明确选择“等523万段全库建好后，再跑5题问答”，并确认合作方容量/配置尚无回复，当前“先完成本地准备和待确认清单”。本轮仅CPU，0新增API/GPU/模型加载，不启动20段小库GPU或全库上传，不等卡/不占卡。读取时GPU0/1均0MiB/0%/无进程，仅瞬时只读结果，不预留。

正式准备`03_benchmark/hotpotqa/partner_full_readiness_20261124_02`：原5233329段/7405题、53片/2142639667字节、最大片48846228字节、末片33329段；按1024 float32原始向量21435715584字节，不含索引/副本等。原94个仅标题条目保留，最长可见内容8276字符。复用旧deep逐行校验并比对同manifest，重新校验全部包Hash及35份模型文件；53队列顺序/总数、Full绑定的固定5题、全部批准false检查通过。CPU脚本42.79秒；01因旧收据状态名断言写错停止，未进行上传/模型加载，保留脚本和cpu_failure，02修正后完成，无原始数据或生产代码改动。

import_plan为真实本地转发地址及新独立Full集合，批准false；upload_queue全execute=false。qa_plan固定原SetR602＋原Qwen base Judge无LoRA＋Llama3-8B Extractor/Reasoner，单A100 batch1/BF16/SDPA/greedy、4轮Top6、≤20retrieve/65生成/QA活动30分钟为待批准草案，输入输出仍原7168/8192/1024等。全部53片成功才可进行这5题，不接受20段小库凭据；不扩1000题/全量QA。pending_confirmations保留null，不把一般任务授权当成合作方容量/版本已确认。19目录README末尾已有可复制的5项合作方问题：容量/资源时段、实际Embedding/英文/截断/索引设置、文件/请求/任务限制与恢复、保留/删除/备份日志、94个仅标题条目政策。收到回复后再具体登记Full上传及GPU批次，不自动衔接。

### 2026-11-24 14:29：Hotpot20段/5题接口已恢复并通过

用户再次要求检查恢复，独立run=`03_benchmark/hotpotqa/partner_interface_smoke_20261124_02`，同20段/5题、Top6、24次HTTP上限、原代码与预算，新独立集合；旧01四文件Hash不变。14:28:48 healthz ready=true，此前超时的新集合检查这次正常404；导入任务2c453cc19784472f82b0c4a67f79635b成功total20/inserted20/skipped0。14:29:20五题均成功，各6段共30候选，10次HTTP/32.83秒（含30秒轮询间隔），单次检索均0.325秒、最大0.451秒，仅小库观测。CPU独立核对原始响应与规范化结果的ID/逐字正文/来源/分数/排名、真实SetR输入及固定Query全部通过；30处char_ranges在响应中为字符串"[]"，原Adapter已支持严格JSON解析为空数组，无源码修改或原响应重写。cpu_postflight.json保留检查；初次独立检查误要求wire类型必须数组，已按原协议检查解析后语义，不将其记作接口失败。

批准false/closed，0GPU/模型/完整QA，无全库上传；冻结Baseline三文件Hash未变，未删除合作方测试库。仅Hotpot小库接口通过，另外两库未新增请求，不把20段结果当检索准确率或全库容量证明。下一M1.3确认Full容量、英文Embedding/索引版本与截断、请求限制、保留删除及Hotpot94空正文策略，再另批新库导入与5题GPU问答；不自动衔接。

### 2026-11-24 01:11：合作方问题定位后复查，当前新集合检查仍超时

用户说明已定位为合作方接口问题并要求重试；该根因是用户报告，工程未独立确认。仅恢复同20段/5题接口范围到`03_benchmark/hotpotqa/partner_interface_smoke_20261124_01`，新集合/同代码与预算；旧03四文件Hash不变。01:09:07 GET healthz成功ready=true，随后对尚不存在集合的Top1 POST /retrieve仍在等待HTTP响应头120秒后超时，01:11:07停止。2次HTTP尝试/1响应，0上传/正式题目/GPU/模型；批准false/closed，不自动重试或绕过检查。保留failed_request.json和原响应/事件。当前仅证明健康路由可响应而新集合不存在检查未正常返回404，未验证既有集合的正式检索是否也受影响；需合作方核对该具体路径，不据此宣称整套服务已恢复或确定内部失败组件。

### 2026-11-23 23:33：再次续跑仍为health成功、集合检查超时

用户两次“继续任务”作为同范围恢复指令，仅新`03_benchmark/hotpotqa/partner_interface_smoke_20261123_03`，保留原20段/5题、Top6、24次HTTP上限、相同代码/预算；新集合，旧02四文件Hash不变。23:31:07 healthz成功ready=true，23:33:07在新集合检查POST /retrieve等响应头120秒超时；2次HTTP尝试/1响应，0导入/正式题目/模型/GPU，批准false/closed，停止无自动重试。保存failed_request.json及自包含windows_probe.ps1，后者需研究者下载Windows并指定BaseUrl，只发一次相同POST、记录HTTP/耗时/响应，不上传也未自动执行。需Windows直连结果或合作方排查后继续；不绕过新库检查，不衔接Full/GPU。

### 2026-11-23 21:11：用户要求重试，health成功但新集合检查超时

用户“重试一下？”明确恢复同20段/5题接口范围，新run=`03_benchmark/hotpotqa/partner_interface_smoke_20261123_02`，新独立集合，原01四文件Hash不变。18191已仅监听127.0.0.1；21:09:01 GET healthz成功ready=true/medical-prod-v1，但随后检查新集合不存在的POST /retrieve（Top1、预期404，不是正式测试题）在等HTTP响应头120秒后超时。共2次HTTP尝试/1成功响应，0上传、0正式5题检索、0GPU/模型；已停止并关闭批准，不重试、不绕过新库检查。failed_request.json保存确切请求，session保留原健康响应/事件，未改VPN/SSH或历史数据。无法凭health成功归因超时发生在SSH转发还是合作方检索后端；下一可由Windows直连同一请求排查，再明确恢复范围，不自动衔接Full或GPU。

### 2026-11-23 21:07：Hotpot少量接口测试因SSH通道未建立停止

用户明确“可以继续接口测试”，本批登记仅Hotpot现有20段/5题、新独立Collection、Top6、最多24次HTTP，无GPU/QA/Full上传。独立run=`03_benchmark/hotpotqa/partner_interface_smoke_20261123_01`保留批准、固定范围、执行脚本与日志。宿主只读ss显示18191无监听，单次GET localhost healthz立即ConnectionRefusedError；1次尝试、0成功响应、0上传/0retrieve、0模型/GPU。批准已false/closed，未自动重试，也未改VPN/SSH或全局网络。先由用户恢复Windows VPN及原SSH反向隧道；不能据此判断合作方服务或VPN本身是否失效。恢复后按新明确续跑指令处理，不运行完整库或5题GPU问答。

### 2026-11-23最新完成：分片上传/查进度与5题文字问答脚本

M1.2的CPU准备已完成，下一M1.3先确认合作方新库容量及配置，再申请少量接口/5题问答；未发起任何新上传/API/GPU/训练。新增`common/s2g_partner_service.py`复用原Transport、严格ID/正文/顺序核对：独立Collection、每次一片、inserted=预期且skipped=0才继续；已知task中断后只GET查询，上传回执丢失停止对账、不重传。实际执行须精确包/地址/集合/操作批准，Full另查容量/英文设置与版本/截断/请求限制/保留删除/空正文策略；项目内集合锁，不改全局网络。

新增`19_llama_downstream_ablation/run_public_qa.py`：原SetR602＋原base Qwen Judge（pipeline_json、无LoRA），Llama仅提取/自由文字回答；复用原循环、完整Gap和来源包装，最多4轮/Top6、候选上限20。独立CPU模拟通过两轮Gap、文字答案及引用、长度异常保留分母、关键错误停止、false批准在网络/模型前拒绝。运行器不读offline答案；EM/F1在独立评分脚本中做。真实加载仍需另批，单卡batch1/BF16/SDPA/greedy，提取/回答7168/8192/1024，最多20次检索/65次生成/QA活动30分钟均为待批准草案，不自动执行或扩量。

三库各已保存`03_benchmark/<dataset>/public_llama_5qa_preparation_20261123_03/{plan.json,expected_ids.json,gpu_approval.json}`及`partner_{smoke,full}_service_preparation_20261123_02/`；所有批准false，地址offline.invalid仅CPU占位。准备时绑定原模型身份收据，实际执行前复算权重/Tokenizer及源码Hash；原SetR类型是llama，非qwen3。Hotpot问答计划01因CPU取错检查返回字段dataset停止、0调用，保留cpu_failure.json，02为首版CPU计划；补充实际请求前重新检查包Hash后，正式本地计划是03，旧版保留不执行。最终983项CPU检查通过，日志`03_benchmark/common/s2g_runtime_preparation_20261123_01/cpu_tests_02.log`；三套计划代码Hash、题目及9份批准false检查通过，冻结Baseline三文件Hash未变。README有准备/未来获批执行命令；不把模拟通过当真实Llama或QA收益。

### 2026-11-23最新完成：三库本地包验收＋文字答案评分＋Llama输入测长

用户要求下一步说人话、写明实际动作与是否占GPU；当前先补文字答案的CPU评分，再检查Llama能否装下输入。三套导出已全部结束：Hotpot53片、2Wiki4片、Trivia13片；旧自动验收在Trivia Query读取时因read_text().splitlines()把题内U+2028/U+0085误拆为记录而失败，实际7993题中3题含该字符，不是数据损坏。新增物理逐行read_jsonl并配套回归；未重导/修改任何原文、包或旧失败记录。新验收在`03_benchmark/common/s2g_partner_20261123_01/cpu_acceptance_repair_01/acceptance.json`，六包、60处真实来源、15份模拟响应→SetR消息、冻结三文件Hash全部通过；导出与等待进程已退出，不再监测。

新增`03_benchmark/common/score_open_qa.py`：复用固定官方S2G的EM/F1纯函数，评分只读offline标签；显式选s2g_csv/benchmark_aliases，未知/重复ID拒绝、缺失/报错/无效/弃答都计总分母，不截取或重写模型答案。三库各两套真实参考文件均成功读取，Trivia官方CSV因附带长文档超过默认128KiB，临时提高本进程读取限额后恢复，并有回归；仍只读取ID/答案用于评分。尚无新真实预测，不把单元测试当成绩。新增19目录check_public_budget.py，原Llama仅Tokenizer/无权重推理，3库×5题×3种六段组合×提取/回答=90份CPU输入，7K输入＋1K输出草案，原生8K；普通/偏长/极长组合分开记录，全原句Reasoner只是压力输入，不是真实提取结果。Hotpot/2Wiki极长组合超限，部分2Wiki/Trivia偏长Reasoner也超限；未截断、拆批或修改Prompt。正式8K处理策略需在真实检索/选句后确定。记录19/public_budget_20261123_01，最终全仓969项CPU检查通过，日志cpu_acceptance_repair_01/final_tests_02.log。

下一步直白表述：①确认合作方能装下三库并补分片上传/进度脚本（我方无GPU，未获新上传/API授权）；②新库就绪后少量检索检查；③明确输入处理与预算、另批5题GPU完整问答（原Qwen Judge＋SetR＋Llama提取/回答）；④小测通过后再定同题同预算Qwen/Llama配对范围及EM/F1口径，不自动全量。下方“仍在导出/等待”的段落均为历史状态。

### 2026-11-23最新：先整理S2G三库建库输入，再做原Judge＋合作方＋SetR＋Llama下游消融

覆盖下方“先Med短输入Smoke”的当前顺序：用户最新要求优先三套公开数据的建库/整理。新增`03_benchmark/common/prepare_s2g_partner.py`，严格复用已有corpus与独立validation Query，不重下载、不重切、不读取offline标签；标题＋换行＋原正文的固定表示须由后续BGE控制同用。Full按10万行分片，Smoke20段/5题，SQLite只做CPU ID/原文字节位置查找，不是向量索引；原语料ID与精确正文保留，document_id明确是语料段身份而非已验证Wikipedia文章身份。短引用与原文恢复后复用既有windows_client.normalize并生成Candidate/SourceRef，可接原SetR消息构造器；不是实际在线检索/GPU QA验收。

后台`artifacts/tmux/s2g_partner_export_20261123_01/`，exporter PID1892137，固定源码快照与Hash保留；本条写入时Hotpot 5233329段/7405题/53片、2Wiki398354段/12576题/4片均导出并逐条CPU检查通过；Trivia1207801段/7993题仍在生成，原始QA与corpus早已完整。结果`artifacts/data/exports/partner_rag/s2g_v1_20261123/<dataset>/{full,smoke}`。同socket的s2g_partner_cpu_acceptance每30秒只等本批CPU导出完成，随后一次执行`artifacts/runs/03_benchmark/common/s2g_partner_20261123_01/finalize.py`，检查六包、60条真实来源与15份模拟返回→SetR接口，再停止；不重试失败导出、不启动GPU或API。最新状态看`acceptance_status.json`，完整验收以该run的`acceptance.json`为准；不要仅凭本段历史进度判断仍在运行。

全仓960项CPU检查通过，3个冻结Baseline关键文件Hash不变。Hotpot94条空正文保留为仅原标题且body_empty=true，不冒充有正文支持；Full上传前该策略仍待确认。三库共6839484段，1024维float32仅原始向量约28.01GB，不能据此假定合作方容量够。容量/英文索引、Embedding版本/截断、调用限制与新上传仍未确认；无Milvus/本地向量索引、GPU、API、QA、训练或Push执行。原TempoMed上传器写死旧包数量，不能直接对新包运行；当前只有分片导入清单，真实分片执行器待外部确认后补接。各Benchmark新增ablation_plan.toml是计划、不是QA运行配置；公开答案/EM-F1入口、Trivia别名口径、SetR训练污染检查和8K预算仍需落实。Judge固定原Qwen base/pipeline_json，不装S2G LoRA；仅替换Extractor/Reasoner，不能分别归因两者的收益。

### 2026-11-23当前：已批准Llama下载/接口CPU准备，尚无新GPU批准

最终完成状态覆盖下方传输过程：Llama下载04及CPU终检已正常结束，13文件/16.07GB全Hash、291张量/8030261248参数/BF16、Tokenizer/8K均通过；记录`19_llama_downstream_ablation/model_download_20261123_04/model_validation.json`，模型目录见study.toml。独立study只登记魔搭公开分发本地可用，HF申请被拒事实保留；GPU/API开关均false。新`preparation_20261123_03/cpu_manifest.json`已读取真实三套Data Manifest，数据不再列为缺失，索引/合作方容量与上传/8K预算/新GPU批次仍待确认。

三套数据全部完成：Hotpot dev7405/语料5233329，2Wiki dev12576/语料398354，Trivia dev7993/语料1207801；后两套语料按锁定S2G源码的全split上下文并集整理。实际所有split的Query字段白名单、标签ID顺序一一对应、dev前1000唯一ID检查通过，记录`03_benchmark/common/s2g_data_20261123_01/final_queries_check.json`。未建任何检索索引/合作方新库、未调用GPU/QA/训练。950项CPU测试通过，新增模型/数据均未替换原Baseline资产。下一优先准备MedEvidence短输入、原Qwen Judge＋现SetR＋Llama两下游角色的有限GPU Smoke；范围/参数/显卡/预算明确后另获批准，不自动接全量。

用户最新顺序：优先合作方Retriever＋现有SetR＋**原Qwen Judge（base/pipeline_json）**＋Llama提取/回答，再补公开多跳对照。独立19目录已实现角色路由、8K守卫和已有医学assemble复用，不改正式Pipeline；S2G LoRA不装到Llama或本次Judge。全仓948项CPU检查通过，后续公开CDN路由新增1项/13项数据专项通过；真实Tokenizer的BOS/EOT、聊天模板和无双BOS检查通过。真实G2各前5题共73请求的CPU测长：Tempo提取2/10超7168，Health提取7/8、回答1/5超限（最大27190/41030），Med提取0/11、回答0/5超限。未生成新预测；接口模拟通过不等于GPU Pipeline已通过。长输入不截断，建议先Med短输入Smoke，后续长上下文/拆批取舍单独确认。

Llama固定13文件共16,069,769,266字节：下载01人为停止串行；02/03网络Timeout保留历史/断点。发现环境HTTP(S)代理均经127.0.0.1:18190；魔搭公开源直连HEAD和1MiB与本地前缀一致通过。当前04只对该下载客户端直连，不改全局网络，按128MiB明确Content-Range续传、4路/最终Hash；旧进度不重下。当前socket/log在`artifacts/tmux/llama_assets_20261123_04/`，状态`19_llama_downstream_ablation/model_download_20261123_04/status.json`。同socket的`llama_cpu_finalization`每30秒等04；完成后仅CPU全文件/张量头/Tokenizer核验，落盘同run的`model_validation.json`并停止，不衔接GPU/API。旧失败观察器已退出。

三套数据CPU任务已挂`artifacts/tmux/s2g_data_20261123_01/`：common/prepare_s2g_data.py all，现有benchmark_audit环境的PyArrow，不新装依赖。目录raw按数据集/revision，derived按数据集/s2g_v1_20261123。锁Hotpot HF1908d6af、Trivia HF0f7faf33、BEIR镜像a7e8bab2；2Wiki官方April7 zip 258968175字节，无发布方Hash，仅保留观测Hash/CRC。QA和全库共约3.89GB；Hotpot原BEIR zip主站不可达，采用BEIR作者HF全库镜像，不宣称与未取得zip逐字节相同。Hotpot全库首次HTTP在202193484字节提前结束，未被接收；单字节206检查证实可续传，已启动独立`s2g_hotpot_resume_20261123_02`，只补本数据集，原01继续2Wiki/Trivia。原01执行源码和Hash已在其tmux目录保存，后续CLI新增显式`--resume-partials`及边界/Hash检查；两套输出不覆盖。

Hotpot本地dev Parquet7405题/唯一ID7405已检，1题的官方Supporting Text无法对应，不能自动修为Gold；记录`artifacts/runs/03_benchmark/common/s2g_data_20261123_01/`，不影响答案评分，但该题支持事实定位完整性未确认。数据准备完成前不能标全套就绪；每题runtime问题文件不含答案/Supporting Facts/题目文档名单，标签只在offline。无合作方上传/检索、索引或GPU；大规模英文库容量/配置仍待合作方确认。

后续数据进展覆盖上面的下载队列：2Wiki已完成，derived/2wikimultihopqa/s2g_v1_20261123/manifest.json；train167454/dev12576/test12576（test无答案）、语料398354段，train/dev ID及题面不重合，train/test题面有1条重复，原样记录。Hotpot补传02因URLError停止；原数据01已完成2Wiki，在Trivia下载阶段被手动停止保留partial。HF原站直连超时、公开us.aws.cdn.hf.co直连HEAD200已证实，因此数据03只在本客户端对公开HF CDN直连，HF元数据仍用既有代理；未修改全局网络。当前`artifacts/tmux/s2g_data_direct_cdn_20261123_03/run.log`只续Hotpot/Trivia，2Wiki不重建。原执行源码/Hash保留，具体当前下载成败以日志/derived Manifest为准。

最新CPU数据结果：Hotpot也已完成，derived/hotpotqa/s2g_v1_20261123/manifest.json；train90447/dev7405、BEIR全库5233329段，94条原空正文保留，train/dev ID及题面无重合。Trivia在数据03继续下载（dev/test及前两片train已核对，其余进行中），不把partial当就绪。Llama下载04最后检查仍running，约5.72/16.07GB；下载及CPU终检会后台继续，未启动任何GPU任务。真实Pipeline Smoke尚未获批。

### 2026-11-23：Llama下游对照准备与魔搭公开分发核对

用户确认只替换Extractor＋Reasoner，Judge/SetR保留各组原配置；新G0/G1/G2分别对应历史G1/G2/G3，不重命名旧结果。独立准备目录`experiments/02_research/19_llama_downstream_ablation/`，多跳先Hotpot；合作方全Wikipedia语料容量、英文索引、调用限制及新上传授权未确认，不调用服务或上传。

用户反馈HF官方Llama-3-8B申请被拒，要求检查魔搭。`LLM-Research/Meta-Llama-3-8B-Instruct`有魔搭平台文档推荐；公开API列出的4个safetensors分片大小/SHA256与既定Meta HF revision `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`全部一致，权重合计16,060,556,376字节。8个小文件实际读取后大小/SHA256及HF Git blob均匹配；配置为原版Llama3、BF16、8192上下文。权重首片/tokenizer的无凭据HEAD均HTTP200，未读取权重正文；不能把目录元数据匹配当本地权重完整校验。仓库发布方为LLM-Research，不冒称Meta官方账号；平台许可证元数据为空，但实际LICENSE为Meta Llama 3 Community License，已保留。另存`modelscope_preflight_20261123_01`，旧403/CPU记录保留。当前无权重下载、GPU、QA/训练或合作方API；下载/推理未自动启动。后续需锁定文件清单并本地校验，8K预算的公平Qwen对照与具体Smoke另行明确。

### 2026-11-23最新：主线转为Multi-hop S2G，Phase 0完成后停止

用户决定优先HotpotQA官方S2G基线，再同模型/语料/预算插入SetR；2Wiki、TriviaQA随后，MuSiQue可选。独立[Phase 0检查报告](../reports/multihop_s2g_phase0_audit_2026-11-23.md)有资产清单、协议差异、指标/Trace缺项及七天Go/No-Go。已核对官方main与本地commit均a891e5652a8521e4ddbea1fa76771ff6819819e7，27文本blob和6项纯函数CPU断言通过；现有医学是Qwen适配、retriever-first，非官方Llama judge-first。正式QA数据、BM25索引、Llama-3.2-3B/发布LoRA权重及Llama-3-8B仍缺，当前不能直接开官方Smoke。

3258条历史最终结果无重复、9组计数一致、7333轮保留；历史名仍G1/G2/G3，用户新文案G0/G1/G2不据此重命名。SetR本地原复现/英文两版/中文checkpoint-602真实存在，静态旧README的“尚未训练”不作当前事实。医学Judge扩量、复杂Claim/Conflict、Tree/Graph与双数据集结构适配挂起，已有原件不改。EI2已获取txt/4454作者XML、Med固定20XML，适配仅草稿，无标准化/EDA验收，不继续原任务。

Tree离线建库保留，未来尝试qwen3.8-27b仅记录：本地同名目录模型卡如此命名，config为qwen3_5/ConditionalGeneration，未来先核对revision与环境，当前不替换或加载。外部S2G-finetune只读，已审核医疗候选和Checkpoint全保留，不修改那边的批准记录。本轮仅Markdown路线同步，无Pipeline代码改动、GPU/Teacher/训练/合作方API或大型下载，不自动提交。下一先确认官方资产获取及Hotpot协议，再实施独立入口、另批Smoke；下方旧GPU批准和队列均不自动恢复。

### 2026-11-21 Tree04最终直接交付验证：到此停止

2026-11-21 Tree04最终T2-Direct CPU验证完成：独立tree04_t2_direct_v1，正式run tree04_t2_direct_20261121_03；01缓存指纹读取CPU错误/02初版保留，03完整源路径与逐上下文缺失审计。复用原56Chunk、106临床行＋4图注、57向量组及16Query，新增BGE/Query编码、GPU/Qwen/API/SetR/QA/训练均0。三路48份4K对照，A/B32份与旧输出一致、16题行排序一致；2346原Chunk片段、772处行级上下文及原文脚注校验，161份历史Hash不变。C平均完整来源行PICO8.0/探针14.2，对比B2.0/2.2；预登记source hints全部交付为12/12及4/4，A/B各4/12及1/4，均不是医学Gold。门诊B已保8条条件/推荐，只缺topic_context；抗凝B/C均4提示，1种see before仍不完整（2重复位置）。新增20项、全仓927项CPU测试与离线HTML切换/草稿不升级Gold检查通过。最终INCONCLUSIVE：原文交付效率改善，医学必要性/独立可理解性未人工确认，Recall/临床错误率NA；冻结Tree主动扩大开发，保留T2/Direct资产，若研究者愿意仅人审现有4探针＋4固定PICO。不自动追加模型、数据、训练、全库或完整Pipeline，T3继续冻结。报告reports/t2_direct_comparison.md、reports/t2_final_decision.md。

### 2026-11-21 12:43：A/B两批已运行、验收并停止

2026-11-21 Tree04双路线GPU已完成：A在GPU0仅BGE编码129段、16Query×3方案×2预算共96份结果，worker51.32秒、编码0.59秒，allocated/reserved1.16/1.24GiB。B在GPU1完成4/4单行原Qwen4B无LoRA调用，4899输入/566输出、生成16.44秒、worker73.29秒，显存7.82/7.89GiB；JSON/Schema/ID均4/4，来源门控0/4：4主题误引C1而非T1，门诊行无据加重症、COVID住院行无据填uninfected，未被CPU修引用或删错后接收。无截断/OOM/超时，两批正常退出、批准false/closed、两卡0MiB/0%/无进程。A的4K来源提示全覆盖PICO4/12、探针1/4，与Flat相同；16K/20块时T2为12/12、4/4，Flat12/12、3/4，均为未人工确认的Source Proxy、非医学Recall。12PICO自匹配，T0仅旧标题控制；保守完整Unit含上下文，不能把未完整覆盖当无相关正文。907项CPU检查/100历史Hash通过。报告reports/tree04_parallel_smoke_results.md，正式run tree04_parallel_20261121_02/final_audit_01有逐行审核/成本/产物Hash。建议A先人工核查、不直接接QA；B暂冻语义标签，不扩106行、不组合A/B、不追加8B/新GPU/API/训练。

[结果报告](../reports/tree04_parallel_smoke_results.md)。历史CPU待批段落保留为过程记录，以本条为当前状态。

### 2026-11-21最新：A行级检索/B单行语义两支CPU就绪，均待新GPU批准

用户明确转为两条独立验证，不再延续旧双行6次批次。新代码`07/tree04_parallel_v1/`，正式结果`07/tree04_parallel_20261121_02/parallel_readiness.md`（preflight/01仅草稿）。A为106推荐行＋4原文图注回退→57精确去重向量输入，Document/真实章节/表格/行121节点118边、保留110原Unit和56Chunk全映射；16Query＝12原文PICO＋4编写探针。新Flat与行级索引均未编码，T0旧缓存仅用作同16题“冻结标题控制”；旧完整T0的5题另列，不能假装同协议。最终20原Chunk、4096/16384原文拼接Token预算；Gold未标，Recall/临床条件指标NA。候选页现为可审查原文与待检索状态，不是BGE结果。

B只选V2实际跑过的4行，每次1行；新Prompt/Schema省掉unknown字段清单，仅observed标签＋短ref，CPU恢复WHO ordinal标题和原文。旧失败4行回归仍如实拒收，不冒充新生成。既有字段集有限，无法表达自由Population/正向感染等缺项须归协议范围。单行、协议、标题上下文同时变，不作纯批大小因果消融；无约束解码依赖/实现，使用生成后校验。两个人工审核页、独立Manifest和gpu_approval=false均已准备。

903项CPU检查/27新增、100历史文件Hash、215/2346旧原文来源校验链复用、旧T0标题索引不能当Flat的负向身份验证通过。CPU准备约7.84秒、峰值RSS约1.11GiB（只Tokenizer/依赖，无权重），A结构约0.15秒。下一GPU预算A：原BGE-M3固定版129段、单空闲A100、batch8/BF16、8192上限，预计2—5分钟、硬限600秒；B：原Qwen4B无LoRA4次、batch1/BF16/SDPA/greedy、8K/10K/512、输入各1204/1220/1225/1250、总输出2048，预计3—6分钟/全局600秒/单次120秒。各自明确批准后再独立tmux，不抢资源；项目内advisory lock避免A/B同时选同一卡，不影响他人资源。当前新GPU/API0，不自动开始或组合两支、106行、全库、8B/QA/训练。

### 2026-11-21最新停止点：Tree T3 V2只执行2次，跨行串用嫌疑触发停止

GPU0实际03:47:53—03:48:32生成2次、4行次；第一次JSON语法错误（2行不能解析），第二次2行可解析但都被拒收。门诊WHO1–2的C1未写不吸氧，模型却把no_oxygen_therapy填入，邻行住院WHO3的C1才明确有该条件，保护层自动停止。只是有来源依据的串用嫌疑，不证明内部因果；仍见年龄/病程/风险等无据填值、unknown与observed冲突和主题未引T1。0有效接收、4行组完全未执行，一致性NA，不补剩余4次。

新结果`tree04_protocol_v2_20261121_02/qwen_smoke_01/smoke_results_reviewed.md`及`review_with_raw.html`（完整raw可展开），原自动汇总文件保留。4349输入/1440输出token、生成39.49秒、worker96.08秒；allocated8.02GiB/reserved8.28GiB。无OOM/截断/超时；03:48:34父进程CPU汇总后退出，批准false/closed、两卡归零。876项CPU检查、215输入源片段/2346原Chunk片段与56历史文件Hash通过，不能当医学指标。当前不建议完整106行，先讨论简化“仅有依据才填”的任务；无新的Prompt/GPU/8B/索引/检索/QA/API/训练授权。

### 2026-11-21 03:46：Tree T3 V2固定8行/6次已获批并启动

用户明确批准原Manifest固定8个Evidence Unit、2行×4次＋4行×2次，共6次/16行次，模型/预算/900秒硬限不改。`tree04_protocol_v2_20261121_02/gpu_approval.json`已绑定原Manifest及独立execution_manifest。原Schema/Prompt/解析器/校验器源码保持Hash；新增approved_smoke.py只加逐次reserved记录和截断/疑似跨行污染立即停止，compare_smoke.py做CPU成对对比及review.html。32相关检查、全仓876项CPU检查、215选中源片段和2346原Chunk片段回溯通过。03:46:26挂tmux `tree_protocol_v2_20261121_01`，03:46:56双卡0MiB/0%/无进程两次确认后启动唯一worker，worker仍会在权重身份校验后再次双次检查；日志`artifacts/tmux/tree_protocol_v2_20261121_01/run.log`。真实输出将写原准备包新`qwen_smoke_01`；本条启动不是完成。截断/跨行污染/OOM/超时/身份/I/O停止，不自动重启；CPU汇总后退出、关闭批准，不衔接106行/8B/新索引/检索/QA/API/训练。

### 2026-11-21最新：Tree T3精简协议CPU就绪，6次小测尚未批准

独立`07/tree04_semantic_protocol_v2/`复用V1原文恢复与Schema校验器；旧grouping.py、原输出和树均不改。结果为`07/tree04_protocol_v2_20261121_02/protocol_repair_audit.md`，preflight/01是较早CPU准备，不执行。字段专属枚举、短行内引用、三种缺失状态、WHO编号与体能状态分开；56份原始/历史文件Hash一致。旧44条全部有主题引用支持问题，41还有字段错放；23处拼写规范化后仍0新增可接收，旧8保持8；不能视为44条医学推理错误。52行成本样例约156token/行，较旧带缩进约省65.7%，只是序列化估计。869项CPU测试（25新增）通过；默认run_smoke只查CPU，--execute在批准false时于加载模型前拒绝。

新方案同8条不同推荐，2行×4次与4行×2次，共6次/16行次；原Qwen无LoRA、任一严格空闲A100、batch1/BF16/SDPA/greedy，16K输入/20K上下文，输出1024/2048，每行固定512，总输出8192；实际输入14822/最长3062。预计5—10分钟、活动硬上限15分钟；等卡/权重检查另计。仅计划，无新GPU/API/Embedding/SetR/QA/训练；gpu_approval=false且绑定Manifest，不复用14次旧授权、不自动衔接106条。下一先明确批准6次批次，实测后人工审核主题/条件与成本，再讨论完整T3。WHO/ECOG体能状态在真实8条中没有明确实例，只由模拟CPU测试覆盖。

### 2026-11-21最新停止点：Tree主题/条件小测达到20分钟，先修协议再讨论重跑

03:15:08第12次生成触发`run_smoke.py:66–67`的1200秒SIGALRM，launcher已退出，不是OOM或API断连（本批API0）。11次返回，其中4次4096token截断；第12次中断且raw=null，第13/14次未启动。84行诊断中8条source_reference_valid_semantics_pending、41 rejected、3 needs_review、32 batch_format_error；剩余22＝8超时＋14未启动。两卡显存0、利用率0、无进程，批准已false/closed。8条只是接口/来源通过，医学Gold0。累计已完成输出40156token，生成尝试1195.07秒，已保存allocated峰值8.81GiB，reserved和中断调用输出token未保存记NA。

只做CPU回放，`.../tree04_semantic_audit_v1_20261121_01/qwen_smoke_01/cpu_replay_01/`保存8条accepted_facets、106条状态、部分主题组和replay_manifest；旧raw及CPU/T0/BioC Hash不变，模型/API新增0。确认共享Schema/global value enum未表达dimension→values配对，但custom Validator检查配对；实际call2首条过Schema却违反两项配对。模型还输出hospitalised（只允许hospitalized）、unknown字符串（协议要求省略），及引用C1—C6却未引用真正支持主题的topic_context。输出主要冗长，已保存11次输出没有重复unit_id；不能简单归因医学能力或靠重复惩罚解决。原5—15分钟估计偏低。下一建议先CPU修字段/枚举协议和精简引用，再设计缩至每次2—4行的有限对照；未实施新Prompt或运行GPU，新增批次仍需明确批准。

### 2026-11-21最新：14次Tree主题/条件Qwen Smoke已获批，tmux启动等卡

用户明确“批准这14次调用，空卡后运行”。`artifacts/tmux/tree_semantic_qwen_20261121_01/launch.py`已在同名tmux启动，socket同名前缀在artifacts/tmux，日志run.log、父PID run.pid；严格双次0MiB/0%/无进程等任一卡，不抢资源、不自动重试。CPU包`07/tree04_semantic_audit_v1_20261121_01`的gpu_approval已绑定清单放行，仅106行/14次原Qwen无LoRA主题与条件生成，单卡batch1/BF16/SDPA/greedy、16K/20K/4K、活动≤20分钟。真实结果保存到CPU包内新`qwen_smoke_01`，原CPU文件/源码/Tree04/BioC Hash保护。启动与实际进展看run.log和qwen_smoke_01/status.json；不能把后台启动当完成。结束关闭批准；不追加编码/检索/API/QA/训练。后续按用户指令验收，不持续轮询。

### 2026-11-21最新：Tree04根因审计与T2/T3 CPU候选交付，等有限GPU批准及人工证据

用户附件任务已完成不依赖新模型/人工Gold的阶段。代码`07/tree04_semantic_audit_v1/`，正式完整结果`artifacts/runs/02_research/07_treerag_reproduction/tree04_semantic_audit_v1_20261121_01/`；旧11-20的01只是Phase0草稿，原样保留。根因报告确认25组/5检索Trace全链重放、工程错位0，T1不改行为；旧19组仍是助手语义审查，不是人工错误率。T2有106条推荐行（53种不同正文）＋4导航图注，56/56块来源可回溯，104处rowspan继承，1640行级来源片段/2384反链与原2346片段校验通过；表头/栏目标题不当推荐。T3有限字面规则候选恰好25组，10块可关联多个组；此25与旧25不是同一统计单位，不能比较“正确组数”。6块有同一条件维度不同显式取值，不能与19组相加或当因果归因。

`root_cause_report.md`、`decision_report.md`、100行对比CSV、`evidence_units.jsonl`、`retrieval_smoke_metrics.json`及`review_v2.html`已生成。16条待审核Query含12条真实文献PICO问题、4条显式标为编写的条件探针，候选目标都非Gold；语义准确率/Recall仍NA。全仓844项CPU测试＋真实来源/HTML/Hash验收通过，原04/BioC/Baseline未改，GPU/API0次。新14次Qwen主题/条件任务已保存`model_jobs.jsonl`及共享Schema，原4B无LoRA、106行、每批≤8，实际输入4803/4820/4904/4829/4653/4810/4853/4926/4879/2693/5891/5743/5624/4466 token。预案单空闲A100、batch1/BF16/SDPA/greedy、16K/20K/4K、活动≤20分钟；gpu_approval=false。运行入口`run_smoke.py`先校验批准和Hash、两次30秒0MiB/0%/无进程，再仅生成主题/条件；不编码/重排/检索/SetR/QA或训练。下阶段先真实小测和人工目标证据确认，再单独设计同预算检索对照，不扩库。

### 2026-11-20最新决策：允许一个Chunk关联多个主题，先用具体例子设计

用户明确原Chunk无需单主题，可进入多个聚类。后续语义分组不再强制唯一主题；现有TreeIndex仍为单父节点，尚未实现新协议，不直接放宽旧校验或追改04。原文/ID/版本保持，最终候选按Chunk ID去重≤20。具体例子：37088423/group_2位置6的原表Row8为发病>7天，Row9为儿童<12，允许分别关联并引用各自行，不得合成“>7天儿童”；位置4排除鼻咽/唾液却挂鼻咽标题，属标题错配；33068941/group_3第2组位置3—9混门诊/住院不吸氧/住院吸氧，属层级与成员条件问题，多归属不会自动修复。25组的6组仅未见明显就地错配，其中4组是单块图注；不作6/25医学准确率。CPU复核原04/3BioC/旧审查Hash通过；没有运行模型、改索引或新增报告。下一具体表示、两阶段Prompt及GPU范围仍待设计/批准。

### 2026-11-20最新：Tree内容审查发现标题/条件错配，先不扩大建库

用户授权内容检查，仅CPU完成。25组中6未见明显就地错配、19需处理/复查，详见plan2.1.15.5及07/content_audit_20261120_01；这不是人工Gold。实际有鼻咽标题贴到“鼻咽/唾液之外”原句、门诊标题混住院/吸氧块等。原始BioC有3张同ID/同XML重复表，56块仅30种正文，Top20仅10—15种；26对同正文中21对标题不同。2346来源片段、41引文及所有原文件Hash通过，33相关CPU检查通过；新增独立content_audit.py，无GPU/API/原文修改。下一按真实表来源整理任务及“边界/组内起标题分开”仅为建议，等待用户确认策略；不自动去重、改Chunk、重跑或扩全库。

### 2026-11-20样本整理：只读查看页已生成，下一机制尚待确认

`07/content_audit.py --review-audit`可将旧审查整理为独立HTML；`artifacts/runs/02_research/07_treerag_reproduction/sample_review_20261120_01/review.html`保留56块/25组、完整正文/原始表格行/XML映射/重复关系，30种正文仅作登记，未删除或合并。56块及25组页面锚点/内部链接、原04/3个BioC/旧审查Hash和33相关CPU检查通过，无GPU/API。用户提出“Qwen先标题→人工审→Qwen再分组”，已讨论可行性：标题必须与具体Chunk/原句绑定，第二阶段仍读原文并保持相邻顺序；不能只审一个流畅目录或把人工修正收益当纯自动建树收益。这是待选择的小测方案，未实现新Prompt/索引或启动新GPU；此前“先边界后标题”也仅是备选建议。

### 2026-11-20最新：Tree04技术试跑通过，GPU已关闭

22:11:02正常结束，原Qwen4B无LoRA/GPU0共3分组＋5意图8次，均自然停止。3组边界及CPU展开通过，56块唯一完整归25组，独立BGE56×1024索引回读通过；5题各Top20，前2题扩展26/33，其余20，共119重排对。真实输出CPU重放、100候选ID/原文/来源/分数/排序/SetR消息、旧03及输入/源码Hash通过。31,338输入/565输出、生成18.51秒、活动32.44秒，Qwen allocated10.60GiB/reserved12.22GiB、检索allocated2.14GiB。两卡显存/利用率0、gpu_approved=false。无SetR/QA/API/训练，不计算准确率，不把结构通过当医学分组正确或全库稳定。结果在07/small_library_20261120_04。下一CPU检查分组/标题内容，再按plan推进完整文献及端口；不自动追加GPU或新机制。

### 2026-11-20 22:09：04已获批，原Qwen4B＋CPU边界展开试跑

用户明确“批准本批04小库试跑”，原56块/5题/模型/预算不变；3分组＋5意图≤8次、BGE56＋5、重排≤280对、最终20，单张严格空闲A100。22:09:36启动tmux `tree_small_library_20261120_04`，父PID1734175，日志同名目录run.log；启动确认校验身份/空卡中，尚无通过结论。04 Manifest/816项CPU与280对最长912 token通过。只测试boundaries_v1分工，不装或启用硬约束解码、不自动自修复；无SetR/QA/API/训练或全库。旧03全部文件Hash保护；错误停止不自动重试、结束关闭批准。新研究建议在聊天讨论，不自动加入本批或重开Claim/医疗微调。

### 2026-11-20最新：边界接口04仅CPU准备完成

用户同意改为边界输出。07/tree_index.py新增共享动态边界Schema/Prompt及确定性展开，pilot.py显式区分boundaries_v1与旧positions_v1；严格检查每个结束位置递增、在范围内且最后等于N，再调用原GROUP_SCHEMA/tree.grouped，不猜测、重排或补尾。04为原56块/5题CPU包，原文/节点/Query Hash同03；分组输入1000/13897/14442 token。30项相关、全仓816项CPU检查通过；gpu_approval=false、未运行新GPU，也未改旧02/03。下一需本批真实Smoke批准。论文3.1.1及图10已看：LLM负责原文按段落分块、层级标题/编号，程序建索引；本项目固定Chunk和CPU边界展开是适配，不称严格复现。

### 2026-11-20最新停止点：Tree小库03仍在第3组失败

03于21:37:26停止；前两组合法，第3组4个标题重复覆盖26块，共100次位置引用。Prompt加强没有解决唯一分组，Validator正常拒收；不是OOM或超长。仅3次原Qwen生成，29,771输入/541输出、生成18.19秒、allocated10.65GiB；意图/BGE编码/重排/SetR均未运行。两卡已0MiB/0%、批准false、旧02的12文件Hash不变。当前只检查并汇报，不自动再GPU重试。分界点接口＋CPU展开是待用户确认的建议，尚未修改；优先保留SetR，前级重排消融后续讨论。

### 2026-11-20 21:36：Tree小库03修复后重跑已挂tmux

02下载成功，但3次分组中第3次重复4、漏7/8/9/11/12并改序，15:52停止；没有OOM/超长或编码/检索结果，旧12文件不变。用户要求“修复重跑／继续任务”，已强化连续分区Prompt、增加精确错误明细及日志；Validator不放宽，未自动补编号。24项相关、全仓810项CPU检查和旧输出重放通过。03保持原56块/5题、原Qwen无LoRA/BGE/固定reranker与预算，3分组＋5意图≤8次，单张严格空闲A100；无SetR/QA/API/训练。已有权重不重下载，最大预检Query/Chunk对912 token。21:36:09启动tmux `tree_small_library_20261120_03`，父PID1731172，日志`artifacts/tmux/tree_small_library_20261120_03/run.log`；结果在`artifacts/runs/02_research/07_treerag_reproduction/small_library_20261120_03/`。启动确认正在身份/空卡检查，不能当作已完成。错误停止不自动再试，结束关闭批准。按用户后续指令检查，不自动追加GPU。

### 2026-11-20最新：先TreeRAG，已整理到可替换合作方的章节计划

用户要求先从Tree入手。唯一队列在plan 2.1.15.4—.12：模型/预算确认→真实小样本建树→独立Embedding/意图/重排→Tree专用Pipeline端口与小库QA→557篇全库建树/编码→全库5—10题多轮Smoke→获批721题。现有TreeRetriever只有CPU端口；正式real_ports只支持bge/partner，ModelPorts读取encoder.spec，不能直接改backend字符串冒充已接入。Tree不需要Neo4j；图和算法先挂起，已有材料不动。Tempo验收后再决定扩另两Benchmark或转图。本轮只改计划，未选模型、下载、运行GPU/API或改变冻结结果。

### 2026-11-20最新主线：暂缓算法，先树/图工程

用户要求先补树/图模块；Claim V4.1、Conflict机制及28题审核暂挂，旧报告不改。图首版已明确与Tree一样仅使用既有Benchmark语料，不加MedC-K/UMLS。07新增tree_index.py（原章节树、分组Schema、index_text、加载/检查/遍历）与retrieve.py（显式种子/意图/重排依赖，至多20个原Chunk）；08新增source_ledger.py，复用06来源Adapter，图Unit必须能还原真实Chunk/Quote/Span。

纯CPU已为TempoMed恢复557根/35,906叶/70,506节点，6,969节只有metadata_path_only，未伪造标题位置。07/native_structure_20261120_01保存nodes/manifest及3篇分组输入预览；未做LLM建树或Embedding。08/source_catalog_20261120_01分3Benchmark保存来源目录：35,906/12,905/2,709块，医学图节点/边仍0。原语料Hash不变；无GPU/API/数据库写入或训练。下一按plan 2.1.15.4确认建库模型、Embedding/重排器与小样本预算，再排2.1.16独立图建库；不自动放行真实任务。

17项新增、全仓803项CPU测试通过；原章节树回读/Hash检查通过。3篇分组预览为全文16/51/119块中的一个章节组4/26/26块，不是全文LLM建树。MedGraph固定206文件/188份Python语法检查通过；实际图模型/数据库/重排器仍未确定。

### 2026-11-20：2.3.4.8 G2 Extractor归因CPU完成，Claim V4.1暂停

新增18_extractor_failure_attribution，只读freeze_20261118_02的G2最终版本：Tempo574/721、Health68/81、Med142/284；302未答对＝291有效错答＋7无效＋4E。840轮、45,204输入句、2,817历史调用消息检查；838条Judge/298条回答记录视图对应，其中1 Judge/3回答超长未生成，mapping error0。复现旧22条来源级预警14/3/5；另Health2＋Med35只摘了部分已选关联来源，不能直接判Extractor关键证据漏检。可用累计视图没有发现已摘原句丢失。human Gold0，302题医学证据归因未知，漏检率NA；28题人工复查待做。qid3第二篇S22/S25确在Selected中未摘，idx7新版动作原句未留，topic38关联来源多为目录标题，三者不可合并成同一医学结论。

结果`artifacts/runs/02_research/18_extractor_failure_attribution/audit_20261120_01/`：302题逐轮JSONL、28题优先JSONL、manifest及CPU验收。报告`reports/extractor_failure_attribution_audit.md`。786项CPU测试通过；不改G2、V4.1、旧人工模板及预测，未GPU/API/训练。下一2.3.4.9先人工确认必要结果/条件和最早断点，再讨论轻量结构＋原文回查与Claim-first的同输入对照，不自动接Conflict Analyzer。

### 2026-11-19：2.3.4.7 V4.1两次B结束，CPU恢复汇总，仍0Claim

新`experiments/02_research/17_claim_v41_ledger_gate/`；03结果`artifacts/runs/02_research/17_claim_v41_ledger_gate/qid3_20261119_03/`，最终交付在其**cpu_finalization_01/**，根目录同名账本是原CPU草稿。01/02仅CPU预检保留。冻结V4全部4个A Result（包括S19），原26句；A不重跑。用户批准2次B，GPU0原Qwen无LoRA、batch1/BF16/SDPA/greedy、16K/20K/4K，实际输入1821/1814、输出376/466，生成23.61秒、allocated7.94GiB，reserved未落盘NA。两个自然结束，4个Result全返回；40字段缺失、2字段重复登记、2个literal links不合格，0组装/接收。S10能解释医生/患者区别却自行按问题相关性不关联；不能由此证明跨句条件推理能力不足。S19方法误识别/SRT遗漏继承冻结A，只做离线诊断。

两次生成保存后，汇总以新建模式写原CPU草稿路径触发FileExistsError，状态critical_stopped/原始输出/源码快照保留，GPU已释放、批准false。没有GPU重启；新增`finalize_cpu.py`仅CPU原始输出重放，在新cpu_finalization_01恢复4行Ledger、8行阶段、66行字段和组装检查；原草稿不覆盖。运行后仅修prepare的草稿目录为cpu_preflight，未改Prompt/生成/Parser/Validator；恢复核对原源码归档，AST只允许prepare变化。39项相关CPU检查、全仓774项及247历史文件Hash通过。只读检查运行03/verify_completed.py，不重跑GPU或恢复入口。报告`reports/claim_v41_ledger_gate_audit.md`含原V4对照、4条真实B解释、全部失败分类与成本。医学Recall/F1仍NA，无Judge/API/训练/G2改动。

下一2.3.4.8仅CPU明确“已发现结果全保留”和“逐字段关联”的职责/最小接口，再讨论小批人工审核；不自动再加Prompt版本GPU、Conflict Analyzer或医疗LoRA。显式unknown不等于文献未报告，漏写不能自动填unknown；已见剂量/随访词面线索时阻止以未知跳过，其余字段仍需人工医学检查。

### 2026-11-19：2.3.4.6 Claim V4 A2/B2已完成，0接收，批准关闭

新`experiments/02_research/16_claim_v4_decoupled/`，结果`artifacts/runs/02_research/16_claim_v4_decoupled/qid3_20261119_01/`。用户批准A2＋条件满足B≤2，GPU0实际4次。Registry固定qid3两块26句；A提4条、全部短Schema/ID通过，来源初看排除S19方法定义，S9患者/S10医生/S22汇总共3项进入B，不改模型分类、人工作为Gold仍0。B2条JSON可解析，却缺dosage/guideline_version必填项，0组装/0接收；另对已填字段只读扫描：15字面字段7匹配/8不匹配，不是8个医学错误且不自动修复。第一篇医生结果在A→B丢失，SRT未独立定位；S9/S22已入输出但未进入有效Claim，S25未引用。报告`reports/claim_v4_decoupled_results.md`已写真实结果、拒收与语义边界。

实际A输入931/931、B2095/2044，共6001输入/733输出token、生成21.19秒；A/B活动52.76/66.02秒（含各30秒空卡检查），allocated8.00GiB/reserved8.16GiB。22:50:34开始A、22:53:28完成B，两卡归零、`gpu_approval=false`。原Qwen无LoRA，batch1/BF16/SDPA/greedy；A8K/10K/1K、B16K/20K/4K。四次自然结束，无长度/OOM/断线；未追加调用或Judge/API/训练。最终命题为CPU字段记录串，模型不生成Quote/偏移；13原Schema不变、没有约束解码，语义枚举合法不等于医学正确。735项CPU检查、4次实际响应重放与204旧文件Hash通过；只读复核运行本批`verify_completed.py`，不要重跑`--finish`覆盖派生结果。原G2/V2/V3/72题/人工文件不改。下一2.3.4.7仅CPU协议设计与人工语义复核，新GPU另批，不自动Conflict Analyzer/专用模型/LoRA。

### 2026-11-19：2.3.4.5 Claim V3完整26句已生成，仍接收0；重点是结果测量者混淆

新`experiments/02_research/15_claim_v3_smoke/run.py`原样复用13 Schema/Validator，完整两篇各13句、旧Span与块内字符位置不变。格式说明/unknown/类型/枚举均读取共享Schema；虚构偏头痛Few-shot通过共享出处检查，不含qid3诊断结果。用户批准“本批V3两次生成”，GPU0实际2次、22:09:18—22:10:52（Asia/Shanghai），无LoRA、batch1/BF16/SDPA/greedy、16K/20K/4K，完成自动关闭gpu_approval.json并释放显存，不追加。

结果`artifacts/runs/02_research/15_claim_v3_smoke/qid3_20261119_01`：第一篇JSON语法坏（原始候选NA，不修JSON猜数量）；第二篇1条Schema通过，但8处field anchors不在该Claim来源清单中，出处未过。第二篇原句23是clinician结果，生成改成participant，存在真实Outcome串线。第9/22/25句均已提供，第9句原始文字有提及但Quote改写，22/25未引用；最终接收0，不能进入Conflict Analyzer。报告`reports/claim_v3_smoke_results.md`含原文/命题对照、成本与NA说明；per_claim_checks仅1条可解析项，cpu_diagnostics保留语义观察，accepted_claims为空。无新Judge/检索/API/训练/X3。

实际输入11073、输出3147 token，生成85.53秒，总137.97秒，allocated8.74GiB/reserved9.11GiB；均自然结束、不超上限。比V2输入+21.35%，但调用4→2、输出减少，不能把更快当质量收益。712项CPU检查、两条真实共享Validator重放与183旧文件Hash通过。静态配置与Manifest不因批准变化而修改，本批批准绑定Manifest、开始即独占锁、结束false。CPU验收入口已执行；验收文件只首次生成，不重新覆盖完成的输出；只读复核依原始调用/共享Validator及completion_manifest。下一2.3.4.6先设计可检查的“结果句—测量者—上下文”步骤；修改接口或增加GPU均另行确认，不把V3输入+Prompt双变化当纯Claim方法消融。

### 2026-11-19：2.3.4.4 Claim V2四次生成完成，接收0；GPU已关闭

用户批准“修复后同4窗口重启”，新`14_claim_v2_smoke/qid3_20261119_03`在GPU0完成4次原Qwen无LoRA生成（20:54:34—20:57:16，Asia/Shanghai），不再追加。7条候选均Schema通过，5条出处通过，0条字段支持通过；2条引用清单不一致、5条字段逐字依据不合格，不能把拒收都称为医学幻觉。旧四窗口只含13/26句，第9/25句未提供，第22句在原始输出却因字段不合格未接收；这限制了关键证据完整性检查。Judge CPU为no_valid_evidence、messages/payload为空，无Judge/Selector/API/训练。总207.39秒，生成154.69秒，9125/5718输入/输出token，allocated8.23GiB、reserved8.35GiB；两卡显存已归零，当前批准false。

报告`reports/claim_v2_smoke_results.md`已更新逐窗表、新旧对照、7条拒收类别和语义例子。原始4行model_calls、7行per_claim_checks、空accepted_claims及Judge CPU请求均在03；运行配置另存execution_config.toml、源码快照保留。697项CPU检查和实际4条输出复算通过，165项旧包指纹不变；01失败与02 CPU包不改。当前活动配置只有批准开关关闭这一有意变化，不能拿它当运行时配置；关闭后只读复算命令在14 README。下一2.3.4.5先CPU检查窗口覆盖、引用清单和Outcome拆分，不能自动开新GPU、X3、Conflict Analyzer或72题。

### 2026-11-19：2.3.4.4 Claim V2生成前错误；CPU修复完成，等待同范围重启批准

新入口`experiments/02_research/14_claim_v2_smoke`，原qid3两篇/26句素材、原4窗口，无LoRA，最多4次Builder；复用13共享Schema/Prompt/逐条校验。首次`qid3_20261119_01`在18:12:33因JSONL迭代器被调用len而停止，已加载模型但0次生成，完整旧快照和日志保留。修复为显式列表，补真实JSONL读写回归；02为CPU准备包，697项检查通过，四次Prompt2334/2151/2338/2302 token，165项旧包Hash通过。两卡已释放，gpu_approved=false；按AGENTS.md修复后新增GPU批次仍先批准，已询问同范围重启，未自动重试。

报告`reports/claim_v2_smoke_results.md`明确V2结果尚为NA，不是生成0条Claim。获批后应新建独立run与源码快照，不改01/02；单张严格空闲A100、batch1/BF16/SDPA/greedy、16K/20K/4K、最多4次、硬上限20分钟。无Selector/Judge GPU/API/训练，Judge仅从当前有效Claim重建CPU输入；接收数不当作医学准确率。下一2.3.4.5为Outcome/结果方向人工检查和Conflict Analyzer进入条件，不能擅自扩展。

### 2026-11-19：2.3.4.3预选检查与X2接口CPU修复完成

候选12句真实源码与32781条原分数已复算，72题原顺序全部复现；独立补充828条原12外候选，未判Gold。历史11次输出逐Claim接收后，X2由0恢复1条可溯源Silver（SRT客观量表，不能代替题目患者自报结果）；其余格式/ID/JSON/字段依据错误保留，不自动修复。J2空集合返回no_valid_evidence，有Claim时从当前原文重建标题/日期/来源。686项CPU测试、独立页面导出导入与旧包Hash通过；新GPU/API/训练0，医学指标NA。

代码`experiments/02_research/13_preselection_x2_repair`；当前结果`artifacts/runs/02_research/13_preselection_x2_repair/cpu_repair_20261119_02`，01为首次CPU预检保留不用。报告：`reports/preselection_mechanism_audit.md`、`claim_schema_interface_audit.md`、`x2_repair_results.md`、`human_annotation_guidance.md`。新阅读副本不改旧HTML/人工记录，仍仅原15页；补充列表覆盖72题。`audit.py --check`可只读复算；新Prompt四窗口最大2150token，尚未新增GPU验证。下一2.3.4.4：先人工确认Outcome/比较条件，再决定固定输入有限GPU；开关false，不自动执行。

### 2026-11-19：qid3本批11次调用完成；先修接口，暂无算法效果结论

当前2.3.4.2完成。qid3固定输入Smoke已结束：GPU0、原Qwen无LoRA、11次生成共247.46秒，峰值allocated8.32GiB，结束后显存归零；无API/训练。X1仍只选原句9；X0/X1 Builder和四个X2窗口都未整体通过严格接收，X2空Claim，不能计提取成功或有效J2证据对照。CPU逐条检查窗口1有1条可单独通过，但未回填给Judge。J0_control充分→J1不充分，仅证实Prompt改变决策，医学依据和Gap仍待人工确认。J2为空证据且继承旧来源元数据，明确标不适用。原72包和G2不改；本批GPU开关已关闭，不追加调用或X3。

结果在`artifacts/runs/02_research/12_multispan_review_pilot/pilot_20261119_01/gpu_smoke_01/`，保留原调用/结果、运行源码快照、approval与acceptance；初始CPU交付Manifest不覆盖。四份报告已按实际结果更新。下一2.3.4.3：收集人工意见，准备逐Claim拒收/字段引用/空集合及来源同步的CPU改进；新的GPU需另批，不训练、不用测试题作训练。

### 2026-11-19：12题审核工作台与Multi-span/Judge CPU准备完成，GPU待本批批准

当前2.3.4.1；新目录`experiments/02_research/12_multispan_review_pilot`，结果`artifacts/runs/02_research/12_multispan_review_pilot/pilot_20261119_01`。从原队列每套取4题（原72身份不改），再独立放Tempo5/Med3/Health117作诊断；共15页。人工工作台在结果的`annotation/review_pilot/index.html`，单文件约30MB，下载Windows可直接打开，默认隐藏答案，支持展开全部候选/Chunk、修改字段、多Span与拆Claim、关系/充分性审核、JSONL导出导入。旁边有pending模板、15份阅读卡和检查/合并薄入口；共用reviews.py保留原意见与分歧，两人意见也不自动Gold，须显式人工裁决；pending项不能随已审核条目升级。

新增40项/全仓642项CPU测试通过（含现有jsdom的隐藏答案、编辑/导出/导入往返）；原72交付108份文件/14源码Hash与冻结279源文件/11派生文件均通过。预选风险：41/72题有否定/不确定词面候选却未进原12句，44题回填后同篇超过3句；均非医学遗漏率。候选记忆155轮/3100条，relevant_claim_extracted=null，候选不算已核验Claim，不做Rank Fusion。新的多Span需区分共同需要与等价替代，不能直接写入旧supports而虚增Recall。

qid3固定G2第1轮2篇/2块/26句；原Extractor仅1句/43原文token。已准备X0新Builder、X1上下文提取+Builder、X2四窗口Claim+选择，以及J0_control/J1/J2；J0_history原调用保留，J0_control与J1同输入仅改Prompt，J2证据与格式都变。统一引用1024 token，不截断。prepared_model_inputs.jsonl与gpu_plan.json只读CPU测长，尚无新模型输出。GPU计划：原Qwen3-4B无LoRA、任意一张严格空闲A100、BF16/SDPA/greedy/batch1，最多11次生成，预计5—15分钟、硬上限30分钟；Builder16K/20K/4K，X1/Judge32K/36K/1K。当前gpu_approved=false，需明确批准后才执行；不含Health额外GPU、X3、API、训练或Full。关键错误停止不自动重启。

本轮报告在`reports/human_annotation_pilot.md`、`multispan_claim_extraction.md`、`judge_grounding_pilot.md`、`pipeline_failure_map.md`。所有人工语义仍pending、Gold0；先交审核者JSONL，再检查/合并/裁决。尚未授权新GPU，原G2/72包/历史QA不改，无提交或推送。

### 2026-11-18：72题Silver与Evidence State旁路完成，下一2.3.4人工复核

本次任务附件明确授权单张空闲A100、累计4 GPU小时做预标注。两次尝试共73.7分钟，已结束并释放显存；不再启动模型/API/训练。原72题每套24题，候选32781句，独立Pool B新增4550句（是否关键未知）；822条Claim候选/994处Quote位置均映射，71条待复核关系。608条Claim至少有字段不满足本句字面约束，置未知并保留原输出；57次关系输入含拒收建议，全部关系仅供复核，不能作Gold或停止依据。完整性72题均未知，无新增医学Gold或QA成绩。

代码：[11_medical_evidence_state](../experiments/02_research/11_medical_evidence_state/README.md)；结果`artifacts/runs/02_research/11_medical_evidence_state/silver_replay_20261118_01`。原72题G2共150轮，加Tempo5/Med3额外5轮，双模式共310条快照；Health117本就在72题。Observed只用当时累计证据，Enriched仅加当前SetR块内最多24句，标posthoc；不从离线Pool B注入。`state_input_views.jsonl`是每轮当时版本，未来Judge适配用它，不能用含后续支持位置的结束Claim总表回填早期输入。`state_events.jsonl`记新增/未解决/未保留，`silver_provenance_links.jsonl`连接822条Claim与实际模型调用及原语料行Hash。Med211第3轮累计视图缺失明确标记，沿用上轮已见证据。

602项全仓CPU测试通过；实际307次模型输入、310条快照/逐轮输入及冻结包279源文件/11派生文件Hash检查通过，原Baseline/模板/Trace保持不变。MedEvidence固定329篇中254篇的fulltext与abstract文本相同，另外75篇也未保证完整全文。新报告：[72题检查](../reports/72_questions_evidence_audit.md)、[State说明](../reports/evidence_state_v1.md)、[三例回放](../reports/trace_replay_cases.md)；72份`review_cards/`和`review_queue.jsonl`待人工确认。下一步先复核高优先案例的比较条件与正反证据保留，再讨论Extractor/Claim、Judge或查询中的单因素接入；测试题/答案禁止转训练，尚未授权新在线消融。

### 2026-11-18：G2/G3同题退化统计及SetR排序接口，2.3.2完成

只读冻结02，新增`evidence_audit_v1/paired_diagnosis.py`、`setr_ranking.py`及17项手算/边界测试；全仓567项CPU检查通过。独立结果`artifacts/runs/03_benchmark/evidence_audit_v1/g2_g3_diagnosis_20261118_01`，报告第9—10节简表。33题由G2正确变未对、18反向改善，净−15；退化Tempo16/Health6/Med11，分为21题仍不充分跑满、8题判充分后未对、4工程无效。8题只有6题比G2早停，21题中的17题G2也跑满，不能将计数当已证实因果归因。21题G3有17题Gap逐字重复、18题末轮无新Chunk、14题末轮无新原句位置。

3462次原始不充分JSON与实际Gap逐项一致，0处裁剪；G3的1653次全单Gap，平均description总词数16—19，G2约119—188/2.4—3.5项。只读官方train/validation原文件，不充分2000/200也全单Gap；这是训练分布线索，不证明短Gap必然差。Tempo130两组最终相同3句，20%阈值和330/1500=22%已给出，G3仍反复索要阈值并答错；Reasoner的selection_history不同，不能称相同完整输入的纯推理对照。Health40第一轮已见支持与相反综述句却判充分；Med275比较组不匹配且Gap泛泛要视力数值。建议独立医疗监督覆盖已满足/真正缺失、计算/适用条件、精确PICO及单项/多项Gap、冲突/条件差异；尚未批准训练方向、配比或GPU。

SetR排序对象为本轮文段/文档，不给每个证据句加优先级。`ranking_template(turn)`、`evaluate_setr_ranking(turn, annotation, k=5)`支持固定已选集合nDCG/MRR、全候选池选择＋顺序、严格两两优先关系/双项保留率。原题/轮次/Query Hash/候选顺序绑定，null未知、显式等价组、Gold双人复查；不补未选项到末尾，无序输出不评分，缺Gold保持NA。来源排序代理已有9组独立诊断，不能代替医学Rank标签或跨组因果对照。新Schema和一份真实轮次空表在上述结果目录，不改冻结72题包。下一2.3.3人工筛查与独立医疗监督方案讨论；保持7无效停止，无GPU/API/训练/上传/提交。

### 2026-11-18：Evidence Retrieval & Coverage v1完成；下一步是人工证据标注

最新任务只授权CPU评估与抽样，未改Pipeline、预测、标签、权重或历史目录，未用GPU/API/训练/上传/提交。新入口`experiments/03_benchmark/evidence_audit_v1/`；报告[reports/evidence_metrics_audit_v1.md](../reports/evidence_metrics_audit_v1.md)。当前2.3.1完成，下一2.3.2人工筛查72题，不自动追加模型任务；剩7个无效题继续停止。

正式逻辑快照`artifacts/runs/03_benchmark/evidence_audit_v1/freeze_20261118_02`：3258条预测/7333轮/25197条调用日志，九组最终计数全部一致，完整行Hash定位原Trace、候选/原句精确映射和下一轮完整Gap均通过。279源文件约28.41GiB只做引用及Hash，派生结果约170MiB，没有批量复制原权重/全文/Trace；小份评估代码归档保留执行时配置。全部40项新增、全仓550项CPU测试通过；279源文件及11派生文件Hash复查通过。目录存在时拒绝覆盖，verify读取归档代码Hash和原始数据Hash；历史Git SHA缺失保持null。

Source Proxy当前可算文档Recall/nDCG/MRR、三阶段累计来源覆盖、SetR条件来源保留、重复率与成本；Gold Chunk/Unit/冲突覆盖等缺人工标注全NA。首次预检01用Health更广stance池，发现10040篇中8200篇不在固定1840篇，51题目标分母不适用；01保留作预检，相关Health代理指标停用。02改用官方920配对的同标准立场来源，恰好覆盖1840篇，QA分数不变。不要继续引用01的Health代理Recall，不要删原数据或补下载。

72题各24份空表在02/annotation，8稳定正确＋8证据使用错题＋4上游＋4工程/弃答，三数据集均足额且各24来源组。Schema/PICO/原句/充分组合/关系/复查说明均已准备；所有pending/unlabelled/complete=false，不能当72份Gold。先人工确认冲突类型与无明显冲突对照，两人复查，原模板保留，填写新版本；标签不进训练或选checkpoint。报告已区分代理数值、事实和未决项。

### 2026-11-18：三组总实验报告；用户停止剩余7题追加补跑

用户明确“那就先不做了可能再提高就OOM了”，停止剩余7题继续加预算、重复惩罚或补跑，不自动排队。新汇报为[三组Baseline总实验记录与后续方向](三组Baseline总实验记录与后续方向-2026-11-18.md)：第1节同表比较G1 BGE＋原Judge、G2合作方＋原Judge修复终版、G3合作方＋通用LoRA Judge修复终版；第2—4节各按三个Benchmark列9张互斥错因表，共52条分类记录，每条配真实题号/例子（不同实验会重复同类问题）；第5节讨论医疗二次微调、Evidence Inference/BioConflict、树图及FRESCO指令优化的单因素消融，不替用户选定方向。

CPU重新连接3组各1086条预测及真实Trace（合计3258条评测记录，非3258个独立问题），分类数量及全部示例归属通过。最终ACC按Tempo/Health/Med排列：G1 75.73/70.37/48.59%；G2 79.61/83.95/50.00%；G3 78.92/79.01/47.89%。G2/G3修复混合配置、不同题单及Judge输入变化已说明，不能单独归因LoRA。Med主表明确采用Llama4 Maverick 3-shot 63.20%公开参照，另保留旧DeepSeek V3 0-shot 62.40%差值；各公开目标模型/协议有官方链接。来源出现不等于关键句齐全，不能将其全算纯Reasoner错误或不可调整黑盒。

复算脚本/日志集中放`artifacts/tmux/s2g_judge_partner_repair_20261118_03/three_group_report_analysis.py`及`.log`；临时明细未另建用户JSON报告。当前2.2.4.3.37报告完成，下一2.2.4.3.38由用户/老师讨论主线与干净对照。未新增模型/GPU/API、训练、上传、提交或推送，原预测、标签及资产未改。

### 2026-11-18：32题完整补跑及CPU验收完成；剩7题未再用卡

用户要求“验收成果”，并追加统计仍失效/异常样本、判断能否继续补跑。partner_repair_20261118_03于北京时间11:35:10—12:51:25在GPU0完成，1小时16分15秒；32题、102次retrieve均完成，332次生成尝试中326次实际生成/6次输入过长拦截，无OOM/网络中断/输出耗尽。峰值allocated46.76GiB、reserved71.61GiB。host确认实际Python PID1609276已退出，未自动衔接BGE或再补跑。

补跑Tempo13题=7对/3错/1E/2无效，Health14题=7对/2错/5无效，Med5题=2对/3错/0无效；总16对、8错、1弃答、7无效，25条有效输出。repair.py日志把E一起归到“错误”，报告已分开。仅替换原32题的内存混合成绩：Tempo569/721=78.92%（145错/2无效/5E），Health64/81=79.01%（12错/5无效），Med136/284=47.89%（148错/0无效）。较LoRA原Full+0.97/+8.64/+0.70百分点；较未微调Judge补跑混合79.61/83.95/50.00为−0.69/−4.94/−2.11，题单/输入/预算不同，不能归因于权重。

CPU按保存输出完整回放32题/102轮，2040条候选映射/来源/顺序、332次消息和预算、101次Judge适配及4446次证据原句位置一致；794项保护文件未变，无新API/GPU/模型调用。97次实际Judge输出全严格schema合法，4次超长未生成。可复查的acceptance_check.py及acceptance.log保存在本批tmux目录，原始结果不改；CPU临时脚本中None证据迭代错误已修正，不是实验新增失败。

剩余7题：Tempo227第4轮reasoner40410>32768；Tempo386第4轮extractor输出[12,12]；Health151第1轮Judge80493>73728、159第3轮77869>73728、184第4轮114926>73728、197第3轮88850>73728；Health179第4轮reasoner51461>49152。6/7超长、1/7重复编号，无输出耗尽；部分原提取器耗尽已通过但下游Judge出现新的长度问题。原配置原样重跑无意义，不自动提到128K（本批reserved已71.61GiB），也不静默去重。可先准备短编号/来源只列一次的无损CPU草案、测长及编号输出约束，但输入格式/约束决策和新GPU批次须用户确认；最新询问可否补跑不是已明确新7题配置的用卡批准，未启动第二轮修复。

按既有授权更新docs/中科大脑端口评测/全量评测汇总-2026-11-16.md：第2节补LoRA正式全量，新增第8节配置、混合成绩/所有历史参照、7题清单和4个错例。Tempo201四轮无2025目标PMID40190297；Health186相反证据俱在但回答引用网页个案忽视综述/可逆信息，Judge一直不充分；Med78 Top20全部同一研究，Judge提前充分，答案higher与解释lower矛盾且gold为uncertain effect；Med211 Judge明确缺抗抑郁药比较，但回答拿萘普生外推。不能全归Judge，不宜直接承诺医疗二次微调有效。建议后续先同格式同预算base/LoRA小批诊断，再BGE＋LoRA小批，医疗训练另议且独立数据。树图继续后排，无训练/上传/提交。

### 2026-11-18 11:35：Linux通道恢复，已批准32题补跑在新03目录挂tmux

用户要求“检查通道是否可用”。11:32:00北京时间Linux单次GET http://127.0.0.1:18191/healthz为HTTP200、ready=true、medical-prod-v1，0.158秒；18191仍仅监听127.0.0.1。按此前“已恢复，批准同范围32题续跑”继续既有任务，没有扩展实验范围。repair.toml只改新run03身份与运行授权来源，科学参数、32题原消息、题单、模型身份与02逐项一致，requests.jsonl字节相同；重新CPU准备和授权门控通过，794项保护文件保留。未重跑测试或改冻结实现/权重。

新root=artifacts/runs/02_research/09_s2g_judge/partner_repair_20261118_03/；Tempo13→Health14→Med5全部从第1轮完整QA，原单A100 QA1、BF16/SDPA/greedy、LoRA/4轮Top20/已批准修复预算、128次retrieve/416次生成上限不变。旧02的0题联网失败和03前两次CPU连接失败日志均保留。预计1.5—2.5小时另计初始化/等卡，普通异常继续，新OOM/连接/身份/I/O关键错误仍停且不自动重启，不训练/上传/BGE/批量Smoke/Commit或Push。

11:35挂tmux session=s2g_judge_partner_repair；socket/start.sh/run.log/run.pid在artifacts/tmux/s2g_judge_partner_repair_20261118_03/。实际Python PID1609276，pane shell1609273；run.pid已记录实际Python PID，host ps确认存活（sandbox里os.kill不可见不能用来判定host进程退出）。启动确认时status=running/preflight，0/32、0生成/0retrieve；启动自身healthz亦HTTP200/0.198秒，双卡0MiB/0%/无进程的第一次检查已通过，后台继续间隔30秒严格两次空卡确认及模型初始化。启动不代表已生成题目，不持续轮询，按用户后续指令检查。完成后再验收32题、写工程修复混合统计MD与错例分析；不把混合分数称为统一新预算全量或纯LoRA收益。

### 2026-11-18 11:25：Windows健康检查通过，Linux转发仍超时；32题尚未重启

用户回传Windows直连172.16.100.120:10183/healthz为status=ok、ready=true、execution_profile=medical-prod-v1。11:24:43仅做一次Linux经127.0.0.1:18191的GET健康检查，等待响应头10秒后仍TimeoutError；host只读ss显示18191仍只监听127.0.0.1，残留CLOSE-WAIT连接。优先排查Windows到Linux的SSH转发，不能仅凭监听断言隧道正常，也不能据此断言VPN或合作方后端故障。未改SSH/网络、终止其他进程、重复探测或启动模型/GPU。

已建议用户重开原Windows SSH反向隧道并保留窗口，之后再查Linux健康状态。同范围32题续跑已明确批准，不重复请求实验审批；目前repair.toml仍绑定失败02，新数据run03未创建，tmux03只有草稿和先前连接日志。旧记录全部保留，恢复后按同预算在新03目录执行，关键错误仍停、不自动重试。

### 2026-11-18 11:20：用户批准同范围恢复，但单次healthz仍超时；无新GPU

用户回复“已恢复，批准同范围32题续跑”。准备artifacts/tmux/s2g_judge_partner_repair_20261118_03/的启动脚本后，仅执行一次GET http://127.0.0.1:18191/healthz（10秒），11:20:33开始，仍在响应头等待超时。日志connection_check.log保留。旧PID1607263已退出。没有retrieve请求、权重加载或GPU，没有创建partner_repair_20261118_03数据run，也未改repair.toml（仍绑定失败02）。03的start.sh仅草稿，未挂tmux，不能当作已启动。

已请用户在Windows PowerShell执行curl.exe --noproxy "*" --connect-timeout 5 --max-time 10 -sS http://172.16.100.120:10183/healthz，回报是否ready=true。Windows成功/Linux失败优先查SSH转发，Windows也失败则查VPN或合作方服务；目前不能断言哪一个。保持停止，不连续probe、不重启GPU。32题科学范围、预算及单卡已获用户明确批准，不重新讨论策略；后续以用户网络恢复说明和本批关键错误规则继续，新数据目录应03，保留02的0题失败及03本次连接日志。模型/代码/语料/题单未变化，无训练/上传/提交。

### 2026-11-18 11:16：32题完整QA已获批；healthz超时停止，0题/0模型调用

用户明确“批准32题全部完整问答补跑”。repair.toml.runtime已登记GPU/API=true、authorization_scope=per_run_explicit_approval_required及准确approved_run/config，原话保存在配置和manifest.execution；科学参数未变。本批root=partner_repair_20261118_02，计划仍为Tempo13→Health14→Med5、单A100 QA1、原独立LoRA/4轮Top20，最大128次retrieve/416次生成，Judge72K等已明确预算。

先前两次启动只在授权门控前退出（首次TOML独占写入拒绝覆盖；第二次缺authorization_scope），没有API/模型/GPU，日志在同tmux目录approval_gate*.log/.pid。已修正运行时登记方式并加“授权通过及错误run/config/scope拦截”的CPU测试；510项全部通过，未改冻结运行器/权重或新的repair.py科学代码。

真正获批尝试PID1607263在11:15:58写running，11:16:13于GET http://127.0.0.1:18191/healthz等待响应15秒超时，stage=preflight。status=failed、generation_calls=0、questions_completed=0、retrieve_requests=0；qa/不存在，尚未等卡或加载模型。Transport仅成功收到HTTP响应才写service_checks，所以该文件不存在是预期，超时证据保存在status及run.log。进程已退出，18191仍只监听127.0.0.1，双卡0MiB。未额外probe、重试、上传、训练或改网络，不把原因断言为Clash/VPN本身。

日志=artifacts/tmux/s2g_judge_partner_repair_20261118_02/run.log，session=s2g_judge_partner_repair已退出。已向用户发恢复Windows VPN/SSH并批准同范围32题续跑的确认；目前保持停止，不自动重启。本批具体批准有效记录保留，但不能用该失败run重复启动；未来恢复应新目录（03）和明确续跑记录，0题所以无新结果可复用，32题仍全跑。还没有补跑成绩，不写结果MD或宣称工程修复成功；CPU已把全部原32次输入装入新预算。后续验收后再写MD与普通错例分析，树图继续后排。

### 2026-11-18：原Full完成；32道无效题改为全部从第1轮完整QA，GPU尚待本批确认

原partner_full_20261118_01于09:04完成；CPU合并369旧前缀和717新题并复算：Tempo562/721（77.95%，无效13），Health57/81（70.37%，无效14），Med134/284（47.18%，无效5）。原Full/tmux已正常结束，未自动跑BGE。32题原因：输入超预算18（Tempo4/Health10/Med4），输出耗尽8（4/3/1），格式/编号6（5/1/0）；失败模块SetR6/提取4/Judge4/回答18，Judge4次全部超长。原调用均定位到最终采用的Full02/Full03/Full18，不丢弃或重写原记录。

用户要求先工程修复，补跑后写MD和普通错例分析再决定BGE＋LoRA或医疗二次微调；树图及Evidence Inference/BioConflict后排。最初只CPU准备32次失败调用重放＋14题QA，root=partner_repair_20261118_01，未启动GPU/API；用户随后问“是否可以32道全都进行完整问答的补跑”。已取消该混合执行方案，旧CPU快照留作过程，不执行；旧未启动tmux入口已移到新02目录，避免误启动草稿。

当前09_s2g_judge/repair.py与repair.toml改为**32题全都从第1轮完整QA**（Tempo13→Health14→Med5），不单独GPU重放任何失败模块。新root=artifacts/runs/02_research/09_s2g_judge/partner_repair_20261118_02/，源32次调用只CPU定位和测长，模型输入不读正确答案。其余有效题不动，最后仅内存合并32个替代结果，不能把修复混合分数称为统一新配置全量。原代码/模型/语料/旧结果不改；LoRA仍仅独立Judge，official_text与来源保持，只追加格式说明。

预算input/context/output：SetR32768/40960/8192；提取65536/69632/2048；Judge73728/77824/2048；Tempo/Med回答32768/36864/2048；Health回答49152/53248/2048。仅SetR新生成内容1.05重复惩罚，其他角色不惩罚。原Health Judge66713超过旧64K；加格式后最大SetR9174、提取43357、Judge66843、回答44328（原输入测长和新32题完整QA范围均已准备通过）。509项CPU检查再次通过；测试中的VPN/OOM文字为模拟，不是新真实实验。

本批拟GPU0/1任意一张严格空A10080GB、batch1/BF16/SDPA/greedy、原4轮Top20，最多128次retrieve/416次生成尝试，预计1.5—2.5小时另计等卡。GPU/API开关仍false；用户对前一32调用＋14QA确认项只提出改成32完整QA，未作本批具体配置批准，不沿用原Full授权。新launcher=artifacts/tmux/s2g_judge_partner_repair_20261118_02/start.sh，bash -n通过，尚未挂tmux。获批后只更新repair.toml.runtime，approved_run/config与当前配置对应；新关键错误停且不自动重启，无训练/上传/BGE/batch测试。

完成后repair.py自动在日志打印三套原分数、32题修复结果和合并表，--report可CPU重算；未写回旧全量。用户要求结果后再写MD并抽错例，暂未写新结果报告或决定医疗训练。后续权重收益还应有同输入格式/预算的原Judge对照，不把所有格式与预算收益归给LoRA。

### 2026-11-18 01:10：再次断线后用户批准续跑，保留369条，新批717题

Full03于11-17 21:21:17由GPU1 retrieve报RemoteDisconnected，父21:21:24停止；GPU0/1各新增86条，累计187/182条（含Full02的101/96及普通异常），Tempo保存369/721，Health/Med尚未启动。父1574248与worker1574292/1574293均退出，GPU0旧status遗留running不是活跃。GPU0 retrieval JSONL被终止时最后一行不完整，旧文件原样保留且固定指纹；不要因直接整文件json.loads失败就删记录或认定有完整预测。两卡predictions均完整，并逐个验证为原分片连续前缀。

用户“续跑 我发现时梯子断了就训练暂停”。本批是评测推理，没有更新权重；网络依赖是Windows VPN/SSH转发。01:07仅一次healthz及原失败Query，HTTP200/ready=true，retrieve0.439秒/20个不同候选，ID/正文/分数/来源/顺序通过；证据在connection_check_20261118_01。未改代理或网络，不从客户端断言Clash内部根因。

新root=`artifacts/runs/02_research/09_s2g_judge/partner_full_20261118_01/`，full.toml；原代码/模型/语料/题单/预算/入库/API范围CPU检查通过，不改运行器。为复用两段旧预测，新reused_predictions/gpu0.jsonl与gpu1.jsonl按来源原字节串接（Full02＋Full03），不重新序列化，检查与源字节完全一致；manifest记录source_paths和全部源/派生指纹。continued_predictions指这两个369条前缀；最终评分合并前缀与新预测，不能再次重复加197条。旧Trace/预测/失败状态均不变，未完成题从第1轮重新执行。

仅Tempo剩352题（174/178）→Health81→Med284，共717新题，最多2868次retrieve/9321条生成尝试。双A10080GB、每卡QA batch1/BF16/SDPA/greedy、合作方＋epoch3独立LoRA Judge、原4轮Top20/模型/提示词/主QA预算不变；Med结束停止，新关键错误仍停不自动重启，无batch Smoke/BGE/上传/训练/提交。tmux session=s2g_judge_partner_full，父PID1582017，socket/start.sh/run.pid/run.log在`artifacts/tmux/s2g_judge_partner_full_20261118_01/`。01:10:54/01:11:24双卡0MiB/0%/无进程，两次检查通过；01:11:50确认父state=running、active=TempoMed双卡初始化，不把启动当成已新增问答。当前进度看新root；旧03仅作历史。TreeRAG设计分支仍待确认，本次未实现树。

### 2026-11-17 19:42：用户批准续跑，Full03已挂tmux，复用197条

19:36在原18191隧道检查healthz和原失败idx205 Query，均HTTP200；retrieve 0.454秒返回20个不同候选，ID/正文/来源/分数/顺序映射通过，证据在connection_check_20261117_05。用户随后明确“续跑即可”。原文件身份、完整题单、冻结预算与入库/API范围CPU检查通过，复用既有smoke.py连续前缀恢复及最终合并评分，不改运行器或旧结果。

新root=`artifacts/runs/02_research/09_s2g_judge/partner_full_20261117_03/`，full.toml；manifest的continued_predictions只读引用Full02两卡101/96条（含普通异常），旧预测及部分Trace的指纹固定。仅续跑Tempo剩524题（260/264）→Health81→Med284，共新增889题，最多3556次retrieve/11557条生成尝试；最终Tempo评分合并197旧题与524新题。未完成题从第1轮重来，不能把旧部分Trace当完成题拼接。三套原模型/提示词/主QA预算、双卡QA batch1/BF16/SDPA/greedy、4轮Top20不变；Med结束停止，新的关键错误仍停且不自动重启，不追加batch/BGE/上传/训练/提交。

tmux session=s2g_judge_partner_full，父PID1574248；socket/start.sh/run.pid/run.log在`artifacts/tmux/s2g_judge_partner_full_20261117_03/`。19:42:16/19:42:46双卡均0MiB/0%/无进程，两次检查通过；19:43已确认父state=running、active=TempoMed双卡任务，模型初始化中，不把启动当成已新增问答。新worker status的questions_completed包含复用数，predictions.jsonl只存新题；不能将旧197条与新status再重复相加。旧Full02 GPU1遗留running实际已退出。TreeRAG基础树设计分支仍待用户确认，本次未实现或触发该任务。

### 2026-11-17 19:31检查：Full02检索连接被关闭，保存197题；未重启

用户要求检查报错并询问Clash依赖。partner_full_20261117_02在19:28:15由GPU0的idx205第1轮retrieve报RemoteDisconnected，等待HTTP响应时连接被关闭；父19:28:21停止双卡，不是OOM。GPU0保存101条、GPU1保存96条，共197条逐题结果（含普通异常）；Tempo剩524题，Health/Med未启动。共385次retrieve尝试，384次HTTP200、1次断连；GPU1在idx196第1轮已返回候选但尚未写完整预测，不能当作已完成题复用。

19:30:57 host只读确认父1566768与worker1566807/1566808均退出，双卡0MiB/0%；18191仍监听127.0.0.1，当前无已建立连接。GPU1 status遗留running是被父终止前的快照，不代表活跃。未发新API探测、自动重启、改代理或网络；旧记录不改，后续新批应保存并复用197条。Python Transport直接http.client、不读取环境HTTP代理；Windows SSH链路是否受Clash/TUN影响本项目无法确认，不能将本次断连断言为关闭Clash导致。TreeRAG的真实标题/主体归属/不明图表处理分支仍待用户审批，未建基础树。

### 2026-11-17后续：恢复TreeRAG CPU复现规划，细节集中plan 2.1.15

用户“OK我们继续TreeRAG”，覆盖17:29的临时暂停；原合作方Full独立运行，未监测/重启或修改其保护文件。按原任务完成复现细节规划：章节骨架与LLM分组分开、原文叶子/标题辅助编码、Algorithm1直接父组遍历、≤20原文回SetR、逐轮Trace、重排预算公平对照与先3篇后全库的关口。现有plan扩充2.1.15，07的reproduction.toml只增加CPU设计及未批准建议，实验登记同步；没有创建tree_index.py/retrieve.py或声称树检索已实现。

实际CPU读取557篇/35906块/721题及原文映射通过；全部块有2—8级章节路径，35868块正文已含文章标题，最大单篇795块。同文献同路径最多91块。建议建树样本按Chunk数10/50/90分位为pubmed:21686296(16)、37088423(51)、33068941(119)，未看QA标签，未获GPU试建树批准。Qwen建树模型、意图模型、重排器版本、扩展/重排上限仍待用户决定；原生章节树不能冒充论文LLM建树，未知日期保持未知。prepare.py --check --dataset tempomed及新增TOML规划字段/权限检查通过，4份共享推理/检索源码与当前Full指纹一致。下一2.1.15.3实现CPU节点结构/分组Schema/遍历契约；不新增GPU/API、下载、训练或提交，无新报告文件。

### 2026-11-17 17:29：接口恢复，同范围三套Full已挂新tmux；TreeRAG暂停

用户要求“先停一下TreeRAG 检查一下合作方接口是否超时 应该可以跑全量了”。17:25在既有18191隧道做原失败Query单条0.827秒及两条并发0.426/0.463秒，全部HTTP200/各20候选；60条ID、正文、来源、分数与顺序映射通过，同Query单/并发候选一致，Full文段文件指纹不变。证据在`09_s2g_judge/connection_check_20261117_04/{raw_responses.jsonl,run.log}`，不推断恢复根因。

复用原运行器，独立CPU检查原代码/模型/语料、三套全题单、预算、入库凭据和API范围通过；中午01两worker均0题，因此新批按原顺序跑全部1086题，无已完成题重复。新root=`artifacts/runs/02_research/09_s2g_judge/partner_full_20261117_02/`，配置full.toml，只含3个Full任务，旧01失败/Trace/快照不改。仅合作方＋epoch3 LoRA Judge，Tempo721→Health81→Med284，双卡每卡QA batch1/BF16/SDPA/greedy，原4轮Top20及各角色主预算；最多4344次retrieve/14118条生成尝试，无新上传/训练/BGE或batch Smoke。

tmux session=`s2g_judge_partner_full`，socket/start.sh/run.pid/run.log在`artifacts/tmux/s2g_judge_partner_full_20261117_02/`，父PID1566768。17:29:30已确认status=running，三套pending，首次两卡0MiB/0%/无进程，程序继续间隔30秒的第二次严格检查；尚未把启动当作已完成QA。普通异常保存继续，新的关键错误停止、不自动重启，Med结束停止。TreeRAG此次只读论文和现有结构，未写实现或新计划文件，按用户最新指令暂停；无Commit/Push。

### 2026-11-17 12:55：CPU检索诊断，优先定位合作方业务后端，未重启GPU

用户明确“定位原因”。本批仅3次有效retrieve（原失败GPU0 Query、同Full库短Query、原20块旧库短Query，各一次，20秒上限），两次healthz、两次无效schema控制；没有GPU、Full重启、新库上传或配置变更。证据集中在`artifacts/runs/02_research/09_s2g_judge/retrieval_diagnostic_20261117_01/{raw_responses.jsonl,run.log}`；临时诊断实现仅/tmp。旧库为smk_tempomed_v2_20261109_131956_test。

healthz200=0.230/0.423秒；POST缺queries返回422=0.404秒；40325字节无效字段请求、40126字节422响应双向传输=0.802秒。3次有效检索均在response_headers等待阶段20秒超时，因此没有再追加双并发请求。原Full曾等120秒同样失败；不能把本批20秒诊断超时当作只要延长至120秒即可恢复。失败请求与workflow_20261116_01原成功首题payload完全相同（历史200/0.562秒），所有字段存在于提供的OpenAPI，未改变题目或Prompt。

HTTP入口、参数校验及40KB传输当时正常，实际检索在不同大小的既有库上均挂起；优先向合作方查Embedding调用、Milvus连接/集合load/查询、共享锁及排队。不能仅从客户端确定内部哪个环节，或断言历史VPN完全无波动。/config此前401，不绕过或扫描内部服务。需要对方后台日志或Windows同Query对照，不能靠再启动GPU确定原因。用户已取消后续batch Smoke，保持取消；Full三套仍0题，关键错误后新批执行须明确批准。

### 2026-11-17 12:46检查：本次Full首轮合作方检索超时，0题，未重启

partner_full_20261117_01父队列于北京时间12:34:31停止；GPU0/1各自12:34:24/25报TimeoutError。模型加载约43秒均成功，两个分片各自第一题第1轮POST /retrieve在conn.getresponse等待HTTP状态行120秒超时；model_calls均0、完整predictions均0；错误检索及一条失败Trace分别保留，Health/Med尚未启动。启动前12:30 healthz HTTP200耗时0.178秒，不等于实际retrieve可返回。

12:46只读host检查：healthz HTTP200/ready=true，耗时0.61秒，18191监听仍为127.0.0.1；父1550626、worker1550675/1550676均退出，双卡0MiB/0%。当前只能确认请求等待响应超时，不能据此断言VPN断线或服务检索堵塞，需实际CPU检索/合作方日志进一步区分。本次用户仅询问原因，未重新发送retrieve、启动GPU、重试或改网络。后续batch Smoke已取消，不能因断线又安排batch。先小规模CPU检索确认，再由用户按关键错误后要求批准新的Full；旧失败目录/身份不改。

### 2026-11-17 12:30：OOM后用户明确批准直接跑三套Full，已启动新tmux；后续不再做batch Smoke

用户明确“直接跑全量三套全量 后续不用再做batch的smoke实验了”。已登记AGENTS最新条，取消Health剩余batch4、Med整个batch及后续batch测速，不把原失败Smoke改成成功。未修改任何运行器或模型代码，复用workflow.prepared_data、smoke.inputs/job_plan/execute及原来源/权限检查，生成新独立Full配置和源码快照。

新root=`artifacts/runs/02_research/09_s2g_judge/partner_full_20261117_01/`，配置`full.toml`，只有3个Full任务。直接由`smoke.py --config <full.toml> --execute`运行，独立明确Full批准/本批OOM后recovery_decision；不依赖旧失败workflow的Smoke完成关口，不伪造完成状态。用户原话、旧失败来源/状态/记录指纹及取消batch决定均保留在新manifest。真实CPU检查三套全文段身份、全部题目、原主QA预算、既有检索题号权限及完整入库凭据通过；没有重新上传/切块/编码。

12:30:13已挂tmux：session=`s2g_judge_partner_full`，父PID1550626；socket、run.pid、start.sh、run.log均在`artifacts/tmux/s2g_judge_partner_full_20261117_01/`。初始status=running/pending三套，两卡首次严格0MiB/0%/无进程，继续间隔30秒两次检查后自动加载。12:26 host healthz HTTP200、ready=true。原三个旧PID均已退出，不恢复旧batch队列。

范围：合作方Retriever＋epoch3独立LoRA Judge，TempoMed721（361/360）→Health81（41/40）→Med284（142/142）；每卡QA batch1/BF16/SDPA/greedy、4轮Top20。Tempo/Med SetR/回答输入16K，提取/Judge32K；Health SetR16K、回答32K、提取/Judge48K；输出SetR4096、其他1024。原提示词、来源与完整Gap不变；1086题，最多4344次retrieve/14118条生成尝试。每套完成后自动下一套，Med结束停止，不追加BGE、训练、上传或Commit/Push。普通异常记录继续，新的关键错误停且不自动重启。三套粗估约14小时另计等卡；当前实际题数以新目录各worker predictions/status为准，不再看旧auto_full状态。

### 2026-11-17 12:23进度检查：03:08 Health batch4 OOM，全量0题，未重启

workflow_20261117_01于北京时间03:08:31在Health固定输入Judge batch4显存不足：输入长度40789/2239/1035/1505，批补齐宽40789；尝试分配12.40GiB、当时仅余9.17GiB。Health batch1/2均完成，batch4完成SetR和Extractor后Judge首批失败；Med batch未执行。Tempo batch1/2/4均完成（测量分别287.1/556.9/428.4秒）。三套单卡同10题、双卡同10题及各8次long此前均完成，已完成产物不改。

自动Full衔接在03:08:58按关键错误保护停止，未创建full/，Tempo721/Health81/Med284全量均0题。原30秒监测03:08:55记录并退出。12:23 host只读确认PID1530904/1530908/1535447均退出，两卡均0MiB/0%；本次未启动API/GPU、未重试或改运行数据。建议跳过已选QA batch1之外的剩余模块测速，直接原双卡QA1三套Full；按AGENTS关键错误后规则，新GPU执行仍须用户明确续跑批准，不能仅沿用昨夜未发生OOM前的授权。当前用户仅询问进度。

### 2026-11-17 02:41：三套合作方＋LoRA全量已明确批准，独立tmux等待Smoke结束

用户要求batch测试后直接从TempoMed全量跑到MedEvidence，中间不用批准，并明确“那就做双卡*每卡batch1的完整问答 三个benchmark”。已新增独立`09_s2g_judge/auto_full.py/auto_full.toml`，不改当前Smoke保护源码或配置。499项CPU检查通过；真实CPU检查确认全语料、全部题目、冻结预算与既有API题号授权一致，无API请求或模型加载。

02:41:58在tmux启动session=`s2g_judge_auto_partner_full`，PID1535447；socket、run.pid、run.log、start.sh均在`artifacts/tmux/s2g_judge_auto_partner_full_20261117_01/`。控制根=`artifacts/runs/02_research/09_s2g_judge/auto_partner_full_20261117_01/`，已确认`waiting_for_smoke`。原Smoke仍在TempoMed batch，剩3套batch组；单/双卡QA及long已完成。先等Smoke、其父进程及原30秒监测正常退出，再生成独立full.toml与源码快照、检查双卡归零两次，自动执行，不需要再问批准。

范围仅合作方Retriever＋epoch3独立LoRA Judge：TempoMed721（361/360）→Health81（41/40）→Med284（142/142），共1086题/最多4344次retrieve及14118条生成尝试，结果在控制根`full/<benchmark>/partner/lora/full/gpu0或gpu1/`。每卡QA batch1、BF16/SDPA/greedy、4轮/Top20；Tempo/Med提取Judge32K/回答16K，Health48K/32K，SetR16K，输出SetR4096/其余1024。long压力预算不进入Full。普通逐题异常保留继续；前置Smoke失败不衔接，Full关键错误停且不自动重启。三套粗估8.3＋1.1＋4.4≈14小时另计Smoke/等卡，不保证早晨全完成。

本次到Med全量结束停止；BGE后续另排，没有新的训练/上传/Commit/Push。旧workflow原父状态最终仍会显示waiting_for_full_configuration，这是历史关口；当前Full请检查新控制根与full/status.json，不误认为没有自动启动。已有Smoke监测按原要求结束，不延长到整晚Full。

### 2026-11-17 00:58：VPN恢复后用户明确继续队列，新Smoke已挂tmux

11-16续跑02在23:29再次于idx486第2轮retrieve断线，没有新增完整题；监测已按要求记录北京时间并退出。用户重连VPN后，11-17 00:52 healthz恢复，00:54原1012字符失败Query独立CPU检索成功返回20候选，ID/正文/分数/顺序/来源检查通过，耗时0.346秒；证据在09_s2g_judge/connection_check_20261117_01，仅一次retrieve，无GPU。

用户随后明确“继续任务队列”。当前root=artifacts/runs/02_research/09_s2g_judge/workflow_20261117_01；只读复用最初接口组和6道完整题，剩54次QA及原long/batch1/2/4，最多216次retrieve/1026条生成尝试，原模型/预算不变。02没有完整新题，因此继续以01为已完成题来源，同时固定02失败记录与连接复查的指纹，不丢弃两次部分Trace，不重复接口。新子配置已登记本次GPU/API/recovery_decision；Full仍未配置或批准，BGE Smoke仍只在合作方Full另获批准并成功后衔接。

新tmux socket/log=artifacts/tmux/s2g_judge_workflow_20261117_01/，session=s2g_judge_workflow_20261117_01，父PID1530904；monitor session=s2g_judge_error_monitor，PID1530908，30秒检查，记录报错时间，Smoke结束进入Full确认处或关键错误停止后退出。00:58状态running/partner_smoke，00:58:13两卡均0MiB/0%/无进程，正在按原规则间隔30秒两次确认；后续进度以新日志为准。原490项CPU检查保持通过，执行源码未改；无训练、上传、Full或Commit/Push。

### 2026-11-16 23:26：剩余Smoke已获批并在新tmux恢复；监测随Smoke结束退出

用户明确“批准跑剩余smoke 30s监测脚本等smoke跑完就停止监测吧 如果监测到报错记录一下时间”。本批仅恢复workflow_20261116_02合作方剩54次QA和原long/batch1/2/4，最多216次retrieve/1026条生成尝试；原预算/模型/4轮Top20不变。接口组和6题只读引用，不重复运行；两处Full关口仍未批准。BGE Smoke仅在合作方Full另获配置批准并成功完成之后按原授权衔接，不提前执行。

23:26在artifacts/tmux/s2g_judge_workflow_20261116_02/tmux.sock启动session=s2g_judge_workflow_02，父PID1528081；monitor session=s2g_judge_error_monitor、PID1528085；各自run.log/monitor.log及pid文件在同目录。旧监测PID1526447已仅对本工程发送SIGINT并确认退出，未动其他进程。启动前healthz ready=true、两卡0MiB/0%；实际GPU仍由队列间隔30秒两次严格确认后启动。当前root/status=running、active_stage=partner_smoke；后续以新日志为准。

监测新增--stop-after-stage partner_smoke：每30秒检查新状态、进程、报错行及healthz；Smoke完成进入全量确认处，或关键错误导致实验停止后，监测自动退出，不重试。日志前缀为发现时间；若原status有finished_at，另转成北京时间保留任务结束时间，不编造未知时间。490项CPU检查通过。只修改新子配置runtime批准字段及新manifest授权登记，输入/模型/源码身份检查通过，旧结果不改。未训练、上传、Commit/Push或新增全量。

### 2026-11-16 23:18：VPN中断后停止，监测已启动，续跑仅CPU准备

Part1接口组完成，TempoMed单卡6/10题完成；第7题idx486第2轮retrieve报RemoteDisconnected，队列于23:06停止并释放GPU。共11次检索尝试，其中1次断线；旧预测/Trace/配置不改。用户说明VPN曾断，现在已恢复；healthz在23:12后连续ready。没有启动新的GPU或检索。

新增scripts/watch_experiment.py及7项CPU检查；只读检查状态、进程、新日志、healthz，每30秒一轮，不自动重启。tmux session=s2g_judge_error_monitor，socket仍在artifacts/tmux/s2g_judge_workflow_20261116_01/tmux.sock，PID1526447，monitor.log在同目录；独立monitor.lock，不占实验锁。原实验session已退出，监测仍活跃；日志中的state=failed指原实验，不是监测失败。

smoke.py补连续前缀复用、每组QA加载前healthz、父错误直接展示子进程异常；workflow.py补--prepare-recovery与独立--config。488项CPU检查通过。新workflow_20261116_02仅CPU准备：复用原18条接口尝试和6题，不按对错筛选；本组剩4题＋其他原定Smoke共54次QA、最多216次retrieve/1026条生成尝试。原第7题从第1轮重新执行，旧部分Trace另存不拼进新证据；新目录保存修订代码及原结果指纹。GPU/API/recovery_decision均false，尚待本批明确批准，不可沿用原队列自动重启。两个Full配置仍不存在、均未批准。恢复后的单卡组墙钟不是连续测速，需在汇报中注明。

未来获批后登记02目录两个Smoke的GPU/API/recovery_decision（BGE仍仅在合作方Full之后），使用workflow.py --config artifacts/runs/02_research/09_s2g_judge/workflow_20261116_02/workflow.toml --run；监测同时切到新目录和新主日志。不要回写01状态、覆盖前6题或重复18次接口调用。

### 2026-11-16：最新四板块队列已启动，两个Full均须停下由用户选配置

最新用户明确顺序“合作方检索＋微调Judge Smoke→合作方全量→BGE＋微调Judge Smoke→BGE全量”；每个Smoke后停，由用户按GPU情况选配置；其他板块之间自动衔接无需再批，脚本就绪即可启动第一Smoke。两套Smoke在本次授权内，**本次无任何Full批准**。已登记AGENTS最新条；不训练、不上传新库、batch8继续取消，关键错误仍停且不自动重试。

新增09_s2g_judge/workflow.py、workflow.toml，复用smoke.py并扩展独立全量入口（all_input_order、cards=1/2、每卡逐题）；全量prepare-full只CPU准备，GPU/API/full_decision均false，必须有对应用户卡数/后端/原话后才能运行。运行期workflow_gate强制当前阶段与先前已完成板块，不能提前跑BGE或复用第一次Full批准。Smoke结束退出释放GPU，不占卡等人；合作方Full获批并完成后自动进入BGE Smoke，随后再停。477项CPU检查通过，其中5项覆盖完整四板块、两处人工关口、1086题分母/4344次API上界、错误后不重试与跨板块拦截。

真实队列已于北京时间22:54在tmux启动，父PID1525180；session=s2g_judge_workflow_01，socket=artifacts/tmux/s2g_judge_workflow_20261116_01/tmux.sock，主日志同目录run.log。root=artifacts/runs/02_research/09_s2g_judge/workflow_20261116_01/；partner_smoke、bge_smoke独立目录和toml子配置，原smoke_20261116_01 CPU准备保持原字节。原688项数据/模型/源码检查中，仅显式更新smoke.py并登记旧新SHA，新增workflow源码固定，其他身份不变。合作方healthz真实GET已ready=true；sandbox隔离localhost，实际联网启动需host/require_escalated执行，本次已通过，未修改隧道或系统网络。

板块1共13组：接口18次，三套同10题single/dual、每角色最长2次、固定8份/角色batch1/2/4及预热；合计60次QA、最多240次retrieve/1122条生成尝试，预计2—4小时另计等卡/模型检查。曾在聊天初报120次API，已更正为60×4=240，代码清单从始至终为240。板块3为12组、60次QA/1104条生成尝试、0API；主QA冻结预算不变，long单独64K等压力预算。GPU0/1均0MiB/0%/无进程，22:54:30与22:55:00两次确认后启动接口GPU0 worker PID1525244，已产生真实模型输出；后续状态以日志为准，不预报效果。当前两个Full配置文件均不存在，workflow完成Smoke会转waiting_for_full_configuration。未来用户选好后才运行workflow.py --prepare-full partner或bge --cards 1或2，登记明确批准再tmux执行--run；不得自行选择Full或重启failed状态。无Commit/Push。

启动后接口组已完成，父计时129秒；18条尝试中12次实际生成、6次长输入被主QA预算提前拦截（Health最长与Med最长，各三种输入/权重组合），未截断、不属于设备故障。LoRA六条尝试中四次实际生成，两次同样长输入拦截，真实独立PEFT加载已执行；不据此预报医疗收益。22:57:49再次严格归零两次后，队列进入tempomed:partner:lora:single，GPU0。后续仍由后台继续，无需持续轮询。

### 2026-11-16：两种Retriever＋微调Judge的Smoke脚本与CPU准备完成，尚未运行

用户要求准备BGE＋微调Judge、合作方＋微调Judge的单卡/双卡/不同batch Smoke。新增09_s2g_judge/smoke.py与smoke.toml，共用原数据、索引、SetR、Extractor、Reasoner与A4轮/Top20；只路由独立epoch3 Judge，官方文字＋无损来源输入。主QA保留原冻结预算，修复64K等预算只用于独立long组，不带修复格式提示或SetR惩罚。不改旧运行器、底座或任何冻结结果。

已完成真实CPU准备artifacts/runs/02_research/09_s2g_judge/smoke_20261116_01：688项指纹、126条请求、源码快照；检查三套BGE索引与合作方35906/12905/2709块逐项身份。每套均匀选同10题，两种Retriever各single/dual/batch/long；single单卡10题，dual各5题，模块batch用每角色8固定输入×1/2/4加4次预热，long每角色最长2条。另interface为三套各短非空/最长状态×原JSONbase/文字base/文字LoRA，共18次；不是重跑600条开发预测。总25候选组、120次QA，若全部批准最多240次retrieve/2226条生成尝试，不代表已经批准全部。Health batch Judge最长40789 token，batch4有OOM可能；long最大Judge约56848，训练2K的泛化仍未测。

CPU新增10项、全472项检查通过（不是QA正确题数）；检验了两入口三任务两轮循环、Gap/来源、只有Judge用LoRA、batch显式greedy/EOS/左padding、缺失历史输出、输入超限/OOM及写盘停止、严格0MiB两次确认。原throughput批生成器不支持Judge专用kwargs或raw=None，09入口仅复用其trim_generated和统计，独立批实现保存真实输出，无伪造历史答案。生成、QA、适配Trace及API原始响应分别保存；汇报终端表格，不生成额外阅读JSON。

当前smoke.toml GPU/API false、approved_jobs=[]；准备目录没有status.json/run.lock，未监测、未加载模型或调用API。执行前逐组说明范围/预算/预计耗时并明确批准，运行器仅认本批approved_jobs；合作方QA另认API批准，只用环境变量PARTNER_RAG_BASE_URL=http://127.0.0.1:18191，复用原Collection、不上传。模型加载前严格归零等待；出关键错误停自有worker，不操作其他进程。下一2.2.4.3.2建议先接口＋TempoMed单卡两路，再排双卡/long/batch；完整QA默认只有LoRA，未来权重因果对照须在新目录加同文字同预算base组。命令/表格见09 README第6节；无Commit/Push或新训练。

### 2026-11-16：32题补跑验收、汇总更新；下一候选为两种Retriever＋微调Judge

用户要求先验收补跑、更新`docs/中科大脑端口评测/全量评测汇总-2026-11-16.md`，并登记后续BGE＋S2G微调Qwen Judge、合作方＋同一Judge。已完成纯CPU验收：32题从第一轮完整补跑为Tempo12正确/3错/3无效，Health5/1/3，Med2/2/1；合计19/6/7。此前8次最终回答重放另为Tempo3/1、Health2/0、Med0/2；两批无题号重叠，正好覆盖原40道无效题，合计24正确/9错/7无效。

离线回放保存输出的全部93轮，1860条候选的ID/正文/分数/来源/顺序、303条消息/分词长度/解码原文、状态转移/证据位置/文档顺序/停止与最终答案一致；303条中299次生成、4次输入超限拦截。691项保护文件按运行时版本通过；其中local.toml用下条记录的运行前备份，其余逐文件检查。未加载模型张量、未联网或写回旧run；临时验收脚本仅在/tmp。7题无效为Tempo idx227回答41825>32768，Health topic6/159回答53220/52795>49152、topic151 Judge80760>65536；Tempo idx410 Judge非法类别risk_category、idx629提取34号超出1—30；Med qid211 SetR重复输出耗尽8192。

仅内存替换原40题后的混合统计为Tempo574/721=79.61%、Health68/81=83.95%、Med142/284=50.00%，不是统一新配置正式全量，也不是微调Judge收益。原合作方559/721、61/81、140/284及BGE冻结成绩不改。汇总含原所有正式轮次、补跑配置/分类/未解异常/差值与公开参照；Health合并Macro-F1 85.44%、Med40.21%，新增答对分别只在No/更高类，不能宣称全面医学改善。当前补跑与Judge配置GPU/API均false；下一2.2.4.3先审核小批输入与长证据配对，再安排两种Retriever下的Judge消融；若改输入格式/预算需同条件原Qwen对照。此次不追加重测、全量、训练、教师API、上传或Commit/Push。

### 2026-11-16：S2G最终Qwen Judge回接，已完成CPU方案与代码

用户交付/data/wyt/S2G-finetune/checkpoint/qwen_full_gpu1_20261116/adapter，要求先检查再于合作方Retriever消融后排Judge消融；本次不授权新GPU、训练、教师API或上传。已完整阅读该工作区AGENTS/README/handoff/doc/data及实际训练Prompt、加载和greedy实现，只读核对同底座三个分片、r16/alpha32的504张量/33030144参数、adapter两文件和原始/LoRA各300条greedy预测及参数指纹。主F1 .6155→.9153、sufficient辅助F1 .8342→.9153；主指标含空格/下划线类别对齐影响，是开发集而非医疗效果。固定最终epoch3，不选新checkpoint，不重复已完成批次。

新增experiments/02_research/09_s2g_judge（judge.toml/prepare.py/README/登记）及src/medical_conflict_rag/s2g_judge.py：显式pipeline_json原样传递，或官方QUESTION/CONTEXT外层＋完整原句/来源，局部偏移不冒充文章位置；独立Judge实例加载base/LoRA，不装到共享Extractor/Reasoner、不merge。原parse_verdict、空证据充分保护、4轮停止和完整Gap查询不变；严格schema与旧解析兼容率分开，无自动类别修复。实际适配消息与原JSON必须同存新Trace，此入口未接进任何冻结Benchmark运行器。

12个历史长度状态仅按原输入长度选择，转换无损；文字输入中位Tempo1957/Health5552/Med1333，最长56848 token，基本不缩短。训练2048、实际最长1069，不能直接外推长证据；配置列出短/32K/48K/64K候选，未批准运行。新增11项CPU检查覆盖路由、原文/来源、两轮停止/Gap及不合并/未批准不加载；新GPU/API/训练开关均false。下一2.2.4.3先审核6个短非空/长状态三组候选（18次Judge），再同题完整QA、最后全量；原JSON对照格式影响，同文字base/LoRA隔离权重影响，无逐轮医疗Gold不自动计算真实误判充分率。

32题先前获批补跑已于北京时间18:12:30完成：32/32、303次生成、93次retrieve，25个有效回答/7个无效（Tempo15/18、Health6/9、Med4/5；有效不等于正确）。未追加重试或混改正式ACC。结束后691项保护文件及32题身份/数量检查通过，才登记新只读路径paths.s2g_finetune和models.s2g_qwen_judge_adapter_epoch3，并关闭32题当前GPU/API开关；原run不改。旧configs/local.toml原件留在artifacts/runs/02_research/09_s2g_judge/cpu_preparation_20261116_01/local_before_s2g.toml，复查旧run该文件指纹时用此备份，其他资产不变。新09准备命令无需再传--workspace；旧Llama别名未占用。全项目462项CPU检查通过，其余说明见09 README与plan2.2.4；本次无新GPU/API、外部写入或Commit/Push。

### 2026-11-16：40次失败模块重测验收完成，主线继续TreeRAG CPU

partner_repair_calls_20261116_01于北京时间13:20:50—13:35:02完成（14分11秒），GPU0；Tempo22/22、Health11/11、Med7/7均可被原解析器读取。输入超限10、输出耗尽13、格式/逻辑17次原问题均未再阻断；40次消息/原始调用来源/顺序/参数/自然EOS及79项文件指纹独立复查通过，无截断、OOM或新输出耗尽。SetR原9次耗尽现1445—2732 token，Health原4次提取耗尽现1102—1409。只验收固定模块调用，不算新QA准确率，不继续检索/QA或训练。

仍有1次格式warning：Health topic187重复同一个有序选择，原解析器允许，但未完全服从新增只输出一次提示；4次Health提取保留约89.6%—96.3%原句，格式恢复不等于筛选/医学质量改善。峰值已分配34.59GiB/缓存39.86GiB，PID1475560已退出，两卡0MiB/0%/无计算进程。验收后仅清空partner_generation_repair.toml的当前GPU批准，原run中的实际授权、输入输出与历史结果字节不改；不新增报告或计算新ACC，不提交/推送。下一2.1.15.2 TreeRAG固定Chunk的树结构、原文映射CPU准备；若要完整QA补测，GPU/API另批批准。

### 2026-11-16：CPU主线集中TreeRAG，用户确定先固定Chunk适配

用户询问无源码的复现路线，随后明确选择“先固定Chunk做适配版，再补论文分块版”。计划已写入2.1.15：首版TempoMed保留557篇/35906块/721题及ID/正文/来源；按文献独立建树，先做树结构与原文映射CPU接口，再确定建树/意图模型、标题编码和重排。07配置改为treerag_fixed_chunk_adaptation，仍cpu_preparation_only，GPU/API/数据库写入/训练均false。图RAG暂留08准备状态，不同步展开。

论文3.1/3.2、Algorithm1、Figure9/10与附录A.6重新检查；论文仍用BGE-M3，并配Qwen-max与bge-reranker-large，不是替掉BGE权重即成TreeRAG。建议本地Qwen3只为候选，尚未决定/加载；新增标题索引不得覆盖BGE，生成标题不当原文证据。原05仅简化分组/意图fixture，真实建树、标题向量、意图模型与重排尚未实现。原论文中文单文档实验与当前英文多文献适配分别表述；未知参数不冒充作者设置。建议BGE＋同重排器对照，具体实验尚未批准。

只读TempoMed输入与少量来源往返检查通过，22组目录登记检查通过；没有新增GPU/API/下载/建库或报告。下一2.1.15.2补CPU树结构和候选接口；已有40次重测后台授权/范围不扩展、不修改其保护文件。当前进度看本条，较早2.1.14记录是背景。

### 2026-11-16 13:19：40次失败调用重测已获批，GPU0进入启动检查

用户明确回复“批准本批40次GPU重测”，仅此前同40次失败模块固定输入，不继续QA、不调用API、不训练。partner_generation_repair.toml的runtime已记录本批精确run/config批准；manifest保留用户原话及实际范围，40次请求/科学参数/保护文件重新检查一致。旧全量、模型和语料不改，未提交或推送。

自有tmux session=partner_repair_40，socket=artifacts/tmux/partner_repair_calls_20261116_01/tmux.sock，日志同目录run.log；父shell PID1475558、Python PID1475560。首个启动器在模型加载前收到SIGHUP、无调用/结果，改为仅本会话忽略终端挂断后13:18:53开始监测；13:19:24两卡第二次0MiB/0%/无计算进程，选择GPU0。执行入口再次检查原输入、权重及空卡后才加载模型；不把排队/权重检查当成已经完成调用。运行状态与必要输入在artifacts/runs/03_benchmark/common/partner_repair_calls_20261116_01，输出在三套Benchmark各自同名新目录。按用户指令检查，不持续轮询，关键错误停止、不自动重试。

### 2026-11-16：合作方40次失败调用的工程修复版已准备，尚未用卡

用户要求加强格式约束、轻量重复惩罚及扩大输入输出预算，随后要求继续。当前2.1.14.1：独立common/repair_generation.py与partner_generation_repair.toml已准备；仅追加格式说明，保留原题/候选/原句/Gap/来源及原严格解析。SetR新生成内容重复惩罚1.05，JSON角色不加；不是语法约束解码，不保证每次合法。SetR输入32768/上下文40960/输出8192，提取与Judge65536/69632/2048，Tempo和Med回答32768/36864/2048、Health回答49152/53248/2048。原生成器默认行为不变。

40道无效题精确映射到最终采用的原调用：Tempo22/Health11/Med7，对应SetR12/提取5/Judge15/回答8。444项CPU检查通过；仅本地tokenizer复现原长度，新消息最长9174/43357/57156/42415，全部容纳、不截断。共用准备目录artifacts/runs/03_benchmark/common/partner_repair_calls_20261116_01仅requests.jsonl、manifest.json与source_snapshot.tar.gz，保护原始记录及当前代码/本机模型路径配置，不包含权重快照；原始历史结果不改。

下一2.1.14.2为40次固定失败模块重放，不是40题完整QA，不产生新ACC、无API/训练。GPU批准仍false，尚未启动模型或监测队列；需本批明确批准后在任一严格空闲A100上以batch1/BF16/SDPA/greedy执行，间隔30秒两次确认0MiB/0%/无进程。预计20—45分钟另计等卡和权重检查；普通格式异常记录继续、关键错误停止不重试。2.1.14.3再由用户决定完整问答补测，树／图真实建库顺延2.1.15；S2G训练仍由另一对话负责。

### 2026-11-16：转入树／图Retriever复现准备，S2G由另一对话继续

用户确认合作方结果后准备树／图；TreeRAG团队仓库无法提供，改按论文自行复现，不再把等待链接当阻塞。experiments/02_research/新增07_treerag_reproduction、08_medgraphrag_reproduction，各含prepare.py、reproduction.toml和experiment.toml；旧04/05接口草案保留，共用06中的原文适配与retriever_preflight.py，不复制上游。

当前仅CPU准备：38项研究接口测试通过；MedGraph固定d8040c7485ff，206本地Git文件一致、188份Python语法通过，官方检索函数仅假DB/假LLM检查。Tree需补建树/标题编码/意图判断/重排；MedGraph需独立环境/Neo4j、建图模型与Embedding及建库时原文映射。现有推理环境缺Neo4j/LangChain，未安装旧依赖。两配置均不授权GPU/API/数据库写入/训练，prepare.py仅--check，不输出新结果文件。论文Tree-Chunking与固定原文块适配、MedGraph三层额外资料与同语料对照必须分开说明，不自行决定协议。

用户反馈S2G微调消融已在另一对话运行，本项目不重复启动、不声称新Judge成绩；检索后端先固定原Prompt-only Judge，后续再单独组合。当前plan2.1.13，下一2.1.14确定小规模建库模型、数据与预算，再由用户批准真实GPU/API。合作方三套全量及BGE冻结结果不变；本次不提交/推送。

### 2026-11-16：合作方三套Full正式汇总已按用户要求保存

新目录docs/中科大脑端口评测/仅一份全量评测汇总-2026-11-16.md，包含本轮及全部此前正式轮次、BGE/具体模型公开参照差值、Med类别变化、异常与运行时间、原始材料位置。分类任务重新计分/逐题变化及TempoMed三批原预测对应检查通过；TempoMed合计运行9小时25分43秒，不把末批317题的4小时当全量耗时。Benchmark记录索引已链接，历史实验文件/分数未改。当前2.1.12完成，下一2.1.13确认模块对照；本次仅文档，无GPU/API或Commit/Push。

### 2026-11-16 10:55检查：Med合作方全量完成，140/284（49.30%）

partner_full_A_20261115_01实际运行01:03:08—04:14:30，共11482.30秒＝3小时11分22秒；GPU0/1各142题全部保存，父1433209及worker1433281/1433282均退出，tmux正常结束、两卡0MiB/0%/无计算进程。CPU独立检查50项保护文件、284题身份/有序合并/无重复遗漏、预测指纹及重新计分均通过，不改原输出或补跑。

合作方140正确/137正常错答/7无效，ACC49.30%、Macro-F1 40.09%；冻结BGE138正确/140错/6无效，ACC48.59%、Macro-F1 40.58%。净多对2题、ACC+0.70个百分点，Macro-F1低0.49个百分点，不能称明显或普遍改善。156题判充分、121题到4轮后回答，另7题普通异常全部计入284题分母。峰值已分配显存29.33/29.36GiB。

7条异常：输入超限3题（Judge qid14、Reasoner qid209、Extractor qid245）；SetR2题（qid75最终选择格式异常，qid211无有效最终选择且输出未自然结束）；Judge qid214未知Gap类别；Reasoner qid183缺citation_ids数组。保留原始输出，不自动修标签、解析或重跑。常规进度/结果只在聊天汇报，不新增实验MD/JSON总结，不自动Commit/Push或追加GPU/API。当前2.1.11已完成，下一2.1.12汇总三套Retriever对照并由用户决定后续实验。

### 2026-11-16 01:02：Med合作方284题全量获批，已挂tmux

用户明确“可以启动全量”。本批只跑Med原284题、329篇/2709块既有smk_medevidence_full_v1_test；双卡142＋142、每卡batch1/BF16/SDPA/greedy，策略A/最多4轮/Top20，原SetR/Qwen/Prompt/完整Gap/来源及预算不变：提取/Judge32768/36864，SetR/回答16384/20480，输出4096/其余1024。GPU批准与精确284题/最多1136次retrieve的API批准01:01登记，不含新上传/训练/batch8或后续批次，不复用Smoke答案。50项保护文件及题目/分卡/预算/语料/入库凭据CPU检查通过，现有隧道healthz返回ready=true/medical-prod-v1；不把该profile当实际模型/索引版本已确认。

01:02:34已挂tmux，session=med_partner_full，socket=artifacts/tmux/med_partner_full_20261116_01/tmux.sock，父PID1433209。独立start.sh只执行Med全量，不重复批量Smoke；两卡01:02:34首轮均0MiB/0%/无计算进程，入口每30秒连续两次确认后自动跑。结果artifacts/runs/03_benchmark/medevidence/partner_full_A_20261115_01/（准备日期命名，实际11-16运行），总run.log及gpu0/gpu1各run.log，逐轮输入输出/证据/引用/预测保留。预计4—6小时另计等卡；运行期间Windows VPN及SSH隧道需保持。普通异常记录继续，OOM/网络/身份/I/O等关键错误停止不重试。不要修改本批绑定的代码/config/数据；既有BGE/Smoke记录不改，未自动Commit/Push。下一2.1.11验收全部284题，与BGE138/284（48.59%）比较。

启动确认：01:03:04双卡第二次完全空闲检查通过，01:03:08父状态workers；worker1433281/1433282各142题已启动，0旧预测复用，50项保护文件写入父manifest。01:03:45两卡实际占用约23GiB，均处于setr_and_qwen_load、0/142题；尚无正式结果。后续按用户指令检查，不持续轮询或修改绑定文件。

### 2026-11-16 00:58检查：Med batch1/2/4全部完成

本批00:53:22正常结束，含空卡确认约23分19秒，父1431769/worker1431827均退出，两卡0MiB/0%且无计算进程。4次预热＋56次计时调用/96份输出齐全；每组同32份角色＋请求身份、无遗漏重复，53项保护文件及1份子配置指纹通过。batch1/2/4各耗时260.31/414.12/624.64秒，峰值已分配显存25.67/29.82/37.14GiB，均0格式异常/0输出耗尽/0OOM。batch2/4较batch1分别19/18份原始token输出变化，解析视图15/13份变化；不等于最终QA错误或准确率变化。batch1本批最快、显存最低，后续完整QA仍每卡batch1。原始数据在partner_suite_med_batch_20261115_01/batch/gpu0/，不覆盖任何旧结果。Med284题全量配置及API批准复查仍false，未自动接续、无新API或GPU任务；当前2.1.9完成，下一2.1.10由用户确认全量。

### 2026-11-16 00:30：Med剩余batch Smoke获批，已挂tmux

用户明确“可以跑smoke”。仅启动partner_suite_med_batch_20261115_01的Med同32份历史输入batch1/2/4，另4次角色预热；不重复已完成的单/双卡10题及长输入，不请求API、不追加284题全量或训练。53项保护文件启动前一致，沿用SetR/Qwen、BF16/SDPA/greedy及原预算，预计20—40分钟另计等卡。父manifest已记录本次明确范围与批准时间，旧失败/完成记录不改。

独立启动器artifacts/tmux/partner_suite_med_batch_20261115_01/start.sh，只含Smoke命令；未使用会接全量的旧顺序启动器。00:30:02挂tmux，session=med_partner_batch，socket在同目录，父PID1431769；00:30:03和00:30:33两卡均0MiB/0%/无计算进程，两次确认后选择GPU0，worker1431827启动。00:30:57进入load_models，尚无计时结果。进度看该目录run.log/status.json；子任务结果在artifacts/runs/03_benchmark/medevidence/partner_suite_med_batch_20261115_01/batch/gpu0/。关键错误停止不自动重试，结束后只验收耗时/显存/格式与输出变化，不当新QA准确率。Med partner_full.toml GPU批准和full_approval_20261115_01.json API批准复查仍false；下一2.1.10验收后再确认全量，不自动接续。

### 2026-11-15：Med后续Smoke与全量CPU准备完成，尚未启动

用户要求“准备一下后续的Med smoke和全量”，仅准备，不视为新GPU/API批准。已完成的Med单卡10题5/10、双卡同10题4/10、8次长输入不重复；batch8已取消。共用partner_suite.py增加--batch-only --dataset medevidence，仅单卡重放同32份真实消息测1/2/4，4次预热＋96份计时输出，无API/新QA分。准备目录artifacts/runs/03_benchmark/medevidence/partner_suite_med_batch_20261115_01/，execution_groups=['batch']、GPU批准false、无status/worker，32份原消息预算和指纹检查通过；不复制另一个运行器、不恢复旧STOP批次。

Med全量配置experiments/03_benchmark/medevidence/partner_full.toml，计划run=partner_full_A_20261115_01（Med目录下，不是Health同名run）；原284题/329篇/2709块，双卡142＋142、每卡batch1、4轮/Top20，BF16/SDPA/greedy；提取/Judge32768/36864，SetR/回答16384/20480，输出4096/其余1024，模型/提示词/Gap/来源/分类评分与BGE原版一致。复用smk_medevidence_full_v1_test和已完成导入日志，不重传、切块或改标签。全量API模板在原导出包full_approval_20261115_01.json，精确284题/max1136次retrieve，approved=false；GPU配置同样false。common双卡入口的--check允许只读检查待批准模板，真实执行仍强制已批准，未伪造或落盘为通过。

全436项CPU检查通过；全量284题及142＋142分卡/原预算/Prompt/语料和完整入库凭据检查、10题×预设2轮接口通过。batch预计20—40分钟，284题双卡batch1预计4—6小时，均不含等卡。顺序启动脚本artifacts/tmux/med_partner_next_20261115_01/start.sh已准备并bash -n通过，未挂tmux；其逻辑先补批量Smoke，再等双卡跑全量，关键错误不自动重试或启动后一步。当前2.1.8准备完成，下一2.1.9用户明确批准后才登记batch父manifest GPU、Med全量GPU和API批准并启动。新代码扩展均在历史Health完成后进行，历史源快照、配置、预测、日志保持不变；Health最终预测指纹复查仍一致。无新模型加载、API/GPU、上传、训练、Commit/Push或额外报告。

### 2026-11-15 23:41检查：Health合作方全量完成，61/81（75.31%）

partner_full_A_20261115_01于22:41:24正常完成（21:38:50开始，3754.3秒＝62分34秒）；GPU0/1分别41/40题全部保存。父1425903及worker1425975/1425976均已退出，tmux正常结束、两卡0MiB/0%。独立CPU检查50项保护文件、全部81题身份/无重复遗漏、父有序合并与两卡逐行一致、预测文件指纹及重新评分均通过，未改原预测或补跑。

本轮正确61、正常错答9、无效11，ACC75.31%、Macro-F1 81.00%；冻结BGE r1正确57/错15/无效9，ACC70.37%。本轮净多对4题、+4.94个百分点；逐题8题由未答对变正确、4题由正确变未答对。主分母仍全部81题，不用有效子集87.14%替代主成绩。每卡峰值allocated约32.69/32.85GiB。45题充分停止、25题到4轮后回答，另11题普通异常全部保留。

11条异常：Judge输入超过49152的4题（6/160/179/184），Reasoner输入超过32768的2题（154/186）；Extractor未自然结束4题（143/151/159/167）；SetR最终选择标记冲突1题（187）。输入超限不截断，不修改解析或重算为有效答案。用户只要求进度，结果在聊天汇报，不另开实验MD或JSON总结；原始记录在本run，父manifest的score及predictions.jsonl为最终结果，逐轮数据在gpu0/gpu1。没有自动启动Med、API或新GPU。下一步可基于此结果确认Med合作方全量或先检查异常，仍需具体用户指令。

### 2026-11-15 21:38：用户批准Health batch1全量，已挂tmux

用户在Health Smoke效果讨论后明确“那就batch1全量”。按当前话题只启动Health全部81题，不包含Med。新增独立partner_full.toml与full_approval_20261115_01.json，复用smk_healthcontradict_full_v1_test和_01导入凭据，不重新上传；API批准精确81题、最多324次retrieve，只允许retrieve。原文/题面/来源与冻结BGE相同，标签、发布stance及配对名单隔离；不复用Smoke答案，原BGE/Smoke所有记录不改。

复用原common/run_dual_classification.py及run_classification.py，增加Health已批准合作方全量分支，沿用已测OnlinePartnerPorts；无需另复制Pipeline。全量父入口检查同后端单卡Smoke的模型/预算/Prompt和语料映射，逐卡41/40题，各max164/160次API；每卡batch1、BF16/SDPA/greedy、4轮/Top20，提取/Judge49152/53248、回答32768/36864、SetR16384/20480，输出4096/其余1024；普通异常保留继续，关键错误停止、不重试。只新增运行记录整理与范围检查，不改模型Prompt、权重或评分。新增CPU范围/预算/未获批不启动测试，全432项通过；81题分卡与10题×预设2轮接口检查通过。

run=artifacts/runs/03_benchmark/healthcontradict/partner_full_A_20261115_01/，总run.log及gpu0/gpu1各run.log。入口会合并有序predictions.jsonl并在父manifest保存score；每卡保存原始模型调用和Trace。tmux socket=artifacts/tmux/health_partner_full_20261115_01/tmux.sock、session=health_partner_full、父PID1425903；21:38:00与21:38:30两卡均0MiB/0%/无计算进程，两次确认通过。启动前healthz200/ready=true，预计约1—2小时另计等卡；Windows VPN/SSH现有隧道是实时检索依赖，不改网络配置。启动后不得修改绑定的代码/config/数据。下一步2.1.7验收全部81题、对比BGE57/81（70.37%）及错误/成本，再决定Med全量；不自动提交或扩展训练。

### 2026-11-15：用户取消batch8，未重启实验

用户明确“那就不跑batch8了”。Health的batch8 OOM记录保留、不重试；Med尚未运行的batch8取消。两套partner_smoke.toml及共用队列的未来执行范围已改为batch1/2/4；禁止旧含8计划自动重启。_01/_02的manifest、逐卡配置、源码快照、原始结果及异常日志均不改。已完成的6组及Health batch1/2/4不重跑；剩余仅Med batch1/2/4可考虑补测，尚未启动或登记新GPU批准，正式全量仍另批。

### 2026-11-15 20:58检查：6组完成，Health batch8在提取器OOM，队列已停止

用户询问报错。_02于20:29:13在Health固定输入batch8的Qwen extractor发生OutOfMemoryError，父队列20:29:15 failed并停止后续，不是在线接口初始化问题。8份输入各11750—24330token，padding宽24330；错误报告当前进程用75.48GiB、空闲3.76GiB，还需分配8.82GiB。状态stage=batch8_setr仅为上一个成功步骤，实际错误以batches.jsonl的role=extractor及堆栈为准。GPU0/1目前0MiB/0%、本批父1420536与worker1422676均退出；旧持续只读监测1269947仍在，实验执行队列没有自动重启。

已完成6/8组：Health单卡10题1112.7s、5正确/1错误/4格式异常；双卡同题578.6s、4正确/2错误/4格式异常，约1.92倍加速；Med单卡1063.5s、5/10正确、无格式异常，双卡622.3s、4/10正确、无格式异常，约1.71倍。各套单/双卡都有3题answer字段变化，不能宣称只改变速度且结果完全相同，具体原因待检查。两套长输入各8次均格式通过、无输出耗尽，峰值32.79/29.11GiB。全量粗估Health单/双2.41/1.20h，Med8.11/4.62h，样本仅10题且Health4题无有效答案，估时有偏差，不自动正式全量。

第7组Health batch保存了batch1/2/4全32份固定输入结果：359.98/827.16/824.09s，峰值28.95/41.83/61.15GiB，格式异常0/2/0；batch2/4分别17/19份原始token输出与batch1不同。batch8仅SetR8份成功，提取8份OOM、Judge/回答未运行，不能将部分记录当完整32份吞吐或把SetR峰值当OOM峰值。第8组Med batch未开始。建议保留全部已完成记录、QA仍每卡batch1，不重试Health batch8；若继续，仅另批准备Med batch对照并获GPU批准。当前仅检查/聊天汇报、更新交接状态，无新增GPU/API、无改权重/数据/历史记录或新报告。CPU重新检查两套全部保护文件及4组完整10题题单均通过。

### 2026-11-15 18:43：用户批准修复后的8组队列，_02已挂tmux

用户明确回复“批准修复后的8组队列，空卡自动跑”。已先检查两套_02所有代码/数据指纹（Health54项、Med53项）及原入库凭据均匹配；现有隧道healthz=200/ready=true。两份_02父manifest于18:43:11登记新批准，不改原_01结果/审计/语料，不重新上传。429项CPU检查及原题/预算不变；本轮没有修改执行代码或重复启动任何旧失败任务。

后台：artifacts/tmux/partner_suite_20261115_02/tmux.sock，session=partner_evidence_suite，父PID1420536，18:43:11启动；run.log及status.json在同目录。18:43:13、18:43:43宿主GPU0/1均0MiB、0%、无计算进程，连续两次通过，已进入Health单卡10题GPU0，启动确认时在model_file_checks阶段。保留原8组队列：两套各单卡10题/双卡同10题/8次长输入/同32份输入batch1/2/4/8；每次按需要等任一卡或两卡完全空闲，不限时等卡。原Health CPU检索只读复用，Med后续1次CPU检索仍在批准范围；不重新上传、不自动追加正式全量/训练；关键错误停止，不自动重试。各套逐组记录在artifacts/runs/03_benchmark/<dataset>/partner_suite_20261115_02/。下一步2.1.6：聊天汇总速度/显存/输出变化与两套正式全量时间估计，再申请正式全量。

### 2026-11-15 18:28：首组在问答前停止；在线端口已修复，新队列待确认

上条启动的首组于18:24:28停止：本地ModelPorts初始化要求retriever.encoder，而PartnerRetriever没有本地编码器。SetR/Qwen权重加载成功，但未运行任何题目、model_calls/预测为空；父队列18:24:30 failed，未自动重试。原批次所有日志、状态、源码快照保持不变。修复共用分类入口：本地BGE仍走ModelPorts，合作方走已有OnlinePartnerPorts；新增CPU用例直接检查不依赖encoder的真实端口构造、分类/引用检查、资源队列及重启授权限制，429项测试通过。

修复后的两套CPU准备在artifacts/runs/03_benchmark/<dataset>/partner_suite_20261115_02/，manifest.runtime.gpu_execution_approved均false，尚未启动。仍同8组、同题/模型/预算；复用_01的完整入库日志，不上传第二次。Health已完成的1次CPU检索也只读复用；Med尚需1次CPU检索，总API上限每套81不增加。代码/数据指纹已重新封存。本轮已通过异步问题申请修复后同范围GPU确认；按AGENTS关键错误停止及修复后批次要求，不将旧自动空卡授权当作失败后的重试批准。若收到批准，先在两份_02父manifest登记明确授权，再用common/partner_suite.py --execute --run-id partner_suite_20261115_02挂新tmux，仍严格0MiB/0%/无进程两次确认；不得覆盖_01或重新导入。

### 2026-11-15 18:24：Health/Med独立库已建好，两套Smoke队列已启动

用户明确要求除TempoMed外两套也做单/双卡Smoke、长输入和batch1/2/4/8，空卡自动跑；另通过问答明确批准两套公开语料上传至独立测试Collection及小规模检索。Health 1840篇/12905块（52.89MB），Med 329篇/2709块（10.46MB），均已导入smk_<dataset>_full_v1_test，状态succeeded、全部插入/无跳过。无答案/立场/配对名单进入上传正文；复用原块与来源、不切块。原approval.json不覆盖；每包新增suite_approval_20261115_01.json记录本批传输批准，license_review_status仍not_reviewed，不伪造许可已完成。

共用入口experiments/03_benchmark/common/partner_suite.py，每套配置partner_smoke.toml。共8组：Health单卡10题、Med单卡10题；两套各双卡同10题5+5；两套各8次历史真实长输入；两套各32条固定消息测batch1/2/4/8（各角色预热1次不计测速）。QA每卡batch1、4轮/Top20，沿用各自BGE原模型/提示词/循环/评分；Health提取/Judge48K、回答32K，Med32K/16K，SetR均16K，输出4096/其余1024。长输入/batch只测生成，不新算QA分；Health所选最长48649token、Med31229token。QA最多每套80次API＋1次CPU检索，未授权81/284题正式全量或训练。427项CPU检查通过，含分类答案/引用严格检查、单卡绕过双卡等待、建库凭据与范围。

tmux socket=artifacts/tmux/partner_suite_20261115_01/tmux.sock，session=partner_evidence_suite，父PID1419470，日志同目录run.log，status.json记pending/completed。各套结果artifacts/runs/03_benchmark/<dataset>/partner_suite_20261115_01/，每组gpuN内有模型输入输出、Trace、预测/固定调用。18:22:58及18:23:29宿主两卡均0MiB/0%/无计算进程，连续两次通过；Health首题CPU检索20条候选的ID/正文/来源/顺序映射通过；18:23:41首组Health单卡GPU0 worker1419529启动，18:24处于模型文件检查，不能当作QA已完成。队列严格等完全空卡，按可用卡数挑已就绪组，不超时等卡、不抢占、不清理其他进程；OOM/网络/身份/I/O等关键错误停止全队列，不自动重试。禁止运行中修改已封存source/input/config；代码和数据指纹在父manifest，逐卡配置由worker_configs绑定。没有commit/push或改冻结Baseline。

### 2026-11-15：22条异常已分类，下一准备Health合作方对照，尚未上传

用户要求判断是否补跑异常，若仅作Baseline则继续下一Benchmark。逐条检查源Trace/模型调用：SetR 9条＝8条到4096输出上限＋idx611多处Final Selection标记（严格解析拒绝）；Judge 9条＝8条非法Gap category＋idx562判充分但gap_items非空；回答4条＝idx143/226/526用文段ID代替本次证据引用ID、idx182输入18053超过16384。异常率22/721=3.05%，BGE r2为23/721=3.19%。建议不补跑，冻结77.53%；改预算/解析后只补失败题会偏离同口径比较。未发现整批题目/候选错配，未自动改分或补写答案。

按原顺序先HealthContradict。新增共用离线导出`experiments/03_benchmark/common/prepare_partner.py`；共用合作方客户端增加独立文本Benchmark Schema与数据集/Collection/传输批准约束，保留原TempoMed分支。新包`artifacts/data/exports/partner_rag/healthcontradict/v1/`含windows/full的chunks/queries/manifest、linux_only/chunk_sources及未批准的approval.json，共5份必需数据文件；1840篇/12905块/81题，上传JSONL约52.89MB，复用冻结BGE原文/顺序/ID、不读取标签、不切块。独立CPU检查与原BGE索引candidate_ids/corpus_sha256相同、全部来源可还原；422项CPU测试通过，含不读答案、禁止跨数据集/集合与未批准传输、只检索批准Query子集。5个固定Query topic6/105/143/170/199，Top20及关闭BM25/Rerank/Fusion/Sub-question、radius0/debug沿用；候选Collection=`smk_healthcontradict_full_v1_test`。

当前仅CPU准备，未请求合作方API、未上传、未用GPU。approval.approved与data_transfer_approved均false，license_review_status=not_reviewed，不继承TempoMed许可暂挂或上传授权。下一步需明确本批新数据传输：导入新集合、轮询状态、5题纯检索检查（无GPU）；完整Health分类QA在线Adapter与新GPU批次随后准备，不可把TempoMed MCQ评分直接用于Health。后续保持Health原81题及48K提取/Judge、32K回答预算，对照BGE r1 57/81（70.37%），不自动启动全量。

### 2026-11-15 17:35检查：合作方Retriever全量已于11:13完成，559/721（77.53%）

`partner_multiturn_full_20261115_01`在11:13:22正常结束，exit_code=0、state=completed，pending_groups为空。两卡分别完成159/158题，合并此前45+359条后共721条；独立CPU检查确认无漏题/重复、合并行与三批源记录完全相同、题面/选项与冻结BGE r2一致，重新评分与manifest一致。标签文件含三种选项视图，评分必须按本批721个shuffle_1 Question ID筛选。

本次正确559、错误136、格式异常22、弃答E4，ACC77.53%；BGE r2为546/143/23/9、75.73%，净增13题、+1.80个百分点。逐题比较：508题两者均正确，124题均未答对；51题由未答对变正确，38题由正确变未答对。停止原因为充分453、到4轮246、SetR格式9/Judge格式9/回答格式4；不把22条异常丢弃或自动补跑。原始分卡日志、模型输入输出与逐轮Trace保留三批原处，最终有序预测在新run的full/predictions.jsonl、总评分在manifest.json的groups.full.score；不生成额外阅读JSON或新MD报告。

17:34宿主检查父1392548与worker1392691/1392692均退出、tmux正常结束、GPU0/1均0MiB/0%/无计算进程，未追加其他GPU或训练。下一步聊天汇报完整对照，按用户要求再整理正式记录或检查51题改善/38题退步及22条异常；不自动改冻结配置或重测。

### 2026-11-15 07:10：保留404条，用户批准续跑剩余317题

第二批`partner_multiturn_full_20261114_02`于04:25:36—40因两卡retrieve请求TimeoutError停止；新增GPU0 178条、GPU1 181条，共359条。加首批45条，总404条完整题目记录（12条无最终答案的普通格式异常同样保留），剩余317题。宿主确认旧父1369246和worker1369330/1369331均退出、两卡0MiB/0%，healthz=200/ready=true。仅确定检索超时，不推断VPN或服务端具体原因。

用户明确“续跑一下，中途断了”，已批准本次同参数续跑。直接复用现有续跑入口，无新代码改动；resume_runs含前两批。419项CPU测试及实际628文件/404复用+317待跑/题面与配置/无重复遗漏检查通过，API仅批准317题/最多1268次retrieve，最多4121次生成。新run=`artifacts/runs/03_benchmark/tempomed/partner_multiturn_full_20261115_01/`，两卡159+158、每卡batch1，原权重/Prompt/预算/A策略/4轮/Top20不变，预计约4—5小时另计等待与加载。旧结果/Trace/快照保持字节不变，最后合并721题统一评分。

07:10:22启动tmux/session `partner_multiturn_full_20261115_01`，socket=`artifacts/tmux/partner_multiturn_full_20261115_01.sock`，父PID1392548。主日志run.log、分卡日志full/gpu0/run.log与full/gpu1/run.log。启动确认CPU文件检查中，后续严格等双卡0MiB/0%/无计算进程/连续两次，不限时。普通样本异常继续，网络/OOM/设备/身份/I/O关键故障停止，不自动重试、上传、训练或追加其他实验；需保持Windows VPN与SSH隧道在线。

07:11:27双卡严格归零连续两次确认通过，已派发worker1392691/1392692，父status=running/stage=full，questions_reused=404、new_questions_total=317；当前子任务初始化，尚未报告新增完成题数。独立持续监测PID1269947存活。

### 2026-11-14 23:44：用户批准续跑，剩余676题已挂新tmux

用户明确“续跑一下，我看这边SSH没问题”。只读healthz=200/ready=true、两卡归零，未擅自改网络。复用run_multiturn.py增加独立续跑与合并：master的resume_runs指向原01；旧45条全保留（43条有最终答案、2条格式异常不重跑），剩余676题双卡各338、每卡batch1，最终按原顺序合并721题后统一评分。只改调度，原模型调用/Prompt/数据/预算/4轮/Top20不变；历史代码在旧source_snapshot保留，来源对比仅允许调度入口这个文件发生变化。419项CPU测试、实际618文件/45复用+676待跑/无重复遗漏及API范围检查通过，批准仅2704次retrieve、8788次生成，不训练、不上传、不自动重试。

新run=`artifacts/runs/03_benchmark/tempomed/partner_multiturn_full_20261114_02/`，23:44:31启动tmux/session同名，socket=`artifacts/tmux/partner_multiturn_full_20261114_02.sock`、父PID1369246；config/pipeline/approval/launch在新run，run.log为主日志，派发后full/gpu0/run.log和full/gpu1/run.log。启动确认CPU准备中，不冒称推理完成；严格等双卡0MiB/0%/无计算进程/连续两次，不限时。普通异常继续，关键故障停整批，用户后续要求再查。按45题实际速度预计余下约10—12小时，须保持Windows VPN与SSH隧道在线；独立纯监测1269947继续保留。原01与所有结果/许可记录不改。

23:45:36双卡严格归零连续两次检查通过，已派发worker1369330/1369331；父status=running/stage=full，questions_reused=45、new_questions_total=676，manifest确认新执行676题。此时为子任务初始化，尚未汇报新增完成题目。

### 2026-11-14 23:35检查：721题批次已因检索断连停止，保留45条记录

`partner_multiturn_full_20261114_01`在22:38:28由GPU0的idx50第2轮POST /retrieve抛RemoteDisconnected（远端无响应即关闭连接），父队列22:38:32按关键网络故障停止整批，exit_code=1、STOP存在。GPU0保留25条、GPU1保留20条预测，共45/721（其中43条有最终答案，2条为Judge/SetR格式异常，仍占正式题目分母）；剩余676题无完整预测，包含中断中的idx50/41。未见OOM，不能把该网络故障归因于模型或确定为VPN问题。

宿主确认父1364698与worker1364826/1364827均已退出、tmux结束、两卡0MiB/0%/无计算进程。GPU1的status仍写running是被父终止前的最后快照，不是活跃进程。23:35只读healthz=200/ready=true、18191仍仅监听loopback，表明当前健康接口已恢复，不证明全量检索持续稳定。原运行/Trace/状态和45条结果不改，不自动重试；后续需准备保留45条且只续剩余676题的独立批次，再按新增GPU要求明确确认，不直接重跑721或将格式异常2题偷偷补跑。

### 2026-11-14 21:55：本批721题全量已获批准并挂tmux启动

用户明确“开始挂tmux跑，非意外不停全量”。已将本批GPU/API批准绑定独立run `artifacts/runs/03_benchmark/tempomed/partner_multiturn_full_20261114_01/`；config/pipeline/approval及launch.py都在该目录，执行模式仅full、721题shuffle_1、GPU0/1各361/360、每卡batch1、冻结r2的A策略/4轮/Top20/完整Gap/来源/16K与32K预算，最多2884次retrieve/9373次生成。普通格式、空证据和逐题异常留存后继续；OOM、断网、引擎/设备、身份或I/O等关键故障停整批，不自动重试或追加实验。

北京时间21:55:18启动tmux/session `partner_multiturn_full_20261114_01`，socket=`artifacts/tmux/partner_multiturn_full_20261114_01.sock`，父PID1364698；只读宿主确认存活。启动时仍在CPU全量文件检查，不能当作GPU问答已完成；runner随后等双卡严格0MiB/0%/无计算进程/连续两次，不限时。主日志run.log；派发后分卡日志full/gpu0/run.log和full/gpu1/run.log。预计约一晚，取决于轮数和隧道稳定性；Windows VPN/隧道需保持。416项CPU测试及608文件、721题题面/选项与冻结r2的一致性先前通过，旧结果/模型/许可成果不改。独立持续监测1269947仍保留。

21:56:22父队列已确认GPU0/1均0MiB/0%/无计算进程、连续两次，派发full组worker1364826/1364827；21:56:52父status=running/stage=full，两份分卡日志已建立，子任务启动检查中，尚无完成题数。不把父任务派发或曾经空卡等同模型已完成加载。

### 2026-11-14：全量双卡batch1准备完成，尚未启动

用户选定每卡batch1，要求先复核全量；独立配置已在`partner_multiturn_full_20261114_01/`，GPU/API批准仍false，未启用执行队列。416项CPU测试及实际721题/35906块/557篇一致性检查通过；题面/选项与归档r2完全相同，计划双卡361+360，最多4轮、Top20，其他模型和预算不变。下一步范围与路径见plan第2.1.4.8节；不能把“准备跑全量”记录成已批准并启动。原持续监测仍独立，运行前要求双卡0MiB/0%/无计算进程/连续两次；不沿用Smoke的执行批准。

### 2026-11-14 21:28：已批准Smoke全部完成，未启动721题

`partner_multiturn_smoke_20261114_03`严格0MiB条件连续两次通过，19:47:45派发dual、19:54:13派发batch_single，20:24:42正常结束（exit_code=0、pending_groups=[]）。dual同8题全部完成，6对/2错/0格式异常/0length，最终选项与原single逐题一致；idx521从4轮变3轮，其余轮数相同。dual组355.14秒，单卡原组736.22秒，轮数差异使该对照不能完全归因于双卡并行。batch1/2/4/8固定输入重放均完成，各32输出、无格式或length异常；较大batch未加速，不能据此改全量配置或宣称QA成绩。原long与single结果保留，原被中止batch不计完成。

本次只读宿主检查两卡均0MiB/0%、无计算进程；独立持续监测PID1269947/session `partner_gpu_watch_20261114_02`仍活跃，日志在上述新run/monitor.log。执行队列已因全部完成正常退出，并非失去监测；没有待执行已批准组，不自动追加Full或训练。下一步向用户汇报测速并确定全量安排；721题需单独明确授权。

### 2026-11-14 15:19：用户要求完全归零，已撤回容差并停下当前batch

用户明确“等双卡中有一个卡显存完全空再跑”。最新条件为0MiB/0%/无计算进程/连续两次确认，6MiB也继续等；单卡等任一张、双卡等两张。AGENTS已置顶，16MiB旧设置撤回。仅停止本项目父1266847，其清理自身batch worker1268496；未操作GPU0其他任务、未重置GPU或清理6MiB。原14_02以KeyboardInterrupt保留，不覆盖结果。

旧long已在15:13:48完成8次固定输入调用：0无效/0length、峰值29.23GiB；它不是8题QA成绩，不重跑。batch被用户指令中止，仅保存6个输出序列（4预热＋2条batch1测量），不能当作完整batch结果；后续在归零卡上重新完成该组，原partial记录保留。原single 8题6对/2错继续保留。

416项CPU检查通过，新增实际队列拒绝6MiB及0阈值传给子任务检查。续排允许原批准组的有序子集，以跳过已完成long；不更改权重/Prompt/预算。15:19:58启动新run `artifacts/runs/03_benchmark/tempomed/partner_multiturn_smoke_20261114_03/`，仅剩dual同8题＋batch_single32固定输入按1/2/4/8，最多32次retrieve；不含Full或训练。新监测session=`partner_gpu_watch_20261114_02`、PID1269947、monitor.log；新队列session=`partner_multiturn_smoke_20261114_03`、PID1269958、run.log。socket各在artifacts/tmux，monitor.pid在新run。新0阈值监测已确认正常输出后，才退出旧16阈值监测1266837。首次GPU0忙、GPU1仍6MiB，均未就绪；队列不限时等卡、按可用卡数选择组，关键错误仍停，不自动重试。

### 2026-11-14 15:09：监测与按可用卡调度队列同时启动

用户明确要求剩余单/双卡Smoke有卡空就跑，保持监测和队列同时活跃。仅剩dual（同8题4+4）、long（四角色各2条，共8次）、batch_single（32固定输入按batch1/2/4/8＋4预热，共132输出序列）；single原8题6对/2错不重跑，不包含721题或训练。预计剩余计算30—75分钟，另计加载/等卡；模型、Prompt、4轮/Top20及16K/32K预算不变，最多32次retrieve。

旧14_01在waiting_dual且无worker/模型调用时，仅对本项目父PID1233620发SIGINT退出，以安全更新调度；旧日志/status/快照保留。新策略queue_policy=available_cards_first：有双卡优先双卡，只有一张则跳过dual执行long/batch_single，单卡组做完再等双卡；不同时混跑本项目组。仍不限时等卡，关键错误停整批，不重试或降batch。GPU1完整nvidia-smi表显示无运行进程、0%利用率、6MiB残留；本批显式max_idle_memory_mib=16，仍要求0%利用率、无计算进程、连续两次确认。其他配置默认0不变；设备身份未知/异常不当空卡。415项CPU检查通过，包含实际资源选择、跨组不重复、子进程卡号/阈值、进程/利用率阻止启动和原关键错误停止。

15:09:42在新run `artifacts/runs/03_benchmark/tempomed/partner_multiturn_smoke_20261114_02/`启动两个独立tmux：监测session=`partner_gpu_watch_20261114_01`、PID1266837、monitor.log/monitor.pid；队列session=`partner_multiturn_smoke_20261114_02`、PID1266847、run.log/status.json。socket各在artifacts/tmux。新监测已正常输出两卡快照后，才停止旧纯监测714087；新监测独立持续，不随模型任务完成退出。15:10:12新监测确认GPU1空闲；队列15:10:16首次确认GPU1 1/2，stage=waiting_available，尚无模型调用。原先monitor旧路径不再更新，查看本新run的monitor.log和run.log。独立批准/配置在新run，原数据/许可成果/冻结结果不改。

15:10:46队列连续两次确认GPU1可用，已跳过dual派发long：父stage=long，worker PID1267102，物理GPU1，long/gpu1/run.log。15:11检查尚在加载前CPU检查，无已完成调用；不要将派发成功当作生成完成。监测与队列均已活跃，不再停在等待双卡。

随后宿主确认监测1266837、队列1266847、worker1267102均存活；long子status=running/load_models、batches_completed=0，GPU1实际显存26991MiB、利用率96%、唯一计算PID1267102，已实际用卡，不只是等待。尚不预报压力测试结果。

### 2026-11-14：修正队列12小时超时，原剩余三组不限时等卡

用户再次查进度时发现：纯监测PID714087仍存活，但`partner_multiturn_smoke_20261113_03`已于11-13 22:49:50因默认12小时上限在waiting_dual退出（TimeoutError），没有任何新增模型/API执行。旧记录不改，single原8题仍6对/2错。已向用户说明之前遗漏队列等待上限，与持续等卡要求不一致。

仅修正等待：watch_gpu.wait_for_idle支持max_wait_hours=None；多组入口runtime.idle_wait_hours=0转换为不限时，其余入口原12小时默认不变。有限超时、不限时超过旧上限仍等、实际入口传参及非法配置的CPU检查通过，全408项通过；显存必须0、利用率0、无计算进程的空闲标准不变，不修改网络或其他研究者进程。

12:58:27启动新tmux/session `partner_multiturn_smoke_20261114_01`，socket在artifacts/tmux，父PID1233620；run/log/config/独立API确认均在`artifacts/runs/03_benchmark/tempomed/partner_multiturn_smoke_20261114_01/`。只续排dual→long→batch_single，仍同8题/预算/最多32次retrieve，不重跑single、不含Full或训练。启动确认在CPU准备，后续不限时等双卡；这不是自动重试模型或关键错误。12:55检查GPU0忙，GPU1无计算进程但残留6MiB，按当前严格0显存条件仍不算就绪；未将残留直接称为系统占用或放宽规则。原持续监测保留。

### 2026-11-13 10:49：单卡8题完成，剩余三组自动等双卡

`partner_multiturn_smoke_20261113_02/single/gpu0`完成8/8，6正确/2错误/0无效，14轮、14次retrieve、50次生成，问答607.29秒，含检查/加载该组736.22秒；峰值已分配25.49GiB，未见输出length或格式异常。小样本单卡721题估计54860.8秒（15.24小时），不是正式成绩或可靠全量承诺。原结果/配置/快照不改。

父02于10:31:21在dual组停止：等卡后、CPU准备期间其他任务先占两卡，worker首次probe_gpu抛GpuBusyError，尚无dual的status/API/模型加载记录；不是OOM/医学输出错误，long与batch未执行。只读宿主检查确认本批进程已退出，其他PID仍占卡，不操作其进程。

按用户“后续空卡直接启动”授权，只续排dual→long→batch_single，不重复single、不追加Full。独立入口新增suite后缀白名单，并仅在模型加载前遇GpuBusyError时30秒等待；原直接入口仍默认占用即停，身份/内存/引擎等错误不重试。405项CPU检查通过。新run=`artifacts/runs/03_benchmark/tempomed/partner_multiturn_smoke_20261113_03`，10:49:15启动tmux/session同名，socket在artifacts/tmux，父PID935802；10:49:50 status=running/stage=waiting_dual，仍无新增推理。配置/本批API确认独立存在该目录，最多32次retrieve、原8题/预算不变；原缓存批准及02记录不覆盖。日志为新run/run.log，空卡后自动执行，关键错误停整批，不重试或自动降batch。

### 2026-11-13：多组测速suite已获批并启动，空卡自动执行

用户明确“启动启动”，并要求后续已明确范围并排队的任务检测空卡后直接启动，不重复批准；已写入AGENTS最新规则。仅本批single→dual→long→batch_single，不含721题/训练/新上传。401项CPU检查通过，实际721题/35906块、8题、32固定输入、8长输入及608份文件准备通过；宿主两卡空闲、healthz=200/ready=true。

北京时间10:14:52启动`partner_multiturn_smoke_20261113_02`，tmux/session同名，socket=`artifacts/tmux/partner_multiturn_smoke_20261113_02.sock`，父PID930114，日志=`artifacts/runs/03_benchmark/tempomed/partner_multiturn_smoke_20261113_02/run.log`。独立运行目录内config.toml绑定suite及GPU0/1；原准备配置和Full配置仍关闭，API只批准固定8题/最多64次retrieve，原许可记录保持deferred_by_user。启动确认仍在CPU输入/代码检查，不能当作模型加载或问答完成。原只读监测714087继续保留；本suite每组自己检查所需卡空闲后执行。

10:15:56两卡连续两次空闲，选定GPU0；父status=running/stage=single，第一组worker PID930199已启动。此时尚无完成题数，不把子进程启动当问答完成；后续正常完成后自动进入剩余已批准组。

前目录`partner_multiturn_smoke_20261113_01`因新填写的authorization_scope字符串不符合原运行器固定值，在最前授权检查失败，未加载模型/调用API；已保留日志/exit_code=1。只修正新目录配置为既有固定值，并验证确切run/config门控，不放宽代码检查，不覆盖旧结果；没有自动模型重试。下方11-12“suite尚未获批”为历史状态。运行期间不改绑定源码/config/输入；关键故障停整批，不自动降batch或追加Full。

### 2026-11-12 18:40：持续监测GPU0/1，空闲后也不退出

用户要求“保持GPU0/1的监测”。`scripts/watch_gpu.py`新增`--continuous`，每30秒只读查询，空闲后继续、不设等待超时，直至手动停止；原wait_for_idle选卡/超时语义不变，28项相关CPU检查通过。新tmux=`partner_gpu_watch_20261112_03`，socket=`artifacts/tmux/partner_gpu_watch_20261112_03.sock`，宿主确认PID714087存活、pane dead=0；日志=`artifacts/runs/03_benchmark/tempomed/partner_gpu_watch_20261112_03/run.log`。启动时GPU0/1分别66736/64164MiB、均100%。这是持续只读监测，不是GPU实验队列；4组Smoke仍待具体批准，GPU/API开关false。查后台进程/tmux需宿主视图，不能仅凭沙箱/proc缺失判定进程已退出。不自动重复启动监测、模型或实验。

### 2026-11-12 四轮全量和多组测速准备完成，具体新批次尚未获批

用户改为“全量按BGE对应Baseline跑多轮”，并要求多组测速等空卡。新增`partner_rag/partner_multiturn_full.toml`和`bge_multiturn_full.toml`，721道shuffle_1/35,906块、A策略、最多4轮/Top20、原SetR/Qwen/Prompt/完整Gap/来源/16K与32K预算均对齐r2；Smoke的numeric_concise及补空括号不带入，只替换Retriever，原记录不改。

`run_multiturn.py`复用run_online_pipeline与throughput.generate_batch；`multiturn_smoke.toml`集中参数。默认CPU检查，真实721题/原索引/数据身份、下游模型路径、32个固定调用和8个长输入准备通过；399项CPU检查及20组实验登记通过，未加载模型或联网。拟suite为同8题单卡→同8题双卡4+4→四角色各2个最长正常历史输入→32固定输入按batch1/2/4/8＋4预热，最多64次retrieve/348个输出序列，预计45—90分钟另计等待/文件检查；不含可选batch_dual或721 Full。固定调用测试不是动态多轮并发，不据此直接估全量加速；长输入是r2历史正常记录，不代表合作方未来上界。

按用户要求启动只读监测`partner_gpu_watch_20261112_02`（socket同名.sock，PID684429，run.log在该run），17:38:03两卡连续空闲后退出，未运行实验。拟GPU suite run为`partner_multiturn_smoke_20261112_01`，**当前尚未创建/排队执行，GPU/API批准均false，不能借旧5题批准运行**。实际获批后使用--wait-for-idle：单卡组等GPU0/1任一，双卡组等两卡，每组30秒/两次确认，关键故障整批停、不重试或自动降档；只停止本父进程创建的子任务。断网需保留记录再单批处理。完整步骤/参数集中`docs/benchmark实验记录/TempoMed/partner_rag_full_readiness.md`文首；计划当前2.1.4.5→2.1.4.6，创新调研与训练不扩展。

### 2026-11-12 17:00：合作方完整库同5题单轮Smoke通过，未追加全量

`partner_full_pipeline_smoke_20261112_02`在GPU1完成：16:54:15—17:00:39，共6分24秒（含检查与加载），5题问答合计3分44秒。原idx0/182/365/547/730均执行Retriever/SetR/Extractor/Judge/Reasoner，各职责5次、共20次生成，5次检索HTTP200，100条候选ID/正文/分数/顺序/来源独立对照通过；47句证据原文位置与引用成员检查通过。选项5/5正确，仅工程Smoke，不推断全量成绩；Judge充分2题、不足3题，单轮达到上限仍回答符合本批配置。无编号/空集/超长/OOM异常，无格式补写；峰值已分配25.12GiB。保存输入/源码SHA不变，exit_code=0、PID已退出。原记录不改；仅清空当前full_pipeline_smoke.toml本批GPU批准字段，禁止复跑或自动721。/config仍401，实际版本未知；下一先固定同口径BGE与合作方单轮对照，再另批申请全量用卡。下方等待/启动文字均为历史过程。

### 2026-11-12 追加：GPU0/1先空任选一张，同5题只跑一次

用户明确“不用指定GPU0”。旧`partner_full_pipeline_smoke_20261112_01`尚未加载模型或调用检索，已安全退出（exit_code=130），原记录保留。新`partner_full_pipeline_smoke_20261112_02`于北京时间16:53:11启动tmux，PID673585，socket=`artifacts/tmux/partner_full_pipeline_smoke_20261112_02.sock`，session同名；日志为该run下`run.log`。同时每30秒检查GPU0/1，任一连续两次显存0、利用率0且无计算进程，才选择一张运行；同时空闲优先0，不双卡、不挤占。启动确认GPU0忙、GPU1连续空闲1/2，尚未进入推理。选定后仅更新配置`physical_gpu`及`CUDA_VISIBLE_DEVICES`，runner仍再次检查资源。原5题/完整库/单轮/所有模型预算及最多5次检索、20次生成不变，关键故障停止、不重试或追加721。82项相关CPU检查通过，605份输入/源码/config绑定；不要在等待或运行期间修改绑定文件。下方“只等GPU0”为已结束的前一等待任务。

16:53:42 GPU1连续两次空闲，16:53:43选定物理GPU1并进入原runner启动检查；配置physical_gpu=1、CUDA_VISIBLE_DEVICES=1，进程内device=cuda:0。此时尚无status或模型调用，不能称已完成模型加载或问答。

### 2026-11-12 最新：获批同5题等待GPU0；研究转向医疗条件与决策算法

用户授权30秒监测，随后明确批准“同5题空卡后运行”。healthz已200/ready=true。新run为`artifacts/runs/03_benchmark/tempomed/partner_full_pipeline_smoke_20261112_01/`，北京时间16:38:52在tmux启动等待，PID671239；socket=`artifacts/tmux/partner_full_pipeline_smoke_20261112_01.sock`、session同名，日志run.log。只等GPU0；启动检查47251MiB/74%，尚未推理。复用`scripts/watch_gpu.py`，连续两次显存/利用率0且无计算进程才进入原runner，前后绑定605份文件。原5题idx0/182/365/547/730、完整35906块、单轮/Top20，BF16/SDPA/greedy/batch1，SetR/回答输入16K、提取/Judge32K，输出4096/其余1024；最多5次检索/20次生成，预计5—15分钟另计等待与权重核对。只执行一次，关键错误停止，不重试/训练/重传/追加721。full_pipeline_smoke.toml绑定本新run；API批准另存`full_pipeline_smoke_20261112_01_approval.json`，旧记录保留。721题两配置仍未授权。不要在等待期间修改绑定源码/config/数据。

79项相关CPU检查通过，含新增8项监测检查；监测模块仅标准库，不加载模型。原独立监测`partner_gpu_watch_20261112_01`已由本新启动器接替，不启动重复等待。后续按用户请求查状态，无需Agent持续轮询。

用户与导师交流后要求体现医疗数据特点、优先研究算法而非只换模型。已更新`docs/Medical_Conflict_RAG_C_D_相关工作调研与阅读优先级_2026-11-11.md`第0节：三个问题为临床条件错位、分歧/条件丢失、充分性与不确定性混淆；四组候选G1条件检查、G2覆盖驱动选择、G3临床缺口控制、G4版本适用性。Evidence Inference/BeliefRAG等实际文件已阅读；BioConflict完整官方代码未确认，DeepEvidence旧代码移至legacy且新迁移未完全等价；When Evidence Conflicts是风险监督且使用已知正反文档槽位，不能直接照搬盲检索。提出依赖明确的组合及算法×医疗适配对照，尚未实现、构建医疗标签或训练。优先候选A“结构表示不变的证据集合选择”保留。下方11-10的停止监测要求为历史，已被本次具体授权更新。

### 2026-11-10 用户改为手动检查卡（最新，不再自动等待）

用户明确“先别监听了，等我手动检查卡吧”。宿主确认本批tmux已退出、PID155116不存在；没有新建等待任务，也没有查询GPU或访问API。仅清空full_pipeline_smoke.toml的本批GPU批准/绑定字段，并记录用户最新要求；历史失败目录和launch/日志不改，不修改SSH/端口监听或其他进程。后续等用户手动检查并通知，再明确连接检查与新批运行范围，不能沿用“等空就跑”的旧授权自动排队或重启。

### 2026-11-10 18:18 本批因VPN/隧道断开停止（最新，0/5，未加载模型）

用户报告ConnectionResetError，并说明VPN短暂断开。原等待任务18:15:17等到GPU0归零后进入准备，18:18:03在GET /healthz失败，stage=preflight、questions_completed=0、gpu_used=false、exit_code=1。未产生predictions/model_calls/traces或任何retrieve响应，仅初始化原始日志；没有加载SetR/Qwen权重，不存在已完成题目需续接。原目录`partner_full_pipeline_smoke_20261110_01`及异常记录保留，tmux已退出，不自动重启。现场只读检查18191无监听、一次健康请求ConnectionRefusedError(111)，说明原SSH反向隧道当前也未恢复；不将它归为模型/文段格式错误，不修改网络配置。下一用户在Windows恢复VPN及原SSH隧道后先查健康状态，再明确同5题的新批重跑；不重传Full语料，不复用已失败run覆盖记录。下方17:28等待为历史启动背景。

### 2026-11-10 17:28 同5题Full单轮完整问答已排队（最新，等GPU0）

用户明确“先准备5题单轮完整问答配置与CPU检查，现在GPU在用等空我们就跑”。已按本批同5题/完整库/单轮、GPU0单张A100、BF16/SDPA/greedy/batch1和原16K/32K输入、SetR4096/其余1024输出汇报，预计5—15分钟另计等待/CPU权重检查；不训练、不重传、不跑721题。复用run_online_pipeline.py新增full_pipeline_smoke.toml（scope=full/run_kind=smoke），只取原Smoke查询文件5题，先检查与Full逐字一致；语料保持35,906块。最多5次API/20次生成，单轮Judge不足仍进入最终回答。373项CPU检查及实际准备通过，48份旧记录/冻结配置/shared src SHA不变。

本批runtime已绑定对应config/run；独立API批准`artifacts/cache/partner_rag/full_pipeline_smoke_approval.json`只含retrieve和原5题，旧导入/5题API批准不改，721题配置仍false。北京时间17:28:08启动tmux，PID155116，socket=`artifacts/tmux/partner_full_pipeline_smoke_01.sock`，session=`partner_full_pipeline_smoke_01`；运行目录`artifacts/runs/03_benchmark/tempomed/partner_full_pipeline_smoke_20261110_01/`含launch.py/run.log/pid，等待前后核对604份输入/代码/config。每30秒只查GPU0，归零后只运行一次；启动确认时43,078MiB/100%，没有API/模型调用/status，尚未加载权重或使用GPU。不自动换卡/挤占/重试；关键故障停止，普通逐题异常保留继续。Windows VPN/SSH隧道需在线，不要改绑定代码/config/输入。下一2.1.4.4按用户要求查结果，不持续人工轮询；普通失败不补答案，本批结束不自动跑721题。下方“先准备/未用GPU”为准备期及历史背景。

### 2026-11-10 Full集合5题检索通过（最新，无GPU）

用户“可以下一步”仅授权此前Smoke同5题在Full集合检索及CPU输入检查。复用PartnerRetriever，固定idx0/182/365/547/730和原shuffle_1含选项题面，5次HTTP200、每题20条；100条原文/ID/分数/顺序/来源映射一致，SetR输入6017—8861/16384 token。API共1.399秒，不视为问答成绩或全量耗时依据。结果在`artifacts/runs/03_benchmark/tempomed/partner_full_retriever_smoke_20261110_01/`，原响应/SetR输入、标准候选、固定本批launch/approval集中保存；完成事件batch_complete及受保护输入SHA不变已检查。临时批准在cache另存，本批max_requests=5，不修改原导入批准/日志或冻结BGE。无重传、无生成模型或GPU、无全量检索。下一2.1.4.3先准备同5题/单轮Full问答配置及CPU检查，再汇报用卡；当前721题两配置仍false，不自动运行。许可讨论仍暂挂，实际服务版本未知。

### 2026-11-10 Full导入完成（最新，仅建库）

用户在明确本批是35,906块约90.34MB上传、由合作方Embedding并写Milvus、不占用本地A100后回复“可以继续”。已将被忽略的`artifacts/cache/partner_rag/full_approval.json`登记为仅import/status，许可讨论仍deferred_by_user，不伪称已确认；本批批准/客户端副本保存在运行目录。Full本地格式/SHA及64项合作方CPU检查通过；宿主healthz=200/ready=true，18191仅监听127.0.0.1。新集合`smk_tempomed_full_v2_20261110_test`不存在探测404，16:42:05启动，16:46:17正常结束，共4分12秒。一次上传53.1秒后HTTP200，task_id=`892ee721c671471f9cfc43d06e0ba1d8`；最终succeeded、35906新增、0跳过、error=null、exit_code=0。用户查询进度时本地复查完整入库记录/数据SHA通过，确认仅一次导入，无新增检索或GPU。Full真实候选尚未验证，下一批范围另明确。

运行目录`artifacts/runs/03_benchmark/tempomed/partner_full_import_20261110_01/`，日志run.log，PID文件pid，原始HTTP记录raw_responses.jsonl，结束写exit_code；socket=`artifacts/tmux/partner_full_import_01.sock`，session=`partner_full_import_01`。只上传现有chunks.jsonl，35,906块/557篇，未发送721题/标签/Explanation。一次提交、最多等待7200秒，每5秒查原task；中断/超时不要重传，先看原task。成功须35906新增、0跳过。没有用GPU/加载模型/训练/改网络或提交；两份Full GPU配置仍false。下一2.1.4.2按用户请求检查入库，再另批明确全库检索/问答，不能自动推进721题。下方“未上传/未批准”为本次之前背景。

### 2026-11-10 空集合与Full脚本CPU准备完成（最新，未上传/用卡）

用户明确当前20块Smoke仅证明服务器接通，不评性能；授权处理空集合、Full脚本，许可讨论暂挂。独立runner新增explicit_empty_v1：仅自然结束、末句明确“I will output/return an empty selection/list.”且末尾Final Selection裸标题时补[]；原始raw、解析raw及动作/原因均留Trace，不猜编号，不修字母/越界/截断，不清空A策略旧证据，不增加模型调用。19条历史SetR输出只1条满足条件，旧结果/评分不改；不再做20块性能优化或8192/GPU实验。

复用run_online_pipeline.py和windows_client.py支持Full；新增partner_single_full.toml、bge_single_full.toml，按既定单轮首轮方案：同557篇/35906块/721道shuffle_1、同SetR/Qwen/来源/预算/输出模式/空选规则。BGE复用旧索引，旧r2四轮保留；两配置预算互查，实际Full输入/顺序与原BGE索引身份一致。Full在线Adapter启动前须绑定独立Full集合、操作确认文件及35906完整新增/0跳过的入库日志，拒绝跨服务/模型/集合混用；全量逐题保存/普通异常继续，关键故障停止，不自动重试。预测关闭后才读独立标签，最终评分写status，不额外生成汇报JSON。

369项CPU检查、两份Full实际预检查通过，无联网/Full上传/权重加载/GPU。操作确认v2仅记录用户本批操作批准及license_review_status=deferred_by_user，不伪称许可完成；保留原v1和全部审查成果。默认未批准文件artifacts/cache/partner_rag/full_approval.json（被Git忽略），两个GPU配置批准false。步骤/命令集中docs/benchmark实验记录/TempoMed/partner_rag_full_readiness.md；下一2.1.4.1等用户明确本批导入，独立新集合smk_tempomed_full_v2_20261110_test、约90.34MB、现有隧道，先查不存在；不沿用Smoke或本次CPU准备授权上传/跑721。主项目共享src和35份受保护旧文件不改，无提交。下方等待/待讨论描述均为之前背景。

### 2026-11-10 输出约束重测已结束，整体完成率未改善（最新）

等待后00:14:16启动、00:30:07结束，15分51秒，不含约17分钟等待；运行目录`artifacts/runs/03_benchmark/tempomed/partner_online_output_smoke_20261109_01/`，completed_needs_review。idx0现完成4轮、回答C/无引用、Judge仍不足；idx182第4轮想选空却只写`### Final Selection:`，缺`[]`，格式异常；idx365第3轮仍4096耗尽且无最终选择。与首批比完整回答仍1/3，字母误选1→0、空集合格式0→1、输出耗尽1→1，不能称整体修复或医学性能改善。11轮、29生成调用（SetR11/提取8/Judge9/回答1）；11次API全200/220候选映射与原文/顺序/分数/来源逐项通过，8次跨轮完整Gap正确。API总2.02秒，无输入超限/OOM，峰值24.18GiB。输入/源码/首批及本批记录SHA检查通过后仅清空本批配置批准字段，原manifest/快照不动；不重试、不自动新GPU或Full。下一2.1.3.6讨论空集合明确格式与重复控制最小方案，尚未改Prompt/解码或解析器。下段“等待中”为历史启动背景。

### 2026-11-09 输出约束重测已获批，tmux等待GPU0（最新）

用户明确“等卡空重测”，授权此前说明的同3题/原20块/GPU0单卡/4轮/原预算、只改编号与精简输出提示。新online_pipeline_output_smoke.toml已登记本批批准。北京时间23:57启动后台等待，PID1208903，socket=`artifacts/tmux/partner_output_smoke_01.sock`，session=`partner_output_smoke_01`；新目录`artifacts/runs/03_benchmark/tempomed/partner_online_output_smoke_20261109_01/`目前有launch.py与run.log。GPU0仍611MiB/0%，未请求API或加载模型；每30秒只读检查，归零后启动一次，不抢占、不重试/训练/上传/Full。启动器绑定68份输入/源码/config，等待前后SHA变化停止；运行期间不要修改这些文件，Windows VPN/隧道需在线。等待日志在上述run.log；真实runner启动后才生成status/manifest等。下一2.1.3.5按用户要求查进度，不持续轮询。原一批3题及BGE冻结记录不改；下方“新批授权false”为此前CPU准备背景。

### 2026-11-09 SetR编号/长输出独立改进CPU准备（最新，未用卡）

用户同意按编号约束方案优化，并问长输出是否重复、可否惩罚/提上限。idx365原输出4096 token确有反复的相关性讨论，同一长句出现3次，未形成Final Selection；不把它说成全是不重复的必要分析。新增`partner_rag/online_pipeline_output_smoke.toml`，复用原runner新增numeric_concise_v1；只给SetR实际消息末尾加数字文段编号与A—E区分、分析300词以内及结束要求，300词为提示而非强制截断。硬上限4096、其他输入/输出/模型/题面/20块集合/4轮/A策略/完整Gap及来源不改；没有同时加重复惩罚或改全局generation.py，冻结BGE和旧运行不变。363项CPU检查通过，两轮CPU模拟验证实际Trace及其他职责输入不变；原8条消息新增144 token，长度5869—7212，低于16K。新批gpu批准false，未联网/加载权重/启动GPU。原运行全部文件作为只读reference绑定指纹；下一单独汇报同3题/GPU0/10—25分钟的用卡范围后获批再测。重复惩罚可后续独立对照，默认会影响已出现token并可能影响编号/术语，不能承诺解决换说法循环；本次先不加上限、不训练。

### 2026-11-09 合作方3题完整链路Smoke已结束并检查（最新）

北京时间23:32:55结束，共9分41秒，completed_needs_review。8次API全200，160条明确ID/正文/分数/顺序/完整原来源与raw及Trace一致；5次相邻轮完整Gap传递一致。idx0第三轮SetR输出[C]而非数字文段编号，invalid_setr_output；idx182完成4轮全部职责，但无提取证据，最终E/无引用；idx365首轮SetR输出4096耗尽且缺最终选择。8/6/6/1次SetR/提取/Judge/回答，共21调用；无输入超限/OOM，峰值已分配28.54GiB，两卡已空闲。运行输入/源码/原始记录SHA检查通过后，仅清空配置本批授权字段；运行manifest/快照不改，不重启。小语料20块/topk20不能评估检索质量或QA准确率；网络和动态API映射通过，3题完整链路未全部通过。下一2.1.3.3先准备独立SetR输出异常方案，不改冻结BGE，不自动用卡或启动Full。下段保留本批启动信息。

用户明确“卡空了可以跑smoke了”，批准此前已汇报的本批范围；宿主只读确认两张A100均0MiB/0%，18191仍仅监听127.0.0.1。北京时间23:23在项目tmux启动GPU0单卡3题、最多4轮/20候选，保留冻结SetR/Qwen、BF16/SDPA/greedy/batch1、提取/Judge32K及其他预算；不上传、不训练、不跑Full，GPU1不使用。PID1192539，socket=`artifacts/tmux/partner_pipeline_smoke_01.sock`，session=`partner_pipeline_smoke_01`；运行目录为`artifacts/runs/03_benchmark/tempomed/partner_online_pipeline_smoke_20261109_01/`，日志run.log。启动health200、config401已记录，进入model_identity_check；当时尚未加载模型或产生QA结果，不能称端到端通过。配置批准字段只适用于此run，不自动重启；运行期间不改保存指纹的源码/config/数据。下一按用户要求检查结果，不持续轮询。用户暂挂许可讨论，不删除已有成果，也不自动放行Full上传。

### 2026-11-09 合作方3题完整链路CPU准备（最新，尚未用卡）

用户要求推进2.1.3.2，并确认“完整链路，最多4轮”：原20块集合、原Windows Smoke前三题idx0/182/365（题面含选项，不读答案），实时Retriever→原SetR→Qwen提取→S2G-style Judge→不足则补检索→Qwen回答。新`partner_rag/run_online_pipeline.py`及`online_pipeline_smoke.toml`只复用既有模型/完整Gap/来源/MCQ组件，不改冻结BGE入口。CPU准备命令默认离线；runtime批准false，具体GPU批次尚未获准。计划单卡GPU0、batch1/BF16/SDPA/greedy、4轮/20候选，提取/Judge32K，其余16K，输出SetR4096/其余1024；最多12次检索、39次生成，预计10—25分钟另计CPU大权重文件指纹检查。

宿主只读检查时GPU0用63557MiB/96%、GPU1用22081MiB/96%，不可当作空卡；不挤占、不自动排队或启动。当前没有新API、模型加载、GPU、Full上传或提交。360项CPU检查通过，预设HTTP/模型的CPU两轮检查已覆盖原问题/完整Gap传递、四职责、来源说明及最终引用；只表示工程模拟通过。实际运行需用户批准明确卡/参数后再检查空闲，用项目内tmux；planned_run为`artifacts/runs/03_benchmark/tempomed/partner_online_pipeline_smoke_20261109_01`，尚未创建。

在线Adapter增加begin_question，将稳定Question ID/原问题/轮次写本批API记录；请求不带评测ID或标签，候选来源跨轮不变。runtime_scope=retriever_only只描述API Adapter，本批QA真实GPU状态另存status/Trace。服务配置401及Embedding/Reranker/策略/版本/索引、loopback同机访问边界集中在partner README待确认表，按用户要求不阻塞小规模Smoke，不擅自改SSHD/iptables/路由/VPN；Full仍锁定。下一2.1.3.3验收真实3题，不能在未运行时宣称成功。

### 2026-11-09 Linux经用户现有反向隧道的合作方在线Smoke（最新）

用户已建立Windows VPN反向隧道，明确授权Linux只经`http://127.0.0.1:18191`查询此前20块Smoke集合；覆盖旧“不架隧道/仅Windows”的背景，但不授权创建隧道、Full上传、GPU或训练。独立`partner_rag/online_retriever.py`＋`online_smoke.toml`已完成：环境变量PARTNER_RAG_BASE_URL/PARTNER_RAG_COLLECTION，无直连旧内网地址回退。复用windows_client的请求、严格映射和原Linux来源；返回标准RetrievalHit，OnlinePartnerPorts预留原SetR/Qwen调用，未改冻结入口，未真实执行Judge/SetR。

3次非敏感检索（普通Query/人工预设完整Gap/另一Query）HTTP200，各20候选，60条明确ID＋原文/分数/最终顺序/来源正确；SetR tokenizer测长5184/5279/5184，未加载权重或用GPU。结果在`artifacts/runs/03_benchmark/tempomed/partner_online_smoke_20261109_02/`两份JSONL，含原始响应、原XML位置及端口/CPU检查。初次`_01`停在配置401、没有检索，保留日志；目前`/healthz`正常、`/retrieve`无额外认证成功，但`/v1/medical-retrieval/config`401，实际模型/索引版本未知，不冒称已核实。请求关闭额外功能，响应dense且未rerank；20块topk20不是检索质量评测。

宿主只读ss显示18191仅监听127.0.0.1、socket UID1000（当前同UID），未见通配/IPv6监听；不能将loopback等同于本机用户隔离，其他本机用户通常仍可连接，未检查/修改防火墙或其他进程。356项CPU检查通过；历史包、许可记录、原语料和冻结Baseline不回写。下一2.1.3.2确认版本信息与访问范围、准备小规模QA用卡范围；Full仍受2.1.2条件约束，不自动调用。S2G训练继续交独立对话。

### 2026-11-09 合作方Full本地准备（最新）

用户暂停逐篇版权复查，保留完整557篇/35906块/721题及全部许可成果，不上传、不用GPU、不改冻结Baseline。后续P0执行条件和手动命令集中在[partner_rag_full_readiness.md](benchmark实验记录/TempoMed/partner_rag_full_readiness.md)，不把下方历史“需继续逐篇复查”当成当前立即任务。现有export.py新增只读--check与独立单轮端口；源码windows_client.py支持绑定包/服务/集合的单独Full确认、原task续查和完整入库检查，默认仍锁定。v2历史包/客户端和原始审查成果不回写；Windows需另取源码最新版。单轮BGE与合作方另作公平对照，不能拿四轮r2分差宣称检索增益；真实Full服务和GPU问答仍未运行。

### 2026-11-09 S2G独立工作区与通用监督CPU准备完成（最新）

用户授权在`/data/wyt/S2G-finetune/`准备Judge工作区，并明确“暂不处理医疗数据，先验证官方通用监督”。工作区已创建，25个文件从准备目录逐一SHA一致；README、AGENTS、configs、独立prepare.py/tests、固定官方文本、原数据和派生版本齐全，envs/runs留作后续。只读引用主项目现有Qwen3-4B-Instruct-2507，未复制/下载/加载模型、安装环境、训练、用GPU或提交；主Pipeline及冻结配置/数据/Trace未改。

官方固定`a891e5652a8521e4ddbea1fa76771ff6819819e7`；通过GitHub MCP确认数据列表/样例，再获取约3.8MB train/validation并检查大小、Git blob和SHA，原件只读。train3000条证据状态/2263个问题，validation300条/227个问题；充分/不充分1000/2000及100/200，空证据150/15原样保留。发布Question ID划分无重叠，不执行原脚本按行随机重分。固定树未见根LICENSE，后续训练/再分发用途仍需确认；未下载或套用Llama adapter。

prepare.py仅check/prepare/preview；严格标签已全部通过主项目Judge解析器，10项CPU检查通过。官方context按明确title/EVIDENCE/bullet无损拆解，逐句坐标只属于发布context字符串，不冒充原始Wikipedia坐标；来源日期/版本未知保持空。原发布标签、问题组及数据/脚本指纹保存在`data/prepared/hotpotqa_qwen_v1/`。支持官方文字和主项目证据JSON两种消息预览，未选最终训练格式；不改主项目接口。与三套正式Benchmark规范化题面精确重合0，仅为污染检查，不把测试题面/标签写入监督，近重复/来源仍未全面检查。

Qwen原生模板CPU长度含输入及监督输出：官方文字最长1093，全部≤2048；证据JSON最长5932，有365/3300条超过2048、10条超过4096，无截断或丢样本。原生EOS及模板尾随换行通过，pad/eos各自保留；36层均有官方7类LoRA目标。现有推理环境无Datasets/TRL，未改环境；训练环境/入口和loss/mask尚未就绪。下一2.2.2.7先定通用输入格式/长度/验证方案，再准备独立环境和小批训练配置，正式训练另批批准。下方“尚未创建/数据未下载”为此次之前背景。

### 2026-11-09 科研路线与开发规划v1.0（当前主线）

用户明确后续路线：医学证据冲突/知识更新/多轮检索决策；三套冻结对照不追改，TempoMed r2 546/721=75.73%、Health r1 57/81=70.37%、Med r1 138/284=48.59%。均为自建全库检索适配协议，不统称官方严格复现；优先候选A“结构表示不变的证据集合选择”继续保留。现有召回、SetR选择、句子遗漏、提前判充分、方向/不确定性推理及格式/长度问题分层分析，不统归Reasoner。完整Gap、预算增大等尚未证明系统性解决主要问题。

docs/plan.md已改为当前编号2.1/P0合作方完整RAG→2.2/P1独立Judge准备→2.3/P2 Claim/Conflict研究，2.4为后续组合进入条件；第1节是完成的搭建过程，第3节是执行/评测规则，第4节参考。旧长编号队列、原2/3节研究过程折叠存4.14，非另一条队列。README已给当前路线入口，不新增路线MD。P0等待外部许可时可做P1/P2不加载模型的准备，不自动并行运行实验。

P0：Full557篇/35906块/721题不上传；242篇可按条款准备、238篇集中用途确认、77篇逐篇复核。条件表见plan2.1.2，额外明确合作方存储/处理/日志备份/留存授权、容量/超时、实际Embedding/索引版本及Collection删除权限/残留处理。提供OpenAPI目前未列Collection删除接口，不进行真实删除测试。先Windows VPN单轮返回Linux接SetR；固定Query含选项、语料/Top20/下游；需要同口径BGE单轮对照，不能用与多轮r2差值声称检索器收益。

P1：/data/wyt/S2G-finetune/为规划路径，目前未创建，本次未修改其他工程或安装环境。未来独立保存训练代码、数据/划分、环境/缓存、LoRA和验证结果；只读复用主项目已有Qwen3-4B-Instruct-2507，不复制权重。只研究Judge，不同时训Extractor/Reasoner，不继续SetR。向主项目交付带身份/数据来源/配置/指标的adapter，独立配置候选接入，原Prompt-only版保留。

已静态阅读本地S2G固定commit a891e5652a8521e4ddbea1fa76771ff6819819e7：训练/蒸馏脚本及LoRA配置在，HotpotQA LoRA数据未下载、adapter二进制未就绪；配置底座为Llama，不可加载到Qwen。训练用QUESTION/CONTEXT文字，当前Judge为证据JSON；输出虽同sufficient/gap_items，仍需核对严格布尔/Gap类别、Prompt/模板、默认2048训练长度与32K/48K推理分布、loss/mask/截断、随机行划分与同题多轮泄漏、已有发布划分、许可和PEFT/TRL兼容。完整检查计划在plan2.2.2；这不是已完成官方数据EDA或训练复现。SetR标签不等于充分性标签，不自动补造监督。三套正式Benchmark题面/答案/Explanation/评分映射不进入训练；题面近重复、文献/来源组重叠需登记隔离后交用户确认，旧错题不能直接作为训练/验证集。

P2：Evidence Claim Builder及Conflict/Coverage只是候选，先公开方法与既有Trace分析，沿语料→召回→SetR→提取→Judge→Reasoner查相反证据/条件在哪丢失；提出最小固定输入对照后用户审核。冲突存在与证据不足是独立维度，不自动把新资料优先、结构化或组合当创新有效；先选一个接入点，不一次实现全部模块，不默认进入RL。

本次仅改README/plan/handoff，未修改冻结配置/权重/数据/Trace/评分，没有建工作区、训练、模型加载、GPU、Full/API运行、上传或提交。路线本身不构成执行授权；后续逐批GPU/训练/正式实验/上传/commit/push仍须单独确认。下一按2.1 Full条件确认推进，等待期间可做2.2官方资产与格式的CPU检查。

### 2026-11-09 tmux目录整理完成

用户要求同理合并artifacts/tmux。宿主环境逐个只读检查28个socket，27个确认无服务后再次检查并删除；保留trace_viewer_20261106.sock的pipeline_viewer会话（python仍运行），未停止任何会话或进程。不能将沙箱的Operation not permitted当作失效，本次经宿主环境确认后才处理。

14份普通启动/日志文件已合并到所属实验目录：9份与已有记录SHA完全相同，只删除重复副本；5份独有记录移入原实验目录，原内容不变。原1267个运行文件SHA逐一复查相同；旧日志路径全部通过scripts/experiments.py resolve可定位，20组实验登记通过。迁移表在artifacts/runs/01_baseline/08_repository_organization/tmux_layout_20261109_01/migration.json，包含14条路径映射/指纹及socket检查记录；scripts/experiments.py只新增读取这类迁移表，无新增清理脚本或MD报告。

artifacts/tmux现在只剩运行中网页socket；后续启动日志、PID和启动记录放各自artifacts/runs/<阶段>/<主题>/<run_id>，tmux目录只保留临时socket，结束后确认无服务再清理。不把多个历史日志拼接改写；无数据/模型/GPU/上传/提交变更。下一仍等待7.2.3.2人工许可复核与合作用途确认。

### 2026-11-09 数据冗余目录链接清理完成（CPU）

用户授权清理artifacts/data其余软链接并先处理写死路径。已删除11个登记过的旧目录入口：derived下TempoMed5个、MedEvidence2个、HealthContradict2个；raw下medevidence_hf和tempomed旧commit入口各1个。三份inputs/corpus.jsonl是实际共用语料入口，保留且有效；真实目录都在原归类位置，没有移动或删除文件。

当前脚本/配置使用规范路径；旧清单、原始source_path和历史结果不改，resolve_data_path及scripts/experiments.py resolve仍可找回旧地址。共35份代码/配置仅作路径或读取兼容调整，TOML除路径外的值逐一对照不变，前后指纹登记layout.json.directory_alias_cleanup.path_reader_changes；准备文件检查接受明确登记的路径改动，但正文/标签/索引/权重仍要求原指纹一致。整理入口复用partner_rag/organize_data.py --remove-aliases（默认只检查，加--apply执行），不另添脚本。

339项CPU检查、20组实验登记、三套Benchmark数据/来源读取、Med/Health各10题×2轮模拟和当前全量配置检查通过；合作方Smoke/Full包本地格式通过，未联网。739个数据文件及1267个历史运行文件前后SHA全部相同，license CSV和Windows包均未变，layout.json只追加迁移登记。无模型加载/GPU/上传/提交；历史已停批次配置仍保留保护，不自动重启。下一回到7.2.3.2，等待用户许可复核及合作用途确认，Full继续锁住。

### 2026-11-09 TempoMed557篇许可证检查完成（仅CPU和官方元数据）

用户要求Full上传前自动检查，不上传、不改语料、不删减Benchmark。新增独立`experiments/03_benchmark/tempomed/partner_rag/license_audit.py`，读取旧upload_review.csv及557篇BioC；用PMC OAI-PMH的pmc_fm补齐前置元数据，单线程、间隔1.25秒、557次均成功，没有重新下载正文或抓取文章网页。脚本已登记原experiment.toml；18项新测试及全套337项CPU检查通过。

新结果在`artifacts/data/derived/tempomed/license_audit_20261109_01/`：license_audit.csv全部557篇；manual_review.csv只含77篇逐篇复核；official_metadata.jsonl保存原始前置XML、请求链接/时间/身份/SHA，manifest记录原文件与输出SHA。旧upload_review.csv、目录和557篇正文SHA逐一复查未变；无GPU/上传/提交。两CSV含PMC/DOI链接、原声明、许可URL、原因和建议，Windows UTF-8 BOM。DOI551篇、出版商354篇，缺项留空，不推断。

许可证：CC BY249、CC0 2、CC BY-NC140、CC BY-NC-ND71、CC BY-NC-SA46、自定义26、NO-CC17、许可信息不一致6，其他已确认类别0。按建议互斥分为242篇可按条款准备（240 BY＋2 CC0）、238篇集中确认合作用途/NC/ND/SA条件、77篇逐篇复核；不把“许可已找到”当作允许上传。77篇为26自定义COVID研究条款、6许可名称/链接/旧标签不一致、28第三方图表提示、17 NO-CC。旧304篇剩66逐篇＋238用途确认；原253篇另发现11篇需复核，合计77。全文第三方提示仅为关键词筛查，不证明侵权也不保证穷尽；26篇自定义条款需确认适用范围与时效。17 NO-CC是未找到明确再利用授权，不等于禁止，需确认其他依据或补充授权。project_scope_review=289与77有重叠，不可相加。

下一小节7.2.3.2：用户复核77篇特殊情况并集中确认合作方用途、存储处理授权及NC/ND等条件；服务版本/容量仍待确认。Full客户端保持锁住，不改历史导出包，也不擅自生成许可筛选版正式Benchmark。详细材料位置和解释见partner_rag/README.md；不另开MD报告。

### 2026-11-09 合作方Windows真实Smoke回传已验收（仅CPU）

用户把raw_responses.jsonl及retrieval_results.jsonl放在`artifacts/data/exports/partner_rag/tempomed/v2/smoke_results/`。13条原始HTTP记录包含新集合404探测、一次导入、任务轮询和5次成功检索；集合smk_tempomed_v2_20261109_131956_test，20条全部新增/0跳过，服务记建库14.85秒。5题idx0/182/365/547/730各20候选，100条原chunk_id、正文、分数、文章ID、章节、排序均与原始result/debug及本地文段对应；无按下标猜配、遗漏或重排。source/source_name/cite_id为空，但metadata.document_id/section_path可用；char_ranges返回字符串[]，radius0下入库/检索通过，不能扩展为窗口>0已通过。每题返回全20块，仅为接口成功，不代表检索准确率或冲突识别能力。

Query含A—E，5题与r2真实首轮Query逐字一致，Full721题也保持冻结shuffle_1可见题面；不传Correct/Explanation/题目PMID名单。现有partner_rag/export.py --restore已足够，无需改原Pipeline；恢复`artifacts/runs/03_benchmark/tempomed/partner_smoke_20261109_01/setr_inputs.jsonl`，5题100候选保留原source/structure_refs及770个位置片段，消息构造通过，CPU只读本地tokenizer为5801/5725/5769/5655/5901 token，均小于SetR16384预算。未加载权重、请求网络、用GPU或启动多轮。回传原件及历史包均未改。

Full本地35906块/557篇/721题约90.34MB，格式检查通过，但实际上传仍锁住。许可标记251篇CC BY、2篇CC0；304篇待确认（142 CC BY-NC、72 CC BY-NC-ND、47 CC BY-NC-SA、43 NO-CC CODE），不能以可下载代替传给合作方处理/存储的授权。服务实际embedding revision、建库/查询配置、容量与超时也尚未由响应确认，下一向用户/合作方确认，不能擅自开放Full。原数据7题显式年份差异、表格/长句上下文等复查提示保留；有发表年不等于指南/生效年，版本关系未知不补造。正式单轮需与BGE单轮保持Query/语料/候选及下游预算，不能用与四轮r2的差值声称纯检索器增益。详细操作现状见partner_rag/README.md；没有新增结果总结JSON或单独MD报告。

### 2026-11-09 三套Baseline已完成；下一由Windows测试合作方

Health→Med的_02队列于11-08 23:59正常结束。Health57/81、ACC70.37%（15有效错答/9无效）；Med138/284、48.59%（140有效错答/6无效）。Health合并_01的52题和_02新增29题，不是重跑81题；Med全284题新算。独立评分、365题覆盖、834轮候选、最终原文位置/引用及数据/索引/源码归档检查通过，原始记录不改。Health的5题输入超长/3题提取输出耗尽/1题重复编号，Med3题输入超长/2题未知Gap类别/1题SetR格式，均保留分母。各自r1文档及索引在`docs/benchmark实验记录/`；TempoMed仍为r2的75.73%，本次没重跑。`healthcontradict/resume.toml`与`medevidence/full.toml`本批批准已清空；不新增GPU、不继续逐题优化。

目录清理队列也已完成：四个TempoMed raw外层旧软链接删除，557篇正文SHA与319项CPU检查通过。layout.json的path_reader_changes登记6份文件的路径改动，发生在GPU队列完全结束后；当前源码与旧归档的这些差异是预期变化，不修改旧manifest。旧Health首批另有已批准的分句位置/续跑调度改动，不等于换权重或提示词。

Windows当前包`artifacts/data/exports/partner_rag/tempomed/v2/tempomed_windows_smoke.zip`（29153字节，仅5个文件，SHA256 `4a11a22df7b987a811a3a1ab16738816b0cef7e4848c10193bde7d5d1d2068d4`），含脚本、README和smoke/chunks、queries、manifest；20块/5题，20篇来源标记CC BY，本地格式检查通过，不含Full正文或Linux映射。原文段文件在同级`windows/smoke/chunks.jsonl`。用户确认用途后，Windows连接企业VPN，用新`smk_tempomed_*_test`集合手动import→retrieve；回传raw_responses.jsonl及retrieval_results.jsonl。尚未请求服务，不代表空char_ranges已被服务接受；Full的304篇许可待确认及窗口行为仍阻止全量上传。本轮无GPU/上传/提交。

### 2026-11-08 合作方六字段v2适配完成（最新，仅CPU）

用户已确认第一版char_ranges=[]，禁止把XML节点内坐标转换/编造成整篇连续偏移；先本地适配/检查，Windows少量上传之后再确认服务行为，全量前另确认窗口扩展和来源追踪。Windows只需企业VPN，无额外Token。本次没有请求任何合作方接口、下载/切块、加载权重或启动GPU，也没有改原Baseline配置/数据/推理代码。

已读references/partner_rag下OpenAPI、成功入库参考（40736条统一六字段）及说明，参考文件只作格式依据，不混入TempoMed；该目录加入.gitignore，避免上传合作方资料。OpenAPI实际/retrieve返回result[][]里的document.id/contents，debug为独立数组，与旧说明results/chunks不同；适配脚本已更新，source_name显式空数组，不传不符合新Schema的null。

当前用artifacts/data/exports/partner_rag/tempomed/v2：只复制windows/到电脑，含脚本/简短README及smoke（20块/5题）和full（35906块/721题）各自chunks/queries/manifest。六字段chunk_id/document_id/section_path/char_ranges/content/embedding_text，ID/正文/编码文本保持，范围全[]。linux_only/chunk_sources.jsonl完整保留35906块source和structure_refs（含所有XML节点/段落位置）及正文SHA；upload_review.csv列557篇许可标记，304篇需进一步确认，253篇CC BY/CC0只列Smoke候选、不自动宣称获得所有用途授权。Full仍完整557篇，不因许可筛掉文献；客户端锁住Full网络操作。v1旧草稿不覆盖，后续不用旧包执行。

Windows仅手动--execute才联网；限smk_tempomed_*_test新集合，先/retrieve探测不存在（预期404），存在则不导入；导入要求total=inserted、skipped=0。单轮dense，关闭BM25/rerank/query_fusion/sub_question，window_radius=0/debug=true/≤20候选。不自动重试或覆盖结果。记录完整响应与候选JSONL；严格按实际最终result顺序，以ID和完全相同原文关联debug，不能按下标猜；内部/未知debug ID、非空返回偏移、窗口或改写等标异常。允许服务把空数组序列化成字符串"[]"，不据此生成位置。

export.py --restore支持回传文件仅恢复SetR输入：核对包指纹、正文SHA和原ID/顺序，从Linux映射恢复完整Candidate；保留错误/缺失题，不运行模型。32项相关测试/全套319项CPU检查、20组登记、两包格式和35906条映射精确往返通过。另用实际Smoke题面/原文构造5题10候选假响应，在临时目录验证返回→Linux→现有SetR消息格式，临时数据已清理，不当真实检索/QA结果。原Med在跑的保存指纹文件未被本次修改；四旧软链接的独立CPU清理仍以先前队列日志为准，不在此重复启动或宣称完成。

下一步7.2.2：由用户确认Smoke文段用途并在Windows执行少量导入/检索，回传raw_responses和retrieval_results，检查[]是否接受、radius0是否原样返回。成功也不代表窗口扩展>0通过，不自动开放Full/多轮/GPU。

### 2026-11-08 用户要求删除TempoMed四个外层旧软链接（最新，CPU清理排队中）

范围按紧邻对话：raw/tempomed_guideline_bioc、tempomed_hf、tempomed_source_probe、tempomed_traj四个入口；raw/tempomed真实目录与内部数据保留，其他数据集/derived链接本次不动。不能直接unlink后留下正文回溯故障：旧来源记录/冻结版代码仍读取该路径，且Med全量状态running，保存的6个路径读取文件目前不能修改。已向用户说明等本批完全退出再自动清理，不需新增审批，不停实验。

新增paths.py只读解析layout.json，保留历史source_path字节不变；独立export.py已使用此解析器。新增partner_rag/cleanup_links.py，预检查6份读取脚本的精确路径补丁，等待Med父/worker完全退出后再应用、删4链接、检查557正文SHA及全套CPU测试。失败撤销代码和链接，不重试、不用GPU。未修改正在运行任务的41个保存指纹的文件；22项相关CPU检查和路径补丁编译通过。新增helper在本批现有进程中未导入。

CPU队列已在项目tmux启动：socket=artifacts/tmux/data_links_cleanup_20261108_01.sock，session=data_links_cleanup，PID1066523；日志artifacts/runs/01_baseline/08_repository_organization/data_links_cleanup_20261108_01/run.log，worker.pid同目录。layout.json.pending_alias_cleanup登记等待状态；成功后写removed_tempomed_aliases及path_reader_changes（前后SHA）、557篇校验数并移除pending。历史run、raw/derived内容及模型/提示词/预算均不改。下一查看该日志和ledger确认真正完成，未完成前不能说“四个入口已删除”；不要再启动重复队列。用户当前仍等待合作方上传字段，无真实上传。

### 2026-11-08 Windows离线合作方适配与数据归类（最新）

用户确定先Windows＋企业VPN单轮检索，retrieval_results带回Linux再接SetR；本阶段不要求Linux联网、不接合作方多轮、不修改原Pipeline。已授权CPU准备独立脚本/导出，真实上传等待用户确认；用户会补充完整importer字段。本次未请求服务、加载模型或新增GPU任务。

独立目录`experiments/03_benchmark/tempomed/partner_rag/`：export.py、windows_client.py、organize_data.py、README.md。数据包`artifacts/data/exports/partner_rag/tempomed/v1/`，含便携Windows脚本/说明，以及smoke（20块/5 Query）和full（35906块/721 Query）各自chunks/queries/manifest。复用context_v2正文及稳定ID，不重新切块；Query保持冻结shuffle_1题面含选项，无标准答案/Explanation/每题PMID配对，time_constraint=null，不另设截止。Smoke在CC BY/CC0来源中按位置均匀取，与题目构造来源无关联，仅检查接口；Full仍557篇，不擅自筛选许可子集。许可标签保留，上传范围待确认；完整11字段未提供，只导出已确认chunk_id/content/embedding_text，来源元数据在manifest和Linux原来源映射保留。

Windows Python3.10+标准库，无额外依赖；check不构建网络连接，import/retrieve须显式--execute。地址/集合/认证环境变量名可配置；不自动重试或覆盖结果，上传轮询有超时。请求显式dense、关闭rerank/query_fusion/sub_question/window、debug=true、最多20候选。保存完整HTTP响应正文和结构化候选；最终顺序取chunks，ID须存在于debug且按本地正文严格核对，或唯一完全相同文本匹配；重复/未知ID和歧义标mapping_error，不按数组位置猜，也不改用debug候选池顺序。真实返回尚未验证，不能宣称服务端格式通过或多轮接入完成。

按用户最终“暂时不用”要求，27个数据目录已归类，未删ConflictMedQA或其他数据。raw/derived下当前三套数据各自集中，其他候选进“暂时不用”；原699个普通文件共1546699420字节逐一前后SHA256相同。当前数据旧入口保留相对链接，三份corpus相对链接按新层级修正；移动中发现Med/Health链接失效后已立即修复，所有链接有效、Med在跑任务保存的41个文件指纹再次全部相同。迁移表artifacts/data/layout.json记录原/新路径、指纹和链接变化；scripts/experiments.py resolve已支持。历史run/manifest不改，暂存数据旧路径需经resolve定位，不自动删除旧版本或原文依赖。

19项新CPU接口检查、全部306项unittest、20组实验登记及两套Windows包本地格式检查通过。代码注册在TempoMed原experiment.toml，不新增并列实验组。Health续跑status已显示81完整（52复用＋29新增），队列于20:48启动Med；此处仅记录读取到的状态，尚未进行全量结果验收或清空本批批准。后续先等合作方字段/上传范围确认和Windows Smoke原始响应，再准备Linux独立评测接口；新增GPU仍逐批批准。

### 2026-11-08 Health续跑→Med全量已获批并启动（最新）

用户明确批准本批新增313题：Health保留52题、剩余29题分15/14，之后Med284题分142/142；参数与已批准范围不变。两份resume.toml/full.toml批准true仅本批，旧Health full.toml仍false。启动前两卡0MiB、两套CPU身份/分卡检查和20项相关门控测试通过；未改推理方法或增加其他任务。

北京时间20:23:52建立tmux，Health父进程20:24:09启动；socket=`artifacts/tmux/health_med_resume_20261108_02.sock`，session=`health_med_resume_20261108_02`。队列PID1059133，Health父PID1059207，workers1059280/1059281。启动确认state=running/stage=preflight，父questions_completed=52为旧题复用，两卡新题均0；不把启动当新推理完成。Med未启动，等Health正常完整结束后自动运行。

结果各在`artifacts/runs/03_benchmark/<benchmark>/v2_full_A_20261108_02`。Health目录`queue.py/queue.log/queue.pid`保存队列，两个固定`gpu0.log/gpu1.log`链接已生成，当前指向Health逐卡run.log，后续自动切到Med，`tail -F`可持续跟随。预计5–7小时；普通异常继续，关键错误停止且不启动后一套，不自动重试/训练。运行中不修改保存指纹的代码/config/输入/索引/旧结果；启动确认后不持续轮询，按用户后续指令检查。后续验收时合并52旧题与29新题，数据与指标分母仍81；Med284题。验收结束后清空本批批准。

### 2026-11-08 Health全量中止已修复，续跑批次待批准（最新）

用户确认后续Baseline2要替换整个合作方检索工具并直接接SetR；单独Embedding Adapter保留为预备接口，不把它当作已接通的完整工具。用户同时要求检查两套全量疑似中止并修复、提供两卡tail。

原Health `v2_full_A_20261108_01`在20:00:55停止：GPU0处理topic170第一轮时，pysbd将连续标点定位到前一句已使用的位置，触发原文位置IdentityError，父进程停止另一卡并终止队列；不是OOM。旧批保存GPU0 30题＋GPU1 22题＝52完整题，Med未启动。旧GPU1 status残留running，但已用宿主ps确认四个自有PID全部退出，两卡显存0MiB。旧原始结果、日志、归档和status均未改；旧授权已清空。

修复仅在`model_ports.py`对纯重复标点（含内部空白）的重叠span按原文顺序完全匹配重定位，去掉标点段外围空白；不跳过实质字符、不改问题/语料/提示词/权重/预算。异常原文、非标点重叠和缺字仍停止。旧检查发现Health29块异常、Med0块；修复后Health12905块/198920句及Med2709块/28402句全部通过，52题101轮原句/编号/位置完全不变。严格修复登记`pysbd_repeated_punctuation_offsets_v1`：model_ports.py before=f8647e6f5d63ee273d521c414a4caf4e56138ac81fae3f1d4e7294f76d6fb4f7、after=96c52feff2d4cfadeef4135bc665a2592f758fda96523f39c22da71f0a5570a5；不能放开其他核心源码变化。

共享分类运行器已支持只读复用完整题目（普通无效也保留）、源文件/题单/模型/预算/索引检查、剩余分卡及全量合并；未完成的半道题从第一轮开始。新增`--check-sentences`全库检查；287项CPU测试、20组登记、diff检查通过。Health `resume.toml`保留52题、剩余29分15/14；Med `full.toml`仍284分142/142，均指向各自`v2_full_A_20261108_02`且批准false。新批预计5–7小时，先Health后Med，共313次新问答，参数同原批，已发具体GPU审批问题，尚未批准/启动。

新Health目录仅准备`queue.py`，不开模型；获批后tmux启动。两个逐卡稳定日志链接将在启动后生成：Health新目录`gpu0.log/gpu1.log`，Health结束后自动链接到Med逐卡run.log，不复制输出。旧队列脚本不改，不自动重试。下一收到本批批准后登记授权、再检查资源并启动；不能沿用旧批GPU批准或把文件准备视为已续跑。

### 2026-11-08 合作方远程Embedding接口已预留（未联网，最新）

用户报告Windows＋企业VPN已验证Embedding接口（模型qwen3-embedding-0.6B、1024维、测试5 token、models HTTP200）及RAG健康检查ready=true。仅是用户端验证，Linux服务器尚未测试；不建SSH隧道或公共代理，等待合作方授权访问方式确认。实际地址和验证状态仅追加到被Git忽略的`configs/local.toml`；remote_embedding.network_access_confirmed=false，凭据只用环境变量名，未保存Token、上传语料或请求合作方接口。

新增独立`src/medical_conflict_rag/remote_embedding.py`：OpenAI兼容请求、逐条index映射/模型名/维度检查、显式L2归一化、查询/文档前缀独立保留，禁自动重试/回退/重定向/继承代理。RemoteEncoderSpec单独记录模型、维度、地址摘要、未知服务版本及前缀；复用原DenseIndex精确身份检查，CPU假向量与真实索引隔离，1024维也不能与BGE混用。配置在`experiments/02_research/08_remote_embedding/adapter.toml`，原本地BGE入口保持；预留本地BGE/Qwen和remote_openai显式切换点，本地模型须由原入口显式加载后传入，不把Qwen资产登记称为已接入或已测试。此模块只替换Embedding，不等于接通合作方完整RAG检索服务。

13项新增CPU假响应检查通过，总281项/20组目录检查通过；没有加载模型、用新GPU或测试Linux连通。正在跑的全量任务保存的40个文件指纹全部未变，未改其运行入口/config/数据。新增模块未被当前任务导入；后续运行可能将新文件归档，但不改变BGE算法。服务权重版本、查询指令/截断行为仍未知，正式比较前需明确；下一等授权网络方案确认后准备真实小样本调用，不自动开启或切换当前Baseline。

### 2026-11-08 Health→Med双卡全量已获批并启动（最新）

用户明确批准本批365题全量，先Health81题再Med284题。两份`full.toml`批准true仅本批，参数与批准范围不变。北京时间19:27:30启动tmux队列，socket=`artifacts/tmux/health_med_full_20261108_01.sock`，session=`health_med_full_20261108_01`；队列PID1052366，启动脚本/队列日志/PID保存在Health结果目录`queue.py/queue.log/queue.pid`。19:27:46 Health父进程PID1052444运行，workers1052516/1052517均running/model_file_checks/0题；已确认81题分41/40，尚不代表模型推理完成。Med尚未启动，Health完整结束后自动按批准配置开始142/142题。结果各在`artifacts/runs/03_benchmark/<benchmark>/v2_full_A_20261108_01`，父run.log/status.json、逐卡gpu0/gpu1原始记录。

启动前两卡均0MiB；批准配置后两套CPU身份检查、268项测试和diff检查通过。仅修正新增用卡门控测试的两种导入路径mock，未改推理代码；历史run/归档保持不变。队列在每套开始前检查两套代码/config/数据/索引指纹，任何关键错误停止且不启动后一套；普通异常保留继续，不重试、不训练、不追加任务。总预计7–9小时。运行期间不修改保存指纹的文件，启动确认后不持续轮询；后续用户要求时汇总逐卡进度，父questions_completed在合并前保持0。全部验收后再清空本批批准，不能在运行中改配置。

### 2026-11-08 Health→Med双卡全量已准备，待本批批准（最新）

用户要求先跑当前Baseline成绩，不继续错题优化。各自新增`experiments/03_benchmark/<benchmark>/full.toml`，批准均false，计划结果各为`v2_full_A_20261108_01`，尚未启动GPU/后台队列。顺序Health81题（GPU0/1为41/40）→Med284题（142/142）；复用原索引、原权重/Prompt/完整Gap/来源和文档顺序，Health沿用48K提取/Judge＋32K回答，Med32K＋16K；SetR/输出预算均不变。全部重新推理，不复用Smoke答案；异常保留全量分母，关键错误停止且不启动后一套，不重试/训练。按双卡10题整批速度外推约2.1＋4.7＝6.8小时，安排7–9小时，不是全量实测。

复用共用`run_classification.py`和`run_dual_classification.py`，显式区分固定10题Smoke与81/284全量；CPU检查全部ID/奇偶分卡无遗漏、参考10题身份及模型/Prompt/预算/索引一致。268项CPU测试、19组实验登记、两套各10题×2轮模拟及diff检查通过；只读查询两卡0MiB。历史原始结果/归档、标签和核心推理实现未改；调度入口有明确扩展，旧批仍以各自tar为准。下一按AGENTS逐批要求汇报365题/双卡/参数/7–9小时并取得批准，再用tmux串行启动；不能沿用10题测速批准。

### 2026-11-08 双卡测速完成并验收（最新）

两套双卡10题均完成，队列正常结束，未启动全量。Med于18:51:44结束，592.04秒（9分52秒），对单卡932.85秒约1.58倍加速，5正确/5错误/0无效；Health于19:07:19结束，926.89秒（15分27秒），对单卡1399.62秒约1.51倍，6正确/1错误/3无效。两卡显存归零，无OOM。每套103/99次模型调用的消息、预算、原始输出及Prompt指纹均与单卡一致；20题身份/分卡覆盖、独立评分、42/715段证据位置和19/51引用检查通过；验收前所有保存的代码/数据/索引/参考文件指纹匹配。两份dual_smoke.toml批准已清空，原批准留manifest/逐卡tar；历史run不改，未新增结果报告。

Med这10题无输入超长、无输出耗尽；五错题ID0/89/196/223/282均曾召回发布关联文献，至少1篇进入最终证据。主要可见问题：0混用总体/有症状结局且answer与解释矛盾；89比较方向填反，并且7篇关联文献均选中但最终只摘1篇；196漏常规处理A组定义、把75vs125误当75vs常规；223承认缺少无干预对照仍输出higher；282是no difference/uncertain effect标签边界问题。上述为只读诊断，不能据此认定全部为纯Qwen错误；未做固定完整证据反事实重放、未改活跃批次/Prompt/权重。

全量估时需统一说明口径：逐题均值外推单卡Med约6.9小时、Health约3.0小时；按本次双卡整批速度保守外推Med约4.7小时、Health约2.1小时（重复计入小批加载开销且两卡分题耗时不均，不是正式全量实测）。后续先准备/确认正式全量配置与新用卡范围；合作方网络仍待Windows/对方反馈，不自动重跑或训练。

### 2026-11-08 两套双卡测速已获批并启动（最新）

用户明确批准本批两套双卡各10题测速：先Med后Health，每套GPU0/1各5题、每卡batch1，参数以各自`dual_smoke.toml`为准（批准true仅本批）。北京时间18:41:52 Med父进程已启动，PID1048030，workers1048103/1048104，确认均running/model_file_checks/0题；Health排队未启动。队列PID1047964，tmux socket=`artifacts/tmux/dual_benchmark_smoke_20261108_01.sock`，session=`dual_benchmark_smoke_20261108_01`。两套结果各在`artifacts/runs/03_benchmark/<benchmark>/v2_dual_smoke_20261108_01`，父`run.log/status.json`，逐卡`gpu0`/`gpu1`保存日志/原始记录；队列日志和PID在Med目录`queue.log/queue.pid`。父questions_completed结束前保持0，实际进度需汇总逐卡记录。

总预估30–50分钟，复用索引、不重新编码语料；Med32K提取/Judge与16K回答，Health48K提取/Judge与32K回答，其余固定原v2。普通异常继续，任一子任务关键错误停止该套且队列不启动后一套；不训练、自动重试或接全量。启动前两卡空闲、CPU参考身份检查通过；运行期间不改保存指纹的代码/config/数据，启动确认后不持续轮询。两套全部验收后清空各自批准；尚无双卡成绩/加速比，不把启动当完成。

### 2026-11-08 Health长度重测结束，双卡测速已准备（最新）

Health48K/32K单卡在18:02:23结束：同10题6正确/1错误/3无效，ACC60%，7题有效；31轮/99次调用，23分20秒，均值133.73秒/题，峰值已分配32.79GiB/缓存40.76GiB，无OOM。输入超长由6题降至1题：topic187最终回答36866 token超过32768；另topic6重复句子编号、topic151提取输出耗尽1024。空值记录错误消失，无效题未修答案/重试。10题身份/独立评分、715段证据位置/51引用、运行保存的代码/输入/索引及参考记录指纹在验收时通过；原始文件/归档不动，`smoke_48k.toml`已清空批准。单卡全量按本次均值：Med284题约6.9小时，Health81题约3.0小时；后者仍有3异常，改预算/修复后需重估。

已继续用户原计划的CPU双卡准备：新增共用`common/run_dual_classification.py`，复用`run_classification.py --shard`分题，两套各自`dual_smoke.toml`，批准均false。每套仍原同10题，GPU0/1各5题/batch1，依次Med后Health（两套共20题），不混入新优化。Med保持32K提取/Judge、16K回答；Health保持48K提取/Judge、32K回答，SetR/输出/模型/Prompt/索引均与各自单卡相同。CPU同题/预算/Prompt/模型/索引检查及266项测试通过；父进程合并不漏题/重复、不自动重试，关键错误停止自有子任务。已发本批具体双卡审批问题，尚未批准/启动；预计30–50分钟，不接正式全量。验收后新增分题调度代码，旧批源码以tar为准；新准备未改变权重/标签/模型生成方法。

### 2026-11-08 Health长度单卡重测已启动（最新）

用户要求顺序：Health先提高长度单卡重跑→更新两套单卡全量估时→分别测试两套双卡时间。用户已明确批准本批Health单卡10题长度重测；`smoke_48k.toml`仅本批批准true。北京时间17:39:03在tmux启动，GPU1、PID1045029；启动确认state=running/stage=model_file_checks/0题，不代表推理完成。结果`artifacts/runs/03_benchmark/healthcontradict/v2_length48k_smoke_20261108_01`，socket=`artifacts/tmux/health_length48k_20261108_01.sock`，session=`health_length48k_20261108_01`，log=结果目录`run.log`。原同10题、单A100、BF16/SDPA/greedy/batch1、复用索引、4轮20候选；提取/Judge49152/53248，回答32768/36864，SetR和输出预算不变。不改冻结TempoMed配置/Prompt/权重，不修重复编号、不训练、不自动重试或接全量/双卡。预估30–60分钟；CPU两轮及262项检查已通过。启动确认后不持续轮询，运行中不改归档源码/config/数据；验收后清空批准。

`common/run_classification.py`已修来源记录的null处理，保留原提取失败原因；新增回归验证重复编号仍记无效，不改答案、不重试。旧批原始文件/归档不动，当前代码与旧归档有明确改动。后续双卡计划各自同10题5+5，每卡batch1，等Health结果后准备具体批次/批准；不要把Med/Health各占一卡误称为某一个Benchmark的双卡加速。Med单卡均值外推约6.9小时；Health旧单卡外推2.8小时因7异常不足以安排正式全量。

### 2026-11-08 两套性能Smoke结束（最新）

MedEvidence在16:42:49结束：10题有效、5正确，31轮/103次生成调用，问答均值87.75秒，含启动建库总15分33秒。HealthContradict在16:49:49结束：10题均记录、3有效且正确、7异常，31轮/97次调用，总22分33秒。7题底层原因：topic151提取输入超32K；160/187 Judge超32K；102/175/199回答超16K；topic6提取编号重复。topic6/151又触发`run_classification.py`的来源记录代码遍历`extracted_evidence=null`，显示为sample_processing_error；这是次生记录错误，不额外增加失败题数，CPU修复尚待做。不改变原始结果、静默截断或提高预算。Health全量暂不宜直接启动，长度处理属于待确认方案；Med双卡均值外推约3.5小时，仅Smoke估算。两卡已释放显存；本批两份smoke.toml批准已清空（原获批配置留manifest/tar），不自动重跑或全量。评分独立复算、10题身份、运行保存的代码/输入/索引指纹在清空批准前均匹配；未新增结果MD/JSON报告。合作方健康地址此前一次只读连接超时，用户准备在Windows测试，未上传/调用检索。

### 2026-11-08 两套Benchmark性能Smoke已批准启动

分类回答已接冻结v2，Med/Health各10题×预设2轮CPU循环与258项CPU检查通过。用户明确批准双卡各10题及全库编码；北京时间16:27:16在工程tmux启动，GPU0 MedEvidence PID1040904、GPU1 HealthContradict PID1040908。各自配置`experiments/03_benchmark/<benchmark>/smoke.toml`仅批准本批，结果`artifacts/runs/03_benchmark/<benchmark>/v2_performance_smoke_20261108_01`；socket/session/参数见plan文首。启动确认时Med进入首题、Health建索引中，不代表完成或已有成绩；不持续轮询、不自动启动全量，结束验收后清空批准。运行期间不改归档代码/config/数据。新共用入口`common/run_classification.py`，其余v2实现直接复用，不加载官方S2G训练判断器。

合作方HTTP服务当前是否可用尚不清楚，用户要求先整理待问问题；未调用/上传。待确认网络/认证/MCP、上传11字段完整样例、最终chunk稳定ID对应关系、服务组件版本/默认开关与独立测试集合。当前无合作方专用MCP工具；先做离线接口规划，远程资源/比较口径需确认。继续主线，不回到零散错题调优。

### 2026-11-08 r2验收与两套全库检索数据

冻结版721题已完成：546正确/143错误/23无效/9弃答，ACC75.73%，00:13:08—09:48:36。独立评分、分卡合并、Trace/引用及输入/归档检查通过，原始记录不改；`frozen_shuffle.toml`验收后清空批准。简短结果见TempoMed的r2-11.8记录。用户要求后续正式实验MD汇总所有轮次、较上轮/目标差值，表后白话说明变化原因和补救可能，文字简短。

用户确认两套新Benchmark从329篇/1840篇全库检索，发布立场/标签/相关文档关系仅评分可见。已生成`artifacts/data/derived/{medevidence_retrieved_v1,healthcontradict_retrieved_v1}`，各4份材料，语料以相对链接复用；Med284题、Health81题。新输入加载器仅打开inputs，不读evaluation；未建新索引或运行模型，分类回答与CPU循环联调仍待做，新GPU批次仍先批准。

### 2026-11-08 两套补充Benchmark的分类接口（CPU）

用户要求与TempoMed大体适配就继续预处理。已确认MedEvidence全284题均五分类、HealthContradict全920实例均Yes/No，无开放答案主评分。`common/classification_qa.py`和各Benchmark的`evaluation.toml`已准备：Med默认全文284题全库检索；Health全库检索按81原问题、给定文档对保留920实例，分开计分。解释/引用另存，主分保留无效/缺失分母，Health另列官方有效子集数学口径。7项CPU检查及四个任务视图通过，详见benchmark_audit.md 13.12；Med qid77的重复PMID关联在Oracle中显式记录，原始标签不改。原语料/派生文件不覆盖、GPU冻结批代码/config不改；最终回答接入、CPU循环及新GPU Smoke仍待做。新增配置批准均为false。

### 2026-11-08 主线改为冻结评测，721题打乱版已启动（最新）

用户暂停零散错题优化，保留第四组完整Gap、提取/Judge32K、证据标注及来源说明，先固定BGE完整链路。已明确批准`frozen_shuffle_A_20261108_01`双卡721题，11-08 00:13:08在tmux启动，PID1012425；具体范围、socket/日志见[优化记录第12节](<benchmark实验记录/TempoMed/medical_conflict_rag × TempoMed - 优化记录.md#12-冻结版bge-baseline721题固定打乱2026-11-08>)和`frozen_shuffle.toml`。尚无新ACC；按status读取实际进度，运行期间不改本批保存指纹的代码/config/数据。新批次仍逐次批准，训练暂停。

GPU期间MedEvidence/HealthContradict候选数据已完成CPU准备和文件检查，详见benchmark_audit.md 13.11：MedEvidence284题/329篇，全文2709块、摘要472块；HealthContradict920实例/81原问题/1840篇、12905块，异常网页句界显式标记。不运行新模型、不定正式评测协议；之后确认中科大脑工具接口和树/图候选后端。工程已有`接口文档-动态集合接口-20260914.md`，只读检查完成，尚未调用或上传语料。131题不是纯推理错误，原分析保留；不继续单题调优或自行训练。唯一队列见plan文首，旧“721暂缓”等表述属于此前进度。

### 2026-11-06 双卡吞吐测试完成（最新）

| 每卡batch | 同量输入双卡墙钟耗时 | 单卡最高已分配/缓存显存GiB | SetR选择序列变化（每卡8条，相对batch1） |
|---:|---:|---:|---:|
| 1 | 327.47秒 | 26.04 / 26.90 | 0 |
| 2 | 487.27秒 | 28.94 / 30.55 | 5 |
| 4 | 448.77秒 | 34.31 / 37.51 | 6 |
| 8 | 458.35秒 | 45.05 / 50.63 | 5 |

北京时间23:11:59—23:42:09，总30分10秒；两卡已结束并释放显存。256条测量请求及8条生成预热全部完成，无OOM/格式异常/length。CPU对照：两卡相同档位128/128条输出token一致；各卡batch1的32条输出与历史逐条调用一致。批量后SetR/Extractor选择会变化，Judge充分性布尔值和固定Reasoner输入下A—E选择均未变化，不能据此保证整条循环答案不变。batch8首题SetR从[1,2]变为[1,2,4]。慢主要在SetR，GPU0处理8条从248.60秒变为batch2/4/8的422.92/387.71/395.95秒；尚未分析具体内核原因。

当前实现/固定输入下batch1最快，不能推广为所有引擎/长度均如此。建议全量准备先采用双卡各跑不同题、每卡batch1；真实端到端加速仍待批准后验证。原run文件不改。throughput.toml批准已清空，原批准留source_snapshot；当前进入2.1.3.2.10.3准备全量配置，后续用卡另批。

| 项目 | 当前安排 |
|---|---|
| 授权 | 本批已完成，throughput.toml批准清空；原授权留source_snapshot，不含全量/训练/自动重启 |
| 输入 | 既有Smoke原顺序前8题，各角色首次真实消息；不读标准答案、不再检索金标准文献 |
| 工作量 | 每卡每档32次生成请求（各角色8），另BGE查询8；每卡另4次生成预热，双卡共256次测量+8次预热 |
| 模型/参数 | 每卡驻留BGE、三轮SetR、Qwen；原BF16/SDPA/greedy、提示词和长度预算不变；两卡独立副本 |
| 交付 | throughput.py/toml；结果artifacts/runs/03_benchmark/tempomed/throughput_20261106_01，逐卡日志、显存、速度和原始输出差异 |
| 启动 | 北京时间23:11:59，父PID945906；tmux socket=artifacts/tmux/tempomed_throughput_01.sock，session=tempomed_throughput；先CPU文件检查再加载两卡模型 |
| CPU检查 | 175项通过；新增左补齐、逐条EOS、输入身份、超长、OOM/I/O不重试、输出格式与授权检查，不加载模型 |
| 边界 | 固定调用测速，不是完整循环并行实现或新ACC；实际启动/完成以status.json为准，关键错误全批停止 |

2.1.3.2.10.2已完成；下一2.1.3.2.10.3按实际数据准备全量入口及独立用卡申请。不改变创新机制，SetR继续暂停训练。

### 2026-11-06 Smoke错题/异常检查完成（最新，CPU）

| 项目 | 结论 |
|---|---|
| 第6题/idx5 | 目标关键块四轮BGE rank1、SetR保留、条件性建议进入最终证据，但预测B/gold D；断点在证据已到达后的条件应用/回答，具体因果未验证 |
| 第8题/idx7 | 目标2023关键块rank2→1→1→1，SetR每轮保留；Extractor四轮均漏句子5/6/7，最终只见2019相关证据，预测A/gold C；第一个可见信息损失在提取 |
| 重复 | 21个额外轮次中18轮无新证据ID；6题11轮的Query/召回顺序/选中顺序/可见证据/Gap均同上轮，生成耗时共432秒，不宣称已能节省此时长 |
| 接口/成本 | Extractor只有ID/候选ID/文本，无结构化版本字段；Judge/Reasoner190证据输入项date/version均null。SetR901秒/44642输出token，最大2305，103次调用均自然结束 |
| 未发现 | 本轮没有新增格式/截断/映射/表格来源错误；原结果与80%Smoke ACC不变。PMID配对仅事后分析，不当gold段落或送回模型 |
| 位置 | diagnose_smoke.py已登记；结果smoke_A_20261106_02_diagnosis_01/result.json和case_review.json；集中解释benchmark_audit.md 13.10 |

已用实际消息/原文位置检查两错题16次句子证据；未判临床真值或自动认定全部7题Judge错误。候选改进为版本/条件信息保留、MCQ充分性、重复停止，均未实现，需用户审核和独立对照；结构表示不变的证据集合选择仍为优先候选而非已验证创新。当前2.1.3.2.10.1完成，下一2.1.3.2.10.2提交最小对照与全量配置的取舍；未用GPU、改模型/Prompt/循环/标签或训练提交。

### 2026-11-06 TempoMed同10题重测完成并通过CPU结果检查（最新）

| 项目 | 结果 |
|---|---|
| 批次 | artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_02；北京时间21:39:57—22:02:16，1339秒/22分19秒 |
| 数据/配置 | shuffle_1原顺序首10题、统一557篇35906块；复用真实索引，单卡GPU0/BF16/A策略/20候选/4轮；模型/Prompt/循环不改 |
| 完成情况 | 10题全部有格式有效答案，ACC=8/10；错题idx5（B→gold D）、idx7（A→gold C）；没有弃答/格式异常 |
| 停止 | 3题充分且均正确；7题4轮上限，5正确/2错误。completed_needs_review，不能将Judge不足等同答错 |
| 实际调用 | 31轮、SetR31/Extractor31/Judge31/Reasoner10，共103次生成调用；没有新训练或冲突识别模型 |
| CPU检查 | 不读标签的来源/身份/文档顺序检查通过，112条逐轮原文span；含表格XML映射共115原文片段（111正文/4XML）；10题缓存重放一致，独立复算评分一致，原预测/日志不变 |
| 检查与查看页 | artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_02_acceptance_01；source_and_score_check.json、replay/result.json、viewer/viewer.html；网页下载到本机打开 |
| 授权 | 本批已结束，当前smoke.toml批准清空，精确原授权在该run源码快照；不自动启动全量或重跑 |

当前2.1.3.2.9完成；下一2.1.3.2.10先CPU检查7题Gap/2错题、准备全量配置和耗时，再申请新GPU批次。10题是工程Smoke，不是721题/2163实例正式成绩；引用位置正确不能证明医学支持或创新有效。没有修改原始标签、模型、循环或提交上传。下文“运行中”为当时状态。

### 2026-11-06 tests按用途整理（最新，CPU操作）

| 目录 | 用途 | 文件/检查项 |
|---|---|---:|
| tests/common | 用户要求共用检查放common；检查数据、循环、检索、引用、授权和查看/重放工具 | 10/100 |
| tests/benchmarks | TempoMed切块、选项、评分和接口，以及共用数据格式读取 | 6/44 |
| tests/research | 树遍历、结构来源和冲突记录预备接口，不代表模型复现或创新有效 | 3/23 |

19份/167项全部保留，全量与各分组独立运行均通过；统一命令仍为`artifacts/envs/inference/bin/python -I -B -m unittest discover -s tests -v`。只改测试定位工程根目录的路径，加空__init__.py供递归发现；不改检查逻辑。迁移前原件和路径表在tests_layout_20261106_01，旧路径用scripts/experiments.py resolve；README已说明。当前Smoke的18份源码/config指纹均未改变，未新增GPU任务或干预进程。主队列仍2.1.3.2.8运行→2.1.3.2.9验收。

### 2026-11-06 同10题重测已获批并启动（最新）

| 项目 | 当前情况 |
|---|---|
| 授权 | 用户“批准”；仅smoke_A_20261106_02这批，不扩展到后续重跑/正式2163次 |
| 题目/语料 | 721原题按文件顺序取idx0—9，均用shuffle_1；不按gold挑题；每题检索完整557篇/35906块 |
| 参数 | 物理GPU0单张A100 80GB，启动前0MiB/0%；BF16、同权重、A/20候选/4轮、生成预算不变；复用真实索引，不重编码语料 |
| 启动 | 北京时间2026-11-06 21:39:57，PID935394；artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_02 |
| 后台 | tmux socket=artifacts/tmux/tempomed_smoke_02.sock，session=tempomed_smoke_02；该run有pid/launch/status/run.log |
| 当前 | 启动确认时preflight/0题，尚未宣告通过；预计20—40分钟，先1题排错再累计10题，关键错误停止不重试 |

当前2.1.3.2.8运行，下一2.1.3.2.9检查逐题答案、来源和ACC。本轮仅登记明确单批授权并启动，未改模型/循环/标签，未训练或提交。首批失败记录和CPU修复结果保留；下文“重测待批准”是此前状态。

### 2026-11-06 TempoMed首批停止，CPU修复完成（最新）

| 项目 | 当前情况 |
|---|---|
| 用户授权 | “可以 跑smoke吧”；一批整库编码＋先1题再10题，不是后续用卡宽授权 |
| 入口 | experiments/03_benchmark/tempomed/run_smoke.py、smoke.toml；原始数据/权重/循环不变，MCQ Reasoner沿用已完成的格式适配 |
| 参数 | 单张物理GPU0/A100 80GB、BF16；557篇35906块、shuffle_1首10题、A/20候选/4轮；BGE批8/8192 |
| 已完成CPU | 修复后167项测试；全库35906块/348986原文映射（149784处XML）通过，不加载模型 |
| 任务 | 2026-11-06北京时间19:16:14—19:25:04，PID930557已退出；run=artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_01 |
| 后台与日志 | tmux socket=artifacts/tmux/tempomed_smoke_01.sock/session=tempomed_smoke；该run的status.json/run.log/pid |
| 实际进度 | 35906条1024维真实BGE索引已建（160秒）；首题4轮输出C/10引用，max_turns且Judge不充分；第2题第3轮表格来源KeyError('passage_id')停止，共1/10完整结果，无整批ACC |
| 修复 | evidence_sources的BioC lookup补passage_id；save_trace在映射失败时保存原轮再停止。新check-sources覆盖全库，旧日志/预测/Trace不改；出错轮仅原始模型调用完整，不补造缺失召回Trace |
| 修复记录 | artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_01_cpu_fix_01；含tests/source_mapping及原结果CPU检查 |
| 重测准备 | smoke.toml清空批准、planned_run=smoke_A_20261106_02、reuse_index=true；重测仍须用户新批准，不自动重启 |

当前队列2.1.3.2.7失败检查及CPU修复→2.1.3.2.8获批后重测同10题；预计单卡20—40分钟，复用固定索引，模型/预算/循环不变。正式2163次、重测、新训练和创新变更均未获授权。下文“入口待实现/160项/运行中”为此前状态。准备数据manifest保持当时内容；失败批次的授权和源码在其source_snapshot，当前配置不再授权。没有commit/push/HF上传。

更新时间：2026-11-06（Asia/Shanghai）。这是持续维护的研究与工程交接，不是已完成系统的验收报告。新会话先阅读本工程 AGENTS.md；发生冲突时，以用户最新指令与当前真实文件为准。

### 2026-11-06 Benchmark分目录与TempoMed数据/CPU准备完成（最新）

| 项目 | 当前状态 |
|---|---|
| 用户要求 | 每个Benchmark一个experiments/03_benchmark/<名称>/目录；当前tempomed专用、common共用。新结果进artifacts/runs/03_benchmark/<名称>，旧结果不搬 |
| 文件迁移 | 13份原脚本/配置已移动，导入/测试/登记更新；原文件和旧新对应在benchmark_layout_20261106_01/migration.json及originals，resolve支持旧路径串接 |
| 数据 | artifacts/data/derived/tempomed_mcq_v1：721原题、2163答题实例、557篇/35906块，语料链接复用旧版本；标准答案、解释/来源保留，原数据不改 |
| 排列 | 固定SHA256/问题ID/种子17与29，原序+两份不同且非原序A—D排列，E固定；映射与gold只在evaluation，输入只有question_id/question/language |
| Smoke | 按原文件顺序选shuffle_1首1题/10题；无训练或正式新划分，不按gold/配对PMID挑题 |
| 统一入口 | experiments/03_benchmark/tempomed/benchmark.py的prepare/check/simulate/score，完整命令见benchmark_audit.md 13.2.9 |
| CPU结果 | 10题20轮70次模拟调用，真实数据+脚本返回E，记录消息/Trace/来源片段/人工医学审核空字段；不是实际模型或医学成绩，模拟score的accuracy=null |
| 检查 | 160项CPU测试、16主题入口通过；score保留弃答/无效/缺失分母，拒绝额外/重复ID，不能将CPU模拟作为真实成绩 |
| 下一步 | 2.1.3.2.6接真实运行入口/参数并提交1题用卡方案；runtime_ready=false，TempoMed索引未建，没有新GPU/训练授权 |

不改Baseline核心模型/循环或SetR Prompt；仅MCQ回答格式补显示字母要求。旧章节路径是当时记录，当前以03_benchmark和plan2.1.3.2.5—2.1.3.2.6为准；不上传数据、提交代码或替用户定创新。

### 2026-11-06 实验目录清理完成（前期）

| 项目 | 处理 |
|---|---|
| 用户明确同意移除 | ConflictMedQA专用audit_conflictmedqa.py、eda_conflictmedqa.py、prepare_conflictmedqa_interfaces.py、conflict_metrics.py；一次性诊断replay_answer_budget.py、compare_citation_transport.py，共6脚本 |
| 关联测试 | 同步移除tests/test_conflict_metrics.py的8项旧指标测试；其余153项CPU测试通过，14主题登记检查通过 |
| CPU入口合并 | 用户允许合并后，retrieval_cpu_smoke.py并入02_data_and_cpu_interfaces/cpu_smoke.py；默认loop兼容原A/B参数，--mode retrieval保留假向量检索检查，原文件备份保留 |
| 目录入口 | experiments/README.md区分当前/共用/历史/后续；两个主题的experiment.toml已删除失效入口，当前配置不改 |
| 可恢复备份 | artifacts/runs/01_baseline/08_repository_organization/experiment_cleanup_20261106_01，manifest记录原路径、文件指纹和备份；scripts/experiments.py resolve可定位移除文件备份，重跑须先恢复原位置 |
| 保留 | 当前TempoMed代码/配置/数据及依赖、共享pipeline、树图准备、模型、所有旧运行结果；没有用GPU、训练或提交上传 |

下文提到这6份脚本和原retrieval_cpu_smoke.py的段落为历史记录；当前源文件已移除或合并，不直接执行旧命令。主任务仍2.1.3.2.5，TempoMed接口/打乱/评分尚待补齐，本轮不改变实验方案。

### 2026-11-06 TempoMed首轮口径逐项确认（覆盖下文待审核状态）

- 用户确认不设资料截止时间、保留全部题目后续人工审异常、Smoke单打乱/正式原题加双打乱、主指标ACC并记录弃答与中间产物，医学裁判以后决定。统一检索范围为557篇/35906块，每题PMID配对仅评测/审核侧使用。不是严格历史知识可用性重放，不改题目时间/原标签。
- 同轮用户再次强调后续用卡前须审批；AGENTS.md补记2026-11-06最新要求，每批编码/推理/重测须报目的、题量、卡数、参数、预计时间并等明确批准，覆盖历史夜间宽授权；本次没有用卡。
- 用户要求后续说明、文档和脚本简洁易懂，位置/配置/进度优先表格，少用“审计、核验”等正式措辞，已记入AGENTS.md。既定数据整理/接口/固定打乱/CPU模拟可直接做，当前不需要用户补下载或配环境；TempoMed入口/评分与向量索引尚未完成，GPU仍需另批。
- 新配置experiments/02_research/01_conflict_benchmark/tempomed_evaluation.toml登记首轮范围，runtime_ready=false，gpu_approved=false；不改历史prepare/context配置或数据manifest。正式2163次答题仍是721个原问题；A—D内容置换、E固定，保存显示到原始选项映射，各版本独立运行问题状态、不挑最好一次；种子/算法待CPU适配冻结。
- 当前不训练，无需训练集；小“验证集”解释为工程Smoke，先1题再10题检查接口/调用/引用/评分，不宣称官方验证集。具体ID未选，未创建正式开发/测试划分；如果以后根据对错调方法，再让用户审核开发/评测隔离，优先按共享来源组，不擅自确定比例。
- 审计13.2.8与plan2.1.3.2.4已记录已确认口径，当前2.1.3.2.5进入正式派生输入/选项映射/MCQ评分与多段Trace的CPU适配准备，尚未实现新运行入口或运行TempoMed模型。完整Trace与未来医学审核接口待补；不改变现有Baseline权重/循环、训练、创新机制或GPU审批要求。没有commit/push/HF上传。

### 2026-11-06 TempoMed句子、章节与表格上下文切块完成（前期）

- 用户明确同意纳入语义和上下文标准重新切块；本次CPU实现确定性完整句/原生章节/表格条件组织，不引入语义模型或医学冲突识别，不改变Baseline模型、SetR Prompt或循环。当前仍2.1.3.2.4，正式筛题/时点/选项扰动/评分协议与GPU没有获准。
- 新入口experiments/02_research/01_conflict_benchmark/prepare_tempomed_context.py及tempomed_context_chunking.toml；结果artifacts/data/derived/tempomed_context_candidate_v2，35906块（23195正文、6608说明/注释、6103表格），整块含标题/表头/脚注最大512 BGE token。68790原文正文/说明块及2657表格XML文字覆盖核验；5个原表仅图片无可用文字，原XML/图像引用保留，未OCR。721问题、标签、来源组保持字节相同，未用于切块决策。
- 同PMID同章节相邻段可组合；长段按pysbd完整句分，短末句可重复；表格按原XML行列、跨行列、原表头/脚注和紧邻冒号条件组织。source_map逐段映射到原段或XML文本节点，resolve_evidence支持多原文片段并区分新增格式，不能假定跨段引文是一条原始连续坐标。共享Candidate字段可读，模型侧多段引用和时间视图尚未正式接通。
- 例外保留：40块超长句、223块超长表格行；144表/895块不能重复全部上下文，427块末尾引导语需复查，图片/公式等另标。可见块少于16 token由14046降为0，但新块包含标题，正文排除标题后仍有387块少于16 token，不能据此声称短正文均充分解释或医学效果提升。6组原文前后对照在audit/comparison.html；详细报告docs/benchmark_audit.md 13.2.7。
- 最终run=tempomed_context_chunking_20261106_02，含源码/config快照，10输入/9输出/561上游输入指纹与全部35906候选/348986原文字段片段核验通过，161项CPU测试及14主题检查通过。第一次独立验证器误用不含SHA的段ID前缀，修正检查器后重新核验，失败日志留存，没有重建数据。沙箱不支持tmux socket，本批用exec会话执行并完成，PID/log/launch保存在artifacts/tmux及run。没有模型加载、embedding、索引、GPU、训练或提交上传。
- 新上下文v2依赖tempomed_preparation_candidate_v2的sources/manifest及其source_access_03/_02/_01原始来源；旧72533段及本次开发context_v1均保留，清理不能删依赖。后续先确认剩余质量/检索与评分协议，再2.1.3.2.5正式接口/MCQ评分CPU演练，最后2.1.3.2.6逐批申请GPU；优先候选A保持。

### 2026-11-06 TempoMed候选预处理与质量检查完成（前期）

- 用户授权准备数据预处理/评估计划与逐轮引用追踪，未批准GPU或定稿筛选/评分。当前2.1.3.2.3 CPU完成，下一2.1.3.2.4审核质量/口径，再2.1.3.2.5正式数据/评分适配，最后2.1.3.2.6逐批申请GPU；既有Baseline、SetR训练与优先候选A不变。
- experiments/02_research/01_conflict_benchmark/prepare_tempomed.py + tempomed_preparation.toml生成artifacts/data/derived/tempomed_preparation_candidate_v2。721问题/独立标签、557篇/140353原始块全部保留；71447内容块按草案512/64 BGE token切成72533段，所有段落可精确回溯。未计算向量、建索引或启用推理，manifest.ready_for_model_inference=false。v1保留，两个版本questions/labels/corpus字节相同；原始来源和上游不改。
- sources保留原始块/infons/XML和2662表格的行/单元格派生视图；表格视图没有替换模型正文。audit/review.html为721题可筛选的自包含审阅页，含标签，仅审核使用；文字来自CPU词面定位，不是BGE/SetR输出、gold或临床核验。原文件/字符映射可靠不等于引文医学支持充分；公开没有逐题gold span。
- 质量重点：题干issued in年份与Year_current不一致7题（275、276、309、310、311、313、314）；9题关联署名/投稿规范类标题；6题同年；1866表格含跨行/列；14046候选少于16 token；636组跨来源相同文字保持身份。245/current和160/prior题的指南年与出版年不同只是审阅线索，不能全算错误。未删题、改标签、造临床变化类别或补gold；idx2/30四处原文为助手文本对应抽查，非专家裁决。
- docs/benchmark_audit.md 13.2.6集中报告数据文件、质量与评估草案。下一审核统一557篇检索、短段/标题/表格语义、时点口径、临床/年份异常、原题+两份内容置换/E固定及全实例Accuracy。该草案未定稿，不能自动用当前原顺序全A的候选包出分。
- 最终运行artifacts/runs/02_research/01_conflict_benchmark/tempomed_preprocessing_20261106_02，result/acceptance/textual_spot_checks/review_page_check/cpu_tests/run.log/launch齐备。561输入/13输出指纹、官方QA blob、72533段独立位置核对和共享输入白名单通过，149测试与14主题检查通过。tmux/socket/log在artifacts/tmux，CPU任务均完成；无GPU、模型加载、训练、commit/push/HF上传。JS语法/721卡片检查通过，尚无用户浏览器视觉验收。

### 2026-11-06 首轮TempoMed已由用户确定（前期决策）

- 用户明确“可以先做这个benchmark”，首轮数据集选TempoMed-Bench。检索范围/切段、目标年份、选项扰动、分组及评分尚待审核；不把数据集选择当GPU或训练授权，Baseline不改。
- 审计13.2.5补充使用热度与可比成绩，公共API快照artifacts/research/tempomed_usage_20261106_01：HF MCQ近30天26次下载、轨迹15次，GitHub 7 stars/1 fork；Semantic Scholar 3条引用、OpenAlex 0（覆盖差异，不等于使用次数）。已确认ChronoEvo复用轨迹；CLEAR、Stale-Document Poisoning引用原文但不在该721题上报告成绩。本次未核实外部同题复测或统一排行榜，不断言全网没有。
- 原论文表1直接答题最高GPT-4.1 71.11%，开放权重行最高MedGemma-4B 60.10%，Qwen3-4B 46.28%；表3Agentic最高GPT-5+ToolUniverse当前85.30%/历史51.87%。两表基线不同，不能混成统一SOTA或直接比较本工程固定557篇/Qwen适配。主指标选项Accuracy须保留unknown/invalid分母，选项扰动需映射原内容身份；不把accuracy_valid替代主指标。
- CLEAR做跨来源候选、验证/裁决与定向补检索，属于需要重点讨论的相近研究，不替用户决定创新机制。优先候选A保留。当前2.1.3.2.3继续准备可审核数据/评分方案，无模型调用、GPU、训练、commit/push或HF上传。

### 2026-11-06 候选Benchmark实际EDA完成（前期验收入口）

- 用户要求继续整夜调研、不中途验收，本次仅公开数据/CPU，不含GPU授权。结果集中docs/benchmark_audit.md第13节：优先建议审阅TempoMed-Bench真实病例/两版指南，MedEvidence作多研究差异综合备选，TRIAGE-Bench作病例仲裁候选；不替用户确定最终主Benchmark/划分/评分或创新机制。
- TempoMed官方固定74b6f224…：721英文题、322组指南配对、557不同PMID；原始Correct全A，需审核官方选项扰动。HF展开版除622条idx重编号外内容一致；轨迹3411条元数据缺失不能当全文。发现5篇投稿/署名规范资料关联9题，保持原题不自动排除。
- 通过官方BioC取得557/557原文，721/721题双方均可对应；原文SHA和身份核验通过（524正文PMID、33独立PMCID），6篇根document.id=unknown但身份可通过正文核实。BioC许可251 CC BY/142 BY-NC/72 BY-NC-ND/47 BY-NC-SA/2 CC0/43 NO-CC CODE，未重新发布或激活corpus。最终tempomed_source_access_20261106_03复用_02/_01，清理时不能删依赖；CPU任务已completed。
- MedEvidence：284题/100综述/329研究、五类gold、155多源题；full/none/mixed=124/102/58，后者为DeepSeek来源一致性代理，不是专家冲突gold。全文/摘要75来源内容不同影响127题，HF当前CSV与GitHub fulltext相同，旧版只有4题文字修改。现行长度不能直接塞全部全文，需审核切段/视图。来源连接为99组，没建split。
- TRIAGE：中文2000/verified400、4000摘录/2508正文、12题接受双方来源；真实大库未公开、时间/URL缺项、摘录/审计问题见报告。重算公开GPT-5.6/Qwen3.7-Max的16000条结果，并核对400子集统计中的3200对应项，未调用模型。其他ASCO/MedKIT/HealthContradict按新任务复核；SciConBench gated与ChronoEvo专用文件未取得，未伪造EDA。
- 可重复脚本audit_evidence_benchmarks.py与fetch_tempomed_documents.py，144源文件清单evidence_benchmark_sources.json。最终evidence_benchmark_eda_20261106_02核验706个输入、原文件未变；context_lengths在evidence_benchmark_lengths_20261106_01；140项CPU测试通过。第13节各真实示例均标明未做新模型推理，无新医学成绩。
- 当前完成2.1.3.2.2，下一2.1.3.2.3用户审阅Benchmark及协议，再做正式数据接口/切段/评分和GPU申请。Baseline的src/config/模型/循环不变，训练、commit/push/HF上传均未执行。旧网页服务与历史cpgQA追踪仍可用，不称新Benchmark已接入。

### 2026-11-06 任务纠偏：病例问题下的多来源知识差异（最新，覆盖此前主Benchmark安排）

- 用户澄清：Q是患者病例或临床问题；检索库内不同资料可能对同一/相似情况给出不同方案，例如2025用药1、2026用药2。目标是依据患者条件、来源、发布时间/生效时间、版本与适用范围，选择证据并回答；可判替代、互补、条件不同或仍未解决，不机械选最新或拼接不兼容方案。
- 此前将ConflictMedQA公开v1+194条correct推荐为主验证任务，混淆了“判断场景建议正误”和“在差异证据间选择并回答”。暂停其主Benchmark正式适配；先前“用v1”仅保留为该数据集版本选择历史，不据此继续冻结正式评测。原始数据、EDA和候选包保留，不删除或改写。
- 正式Benchmark须核查真实Q、存在差异的原始多来源证据及身份、可核查的参考回答/裁决依据；时间字段必须区分发表/生效/评测时点。问题不一定必须开放生成或多gold，关键是冲突位于检索证据侧、评价能检验适用性选择。
- 现有BGE→SetR→提取→S2G式补检索→回答工程基线可复用；当前SetR尚非冲突感知模型，不自动实现版本裁决。优先候选A研究方向保留。下一队列2.1.3.2.2按此定义核查已有ASCOBench/MedKIT/HealthContradict的真实样本；不擅自选替代主Benchmark、改标签/划分、训练或启动GPU。

### 2026-11-06 用户确定首轮使用ConflictMedQA公开v1（最新）

- 用户明确“先用v1”：首轮场景文件固定为ConflictMed.jsonl，HF profile=llama70b，来源revision仍为5dcfe380f49c6f17f3c6ba5e25e0e958f9642f0e。这里只选择题目版本，不证明它就是原论文正式评测文件；下文“版本待选”为此前过程。
- Q来自v1的text加官方固定问句；gold A来自同条label映射的Yes/No。advice_pairs的correct/wrong是医学建议对，不是两份现成QA答案；作者建议194条correct作检索材料，模型不接收场景label。
- 尚未激活正式检索库、任务时点Prompt、配对评分或GPU。后续2.1.3.2继续准备可审核的数据/评分配置；不改既有Baseline，也不重写历史EDA与候选包manifest。

### 2026-11-06 ConflictMedQA版本比较、EDA与逐题追踪（当前）

- 用户选ConflictMedQA为首个Benchmark，但对“公开v1+194当前建议/2025-02适配”答复暂保留；先比较公开版本、下载量和他人论文使用，由用户选择。**没有批准具体profile/正式KB/任务时点/评分口径或任何新增GPU。** 原先v1推荐不视为已定稿。当前2.1.3只做版本调研与CPU准备。
- docs/benchmark_audit.md第11—12节集中追加：两个4290英文场景profile（v1/llama70b、v2/gpt4o），共用194对advice；旧名改名blob相同，无作者v3/tag。HF 2026-11-06快照近30天624/累计1231为仓库级统计，无逐profile计数。OpenAlex正式DOI11条引用不是实验使用；核实至少2外部复用：CRAFT场景但profile未确定，WK-Drift194对advice衍生填空/记忆任务。数据/证据在artifacts/research/conflictmedqa_versions_20261106_01，不把下界当全网总数。
- 找到作者HF社区discussion2于2026-05-12的明确回复：取advice_pairs正确建议作RAG KB，而非GPT/LLaMA场景。该依据补强KB原料，不解决194/195、正式profile、临床来源时点；不擅自启动。
- EDA脚本experiments/02_research/01_conflict_benchmark/eda_conflictmedqa.py已运行，结果本主题conflictmedqa_eda_20261106_01：v1平均160.01词/v2 121.22词，各4290唯一正文、两版完全无逐字重合；空正文/CJK正文均0。single gold label是每题一个Yes/No，不是gold passage集合；原题独立单轮，Agent内部可以多轮检索。类别/疾病元数据保持未临床核实；194正确建议均唯一，wrong有193种正文（119/120重复），未去重。
- 本轮复核已有conflictmedqa_interface_candidates_v1的两版共8580问题和独立标签，原文/顺序/ID/白名单通过；未选默认profile、未建正式corpus、未新增划分、未向Prompt加入as-of日期，ready_for_model_inference=false。
- 新离线查看脚本experiments/01_baseline/07_acceptance_and_replay/view_pipeline_run.py；唯一当前验收入口artifacts/runs/01_baseline/07_acceptance_and_replay/pipeline_trace_viewer_20261106_04/viewer.html（早期导出为开发检查记录）。来自已完成A文档顺序run的10道真实cpgQA/54调用，所有角色原始输出和实际输入/来源匹配；q2 Judge异常无最终Reasoner明确显示，未读标签、未生成新模型输出或用GPU。可展开BGE召回、SetR消息/选择、Extractor原句/span、Judge上下文/Gap、Reasoner证据/答案/短引用与耗时。原run未改；历史没有单独查询向量，不能离线重算BGE该次score。
- 用户本机Windows浏览器打开服务器file:///data路径报ERR_FILE_NOT_FOUND；已补充下载单个自包含viewer.html或VS Code转发端口的说明。只读HTTP服务2026-11-06启动，127.0.0.1:8765，PID824254；tmux socket=artifacts/tmux/trace_viewer_20261106.sock，session=pipeline_viewer，PID/log/service/verification在本主题viewer_access_20261106_01。GET200且与原HTML哈希一致，目录外配置404；尚未完成用户侧转发/浏览器验收，无GPU。服务持续状态以PID/日志为准，不能假设新会话仍在线。
- 明确共用194对advice与v1/v2场景均非官方train/test划分；HF的train只是加载分区名。两版同为英文医疗Yes/No单标签任务，正文不同，公开场景→advice完整映射仍缺；正式检索库与版本尚未激活。
- 136项CPU测试、JS语法和10题DOM渲染逻辑通过，未做真实浏览器视觉验收。核心src、configs与Baseline调用逻辑不改。后续等用户选择场景版本后再固定正式适配/评分和GPU审批；不因已有候选数据或查看器就宣称ConflictMedQA跑分完成。

### 2026-11-05 广义医疗知识变化Benchmark审计（当前任务）

- 用户最新定义Conflict为Medical Knowledge Discrepancy/Evolution，含治疗替换、补充、条件/人群、阈值与推荐强度变化；首轮主Benchmark明确ConflictMedQA，下一阶段提高MedKIT优先级，新增ASCOBench/SentryLine，HealthContradict仅严格相反证据专项。既定优先候选A研究方向保留，不将相关性SetR宣称冲突模型。
- 已交付docs/benchmark_audit.md：固定来源/实际结构、五条精简示例、标签隔离、官方评分、接口兼容、Smoke草案、许可与协议缺项。未改Baseline的src/config/权重/循环，未训练、GPU、commit/push或HF上传。
- 新审计脚本/来源清单/独立Schema在experiments/02_research/01_conflict_benchmark；最终结果artifacts/runs/02_research/01_conflict_benchmark/public_benchmark_audit_20261105_04。62份文件哈希通过；35份上游源码在third_party/benchmark_audit且Git blob核实。原数据只读保留，不重新发布。独立artifacts/envs/benchmark_audit仅pyarrow19.0.1；现有环境不改，129项CPU测试通过。
- ConflictMedQA正式对应profile仍无证据；v1/v2各4290条，公开194建议vs论文195。疾病元数据疑似错位，保留标记不改标签。建议先审阅“公开v1+194当前建议”的适配名义、2025-02任务时点及Yes/No提取/IKCR配对；不是已批准正式协议。
- MedKIT固定HF97ddf59c...与匿名876de368...Parquet相同，6196行/154flag/66组；1834行引用晚于date，259行2025前date包含2025后发表引用。date是最早PMID日期，不能直接当所有证据可用时间。论文过滤争议与代码保留最新不一致；不自动修时间、标签或判最新正确。
- HealthContradict固定97925bfb...，最终81题/920对，1840不同doc_id但1774种正文；原query116行/doc10066行。Oracle与Retrieved可分别设计，按topic_id分组，长文需另审切段协议。本次仅CPU内存投影验证，未写正式corpus或建新索引。
- ASCOBench/SentryLine固定8ab44c33...，公开315行实际96对话ID/288唯一轮次键，27重复键内容均有差异；Excel102行空gold、272行异常role；56指南路径55独立blob。完整405对话/划分/评分器未发布齐，MIT不覆盖ASCO版权声明；暂列研究参考，原文件未去重改标。
- 当前2.1.2审阅报告；下一2.1.3在用户确认版本/来源/评分后固定适配并CPU演练，然后提交具体GPU审批。拟议10对/20场景Smoke只是建议，未采样或冻结配置。TreeRAG链接、ADA下载、临床协助原TODO继续暂缓。

### 2026-11-05 首次工程版本发布（用户明确授权）

- 用户提供https://github.com/wytwyt893/medical-conflict-rag并明确“可以先push一版”。本地origin与该地址一致，远程为Private，已连接GitHub MCP具备push权限；此授权覆盖本次代码/配置/文档提交，不覆盖GPU任务、新训练、HF上传或后续自动推送。
- 本机Git无HTTPS登录凭据，优先通过GitHub MCP发布，不要求用户提供Token、不修改全局Git/SSH或凭据配置。模型/数据/环境/原始运行记录、third_party和configs/local.toml均按.gitignore排除；实验results只提交项目内的相对符号链接。
- 发布前目录/依赖检查、124项CPU测试、6批历史推理审计与120次缓存重放已通过；不因推送再次用GPU。最终提交和远程状态以Git记录及聊天验收为准。

### 2026-11-05 按实验主题整理仓库（当前布局优先）

- 用户要求configs和runs以实验为单位整理。现有14个主题见experiments/README.md：01_baseline对应工程基线，02_research对应研究准备；每主题experiment.toml登记目的、脚本、配置、依赖，results是指向artifacts/runs/同阶段/同主题的相对链接。共享运行器/审计/重放在01_baseline/04_pipeline_qa，不复制到每个主题。
- 已移24脚本、8配置、49历史run；configs根目录剩assets/data/local.example/local/pipeline/upstreams六文件。全局配置、现行入口/测试和文档引用已同步；src模型/状态机实现、模型权重、输入数据及索引位置未改。后续用卡仍逐批先获批准，当前批准为空。
- 迁移前后507个历史常规文件/85,355,750字节SHA全部一致，原JSON/Trace/预测/日志/快照与历史launcher均不改写。内部旧路径属原始记录；用scripts/experiments.py resolve <旧路径>查新位置。映射、整理前源文件、核验结果在artifacts/runs/01_baseline/08_repository_organization/repository_organization_20261105_01，不能为消除旧路径重写历史记录。
- scripts/experiments.py list/show/check为只读导航；show展示依赖与被依赖，清理前核查。资产凭据、共享索引和父运行可能被后续诊断引用，不自动删除。当前124项CPU测试通过，6个真实run迁移后审计通过，120次缓存重放通过；未重新GPU推理。唯一队列1.5.8已收尾，下一2.1.2正式任务审阅。

### 2026-11-05 A文档顺序回归已完成（当前优先）

- pipeline_smoke_A_document_order_20261105_01于北京时间15:19:19—15:27:16完成，约477秒。A原10题，9条格式有效回答，8充分/1到4轮仍不足/1非法Judge输出；15轮54调用。q:2 Judge异常、q:9轮数耗尽仍保留。不是医学质量评估，也不据此决定A/B科研优劣。
- integrity_audit通过95个精确原文span、9次实际reasoner输入的文档顺序与证据字段检查；cached_replay_20261105_04重放新10次通过。document_order_comparison.json确认与旧A短引用的45次SetR/Extractor/Judge调用及原文证据payload逐项相同；回答输入只多逐轮文档顺序及含义说明。9条原始回答有4条完全相同，输出token727→740，不把措辞变化当质量提升。
- 当前新增GPU任务必须逐批先获用户明确批准。此任务结束后configs/pipeline.toml已清为gpu_execution_approved=false，scope=per_run_explicit_approval_required，approved_run/config为空；run_smoke新增只接受精确run/config批准的CPU门控，旧宽授权不能放行。新增3项授权边界测试，共124项CPU通过；没有启动新GPU任务、训练或上传。
- validation工程指针改为本次A新run；project_check_after_completion.json保存当前共享源码匹配的工程证据，GPU待批准与工程已有执行证据分开。主队列1.5.7接口工程验收完成，转2.1.2正式任务/知识时点/来源/分组审阅。用户仍在理解benchmark与baseline区别，不擅自选数据版本或临床标准。

### 2026-11-05 白天最新用卡要求（优先于下文历史授权）

- 用户最新明确“后续任务用卡前让我批准”。从此每批新的GPU编码/推理/重测均先报告范围和资源并取得明确批准，不能沿用夜间宽授权；CPU工程检查仍可继续。AGENTS已登记。未批准不得追加任务或自动重启。
- 本要求到达前，A文档顺序真实回归pipeline_smoke_A_document_order_20261105_01已按此前授权启动；status记录实际Python PID794570，tmux pane PID794567，物理GPU1单卡，开始北京时间2026-11-05 15:19:19。最新一次核对state=running/stage=setr_load/0题完成/gpu_used=true；没有要求停止此已启动任务，不追加用卡。后续状态以该run文件为准，勿重复启动。
- 当前任务运行中不能修改其src/入口/配置（会触发身份错误）；尤其configs/pipeline.toml仍为运行前授权快照。此收尾现已完成：runtime.gpu_execution_approved=false、authorization_scope改为逐批审批，精确run/config为空。下文保留启动时记录，不再等待旧PID。

### 2026-11-05 白天文档顺序接口（当前回归已启动，完成状态待读）

- 用户确认：保留每轮SetR的文档输出顺序到回答视图，证据句子不加排名/优先级；随后明确希望用该A接口重新测试。新generation.document_order_mode=per_turn显式启用，默认none保留旧调用；Qwen回答输入独立document_selection_history=[{turn,selected_candidate_ids}]，不加单句selection_events，不推断全局重要性或医学可信排名。历史文档ID不是额外证据。SetR/Extractor/Judge及A累计规则不改，未指定A为最终科研赢家。
- 新增8项行为/身份边界测试，共121项CPU通过；旧5批110次缓存重放在cached_replay_20261105_03通过。run_smoke支持新配置并记录实际回答system prompt；audit_smoke核对文档顺序元数据与实际模型调用、确认证据字段未改变；replay入口支持带文档顺序的新缓存验证。旧GPU记录/源码快照完整保留，当前共享源码已变，旧run不能冒充新接口GPU通过。
- 新配置experiments/01_baseline/06_document_order/smoke_A_document_order.toml，原A前10题/190段真实索引复用/三轮SetR/Qwen/BF16/20候选/最多4轮/回答1024/短引用保持不变，仅回答视图加文档顺序。计划空闲物理GPU1单卡，预计10–20分钟；新run pipeline_smoke_A_document_order_20261105_01，须以其status/result确认是否已经启动/完成，不重复运行。当前pipeline全局validation指针仍指夜间B短引用，待本次完成后登记当前代码的真实证据。

### 2026-11-05 明早验收核对（夜间任务的历史验收）

- 用户醒来要求验收；TreeRAG准确仓库、ADA2025官方下载和临床复查协助信息按最新答复先记TODO，稍后由用户手动检查，不催促、不默认已同意替代资料。TODO在plan2.1.2。当前唯一主队列完成1.5.6，下一2.1.2审阅正式任务/来源/分组；独立准备不等于提前批准科研方案。
- 集中结果artifacts/runs/01_baseline/07_acceptance_and_replay/overnight_acceptance_20261105_01/result.json，顶层中文注释阅读版result.zh.jsonc。5批完整真实运行共110次题目执行、50道不同问题、101条格式有效回答、595次生成调用；逐批status均completed，完整性审计均通过。验收重新跑113项CPU测试通过，110次历史输出CPU重放通过，原始预测/Trace与缓存指纹核对一致。check_project默认指向当前源码匹配的B短引用run，engineering_pipeline_executable=true、research_pipeline_ready=false。
- 最新短引用真实回归已完成：A首10题9条有效回答（旧8），8充分/1轮数耗尽/1Judge异常；B后40题39条有效（旧35），35充分/4轮数耗尽/1Judge异常。两组回答length异常从1/4降至0/0，回答前所有阶段逐项相同；A物理卡0→1、B均0，不作速度基准。只改变显式可选引用传递，不改SetR或Judge；默认stable保留，call_local显式启用。q:2(A)及q:28(B)非法Judge输出仍保留，未修复或丢题。医学质量、引用语义支持及A/B优劣均未评估。
- 夜间其余后台队列/二轮顺序诊断/独立指南页搜索均已完成，当前无state=running记录；验收只读查询两卡A100均0MiB且无计算进程，未启动新GPU任务。不再按下文历史PID启动或等待。二轮/三轮候选仍保留，训练暂停；无commit/push/HF上传。
- 新增研究准备：guideline_source_search_20261105_01在两版1254页的plain/layout提取上分别建仅供来源复查的真实BGE索引，40条仅输入问题形成候选页；没有正式QA/标签读取/临床冲突标注。40对版本空白复查表已就位，原文顺序/表格尚待人工审阅，不把字符齐全当医学提取正确。
- 独立claim_conflict_contract.py草案及7项CPU测试支持同段不同claim的外部潜在冲突登记，按精确原文span验证来源并保留历史，未接主循环或自动识别/裁决。Tree遍历fixture、MedGraph纯函数审计及结构原文溯源仍只属准备，不是官方完整树图复现。**优先候选 A：结构表示不变的证据集合选择。** 顺序敏感性仅是探索信号，正式假设/对照与临床效用待用户审阅。
- 首50题33历史训练/17历史验证，所有cpgQA工程成绩均不称独立泛化。ConflictMedQA两个profile各4290题已整理输入/独立标签，但195/194建议差异、可信原建议分组、知识时点和检索知识库范围待审核；不能直接生成正式分数。

### 2026-11-05 03:00后短引用可选接口回归（历史启动记录，已由上文验收替代）

- 原始B40已完成（pipeline_regression_B_20261105_01）：40题/35有效回答，31充分、4轮数耗尽、4回答length无效、1非法Judge类别；9题多轮/59轮/216调用，386span独立完整性审计通过。原队列overnight_regression/PID758900已结束。三轮10+B40+A10共60次题目执行/50道不同题；不能称60道不同题，所有异常保留。
- 二轮顺序诊断selection_order_round2_20261105_01/PID762491已完成：40调用全有效，同模型原序为基准，反序/seed0/seed1仅1/1/1题完全一致，Jaccard约.598/.622/.635。与三轮不同设置的医学优劣未评估，二轮/三轮均继续保留，默认工程三轮不变。
- citation_alias_20261105_01/PID764936单个Qwen原输入诊断已完成：同1024输出预算，短E编号157 token自然结束，11条引用严格映射；仅编号变短可能改变生成内容/引用数量，不宣称语义等价或医疗正确，原预测不覆盖。
- 已将短引用作为**显式可选**工程接口接入共享adapters/model_ports/pipeline：QwenRoles citation_id_mode默认stable保持旧接口，call_local才给回答模型E1/E2；make_citation_id_map双射到当前可见稳定ev ID，parse_answer直接对原始RawOutput解析映射，不重写raw、不修复未知ID。Trace.reasoner_citation_id_map保存映射，History/Memory/Judge/Reasoner逻辑证据视图仍用稳定ID/来源；不改SetR Prompt/权重或S2G Judge Prompt/缺口策略。新增4项核心映射/循环测试，合计103项CPU全通过；旧3个真实run在新解析器下只读再核验仍通过。
- **新真实任务03:00启动**：pipeline_regression_B_short_ids_20261105_01/PID765515/物理GPU0，原B后40题；pipeline_smoke_A_short_ids_20261105_01/PID765520/物理GPU1，原A前10题。各自socket/session/launcher/log都在同run目录；显式experiments/01_baseline/05_citation_transport/regression_B_short_ids.toml与smoke_A_short_ids.toml，Qwen回答仍1024预算，唯一新的传递配置call_local，其他条件同对应旧run。先看status/result，不重复启动；两任务运行中**不要改src、run_smoke.py及其configs/主pipeline/assets/data TOML**。预计30–60分钟，关键错误停止无自动重试。
- scripts/check_project.py读首批旧run时因当前共享源码已新增可选接口，会正确显示source不匹配；新任务完成后先audit_smoke，再登记validation工程run指针，不把旧源码缓存当当前新源码的GPU通过。configs/pipeline.toml状态和指针留到新任务结束后再更新。
- 新正式任务数据工程准备：prepare_conflictmedqa_interfaces.py已生成artifacts/data/derived/conflictmedqa_interface_candidates_v1，两个profile各4290题严格输入白名单，标签及配对候选单独放evaluation。Yes/No/布尔只按官方映射，原label保留；无可信原建议分组/语料/正式划分，ready_for_model_inference=false，不跑正式分数。195/194差异已另定位v1中22场景含PCV13而建议文件无此词项，仅作为复查线索不补造缺失建议。
- audit_question_overlap.py及training_overlap_20261105_01确认cpgQA1097题1040历史训练/55验证/2无记录，前10全部训练、前50=33训练/17验证，179来源组无跨原split；不把2无记录当未见过。不改历史划分，工程结果/顺序诊断不称独立泛化。
- docs/plan新增2.2.1/2.2.2可检验不变性边界与两层验证草案，需用户审阅。论文图示已核对：Tree块正文保持原顺序/完整、标题用于派生embedding；未来需新schema和内容保真审计，不移除cpgQA的embedding_text=原文保护。新增tree_traversal_contract.py仅Algorithm1给定索引/intent的CPUfixture，6项测试，不是Tree全复现。当前作者repo仍缺。
- documents环境为研究论文CFF字体警告追加fonttools4.68.0（PyPI纯Pythonwheel哈希锁定），未改推理环境，也未重生成/覆盖1254页临床inventory；原只有pypdf的lock副本已保存在research目录。研究6PDF文本已提取，FRESCO有XForm字典警告，文本未称视觉验收；Tree两张提示图从原PDF直接提取JPEG核对，未改图。新版工具信息environment_with_fonts.json另存，历史环境记录不覆盖。

### 2026-11-05 夜间推进：真实基线已运行，工程回归与研究准备（当前状态优先）

- 最新用户明确启动并允许夜间持续CPU/GPU测试、脚本、创新探索和TreeRAG等必要准备，无需中途逐次审批；AGENTS已记追加范围。最终科研方向/划分/关键对照仍待用户审阅，训练/commit/push/HF上传未授权，旧项目只读。无法读取Codex额度，不承诺耗尽前持续驻留。**优先候选 A：结构表示不变的证据集合选择。**
- pipeline_smoke_20261105_01（PID757543）已完成，02:00:03—02:08:34/512秒。真实190段索引+首10题B策略：10个带引用答案、9充分/1到4轮仍不充分，2题多轮、15轮/55调用。audit_smoke.py独立核验102条原文span/ID、历史Prompt、预算、B视图隔离与引用成员关系通过。14份当时源码/config已核验并存run/source_snapshot；原预测不变。q:0实际第一轮就召回目标原文，不再把旧两轮脚本当实测；q:2实际3轮发生工作集替换；q:9的Gap可能扩大问题需求，须审阅。未证明医疗正确率/引用语义支持/创新收益。
- overnight_regression_20261105_01队列PID758900/物理GPU0：先A原10题，再B后40题q:10—49，复用真实索引、同权重/提示/预算。A子任务pipeline_smoke_A_20261105_01已完成：8有效答案，q:2第3轮非法Judge category=action，q:9第4轮回答1024 token耗尽，原输出完整保留。95条span/54调用完整性审计通过，新增v2审计重新确认2个模型格式异常。B40子任务PID761294仍需看status/result，不重复启动。run_smoke.py已支持显式范围/索引复用及逐题完整state和源码快照，两个配置smoke_A.toml/regression_B.toml；正在跑时不要改src或相关config/入口（会触发身份停止）。
- 三轮selection_order_probe_20261105_01/PID760673已完成：同10题首轮候选×原序/反序/seed0/seed1，40调用。原序重放集合10/10相同，后三种1/2/0题完全相同，平均Jaccard约.532/.621/.623。无格式异常，仅初步顺序敏感性，不是医学质量或树图不变性结论。保留二轮E1另做同候选诊断selection_order_round2_20261105_01/PID762491/物理GPU1，结果待查；对应launcher/socket在selection_order_round2_launcher_20261105_01。二轮10运行文件完整本地指纹16077915701B在setr_round2_fingerprint_20261105_01/receipt.json。probe新代码新增显式selector参数，同模型原序作顺序比较，原三轮结果/源码快照不改；不选最终checkpoint、不训练。
- overnight_followup_20261105_01/PID761848已全部完成：cpgqa_query_embeddings_20261105_01真实编码1097题；cpgqa_retrieval_evaluation_20261105_01独立CPU标签后评测Top1/5/20可接受参考段命中658/912/1030（分母1097）；不是QA准确率或独立冲突成绩。answer_budget_20261105_01仅重放A/q:9同一回答输入，输出预算2048/4096均自然停止，18引用成员检查通过，原失败预测不替换。两项均无新模型/训练。
- cpgqa_reference_flow.py只在预测冻结后读取独立标签，检查参考段/span保留，首批B最终参考span8/10、A9/10；不等于回答正确率，不判A/B赢家，其他未标注资料也可能支持答案。新增5项span测试，当前87项CPU测试全通过（原64+8冲突论文公式+10结构溯源+5span）。所有CPU测试不加载模型或用GPU。
- 正式ConflictMedQA原始5文件已下载到artifacts/data/raw/conflictmedqa/5dcfe380f49c6f17f3c6ba5e25e0e958f9642f0e，全部Git blob/SHA/字节核验。两个profile各4290，正误各2145/offset2145元数据匹配；advice只有194（128diabetes/66hiv），论文写195，文件无逐项来源/日期/版本。audit_conflictmedqa.py及run conflictmedqa_audit_20261105_01有2145×2配对复查、词面匹配线索：原v1位置槽位187/195达18/22同建议，v2为0；不能据此自动认定医学标签错误/分组/选profile。官方7次commit历史及首次上传建议tree已保存；建议从首次上传就是同blob d924…/194条，未找到已发布195条版本，不补造。独立conflict_metrics.py实现论文Eq1—4而非官方可执行评测；缺失/非严格布尔阻止出分、无active pair的IKCR为null。数据卡Research Use Only；知识截至2025-02，不能用2026新知识默改标签。
- 独立真实指南准备已完成：NIH官方档案两版HHS HIV指南2023-12-06/607页、2024-09-12/647页，旧URL404后同官方host的/sites/g/files/mnhszr391/files/公开迁移路径成功；原PDF/SHA/版本在artifacts/data/raw/guideline_candidates和experiments/02_research/02_guideline_sources/corpus_candidates.toml。新增独立documents venv Python3.11.15/pypdf6.21.4及wheel哈希lock，未改inference环境。guideline_inventory_20261105_01/PID763883约90秒完成1254页plain/layout文本+199原生书签，写artifacts/data/derived/hhs_guideline_inventory_v1，未索引/建图/标冲突。guideline_version_review_20261105_01链接40对同名书签目的页供人工看；两种提取非空白字符多重集1254页相同但顺序均不同，不能据此称表格/医学句子已正确，语料选择和提取仍待审阅。所有版本保持独立。
- MedGraph既定commit d804…现独立sparse checkout在third_party/Medical-Graph-RAG-checkout：206 blob/188 Python AST通过，排除MedicalBook.xlsx/nanotest，旧11文件快照保留。未导入全模块/安装旧环境/接Neo4j。audit_medgraph_contract.py只编译4个已验SHA纯函数，假DB/假评分检查seq_ret→gid及ret_context/link_context→无原文锚点的关系描述；不能称完整复现。上游three_layer_import.main会调用清库，禁止直接连现有DB；merge_nodes会覆盖属性。CAMEL声明0.1.6.2/Apache头、nano_graphrag0.0.3，许可仍分别审计。
- 实验性structure_contract.py位于experiments/02_research/06_conflict_provenance，未接入主推理：固定索引完整静态来源关系、动态命中轨迹另存，图摘要必须恢复原文，无锚点拒绝，同文本不同版本保留，全扩展进History而SetR池≤20。190段fixture/10项测试通过，不是临床实体图/TreeRAG算法/不变性方法。TreeRAG作者官方repo仍未确认，不用同名项目替代，等用户给团队精确链接。
- 已核验并保存6份一手论文PDF及hash receipt（artifacts/research/source_audit_20261105_01）：TreeRAG/ConflictMedQA/Stable-RAG/FRESCO/CARE-RAG v1/DRAGged v1。初步创新重叠表及研究定义草案在plan2.2：仅顺序一致、加冲突摘要/Judge或统一JSON均不自动新颖。Stable-RAG/fresco官方README经GitHub MCP只读取得并固定commit，没执行其训练/数据生成。仍优先候选A，具体机制/医疗效用待用户审核。
- scripts/check_project.py新增读取已保存真实验收证据的--runtime-run；首批B证据核验时engineering_pipeline_executable=true/research_pipeline_ready=false，旧pipeline_ready明确只指正式科研评测。它仍不加载模型。configs/pipeline.toml状态/validation指针暂未更新（运行中源码/config须冻结），队列结束后再登记。README/plan已更新主要实际状态。

### 2026-11-05 02:00真实smoke已启动：1.2/1.3首版完成，1.4/1.5待验收（当前状态优先）

- 用户之前明确“先不跑”仅看计划，随后最新明确“可以启动这些内容，启动前再核实”；暂停已撤回，既定190段/先1题再累计10题CPU/GPU联调获明确启动授权，无需重复审批。仍不改创新/科研对照、不训练、不commit/push/HF上传，旧项目只读；**优先候选 A：结构表示不变的证据集合选择。**
- 启动前人工依赖已排除：190段/1097题固定材料、模型/环境齐全，GPU0/1只读检查均空闲。HF当前curl公共API可达（受限Python urllib仍不能建socket，改用curl取公开元数据；无需Token/MCP登录），固定HF commit的blobs元数据已存artifacts/runs/01_baseline/01_assets_and_environment/launch_preflight_20261105_01。scripts/verify_qwen_revision.py重算本地14文件，10个推理文件与既定HF LFS SHA256/Git blob一致；仅.gitattributes不同及configuration.json为ModelScope附加文件，不是整包完全相同。Qwen资产改local并登记原路径及证书，不换权重或重下载。
- 新共享generation.py实现离线Transformers加载、SDPA、明确token预算、自然EOS/length区分及全调用记录；model_ports.py实现SetR历史Prompt、Qwen提取/充分性/回答及真实分句；SUFF_SYSTEM_PROMPT与固定官方S2G文本完全相同（SHA02abcb4…）。提取不接Gap、不固定K，答案用既定answer/citation_ids，仍是prompt-only工程适配非官方微调Judge。190段/956句span校验通过。pipeline.py抽出共享_run_loop，原run_simulation仍拒绝真实端口，新增run_pipeline要求真实端口，Trace正确标model_inference/模型已加载/GPU字段。
- tests/test_model_ports.py新增12项，共64项CPU测试通过；只加载tokenizer、无CPU权重/GPU初始化，两个tokenizer的20大段示例输入长度在预算内，profile在preflight run。新入口experiments/01_baseline/04_pipeline_qa/run_smoke.py，配置experiments/01_baseline/04_pipeline_qa/smoke.toml，root pipeline.status=smoke_entry_ready_gpu_validation_pending。模块代码存在不是推理成功，check_project.pipeline_ready仍false。
- **后台任务已启动并确认**：artifacts/runs/01_baseline/04_pipeline_qa/pipeline_smoke_20261105_01/，session=pipeline_smoke，socket=同目录tmux.sock，PID757543。北京时间11-05 02:00:03启动，初始state=running/stage=preflight/questions_completed=0/gpu_used=false；后续自动校验Qwen/SetR文件→BGE加载及190段索引→SetR/Qwen加载→pilot第1题→剩余9题。不要重复启动/覆盖目录，不持续轮询；用户明早询问时读status/result/log/预测和Trace，不能预设成功。当前可能已结束或失败，须以文件真实状态为准。
- 本次参数：物理GPU0单卡A10080GB/CUDA_VISIBLE_DEVICES=0，BF16，BGE batch8/max8192；首10道原顺序问题，不读标签挑题；20候选/最多4轮，B策略old_max6/new_min4/old_first/retrieval_batch（工程配置非默认或赢家），输入16384/总上下文20480，SetR输出4096，提取/判断/回答各1024，greedy仅工程smoke，非官方质量解码。GPU预计20–60分钟非保证；1题本身包含于10题，不是11题。不强制自然题多轮。
- 输出status/manifest/config/environment/model_calls/traces/predictions/review/result/metrics；语法/长度异常保存并继续其余题，OOM/引擎/身份/I/O等关键错误停止无自动重启。completed_needs_review表示队列结束但需人工看异常；不评价QA正确率或创新优劣。真实索引拟写artifacts/indexes/cpgqa_engineering_v1/bge_m3_bf16_20261105_01，假索引仍只在旧CPU run。运行前已冻结源码/config指纹，运行中不要改相关文件；docs更新不影响源代码快照。

### 2026-11-05 1.2.1检索接口、中文注释与授权更新（当前状态优先）

- 用户要求以导师/师兄方式指导科研初学者，目标为顶会论文导向医疗RAG Agent，以医疗数据冲突判断/推理为研究入口，结合TreeRAG/MedGraphRAG与SetR-S2G思路；尽快搭建、测试、实验。创新/实验思路及方向分歧必须交用户审核；机械性CPU/GPU检查测试与脚本补充无需重复批准。此授权覆盖下文历史“所有GPU逐次批准”，但运行前仍报告目的/题量/卡数/参数/时间并检查资源；不碰他人进程，关键错误停止不重启。SetR训练继续暂停，新增训练、commit/push/HF上传未授权。AGENTS.md/plan/README/pipeline.runtime已同步授权范围，不是已启动GPU任务。
- 示例artifacts/runs/01_baseline/02_data_and_cpu_interfaces/cpgqa_dataflow_example_20261105_01/result.json保持字节不变；新增同目录result.zh.jsonc，69个字段/数组元素及每行都附中文注释。移除注释后与原值相同，保留原JSON可被程序读取。特别说明原始输入/脚本预测、B策略6/4名额、null来源、位置、理想示例答案与占位返回、SHA等，不改数据标签。
- 1.2.1接口/CPU验收已完成：src/medical_conflict_rag/retrieval.py新增EncoderSpec/BgeM3Encoder/DenseIndex/DenseRetriever。固定本地BGE显式加载（只有from_local加载torch/Transformers/权重），CLS＋L2/no prefix、无静默截断/下载/重试；NumPy索引绑定语料内容/来源版本/结构/顺序及编码器文件指纹/精度/配置，查询身份必须匹配，Top20含稳定ID/原文/来源/rank/score。同文本不同来源版本保留，输入与返回元数据深拷贝，同分按原语料顺序。模型尚未真实加载验证。
- 新增tests/test_retrieval.py的16项边界测试，连同原36项共52项通过；没导入torch/Transformers。experiments/01_baseline/03_bge_retrieval/retrieval_cpu_smoke.py对真实190段/1097题做SHAKE256假向量接口检查，21940条候选及索引存取/来源映射通过；不读取评测标签作检索输入，不是语义检索实验。最新run为artifacts/runs/01_baseline/03_bge_retrieval/bge_interface_cpu_20261105_02（01为修改前的CPU记录，保留），含manifest/result/log/trace和fake_index；假索引不写artifacts/indexes，真实BGE向量尚无。无新增依赖、模型下载或GPU任务。
- 当前唯一队列继续：下一项1.2.2 SetR真实调用适配，保持只读三轮权重/历史Prompt/至多20候选/可变选择数量；然后1.2.3 Qwen三职责与循环、1.2.4身份/配置、1.3 CPU全入口、1.4/1.5既定GPU验证。当前不需要用户手工下载/安装，也无新增研究决策要审批。遇到模型/循环/冲突机制/对照或数据划分等研究选择再先问，不擅自定稿。完整pipeline仍draft_not_executable；Qwen HF身份仍pending；本次只完成BGE接口与CPU检查。
- PID753015此前已验收completed/passed，不再称后台运行中。**优先候选 A：结构表示不变的证据集合选择。** 不将相关性SetR、统一JSON、假向量检索或模块串联直接宣称为已实现医疗冲突创新。

### 2026-11-05 数字任务队列、模拟说明与CPU校验验收（当前状态优先）

- 用户明确以后只要一条顺序任务队列，编号为1/1.1/1.1.1等，替代当前进度的字母编号；循环策略A/B仍保留。plan.md第1—3节为唯一队列，第4节保留资产/接口/历史调研，不是第二条待办；历史记录引用的原2.1—2.7现对应4.1—4.7。当前1.1梳理与验收交付后进入1.2，首项1.2.1为BGE编码/检索接口代码和假向量CPU测试，未授权立即加载模型。
- 聊天格式已澄清：开头加粗“【当前小节编号】本次任务内容”，末尾加粗“【下一小节编号】下一步工作内容”。编号/任务标题要随实际进度变化；“把已经通过模拟的接口，连接到真实模型调用”不是固定文本。已写入AGENTS.md，后续会话继承。
- 用户询问示例是否使用S2G、如何读result.json、后续顺序，以及PID753015能否验收。结论：三份权重BGE/SetR/Qwen配S2G式证据提取/充分性/Gap循环，本工程适配实现，没有运行官方推理入口或官方Llama/LoRA；示例召回/模型输出仍全为脚本。人工理想答案与actual_mock_answer占位回答都不是模型实测或新增gold。
- PID753015任务已完成并验收：status=completed/result=passed，134条checksums唯一、数量/字节总数与结果一致，配置/脚本SHA匹配。99历史数据＋13BGE＋14Qwen核对内容清单，8个三轮SetR文件记录完整本地指纹；合计30,327,218,881字节，北京时间11-05 00:48:41—00:49:51，70.747秒。不要再称运行中或重复启动。文件验收不等于模型可推理，Qwen HF相等性仍待办，pipeline_ready=false。
- 下一步顺序：1.2真实模型接口→1.3 CPU规则验收→1.4获批单模块GPU→1.5获批完整问答→2.1正式任务/独立语料→2.2创新定义/指标→2.3必要结构后端→2.4创新机制→3.1受控对照→3.2消融/误差/成本→3.3固定结论与复现。每次GPU/任何训练仍先报告并获批；不自动commit/push/HF上传。**优先候选 A：结构表示不变的证据集合选择。**

### 2026-11-05 固定材料、真实单题CPU示例与后台校验（历史准备记录）

- 用户要求低门槛进度/创新/模型职责/缺失清单/下一步汇报，并安排无需手动审批的CPU任务；补充要求用一条真实cpgQA原文展示数据流。仍无GPU/训练授权，无commit/push/HF上传。
- C.1已生成artifacts/data/prepared/cpgqa_engineering_v1：190段原文、1097道原题全保留，inputs仅语料/问题白名单，evaluation为字节一致的标签及12组重复题信息。未新增划分、重标或改原文件；1097主证据/1121可接受证据span通过，历史6条大小写处理照旧。configs/data.toml固定manifest SHA；data.py/prepare_cpgqa.py实现准备/读取/核验。新增10项边界测试＋原26项，共36项CPU测试通过。
- 真实cpgqa:q:0及ctx:058a6d58e15ccc5d做了两轮脚本示例，结果在artifacts/runs/01_baseline/02_data_and_cpu_interfaces/cpgqa_dataflow_example_20261105_01，含replay.py/Trace/result/log。示例B策略旧2＋新18、目标第二轮[3]、SetR选择后映射原文[0:228]、Judge/Reasoner视图一致、40条召回全留档。输入是真的但所有召回顺序/模型返回是预设，不是实测；理想答案只存演示run，不改标签；6/4不是生产默认。
- CPU单次后台校验已在项目tmux启动：artifacts/runs/01_baseline/01_assets_and_environment/cpu_readiness_20261105_01/，session=cpu_readiness，socket=同目录tmux.sock，PID753015；启动确认status=running。校验99历史数据文件、BGE/Qwen完整下载文件SHA，并登记三轮SetR完整权重/元数据本地指纹；nice10、单进程、只读输入、无模型加载/联网/GPU/自动重试。未持续轮询，用户醒来验收时读status/result/log，不把启动当完成，不重复启动已有任务。这不解决Qwen与固定HF commit相等性，后者仍待办。
- 最新解释在plan.md的2.7。C.0/C.1数据已完成，C.2真实模型端口、医学分句/长度预算、Qwen版本身份、向量索引待完成；D未开始，pipeline_ready=false。树/图/MemFit仍延后；正式ConflictMedQA与独立多来源版本知识库待审计。首版无需再增模型下载队列。
- BGE完整；三轮SetR为工程起点，二轮保留；Qwen官方ModelScope文件已校验、HF对齐待办，不改local启用。Llama被拒后复用Qwen提示词Judge，不加载原LoRA。**优先候选 A：结构表示不变的证据集合选择。** 具体定义/机制/新颖性/效果未证明，组合基线、统一字段与Registry不能直接当作已实现创新或冲突识别。

### 2026-10-30 C.0三状态/双策略与CPU原型（当前状态优先）

- 用户最新七点要求已落实首版CPU接口：Candidate History、Working Set、Evidence Memory分开，另有外部Conflict Registry；A本轮召回选择/证据累计，B旧新联合重选/当前提取证据视图。两者并存，未选唯一生产策略或旧新默认比例，不固定Top3。
- 新共享模块为contracts.py、adapters.py、pipeline.py、simulation.py；tests/test_pipeline.py的26项测试通过（含60组配额组合）。旧SetR Prompt及严格解析器纯函数只读复用，来源SHA/冻结指纹已检查；Gap仅Query，不进入SetR或Extractor参数。未改旧工程/模型，不加载模型、用GPU或训练。
- 候选预算≤20，old_max/new_min/order/novelty显式配置。完整召回和证据记录保留；B退出文档的证据留档但不混入Judge/Reasoner当前输入，二者视图一致；Working Set文档可提取0或多句，不等于Evidence Memory。冲突双方来源/版本和可见性留档，默认record_only，无新检测器或自动解决/停止门控。
- 双策略模拟结果：artifacts/runs/01_baseline/02_data_and_cpu_interfaces/c0_loop_smoke_20261030_01/，含manifest、生效示例参数、traces.jsonl、A/B_state.json、result.json、run.log。全部是虚构CPU脚本输出，不是cpgQA或模型预测；6/4只是演示参数，生产默认留空。真实端到端pipeline仍draft_not_executable，Qwen HF版本对齐、C.1固定实际数据、分句/模型端口和GPU验证仍待完成。
- README及plan.md的2.6为当前入口；下文“待选择/无代码/仅init”属于历史背景。用户未授权GPU、训练、commit/push/HF上传。继续保留：**优先候选 A：结构表示不变的证据集合选择。**

### 2026-10-30 Llama被拒与替代判断器确认（最新状态优先）

- 最新讨论：用户希望第一轮SetR结果作为下一轮优化基础，询问A/B传递对S2G迭代的影响。已核对官方S2G是“新检索→句级提取→追加证据→judge”，没有自动回看/重选旧SetR结果。plan.md新增2.5.3.1，区分“下游只选中/全20”与“下轮只选新资料/旧新联合重选”两项独立决策；用户尚未最终选择，不改配置或实现接口。
- 联合重选草案需区分完整历史与当前工作证据，前者全保留、后者若替换必须同步judge/回答视图；示例旧3＋新17仍维持SetR至多20候选，不固定Top3、不默默扩大预算。下轮重编号要映射稳定来源ID；缺口首版可仅用于检索查询，若改SetR提示词另行登记。仍不训练或用GPU，仍保留**优先候选 A：结构表示不变的证据集合选择。**
- 最新用户要求先弄清真实模型输入/输出，再走数据对齐和CPU模拟，尤其要解释SetR只传选中与全20重排的差别。用户对选项的回复是要求先举例，并未选定；不将它当作只传选中方案的授权。本轮C.0接口只读审阅完成，plan.md新增2.5；未改pipeline配置、未生成联调数据、未实现接口模块或运行GPU。
- 审阅固定S2G提示词及旧SetR训练模板/严格解析器。旧解析器分别保留selected_candidate_ids和补全排名final_candidate_ids；当前ranking_rule只定义后者，需明确下游forward_policy，建议选择集合与排名指标分开。本轮保持该决策待定，不自动改SetR输出格式或将解析异常当空选择。
- 本地cpgQA再核对：190段content=embedding_text，1097英文题、均属一份指南；BGE单段最长855 token，证据1097 span与原文均能对应，历史6条大小写差异及其处理来源保留。无须现阶段人工逐条重写正文或重标。输入测长仅tokenizer运行，无模型权重：20段示例约3984/7992 SetR token，不是检索或推理结果。记录在artifacts/runs/01_baseline/02_data_and_cpu_interfaces/interface_review_20261030_01/data_interface_profile.json。仍保留：**优先候选 A：结构表示不变的证据集合选择。**
- 最新用户要求逐模块核对环境/库/模型/数据并解释版本对齐和CPU接口。复查记录在artifacts/runs/01_baseline/01_assets_and_environment/cpu_asset_audit_20261030_01，环境和13项库导入、pip check、BGE/Llama/Qwen具体模型类及三个资产的离线tokenizer通过，SetR/Qwen聊天模板通过；没有实例化模型、加载权重或初始化CUDA。
- 数据清单99文件约3.89GB均存在且大小一致、manifest SHA256匹配；cpgQA实际读取190语料/1097问题/1097标签，ID和chunk引用一致。没有重算全部99原始文件内容哈希，派生数据和索引仍为空。本工程包未本地安装、src仅__init__.py，衔接代码仍待实现；这些是Agent可继续做的CPU工程工作，无需用户现在重复下载/重装。plan.md的2.4与envs/README.md已集中解释；Qwen逐文件HF清单本次仍未获取，不冒充版本已对齐。
- 用户报告Meta Llama 3.2申请已被Rejected，允许无需HF申请的开放模型替代；随后明确选择**先用Qwen3-4B提示词判断器，不新增训练**。这覆盖下文Pending/等待批准后下载的旧安排，不尝试HF认证、绕过拒绝或获取非官方Llama权重。
- configs/pipeline.toml的controller改为qwen3_4b_instruct_2507、judge_mode=prompt_only、adapter_asset为空、与reasoner共享；保留S2G充分性/缺口驱动的多轮流程设计。原Llama LoRA不能移植到Qwen，官方训练判断器复现延后。仅修改工程草案，判断器提示与调用仍需实现和验证；不宣称已复现官方效果。
- 用户本次要求检查：environment_setup_20261030_01已完成，CPU依赖/类接口检查通过，envs/inference-requirements.lock和环境内environment.json已生成；S2G稀疏源码27文本blob/24 AST复核通过。未加载权重、未运行GPU。
- BGE的13文件、Qwen官方ModelScope分发的14文件已下载并校验，均有模型目录内DOWNLOAD.json。BGE已登记本机路径；Qwen与既定HF commit逐文件相等仍待核实，只标downloaded_staged，不登记为HF版本已就绪。
- public_model_download_20261030_01整体状态failed：前两项完成后，S2G LoRA的adapter_config.json下载TimeoutError，二进制未下载，仅保留0字节partial；未自动重启。原始日志/失败状态保留。LoRA现已从首版清单延后，下载脚本默认跳过deferred/unavailable资产，历史下载清单不改。
- 三轮SetR继续只读引用，二轮E1保留，不继续训练。仍在B阶段收尾，CPU接口和GPU推理未完成；GPU仍须另行批准。**优先候选 A：结构表示不变的证据集合选择。**

### 2026-10-30 模型来源固定与环境实际准备（历史准备记录）

- 最新用户指令：Meta Llama 3.2访问申请已提交，状态Pending。批准前暂停HF认证和Llama-3.2-3B下载，不用非官方替代权重，不改原定模型配置；继续BGE-M3、Qwen3-4B、S2G官方代码及共用环境。用户服务器HF curl超时HTTP 000，网络连接与账号审批是两个独立条件。
- 共用环境不是仅供S2G，覆盖首版BGE/SetR/S2G/Qwen。用户本次要求检查时，外层项目专用tmux确认环境安装pane仍在运行；受限终端os.kill看不到外层PID不等于任务已退出。尚无环境锁或CPU验收成功记录时不得称安装完成，也不重复启动安装。
- 公开模型下载计划新增experiments/01_baseline/01_assets_and_environment/public_downloads.json和scripts/download_public_models.py（默认离线检查）。ModelScope公开文件API可达，BGE大文件SHA256与固定HF版本一致，小文件仍要逐份校验HF Git blob；Qwen官方ModelScope发布按固定文件revision/SHA256暂存，与既定HF commit逐文件对齐尚未完成，不能登记为HF版本就绪或自动接入pipeline。S2G LoRA按固定GitHub commit/blob下载。该流程不含Llama认证或下载，不改pipeline/local模型路径，不加载模型或使用GPU。
- 公开资产下载任务public_model_download_20261030_01已在项目专用tmux启动（pane PID 3173607），依次下载BGE、官方Qwen ModelScope分发和S2G LoRA，合计约10.5GB，不含Llama。启动检查时BGE小文件校验通过、主权重下载中，其余排队；不自动登记本机路径或启用推理。socket/PID/log/status在同名runs目录；启动后不持续轮询。安装任务也仍在运行，CPU诊断确认PyTorch/CUDA缓存文件持续写入，尚未通过CPU验收。
- S2G官方固定commit稀疏Git检出已独立完成于third_party/S2G-RAG-checkout，27文本blob、24 Python AST检查通过；结果为环境安装run目录的source_check.json。排除权重/数据/PDF，保留旧快照；未执行上游代码。安装任务完成后只复核该checkout，不重复clone或覆盖。
- 用户授权推进来源/clone核实和独立环境安装，仍未授权GPU。BGE、Qwen、S2G底座HF revision已通过官方元数据固定，S2G源码/LoRA维持a891e565。详见configs/assets.toml和plan.md的2.3；模型本机路径仍为空，权重下载尚未验收完成。
- 已在artifacts/envs/inference创建Python3.11.15独立venv，include-system-site-packages=false。解释器只读引用本机现有3.11，外部路径只登记在忽略的local.toml:[environment].python_base，不复制旧环境包、不向旧工程写文件。
- 已准备scripts/prepare_environment.sh和候选inference-requirements.txt；后台任务environment_setup_20261030_01安装纯文本基线依赖并做CPU检查，成功后才生成lock/environment.json，再复核已独立准备的S2G稀疏源码检出，保留原文本快照。进程、日志、状态以artifacts/runs/01_baseline/01_assets_and_environment/environment_setup_20261030_01/为准；启动确认后不持续轮询，用户指示时再检查。不能把任务启动当成环境验收通过。
- 外层CPU网络检查中GitHub、PyPI和PyTorch下载站可达，HF直连Connection refused。用户随后已提交Llama申请，目前Pending，并反馈服务器HF连接超时。批准后再认证/下载，凭据不进入聊天、日志或跟踪文件。
- 当前执行环境nvidia-smi无法连接驱动且/dev无GPU设备；只读驱动文件显示590.48.01、CUDA工具元数据12.8。不认定宿主驱动损坏、不修改驱动或全局CUDA，也不启动任何GPU任务。
- 三轮SetR继续作为工程起点，二轮E1保留，最终科研版本未定。**优先候选 A：结构表示不变的证据集合选择。**

### 2026-10-30 模型清单与目录规划（最新补充）

- 用户要求制作下载/clone/复现表格、设计简洁目录，随后要求画出模型安排及后续步骤。表格、Mermaid结构图和目录方案集中在 `docs/plan.md` 的2.1/2.2；结构图按“已有只读引用／待下载权重／复现或实现代码／首版后研究”标明动作。未开始权重下载、环境安装或GPU运行，也未移动任何现有数据和模型。
- 首版新增权重清单为BGE-M3、Llama-3.2-3B-Instruct、官方S2G LoRA、Qwen3-4B-Instruct-2507，主权重约17GB量级，不是显存承诺。三轮SetR只读引用；Qwen共用提取和回答一份权重。S2G只有文本快照而非完整checkout，正式源码/依赖验证仍待完成，树/图及MemFit延后。
- 新模型约定存 `artifacts/models/<资产ID>/<revision>/`；不另建根目录model/models。源码third_party、本工程共享逻辑src、历史数据data、新数据artifacts/data、索引artifacts/indexes、单次运行artifacts/runs、安装环境artifacts/envs；envs保存可提交的安装说明和验证后的锁。
- `configs/assets.toml`已登记4项新资产的计划目录；S2G LoRA来源改为固定commit、记录预期字节数。本机实际模型路径仍为空，不能把planned_directory当作已下载路径。HF模型revision和本机访问权限未核验，Llama受控访问需要用户账号权限，后续如需网页授权再由用户完成。
- 已有data迁移不只是SFT，还包含rag语料、问题和标签；cpgQA已只读核对190条语料、1097个问题和标签及其引用，可供少量历史工程联调，不作为新盲测。当前仍是B阶段，先模型与环境，再用已有数据跑通，最后准备正式benchmark。**优先候选 A：结构表示不变的证据集合选择。**

### 2026-10-30 首版优先级与 SetR 工程起点（最新安排）

- 用户明确近期先搭建能跑通的完整基线，树/图之间的比较与后续优化延后。普通检索首版不以TreeRAG作者仓库、MedGraphRAG完整复现或广泛模型评测完成为前提。
- 用户已明确选择**三轮 checkpoint 作为工程起点**，即 `setr_round3_epoch1` / `checkpoint-602`。这不决定最终科研模块，二轮E1继续保留、不追加训练。
- 当前建议组合为 BGE-M3 dense + 候选数据适配代码 + 三轮SetR + 官方 Llama-3.2-3B/LoRA S2G判断器 + Qwen3-4B-Instruct-2507共用句级提取与最终回答。BGE/Qwen是推荐方案，未下载或部署，未证明任务效果；配置保持 `draft_not_executable`，模型revision、语料与环境仍待准备。不是官方S2G逐项复现。
- `configs/pipeline.toml`已写入此可审核草案；`configs/assets.toml`新增BGE/Qwen的proposed登记，本机路径为空。候选数据适配器是普通代码；S2G LoRA adapter是依附指定3B底座的权重，两者都不是embedding模型。
- 只读检查了旧工程Llama-3.1-8B-Instruct的config/tokenizer及4份非零权重分片，可供后续回答模型备选；未加载或选为当前reasoner。未修改旧工程。
- 当前仍在B阶段，下一步聚焦首版依赖/版本、独立语料和CPU接口。没有GPU运行授权，未开始训练、commit、push或HF上传。**优先候选 A：结构表示不变的证据集合选择。**

### 2026-10-30 架构梳理更新（优先于下文旧状态）

- 用户当前需要先弄清完整链路和每篇论文覆盖的能力，再确定候选型号与复现顺序。架构与接口草案已集中补在 `docs/plan.md` 的“先读：模块怎样衔接”，当前仍是B阶段，未开始实际问答或GPU任务。
- TreeRAG/MedGraphRAG 拟作 SetR 前面同一位置的可替换检索后端；embedding在检索内部提供编码，检索结果到SetR之间需要候选/来源/结构适配器，通常不需要再插embedding。SetR读文本与编号，S2G围绕检索和证据累计控制循环，最终QA需要回答LLM；S2G原框架已提供提取/回答职责，可共用一个底座。各接口和同语料对照仍是设计草案。
- MedGraphRAG 用GitHub MCP固定 `d8040c7485ffbc74ef3cce07492beabb68ae150b`，11份文本快照位于 `third_party/Medical-Graph-RAG/`，Git blob核验通过，9份Python通过AST语法检查；未导入/执行，不是完整checkout。主入口从图gid取上下文后生成并修订回答，不能原样当作20篇原文retriever接SetR；需拆出生成前证据、补来源映射。其他入口、完整论文复现和嵌入依赖均未完成审计。
- 用户的目标语言和TreeRAG官方代码线索此前已询问，仍待答复；不反复要求提供同一信息，不因等待它们停止独立可做的CPU准备。未锁定回答模型、embedding、资料范围或SetR版本，未修改旧项目，未commit/push/HF上传。
- **优先候选 A：结构表示不变的证据集合选择。** 统一容器与保存结构元数据只是接入基础，不代表已经实现该创新或医疗冲突识别。

### 2026-10-29 本聊天后续更新（优先于下文旧状态）

- 用户澄清：TreeRAG、MedGraphRAG、S2G 虽在团队中做过实验，但不能直接移植；本工程需要自行复现官方内容。用户此前亲自完成的是医疗 SetR 微调。不要再等待“已有可用树/图模块”才能推进 S2G；TreeRAG 作者仓库仍需确认，已询问用户师兄使用的链接。
- A 的 CPU 检查重新通过；B 已开始。用户进一步要求先调研 embedding、充分性判断和最终回答模型的参数/性能，再确定架构与推理环境；首版目标语言待用户回复。候选和对照设计集中放 `docs/plan.md`，尚未选定正式模型或安装环境。
- S2G 通过 GitHub MCP 固定代码版本 `a891e5652a8521e4ddbea1fa76771ff6819819e7`；27份文本快照保存在 `third_party/S2G-RAG/`，Git blob 身份核验通过，24份Python源码通过AST语法检查，未导入/执行。不是完整Git checkout，未下载其权重、训练数据和PDF。来源与排除项见同目录 `SOURCE_SNAPSHOT.json`；快照受Git忽略。
- 固定树中未发现许可文件；依赖无版本锁且安装清单不完整；官方 evaluator 前1000题限制和JSON解析失败处理已静态确认。环境及适配问题集中记在 `envs/README.md`。这不代表完成官方复现或本机推理验收。
- 已核实 MemFit 的论文身份为 arXiv:2610.00872v1，作者代码 mitchellpiehl/MemFit；作为长期证据记忆的调研参考，尚未选为必需模块。具体情况见计划，不擅自把它等同于已实现医疗知识更新。
- SetR 继续暂停在第三轮，二轮E1与三轮均保留候选，未启动任何GPU任务、训练、commit、push或HF上传。**优先候选 A：结构表示不变的证据集合选择。**

## 1. 用户目标与已作决定

| 项目 | 已确认安排 |
|---|---|
| 研究目标 | 面向医疗知识冲突，搭建可重复、可审计的多轮检索、证据集合选择与回答系统，并进一步研究知识更新机制 |
| 用户负责部分 | 负责整体 pipeline 搭建，希望 Agent 帮助工程实现、复现与科研实验设计 |
| SetR 训练 | **先停在第三轮，不继续无目的地训第四/第五轮** |
| SetR 模块版本 | 二轮 Epoch1 与三轮均保留，用户后续根据 pipeline 效果决定；未选定唯一默认版本 |
| 结构检索 | 用户此前表示树/图部分已搭建并测试；新会话应先确认现有模块的位置、接口和版本，避免重复从零搭建 |
| 创新讨论第一优先 | **优先候选 A：结构表示不变的证据集合选择**。每次上下文压缩/交接继续保留这句话 |
| 论文路线 | 医疗冲突知识召回与组织 → S2G 多轮控制 + SetR → 小模型推理/回答 → 可追溯的知识更新 |
| 主 benchmark | 用户指定 **ConflictMedQA**；准确任务、数据版本和官方评测仍需下载审计 |
| 聊天边界 | 老会话用于 SetR 历史收尾；新会话以本工程为工作目录负责 pipeline；VideoSearch 属于另一个项目 |

不要把“结构表示不变的证据集合选择”直接写成已经证明新颖或已实现的方法。可讨论保留树/图关系和来源、对不同结构呈现的选择稳定性，但正式数学定义、机制、最接近工作和消融尚未定稿。

## 2. 构想与模块分工

拟建链路：

```text
带来源/版本的医疗知识库
  → 普通或树/图 Retriever 召回候选
  → SetR 对候选做集合选择与排序
  → 证据提取、累计记忆与来源保留
  → S2G 判断证据是否充分、缺什么
      ├─ 不充分：形成缺口查询，进入下一轮检索
      └─ 充分或预算耗尽：最终推理模型生成回答和引用
  → 后续才扩展知识更新建议、审核、版本入库、回退
```

| 模块 | 职责 | 不应混淆之处 |
|---|---|---|
| Embedding | 将问题与文本编码为向量 | 与树/图知识组织是不同层 |
| Retriever | 从知识库召回候选，返回分数和排序 | SetR 无法直接找回候选池之外的文献 |
| TreeRAG / MedGraphRAG | 层级/关系组织与检索后端 | 不只是一个 embedding 模型 |
| SetR | 选择、排列当前候选 | 当前权重未专门训练冲突识别、版本裁决或医疗事实核验 |
| S2G | 判断当前证据是否充分，构造下一轮信息缺口 | 不是最终回答模型，也不是一个新的 embedding |
| 证据提取器 | 提取有用证据、限制上下文增长 | 不能在压缩时悄悄删去反方证据或版本信息 |
| 最终推理模型 | 基于累计证据回答，并说明来源与适用条件 | 不默认“最新文献一定正确”，需区分人群、条件、权威性和时间 |
| 知识更新模块 | 建议/审核/记录知识变更 | 是后期工程目标，尚未实现 |

每轮先保持 SetR 最多20条候选，建立本次编号到稳定文献 ID 的映射；跨轮累计证据可以超过20条。避免把多轮池直接无说明扩为单次40/80条输入。
用户希望尽量召回同主题下冲突双方，不能直接承诺“所有冲突都能召回”。需要单独定义冲突证据覆盖与检索预算。
现有 SetR 可能把反方或旧版本当作低相关项，因此直接串接不等于实现创新；冲突保留机制是待研究内容。
不同版本资料即使正文相似，也要保留各自身份；同源不同患者条件的建议也不一定构成真正冲突。

## 3. 指定论文、代码与尚待核验事项

| 组件 | 来源 | 当前掌握情况 |
|---|---|---|
| S2G-RAG 论文 | https://aclanthology.org/2026.acl-long.1185/ | 用户明确指定；PDF https://aclanthology.org/2026.acl-long.1185.pdf |
| S2G 官方代码 | https://github.com/nianaaa/S2G-RAG | 前会话已读 README，本工程尚未 clone、固定 commit 或运行 |
| Medical Graph RAG | https://github.com/ImprintLab/Medical-Graph-RAG | 前会话已读 README；先对接团队现有模块 |
| Medical Graph RAG 论文 | https://aclanthology.org/2025.acl-long.1381/ | 完整数据与 demo 存在差异，需区分 |
| TreeRAG 论文 | https://aclanthology.org/2025.findings-acl.20/ | Unleashing the Power of Hierarchical Storage for Enhanced Knowledge Retrieval in Long Documents；官方代码地址尚未在本工程确认，勿用同名无关项目替代 |
| ConflictMedQA 论文 | https://aclanthology.org/2025.findings-emnlp.38/ | 任务与官方评测待实际数据/代码审计 |
| 对应 HF 数据入口 | https://huggingface.co/datasets/RDBH/DriftMed | 尚未在本工程下载；数据卡统计是上游说明，不当作本地 EDA 结果 |

以下是前会话阅读上游资料所得，**新会话必须固定上游 commit 后复核**：

- S2G released judge 为 Llama-3.2-3B-Instruct 上的 HotpotQA LoRA，位于官方代码 LoraCheckpoint；作者标注它是性能相近的重训版本。
- S2G 官方本地 reasoner 为 Meta-Llama-3-8B-Instruct；证据提取可共用该 reasoner。
- S2G 提供 BM25、E5 路线；E5 默认 intfloat/e5-base-v2，README 示例每轮6篇、最多4轮。
- 官方 evaluate_S2G-RAG.py 当时存在取前1,000个唯一问题 ID 的逻辑；不能误以为生成多少就自动评多少。
- 将其改为 Qwen embedding、每轮Top20和医疗数据属于适配实验，必须另存配置，不能宣称逐项对齐官方复现。
- MedGraphRAG 完整流程涉及 MIMIC、MedC-K/书籍、UMLS、Neo4j，部分资料需申请或不能重新分发；demo 改用了 PubMed 网页检索，不能与完整流程混为一谈。
- TreeRAG 论文使用 BGE-M3 等组件；复用 Qwen 是工程替代，需要明确记录，不意味着必须额外重做整套树/图工程。

## 4. ConflictMedQA 特别注意

前会话阅读论文/数据卡：DriftMed 说明有4,290个英文场景（正确/错误各2,145），涉及糖尿病与 HIV，研究用途；HF 页面另有约194条 advice 子集。这些版本、子集和关系尚未通过本地下载核对。

- 原任务是判断医疗建议是否符合现行指南，存在人为构造的错误建议，并非天然的“问题 + 检索 corpus + 逐篇正确文献标注”。
- 不要直接把人为错误建议等同于真实历史指南版本，也不要把带 correct/wrong 标签的内容直接加入可检索知识库。
- 需要分别整理题目、评测标签与独立可检索的指南/知识来源，核验论文究竟使用哪些资料和检索设定。
- 多个样本可能共享标准问题模板，甚至是同一原始建议的正误、情景变体。划分按原始来源组做，单纯按问题模板 hash 会错误分组。
- 官方任务可能使用 ECDA（判断正确建议/错误建议的表现）、IKCR 等指标；准确公式、方向和 evaluator 尚待核对，不以一般检索 Recall 代替官方任务分数。
- HF 创建成功不表示具备上游所有数据的再分发许可。不能分发的资料保存来源、下载/处理脚本与校验信息。

## 5. 可复用模型与 SetR 血缘

所有下表资产仍在旧工程，**只读引用，不搬迁、不复制一整套训练目录、不删任何历史 checkpoint**。

| 资产 | 绝对路径 |
|---|---|
| Qwen3-Embedding-4B | /data/setr_repro/models/Qwen3-Embedding-4B |
| Llama-3.1-8B-Instruct 底座 | /data/setr_repro/models/Llama-3.1-8B-Instruct |
| 既有 Teacher | /data/setr_repro/models/Qwen3.8-27B |
| 原 SetR 正式推理资产 | /data/setr_repro/models/SetR-QwenTeacher-Llama3.1-8B-final |
| 原 SetR 训练 checkpoint | /data/setr_repro/outputs/setr_training/checkpoints/setr_llama_final_b2_ga128/checkpoint-345 |
| **二轮 Epoch1，候选模块** | **/data/setr_repro/outputs/medical_setr/checkpoints/e1_medical_replay_70_30/checkpoint-287** |
| 二轮 Epoch2，仅历史候选 | /data/setr_repro/outputs/medical_setr/checkpoints/e1_medical_replay_extra_epoch_v1/checkpoint-287 |
| **三轮 Epoch1，候选模块** | **/data/setr_repro/outputs/medical_setr/checkpoints/round3_zh_e1_parent_ep1_v1/checkpoint-602** |
| 旧推理环境，可只读参考 | /data/setr_repro/qwen_env |
| 旧本地 CUDA 工具，可只读参考 | /data/setr_repro/cuda128 |

血缘：Llama-3.1-8B → 原 SetR345 → 二轮Epoch1/287 → 三轮602。
二轮Epoch2是从二轮Epoch1追加一遍的独立分支，**三轮没有经过二轮Epoch2**。
两份 checkpoint-287 路径不同、权重不同，禁止仅用末尾编号识别模型。

二/三轮权重为完整模型：各有 pytorch_model.bin.index.json + 4个 .bin 分片，不是缺失 safetensors 或只有 LoRA。
已有 Qwen embedding 有2个 safetensors 分片。
2026-10-29 已通过文件存在性/非零大小/index 分片完整性检查；没有在新工程加载权重，也没有做全权重内容 hash。
models/Qwen3-Embedding-4B-hf-incomplete 是历史不完整资产，不要选用。

## 6. SetR 已做实验与适用边界

| 阶段 | 数据与训练 | 重要信息 |
|---|---|---|
| 原训练 | 英文 RankZephyr 来源的 Teacher/SFT 记录35,327条，5 epochs | 记录是同题不同候选组合等训练实例，不是35,327篇 corpus |
| 二轮 E1 | cpgQA 1,040 + BioASQ 5,179 + 通用回放2,951 = 9,170条，1 epoch | 医学验证328题=55+273；单卡每批4、累积8，有效批量32 |
| 二轮 E2 | 同一9,170条再训练1 epoch | 独立新优化器/调度，不等于恢复完整 optimizer 的严格 epoch2 |
| 三轮 | 中文医学17,064 + 通用2,184 = 19,248个独立问题，1 epoch | 二轮E1起点；双卡每卡4、累积4，有效批量32；602次更新、约15.35小时 |
| 三轮医学组成 | cMedQA2 3,866；webMedQA 2,640；CMedTEB 10,558 | 另有中文留出验证1,385题=352+349+684 |

三轮正式数据为 /data/setr_repro/data/medical_public/round3_zh/sft_v2/，不是早期 sft_v1。
三轮主要参数：LR 1e-6、Adafactor、BF16、ZeRO3/CPU offload；输入上限24,576、输出4,096，监督整个 Teacher 示范输出，输入部分不计目标损失。
未使用专门的冲突识别、覆盖奖励或排序偏好损失。
三轮医学多正确来源比例12.42%，二轮医学为67.37%；多篇可接受答案不自动意味着必须联合使用的多跳证据。
三轮通用回放实际按监督词元约8.52%，没有重复采样强凑30%。

| 每遍训练 | 记录数 | 输入词元 | 监督输出词元 | 合计词元 |
|---|---:|---:|---:|---:|
| 原训练一遍 | 35,327 | 43,648,732 | 32,862,382 | 76,511,114 |
| 二轮E1或E2一遍 | 9,170 | 42,780,607 | 9,035,634 | 51,816,241 |
| 三轮一遍 | 19,248 | 89,068,177 | 24,051,255 | 113,119,432 |

原训练实际5遍，不能把上表原训练一遍与累计训练量混用。
以上仅为帮助理解 SetR 能力来源；新任务暂不重训。

### 6.1 最终观测结果：NDCG@10

| 评测/题数 | 检索 | 原345 | 二轮E1 | 二轮E2 | 三轮 |
|---|---:|---:|---:|---:|---:|
| cpgQA / 55 | 0.621515 | 0.758344 | 0.747695 | 0.794002 | 0.761977 |
| BioASQ / 273 | 0.794491 | 0.833320 | 0.835343 | 0.835694 | 0.837194 |
| 中科大脑 / 1255 | 0.691686 | 0.713583 | 0.730528 | 0.735339 | 0.734133 |
| NFCorpus / 323 | 0.412896 | 0.429290 | 0.434582 | 0.432997 | 0.429534 |
| SciFact / 300 | 0.779037 | 0.798586 | 0.805502 | 0.803868 | 0.805395 |
| TREC-COVID / 50 | 0.855287 | 0.858785 | 0.865380 | 0.865794 | 0.863123 |
| 中文内部验证 / 1385 | 0.606083 | 未在此组补测 | 0.639724 | 未在此组补测 | 0.655121 |

结论：三轮相比原模型六套既有评测 NDCG 都提高，但相比二轮E1三升三降；BEIR未显示全面升级，不存在“第三轮必然最好”的结论。中文验证表现更好；小差值不等于统计显著。
中科大脑单逻辑正确来源，Precision@5最高为0.20：前5篇只有1个逻辑正确来源，因此1/5。
BioASQ/NFCorpus/TREC-COVID 有正确文献数超过20的题。SetR只重排同一Top20，Recall@20不会因重排变好；Recall@5、MRR、NDCG可有不同方向。
HC（可改进空间利用率）沿用 (模型−检索)/(Oracle−检索)。Oracle用了标签，只能诊断，不能放进实际 pipeline 或当部署保证；不同模型选择数不同的上限不构成相同预算因果对照。

### 6.2 数据泄露与结论边界

- 原训练按记录划分，35,327训练记录包含4,989个独立问题；3,926旧验证记录包含2,774个独立问题，这2,774个问题都在训练中出现过。
- 这是旧内部验证的同题重叠，不能把旧验证损失当独立泛化证据；不等于中科大脑/BEIR问题已直接泄露，也不能据此认定外部泛化必然下降。
- 二轮回放从旧训练池采样，但不代表其2,951条包含全部4,989个问题；二轮模型通过训练起点继承了原模型已见问题。
- 新任务坚持按问题/来源组隔离；允许不同问题复用文献，但要记录文献接触线索，不能宣称所有资料均未见。
- 医学328与中文1385属于内部留出验证，经常查看的中科大脑/BEIR也不再视为最终未触碰盲测。新 benchmark 的最终测试应预先隔离。
- 不依据验证集逐题错误直接生成纠错训练集，再用同一验证集声称提升。

## 7. SetR 输入、输出与可参考代码

候选是按检索顺序编号的文本，Teacher/SetR可看到文本和位置，不额外依赖后续第21名之后的文献。位置可能带来排序暗示。
SetR是 selector，不直接生成最终医疗回答。Teacher生成是监督中间数据，SFT record是整理后的训练输入/目标；这些准备工作此前已完成，不属于新 pipeline 的必需重跑项。

```text
messages:
  system: 历史 SYSTEM_PROMPT
  user: 问题 + [1] passage ... [20] passage（历史 USER_TEMPLATE）
model output:
  ...示范式分析文本...
  ### Final Selection: [3][1][7]

position → stable ID:
  3 → doc_C, 1 → doc_A, 7 → doc_G

selected: [doc_C, doc_A, doc_G]
final ranking: selected + 未选项按原检索次序补齐
```

- 模型局部编号从1开始。每轮都须保存局部编号到 corpus 文献 ID 的映射。
- 旧评测把选中项按生成顺序前置，并补齐全部20项；提供给回答模型的证据数量另受上下文/预算控制，不能混淆“最终排名”与“全部选中证据”。
- 合法空选择 [] 与解析失败不同。解析失败不能悄悄当 []，多处矛盾选择不能不经审核自动采用最后一处。
- 历史输出曾出现重复枚举、超 token、最终标题变体、多处互相冲突选择；原输出与 retry 均保留，单题补跑曾用 repetition_penalty 1.10/1.15 和8,192输出预算，**不是新项目全局默认参数**。
- 原模型默认温度0的设置不能无条件用于所有最终回答模型，特别是不同模型的 thinking 模式；采样策略需按模型官方建议和控制变量要求审计。

| 只读参考路径（均以 /data/setr_repro/ 开头） | 用途与风险 |
|---|---|
| SetR/eval_setr_50.py | 历史 SYSTEM_PROMPT / USER_TEMPLATE；**不要直接 import 或运行，该旧模块可在顶层启动推理并覆盖产物** |
| experiments/medical_setr/20_evaluation/00_validate_selector.py | prompt_constants()用AST安全取常量；parse_response()/map_response()/final_ranking()作解析与编号映射参考 |
| experiments/medical_setr/30_external_evaluation/round3/run.py | 冻结prompt/候选/标注身份检查；完整排名和旧指标对齐参考 |
| experiments/client_eval/60_medical_round2/finish_legacy.py | process_environment()展示本地CUDA/Ninja/链接路径及缓存设置；直接调用可能在旧项目mkdir，**新项目应迁移后改缓存根，不直接调用** |
| experiments/medical_public/cpgqa/01_retrieval/10_retrieve_full_qwen3.py | 英文数据Qwen检索流程参考 |
| experiments/medical_public/round3_zh/03_embedding_smoke.py | 三轮embedding任务指令/长度压力测试参考 |
| experiments/medical_public/round3_zh/05_full_retrieval.py | 三轮检索和query指令一致性审计参考 |
| experiments/medical_public/common/validate_medical_rag_schema.py | 医疗RAG格式审计参考 |

抽取需要的实现并记录来源、版本与适配差异；不要把旧评测队列整套搬来启动，更不要改动冻结的旧脚本。

### 7.1 已遇到的环境问题

1. vLLM引擎初始化曾因 ninja、nvcc/CUDA头文件和链接目录不完整而失败。新环境需在GPU实验前做可重复的工具/依赖检查，不能认为已有nvidia-smi就足够。
2. 原代码曾把 SamplingParams 类替换成函数，导致 vLLM 类型联合表达式报 TypeError。不要做这种 monkey patch；优先官方参数，确需兼容保持类型语义。
3. 旧CUDA路径 /data/setr_repro/cuda128、旧 qwen_env 是可读参考，不应在其中安装依赖；新工程独立环境，缓存和临时文件在 artifacts 下。
4. 多个 vLLM 实例各预留大比例显存会相互挤占。SetR 8B、judge 3B、reasoner 8B能分别加载不表示可同时驻留；先设计串行加载或受控服务复用，再经批准做显存smoke。
5. 上下文上限需满足输入+输出预算，历史训练/各次评测设置并不完全相同。不能直接把24576/4096套在所有模型上。
6. 只检查metadata/权重分片完整不等于已经推理验收。

## 8. 新工程目前实际状态

| 项目 | 截至交接的事实 |
|---|---|
| 本地根目录 | /data/wyt/medical_conflict_rag |
| GitHub | https://github.com/wytwyt893/medical-conflict-rag，Private；2026-10-29本会话通过连接读取成功，远程为空 |
| 本地Git | 已初始化main，origin为 https://github.com/wytwyt893/medical-conflict-rag.git；尚未commit/push |
| 服务器终端Git认证 | SSH只读测试返回 Permission denied (publickey)；与聊天连接权限独立。HTTPS终端认证尚未验证 |
| HF Dataset | wyt1177/medical-conflict-rag-data，用户确认Private、未设license、无实际医疗数据；本机未登录验证 |
| HF Model | 延后创建，checkpoint版本待定；不急于上传全部权重 |
| CPU检查 | scripts/check_project.py 已通过TOML、路径、现有3模型文件检查；重复初始化无文件变化；忽略规则通过 |
| 新环境 | 尚未安装；Python3.11+标准库能运行当前检查 |
| 新模型部署 | 无；S2G judge及官方reasoner尚未下载/部署 |
| 上游代码 | 本工程尚未clone或固定commit；configs/upstreams.toml均明确未审计 |
| 新数据/索引 | 无；ConflictMedQA、独立指南知识库和embedding均未开始 |
| pipeline | configs/pipeline.toml是draft_not_executable，model_asset为空；不存在已能运行的端到端入口 |
| 其他目录 | /data/setr_repro仍在原位；/data/wyt/videosearch_r1_repro是另一个项目，严禁顺手修改 |

当前结构：

```text
configs/                  资产、上游、pipeline草案、本机路径
src/medical_conflict_rag/  共享实现的包位置，目前只有初始化文件
experiments/
  00_data/                数据准备
  10_baselines/           官方与普通RAG基线
  20_pipeline/            组合pipeline
  30_evaluation/          统一评测
scripts/check_project.py  唯一已有CPU检查脚本
envs/                     环境说明，尚无已验证lock
tests/                    预留，尚无pipeline测试实现
docs/                     plan.md + 本交接
third_party/              上游副本，Git忽略
artifacts/
  data/{raw,prepared}/
  models/
  indexes/
  runs/
  cache/
  envs/                   均为本地大文件/运行区域，Git忽略
```

内部路径相对工程根解析；外部模型集中在 configs/local.toml（Git忽略），可提交示例是 local.example.toml。
配置使用 Python 标准库支持的 TOML，避免骨架阶段就安装 YAML/模型依赖。
新会话先重新检查当前 git status、文件和权限；不要假设旧会话的连接授权自动代表本机Git已登录。
若工具工作区仍只允许 /data/setr_repro，应切换到新项目工作区或按工具权限流程申请目标目录写入；不要把新项目代码改进旧仓库。

复查：

```bash
cd /data/wyt/medical_conflict_rag
python3 scripts/check_project.py
git status --short
```

check中的 structure_ok=true 表示骨架检查通过；pipeline_ready=false 是真实预期状态。

## 9. 接下来按阶段推进

| 阶段 | 工作 | 验收标准 | GPU |
|---|---|---|---|
| A（已完成骨架） | 仓库、配置、资产引用、协作边界 | CPU结构检查与忽略规则通过 | 无 |
| B（下一步） | 审计S2G源码、commit、许可、实际依赖；确认已有树/图模块；设计独立环境 | 能区分官方复现与医疗适配，列出缺失模型/环境，不启动GPU | 无 |
| C | 下载审计ConflictMedQA、对应知识资料、来源分组与格式；实现候选/证据/标签接口 | 标签隔离、划分无来源组泄露、CPU模拟完整链路通过 | 无 |
| D | S2G/SetR/最终模型分模块加载与少量端到端smoke | 对齐、解析、异常、时间、显存与续跑可核验 | 用户事先批准 |
| E | 固定配置的普通RAG → S2G → S2G+SetR → 树/图+S2G+SetR | 同题比较，记录轮数/检索量/token/调用成本 | 用户事先批准 |
| F | 冲突保留、结构表示不变的集合选择、版本决策、更新机制 | 新颖性检索、专项指标、受控消融、更新审核与回退 | 再规划 |

最终推理模型建议：
- 官方S2G路径先用 Meta-Llama-3-8B-Instruct；已有Llama-3.1-8B可做接口适配，但不能标成完全相同底座。
- Qwen3-8B可作为后续受控替代，需固定thinking模式和预算。
- 既有Qwen3.8-27B可作小规模强模型参照；不默认同时部署或批量调用。
- 证据提取先共用reasoner，减少模型数；是否中文优先、目标语言和答案形式须结合实际benchmark确认。

初期只做模块增量对照，不同时改retriever、selector和reasoner。
官方S2G每轮6篇与SetR适配每轮20篇需要明确两套配置，并控制或报告总预算，不能把更多检索量的收益全部归因于新模块。
除最终答案指标外，后续应预先定义冲突双方覆盖、证据保留、版本正确性、引用可追溯、轮数/耗时/token等；无相关标注时不能伪造逐文献Recall。
初期先把可复现基线做实，知识库自动写回与自改进/RSI属于后续探索，不先自动重训或自动改库。

## 10. 操作与汇报约束

1. 公共服务器，最多2×A100-80GB；每次运行前重新检查占用，不碰其他人的进程。当前显存和空闲状态不在本交接中承诺。
2. GPU任务先汇报阶段、目的、数据量、卡数、参数、预计耗时，获明确授权再启动。当前用户授权的是工程准备，没有授予任意GPU任务。
3. CPU的读取、下载、审计、脚本准备可在当前任务范围内自主推进；不把必要步骤拆成反复确认。
4. 长任务优先tmux，确认启动后给session、socket、PID、日志、输出位置并结束turn；不常驻Agent轮询，用户另有指示时例外。
5. 可人工审核的输出格式/重复/长度异常保留并标记，尽量跑完整个全量后统一审查；OOM、引擎、I/O、输入错位等关键错误停止。
6. 不自动commit/push或上传HF，用户手动审核提交。不开启自动重训、不删除checkpoint。
7. 只写新项目；旧SetR只读、VideoSearch和其他师兄目录不动。新环境、下载和缓存集中在工程内；不全局改CUDA/Conda/SSH/Git。
8. 数据原始输入不覆盖，标签不凭模型判断扩充；不同模型比较用同题、同候选、同标注，smoke随机不同就不能作逐题效果比较。
9. 保持少文件、清晰命名、共享实现；不为每个smoke另建MD。正式全量结果集中汇总，错误分析与进度用聊天说明。
10. 中文低门槛解释；英文专有词后加中文说明。汇报包含“当前阶段/进度、脚本做了哪些对齐/检查、运行结果”。
11. 不要求用户在聊天里发密码、HF Token或SSH私钥。需要账号网页登录时给具体步骤，由用户完成。
12. 每次压缩/交接保留：**优先候选 A：结构表示不变的证据集合选择**。

## 11. SetR最终报告与可追溯结果

| 内容 | 路径 |
|---|---|
| 三轮最终全量汇总 | /data/setr_repro/docs/medical_setr实验记录/round3/SetR × 三轮全量评估汇总-10.28.md |
| 三轮机器汇总 | /data/setr_repro/outputs/medical_setr/external_evaluation/round3_summary_v1/summary.json |
| 中科大脑四阶段对照、指标公式 | /data/setr_repro/docs/medical_setr实验记录/round3/SetR × 中科大脑四阶段全量对照-10.28.md |
| 二轮E1全量汇总 | /data/setr_repro/docs/medical_setr实验记录/round2/SetR × 二轮微调后全量评估汇总-10.19.md |
| 二轮E2全量汇总 | /data/setr_repro/docs/medical_setr实验记录/round2/SetR × 二轮微调Epoch2全量评估汇总-10.26.md |
| 三轮最终数据与审计 | /data/setr_repro/data/medical_public/round3_zh/sft_v2/ |
| 训练最终状态 | /data/setr_repro/outputs/medical_setr/checkpoints/round3_zh_e1_parent_ep1_v1/completed.json |

2026-10-29读取机器汇总：passed=true，unresolved=[]；评测实例3,641、生成记录5,026（包含两个模型各做中文1385，不是5,026个独立问题）。生成异常已完成授权补跑和审核，SetR收尾完成。
新pipeline不用重开旧BEIR队列或补训练；优先从阶段B开始。
