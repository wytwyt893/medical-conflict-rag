# Medical Conflict RAG：新会话交接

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
