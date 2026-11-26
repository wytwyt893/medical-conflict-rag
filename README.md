# Medical Conflict RAG

2026-11-25最新：**GPU0正在Tree32道无效题完整补跑；GPU1仅准备BGE＋原SetR/原Qwen Judge＋Llama3.1提取/回答的三医学Smoke**。Llama3.1原生128K、本地12推理/许可文件和BF16张量已与Meta固定版本核对，复用现有权重，无需下载。旧Llama3 8K及公开多跳计划保留；新Smoke各5题、原预算/索引/4轮Top20，1062项CPU检查及三库身份复核通过，GPU1批准仍false，见[模型与Smoke说明](experiments/02_research/19_llama_downstream_ablation/README.md#11月25日bge原judgellama31医学smoke准备)。

2026-11-24当前执行：原版Llama3-8B的13文件/16.07GB及完整CPU核验已完成，**合作方Retriever＋原SetR＋原Qwen Judge＋Llama Extractor/Reasoner**接口已完成CPU对齐。三库分片、上传/任务查询、5题文字问答与EM/F1已准备，983项CPU检查通过；Hotpot真实20段/5题接口Smoke也已通过，30候选与原文/来源/分数/顺序及SetR输入一致。尚未上传Full或运行GPU问答；另两库接口未实测，下一需确认全库容量/英文设置等。[数据与脚本使用说明](experiments/02_research/19_llama_downstream_ablation/README.md)。原版Llama总长8K；超限保留无效记录，不静默删句，不直接套旧长输入配置。

2026-11-23当前主线：**Multi-hop RAG性能与效率 → S2G HotpotQA基线 → 固定条件的SetR插入对照**，随后2Wiki/TriviaQA，MuSiQue后置。[Phase 0资产与协议检查](reports/multihop_s2g_phase0_audit_2026-11-23.md)保留当时状态；现已有三套公开QA/语料和Llama3-8B，检索索引及官方Llama-3.2-3B Judge资产仍缺，当前固定Qwen Judge路线另列受控适配。医学三套结果/Trace冻结，医疗扩量、复杂Claim和树图集成挂起；Tree离线资产保留，未来qwen3.8-27b只登记计划。[当前任务队列](docs/plan.md#2-后续科研与开发的唯一队列)覆盖下方历史状态。

2026-11-21：[Tree04最终T2-Direct对照](reports/t2_direct_comparison.md)完成CPU验证。复用缓存，无模型/GPU新增调用；原文交付效率改善，但人工Gold仍0，最终INCONCLUSIVE。927项CPU检查通过；停止扩大Tree实验，保留T2/Direct资产。[最终决策](reports/t2_final_decision.md)。

2026-11-21：[Tree04双路线真实Smoke已验收](reports/tree04_parallel_smoke_results.md)。A完成129段BGE编码与96份检索对照，4K下未见总体优势，宽预算有待人工核查的来源提示收益；B单行4/4格式通过但0/4来源门控通过，仍有错引用/无据条件。907项CPU检查、100历史Hash通过，GPU已释放；本批结束，不自动扩106行或QA。

2026-11-21：[Tree04两条独立验证准备](experiments/02_research/07_treerag_reproduction/tree04_parallel_v1/README.md)已完成CPU阶段：A保留106行/56Chunk，准备同16查询的行级检索；B准备4条单行稀疏抽取。903项工程检查通过，历史Hash不变；两支均待独立GPU批准，尚无新检索或语义收益结论。

2026-11-21：[Tree04语义审计与最小修复](experiments/02_research/07_treerag_reproduction/tree04_semantic_audit_v1/README.md)完成CPU阶段。25组/5检索Trace对应，未发现工程映射错位；原表格恢复106条推荐行＋4图注，原56块保留。T3只生成有限字面规则候选，新Qwen与检索收益尚未验证；844项CPU检查通过，下一为有限GPU小测及目标证据审核，不扩全库。

2026-11-20最新：**先集中TreeRAG**。从原章节树到真实建库/检索，再到完整Pipeline、全库Smoke与721题评测的计划已集中到[plan 2.1.15.4—.12](docs/plan.md)。现有端口还不能直接代替正式合作方运行入口；下一先确认模型/重排与预算。图和算法暂挂，无新增运行授权。

2026-11-20当前主线：**算法暂挂，先补树/图Retriever工程**。Tree原章节结构、分组/遍历端口及Graph来源映射接口已补；图首版只用既有Benchmark语料，不加外部资料。纯CPU材料准备不代表真实LLM建树、医学图或Embedding索引已完成。模型/数据库/真实Smoke范围待确认，见[当前队列](docs/plan.md#21-p0合作方full单轮检索与公平对照)。

2026-11-20：[G2 Extractor检查](reports/extractor_failure_attribution_audit.md)完成302道未答对题的CPU流转重建。旧22条只是来源预警；另37题有部分已选关联研究未摘录，仍待人工确认。没有发现已摘原句从累计视图丢失；关键证据漏检率NA。28题人工复查队列已准备，786项检查通过。暂停V4.1，不启动模型/API或改变冻结Baseline。

当前任务以[唯一队列](docs/plan.md)为准；正式Benchmark结果集中在[Benchmark实验记录](docs/benchmark实验记录/README.md)，下列带日期内容保留此前工程过程。

2026-11-19当前：[Claim V4.1账本与Gate](reports/claim_v41_ledger_gate_audit.md)完成2次B，冻结A不重跑。4个Result全部有响应，仍0条Claim：40字段漏写、2字段重复、2个literal links不合格。模型仍按问题相关性筛选，尚不能评价完整跨句条件关联。汇总文件冲突已在独立CPU子目录恢复，未追加GPU；774项检查通过，GPU释放/批准关闭。下一仅CPU设计与人工复核，不改G2或历史。

2026-11-19当前：[Claim V4解耦](reports/claim_v4_decoupled_results.md)已完成A2/B2次真实生成。26句完整，A4条ID通过、初看排除1条方法句；B漏必填字段且已有值与原文不一致，0条接收。735项检查及原始输出CPU重放通过；GPU释放、批准关闭。下一仅CPU协议诊断及人工复核，不追加Judge/API/训练，不改G2或历史。

2026-11-19最新：[Claim V3完整输入](reports/claim_v3_smoke_results.md)完成两篇26句、2次真实生成，接收0。输入覆盖已修好，但第一篇JSON坏，第二篇把医生结果写成患者结果且引用清单不一致；不是超长/OOM。GPU已释放、批准关闭，下一先CPU设计结果句与测量者的可检查绑定，不追加调用或修改正式Pipeline。

2026-11-19此前：[Claim V2四窗口](reports/claim_v2_smoke_results.md)已完成4次真实生成：7条格式通过、5条出处通过、0条字段支持通过，最终接收0。旧窗口仅提供13/26句，部分关键结果未进入输入；不能声称医学提取有效。GPU已释放、批准关闭，下一只做CPU覆盖/引用组织检查与人工复核，不追加GPU/Judge/API。

2026-11-19最新：[qid3提取对照](reports/multispan_claim_extraction.md)和[Judge依据](reports/judge_grounding_pilot.md)已完成11次固定输入调用，约4.12分钟；当前主要发现为Claim格式/出处接收失败和X2空集合，尚不能声称多Span提取或Judge质量提升。GPU已释放且批准开关关闭，先人工审核与CPU改进，不追加GPU。

2026-11-19此前CPU准备：[12题人工证据工作台](reports/human_annotation_pilot.md)已准备，含原句/上下文、多Span字段与关系审核、JSONL导出/导入和合并验证；另有3个独立开发案例，原72身份不变。qid3提取/Judge依据对照脚本已过CPU检查，GPU尚未获本批批准，当前没有新模型成绩或人工Gold。代码见[12_multispan_review_pilot](experiments/02_research/12_multispan_review_pilot/README.md)。

2026-11-18：三组Baseline冻结后的[72题医学证据检查](reports/72_questions_evidence_audit.md)与[Evidence State旁路](reports/evidence_state_v1.md)已完成：822条Claim候选、310条逐轮快照、72份复核卡，602项CPU测试通过。全部为待人工确认的Silver；历史QA成绩未改，未接入在线流程。入口见[独立研究目录](experiments/02_research/11_medical_evidence_state/README.md)。

**2026-11-09科研路线v1.0：医学证据冲突、知识更新与多轮检索决策。** 当前BGE-M3→SetR→Qwen提取→S2G-style Judge→Qwen回答已运行；三套冻结成绩为TempoMed75.73%、HealthContradict70.37%、MedEvidence48.59%。它们是自建全库检索适配协议，原配置、输入、Trace及评分不追改，不宣称全部严格复现官方协议。

| 顺序 | 下一步 | 边界 |
|---|---|---|
| P0／2.1 | 合作方完整RAG单轮检索，与同口径BGE比较 | Full许可、合作方存储/容量/模型配置/删除方式确认前不上传 |
| P1／2.2 | [S2G Qwen Judge接入准备](experiments/02_research/09_s2g_judge/README.md)：独立epoch3 LoRA及greedy开发评测已交付 | 本项目只读检查及CPU适配完成；无医疗监督。先完成合作方对照，再单独申请Judge小批GPU与消融，不重复训练/开发集推理 |
| P2／2.3 | Evidence Claim Builder及Conflict/Coverage最小设计 | 先查方法及已有Trace，再由用户审核；冲突存在与证据不足分别判断，效果未验证 |

详细职责、Full条件表及S2G差异检查步骤见[计划第2节](docs/plan.md#2-后续科研与开发的唯一队列)。优先候选A“结构表示不变的证据集合选择”继续保留；不把模块组合、信息增加或已有相关性选择当成创新成立。本次规划不授权GPU、训练、全量/API运行或上传；提交与推送仍由用户单独确认。

2026-11-09：三套BGE Baseline全量均已完成。TempoMed r2为75.73%，HealthContradict r1为70.37%（57/81），MedEvidence r1为48.59%（138/284）；独立复算及中间记录检查通过，正式记录见上方索引，本批GPU批准清空。合作方Windows Smoke回传已验收，下一确认Full上传条件和单轮对照设置；未上传Full或运行新GPU任务。四个TempoMed raw旧软链接已在全量结束后清理，真实数据保留。

合作方当前使用[Windows v2适配说明](experiments/03_benchmark/tempomed/partner_rag/README.md)：用户已完成20块/5题真实Smoke，Linux回传检查通过，100条候选准确恢复原来源/位置，5题Query与BGE首轮一致。SetR格式及CPU输入长度通过，未加载模型或用GPU；`char_ranges=[]`在radius0下可用。11-09已检查557篇许可证，新CSV在`artifacts/data/derived/tempomed/license_audit_20261109_01/`：242篇可按条款准备、238篇集中确认用途、77篇逐篇复核；旧清单及正文未变。Full35906块/721题仍锁住上传，合作方授权及服务版本/容量待确认，窗口扩展未测；v1仅留作旧草稿。

2026-11-09数据入口清理：`artifacts/data/`剩余11个旧目录链接已删，3份共用`corpus.jsonl`文件链接保留。脚本/配置改用按Benchmark归类的路径；旧记录通过`python scripts/experiments.py resolve <旧路径>`定位，历史内容不回写。739份数据及1267份运行文件SHA不变，339项CPU检查通过；未用数据仍在`暂时不用/`，不删除。

2026-11-08数据整理：`artifacts/data/raw/`和`derived/`按TempoMed、MedEvidence、HealthContradict归类，其余集中在`暂时不用/`；按用户最新指令保留ConflictMedQA，不删除。699个文件内容不变，当前数据旧入口保留相对链接，迁移表在`artifacts/data/layout.json`。合作方[Windows离线适配](experiments/03_benchmark/tempomed/partner_rag/README.md)已准备：Smoke20块/5题、完整35906块/721题；只检查格式，未联网或新增GPU任务。上传字段表和范围待用户确认。

2026-11-08：[TempoMed r2](<docs/benchmark实验记录/TempoMed/medical_conflict_rag × TempoMed - r2 - 11.8.md>)已完成：固定打乱721题，546正确、ACC75.73%，异常保留。另两套Benchmark的单/双卡Smoke结束；Health首次全量因分句位置问题中止，保存52题。修复后用户另批准剩余29题→Med284题，20:24在tmux启动续跑，Health两卡运行、Med排队，预计5–7小时。最新进度和两个逐卡日志见[唯一队列](docs/plan.md)；发布立场/答案只用于评分，后续接合作方完整检索工具及树/图后端，暂停零散错题优化。

双卡推理batch=1/2/4/8测速已完成（23:11:59—23:42:09）：同量输入耗时327/487/449/458秒，本次batch1最快；无OOM/截断/格式异常，两卡已释放显存。批量会改变部分SetR选择，后续建议各卡独立跑题、每卡batch1，端到端提速仍待验证。入口`experiments/03_benchmark/tempomed/throughput.py`；[结果](artifacts/runs/03_benchmark/tempomed/throughput_20261106_01/result.json)。本批批准已清空，全量与训练未授权。

当前TempoMed入口：[experiments/03_benchmark/tempomed](experiments/03_benchmark/tempomed/experiment.toml)。修复后同10题重测已完成（2026-11-06 21:39:57—22:02:16）：10题均有格式有效答案，ACC=8/10；3题充分、7题4轮上限，需检查Gap。103次生成调用、112条逐轮证据原文位置、表格来源与10题CPU重放检查通过，独立复算评分一致。[评分](artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_02/metrics.json)、[逐题查看页](artifacts/runs/03_benchmark/tempomed/smoke_A_20261106_02_acceptance_01/viewer/viewer.html)已保存；这是小样本工程结果，不是全量或创新结论。当前GPU批准已清空，后续逐批批准。

Smoke错题检查已完成：[第13.10节](docs/benchmark_audit.md#1310-smoke错题与轮数耗尽检查2026-11-06cpu)。第6题条件性证据已到最终输入仍选错；第8题目标版本文档被SetR保留后，关键句在提取环节遗漏。另有6题11轮状态重复；只做CPU检查，未修改Baseline或自动启动新实验。

实验目录已整理：[当前与历史入口](experiments/README.md)。本轮移除6份旧脚本、合并2个CPU入口为1个，删去旧指标专用的8项测试；其余153项CPU测试通过，原文件留有可恢复备份。

顶会论文导向的医疗RAG Agent工程，以医疗数据冲突判断/推理为研究入口，结合TreeRAG/MedGraphRAG与SetR-S2G思路。首版真实工程链路已运行：BGE→三轮SetR→Qwen提取→S2G式充分性/缺口循环→Qwen回答；首批10题保存完整真实记录并通过来源/引用完整性核查，1题预算耗尽仍不充分。医学回答正确性和研究创新仍待验收。**优先候选 A：结构表示不变的证据集合选择。**

2026-11-06最新：首轮TempoMed切块与评测范围已确认，Baseline保持不变。[Benchmark审计第13节](docs/benchmark_audit.md#13-2026-11-06-重新筛选病例问题与文档间知识差异)的13.2.7记录上下文切块，13.2.8记录用户确认口径。721题/557篇原文保留；新候选artifacts/data/derived/tempomed_context_candidate_v2含35906块，含上下文至多512 BGE token，多段正文/表格XML可回溯，附6组前后对照；旧72533段及原文依赖保留。首轮全库检索、不设时间截断、不删异常题；Smoke单打乱，正式原题加双打乱/E固定，共2163答题实例，主ACC含弃答/无效，完整Trace保留，暂不加医学judge。tempomed_evaluation.toml已登记，当前2.1.3.2.5的正式输入/评分CPU适配待实现，无训练集或正式新划分。既有161项CPU测试通过；未建向量索引、运行TempoMed模型/GPU或证明效果提升，用卡仍另批。MedEvidence备选，ConflictMedQA主任务适配暂停；下文v1为此前过程。

2026-11-05夜间工程任务已完成：5批完整运行共110次题目执行、50道不同问题、101条格式有效回答，595次生成调用；113项CPU测试及全部110次缓存重放检查通过。短引用编号的可选接口使A10题有效回答8→9、B40题35→39；仍有Judge类别异常及轮数耗尽，未证明医学正确率或A/B优劣。[集中验收结果](artifacts/runs/01_baseline/07_acceptance_and_replay/overnight_acceptance_20261105_01/result.json)。

历史研究准备：两个ConflictMedQA profile已固定下载/审计并保留候选，当前不作主任务适配。两版NIH指南1254页、40组空白复查表及仅供来源审核的BGE页级搜索已准备，未进入正式QA。TreeRAG作者仓库待提供，MedGraph仅源码/接口审计，均未接入完整推理。TreeRAG链接、ADA2025下载和临床协助信息按用户要求记入plan2.1.2 TODO，暂缓等待补充。无训练、commit/push或HF上传。

2026-11-05白天：A策略新增显式逐轮文档顺序视图，真实同10题回归完成（9条格式有效，1条Judge异常；另1题预算耗尽仍有回答但证据不足），来源/元数据审计及新10次CPU缓存重放通过。当前136项CPU测试通过。后续每批GPU任务须用户明确批准，配置已清空授权；文档输出顺序不等于证据句子优先级或跨轮可信排名。

前期[Benchmark审计](docs/benchmark_audit.md)：广义医疗知识差异/演化定义保留，原62份公开文件审计记录保留；新主任务要求差异位于检索证据之间，最新候选与缺项集中在第13节，不沿用此前ConflictMedQA推荐直接跑分。

2026-11-06：完成[版本热度与EDA](docs/benchmark_audit.md#11-2026-11-06公开版本热度外部使用与-eda)，核验两版8580条候选输入/独立标签后，用户决定首轮先用v1（ConflictMed.jsonl/llama70b）；未激活正式评测。[逐题追踪页](artifacts/runs/01_baseline/07_acceptance_and_replay/pipeline_trace_viewer_20261106_04/viewer.html)可离线展开历史10道真实cpgQA的中间输入输出，54次生成调用匹配，未重新推理；136项CPU测试通过。

远程开发时，本机浏览器无法直接访问服务器的`file:///data/...`。可下载单个`viewer.html`后打开，或将服务器端口8765通过VS Code转发，再访问本地转发地址的`/viewer.html`；[访问步骤与服务记录](docs/benchmark_audit.md#121-已交付的本地查看页)。

## 入口

| 项目 | 位置 |
|---|---|
| GitHub 代码仓库 | https://github.com/wytwyt893/medical-conflict-rag （Private） |
| HF 数据仓库 | https://huggingface.co/datasets/wyt1177/medical-conflict-rag-data （用户已创建，暂不上传） |
| 按主题查实验、配置和结果 | [experiments/README.md](experiments/README.md) |
| 工程计划 | [docs/plan.md](docs/plan.md) |
| 唯一任务队列 | [第2节：官方S2G HotpotQA→SetR配对对照→2Wiki/TriviaQA](docs/plan.md#2-后续科研与开发的唯一队列)；医学/树图任务挂起，下方旧记录仅供回溯 |
| 模型下载、源码与复现清单 | [docs/plan.md：4.1](docs/plan.md#41-模型下载与复现清单) |
| 模型安排与后续步骤结构图 | [docs/plan.md：4.1.1](docs/plan.md#411-模型安排结构图) |
| 工作目录与存放约定 | [docs/plan.md：4.2](docs/plan.md#42-工作目录规划) |
| 模型来源与环境记录 | [docs/plan.md：4.3](docs/plan.md#43-实际执行进展固定来源与准备独立环境) / [envs/README.md](envs/README.md) |
| 三状态、双策略接口与CPU模拟 | [docs/plan.md：4.6](docs/plan.md#46-三状态双策略接口与cpu模拟) |
| 固定数据与真实单题数据流 | [docs/plan.md：4.7](docs/plan.md#47-最新进度与真实cpgqa数据流2026-11-05) |
| 新会话交接（研究方向、SetR资产、当前进度） | [docs/handoff.md](docs/handoff.md) |
| 模型与数据登记 | [configs/assets.toml](configs/assets.toml) |
| 上游来源与复现状态 | [configs/upstreams.toml](configs/upstreams.toml) |
| 实验配置草案 | [configs/pipeline.toml](configs/pipeline.toml) |
| 本机路径示例 | [configs/local.example.toml](configs/local.example.toml) |
| 已移植的SetR历史数据 | [data/README.md](data/README.md) / [configs/data.toml](configs/data.toml) |

## CPU 初始化与检查

使用 Python 3.11 或更新版本；当前脚本只依赖标准库，无需安装 PyTorch、vLLM 或任何模型。

```bash
cd /data/wyt/medical_conflict_rag
python3 scripts/check_project.py --init-dirs
python3 scripts/check_project.py
```

读取与当前共享源码相符的已保存真实推理验收证据（本命令仍不加载模型）：

```bash
artifacts/envs/inference/bin/python -I -B scripts/check_project.py \
  --runtime-run artifacts/runs/01_baseline/06_document_order/pipeline_smoke_A_document_order_20261105_01
```

`engineering_pipeline_executable=true`表示已有共享源码相符的真实工程记录及完整性核查；`research_pipeline_ready=false`表示正式冲突数据、语义验收和科研证据尚未就绪。兼容字段`pipeline_ready`仍指正式科研评测就绪，不能用它否定已经运行的工程链路。

首次克隆后，复制 `configs/local.example.toml` 为 `configs/local.toml`，填写本机资产路径。
`local.toml` 被 Git 忽略。后续命令可从任意工作目录执行，检查脚本按自身位置定位工程。

检查覆盖：TOML 解析、内部路径边界、上游版本登记状态、现有模型的配置/tokenizer/权重分片完整性。
只读取小型元数据与文件状态，不加载权重、不使用 GPU、不生成 embedding、不访问 HF。
本命令不重新加载模型；执行证据来自已完成run。独立CPU校验已核对BGE/Qwen选定文件完整内容，并记录二轮/三轮SetR完整文件指纹；其他备选仅做元数据检查。文件校验不能代替推理验收或官方复现。旧run源码快照仍可审核，但不能替代当前新增接口的执行证据。

## 已完成的CPU接口与模拟（1.0.3）

```bash
artifacts/envs/inference/bin/python -I -B -m unittest discover -s tests -v
```

当前175项CPU代码检查，修改功能后用来检查已有行为是否正常；不是医学题准确率，也不运行真实模型或GPU。20份测试按用途分组，统一命令不变，也可将上面的`-s tests`替换为单个子目录。

| 目录 | 文件/检查项 | 检查什么 |
|---|---:|---|
| `tests/common/` | 10/100 | 数据与标签隔离、检索、模型接口、A/B循环、引用和文档顺序；用卡授权、历史重放、查看页 |
| `tests/benchmarks/` | 7/52 | TempoMed切块/原文位置/选项打乱/评分/批生成补齐和停止，以及共用数据格式读取 |
| `tests/research/` | 3/23 | 树遍历、结构来源和冲突记录的预备接口；不代表已复现模型或验证创新 |

整理保留全部检查项，迁移前文件与路径清单在`artifacts/runs/01_baseline/08_repository_organization/tests_layout_20261106_01`；旧路径可用`scripts/experiments.py resolve`查询。两种循环共用Candidate History、Working Set、Evidence Memory及外部Conflict Registry；A按本轮检索选择并累计证据，B联合旧新重选并发布当前提取证据视图。默认未选定唯一科研策略或旧新比例。

以下命令只使用虚构的CPU脚本返回值；6/4是显式演示参数，不是科研默认值。输出目录须使用未存在的编号：

```bash
artifacts/envs/inference/bin/python -I -B experiments/01_baseline/02_data_and_cpu_interfaces/cpu_smoke.py --mode loop \
  --output artifacts/runs/c0_loop_smoke_manual_01 --strategy both \
  --old-max 6 --new-min 4 --pool-order old_first --novelty retrieval_batch
```

已完成示例位于 `artifacts/runs/01_baseline/02_data_and_cpu_interfaces/c0_loop_smoke_20261030_01/`，含manifest、逐轮traces.jsonl、A/B最终状态和result.json。模拟不导入torch/Transformers，不读取权重或实际QA数据，不联网、不训练、不使用GPU。当前项目包未做本地安装，测试/实验入口只在当前进程加入工程src路径。

1.0.4已固定artifacts/data/prepared/cpgqa_engineering_v1：190段原文、1097道原问题、独立的原始标签，未新增划分或改写答案。真实cpgQA单题的两轮脚本示例在artifacts/runs/01_baseline/02_data_and_cpu_interfaces/cpgqa_dataflow_example_20261105_01；输入为真实问题/正文，模型返回仍是模拟，不是实际问答结果。

该示例的result.zh.jsonc为逐行中文注释阅读版，全部值与result.json相同；原JSON保持字节不变，供程序读取。

```bash
artifacts/envs/inference/bin/python -I -B experiments/01_baseline/02_data_and_cpu_interfaces/prepare_cpgqa.py \
  --output artifacts/data/prepared/cpgqa_engineering_v1 --verify
```

## BGE检索接口与CPU检查（1.2.1）

retrieval.py已提供本地BGE显式加载、CLS/L2向量接口、带身份校验的NumPy索引、Top20候选与来源返回。导入不会加载模型；真实编码仅在显式调用BgeM3Encoder.from_local时发生，不自动联网下载、不静默截断或重试。

```bash
OPENBLAS_NUM_THREADS=1 artifacts/envs/inference/bin/python -I -B \
  experiments/01_baseline/02_data_and_cpu_interfaces/cpu_smoke.py --mode retrieval \
  --output artifacts/runs/bge_interface_cpu_manual_01
```

输出目录须不存在。早期CPU结果artifacts/runs/01_baseline/03_bge_retrieval/bge_interface_cpu_20261105_02使用明确标记的假向量，不能作语义检索结果。当前另有真实BGE索引artifacts/indexes/cpgqa_engineering_v1/bge_m3_bf16_20261105_01及独立1097题查询向量；真实检索覆盖结果在artifacts/runs/01_baseline/03_bge_retrieval/cpgqa_retrieval_evaluation_20261105_01，Top20参考段命中1030/1097。该数是历史单指南资料的段落覆盖，不是答案准确率或独立医疗冲突成绩。

## 目录

| 路径 | 内容 | 进入代码 Git |
|---|---|---|
| `configs/` | 项目级资产、上游版本、数据与Pipeline配置；本机路径单独保存 | 是，排除 local.toml |
| `src/medical_conflict_rag/` | 后续共享 Python 实现 | 是 |
| `experiments/01_baseline/` | 第1节：按主题组织工程脚本、实验配置、结果入口及用途清单 | 是，results只保存相对链接 |
| `experiments/02_research/` | 第2节：正式数据、指南、顺序诊断、树图及冲突接口准备 | 是，results只保存相对链接 |
| `experiments/03_benchmark/` | 每个Benchmark一个目录；common放共用下载/读取工具 | 是，results只保存相对链接 |
| `scripts/` | 工程检查及后续少量启动工具 | 是 |
| `tests/` | common/benchmarks/research三类CPU自动检查；改代码后检查旧功能是否正常 | 是 |
| `envs/` | 经过验证的环境说明与依赖锁定文件 | 是 |
| `docs/` | 方法设计和最终正式评测记录 | 是 |
| `third_party/` | 独立下载的上游代码副本 | 否 |
| `data/` | 移植的SetR历史数据，按数据集与训练轮次组织 | 否 |
| `artifacts/data/` | 后续新任务的原始与派生数据 | 否 |
| `artifacts/models/` | 新下载模型；已有 SetR 资产只引用原路径 | 否 |
| `artifacts/indexes/` | 向量、树、图索引 | 否 |
| `artifacts/runs/` | 逐题预测、检索轨迹、指标和日志 | 否 |
| `artifacts/cache/` | HF、编译及临时缓存 | 否 |
| `artifacts/envs/` | 后续独立 Python 环境 | 否 |

`--init-dirs` 只在工程内创建缺失目录，可重复运行，不复制配置、不覆盖文件、不安装环境。

新模型按 `artifacts/models/<资产ID>/<revision>/` 存放，官方源码在 `third_party/`，我们自己的模块在 `src/medical_conflict_rag/`。
现有SetR权重继续通过本机配置只读引用原路径。`data/`保留已移植的历史数据，新数据和派生版本进入`artifacts/data/`，单次实验结果集中在`artifacts/runs/<阶段>/<主题>/<run_id>/`，从相应实验目录的`results/`进入。

## 模块边界

知识库 → Retriever 候选 → SetR 选择/排序 → 证据累计 → S2G 判断信息是否充分。
信息不足则构造下一轮查询；信息充分或预算耗尽后调用最终回答模型。
树/图模块提供可替换的检索后端，embedding 作为独立资产管理。

本工程有独立CPU模拟入口及真实模型smoke入口experiments/01_baseline/04_pipeline_qa/run_smoke.py，后者按experiments/01_baseline/04_pipeline_qa/smoke.toml执行先1题再累计10题的工程检查。1.2/1.3首版接口与CPU检查完成，实际GPU/问答结果以单次run为准；代码可执行不等于已验收。此前GPU测试均已结束；后续每批用卡必须先报告并获用户明确批准，研究变更交用户审核，训练未授权。
SetR 二轮/三轮保留独立资产名，用户已指定三轮作为首版工程起点，最终科研版本仍未定。
近期先跑通普通检索＋SetR＋S2G式循环＋回答，树/图和多模型比较延后。BGE/Qwen已下载、环境CPU依赖通过；Qwen的10个推理文件已与固定HF版本匹配，.gitattributes差异及ModelScope额外configuration.json已登记，不声称分发包完全一致。Llama被拒后复用同一Qwen承担提示词充分性判断、提取和回答，不加载原LoRA、不新增训练；不是官方微调判断器复现。真实smoke已具备执行条件，完整研究系统尚未验收。

## 运行与版本

每次正式运行独立保存 `config.toml`、`manifest.json`、`run.log`、
`traces.jsonl`、`predictions.jsonl`、`metrics.json` 和 `review.jsonl`。
manifest 记录代码 commit/未提交改动、数据校验值、模型与 tokenizer 版本、prompt、环境和采样参数。
本地路径、官方模型 ID、上游 commit 是三种不同信息，不能互相替代。

原始资料保留来源与版本；没有日期或版本的资料使用缺失值，不推断或虚构。
ConflictMedQA 的题目/标签与可检索知识库分开；按原始建议及其场景、正误变体分组审核划分。

所有 commit、push、HF 上传由用户手动审核。既有 SetR 仓库、checkpoint 和其他研究者目录保持原位。
