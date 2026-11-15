# Medical Conflict RAG：Evidence Claim Builder / Conflict & Coverage Analysis 相关工作调研与阅读优先级

> **调研时间**：初稿2026-11-11；第0节按2026-11-12导师交流更新。老师先看第0节即可。  
> **用途**：课题组阶段汇报、论文阅读计划、后续 Codex Agent 文献追踪 / 模块设计参考  
> **范围**：原10篇候选与HealthContradict补充论文；11-12另检查NLI4CT医疗监督资源。  
> **定位**：先服务于医学冲突 RAG **Benchmark 性能优化与整体框架搭建**，C/D 并不必须各自构成原创算法；是否成为论文贡献，取决于后续受控实验和 Related Work 对比。  
> **核实边界**：第0节依据11-12论文与代码检查更新；后文保留11-11阅读笔记。未重现实验，论文成绩不代表本工程预期收益。

---

## 0. 最新核心结论：把医疗特点变成选择与停止的规则

**现有链路能检索和回答医学问题，但选择、提取、停止主要仍按通用相关性判断。下一步重点：先确认研究能否用于这个患者、是否比较同一种治疗和结局，再决定保留哪些不同结论、是否还缺证据。** 只增加医疗术语、换模型或做一次结构化提取，还不足以证明医疗算法贡献。

冻结成绩：TempoMed75.73%、HealthContradict70.37%、MedEvidence48.59%，均为本工程全库检索协议。[真实错题及分组依据](科研阶段汇报-2026-11-11.md)。以下是研究草案；第1—5节保留11-11候选文献细目，阅读顺序以本节更新为准。

### 0.1 三个最高优先问题

优先处理影响多、也方便单独做对照的问题。**题数表示需要继续检查的范围，不表示这些题已经查明同一种错因；三行不能相加。**

**“留下current来源片段”是什么意思？** `current`是数据集为这道题指定的较新来源文章，不是我们已确认的“正确答案原句”。这句话只表示：**给最终回答模型的证据里，有句子来自这篇文章，但最后仍答错。** 可能有两种情况：①留下的是背景，关键句或关键条件没有留下；②所需句子和条件已经留下，但模型没有正确用到答案里。120题还没有逐题分清这两种情况，不能都算推理错误。

看一个**只说明区别的例子**：题目问“老年患者适用什么方案”，最终留下新版文章的一句“本文研究了这种疾病”，这只算找到了这篇文章的内容；如果留下的是“对老年患者建议方案B”，模型仍选方案A，才更值得重点检查它有没有正确使用这条证据。真实题目还要检查其他必要条件，不能只靠文章ID判断证据齐不齐。

| 优先 | 已发现什么问题 | 为什么医学题尤其要注意 | 准备怎么改程序 | 如果以后训练，要学什么 |
|---|---|---|---|---|
| **1** | **没分清哪条建议适用于题目中的患者。** TempoMed的175道未答对题中，120道最终有新版来源摘录，但关键条件未必齐全。idx5留下了“生存较长推荐手术”，仍选一般支架建议；Med qid89解释与选项的比较方向相反 | 换成人群、病情、治疗对照或观察时间不同，结论就可能不同 | 逐项核对“题目问谁、比较什么、看什么结果”，再判断这条证据能不能用于本题；原文没说清的地方记为未知 | 学习同时读懂比较条件和原文句子。Evidence Inference可参考；人群、时间等缺少的标注仍要另补 |
| **2** | **选到了文章，却没留下关键句或另一项研究的结论。** 对应范围：TempoMed19/175、Med8/146、Health3/24。Med qid3选过两项研究，最后只剩正面研究 | 研究1发现改善，研究2没发现显著改善，只给回答模型看研究1，就可能改变答案 | 在相同长度限制下，优先留下能补齐重要信息的句子，少重复；先确认研究条件能比较，再检查不同结论有没有都留下 | 学习一起保留结论、适用条件和出处；不只奖励“摘得短”或“摘得像标准答案” |
| **3** | **没分清“资料还没找够”和“资料找到了，但结果确实不一致”。** Med的81道不确定/数据不足题只答对8道；qid3只剩一项研究时就判充分；Health topic40看到不同结果仍选yes | “没发现显著差异”“效果仍不确定”“根本缺少数据”不是一个意思 | Judge先检查答题还缺什么，再决定回答或继续找；确实存在研究分歧时，可以回答“目前不确定”，不用一直找同意的材料 | 后续单独训练医疗Judge；“两句话矛盾”的标签只能辅助学习，不能直接当作“资料不够”的标签 |

### 0.2 G1—G4分别准备做什么：先改判断规则做对照，再考虑训练

四组都是**准备验证的想法，还没有接入当前Baseline**。下面例子只说明程序要做什么。

| 方向 | 一句话理解 | 程序准备怎么做、改哪个环节 | 举个例子 |
|---|---|---|---|
| **G1：先看这条证据能不能用在本题** | 同一种疾病，不代表每条研究结论都适用于这个患者 | 把题目和证据中的人群、治疗、对照、观察结果及时间逐项比较，标出“符合／不符合／没说清”。先让选证据和回答时能用这些检查结果；缺的信息不猜 | 题目问“药A比药B更好吗”，找到的却是“用了药A后比治疗前改善”。它还没有直接回答A和B谁更好 |
| **G2：挑资料时把重要信息凑全，少选重复内容** | 不只挑最像问题的几段，还要避免漏掉关键条件和不同研究结果 | 在同20段候选、同长度限制下，检查每多选一段补了什么信息。先在句子提取/最终证据整理处试，再考虑SetR；条件可比较的不同结论尽量留下 | 已有研究1“发现改善”，还缺研究2“未发现显著改善”及各自适用条件，就优先补这些内容，而非再留3句重复研究1的话 |
| **G3：决定现在够不够答，下一轮具体找什么** | 把“还没找到资料”和“研究结果本来就不一致”分开 | Judge列清已知什么、还缺什么、哪些不同说法没解释清，再决定停下回答还是带具体要求继续检索 | 缺老年患者的结果，就明确去找这类人群的结果；如果资料已足够说明不同研究结论不一致，可以据此回答“不确定”，不用强求所有研究同意 |
| **G4：新旧资料该听哪份，先看题目和适用范围** | 不直接用“年份更新”代替判断 | 检查题目要求哪个时间/版本、新旧建议各适用于谁，以及新文献是否明确替代或补充旧说法。放在版本比较和证据取舍处；原文没说明关系就记未知 | 题目要求按2023年的指南回答，就不能直接拿2026年的建议覆盖；新版只修改某类患者的建议，也不能推成所有患者的旧建议都作废 |

记法：**G1看“用得上吗”，G2看“选全了吗”，G3看“够回答了吗、下一轮找什么”，G4看“哪个版本适用”。** G4专门处理G1中的时间和版本问题；它们有依赖，不能把相同检查重复算成两份收益。

G2最小实现可以先这样试：**每次补一条能填上最多重要信息、又放得下的证据，少放重复内容。** 这种选法本身已有很多人研究过；我们要验证的是，把医疗条件和研究分歧加入选择规则后，能否少丢关键信息、改善回答和停止判断。不会强行要求每题正反各留一篇，也不按支持某结论的句子数量投票。仍保留优先候选A“结构表示不变的证据集合选择”。

先拿相同资料、相同模型做对照，一次只测一个变化；具体规则和参数在独立开发数据上确定。G1不能把“没达到统计显著”直接解释成“治疗无效”；G3不能要求所有分歧消失才准回答；G4不能把发表年份当成指南生效时间，也不能把评分文件中的来源提示给模型。

### 0.3 候选文献中，哪些真的能看代码学习

2026-11-12检查了论文及以下实际文件；**公开代码存在不等于本工程已复现**。

| 建议顺序 | 和医学有什么关系？我们能照着学什么？ | 代码在哪里看 | 能借哪些部分，哪些还不能直接用 |
|---|---|---|---|
| **先读：Evidence Inference 2.0** | **做医学论文比较。** 先告诉模型“比哪两种治疗、看哪个结果”，再找原句、判断比较结果。可学：怎样把这些条件放进输入、怎样用人工标好的原句训练，以及去掉条件后会不会更容易错 | [`models/pipeline.py`](https://github.com/jayded/evidence-inference/blob/master/evidence_inference/models/pipeline.py)、[`bert_pipeline_ev2.0.json`](https://github.com/jayded/evidence-inference/blob/master/params/bert_pipeline_ev2.0.json)；已检查条件输入、训练时怎样选句子、文章怎样分训练/验证/测试 | 可借给G1和提取器训练。它主要处理一篇研究里的比较，没直接教模型“多篇研究合起来够不够回答”，也没有完整的人群/版本标注；还需适配旧代码 |
| **先读：BioConflict** | **专门看医学论文为什么结论不一样。** 有的确实互相矛盾，有的只是人群、剂量、时间或研究方法不同。可学：先查“差在哪”，再决定是不是同一条件下的矛盾 | [正式论文](https://aclanthology.org/2026.bionlp-1.44.pdf)已确认；尚未找到可确认的完整官方代码/数据入口 | 可参考它怎样分情况、怎样人工检查。暂时不能把论文里的250对材料当成已经下载好、能直接训练的数据 |
| **先读：BeliefRAG** | **通用RAG，主要借它决定下一步的办法。** 把“现在找到了什么”与“接下来继续查还是停下”分开记录。可学：停止条件怎么写、怎样在开发数据上选判断标准 | [`controllers/beliefrag.py`](https://github.com/HongjiPu/BeliefRAG/blob/main/beliefrag/harness/controllers/beliefrag.py)、[`controllers/gates.py`](https://github.com/HongjiPu/BeliefRAG/blob/main/beliefrag/harness/controllers/gates.py)；已查看行动选择和停止判断代码 | 可借给G3。医学研究有分歧不一定要扣分或继续查：有时答案本来就是“目前没有一致结论”，这点要另改 |
| 按需：When Evidence Conflicts | **在医学题上测试答错风险。** 用“模型有多确定”和文本向量等信息，训练一个逻辑回归分类器，判断是否可能很自信却答错，再辅助决定要不要弃答 | [`conflict_features.py`](https://github.com/YikunHan42/When_Evidence_Conflicts/blob/main/conflict_features.py)、[`conflict_detector.py`](https://github.com/YikunHan42/When_Evidence_Conflicts/blob/main/conflict_detector.py)已读 | 它预测的是答错风险，不是“哪种医疗冲突”。部分输入提前区分正确/错误文档，而我们的检索时不知道这些标签，不能原样照搬 |
| 按需：FRESCO | **不是医学，主要研究知识更新后怎么排序。** 既希望更新过的知识答对，也希望原本没变化的知识别答坏。可学：怎样同时看这两类题，挑选更合适的排序指令 | [`inst_optimization/main.py`](https://github.com/facebookresearch/fresco/blob/main/inst_optimization/main.py)已读，代码公开 | 可给G4参考。原实验用Wikipedia，还需要我们验证：放到医疗题里，能否正确区分版本和适用人群 |
| 后读：DeepEvidence | **组织生物医学资料。** 每轮记住找到了哪些结论、涉及哪些疾病/药物、来自哪篇文章，下一轮能接着用。可学：怎样保存跨轮资料和出处，避免找完后丢失 | 已找到[`legacy/.../deepevidence`](https://github.com/RyanWangZf/BioDSA/tree/main/legacy/biodsa/agents/deepevidence)旧版的状态定义、数据格式和README；[`MIGRATION.md`](https://github.com/RyanWangZf/BioDSA/blob/main/agents/deepevidence/MIGRATION.md)说明新旧版本尚未完全一致 | 可参考资料组织方式，但它不是拿来就能判医学冲突的Judge；暂不搬整套多Agent和外部API系统 |
| 补充训练数据：NLI4CT | **核对医学陈述与临床试验原文是否对得上。** 例如比较对象、结论和数字是否一致。可学：怎样用已有标注训练模型读懂这些关系 | [官方数据及评测代码](https://github.com/ai-systems/Task-2-SemEval-2024)可访问，已找到训练数据和评分入口 | 可辅助G1和医疗训练。“原文支持/反驳这句话”还不等于“现有全部证据够不够答题”，不能直接换成Judge标签；这是原10篇之外的补充 |

ECON代码公开，可作通用冲突对照；ConflictRAG、Conflict-Aware RAG的完整官方代码本次仍未确认，不作为第一批复现依赖。**目前清单里没有一个已经核实、可直接接入且同时解决临床条件、版本与多研究充分性的现成模块。**

### 0.4 怎样证明改的是算法，而不只是换模型

先固定检索器、SetR、Qwen权重与输入输出长度。各组看到相同的事实，并且**每条都写清“来自哪篇文章的哪一句”，保留原文位置，方便直接回去核对**。另设一组只把同样的信息整理成表格，不加新的判断规则，用来区分“摆得更清楚”和“判断办法变好了”各有什么帮助。

| 实验 | 变化 | 要回答什么 |
|---|---|---|
| E0 / E-view | 原链路 / 只把同样信息整理成固定字段 | 单独看“信息摆得更清楚”有没有帮助 |
| E1＝E-view＋G1 | 再加“证据适不适用于本题”的检查 | 检查规则是否比单纯列出字段更有用 |
| E1＋G2 / E1＋G3 / E1＋G4 | 都使用G1检查的条件，各自只加一种规则 | 分别看挑资料、停不停、选版本有没有额外帮助 |
| E1＋G2＋G3 | 一起用条件检查、挑资料和停止规则 | 再各去掉G2或G3，看两者是否缺一不可；相同的G1检查不重复算收益 |
| 上述组合＋G4 | 最后再加版本判断 | 看TempoMed是否更好，同时检查另外两套题有没有变差 |
| 算法开/关 × 医疗训练开/关 | 同一Qwen底座，比较“不改／只改算法／只做医疗训练／两者都做”四种 | 分清改规则和训练模型各起了什么作用；保留原Prompt版和官方通用S2G训练候选作参照 |

除答对多少题，还要人工检查少量样本：**有没有用错人群或治疗条件、不同研究的结论有没有都留下、比较方向是否反了、没说清的地方有没有乱猜、资料不够时有没有提前停止**，并记录多花了多少时间和调用。这些检查要按原问题/来源分组；已经看过的测试错题只帮助找问题，不能拿来训练或调参数后，再当作从没见过的题报告效果。

医疗训练的建议是：先学Evidence Inference/NLI4CT中的证据与条件关系，再为Judge建立人工复查的“足以回答/缺必要条件/需解释分歧”监督。**不能简单把删一句、NLI矛盾、SetR没选中直接标为不充分**。训练前检查与三套测试库的PMID/PMCID/NCT及同试验报告重合，独立划分开发数据。这里只提出方向，不启动训练。

### 0.5 当前任务队列

| 顺序 | 现在做什么 | 状态 |
|---|---|---|
| 1 | 合作方同5题单轮已通过；下一多轮单/双卡测速，再准备全量 | 11-12同5题5/5；用户改为按r2四轮对照。新多组脚本及399项CPU检查完成，具体批次待批准，获批后自动等空卡；不把5/5推断为全量成绩 |
| 2 | 优先阅读Evidence Inference的条件监督、BioConflict定义、BeliefRAG停止代码 | 本次已完成入口及关键细节检查；先研究G1—G3，G4在TempoMed单独验证 |
| 3 | 定义独立医疗开发样本和上述单项/组合对照 | 方案交用户审核后再实现；不同时替换Retriever、回答模型和全部研究机制 |

空卡脚本：[`scripts/watch_gpu.py`](../scripts/watch_gpu.py)，每30秒检查GPU0/1显存、利用率和计算进程，任一连续两次空闲后返回该卡；启动器另检查批准与资源才运行。获批5题当前日志：`artifacts/runs/03_benchmark/tempomed/partner_full_pipeline_smoke_20261112_02/run.log`；此前独立监测与只等GPU0的01均已接替停止。算法部分仍只调研，未实现或训练。

---

## 1. 排名依据（不是论文质量排行榜）

本报告给出的是**“针对目前 medical_conflict_rag 需要先读什么”**的顺序，而非对发表价值、引用量或作者贡献的绝对排序。综合四个维度：

- **时间**：越近越利于把握 2026 年已有方案；旧论文若是基础方法仍保留。
- **领域**：是否直接研究医学研究结论、PICO、冲突/时间适用性；通用 RAG 需要额外迁移。
- **创新点 / 技术独特性**：是否提供有辨识度的技术对象（新 Benchmark、状态表示、训练信号、版本图、对照方法），而不是普通 Prompt 组合。
- **对本项目的借鉴价值**：能否挂接 BGE/SetR/S2G/Qwen 的现有接口，是否有公开实现/数据供小实验。

表中的技术独特性属于**这份候选文献集合内的主观比较**，不等于证明其方法在全领域原创。优先级按当前“**先跑出可解释的 Benchmark 性能增益**”目标排列。

### 1.1 综合阅读优先级（10 篇）

| 优先 | 论文 / 年份 | 研究领域 | 最独特的技术抓手 | 与现有系统的关系 | 开源核实 | 阅读级别 |
|---:|---|---|---|---|---|---|
| **1** | **BioConflict** · 2026.07 | 生物医学跨论文矛盾 | **250 对专家标注论文对**；冲突检测＋上下文变量＋共识综合三任务 | C/D 标签体系；区分真正冲突与条件不同 | 论文确认；官方完整数据/代码待核实 | **P0 深读** |
| **2** | **FRESCO** · 2026.04 预印本 / 2026.10 Findings EMNLP | 时间更新与 Reranker | 历史版本构建的动态排序测试；**兼顾新旧知识的指令优化** | 直接映射 TempoMed 的版本敏感 **SetR 排序** | **作者官方 `facebookresearch/fresco` 已公开** | **P0 深读** |
| **3** | **BELIEFRAG / BeliefRAG** · 2026.09 | Adaptive RAG / 决策控制 | 持久 Evidence Belief State；**Observe → Update → Act**，显式预算 | 可借鉴 S2G 多轮控制、停止/再检索接口 | **作者仓库公开**；大规模实验后端需另审计 | **P0 深读** |
| **4** | **Conflict-Aware RAG** · WWW 2026.04 | RAG 冲突鲁棒性与训练 | **ConScore → SFT/DPO/重排** 的跨阶段冲突训练信号 | 可用于 SetR 重排或后续冲突监督 | 正式论文确认；官方完整代码未核实 | **P1 重点** |
| **5** | **DeepEvidence** · Nature MI 2026.07 | 生物医学深度研究 Agent | **BFS/DFS 多 Agent 协作 + 动态 Evidence Graph** | C 的长期证据组织、GraphRAG 扩展 | **作者代码、公开测试集存在**；完整运行成本可能高 | **P1 重点** |
| **6** | **ConflictRAG** · 2026.05 arXiv | 检索证据冲突检测与解决 | **Embedding+MLP 预筛 → 按需 LLM 精查**，再做来源可信度排序 | D 的最直接轻量检测器 Baseline | 论文确认；可运行官方仓库待核实 | **P1 重点** |
| **7** | **Evidence Inference 2.0** · BioNLP 2020.07 | 临床试验结论提取 | **ICO 条件化的比较方向预测 + 原文证据定位** | C 的数据/监督基础；MedEvidence 比较错误 | **官方标注数据和代码链接公开** | **P1 按需精读** |
| **8** | **LedgerRAG** · Electronics 2026.03 | 动态知识的检索治理 | **Claim–Evidence Ledger + gap/drift/conflict trigger** | 适合把 Claim / Coverage 接入 S2G 检索触发 | 论文指向 GitHub；仓库以 ZIP 资源为主，内容待解包审计 | **P2 选择读** |
| **9** | **ECON (ECon)** · EMNLP 2024.11 | 一般证据冲突检测与解决 | **Answer Conflict vs Factoid Conflict**；NLI/FC/LLM 对照 | D 的传统 NLI Baseline 与错误解释 | **作者代码公开**，LLM 需自行配置调用 | **P2 作为方法基线读** |
| **10** | **VersionRAG** · 2025.10 arXiv | 版本化文档检索 | **版本关系图 + Query 意图路由 + 变化跟踪** | 若 TempoMed 的版本检索成为主要瓶颈，可参考 | **研究原型公开**；需外部 API / Neo4j | **P2 版本专题选读** |

> **排序理由**：优先选择能直接解释医学错题或能挂到 SetR/S2G 的论文。DeepEvidence 的学术与架构独特性很强，但完整 Agent 技术栈和大量医学知识库 API 不一定适合当前 `≤8B + 2×A100` 的轻量实验，因此没有排在前三。Evidence Inference 2.0 虽早，但在**可直接做结构化训练**时，其实际实施优先级可以高于多篇 2026 年新工作。

---

## 2. 十篇文献逐篇速读卡：创新点、技术特征、可借鉴位置

### 1) BioConflict — 医学矛盾的条件解释与共识综合

- **发表**：BioNLP@ACL 2026（2026.07）；Ashwin Kirubakaran, Henry Gagnier。
- **领域**：不同医学论文之间的矛盾辨别；对普通句级 NLI 不足的回应。
- **核心贡献**：250 对专家标注的论文对（500 篇摘要，10 个医学主题）；三项任务分别是**冲突检测、上下文变量提取、共识综合**。
- **技术独特性**：不只学习 `contradiction/entailment`，而要求解释为什么不同论文结论不一致（如剂量、细胞/人群、研究设计等）。作者报告最佳冲突检测 F1 达 0.89，但结论综合仍不稳。
- **借鉴到 C/D**：定义 `same_condition / different_condition / direct_disagreement / undetermined` 等**查询条件约束的证据关系**；为 Claim Builder 设计需保留的变量。与 MedEvidence 的多研究综合最相关。
- **注意**：这是一项 Benchmark，不是已经证实能提高你的 End-to-End RAG ACC 的现成模块；训练/测试标注与代码还需进一步核实。
- **阅读时回答**：如何建立文档级冲突标签？上下文差异怎样构造？是否有可用于独立开发集的样本？
- **来源**：[ACL Anthology · BioNLP 2026 论文集（检索 BioConflict）](https://aclanthology.org/volumes/2026.bionlp-1/)。

### 2) FRESCO — 版本变化下的检索排序失效

- **发表**：首次 arXiv 2026.04；Findings of EMNLP 2026（2026.10）；Sohyun An 等。
- **领域**：动态事实、版本化信息下的 Reranker。
- **核心贡献**：基于历史 Wikipedia 修订与“要求新近事实”的 Query 构造 **Factual Recency and Evolving Semantic Conflict** 测试；发现模型倾向于保留语义丰富、但已经过时的旧文档；通过**指令优化 + 新旧知识任务 Pareto 平衡**降低这种偏差。
- **技术独特性**：把“语义相关”与“事实时效正确”明确拆开评测，且优化时避免牺牲非动态事实任务；论文报告 Evolving Knowledge 任务最高约 27% 的改善（特定实验设置）。
- **借鉴到 SetR**：给 SetR 的候选增加 `query_as_of_time`、`version_validity`、`replaced_by` 等显式信息；检验“高相关旧指南”是否占据被选集合。**不要直接把发表年份视为指南有效年份。**
- **注意**：原数据来自 Wikipedia，不是医学指南；需验证适用性。仓库有数据生成与指令优化代码，数据许可为 CC BY-NC 等，第三方内容另遵守来源条款。
- **阅读时回答**：如何构造时间敏感正负样本？版本冲突指标怎样定义？能否先做 SetR 不训练的 reranking 对照？
- **来源**：[论文](https://aclanthology.org/2026.findings-emnlp.54/)｜[官方 GitHub](https://github.com/facebookresearch/fresco)。

### 3) BELIEFRAG / BeliefRAG — Evidence State 驱动的多轮 Agent

- **发表**：arXiv 2026.09（作者主页标为 TACL 审稿中；尚不等于正式录用）。
- **领域**：Adaptive RAG、检索策略、成本控制。
- **核心贡献**：将局部检索反馈整合为**持久的证据状态**，涵盖 sufficiency、reliability、conflict、uncertainty、gap、cost；闭环执行 observe → state update → action。动作集合涵盖 retrieve / rewrite / verify / answer / stop / abstain。
- **技术独特性**：controller 和 executor 明确分离；同一预算与后端下可对不同策略做受控比较，记录 evidence set 的加入与删除。论文也指出部分状态维度有冗余，主要收益来自纠偏再检索和校准后的 answerability。
- **借鉴到 S2G**：当前 Judge 不仅给出 `sufficient/gap`，未来可扩充为“当前证据具体支持什么 + 是否可靠 + 是否存在冲突 + 是否值得进一步检索”的状态。但**先用其动作/状态设计评估框架**，不必立即改训练结构。
- **注意**：论文报告使用大模型/远程后端；仓库的 mock smoke 能本地运行，不代表其全部报告设置都可低成本复现。
- **阅读时回答**：哪些状态维度真的影响决策？如何比较检索收益与额外成本？哪些部分能直接复用现有 Trace？
- **来源**：[论文](https://arxiv.org/abs/2609.39139)｜[作者代码](https://github.com/HongjiPu/BeliefRAG)。

### 4) Conflict-Aware RAG — 冲突信号贯穿训练与重排

- **发表**：The Web Conference (WWW) 2026，2026.04；Haiyan Wu 等。
- **领域**：来源冲突下的稳健 RAG 训练。
- **核心贡献**：**ConScore** 利用模型在不同知识来源条件下的生成概率变化表征冲突感知；用于挑选 SFT 干扰数据、构建 DPO 偏好对，并在 Reranking 阶段结合信息增益优化。
- **技术独特性**：不是额外放一个二分类检测器，而是用**同一类冲突信号串联训练数据组织和重排**。
- **借鉴到 SetR/Reasoner**：可比较纯 BGE Rank、SetR Rank、ConScore-style 冲突敏感打分；若后续进行训练，可借鉴来源分歧的 hard negative / preference pair 构造。
- **注意**：ConScore 可能需要多次生成概率评估；在 4B 模型上成本与校准效果待测；截至本次查阅，尚未确认官方完整代码入口。
- **阅读时回答**：冲突信号如何计算？与语义相似度有何区别？SFT、DPO 和 reranking 的增益是否在消融中独立成立？
- **来源**：[WWW 2026 论文 DOI](https://doi.org/10.1145/3774904.3792289)。

### 5) DeepEvidence — 生物医学证据图与多 Agent 研究流程

- **发表**：Nature Machine Intelligence，2026.07；Zifeng Wang 等。
- **领域**：医疗/生物医学深度研究与知识图谱证据综合。
- **核心贡献**：协调**广度优先探索（BFRS）与深度优先探索（DFRS）**的多 Agent，从不同医学知识源探索问题，并持续建立可追溯的 **Evidence Graph**；设置了覆盖生物医药多个环节的评测任务。
- **技术独特性**：证据图不是单纯“文档聚类”，而是多 Agent 在调查过程中持续维护的实体、观察与关系记忆。
- **借鉴到 C**：当你计划 TreeRAG/GraphRAG 时，参考图中的证据 provenance、证据路径、跨轮累计和证据缺口视图；不一定要迁移其完整多 Agent 系统。
- **注意**：并非“专门训练医学矛盾分类器”的工作；项目站点示例依赖外部 LLM API 与多类医学知识源，完整复现成本需要另审计。
- **阅读时回答**：Evidence Graph 存哪些节点/边？什么时候更新？图表示如何改善验证、追踪和问答，而非仅可视化？
- **来源**：[正式论文](https://www.nature.com/articles/s42256-026-01266-0)｜[代码](https://github.com/RyanWangZf/BioDSA/tree/main/biodsa/agents/deepevidence)｜[测试数据](https://huggingface.co/datasets/zifeng-ai/DeepEvidence)。

### 6) ConflictRAG — 小模型预筛 + 必要时大模型确认

- **发表**：arXiv 2026.05；Chenyu Wang, Yingmin Liu, Yang Shu。
- **领域**：通用 RAG 中跨文档冲突识别与证据取舍。
- **核心贡献**：**Embedding-based MLP** 快速筛冲突，再对难例执行 LLM refinement；通过 Entropy-TOPSIS 评估来源可信度，提出 CARS 评价指标。论文报告 88.7% conflict F1、较强基线的答案正确性增益 5.3–6.1%（均限论文实验）。
- **技术独特性**：低成本初筛、难例升级复核与来源裁决三段结合，而非一开始让 LLM 比较所有证据对。
- **借鉴到 D**：是你“Query + 相似度/Rank + 小检测器”方案最直接的技术参照；可用作轻量模型 Baseline，或只借鉴按难度升级验证的设计。
- **注意**：Rank 和 Embedding 不能直接代表冲突；需要有标注的负样本区分 `同话题但条件不同` 与 `真正对立`。目前尚未确认作者完整可运行的公开代码。
- **阅读时回答**：检测器的实际输入有哪些？训练标注从哪里来？LLM 何时被触发？有没有单独测误报警率？
- **来源**：[arXiv](https://arxiv.org/abs/2605.17301)。

### 7) Evidence Inference 2.0 — 条件化的医学比较结论提取

- **发表**：BioNLP 2020.07；Jay DeYoung 等。
- **领域**：临床试验论文中干预/对照/结局的效果关系。
- **核心贡献**：围绕 **Intervention–Comparator–Outcome (ICO)** 问题，从论文中抽取支持证据并判断比较方向；扩展标注、发布训练/开发/测试划分和摘要版任务。
- **技术独特性**：对“关于什么人群、比较哪两种干预、讨论哪个结局”给出**问题条件化**监督，避免只凭情感或表面正负词判断。
- **借鉴到 C**：为 `Claim = {condition, intervention, comparator, outcome, result, evidence_span}` 的结构抽取提供独立训练数据；非常适合检查 MedEvidence 的方向错误。
- **注意**：数据主要是**单文献内的临床比较结论和证据定位**，不是现成的“文献 A 与 B 是否冲突”的跨文档标签。
- **阅读时回答**：ICO 条件如何编码？有无直接对应原文 span？能否构建不泄漏现有 Benchmark 测试的训练集？
- **来源**：[论文](https://aclanthology.org/2020.bionlp-1.13/)｜[数据与文件字段说明](https://evidence-inference.ebm-nlp.com/download/)。

### 8) LedgerRAG — Claim–Evidence Ledger 与多种检索触发器

- **发表**：Electronics，2026.03；Siwei Wang 等。
- **领域**：动态知识、来源权威性、版本变化和冲突治理。
- **核心贡献**：为拆分后的 Atomic Claims 维护 **Claim–Evidence Ledger**，记录证据立场、来源、时间和权威信号，使用 `gap / drift / conflict` 触发补检索与核查。
- **技术独特性**：将覆盖、时间有效性、冲突状态直接转化为具体检索动作，而不是只在回答前增加冲突说明。
- **借鉴到 C/D/S2G**：可直接参考其 `claim → evidence → stance → timestamp → gap` 状态组织方式，设计 C/D 的接口输出，再把结果交给 S2G。
- **注意**：非医学领域；论文所指 GitHub 仓库可访问，但目前根目录只有 **`Dyk-Bench.zip` 和 `ledgerRag.zip`**，尚未验证压缩包内部运行完整性。论文中的 GPT-4o Judge 评测也应与真正端到端增益区分。
- **阅读时回答**：哪些信号触发 counter-evidence retrieval？Ledger 可以如何防止 Extractor 丢失反方？
- **来源**：[论文](https://www.mdpi.com/2079-9292/15/7/1376)｜[论文指向的代码/数据包](https://github.com/0616235-hub/wsw_LedgerRAG)。

### 9) ECON — 证据冲突检测的传统强基线

- **发表**：EMNLP 2024.11；Cheng Jiayang 等。
- **领域**：通用知识/文本证据之间的冲突。
- **核心贡献**：构造不同类型的可验证冲突，比较 **NLI、Fact Consistency、LLM** 的冲突检测能力；区分答案层面的冲突与具体事实层面的冲突，分析模型处理冲突时如何偏好来源。
- **技术独特性**：将“答案会不同”和“部分事实细节矛盾”拆开，能避免把所有冲突压成一个二分类标签。
- **借鉴到 D**：搭建最便宜的检测 Baseline：语义相似度（候选对召回）→ NLI/LLM（关系判别），并保存证据对级别预测。
- **注意**：通用冲突方法并不能直接处理临床统计不显著、年龄/剂量/适用阶段等条件差异；作者代码需自行实现 `get_llm_response()` 接口。
- **阅读时回答**：哪些冲突 NLI 能抓到？哪些被漏掉？是否需要答案目标 Query 才能判断冲突？
- **来源**：[论文](https://aclanthology.org/2024.emnlp-main.447/)｜[官方代码](https://github.com/HKUST-KnowComp/EvidenceConflict)。

### 10) VersionRAG — 用图显式管理文档版本

- **发表**：arXiv 2025.10；Daniel Huwiler, Kurt Stockinger, Jonathan Fürst。
- **领域**：技术文档版本感知检索。
- **核心贡献**：建立文档/版本/变更关系图，按 Query 意图在版本图和向量检索之间选择路径；发布小规模 VersionQA 测试。论文报告其 VersionQA 上的准确率为 90%，但该设置不等价于医疗问答。
- **技术独特性**：把版本关系做成索引结构和 Query 路由条件，而不是让生成模型从拼接文本里猜哪个版本有效。
- **借鉴到 TempoMed**：如果确认“指南历史版本”的选择是主要错误，优先考虑为既有 BioC 语料显式记录文档版本关系；不必立刻建设复杂全图。
- **注意**：作者 README 明确说是研究原型；原场景是软件技术文档，且需要 Neo4j、外部 LLM API；临床指南**发布时间**与**生效/适用时间**不可混同。
- **阅读时回答**：Query 怎么决定需要某个版本？时间约束进入检索前还是排序后？
- **来源**：[论文](https://arxiv.org/abs/2510.08109)｜[原型代码](https://github.com/danielhuwiler/versionrag)。

---

## 3. 三类医学冲突与当前文献的对应关系

| 研究对象 | 最应读的论文 | 关键检查字段 | 对 SetR / S2G 的可能作用 |
|---|---|---|---|
| **A 版本变化**（旧指南 vs 新指南） | **FRESCO**、VersionRAG、LedgerRAG | 实际适用版本、有效日期、废止/替换关系、Query 时间约束 | 不要将旧版高相关文档当作当前推荐；必要时触发版本核查 |
| **B 条件差异**（不同患者、剂量、比较对象） | **BioConflict**、Evidence Inference 2.0、DeepEvidence | 患者/人群、Intervention、Comparator、Outcome、剂量、随访、研究类型 | 先判断可比性，避免“假冲突”、错误替代对照或偷换人群 |
| **C 直接结论分歧**（支持 vs 否定 / 效果不确定） | **ECON**、ConflictRAG、Conflict-Aware RAG、BioConflict | 证据立场、结论强度、统计量、来源质量、原文 ID | 保留关键反方、识别证据不确定、避免以多数表决代替分析 |
| **跨类别多轮控制** | **BELIEFRAG**、LedgerRAG | 当前支持、反驳、未覆盖、置信度、Gap、额外检索成本 | S2G 根据冲突原因继续查证、停止或弃答 |

**严格区分**：`对某种人群有效` 与 `另一人群无效` 通常不能直接定义为逻辑矛盾；`有显著改善` 与 `未达到统计显著` 也不必然是相反效应。建议把 `条件不可比`、`证据结果分歧`、`真正直接矛盾` 分开标注。

---

## 4. 对当前 Pipeline 最实际的借鉴路径（不预设创新）

### 4.1 推荐的最小接口：Evidence State

先**不替换** Retriever、SetR、Extractor、Reasoner，只把已选证据组织成以下输出，用于下游对照实验：

```json
{
  "question_id": "example_id",
  "claims": [
    {
      "claim_id": "C1",
      "source_evidence_ids": ["E10"],
      "document_id": "PMID_or_document_id",
      "population": "adult patients",
      "intervention": "A",
      "comparator": "B",
      "outcome": "specified outcome",
      "result_direction": "higher|lower|no_difference|uncertain|unknown",
      "conditions": ["dose", "follow_up", "study_design"],
      "version": null,
      "valid_as_of": null,
      "confidence": null
    }
  ],
  "relations": [
    {
      "claim_a": "C1",
      "claim_b": "C2",
      "relation": "agreement|direct_disagreement|temporal_update|condition_mismatch|unknown",
      "rationale_evidence_ids": ["E10", "E21"]
    }
  ],
  "coverage": {
    "missing_information": ["requested comparator evidence"],
    "question_answerable_from_current_evidence": false
  }
}
```

这仅是**待测试的数据协议示例**，不是现成 Gold 标签或已验证的推理结果。注意：

- 所有 Claim 必须追溯到 **Evidence ID + 原始段落/句子**；不能让总结器伪造未出现的医学事实。
- `unknown` 与 `null` 必须允许；缺失生效日期时不得用文章发表日期代替。
- **Rank** 只用于候选排序/选对优先级，不能充当医学可信度与事实正确性的监督标签。
- Claim Builder 如果先把反方证据漏掉，后续 Conflict Detector 不可能从空缺输入中恢复事实；必要时对比**SetR 前候选阶段**与**Extractor 后最终证据阶段**的运行差异。

### 4.2 推荐的实验递进

| 阶段 | 固定什么 | 只新增什么 | 先看什么结果 |
|---|---|---|---|
| **E0** | 冻结三套 Baseline | 不新增 | 确认原始 Trace/指标可复用 |
| **E1** | 相同最终 Evidence 和 Qwen Reasoner | Claim 结构化视图（PICO+结论+原文引用） | MedEvidence 比较方向、uncertain/insufficient 类别；格式/费用 |
| **E2** | E1 的最终 Evidence | 基础 Conflict/Coverage 判断（规则、NLI 或现成小模型） | 证据对冲突分类、条件假冲突率、误停止率 |
| **E3** | 相同 Retriever Top-20 | 在 SetR/Extractor 之前保护潜在正反证据的选择策略 | 正反证据保留率与最终答案收益 |
| **E4** | 当前最优的检索/选择/回答配置 | Conflict-aware Evidence State → S2G 专用 Judge | 轮数、停止判断、Acc、Token/题 |

**实验顺序服从跑榜目标**：若合作方 Retriever 或 S2G-LoRA 已明显带来收益，先完成它们的单因素对照及组合；C/D 以修复剩余错题为目的，可以采用现有方法，无须先证明独立原创性。

### 4.3 严防评测口径混淆

- 当前 TempoMed / HealthContradict / MedEvidence 已被使用作正式 Baseline **测试集**；后续不能持续依据测试标签调整 Prompt/权重后仍称其为未见过的测试结果。
- 医疗冲突检测器、Judge 训练与阈值校准应使用**独立训练/验证数据**；若涉及同文献跨集合出现，需要按文章/来源分组去重，避免源文泄漏。
- 最终 Benchmark ACC 必须与**同语料、同 Query、相同检索预算、相同评分口径**的对应对照比较；改检索器与改 Judge 要有独立实验臂。
- 文献论文中的 benchmark 提升只在其自身数据、模型和评估下成立；不能直接折算为本工程预期提升。

---

## 5. 阅读安排与汇报提纲

### 第一轮（优先读，围绕当前 Pipeline）

1. **BioConflict**：医学“真冲突 vs 条件不同”的定义，给 C/D 建立标签与错误分类。
2. **FRESCO**：检索 Rank 高不等于版本正确，给 TempoMed 的 SetR 设计版本敏感检查。
3. **BELIEFRAG**：Evidence State 如何控制迭代、停止与检索成本，给 S2G 提供新输入/动作参照。
4. **Conflict-Aware RAG**：冲突信号怎样真正影响 SFT/DPO/重排，而不止在 Prompt 里提冲突。

### 第二轮（按 Benchmark 错题选读）

- **MedEvidence 比较/不确定性错误** → Evidence Inference 2.0、DeepEvidence、BioConflict。
- **HealthContradict 正反证据遗漏/错误回答** → ECON、ConflictRAG、BioConflict。
- **TempoMed 版本/旧推荐偏向** → FRESCO、VersionRAG、LedgerRAG。
- **多轮提前停止、错误 Gap** → BELIEFRAG、LedgerRAG，再和已有 S2G 监督任务交叉核对。

### 每篇论文统一记录四类问题（供 Codex 精读）

| 维度 | 固定问题 |
|---|---|
| 任务 | 它到底判的是**文档是否冲突**、**条件是否一致**、**下一轮动作**还是**最终回答**？ |
| 技术 | 具体表示/损失函数/训练标签/打分公式是什么？能否比通用 Prompt 多提供实质信息？ |
| 可行性 | 数据、代码、权重、API、许可、GPU 需求是否真实可取得？ |
| 本项目借鉴 | 能否只改一个接口做 A/B？预期能改善哪类已发现错题？如何证明不是多 Token 带来的收益？ |

建议单独建 `docs/literature/conflict_evidence_related_work.md` 作为主汇报，在表格后持续追加 Codex 的详细精读和复现审计；这里的文档**不需要**立即触发模型下载、训练或 GPU 实验。

---

## 附录 A：直接相关的补充阅读（不纳入上述 10 篇核心排名）

**When Evidence Conflicts: Uncertainty and Order Effects in Retrieval-Augmented Biomedical Question Answering**，2026；Yikun Han、Mengfei Lan、Halil Kilicoglu。

- **为什么补充**：直接使用 HealthContradict，比较正确/错误证据单独出现以及顺序互换时，模型准确率、校准和选择性弃答的变化。
- **技术抓手**：结合回答置信度、文档 Embedding 等训练检测器，预测高置信错误风险；不等同于给每对医学主张标注细粒度冲突类型。
- **项目价值**：如果你想快速检验“冲突状态能否辅助 Reasoner / 是否应该弃答”，它比很多通用冲突论文更贴近现有 Benchmark。
- **来源**：[arXiv](https://arxiv.org/abs/2605.14115)｜[作者代码](https://github.com/YikunHan42/When_Evidence_Conflicts)。

---

## 附录 B：论文与资源链接索引

| 编号 | 论文 | 核心链接 | 开源情况一句话 |
|---|---|---|---|
| [1] | BioConflict | https://aclanthology.org/volumes/2026.bionlp-1/ | 官方论文确认；完整数据代码待独立核实 |
| [2] | FRESCO | https://aclanthology.org/2026.findings-emnlp.54/ | https://github.com/facebookresearch/fresco |
| [3] | BELIEFRAG / BeliefRAG | https://arxiv.org/abs/2609.39139 | https://github.com/HongjiPu/BeliefRAG |
| [4] | Conflict-Aware RAG | https://doi.org/10.1145/3774904.3792289 | 官方代码待核实 |
| [5] | DeepEvidence | https://www.nature.com/articles/s42256-026-01266-0 | https://github.com/RyanWangZf/BioDSA/tree/main/biodsa/agents/deepevidence |
| [6] | ConflictRAG | https://arxiv.org/abs/2605.17301 | 官方完整代码待核实 |
| [7] | Evidence Inference 2.0 | https://aclanthology.org/2020.bionlp-1.13/ | https://evidence-inference.ebm-nlp.com/download/ |
| [8] | LedgerRAG | https://www.mdpi.com/2079-9292/15/7/1376 | https://github.com/0616235-hub/wsw_LedgerRAG（ZIP） |
| [9] | ECON | https://aclanthology.org/2024.emnlp-main.447/ | https://github.com/HKUST-KnowComp/EvidenceConflict |
| [10] | VersionRAG | https://arxiv.org/abs/2510.08109 | https://github.com/danielhuwiler/versionrag |
| [补充] | When Evidence Conflicts | https://arxiv.org/abs/2605.14115 | https://github.com/YikunHan42/When_Evidence_Conflicts |

**给导师汇报时可以使用的一句话总结**：当前文献已经分别研究了医学证据的条件化表达、版本敏感重排、显式冲突判断和基于 Evidence State 的自适应检索，但各自解决的问题、评测协议和技术复杂度不同。我们先以已冻结的医学冲突 RAG Baseline 为底座，按 Benchmark 错题引入可复用模块，优先验证专用 S2G-Judge、替代 Retriever、结构化 Evidence State 和冲突/覆盖检查的性能增益；创新贡献将在受控消融和与相关工作的准确对比后进一步凝练。
