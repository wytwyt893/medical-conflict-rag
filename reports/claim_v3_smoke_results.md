# qid3 Claim V3：完整输入与Evidence-first

**两次真实生成已完成：输入覆盖修好，但最终仍接收0条。** 第一篇JSON不合法；第二篇引用不一致，并把医生评价结果写成患者评价。GPU已释放、批准关闭；没有重试、Judge、Conflict Analyzer、检索/API或训练。

## 1. 共享格式与完整输入

| 检查 | 实际结果 |
|---|---|
| 唯一格式 | 原`13_preselection_x2_repair/claim_output.schema.json`，Schema与Validator均未修改 |
| 格式说明／字段模板 | 从共享Schema读取必填字段、类型、枚举及null/unknown表示；不维护第二份字段定义 |
| Few-shot | 虚构偏头痛研究Zeta-A vs placebo，与qid3无关。示例Schema、真实虚构文本内Quote/偏移、字段依据均通过共享程序检查；不把虚构示例当真实医学证据 |
| Evidence-first表示 | 两个逻辑步骤在一次生成内组织；最终仅输出共享claims结构，没有新增Step A/分析字段 |
| 约束解码 | 未启用，仍是生成后严格Validator |
| 原Schema上限 | 每篇最多3条，两篇最多6条；这不是完整性保证，也没有偷偷扩大上限 |

| 原G2当轮文献 | 原句数 | 实际模型输入句数 | 原Chunk字符数 | 逐字覆盖 | 输入token |
|---|---:|---:|---:|---|---:|
| pubmed:15534239 | 13 | 13 | 1820 | 是 | 5586 |
| pubmed:21519001 | 13 | 13 | 1683 | 是 | 5487 |
| 合计 | **26** | **26** | **3503** | **完整** | **11073** |

“完整”仅指历史SetR已选中的两个Chunk，不声称读取了两篇出版论文的全部正文。26句Span ID、Document ID、Chunk ID、Quote和块内字符区间沿用旧素材，按文献分开输入，没有新窗口预选。

实际模型调用的messages与CPU准备文件逐字一致。没有Gold Answer、Explanation、Pool B、未来轮次、人工标签或预期正确Claim进入Prompt。完整Prompt与Span记录已打印到`preflight.log`；历史诊断句只在生成后检查。

## 2. 配置与验收结果

| 项目 | 实际配置 |
|---|---|
| 模型 | 原Qwen3-4B-Instruct-2507，无LoRA |
| GPU／解码 | GPU0 A100 80GB，batch1／BF16／SDPA／greedy |
| 输入／总上下文／输出 | 16384／20480／4096；每篇1次，共2次，没有追加 |
| 时间（Asia/Shanghai） | 22:08:42／22:09:12两次严格空卡确认；22:09:18开始生成，22:10:52全部结束 |
| Run | `artifacts/runs/02_research/15_claim_v3_smoke/qid3_20261119_01` |

| 文献 | JSON合法 | 可可靠计数的候选 | Schema通过 | 来源及field anchors通过 | 字段支持通过 | 最终接收 |
|---|---|---:|---:|---:|---:|---:|
| 15534239 | 否 | **NA** | 未进入检查 | 未进入检查 | 未进入检查 | 0 |
| 21519001 | 是 | 1 | 1 | 0 | 未继续检查 | 0 |
| 合计 | 1/2次调用合法 | **1＋未知部分** | 1 | 0 | 0条通过 | **0** |

坏JSON不自动修复，也不从看似有几段文字猜测候选数量。第二篇的单条候选Source ID本身存在，但它的多个field anchors不在自身source_span_ids中。因此“ID有效”不等于“引用关系有效”，更不等于医学正确。

每条独立验收仍由共享接收器执行；首篇无法得到合法数组，不存在可可靠逐条接收的候选。后续字段未检查时，程序的false表示“未通过”，不能解读为已逐项证实医学错误；明确的NA说明保存在`cpu_diagnostics.json`。

## 3. 两个具体失败例子

| 失败 | 原始表现 | 属于什么问题 |
|---|---|---|
| 第一篇JSON结构坏 | 在字符3460处解析报错：`Expecting property name enclosed in double quotes`。输出2021 token后自然停止，未到4096上限 | 自由生成的JSON语法/嵌套问题；不是输入覆盖、输出截断或OOM。不能靠CPU猜括号修成“有效Claim” |
| 第二篇引用清单不完整 | 仅列结果句23为source_span_ids，却从句16/17/18/19引用药物、人群、随访和测量定义，共8处清单外锚点 | 没有遵守“先完整列来源再填字段”。所有这些句子都已提供，输入和原始位置没有缺失，失败在模型组织引用 |

第一篇原始文字已尝试描述患者自报及医生评价结果，但同时有改写Quote的问题。例如生成引文写成：

> Donepezil-treated patients were more than twice as likely to report memory improvement …

原句实际先说其他认知测试未显著改善，再以`but were more than twice…`接下半句。生成把句首和后半句重新拼接，整段已不是原文连续子串。它可以作为待审的命题改写，但不能冒充原文Quote。整份JSON未过，不能把可读段落数算成有效Claim数。

### 第二篇出现了明确的测量者混淆

| 对照 | 内容 |
|---|---|
| 原文第23句 | A trend was noted for the **clinician's** impression of memory change in favor of donepezil (37.7%) vs placebo (23.7%) (p = 0.097). |
| 生成命题 | A trend was noted for the **participant's** impression of memory change in favor of donepezil (37.7%) vs placebo (23.7%) (p = 0.097). |
| 生成Outcome | participant's impression of memory change |
| 含义 | 把“医生觉得患者记忆有所变化”的比例，套到了“患者自己觉得记忆变化”的指标上 |

这项问题不能仅靠修好JSON或补全引用清单解决。原文把测量者写得很清楚，模型仍把题目所问的患者指标和另一条医生结果接在一起；是否受原问题引导而偏向患者指标，是待验证解释，不作因果结论。

第二篇还写了未按原文逐字引用的人群/条件及自行命名的study/comparison字段。这些属于生成后的离线文字观察；正式Validator在来源阶段已拒收，没有把它们额外计成通过或独立医学错误率。未自动补ID、改字段或清空不合格字段。

## 4. 三类Outcome和历史诊断句

| Outcome | 原始生成的观察 | 最终接收／可进入下游 |
|---|---|---:|
| 患者自报 | 第一篇出现对应结果描述，但JSON坏、Quote被改写；第二篇把医生趋势误标成患者结果 | 0 |
| 医生评价 | 第一篇原始文字有相关描述；第二篇虽引用医生结果句，却在命题中更换成participant | 0 |
| SRT客观记忆测试 | 没有形成可接收的独立SRT结果；两次输出未完整保留三类测量结果 | 0 |

| 历史诊断句 | 本次是否提供 | 生成后观察 | 有效接收 |
|---|---|---|---:|
| 9：患者自报改善 | 是 | 原始输出提到该Span ID和结果，但Quote不是原句连续子串，且整份JSON坏 | 0 |
| 22：主要/次要结局未发现显著效应 | 是 | 输出未引用该Span ID或逐字保留该结果句 | 0 |
| 25：主要记忆结局的否定总结 | 是 | 输出未引用该Span ID或逐字保留该总结 | 0 |

这里区分了“原始文字提及”和“有效结构化保留”；Span ID出现本身不是医学结果正确。医学独立Outcome数、医学Recall与Conflict F1继续为NA。没有人工Gold，不认定同篇多句一定同研究，也没有形成两篇可用于Conflict Analyzer的合格Claim对。

## 5. 与V2对照和运行成本

| 指标 | A：V2四窗口历史结果 | B：V3完整两篇 | C：同26句公平方法对照 |
|---|---:|---:|---|
| 输入覆盖 | 13/26句 | **26/26句** | 未运行 |
| 模型调用 | 4 | 2 | 未运行 |
| 候选数 | 7 | 1＋NA | NA |
| Schema通过 | 7 | 1，另1份JSON坏 | NA |
| 来源通过 | 5 | 0 | NA |
| 最终接收／文献数 | 0／0 | **0／0** | NA |
| 输入token | 9125 | **11073（+1948，+21.35%）** | NA |
| 输出token | 5718 | 3147 | NA |
| 生成耗时 | 154.69秒 | 85.53秒 | NA |
| 含检查/空卡间隔/加载的总耗时 | 207.39秒 | 137.97秒（约2分18秒） | NA |
| PyTorch峰值allocated | 8.23GiB | 8.74GiB（约+0.51GiB） | NA |
| PyTorch峰值reserved | 8.35GiB | 9.11GiB | NA |

新Prompt的完整文献、字段说明和虚构示例增加了输入token及显存；调用数减少、输出更短，所以总生成时间反而降低。**更快不等于效果改善**，本轮仍未产出可用Claim。两次均自然停止，没有超4096输出上限、输入截断或OOM。

V3同时改了输入覆盖和Prompt协议，不能把变化单独归为Claim-first算法收益。没有运行相同26句、相同调用组织和预算下的原Extractor控制组；历史X0不作为这一公平方法对照。原V2、G2及其成绩不改。

## 6. 验收结论与下一步

| 问题 | 结论 |
|---|---|
| V3是否读取全部26句？ | **是。** 实际messages与CPU准备逐字一致，两篇各13句连续重建完整已选Chunk |
| Schema与引用是否稳定通过？ | **否。** 示例通过不代表模型会稳定遵守；1次JSON坏，1条Schema通过但锚点清单不一致 |
| 是否保留两篇相关结果？ | 原始文字出现相关内容，但有效接收0；不能称已保留两篇的合格证据 |
| 是否按不同Outcome拆分？ | 不满足；出现了医生结果套到患者指标上的实际错误，SRT结果也未形成合格集合 |
| 主要失败在哪里？ | 输入遗漏和原始Span定位已排除；剩下有输出语法、引用协议执行失败，以及真实Outcome串线。严格Validator挡住了不可靠项，不应通过放宽规则提高数字 |
| 相比V2成本？ | 输入+21.35%、allocated约+0.51GiB；调用/输出减少，因此总耗时更短；不能当作质量收益 |

下一步应先用CPU把“选哪条结果句、这句是谁评价的、再补哪些条件句”设计成可检查步骤，而不只在一个长Prompt里口头要求Evidence-first。是否拆成独立模型步骤或修改接口，需要先给最小方案并确认；本批不自动再调用。

## 7. 文件与检查

本轮目录：`artifacts/runs/02_research/15_claim_v3_smoke/qid3_20261119_01/`。

| 文件 | 内容 |
|---|---|
| `preflight.log`／`prepared_inputs.jsonl` | 全部Span及完整实际Prompt／2行请求 |
| `preflight.json` | 覆盖、Schema Hash、格式模板和虚构示例验收 |
| `model_calls.jsonl` | 2次完整原始输出、输入、Token、耗时、显存与finish_reason |
| `claim_validation.jsonl` | 逐文献验收，坏JSON的准确报错位置保留 |
| `per_claim_checks.jsonl` | 1条可解析候选的逐条记录；不为坏JSON伪造候选 |
| `accepted_claims.jsonl` | 空文件，明确0条，没有用历史Claim回填 |
| `cpu_diagnostics.json` | 生成后原文/输出的测量者对照、引用与字段NA说明、诊断句观察 |
| `acceptance.json` | 本轮实际数值与V2参考、医学指标NA |
| `execution_approval.json`／`gpu_approval.json` | 用户批准范围的副本／本批已关闭的开关 |
| `source_snapshot.tar.gz`／`run_manifest.json` | 运行时源码、输入与配置指纹 |

全仓712项CPU检查通过；真实两次调用的输入、共享Validator重放与运行记录一致；183项历史文件指纹、运行前后8个模型文件检查通过。GPU0/1结束后均0MiB、0%，无计算进程。未训练、未上传、未提交/推送，人工记录仍不变。
