# Judge Evidence-grounded Decision Pilot

本轮统一区分：**工程已检查（Confirmed Engineering Fact）**、**模型候选（Model-generated Silver）**、**人工确认（Human-reviewed Evidence）**、**待验证想法（Unverified Hypothesis）**。

目标是在一次Judge生成中留下简短、可引用的判断依据。它是可检查的输出，不是模型内部思维过程，也不保证理由真实正确。

| 组 | 输入／Prompt | 当前状态 |
|---|---|---|
| J0_history | 原G2输入＋原Prompt；真实输出sufficient=true、gap=[] | 原始消息、输出、调用成本与行Hash已保留 |
| J0_control | 为公平对照加入稳定Claim ID与原题要求，仍用原Judge Prompt | silver_ready；不冒充原历史调用 |
| J1 | 与J0_control完全相同输入，改为结构化依据Prompt | silver_ready |
| J2 | 固定J1 Prompt，改读X2结构化Claim及原文 | 输出格式通过，空证据对照不适用；证据内容和表示也变了，不能称纯模型能力提升 |

输出字段：sufficient、decision_basis、supporting_claim_ids、unresolved_requirement_ids、unresolved_relation_ids、gap_items。当前题目要求只由原题逐字取值，不读答案；关系未确认时不补造关系ID。

## 可以自动检查什么

| 检查 | 处理 |
|---|---|
| 引用了不存在／未来Claim | 标unsupported_decision_basis，原始输出保留 |
| 充分但没有当前证据引用 | 标引用依据异常 |
| sufficient=true | 仍保留未解决要求，不自动全改成supported |
| Gap与Schema | 复用原Verdict解析；原Pipeline接口不变，新接口独立 |
| 依据真的支持医学条件吗 | 需要人工复核；引用ID合法时unsupported_decision_basis保持null，而不是直接判false |

语义不支持但ID合法的情况，须由审核者结合人群、比较对象、测量结局和原句判断。不能仅凭关键词重合替代医学一致性。

## 当前结论

Judge接口、引用拒绝测试和公平对照输入已准备；实际GPU状态为completed_with_review_pending。没有人工标签时，医学依据正确率仍NA，也没有最终QA成绩。Health117素材在工作台可审核，本批11次qid3调用不包含其额外GPU测试。

## 实际新决策（人工语义复核pending）

| 阶段 | 状态 | 充分 | 说明 | 引用Claims | 仍缺要求 |
|---|---|---|---|---|---|
| J0_control | silver_ready | True | 原Schema无basis字段 |  |  |
| J1 | silver_ready | False | The context provides evidence that donepezil-treated patients were more than twice as likely to report memory improvement than those in the placebo group (p = 0.006), but it does n | claim:6599cd0ab44b9fb01524b243 | req:c7fd9baed65d3675,req:5b44bf7587c1744b,req:43262597f15323cd,req:f2a2aa82f9a30b5b |
| J2 | silver_ready | False | The context provides a single document titled 'Donepezil improved memory in multiple sclerosis in a randomized clinical trial,' but it does not contain explicit information about p |  | req:c7fd9baed65d3675,req:5b44bf7587c1744b,req:43262597f15323cd,req:f2a2aa82f9a30b5b |

## 如何解释这次变化

| 对照 | 能说明什么／不能说明什么 |
|---|---|
| J0_control→J1 | 同一输入由充分变成不充分，说明Prompt影响了停止判断；尚不能说变得更正确 |
| J1依据与Gap | 引用的Claim ID合法。但Gap称缺少变化幅度，而原句有more than twice as likely；是否索要了多余信息，须结合题目要求人工确认 |
| J2 | CONTEXT为空，只继承原Judge的一篇来源元数据；该结果不能代表X2新证据的效果，不能作为有效证据对照 |
| 下一次接口准备 | 来源元数据应按当前实际Claim重建；无Claim时明确标记空证据／跳过证据效果对照，不能沿用旧来源冒充新证据 |
| 当前界限 | 没有新QA答案、医学依据正确率或Gold Recall；原始决策与本批输出不改 |

表中依据只展示前180字符；完整依据、Gap、输入与输出保留在gpu_smoke_01/model_calls.jsonl和results.jsonl。
