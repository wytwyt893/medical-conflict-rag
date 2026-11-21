# X2修复结果：历史输出CPU回放

**新模型调用0次。** “修复后接收”指用新接口重解析旧输出；不是新Prompt已生成成功，更不是医学Claim准确率。原X0/X1/X2/J2输出与旧成绩保持不变。

| 调用 | 可解析候选 | 格式通过 | 出处通过 | 字段支持通过 | 接收 |
|---|---|---|---|---|---|
| X0_claim | 2 | 0 | 0 | 0 | 0 |
| X1_claim | 2 | 0 | 0 | 0 | 0 |
| X2_window_1 | 3 | 3 | 1 | 1 | 1 |
| X2_window_2 | 1 | 1 | 1 | 0 | 0 |
| X2_window_3 | NA | 0 | 0 | 0 | 0 |
| X2_window_4 | 3 | 0 | 0 | 0 | 0 |

各列按顺序检查。格式不通过时，后面的0表示未进入检查，不表示已证明其全部内容不真实。JSON不合法时不猜测其中有几条Claim，也不自动修复。

6次Builder中有1次JSON不合法，候选数NA；其余5次共11条可解析候选：7条格式拒收，2条引用范围不一致，1条字段缺少原句支持，1条接收。这里的“字段缺支持”是程序逐字出处检查，不能当作全部医学幻觉数量。

| 关键检查 | 结果 |
|---|---|
| X2原先→CPU逐条接收 | 0→1条；仅Silver，human_verified=false |
| 来自哪些研究 | pubmed:15534239 |
| 引用token | 65 |
| 两篇相关结果是否都保留 | 没有。仅一篇，且接收Claim测量是SRT；不是题目所问患者自报结果的完整证据 |
| 跨研究合并/Outcome混淆 | 已接收项同篇来源检查通过；Outcome可比性、同亚组与医学原子性仍需人工确认，不计算准确率 |
| J2空集合 | no_valid_evidence，不生成请求 |
| J2当前来源 | pubmed:15534239；仅CPU准备，未请求模型 |
| 新Prompt | 4窗口输入已测长，最大2150 token；生成稳定性尚未GPU验证 |

## 被整窗口连带丢弃的原始候选

以下命题现在能独立通过程序检查，但不能据此认定它足以回答qid3。它写的是客观SRT量表，题目问患者自报记忆变化；是否有辅助价值、能否与另一研究比较，仍待人工。

Donepezil improved memory in multiple sclerosis patients as measured by the Selective Reminding Test (SRT).

| 字段 | 原始候选值 |
|---|---|
| population | multiple sclerosis |
| intervention | Donepezil |
| comparator | placebo |
| outcome | change in verbal learning and memory on the Selective Reminding Test (SRT) |
| dosage | None |
| disease_stage | None |
| follow_up | None |
| guideline_version | None |
| direction | higher |
| statistical_status | significant |
| outcome_measurement | Selective Reminding Test (SRT) |

> Donepezil improved memory in multiple sclerosis in a randomized clinical trial.



`pubmed:15534239:chunk:2031b9e31b7bc7650ec4707ad3c7643201a0d9b377145e8445f402bb615fbb40` [0, 81]

> The primary outcome was change in verbal learning and memory on the Selective Reminding Test (SRT). 

`pubmed:15534239:chunk:2031b9e31b7bc7650ec4707ad3c7643201a0d9b377145e8445f402bb615fbb40` [513, 613]

> Donepezil-treated patients showed significant improvement in memory performance on the SRT compared to placebo (p = 0.043). 

`pubmed:15534239:chunk:2031b9e31b7bc7650ec4707ad3c7643201a0d9b377145e8445f402bb615fbb40` [766, 890]

## 原诊断结果句是否留下（仅精确原句保留，不是Gold Recall）

| 原句编号 | 文献 | 原句 | 本轮接收Claim是否引用 |
|---|---|---|---|
| 9 | pubmed:15534239 | Donepezil-treated patients did not show significant improvements on other cognitive tests, but were more than twice as likely to report memory improvement than those in the placebo group (p = 0.006).  | False |
| 22 | pubmed:21519001 | No significant treatment effects were found between groups on either primary outcome of memory or any secondary cognitive outcomes.  | False |
| 25 | pubmed:21519001 | Donepezil did not improve memory as compared to placebo on either of the primary outcomes in this study.  | False |

## 已有推理成本，非本轮新增

| 原调用 | 输入token | 输出token | 生成秒 |
|---|---|---|---|
| X0_claim | 480 | 818 | 23.406 |
| X1_extractor | 3621 | 9 | 0.545 |
| X1_claim | 480 | 818 | 23.015 |
| X2_window_1 | 952 | 1903 | 53.389 |
| X2_window_2 | 797 | 734 | 20.633 |
| X2_window_3 | 945 | 1947 | 54.484 |
| X2_window_4 | 918 | 1263 | 35.345 |
| X2_select | 162 | 7 | 0.284 |
| J0_control | 1153 | 16 | 0.566 |
| J1 | 1178 | 523 | 14.675 |
| J2 | 687 | 647 | 18.052 |

旧完整11次合计输入11373、输出8685 token、生成244.39秒。修复只CPU回放；未重做选择器或Judge，未计算新QA成绩。

## 下一步

先在人工网页检查SRT与患者自报的测量区别、另一篇未留下的结果、同篇多段是否同研究。新Prompt已对齐Schema，但CPU回放无法证明生成稳定性提高；若后续需固定4窗口有限GPU对照，另按明确数据/卡/预算申请。暂不X3、训练或在线多轮。医学Claim准确率、关键证据Recall、Relation F1仍为NA。

## CPU回归检查

686项通过；包含真实旧输出逐条回放、原12句顺序、J2空集合/当前来源、重复/跨文献/未知ID、引文和字段依据、人工网页导出流程。没有把模拟后端测试当成模型成绩。
