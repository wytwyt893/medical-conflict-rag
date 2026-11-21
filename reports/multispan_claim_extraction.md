# qid3 Multi-span Claim Extraction Pilot

本轮统一区分：**工程已检查（Confirmed Engineering Fact）**、**模型候选（Model-generated Silver）**、**人工确认（Human-reviewed Evidence）**、**待验证想法（Unverified Hypothesis）**。

问题：Is the rate of patient self-reported impression of memory change higher, lower, or the same when comparing cholinase inhibitors to placebo in patients with MS?

| 固定项 | 值 |
|---|---|
| 历史范围 | G2第1轮，2篇／2个真实已选Chunk，26句 |
| 新引用预算 | 各方案最多1024 token；精确按原文并集计数，整句/Span超预算报错，不截断 |
| 数据隔离 | 不加Pool B、发布方来源提示、Gold或Explanation |
| 权重 | 原Qwen3-4B-Instruct-2507，无LoRA、无训练 |
| 当前执行状态 | completed_with_review_pending；新增模型调用11 |

| 组 | 实现 | 当前结果 |
|---|---|---|
| X0 | 原Extractor真实输出复用；只对这些原句做新Claim结构化 | 历史只保留1句/43 token；新Builder：invalid |
| X1 | 允许结果句＋必要相邻上下文，仍返回原句ID，再做Claim | invalid |
| X2 | 仅从原选中块取4个有界窗口；多Span原子Claim＋独立选择 | 窗口初始797—952 token；空集合：0条可用Claim，未完成提取验证 |
| X3 | 在可靠Claim基础上，保留临床可比的互补结果 | 未启用，先等人工语义复核与X2结果，不自动执行 |

X2窗口是原题词面匹配锚点±1句并补块首句；不同位置始终保留独立Span，不能拼造连续正文。它仍可能漏候选，不是新的Gold搜索器。

## 已知历史遗漏（离线诊断，不作新效果）

> Donepezil-treated patients did not show significant improvements on other cognitive tests, but were more than twice as likely to report memory improvement than those in the placebo group (p = 0.006).

上句来自pubmed:15534239，是原Extractor留下的句子。pubmed:21519001的“No significant treatment effects…”与“Donepezil did not improve memory…”也在已选Chunk内，但未被留下。人工还需确认它们与题目self-reported结局的对应，不能直接按正负词判矛盾。

## 多Span结构

| 字段 | 作用／检查边界 |
|---|---|
| atomic_proposition | 候选原子命题；一原句可拆多条，原子性仍需人工确认 |
| source_spans[] | 保留多段Quote与Chunk内部偏移；不允许跨文献把不同研究并成一个Claim |
| field_provenance | 每个PICO/时间/测量字段单独指向原句，程序逐字验证；不等于临床含义正确 |
| document_scope | 研究、亚组与比较范围；未知不补，自动程序不设human_confirmed |
| outcome_measurement | 区分自报、客观测试、预防或治疗结局；缺证据保持未知 |
| context_support_status | 当前全部是needs_review；出处通过不升级医学Gold |

## 成本与验收

| 调用 | 输入token | 输出token | 耗时秒 | 性质 |
|---|---|---|---|---|
| 历史X0 Extractor | 3602 | 10 | 0.555 | 复用旧调用，不是本批测速 |
| 历史Judge | 664 | 16 | 0.526 | 复用旧调用 |
| 新X0/X1/X2 | 见下表 | 见下表 | 见下表 | 已调用；医学语义待审核 |

实际运行后逐组记录原文/Claim、两篇研究是否被保留、错误合并/无来源字段、token/调用/延迟。人工关键Evidence未确认前，Evidence Recall与Relation F1一律NA。CPU合成测试只验证解析和拒绝错误来源，不冒充真实Qwen Smoke。

## 本批实际结论

| 检查 | 结果 |
|---|---|
| 执行 | 11次生成／4.12分钟；11次均自然结束，无输入输出上限耗尽 |
| 显存 | 峰值allocated 8.32 GiB；仅本批Qwen调用，不是完整Pipeline显存；结束后两卡均0MiB |
| X1原句 | 仍只选第9句，与原X0完全相同，没有补进另一篇研究结果 |
| X0／X1 Builder | 均因字段Schema不一致拒收；原始输出保留，不代表所有命题医学错误 |
| X2四窗口 | 0个窗口整体通过，最终0条可用Claim；不能把silver_ready空集合当作提取成功 |
| CPU逐条复查 | 窗口1的3条中有1条可单独通过；原程序整窗口拒收，未将这条事后回填给选择器或Judge |
| 预算 | 全部未到上限，本批优先修字段／引用格式及接收粒度，暂无提高长度预算的依据 |

| 调用 | 原始提议数 | 逐条可通过数（仅CPU诊断） | 整体失败原因 |
|---|---|---|---|
| X0_claim | 2 | 0 | Medical field schema |
| X1_claim | 2 | 0 | Medical field schema |
| X2_window_1 | 3 | 1 | Unknown field support |
| X2_window_2 | 1 | 0 | Context is not literally grounded: disease_stage |
| X2_window_3 | JSON未通过 | 0 | Expecting ',' delimiter: line 35 column 266 (char 3170) |
| X2_window_4 | 3 | 0 | Atomic Claim raw fields |

具体例子：X0把direction直接输出为字符串higher，但接口要求带value和原文anchors的对象；X2另有引用ID不匹配、字段值不在所指原句中、JSON及必需字段不完整。所有原文和原始输出在gpu_smoke_01/model_calls.jsonl，未自动修复、猜ID或重新生成。

## 已保存新运行记录

| 阶段 | 状态 | 原文token | 保留文献 |
|---|---|---|---|
| X0 | invalid | — |  |
| X1 | invalid | — |  |
| X2_window | invalid | — |  |
| X2_window | invalid | — |  |
| X2_window | invalid | — |  |
| X2_window | invalid | — |  |
| X2 | silver_ready | 0 |  |
| J0_control | silver_ready | — |  |
| J1 | silver_ready | — |  |
| J2 | silver_ready | — |  |

## 本批实际模型调用成本

| 角色 | 输入token | 输出token | 生成秒 |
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
