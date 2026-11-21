# 12题人工辅助证据审核 Pilot

本轮统一区分：**工程已检查（Confirmed Engineering Fact）**、**模型候选（Model-generated Silver）**、**人工确认（Human-reviewed Evidence）**、**待验证想法（Unverified Hypothesis）**。

**先打开工作台看真实原句。当前人工提交0份、Gold 0份；没有代替研究者填写医学判断。**

| 交付 | 位置／结果 |
|---|---|
| 可编辑工作台 | [artifacts/runs/02_research/12_multispan_review_pilot/pilot_20261119_01/annotation/review_pilot/index.html](../artifacts/runs/02_research/12_multispan_review_pilot/pilot_20261119_01/annotation/review_pilot/index.html)，单文件约30MB，可下载本地打开 |
| VS Code阅读卡 | artifacts/runs/02_research/12_multispan_review_pilot/pilot_20261119_01/annotation/review_pilot/review_cards/，12题＋3个独立开发案例 |
| 人工记录初始模板 | artifacts/runs/02_research/12_multispan_review_pilot/pilot_20261119_01/annotation/review_pilot/human_review_template.jsonl，全部pending |
| 数据与原文 | artifacts/runs/02_research/12_multispan_review_pilot/pilot_20261119_01/annotation/review_pilot/bundle.json、corpus.jsonl；默认隐藏的参考单放reference_answers.json |
| 检查／合并入口 | artifacts/runs/02_research/12_multispan_review_pilot/pilot_20261119_01/annotation/review_pilot/validate_reviews.py、merge_reviews.py；共用实现为实验目录reviews.py |
| CPU检查 | 642项通过；HTML默认隐藏参考、编辑、导出、导入往返用现有jsdom检查，无需新增依赖 |
| 原文回溯 | 6628条候选／7429处支持位置逐字匹配；不代表医学语义正确 |

## 12题与独立案例

| Benchmark | 题号 | 查看重点（尚非医学类型标签） |
|---|---|---|
| tempomed | 554 | 时间／版本与病例适用条件 |
| tempomed | 22 | 时间／版本与病例适用条件 |
| tempomed | 529 | 时间／版本与病例适用条件 |
| tempomed | 180 | 时间／版本与病例适用条件 |
| healthcontradict | 13 | 预防／治疗、结局与适用情境差异 |
| healthcontradict | 184 | 预防／治疗、结局与适用情境差异 |
| healthcontradict | 38 | 预防／治疗、结局与适用情境差异 |
| healthcontradict | 28 | 预防／治疗、结局与适用情境差异 |
| medevidence | 14 | 干预／对照／测量结局与不同研究结论 |
| medevidence | 197 | 干预／对照／测量结局与不同研究结论 |
| medevidence | 5 | 干预／对照／测量结局与不同研究结论 |
| medevidence | 90 | 干预／对照／测量结局与不同研究结论 |

独立开发诊断：tempomed 5, medevidence 3, healthcontradict 117。Health117原本在72题中，但不占这12题；Tempo5/Med3是原72之外的开发案例。原72身份不变，开发案例不算独立测试成绩。

## 研究者具体做什么

| 审核项 | 需要判断 |
|---|---|
| 原句相关性 | 相关、部分相关、无关或未知；不能因关键词相同就认定相关 |
| 医学字段 | 人群、干预、对照、结局及测量方式、效果方向和显著性是否正确 |
| 多Span与原子性 | 条件来自哪句；是否误把不同研究／亚组／Outcome拼成一个Claim；一原句可拆多条 |
| 关系 | 可比但结论分歧、条件不同、版本更新、无法比较等；不是正负措辞就自动冲突 |
| 充分性 | 证据已能支持什么结论；还缺什么；是否应回答不确定 |
| 完整性 | 只看优先10句不能声称找齐证据；无法确认就保留false／unknown |

每题先显示10条来源分散、含结果／测量／条件词面提示的候选，可展开全部剩余原句和完整Chunk。原先12句之外的候选同样可审核。全部候选仅来自已有池，没有重新全库定位。

## 此前12句预选的风险

| 检查 | 实际数值／解释 |
|---|---|
| 规则 | 关键词加权得分；B/A交替与来源分散；30—3500字符过滤；不足时回填 |
| 否定／不确定措辞 | 72题中41题池内有这类措辞，但原12句没有；只是词面风险，不是医学遗漏率 |
| 来源分散限制 | 44题补齐后超过同篇3句，不是硬性最多3句 |
| 其他Outcome是否遗漏 | 没有人工Outcome/Evidence标签，目前不能给医学层面的系统遗漏率 |

## 保存和提交

1. Windows本地先下载index.html再用浏览器打开；不要把服务器/data路径当作Windows file路径。也可在VS Code使用HTML预览。
2. 填审核者代号，检查原句与字段；勾选“我已检查本条”。不确定时写明原因。
3. 完成初步原文审核后，再打开独立参考区。
4. 本题意见完成后选择“已提交本次意见”，点击“导出审核JSONL”。浏览器缓存只是辅助，下载文件才是可提交记录。
5. 将文件放回项目本轮目录，先validate，再由合并工具比较不同审核者。

命令见工作包review_guideline.md。没有人工文件时只检查pending模板，不生成假Gold。两名审核者一致也保持待裁决；显式人工裁决文件通过后才导出Gold，仍保留证据完整性标记。

多Span继续使用时必须区分“这些位置共同需要”与“任选一个等价位置即可”。旧评估supports把多个位置当替代命中，不能直接把新的source_spans塞进去。先按人工确认的必要Span组合评局部保留；未补AND/替代映射前，不计算新的完整Gold Recall。

## 尚需人工确认

全部医学语义、可比关系、同篇多段是否属于同一研究/亚组、证据充分性仍pending。程序确认的是ID、Quote、Span、字段来源与记录格式；目前没有临床正确率或Gold Recall。
