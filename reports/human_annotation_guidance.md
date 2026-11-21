# 人工审核：怎样查看原12句之外的候选

原审核网页和既有人工记录不改。审核的是“文献是否支持这些医学条件和关系”，不只是凭常识重答题目。拿不准就保留未知。

| 材料 | 怎么用 |
|---|---|
| [原审核网页](../artifacts/runs/02_research/12_multispan_review_pilot/pilot_20261119_01/annotation/review_pilot/index.html) | 12题＋3个开发案例；默认隐藏参考 |
| [增加标记的独立阅读副本](../artifacts/runs/02_research/13_preselection_x2_repair/cpu_repair_20261119_02/review_preselection_view.html) | 下载Windows用Chrome打开。每条新增“原12句：是/否”和“本轮补充审核候选：是/否”；原文件不动，缓存与原网页分开，导出仍兼容原检查工具 |
| [72题补充列表](../artifacts/runs/02_research/13_preselection_x2_repair/cpu_repair_20261119_02/supplementary_candidates.jsonl) | 搜索question_id、官方题号、Document ID或Quote；保留完整出处和进入Pool路径。新增列表覆盖72题，现有网页仍只有原15页，不假装其余题已进网页 |

1. 选题后展开“其余候选”，按文献ID或原句关键短语搜索。前面优先显示的10句不是原12句本身；阅读副本的“原12句”标记才对应旧预选身份。
2. 展开完整Chunk和Span，确认原句前后的研究对象、比较组、测量方法。不要把年份当版本更新，也不要把商业免责声明里的uncertainty当临床无效。
3. qid3重点区分患者自报与SRT客观量表；“无显著差异”不等于证明无效。接收的1条Claim只说明出处/格式通过，不能当反方Gold。
4. 同一句可以拆多个Outcome；同篇多段仍可能不同研究/亚组，确认后再组合，不能跨论文拼成一个原子Claim。
5. 填相关性、PICO、测量、方向、关系、充分性；勾已审核。完成初步原文检查后再打开参考区。
6. 导出JSONL保存，传回Linux，用原review_pilot/validate_reviews.py检查，再合并；不覆盖原模板或旧导出。副本保留原bundle身份，人工提交不自动升级Gold。

补充列表中只有部分题在当前15页网页内；其他题先在VS Code查看逐题JSONL，后续可单独扩包。不要将网页未收录解释成语料不存在。完整性不能只凭这批有限候选确认，证据不齐保持incomplete/unknown。

Pool A汇总了三组的历史轮次，Pool B还包含离线关联来源搜索。此列表只给人工发现遗漏，不能直接当作旧轮已见证据或回填原模型输入。正式Benchmark题面、参考答案与这里的审核Gold只用于评估/开发诊断，不进入训练或挑选checkpoint。
