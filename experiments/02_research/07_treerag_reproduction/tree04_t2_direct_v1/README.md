# Tree04最后一轮：T2-Direct输出适配

只读复用`tree04_parallel_20261121_02/route_a_t2_only`的BGE/Query向量和排序。本目录没有GPU、模型加载、API、SetR或QA入口，不继续T3。

- `adapter.py`：完整原行、真实文章/章节标题、表头、栏目、脚注与可逆重复来源；精确共享上下文，显式局部引用不明则标`context_incomplete`。
- `evaluate.py`：16题、三路同4K预算；来源优先生成候选审核表，再读取分数；重放A/B并验证与旧输出一致。
- `review.py`：原文对照、条件字面提示、离线人工审核与草稿导出；不自动升级Gold。

正式CPU结果：`artifacts/runs/02_research/07_treerag_reproduction/tree04_t2_direct_20261121_03/`。01是读取向量指纹格式时停止的CPU准备；02是第一版CPU结果，03补齐可直接访问的原文路径、阶段缺失原因和源码快照。它们都未运行模型，全部保留。

复算必须指定不存在的独立目录，不覆盖已有结果：

```bash
artifacts/envs/inference/bin/python -B experiments/02_research/07_treerag_reproduction/tree04_t2_direct_v1/evaluate.py --output /tmp/mcr_t2_direct_readonly_recheck
artifacts/envs/inference/bin/python -B -m unittest tests.research.test_tree_t2_direct
node tests/research/test_t2_direct_review.cjs artifacts/runs/02_research/07_treerag_reproduction/tree04_t2_direct_20261121_03/t2_direct_review_with_delivery.html
```

用浏览器直接打开结果中的`t2_direct_review_with_delivery.html`。它在原审核页基础上附加每行在A/B/C中的正文/上下文交付状态，保留原HTML不变；只做CPU页面完善，没有重新检索。优先4个探针，再固定PICO第1/4/7/10题；每题全部53种原文推荐行按原来源顺序展示，4种导航图注单独标记。审核不会根据检索排名预选“必要”。草稿可本地保存/导出，原文件不变；仍保留`human_verified=false/gold_complete=false`，需研究者完整确认必要证据与等价组合后才能用于正式Recall。

指标分为原行、完整来源上下文、已知未解决引用、临床可独立理解。最后一项缺少人工标签时为NA。WHO原编号只按原文保留；不同条件可能是有用对照，不直接记为错误。C比逐行重复上下文节省Token的诊断单列，不冒充Embedding算法收益。

当前最终结论为INCONCLUSIVE，停止追加Tree实验。结果见[比较报告](../../../../reports/t2_direct_comparison.md)和[最终决策](../../../../reports/t2_final_decision.md)。
