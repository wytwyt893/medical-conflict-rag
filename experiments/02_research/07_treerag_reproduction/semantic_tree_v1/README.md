# G4 Route B：固定40题无LLM语义树

独立实验，不修改 Route A、生产检索代码或 G1/G5。只用 MedEvidence 原 329 篇、2709 个 Chunk 与既有 BGE-M3 归一化向量。

`run_cpu.py` 冻结题单和原文身份，进行球面 k-means（96细/12粗），用原 BGE 在CPU编码40个问题，然后输出 A/B/C 候选。不存在独立 Dev 时明示原284题探索抽样，不能宣称无污染开发集。

- A：原 Query Top20。
- B：种子Top20＋每个种子的8个Chunk近邻。
- C：种子Top20所在细簇＋Query最相关2个粗簇内的3个其他细簇。
- B/C 保留Top20种子，按同一Query余弦裁到128；分数相同按原语料行号。无生成标题，同簇不等于医学同立场。

`run_rerank.py --prepare` 在候选检查通过后核验原重排器和全部配对长度，绑定预算/源码/题单/模型Hash；`--execute` 只允许GPU1两次30秒严格空闲、项目锁和加载前复查，BF16/SDPA、batch1、不截断。共享问题—Chunk只打分一次，供三方案独立排序。完成或关键故障后关闭批准，不自动追加任务。

A实际20对、B/C最多128对，只是相同上限与最终Top20，不能声称实际计算量相等。保留所有分数、Token、延迟和显存。

## 入口（不要重复执行已完成批次）

```bash
artifacts/envs/inference/bin/python -B -u experiments/02_research/07_treerag_reproduction/semantic_tree_v1/run_cpu.py
artifacts/envs/inference/bin/python -B -u experiments/02_research/07_treerag_reproduction/semantic_tree_v1/run_rerank.py --prepare
artifacts/envs/inference/bin/python -B -u experiments/02_research/07_treerag_reproduction/semantic_tree_v1/run_rerank.py --execute
artifacts/envs/inference/bin/python -B experiments/02_research/07_treerag_reproduction/semantic_tree_v1/diagnostics.py
```

默认独立结果：`artifacts/runs/02_research/g4_semantic_tree_dev_20261127_01/`。输入已存在即拒绝覆盖。GPU错误不自动重试；保留现有逐题调用日志后人工审查，不通过删除目录重新跑。

主报告 `report.md`，逐题 `per_question_comparison.csv`，固定10题 `review_10_reranked.html/.md/.jsonl`。候选阶段另有对应审核页。源文件 Hash、完整原文/来源、簇中心/成员与扩展路径均保存。`diagnostics.py` 只做已保存结果的CPU后验统计，不改题单或参数，不调用模型。

发布方相关文档只能作 Source Proxy；没有人工关键Chunk/句子Gold，因此 Evidence Recall、医学准确率、QA指标均NA。人工页面不自动保存医学标签或升级human_verified。
