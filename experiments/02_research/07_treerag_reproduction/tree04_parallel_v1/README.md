# Tree04：T2-only / T3-Lite 独立验证

本批A/B已独立获批并完成，批准均已关闭；下文为原CPU准备/复现说明，不能直接重启GPU。实际结果见[验收报告](../../../../reports/tree04_parallel_smoke_results.md)。CPU复核入口`audit_results.py`只读取已有结果、Tokenizer和原文，不加载权重或调用GPU；输出目录必须不存在。`final_audit_01`保存96份候选复核、4行字段对照、成本和人工审核页。

代码各自位于`route_a.py/run_a.py`与`route_b.py/run_b.py/review_b.py`；`common.py`只共享冻结输入、原文回溯与资源检查。两条真实运行不调用另一条，批准与结果目录独立。

| 文件 | 用途 |
|---|---|
| prepare.py | CPU构建层级/映射、16Query候选页、4单行Prompt/Schema、回归与独立GPU预算；只加载Tokenizer |
| route_a.py | 106推荐行＋4图注回退，精确可逆去重，BGE向量排序、原Chunk投影和精确原文Token预算；Gold缺失则NA |
| route_b.py | 一个完整原行＋合法标题/列名；只输出observed标签，Schema和出处分开验证 |
| run_a.py | 获批后仅BGE编码129段与CPU三路排序，最终原Chunk≤20；不用Qwen/重排/SetR |
| run_b.py | 获批后4次单行Qwen，原底座无LoRA，不用Retriever/SetR；结束CPU审核报告 |
| review_b.py | 真实或中断后的单行结果、原始输出、字段与原文审核；不生成模型内容 |

CPU准备，目录必须不存在：

```bash
artifacts/envs/inference/bin/python -B experiments/02_research/07_treerag_reproduction/tree04_parallel_v1/prepare.py
artifacts/envs/inference/bin/python -B experiments/02_research/07_treerag_reproduction/tree04_parallel_v1/run_a.py
artifacts/envs/inference/bin/python -B experiments/02_research/07_treerag_reproduction/tree04_parallel_v1/run_b.py
artifacts/envs/inference/bin/python -B -m unittest tests.research.test_tree_parallel_routes
```

默认结果：`artifacts/runs/02_research/07_treerag_reproduction/tree04_parallel_20261121_02/`，两个子目录各有Manifest和`gpu_approval.json=false`。前序preflight/01保留为CPU草稿，不执行。运行入口默认仅CPU校验；`--execute`在未获该分支批准时会于加载权重前拒绝。

新GPU批次按AGENTS.md分别批准后才可加`--execute`。每批单张空闲A100，严格两次30秒归零；工程内的advisory lock只防止A/B同时选中同一卡，不控制其他研究者资源。GPU关键错误停止、关闭本批批准，不自动重试或启动另一分支。长任务获批后再挂独立tmux。

对照边界：A的T0控制只复用旧标题增强向量；旧完整T0（5题、扩展/重排）单独作历史参照。A不使用任何T3标签；原文PICO自匹配和4个编写探针分开汇报。B的新单行同时改变输出协议/上下文，不能当纯批大小消融。JSON/引用合法不替代医学Gold；空提取是弃提，遗漏仍需审核。

B沿用有限字段表：自由Population与正向COVID感染状态尚不能完整表达。原文保留，相关缺项是协议范围限制，不能升级为模型漏提。WHO量表身份需要原文标题支持，不能靠数字猜测。

人工标注请复制`route_a_t2_only/annotation_pending.jsonl`为新文件，不改冻结模板。先核实必需证据组（允许等价替代）、精确Unit/Chunk来源和临床可比性，再由人工确认`human_verified/gold_complete`。`candidate_target_unit_ids/condition_candidates`只是来源提示，不是已标注答案；不进入任何模型或向量编码输入。

已完成批次的CPU复核（默认final_audit_01已存在，重新复核须用独立新目录）：

```bash
artifacts/envs/inference/bin/python -B experiments/02_research/07_treerag_reproduction/tree04_parallel_v1/audit_results.py --output /tmp/tree04_readonly_recheck
artifacts/envs/inference/bin/python -B -m unittest tests.research.test_tree_parallel_acceptance
```
