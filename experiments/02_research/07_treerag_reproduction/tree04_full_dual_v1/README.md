# Tree A：TempoMed 721题双卡全量配置

这次只替换Retriever栈：BGE原文Top20→原章节/已有主题关系补候选→最多128块→bge-reranker-v2-m3→原Chunk Top20→原SetR602→原Qwen提取/原Judge/回答。运行时不加载27B、不调用合作方API；语料仍557篇/35,906块，保留原来源和版本。标签只辅助导航，不按临床条件硬筛。

| 配置 | 本批设定 |
|---|---|
| 题目 | 同一721题shuffle_1；原顺序交错分GPU0 361题、GPU1 360题；Smoke 5题重新作答 |
| 资源 | 两张A100 80GB，各卡完整独立模型、QA batch1；BF16、SDPA、greedy |
| 下游 | 与已验收Smoke完全相同：SetR checkpoint-602，原Qwen3-4B，无Judge LoRA |
| 轮次/候选 | 最多4轮，种子20/扩展池128/最终20；保种子，超额邻居按BGE分数限额并记录 |
| 输入/上下文 | SetR及回答16K/20K；提取/Judge32K/36K；BGE与重排8192，不截断 |
| 输出 | SetR4096，其余1024；不新增重复惩罚或Prompt变化 |
| 总资源上限 | 2884次检索、9373次生成尝试、369152对重排，无新语料编码 |
| 时间 | 粗估8—16小时；双卡就绪后整批硬36小时，每次检索/生成300秒；等卡最多12小时另计 |
| 显存 | 仅供参考：单卡5题已测allocated 27.58GiB，不能保证全量峰值相同；本批记录allocated/reserved |

两张卡需同时满足两次间隔30秒的0MiB/0%/无计算进程检查。父进程持有本项目两张卡的协作锁，各worker在CPU校验权重后、加载前再次检查真实UUID与占用；不操作其他研究者进程。检查失败停止，不抢占。

普通逐题格式/长度/空证据等异常保存后继续；OOM、超时、身份、设备、I/O等关键错误停止本批并终止本父进程创建的另一worker，不自动重试。已完成预测和部分Trace保留；如需续跑，用户确认后另建批次，不覆盖本次。结束关闭批准，不衔接其他Benchmark。

默认运行命令只准备CPU包；`--check`只核对身份；`--execute`在读权重、探GPU、创建执行目录前检查本批批准。不得复用Smoke批准。

```bash
artifacts/envs/inference/bin/python -B experiments/02_research/07_treerag_reproduction/tree04_full_dual_v1/run_full.py --run artifacts/runs/02_research/07_treerag_reproduction/tree_a_qa_dual_20261124_01 --check
```

获批后的tmux启动脚本将放在`artifacts/tmux/tree_a_qa_dual_20261124_01/start.sh`。未批准时脚本在GPU检查前拒绝；CPU准备不会创建tmux监测或执行模型。

运行记录位于正式run的`gpu_run_01/`：

```text
status.json / launch.json       父进程及总进度
gpu0/run.log / status.json      GPU0逐题进度
gpu1/run.log / status.json      GPU1逐题进度
gpu0、gpu1/model_calls.jsonl    完整输入输出、Token、耗时、allocated/reserved
gpu0、gpu1/retrieval_calls.jsonl 实际Query、扩展/未纳入ID、重排分数、最终ID
gpu0、gpu1/traces.jsonl         原SetR、证据、Judge/Gap和最终回答
gpu0、gpu1/predictions.jsonl    各自原顺序逐题结果，异常也保留
predictions.jsonl              两卡完成后按原721题顺序合并
evaluation.json / cost.json    全部模型输出关闭后离线评分、资源成本
```

正式比较属于“Tree结构＋新增重排器”的整体替换；不能把与旧BGE的差值全部归因于树结构。纯树消融需要相同重排器和预算的Flat对照，后续另定。本批不计算缺少人工Gold的医学证据Recall。
