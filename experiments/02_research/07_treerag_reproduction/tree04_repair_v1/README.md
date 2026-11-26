# Tree A：32道无效题完整补跑

仅处理原721题中32道无效题，全部从第1轮重新检索、SetR、提取、Judge至回答。原结果只读，其余689题逐条原样保留；新结果写独立目录。工程补跑后的混合成绩不等于统一新参数的721题全量。

复用实际Tree Retriever、BGE索引、SetR602、原Qwen4B、完整Gap循环和严格Parser。无LoRA、运行时27B、API、训练或新语料编码。

| 角色 | 输入 / 总上下文 / 输出 Token |
|---|---|
| SetR | 32768 / 40960 / 8192 |
| 提取、Judge | 65536 / 69632 / 2048 |
| 回答 | 32768 / 36864 / 2048 |

共享`common/repair_generation.py`只追加格式说明和实际合法编号清单，不改用户问题/证据，不自动修输出。仅SetR新生成内容加1.05重复惩罚。十条输出耗尽中仅一条发现长行逐字重复，不能认为惩罚必然解决其余九条。

CPU准备、检查：

```bash
artifacts/envs/inference/bin/python -B experiments/02_research/07_treerag_reproduction/tree04_repair_v1/run_repair.py --run artifacts/runs/02_research/07_treerag_reproduction/tree_a_repair_20261125_01
artifacts/envs/inference/bin/python -B experiments/02_research/07_treerag_reproduction/tree04_repair_v1/run_repair.py --run artifacts/runs/02_research/07_treerag_reproduction/tree_a_repair_20261125_01 --check
```

GPU0单A100、QA batch1/BF16/SDPA/greedy，严格空闲两次30秒、项目锁及加载前UUID/占用复查。最多128检索/416生成/16384重排对，预估1.5—3小时、含加载硬限6小时，单操作600秒。GPU1留给独立Llama实验。运行仍须本批具体预算获批；`--execute`在设备访问和输出目录创建前检查批准。普通题目错误留存继续；关键错误停止且不自动重试/衔接。全部32题结束后才读取标签离线评分。
