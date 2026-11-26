# Tree A：原目录适配版，全量前准备

用户已选择A：正文保留原Chunk和章节；仅对已验证格式恢复表格行，其他表格保留原块。27B已有标签仅用于导航，缺少标签不排除候选。此版本不是27B全篇语义分组或论文的严格复现。

实际链路：BGE原文Top20 → 原章节邻居及同来源主题关系 → 明确限额128 → bge-reranker-v2-m3逐块打分 → 最多20个**原始Chunk** → 原SetR / 原Qwen Extractor、Judge、Reasoner。表格行在本版用于定位和导航，不把行级新文本冒充原Chunk。条件标签不做硬筛选；未发现的医学条件仍由原文保留。运行时不加载27B，不依赖VPN/API。

为控制全量成本，128池保持20个种子，其余结构候选按同一个BGE分数保留；完整候选及未进入池的ID均写Trace。最终分数由独立重排器给出。此策略是Route A的工程适配，不称论文中的模型意图判断。

## 已完成的CPU检查

| 项目 | 已保存位置 |
|---|---|
| 557篇/35906块，348986个原文片段；557原文件Hash；原章节树/旧BGE向量一致 | `artifacts/runs/02_research/07_treerag_reproduction/tree_a_full_readiness_20261124_03/readiness.json` |
| 已验证格式恢复120行；其余6047个表格Chunk原样保留；此前106行全部能映射 | 同目录`row_units.jsonl`、`table_inventory.jsonl` |
| 原BGE全库索引可复用，不新编码35906块 | 原索引`artifacts/indexes/tempomed_mcq_v1/bge_m3_bf16_20261106_01/`，不复制/覆盖 |
| 16条既有Query向量查询全库；SetR输入最多8540 Token，均低于原16K | `tree_a_cached_contract_20261124_01/` |
| 新独立词面规则修复6个误拒收，标签和引用不改；原运行仍100通过/6拒收 | `tree_a_navigation_20261124_01/`；V2有106条来源检查通过，仍非医学Gold |

Full来源读取有部分BioC原文缺PMID，使用既有、Hash绑定的来源清单中明确PMCID对齐；未猜文件名、未跳文献、未改变旧语料。回溯记录保存在readiness中的`local_source_id_fallbacks`，这不是新做的外部PMID/PMCID认证。01/02是早期CPU检查失败目录，原样保留，03为正式数据检查。

## 问答计划与执行关口

独立`pipeline.py`复用现有`run_gap_pipeline`、角色、Prompt、来源包装及离线评分，不修改原bge/partner运行器。下游完全沿用TempoMed r2：SetR checkpoint-602，原Qwen3-4B无Judge LoRA，4轮/最终20候选；SetR/回答16K、提取/Judge32K，原输出4096/1024。全量数据仍是同一721题shuffle_1。

- 5题完整Smoke：`tree_a_qa_smoke_20261124_04/`。
- 721题全量模板：`tree_a_qa_full_20261124_04/`。
- 这两份批准均为false，互不授权；01—03是CPU草稿，不执行。
- 单张空闲A100、batch1/BF16/SDPA/greedy为目前模板。先按5题实测耗时，再选全量单/双卡、锁定最终预算并单独批准，完成Smoke不自动跑721题。
- 每批两次30秒严格空卡检查，长时间CPU权重校验后在第一次加载GPU前再检查一次。普通逐题格式/长度异常留存继续；OOM/超时/设备/身份/I/O关键错误停止，不自动重试。

只做CPU复查：

```bash
artifacts/envs/inference/bin/python -B experiments/02_research/07_treerag_reproduction/tree04_full_v1/pipeline.py --run artifacts/runs/02_research/07_treerag_reproduction/tree_a_qa_smoke_20261124_04 --check
```

真实运行需单独批准并绑定该manifest、问题ID和资源预算，再用同命令的`--execute`。未批准时会在GPU探测或加载前拒绝。保存原始模型调用、逐轮Query/结构扩展/重排分数/丢弃ID、SetR及证据Trace、逐题答案和离线评分。

本次对照是整个Retriever栈替换，含新增重排器。若要把收益单独归因于树结构，还需相同重排器和预算的Flat控制组；不能直接用本轮对旧BGE的差值作纯树收益。人工证据Gold不足时，Recall等医学证据指标继续NA。
