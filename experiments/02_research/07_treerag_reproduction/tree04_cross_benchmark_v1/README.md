# G4：HealthContradict / MedEvidence 原目录适配

复用 TempoMed 已验收的 `TreeIndex.native` 和 `tree04_full_v1.retriever.StructuredRetriever`。只建立真实来源层级，不生成新标题、不切块、不修改原语料。Health 原数据没有章节，因此为 Document → Chunk；Med 原数据只有文章标题，因此为 Document → Title → Chunk。

原始 Chunk 和 BGE 编码文本完全相同，使用现存 BGE-M3 向量，并校验模型 revision、编码设置、原文身份、向量行顺序和文件 Hash。**新建的是树和映射，原 Embedding 索引按路径绑定复用，无需再用 GPU 编码。** 不把这种浅树称为已验证有语义聚类收益的 TreeRAG。

## 执行

```bash
artifacts/envs/inference/bin/python -B -u experiments/02_research/07_treerag_reproduction/tree04_cross_benchmark_v1/build.py --output artifacts/runs/02_research/07_treerag_reproduction/g4_health_med_build_20261127_01
```

先分别选 Chunk 数最少、中位、最多的三篇做机械来源/结构 Smoke，通过后自动按每 50 文档分片构建全库。没有模型输出，不用空生成标签替代真实章节。所有正文字符必须可以回溯原始公开文件；原文覆盖通过不代表医学质量通过。

同一源码和数据下断点恢复：原命令追加 `--resume`。已完成分片验证后复用；已完成全库仅核验、不重建。发生身份变化先审查，不跳过失败文档。结果记录在各库 `status.json`，最终汇总 `build_report.md`。

## 交付

- `structure/`：原树加载器可读取的节点和 Manifest。
- `chunk_mapping.jsonl`：原 Chunk / 文档 / 树叶 / 向量行与完整来源映射。
- `index_reference.json`：既有向量索引路径、Hash、编码配置及原 G4 的 20→128→20 检索预算。
- `smoke.json`、`smoke_review.html`：三篇检查记录及可查看原文。
- `shards/`：50 文档一个原子提交文件。
- `build_manifest.json`：源码、数据、模型版本和 Git SHA。

不重建无原始 XML 支持的表格，不凭空填 XML node_path。不同文档的重复正文保留独立身份。原始超长句切片、网页回退标记保留。Qwen、27B、SetR、QA、API、模型训练调用均为零。检索质量、QA 正确率和医学 Recall 尚未验证。

`verify_tempomed.py` 只读核验原 TempoMed 557 篇/35,906 块树、BGE 索引和既有来源文件，不重复建库。
