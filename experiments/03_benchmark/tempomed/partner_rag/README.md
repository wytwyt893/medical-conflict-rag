# TempoMed单轮检索：Linux准备 → Windows VPN → Linux SetR

只适配已有557篇/35,906块，不下载、不重新切块、不改原实验。v2按合作方样例六字段及OpenAPI整理。

2026-11-09：用户已在Windows完成真实Smoke，Linux完成回传检查。20条全部入库、0跳过；5题各20候选，100条ID/正文/分数/文章ID/章节/顺序均与原始响应及本地映射一致。char_ranges=[]在window_radius=0下可用，尚未测试窗口扩展。5个Query含A—E选项，与BGE r2实际首轮Query逐字一致；topk等于Smoke语料数，不能判断检索准确率。

回传原件在`artifacts/data/exports/partner_rag/tempomed/v2/smoke_results/`；复用export.py --restore得到`artifacts/runs/03_benchmark/tempomed/partner_smoke_20261109_01/setr_inputs.jsonl`。已恢复原XML位置并通过现有SetR消息构造，CPU只读tokenizer测得输入5655—5901 token，低于16384预算；未加载权重或用GPU。合作方source/source_name/cite_id为空，原来源从Linux映射恢复，不能冒称服务返回了完整来源。

Full仍禁止实际上传：253篇CC BY/CC0只作为可复查候选，另304篇许可/用途待确认；需确认合作方存储和处理授权、模型/索引版本与容量。Full约90.34MB、35906块/721题，本地格式通过，不代表全量服务性能已测。表格上下文、7题显式年份差异提示及指南版本关系仍待复查，不自动改标签/删题。后续单轮比较需固定相同Query、语料和候选预算；不能直接把单轮成绩与r2四轮的差值归因于检索后端。包内README/manifest保留导出时状态，不回写历史包。

| 材料 | 位置 |
|---|---|
| 合作方参考文件，只读、不发布 | `references/partner_rag/` |
| 复制到Windows的目录 | `artifacts/data/exports/partner_rag/tempomed/v2/windows/` |
| 只留Linux | 同级`linux_only/chunk_sources.jsonl`、`upload_review.csv` |

```text
v2/
├── windows/
│   ├── windows_client.py
│   ├── README.md
│   ├── smoke/  # chunks.jsonl / queries.jsonl / manifest.json
│   └── full/   # 同上；目前锁住实际上传
└── linux_only/
    ├── chunk_sources.jsonl  # 35906块完整source、structure_refs、正文SHA256
    └── upload_review.csv   # 557篇原始许可标记；304篇需要进一步确认
```

## 数据处理

| 项目 | Smoke | Full |
|---|---|---|
| 文段 | 20块；CC BY/CC0来源中按位置均匀选，不按答案挑 | 全35,906块/557篇，不删许可未确认文章 |
| Query | 5题 | 721题 |
| 题面 | 保持冻结shuffle_1题面和可见选项，不传正确答案/Explanation/新旧PMID配对 | 相同 |
| 时间 | 保留题面时间要求，不另设截止 | 相同 |
| 使用范围 | 已完成真实接口测试，不算QA成绩 | 本地准备包；许可/上传授权及服务容量确认前禁止上传 |

上传每行六字段：

```json
{"chunk_id":"原稳定ID","document_id":"原文章ID","section_path":"标题 > 章节","char_ranges":[],"content":"原文","embedding_text":"已有编码文本"}
```

**char_ranges统一为空数组，不编造整篇文章偏移。** XML节点路径、节点内起止位置、原文SHA及其他来源属性完整留在Linux映射文件中。相同正文但来源/版本不同不合并。PMID、标题、年份和许可标记在manifest保留，未知版本不猜填。

Smoke已验证服务接受空数组、window_radius=0时原样返回文段；来源从Linux映射恢复。窗口扩展大于0尚未验证，Smoke通过不代表以后开窗口正常。保留空数组，不补假位置。

## Windows本地检查：现在可执行，不联网

Python 3.10+标准库即可。只复制windows/整个目录，在该目录打开PowerShell：

```powershell
py -3 windows_client.py check --data .\smoke
```

## 之后由你手动执行Smoke

确认20块来源可用于本次测试后连接企业VPN，无需额外Token。替换RAG服务地址，**不是Embedding API**。集合名带时间，必须以smk_tempomed_开头、_test结尾。

```powershell
$ragBaseUrl = "http://<合作方RAG地址>:<端口>"
$ragCollection = "smk_tempomed_v2_" + (Get-Date -Format "yyyyMMdd_HHmmss") + "_test"
py -3 windows_client.py import --data .\smoke --base-url $ragBaseUrl --collection $ragCollection --output .\smoke_results --execute
py -3 windows_client.py retrieve --data .\smoke --base-url $ragBaseUrl --collection $ragCollection --output .\smoke_results --execute
```

只有加--execute才联网。上传前先用检索请求确认新集合不存在（应404），存在则停止；导入后必须20条全部新增、0跳过。不使用合作方已有生产/开发集合，不自动重试上传；轮询超时也不自动重传。

请求显式关闭BM25、Rerank、Query Fusion、Sub-question；window_radius=0、debug=true，最多20候选，不设来源过滤。Full目前不能执行网络操作。

## Smoke验收

| 检查项 | 通过标准 |
|---|---|
| 入库 | succeeded；total=20、inserted=20、skipped=0 |
| 检索 | 5题均有1—20块；未启用rerank、窗口、Query改写 |
| ID/正文 | 对应原ID，正文完全相同；对应不清标mapping_error，不按数组位置拼接 |
| 位置 | 上传char_ranges=[]；不把服务可能生成的位置覆盖本地XML映射 |
| 结论范围 | 仅说明接口能否跑通，不能判断医学QA准确率或完整RAG效果 |

OpenAPI实际返回result[0][...].document.id/contents，debug是另一组数组。保留最终result顺序，用明确ID＋原文检查；服务ID不同于原ID时，仅允许debug候选中唯一完全相同正文匹配，有歧义就失败。

回传整个smoke_results/：raw_responses.jsonl保存完整响应正文和请求参数；retrieval_results.jsonl保存稳定ID、最终顺序、分数、数据包指纹。

## Linux恢复SetR输入：不运行模型

回传后执行，输出必须是新文件：

```bash
artifacts/envs/inference/bin/python experiments/03_benchmark/tempomed/partner_rag/export.py \
  --restore <回传的retrieval_results.jsonl路径> \
  --bundle artifacts/data/exports/partner_rag/tempomed/v2 \
  --scope smoke \
  --output artifacts/runs/03_benchmark/tempomed/partner_smoke/setr_inputs.jsonl
```

按ID恢复完整Candidate/source/structure_refs，保持候选原顺序并检查正文SHA。错误/缺失题保留状态，不丢题。此命令只生成SetR输入，不调用SetR、Qwen或GPU；多轮和全量评测另行准备。
