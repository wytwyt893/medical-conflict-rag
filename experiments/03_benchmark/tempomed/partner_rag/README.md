# TempoMed合作方检索：独立数据适配与Linux/Windows调用

**2026-11-12当前入口**：用户决定全量按BGE r2的最多4轮运行。使用`partner_multiturn_full.toml`及`run_multiturn.py`，单卡/双卡测速、长输入及batch档位集中在`multiturn_smoke.toml`；默认只检查CPU。具体表格与命令见[Full准备说明文首](../../../../docs/benchmark实验记录/TempoMed/partner_rag_full_readiness.md)。5题单轮Smoke已5/5跑通；旧单轮配置/输出约束保留，但不混入本次r2对照。后文带日期条目保留为历史背景。

只适配已有557篇/35,906块，不下载、不重新切块、不改原实验。v2按合作方样例六字段及OpenAPI整理。

## 2026-11-10 当前Full入口

| 用途 | 文件 |
|---|---|
| 共用问答入口 | `run_online_pipeline.py`；默认不联网、不加载模型 |
| 完整库5题单轮Smoke | `full_pipeline_smoke.toml`；原5题、35,906块；本批用户已要求等GPU0空闲后运行一次 |
| 合作方721题单轮 | `partner_single_full.toml`；新独立Full集合，先完整入库再调用 |
| 同口径BGE721题单轮 | `bge_single_full.toml`；复用原索引，同题、同预算、同输出/空选规则 |
| 导入/进度查询 | 复用`windows_client.py`，Linux/Windows通用，不再复制一份客户端 |
| 操作顺序与命令 | [Full准备说明](../../../../docs/benchmark实验记录/TempoMed/partner_rag_full_readiness.md) |

空选后置检查explicit_empty_v1已实现：自然结束、末句明确返回空集合且仅最终标题漏`[]`时，只补括号并留原输出/解析文本/原因。字母、越界、截断和含糊空标题仍为异常；A策略空选不清空此前证据。19条历史SetR输出CPU重放仅1条满足整理条件，没有补写后续回答或旧评分。

Full已完成35,906条入库和同5题API检查；当前373项CPU检查通过，完整库5题单轮问答配置已准备，CPU来源/输入检查通过。本批GPU0/单卡/batch1、SetR输出4096/其余1024、原16K/32K输入预算，用户要求等空后运行；两份721题GPU配置仍未批准，不自动追加。许可讨论按用户要求暂挂，旧CSV/正文保留；执行记录v2只登记对应批次操作批准，不把待确认许可写成已确认。下面带日期段落保留历史准备过程，最新步骤以上述Full说明为准。

## Linux现有隧道Smoke（2026-11-09）

用户已建立Windows VPN反向隧道，Linux只使用`http://127.0.0.1:18191`，不再直连合作方内网地址。本目录不创建隧道或修改网络。在线代码/配置独立于BGE；旧Windows离线流程继续保留。

| 检查 | 结果 |
|---|---|
| 健康/检索 | healthz ready=true；原20块集合的3次请求均HTTP 200，每次20候选 |
| 输入/映射 | 普通Query、人工完整Gap、另一条Query；60条ID/原文/分数/排序/来源对应正确 |
| SetR兼容 | 原XML位置保留，SetR消息可构造；只读tokenizer测长5184/5279/5184，低于16384，不加载权重 |
| 调用范围 | 关闭BM25/Rerank/Query Fusion/Sub-question，window_radius=0、debug=true；没有导入、Full或GPU调用 |
| 版本信息 | `/v1/medical-retrieval/config`返回401；不绕过认证，不猜测实际Embedding/索引版本。请求开关及响应dense/无rerank已检查 |
| 端口隔离 | 只监听127.0.0.1，socket UID1000；没有外部通配监听。本机其他用户通常仍可访问，不视为按用户隔离 |

成功记录：`artifacts/runs/03_benchmark/tempomed/partner_online_smoke_20261109_02/`，仅保留完整请求/响应与候选两份JSONL；包含来源、端口和CPU检查。前一次`_01`停在配置401、没有发检索请求，原日志保留。20块topk20不能评价检索质量。

脚本`online_retriever.py`默认只检查本地文件；配置`online_smoke.toml`通过环境变量读取地址和集合。重新查询须指定新的输出目录，当前入口只允许现有Smoke包、该loopback地址和3次检索，不调用导入或Full入口。

```bash
# 不联网、不用GPU：
artifacts/envs/inference/bin/python -B experiments/03_benchmark/tempomed/partner_rag/online_retriever.py

# 如需再次做同范围检查，先保持Windows VPN和现有隧道在线，再手动运行：
export PARTNER_RAG_BASE_URL='http://127.0.0.1:18191'
export PARTNER_RAG_COLLECTION='<此前已导入的Smoke集合名>'
artifacts/envs/inference/bin/python -B experiments/03_benchmark/tempomed/partner_rag/online_retriever.py \
  --execute --output artifacts/runs/03_benchmark/tempomed/<新的run_id>
```

`PartnerRetriever.retrieve(query, turn)`与本地检索器返回同样的有序`RetrievalHit`。下一轮由原循环构造完整Gap查询，Adapter原样发送；每次请求保存原响应，不缓存、重排、重试或回退BGE。同一Chunk的正文和来源跨轮不变。

`OnlinePartnerPorts`准备复用现有SetR/Qwen方法，但须调用者另行提供获准加载的真实后端；本次未执行真实S2G循环。现有Gap到SetR/提取器、来源说明及评分代码不改。Full和真实GPU问答仍需另外确认；网络可达没有解决Full许可/存储/容量条件。源码`windows_client.py`也支持`PARTNER_RAG_BASE_URL`，命令行`--base-url`优先；历史导出包客户端不回写。

## 3题真实完整链路：首批已结束，输出约束重测待批准

首批9分41秒结束：8次API/160候选映射通过；idx182完成4轮并回答E，idx0输出了选项字母[C]，idx365反复分析直到4096输出耗尽，后两题未到回答。20块语料仅测接通，不评准确率。当前363项CPU检查通过。

独立`online_pipeline_output_smoke.toml`只增加SetR末尾编号及精简分析要求，其他配置与首批相同；不同时增加重复惩罚或输出上限。300词是提示要求，硬上限仍4096，不截断输入/输出后冒充有效结果。8条保存输入的新提示长度5869—7212 token，均低于16384；实际效果尚未测试。运行入口复用`run_online_pipeline.py --config experiments/03_benchmark/tempomed/partner_rag/online_pipeline_output_smoke.toml`，不加--execute只做CPU检查；新批GPU批准仍false，原批配置与所有运行记录保留。

原批范围：最多4轮并包含最终回答。入口`run_online_pipeline.py`、配置`online_pipeline_smoke.toml`：原Smoke前三题idx0/182/365、原20块集合，合作方检索→SetR→Qwen提取→S2G-style Judge→不足则在线补检索→Qwen回答。最多12次检索、39次生成，充分则自然提前结束；不强制多轮，不训练、不读取标准答案、不计算Benchmark ACC。

原批运行前360项CPU检查通过，包含完整两轮的假HTTP/假模型输入输出及引用测试；本批运行后的原始记录保留，GPU批准已清空。

SetR三轮checkpoint/Qwen3-4B-Instruct-2507、完整Gap、来源说明、文档顺序、A策略及输入输出预算与冻结版一致。只替换Retriever；单卡batch1/BF16/SDPA/greedy，提取器/Judge输入32768、上下文36864，SetR/回答16384/20480，输出SetR4096、其余1024。预计10—25分钟；实际时间取决于轮数和输出，另计可能较慢的CPU权重文件检查。

```bash
# 现在可执行：仅CPU文件/接口检查，不联网、不加载模型。
artifacts/envs/inference/bin/python -B experiments/03_benchmark/tempomed/partner_rag/run_online_pipeline.py
```

GPU执行默认锁定；本批具体卡数/参数/时间获准后再登记runtime的批准字段，并显式绑定CUDA_VISIBLE_DEVICES及前述两个API环境变量。运行时加`--execute --run-dir <本批planned_run>`；使用项目内tmux/socket和run.log。卡有占用立即停止，不自动排队；网络、OOM、设备、身份和I/O问题停止，无自动重试。普通模型格式错误保留原输出并继续下一题，不补写答案。

首批结果位于`artifacts/runs/03_benchmark/tempomed/partner_online_pipeline_smoke_20261109_01/`：manifest/源码快照、status/run.log、model_calls、traces、predictions和retrieval下两份原始/映射JSONL。API记录额外保存原Question ID/轮次；其中runtime_scope=retriever_only的无模型/无GPU标记只指API检索器，整个QA的实际用卡状态另存status及Trace。若SetR选空或某阶段格式失败，逐题列出哪些职责未运行，不把脚本结束当全链路通过。

### 服务信息待确认，不阻塞这批Smoke

| 问合作方什么 | 当前知道什么 |
|---|---|
| 实际Embedding型号/revision、维数、归一化及Query/文档前缀 | 独立Embedding API测过1024维，不能据此推定本Collection实际设置 |
| Reranker型号/revision、截断和启用条件 | 本批请求明确关闭；上次debug确认未rerank，实际部署模型未知 |
| 检索策略、相似度算法和分数含义 | 请求dense、关闭BM25/Fusion/Sub-question、radius0；实际分数不当作与BGE同尺度 |
| 服务代码版本、配置版本、execution_profile含义 | health报告medical-prod-v1；配置路由401，不绕过认证，不把profile当代码版本 |
| 此Collection索引类型/metric、Embedding版本、更新时间与文段数量 | 20块原Smoke已入库；内部索引配置未确认，Full容量另议 |
| 允许的隧道使用范围、访问认证和后续稳定接入方式 | 18191仅监听127.0.0.1；同机其他用户可能访问，不视为用户隔离 |

不修改SSHD、iptables、路由或VPN。上述未知状态随本批保存，Full许可/第三方存储/删除等继续按原准备说明处理；小规模通过不自动放行Full。

**Full最新步骤见[准备说明](../../../../docs/benchmark实验记录/TempoMed/partner_rag_full_readiness.md)**：暂停逐篇版权复查，原成果不改；完整包默认锁定。源码客户端已支持单独确认文件、Full导入/检索及原task状态续查，未联网执行；历史v2包里的客户端不回写，Windows应另下载源码最新版。

2026-11-09：用户已在Windows完成真实Smoke，Linux完成回传检查。20条全部入库、0跳过；5题各20候选，100条ID/正文/分数/文章ID/章节/顺序均与原始响应及本地映射一致。char_ranges=[]在window_radius=0下可用，尚未测试窗口扩展。5个Query含A—E选项，与BGE r2实际首轮Query逐字一致；topk等于Smoke语料数，不能判断检索准确率。

回传原件在`artifacts/data/exports/partner_rag/tempomed/v2/smoke_results/`；复用export.py --restore得到`artifacts/runs/03_benchmark/tempomed/partner_smoke_20261109_01/setr_inputs.jsonl`。已恢复原XML位置并通过现有SetR消息构造，CPU只读tokenizer测得输入5655—5901 token，低于16384预算；未加载权重或用GPU。合作方source/source_name/cite_id为空，原来源从Linux映射恢复，不能冒称服务返回了完整来源。

Full仍禁止实际上传：11-09许可检查后，242篇可按明确条款准备，238篇需统一确认合作用途，77篇需逐篇复核（详见下表）；还需确认合作方存储和处理授权、模型/索引版本与容量。Full约90.34MB、35906块/721题，本地格式通过，不代表全量服务性能已测。表格上下文、7题显式年份差异提示及指南版本关系仍待复查，不自动改标签/删题。后续单轮比较需固定相同Query、语料和候选预算；不能直接把单轮成绩与r2四轮的差值归因于检索后端。包内README/manifest保留导出时状态，不回写历史包。

## Full许可证清单（2026-11-09）

新清单在`artifacts/data/derived/tempomed/license_audit_20261109_01/`，旧`upload_review.csv`及557篇正文未改。仅补查PMC官方前置元数据，单线程、间隔1.25秒，不重新下载全文。每篇保留原始声明、许可链接、PMC/DOI链接和本地来源。

| 清单/分类 | 数量 | 怎么处理 |
|---|---:|---|
| `license_audit.csv` | 557篇 | 全部文章；许可类型、证据、待确认原因和建议 |
| 可按条款准备 | 242篇 | 240篇CC BY＋2篇CC0；保留署名、许可版本及切块说明，不代表批准实际上传 |
| 集中确认用途 | 238篇 | NC/ND/SA条件已找到；先确认合作方用途、处理方式和对应版本条款，不自动放行 |
| `manual_review.csv` | 77篇 | 26篇自定义条款、6篇许可信息不一致、28篇第三方图表提示、17篇未找到明确再利用授权 |

旧304篇中238篇转为集中用途确认、66篇仍需逐篇看；原253篇另外发现11篇需逐篇看，因此人工清单共77篇。17篇NO-CC需确认其他适用依据或补充授权，不能仅凭NO-CC认定禁止使用；NC/ND也不自动判断允许上传。26篇自定义条款涉及COVID研究使用及期限，未自动判断仍有效。第三方提示是全文关键词筛查，需回看实际导出内容，不代表已确认侵权或穷尽所有额外权利。

复查入口为`license_audit.py`，仅用标准库，已有目录禁止覆盖；换新`--output`可从本地信息重新检查，`--online`才补查官方元数据。原API响应、时间和输入/输出SHA在同目录缓存与manifest保留。PMID/PMCID/题名557篇齐全，DOI551篇、出版商354篇；缺项留空，不猜填。CSV为UTF-8 BOM，便于Windows Excel打开。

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

## 原Smoke命令（已完成，留作参考）

确认20块来源可用于本次测试后连接企业VPN，无需额外Token。替换RAG服务地址，**不是Embedding API**。集合名带时间，必须以smk_tempomed_开头、_test结尾。

```powershell
$ragBaseUrl = "http://<合作方RAG地址>:<端口>"
$ragCollection = "smk_tempomed_v2_" + (Get-Date -Format "yyyyMMdd_HHmmss") + "_test"
py -3 windows_client.py import --data .\smoke --base-url $ragBaseUrl --collection $ragCollection --output .\smoke_results --execute
py -3 windows_client.py retrieve --data .\smoke --base-url $ragBaseUrl --collection $ragCollection --output .\smoke_results --execute
```

只有加--execute才联网。上传前先用检索请求确认新集合不存在（应404），存在则停止；导入后必须20条全部新增、0跳过。不使用合作方已有生产/开发集合，不自动重试上传；轮询超时也不自动重传。

请求显式关闭BM25、Rerank、Query Fusion、Sub-question；window_radius=0、debug=true，最多20候选，不设来源过滤。Full默认锁定，须先完成外部条件和本批用户确认；新命令见上方准备说明。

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
