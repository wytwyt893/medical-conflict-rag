# Llama下游模型对照准备

当前优先：**合作方Retriever → 原SetR → 原版Llama3-8B Extractor → 原Qwen4B Judge → Llama Reasoner**。
对应历史G2、新称G1；本轮不加载S2G LoRA。代码复用旧医学Prompt、原句编号、引用解析、来源信息和完整Gap循环。替换两个角色是一次“下游模型组合”对照，不能单独归因于Extractor或Reasoner。

| 内容 | 位置/状态 |
|---|---|
| Llama下载与Hash | `download_model.py`锁定13文件；当前`download_parallel.py`最多4路续传，不重下original格式的另一套16GB权重 |
| 模型位置 | `artifacts/models/llama3_8b_instruct/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2/`；13文件共16.07GB已下载，`DOWNLOAD.json`及CPU全检均通过 |
| 模型CPU检查 | 下载04及观察器均正常退出：13文件Hash/291张量/8030261248参数/BF16/8192上下文及Tokenizer通过，未加载生成模型或使用GPU；旧网络失败记录保留 |
| 独立接口 | `ports.py`：Llama只处理提取/回答，原Qwen Judge保留`pipeline_json`，SetR独立；未获GPU批次批准不能加载 |
| 本轮配置 | `partner_llama.toml`；GPU/API均false，8K预算是待确认草案 |
| 真实输入CPU检查 | `artifacts/runs/02_research/19_llama_downstream_ablation/interface_20261123_02/`，15题73份请求；Judge原消息保持不变，未生成新答案 |
| 三套公开数据 | `experiments/03_benchmark/common/prepare_s2g_data.py`及`s2g_sources.json`；raw按数据集/revision，derived按数据集/s2g_v1_20261123 |

**8K是实际限制。** Llama3的输入＋输出总长只有8192，当前草案输入7168、输出1024。原医学G2各前5题：Tempo提取2/10次超限，Health提取7/8次、回答1/5次超限，Med提取0/11、回答0/5。它们是历史请求测长，不是新Llama成绩；新生成后长度仍可能变化。暂不截断、删除证据或自动拆批。建议先做MedEvidence短输入技术Smoke，再确认长输入策略。公平效果比较需补同输入/预算的Qwen控制，不能直接把旧32K/48K成绩作为纯权重对照。

CPU检查结果：全仓950项通过；13文件Hash、BF16分片及真实Tokenizer的BOS/EOT、聊天模板/无双BOS均通过。CPU模拟只证明角色路由/原接口能衔接，不证明Llama输出质量或完整GPU Pipeline已跑通。完整核验记录：`artifacts/runs/02_research/19_llama_downstream_ablation/model_download_20261123_04/model_validation.json`。

历史模型02/03及数据下载中的网络失败记录保留。最终下载与CPU核验均已完成，不恢复旧下载进程，不把旧partial当完整资产。

三套数据均已准备完成，目录为`artifacts/data/derived/<dataset>/s2g_v1_20261123/`：

| 数据集目录 | 开发集题数 | 检索语料段数 |
|---|---:|---:|
| hotpotqa | 7405 | 5233329 |
| 2wikimultihopqa | 12576 | 398354 |
| triviaqa | 7993 | 1207801 |

实际所有split的Query字段白名单、题目/标签逐条ID对应及开发集前1000个唯一ID检查通过。三套train/dev ID与规范化题面均不重合；这不代表已排除SetR历史训练污染。2Wiki train/test有1条相同题面、test无答案；Hotpot保留94条原有空正文，1条Supporting Fact无法定位，均不自动修标签或删数据。尚未建检索索引、上传合作方新库或运行公开QA评测。

数据目录内`queries/`仅含问题ID、原题、数据集和split；`offline/`保留答案、别名、Supporting Facts和官方CSV，不能传给推理/检索。`corpus.jsonl`是对所有题统一开放的语料；不按题目关联文档筛库。开发评测先保存源顺序前1000个唯一ID，未运行评测。

本轮继续本地CPU建库准备；GPU、合作方多跳语料上传/建库、正式评测均另行明确。合作方全库容量/英语索引/调用限制尚未确认。当前是受控Qwen-Judge适配路线，不是完整官方Llama-Judge复现。

## 当前优先：三库的本地建库准备

本批CPU导出已全部结束，日志：`artifacts/tmux/s2g_partner_export_20261123_01/run.log`。六包、60处真实来源及15份模拟返回→SetR构造均通过，正式验收为`artifacts/runs/03_benchmark/common/s2g_partner_20261123_01/cpu_acceptance_repair_01/acceptance.json`。最初自动检查把Trivia三道题内的Unicode分隔符误当JSONL换行，失败原件保留；仅修读取器，未重导或修改原文。导出及观察进程均已结束，不启动GPU/API。

共6,839,484段。公共脚本为`experiments/03_benchmark/common/prepare_s2g_partner.py`；各Benchmark的`ablation_plan.toml`登记首轮合作方＋SetR＋原Qwen Judge＋Llama下游方案，**只是计划，不是可执行QA配置**。公开QA需要开放答案/EM/F1运行入口，不能套旧医学分类标签；真实在线QA尚未验收。

正式评分前还要锁定答案别名口径：Trivia离线labels保留全部答案别名，官方S2G CSV只保留其原转换口径；不能混用两者的F1称作完全相同评测。原有SetR训练数据是否与这些开发题重合也尚待核对，train/dev本身无重合不等于已排除模型训练污染。

```text
artifacts/data/exports/partner_rag/s2g_v1_20261123/
  hotpotqa/                 # 另两库为2wikimultihopqa、triviaqa
    preparation.json
    smoke/                 # 20段＋5题；只检验接口，不能测准确率
    full/
      chunks/part-00000.jsonl ...  # 每片最多10万段，保持源顺序
      catalog.sqlite             # CPU查ID/原文位置；不是Embedding索引
      queries.jsonl              # 全部开发集原题，不含答案
      eval_first1000_queries.jsonl
      import_queue.jsonl         # 分片次序/Hash/数量；execute=false
      manifest.json
```

合作方字段仅使用已核对的`chunk_id/document_id/section_path/char_ranges/content`；`embedding_text`不重复保存，按接口文档回退到`content`。ID保留原语料ID，`document_id`当前也是语料段ID，不冒称已确认Wikipedia整篇文章身份。标题另保留在`section_path`，可见文本统一为**原标题＋换行＋原正文**，正文逐字不改，不重新切块。后续BGE控制也必须用同一表示，不能悄悄使用只有正文的另一套输入。

本地catalog保留每条源文件行号/字节位置、正文在可见文本中的字符位置及Hash。2Wiki/Trivia的更早来源信息仍可由原派生目录`corpus_sources.jsonl`追溯（已绑定Hash，记录首个去重来源，不代表所有问题与文档的关系）。服务端`char_ranges=[]`，不编造整篇文章偏移。合作方返回结果复用原`windows_client.normalize`，通过磁盘查询原文，不将数百万条全文读入内存；`normalize_response()`可生成真实项目`Candidate/SourceRef`并通过原`build_setr_messages()`接口。

Hotpot的94条空正文按原ID保留为“仅有原标题”，本地明确`body_empty=true`，不算有正文支持；Full上传前需确认该处理。三库均不额外去重或按题目关联来源筛库。Smoke按语料源顺序均匀选20段、开发集前5题，完全不读取Gold；因此它们可能不含答题证据。

本地检查（无网络/模型/GPU）：

```bash
artifacts/envs/inference/bin/python -B experiments/03_benchmark/common/prepare_s2g_partner.py check \
  --bundle artifacts/data/exports/partner_rag/s2g_v1_20261123/hotpotqa/full
```

替换数据集目录可检查另两库。重新导出必须指定**新的**版本目录，旧目录存在即拒绝覆盖：

```bash
artifacts/envs/inference/bin/python -B experiments/03_benchmark/common/prepare_s2g_partner.py export \
  --dataset all --output-root artifacts/data/exports/partner_rag/s2g_NEW_VERSION
```

原有TempoMed专用Windows `check_package/import_collection`把数量和包版本写死，**不能直接拿来上传这三套新包**。新增共用`s2g_partner_service.py`，复用原请求/返回核对函数：首片要求全新独立Collection，后续同Collection顺序导入；逐片成功及计数一致后才进入下一片。断线后先查已有task；上传回执丢失则停止、向合作方对账，不自动重传。本次仅CPU模拟，实际上传0次。

实际尚未向Milvus写入、计算新向量或运行GPU。1024维float32的纯向量粗估合计28.01GB，另需正文、索引、备份等空间；不能据此承诺服务能容纳。下一需确认容量、英文检索/Embedding版本与截断限制、上传授权及数据保留/删除方式，再申请少量检索和GPU Smoke。正式Full与QA均未获批。

## 给文字答案算分、检查Llama能装下多少资料

“给文字答案算分”就是模型回答人名、地点或年份后，由CPU按公开规则与标准答案比对。EM看规范化后是否完全匹配；F1看答案词的重合，允许部分分。例如标准`New York City`、输出`New York`，EM=0、F1=0.8。它不是语义裁判模型，原Qwen Judge继续只判断证据是否充分。新增`common/score_open_qa.py`复用锁定S2G的纯评分函数；重复/未知ID拒绝，未答、报错、无效、弃答都留在分母，不改写模型原答案。

后续真实预测文件每行格式为`{"question_id":"...","status":"ok","answer":"..."}`；其他状态为`invalid/error/abstain`。真实预测尚未产生，下面是将来保存后可运行的命令：

```bash
artifacts/envs/inference/bin/python -B experiments/03_benchmark/common/score_open_qa.py \
  --derived artifacts/data/derived/hotpotqa/s2g_v1_20261123 \
  --predictions PATH_TO_REAL_PREDICTIONS.jsonl \
  --expected-ids artifacts/data/derived/hotpotqa/s2g_v1_20261123/eval_first1000_ids.json \
  --answer-policy s2g_csv --output artifacts/runs/03_benchmark/hotpotqa/NEW_SCORE_RUN
```

`s2g_csv`沿用官方S2G单答案CSV；`benchmark_aliases`用独立labels中的全部别名，必须明确选择，不自动切换。前1000题文件只界定评分对象，不授权运行1000题。两臂必须用同一评分口径。

“检查8K”是数**完整提示词＋题目＋证据＋答案预留**，不是只数正文。草案输入≤7168、输出≤1024，总长≤8192；Token不是字数，原版Llama不能只改配置就扩长。`check_public_budget.py`仅加载Tokenizer，90份固定真实原文组合完成CPU计数；包括6段普通组合、偏长组合、全库按字符找的极长组合。它们不是实际Retriever/SetR结果，Reasoner暂用全部原句作压力输入，不冒充Extractor输出。极长组合确实超限；真实QA需检查提取后的输入，再决定是否分批，当前不截断、不拆批或扩大预算。

记录：`artifacts/runs/02_research/19_llama_downstream_ablation/public_budget_20261123_01/{measured_requests.jsonl,budget_check.json}`。三库各两套离线参考文件均已真实读取并核对7405/12576/7993条；原CSV附带的Trivia长文档超过默认128KiB字段限制，评分读取器临时提高本进程CSV限额并恢复，仍只取ID/答案，不取正文作为评分标签。专项19项CPU检查通过；全仓日志在cpu_acceptance_repair_01/final_tests_02.log。没有新模型答案、GPU、API或正式QA成绩。

## 上传和5题文字问答脚本（CPU准备完成，未实际执行）

| 步骤 | 脚本做什么 | 当前状态 |
|---|---|---|
| 少量接口检查 | 独立Smoke库导入20段、查建库任务、检索5题，保存原响应和原文映射 | 11月24日Hotpot真实接口通过：20段全入库、5题各6段，共30候选逐字/ID/来源/分数/顺序及SetR输入通过；另外两库未实测 |
| Full建库 | 每次一片；成功且inserted=预期、skipped=0才继续；中断后按task查询 | 三库共70片；容量、英文设置/版本/截断、上传范围及保留/删除仍待确认 |
| 5题完整问答 | 在线检索→原SetR→Llama提取→原Qwen Judge→Llama文字回答，最多4轮 | 独立运行器已补；GPU/API均未批准，无真实模型答案 |
| 离线算分 | 预测按ID接EM/F1，错误/无效题不丢分母 | CPU可运行；不在推理时读取Gold |

5题计划在`artifacts/runs/03_benchmark/<dataset>/public_llama_5qa_preparation_20261123_03/`，含`plan.json/expected_ids.json/gpu_approval.json`。对应上传计划为`partner_{smoke,full}_service_preparation_20261123_02/`。这些准备计划批准均false；其中`offline.invalid`是CPU占位地址，不能拿它执行。实际地址只从`PARTNER_RAG_BASE_URL`读取，不回退到写死的内网地址。

Hotpot真实接口记录为`artifacts/runs/03_benchmark/hotpotqa/partner_interface_smoke_20261124_02/`：`acceptance.json`、`cpu_postflight.json`、`session/raw_responses.jsonl`、`retrieval/retrieval_results.jsonl`、`setr_inputs.jsonl`。小库请求共10次，约33秒含轮询等待；检索均0.325秒，不外推全库速度或准确率。服务的`char_ranges`以字符串`"[]"`返回，原Adapter已严格解析并核对空数组。已关闭本批批准并停止，未跑GPU/完整QA、未删除测试库，也未上传Full。

下面先以Hotpot说明命令，另两库替换数据集名即可。**先准备不发请求**；实际Base URL设定后用新目录重新准备，将确切地址/Collection/文件Hash绑定到本批批准。批准记录在用户确认范围后登记，不要仅为通过开关自行改true。

```bash
artifacts/envs/inference/bin/python -B experiments/03_benchmark/common/s2g_partner_service.py prepare \
  --bundle artifacts/data/exports/partner_rag/s2g_v1_20261123/hotpotqa/smoke \
  --collection smk_s2g_hotpotqa_smoke_NEW_test \
  --output artifacts/runs/03_benchmark/hotpotqa/NEW_SERVICE_PLAN
```

以下命令**仅在另获本批上传/API授权后**使用；`APPROVED_API.json`需匹配上面的包、地址、Collection及操作上限。`import-all`顺序处理，不并发建库；`import-next`只处理下一片；Full库必须先完整导入，不能在部分库上报正式分数。

```bash
artifacts/envs/inference/bin/python -B experiments/03_benchmark/common/s2g_partner_service.py import-next \
  --bundle artifacts/data/exports/partner_rag/s2g_v1_20261123/hotpotqa/smoke \
  --collection smk_s2g_hotpotqa_smoke_NEW_test \
  --output artifacts/runs/03_benchmark/hotpotqa/NEW_IMPORT_SESSION \
  --approval APPROVED_API.json --execute
```

查进度使用同包/Collection/会话目录：把`import-next`换成`status --shard-index 0 --task-id TASK_ID`；只允许查该会话已记录的task，不重新上传。检索用`retrieve --query-id QUERY_ID`，可重复指定Query ID，但每个ID只列一次；完整原始响应在会话的`raw_responses.jsonl`，规范化候选在`retrieval/retrieval_results.jsonl`。所有检索显式Top6、dense、无BM25/重排/融合/子问题、window0/debugtrue；保留服务返回的分数和排序，按ID＋原文匹配而非数组下标。

CPU准备5题问答（不加载权重）：

```bash
artifacts/envs/inference/bin/python -B experiments/02_research/19_llama_downstream_ablation/run_public_qa.py \
  --bundle artifacts/data/exports/partner_rag/s2g_v1_20261123/hotpotqa/full \
  --output artifacts/runs/03_benchmark/hotpotqa/NEW_5QA_PLAN
```

未来另获5题GPU/API批准后，在上条命令的同一`--output`上加：
`--execute --gpu-approval APPROVED_GPU.json --api-approval APPROVED_API.json --session COMPLETED_IMPORT_SESSION --collection NEW_COLLECTION`。实际执行前检查完整入库凭据、模型Hash、固定题目和代码身份，再检查单卡严格空闲两次、间隔30秒；单卡batch1/BF16/SDPA/greedy，最多20次检索/65次生成，QA活动时限30分钟，均为待批准草案。Llama输入7168/总长8192/输出1024，超限记无效，不静默删句；普通格式异常保留继续，关键错误停止、不自动重启。

问答结果写`execution/{predictions,traces,model_calls,judge_calls,generation_attempts}.jsonl`及完整检索记录；无标准答案进入运行器。评分命令用本计划的`expected_ids.json`，不要用1000题名单去评分5题。当前只准备5题，不自动扩到1000题/全量。这是受控适配，不是官方Llama Judge的S2G复现；真正的Qwen/Llama收益仍需同题、同预算配对实测。

## 11月24日：全量建库与5题GPU Smoke的本地准备

用户已确定：**等Hotpot全库建好，再跑5题GPU问答；不在20段小库上运行这次GPU Smoke。** 合作方容量和设置尚未确认，本轮只准备本地文件。没有上传Full、调用API或加载GPU模型。

| 项目 | 已核对的规模/设置 |
|---|---|
| Hotpot全库 | 5,233,329段；不重新切块、不删减 |
| 上传文件 | 53片，共2.143GB；前52片各10万段，末片33,329段；最大一片48.85MB |
| 预计原始向量 | 如为1024维float32，约21.44GB；另需正文、索引、副本、备份等空间 |
| 原文边界 | 最长可见文段8,276字符；94段只有标题，保留原ID，不能冒充正文证据 |
| 导入顺序 | 同一新独立Collection，每次1片；计数完全一致、skipped=0才继续；断线后查原task，不自动重传 |
| 问答范围 | 固定开发集前5个唯一ID，完整53片入库后才能执行；不自动扩到1,000题 |
| 模型 | 原SetR602、原Qwen Judge无LoRA；Llama3-8B只做Extractor和Reasoner |
| 待批准GPU草案 | 单张空闲A10080GB、batch1/BF16/SDPA/greedy，最多4轮/Top6、20次检索/65次生成，预计活动5—20分钟、硬限30分钟；加载和等卡另计，尚未实测 |
| 输入/总上下文/输出 | SetR 16384/20480/4096；Judge 32768/36864/1024；Llama提取/回答7168/8192/1024；超限不自动截断 |

正式本地准备目录：`artifacts/runs/03_benchmark/hotpotqa/partner_full_readiness_20261124_02/`。

```text
import_plan/approval_template.json  # 实际地址/新集合/包Hash已绑定，批准false
upload_queue.jsonl                 # 53片顺序、数量、Hash；execute=false
qa_plan/plan.json                  # Full库＋固定5题＋模型/代码/预算
qa_plan/expected_ids.json
qa_plan/gpu_approval.json           # false
pending_confirmations.json         # 未知项保持null
local_acceptance.json              # 数据包Hash、35份模型文件重新核对通过
final_validation.json              # 队列总数/末片/5题/关闭开关检查通过
```

01目录保留一次CPU状态名检查错误；数据与模型没有变化，正式准备使用02。已有逐行原文/偏移验证仍按相同包Hash复用；本次重新核对包文件Hash及35份SetR/Qwen/Llama文件，没有重复下载。原Baseline和成功的20段接口测试均不改动。

可以直接发给合作方的确认清单：

1. 我们拟新增一个研究测试库：523万段、上传文件约2.14GB，原始向量约21.44GB，另需索引/副本。是否有足够容量并允许进行这批建库？建议在哪个时段执行？
2. 线上实际Embedding模型、版本、维数及索引设置是什么？英文Query是否有额外前缀/模板？文段最长支持多少Token、超长如何截断？希望把这些设置固定并留档。
3. 我们计划每片10万段、最大约49MB、客户端串行导入。是否有文件/字段长度、速率或调用次数限制？任务可运行多久、状态保留多久、服务重启后如何查询和恢复？
4. 测试库保存多久、如何完整删除，是否需要你们协助？正文/向量是否还会保留在备份或日志中？
5. 有94段仅有原始标题，另有`char_ranges=[]`。我们保留它们及原ID、窗口扩展关闭；服务是否支持这套处理？

回复未到时不将这些事项填成已确认。20段导入耗时含固定开销，不能按比例估算523万段的建库时间；用首片真实耗时更新估计。上面是初始准备状态；本批后续执行授权见下节。

## 11月24日：按用户决定暂缓外部确认，启动Hotpot全库

用户明确要求参考历史G1/G2的合作方库方式，来不及逐项询问，继续执行。本批记录为`external_confirmation_policy=user_deferred_for_this_batch`，**不是把容量、模型版本等字段改成已确认**。未知项仍为false/null；其他未获得这种明确授权的Full任务继续按默认检查拦截。

本批：`artifacts/runs/03_benchmark/hotpotqa/partner_full_import_20261124_01/`。新独立Full集合；原53片523万段不变，上传`content=原标题＋原正文`，不含答案、Explanation或题目来源提示。请求Embedding模型名沿用`qwen3-embedding-0.6B`，实际服务/索引Revision仍未知。本批保留94个仅标题条目，不计为正文证据。988项CPU回归通过，代码快照与具体批准均在该run。

客户端一次仅导入1片，每60秒查询任务；单片最长等待6小时、整批硬限48小时、最多3200次HTTP。上传请求超时600秒，状态/检索120秒。成功计数必须等于该片行数且skipped=0；未知上传结果、任务失败、超时、断连、写盘或身份变化均停止，不自动重传/重启。该时限是停止边界，尚不是全量耗时估计。

完整入库后自动执行5次Top6检索检查并保存原响应、原文映射和SetR输入；不调用模型。重排、Query Fusion、Sub-question、BM25关闭，window0/debugtrue。5题GPU计划已刷新到本run的`qa_plan/`，批准仍false，**不自动占卡或衔接全量QA**；先完成53片再确定GPU批次。

tmux：`s2g_hotpot_full_import_20261124_01`，socket/PID/log位于同名`artifacts/tmux/`目录。看当前进度：

```bash
tail -n 60 -F artifacts/tmux/s2g_hotpot_full_import_20261124_01/run.log
```

详细原始记录在run的`session/{events,raw_responses}.jsonl`，状态在`status.json`；最终以`completion.json`及53片成功凭据为准，启动日志不能当作全库完成。

## 11月25日：BGE＋原Judge＋Llama3.1医学Smoke准备

用户指定GPU0运行Tree32题补跑，GPU1先准备原BGE路线的三套医学Smoke。原版Llama3的8K会挡住不少真实输入；按用户允许替换长上下文8B的方向，独立准备**Llama-3.1-8B-Instruct**，原Llama3资产、8K入口和公开多跳计划均不改。

组合：**原BGE-M3 → 原SetR602 → Llama3.1提取 → 原Qwen4B Judge → Llama3.1回答**。无Tree、额外重排器、合作方API或LoRA。只换两项下游模型，完整Gap、来源和4轮/Top20沿用原配置。医学问题仍分别为选择题/yes-no/固定效果类别，不套用公开多跳文字问答的EM/F1。

| 项目 | 配置与边界 |
|---|---|
| 样本 | TempoMed/Health/Med各取原模型输入顺序前5题，共15题；Tempo仅shuffle_1，不看历史对错选题 |
| 原语料与索引 | 557篇35906块、1840篇12905块、329篇2709块；复用原BGE向量，不重建库 |
| SetR | 输入16384/上下文20480/输出4096，原提示词和Parser，不沿用Tree修复说明或惩罚 |
| 提取/Judge | Tempo及Med32768/36864/1024；Health49152/53248/1024 |
| 回答 | Tempo及Med16384/20480/1024；Health32768/36864/1024 |
| Llama3.1 | 本地已有文件，只读引用；Meta官方revision `0e9e39f249a16976918f6564b8830bc894c89659`，12个推理/许可文件全Hash、291张量/BF16核验通过，原生131072；不代表HF账号已获访问权限 |
| GPU计划 | GPU1单A10080GB，QA batch1/BF16/SDPA/greedy，严格空闲两次30秒及加载前复查；最多60检索/195生成，无API |
| 时间与失败 | 待实测，粗估30—90分钟，含加载硬3小时/单操作600秒；普通异常留存继续，关键错误停止，无自动重试或Full |
| 当前状态 | CPU准备，GPU开关false。不能沿用Tree补跑批准，也不自动跑其他组/全量 |

原Llama3的8K测长见`artifacts/runs/02_research/19_llama_downstream_ablation/medical_context_audit_20261125_01/`：冻结G1/G2/G3每库前5题，共45题137次下游调用，按实际Llama3模板、预留1024输出后，分别17/48、10/44、9/45次输入超过7168；涉及18题。只是固定小样本的历史输入容量检查，不是Llama预测或全量超限率；未来模型输出会改变后续输入。

长上下文资产收据：`llama31_validation_20261125_01/model_validation.json`。新Smoke配置`bge_medical_smoke.toml`，计划目录`bge_medical_llama31_smoke_20261125_02/`，以下命令只读CPU检查：

```bash
artifacts/envs/inference/bin/python -B experiments/02_research/19_llama_downstream_ablation/run_medical_smoke.py \
  --run artifacts/runs/02_research/19_llama_downstream_ablation/bge_medical_llama31_smoke_20261125_02 --check
```

正式执行须另获GPU1本批批准，再绑定plan Hash和题单，使用同命令的`--execute`。运行日志保留完整模型输入/原始输出、候选Query与顺序分数、逐轮Trace、Judge路由、Token/延迟和allocated/reserved显存。全部推理完成后才读标签算分，不回填旧答案。

比较口径：这是**Llama3.1替换下游**的独立消融，不能称原S2G Llama3精确复现，也不能把新旧差异只归因于上下文变大。医学比较可沿用旧Qwen各角色预算；若另研究纯长度效应，需要同一个模型在两种预算下配对。医学Smoke的15题成绩只能检验链路，不证明全量收益。

CPU草稿01保留：之后检查修正了显存记录对BGE私有`_torch`属性的访问，正式使用02；没有因此启动过模型或GPU，旧数据和模型未变。
