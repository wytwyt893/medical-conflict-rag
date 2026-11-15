# TempoMed × 合作方RAG：Full准备与执行顺序

## 当前：2026-11-12改为与BGE r2相同的四轮对照

完整库同5题单轮Smoke已完成：5/5正确，100条候选与47句证据位置/引用检查通过，无长度/格式/OOM异常；只说明能跑通。用户现决定**全量按冻结BGE r2最多4轮运行**；以下新配置为当前入口，后文单轮配置保留为历史方案。原Baseline与旧结果不改。

| 材料 | 当前入口 / 内容 |
|---|---|
| 合作方四轮全量 | `experiments/03_benchmark/tempomed/partner_rag/partner_multiturn_full.toml`：721题shuffle_1、35,906块、最多4轮/Top20、A策略 |
| 同口径BGE配置 | 同目录`bge_multiturn_full.toml`；复用原索引，保留r2原始成绩，不自动重跑 |
| 多组排队入口 | 同目录`run_multiturn.py`＋`multiturn_smoke.toml`；默认CPU，`--mode`选择组别；不自动从Smoke追加Full |
| 模型与长度 | 原SetR/Qwen、BF16/SDPA/greedy，问答batch=1；SetR/回答输入16K、上下文20K；提取/Judge输入32K、上下文36K；输出4096/其余1024 |
| 与r2对齐 | 原SetR提示＋严格解析，完整Gap至检索/SetR/提取、证据标注/来源/文档顺序不变；**不使用5题Smoke额外的精简输出提示和补空括号规则** |
| 批次边界 | GPU与API批准均默认关闭。`--wait-for-idle`仅在具体批次获批后使用；每30秒检查、连续两次空闲才启动，关键故障停止整批，不重试/降batch |

| Smoke组 | 数据 / 单双卡安排 | 检查什么 |
|---|---|---|
| `single` | 固定8题idx0/104/208/313/416/521/627/730；GPU0/1先空任选一张 | 完整四轮链路、单题/整批时间、异常；最多32次检索/104次生成 |
| `dual` | **同8题**，双卡各4题；均batch=1 | 实际分题加速，合并不丢题/重复；最多32次检索/104次生成 |
| `long` | r2四角色各2个最长正常真实输入，共8次；单卡 | SetR最长11,234、提取31,812、Judge30,240、回答15,745 token。无API；不截断，不把它当合作方未来输入上界 |
| `batch_single` | 同32条固定输入，batch=1/2/4/8各一遍；另4条预热；单卡 | 最多132个输出序列，速度、显存、格式和相对batch1的输出变化；**不是完整多轮QA并发** |
| `batch_dual` | 可选，两卡各重复上述固定输入组；默认suite不包含 | 排查同时用双卡是否相互影响；另批批准后才运行 |
| `full` | 721题双卡361＋360、每卡问答batch=1 | 正式四轮成绩；最多2,884次检索/9,373次生成，绝不自动接在Smoke后 |

默认`suite`依次运行single→dual→long→batch_single：最多64次retrieve、348个生成序列（包含预热），预计45—90分钟另计等卡/文件检查；尚未获得本批执行批准。单卡组等任一卡，双卡组等两卡；不会预占空卡，也不干预别人的任务。固定输入压力/批量测试不调用合作方、不读取标签；真正全量时间以single/dual的实测轮数与耗时估算，分开加载开销。

```bash
# 现在可运行：只做CPU数据、配置、索引身份与固定调用检查。
CUDA_VISIBLE_DEVICES='' artifacts/envs/inference/bin/python -B \
  experiments/03_benchmark/tempomed/partner_rag/run_multiturn.py

# 下列命令仅在这一批明确获批、并登记runtime和API请求范围后才可执行。
# suite不包含721题；full必须另批批准，使用新的run目录。
artifacts/envs/inference/bin/python -u -B \
  experiments/03_benchmark/tempomed/partner_rag/run_multiturn.py \
  --mode suite --wait-for-idle --execute \
  --run-dir artifacts/runs/03_benchmark/tempomed/<本批已批准run_id>
```

结果集中在本批目录：根`run.log/status.json/manifest.json`及各组`gpu0或gpu1/run.log`；完整问答保留候选/模型调用/Trace/预测，固定调用只留必需的`batches.jsonl`。原始API响应、来源位置、普通异常均保留；没有新增阅读用JSON总结。API确认文件为被Git忽略的`artifacts/cache/partner_rag/multiturn_approval.json`，当前approved=false，不借用以前5题的批准。服务版本仍因config401未知，VPN/隧道需持续在线；原许可记录继续保留。

---

以下为此前单轮准备过程与外部待确认事项，当前执行以文首四轮方案为准。

2026-11-10。**Full导入及5题检索检查完成**：16:42:05—16:46:17完成建库，任务`892ee721c671471f9cfc43d06e0ba1d8`最终succeeded，35,906条全部入库、0跳过、exit_code=0。后续经用户另批，同5题各返回20条，100条候选与原响应/原来源一致；SetR输入6017—8861 token，未超16K。未运行生成模型或721题评测。许可讨论按用户要求暂挂；旧CSV、原始正文和冻结BGE结果保留。

## 1 材料与当前状态

路径均相对项目根目录。

| 材料 | 位置 / 状态 |
|---|---|
| Full语料与问题 | `artifacts/data/exports/partner_rag/tempomed/v2/windows/full/`：557篇、35,906块、721道shuffle_1题；复用，不重新下载/切块 |
| 原来源映射 | 同级`../../linux_only/chunk_sources.jsonl`；原ID、PMID、章节和XML节点位置完整保留 |
| 上传、状态查询、离线检索 | `experiments/03_benchmark/tempomed/partner_rag/windows_client.py`；标准库，Windows/Linux通用 |
| 问答共用入口 | 同目录`run_online_pipeline.py`；复用原SetR、提取器、Judge、回答、Trace及评分 |
| 5题完整问答配置 | 同目录`full_pipeline_smoke.toml`；原5题、完整库、单轮，本批已按用户指令准备等待GPU0；不包含721题授权 |
| 合作方配置 | 同目录`partner_single_full.toml`；721题，单轮完整问答 |
| 同口径BGE配置 | 同目录`bge_single_full.toml`；同题、同下游、同空选规则，复用旧BGE索引 |
| 本批执行记录 | `artifacts/cache/partner_rag/full_approval.json`；本批仅批准import/status，不含retrieve/GPU；副本在运行目录approval.json |
| 本批导入运行 | `artifacts/runs/03_benchmark/tempomed/partner_full_import_20261110_01/`；run.log查看进度，raw_responses.jsonl留原始响应，结束写exit_code |
| 旧许可记录 | `artifacts/data/derived/tempomed/license_audit_20261109_01/`；保留，不重查、不覆盖 |

网络使用用户已有Windows VPN/SSH隧道：`http://127.0.0.1:18191`，脚本通过环境变量读取，不修改网络配置。

## 2 空集合怎么处理

| 原始输出 | 新版本处理 |
|---|---|
| `### Final Selection: []` | 原样接受，进入Judge；A策略保留此前累计证据 |
| 自然结束、最后一句明确“I will output/return an empty selection/list.”，但最终标题漏写`[]` | 只补空括号；Trace同时保留原始输出、解析用文本和处理原因 |
| 裸空标题但没有明确空选声明；字母/越界编号；多个冲突结果；输出被截断 | 保留异常，不猜编号、不当作空集合、不自动重试 |

不新增审查模型，不训练。SetR数字编号/精简分析提示保留，输出上限仍4096；这批不同时增加惩罚或输出长度。整理只影响新运行，不补写旧回答或修改旧评分。

## 3 两组怎么公平比较

| 项目 | 两组共同设置 |
|---|---|
| 数据 | 同557篇/35,906块，721道shuffle_1问题及可见A—E选项 |
| 标签隔离 | 正确答案、Explanation、每题新旧PMID名单不进入检索或模型；全部预测关闭后才评分 |
| 候选与轮次 | Top-K≤20；**max_turns=1**，仍执行SetR→提取→Judge→回答，不补检索 |
| 下游 | 原三轮SetR checkpoint-602、Qwen3-4B-Instruct-2507、来源说明及原文位置、文档顺序 |
| 生成 | BF16/SDPA/greedy、batch1；SetR/回答输入16384、上下文20480，提取/Judge32768/36864；输出SetR4096，其余1024 |
| 格式规则 | 两组都使用numeric_concise_v1＋explicit_empty_v1；原始输出和整理标记完整留存 |
| 合作方检索 | 关闭BM25、Rerank、Query Fusion、Sub-question，window_radius=0、debug=true；不设每题来源过滤 |
| BGE检索 | 复用`artifacts/indexes/tempomed_mcq_v1/bge_m3_bf16_20261106_01/`；不重建，不混入合作方向量 |
| 评分/异常 | 全721题保留分母，记录正确/错误/弃答/无效；普通逐题异常继续，身份/I/O/OOM/网络等关键错误停止，不自动重试 |

现有BGE r2是最多4轮，75.73%仅作背景。**新单轮合作方与新单轮BGE比较**；不能把它与四轮r2的差值直接归因于Retriever。多轮入口已由Smoke验证，本轮Full仍按既定单轮方案准备；修改轮次需新配置。

## 4 执行顺序

### 4.1 现在可做：本地检查，不联网、不用GPU

```bash
cd /data/wyt/medical_conflict_rag
artifacts/envs/inference/bin/python -B experiments/03_benchmark/tempomed/partner_rag/run_online_pipeline.py --config experiments/03_benchmark/tempomed/partner_rag/partner_single_full.toml
artifacts/envs/inference/bin/python -B experiments/03_benchmark/tempomed/partner_rag/run_online_pipeline.py --config experiments/03_benchmark/tempomed/partner_rag/bge_single_full.toml
```

检查完整数量、输入字段、原来源、文件SHA、与旧BGE索引的语料身份/顺序，以及两份配置是否只更换检索器。标准答案只检查文件SHA，不解释标签或发送给模型。

### 4.2 用户批准本批Full导入后，才执行上传

执行记录v2只绑定本批操作、数据SHA、地址、Collection和请求的Embedding型号；许可状态记录为deferred_by_user，不伪称已核查通过。本批import/status已登记用户批准并在tmux启动，**不要重复运行下面的import命令**。历史v1记录继续支持，不回写旧manifest/CSV。

```bash
export PARTNER_RAG_BASE_URL='http://127.0.0.1:18191'
export PARTNER_RAG_COLLECTION='smk_tempomed_full_v2_20261110_test'
artifacts/envs/inference/bin/python -B experiments/03_benchmark/tempomed/partner_rag/windows_client.py import --data artifacts/data/exports/partner_rag/tempomed/v2/windows/full --base-url "$PARTNER_RAG_BASE_URL" --collection "$PARTNER_RAG_COLLECTION" --embedding-model qwen3-embedding-0.6B --approval-file artifacts/cache/partner_rag/full_approval.json --output artifacts/runs/03_benchmark/tempomed/partner_full_import_20261110_01 --timeout 600 --wait-seconds 7200 --poll-seconds 5 --execute
```

先检查新集合不存在；不写生产/开发/旧Smoke集合。上传约90.34MB；须total=inserted=35906、skipped=0。建议在项目tmux执行；Windows VPN和SSH隧道需持续在线。任务超时或终端关闭，使用原task_id续查，**不要重新import**：

```bash
artifacts/envs/inference/bin/python -B experiments/03_benchmark/tempomed/partner_rag/windows_client.py status --data artifacts/data/exports/partner_rag/tempomed/v2/windows/full --base-url "$PARTNER_RAG_BASE_URL" --collection "$PARTNER_RAG_COLLECTION" --embedding-model qwen3-embedding-0.6B --approval-file artifacts/cache/partner_rag/full_approval.json --output artifacts/runs/03_benchmark/tempomed/partner_full_import_20261110_01 --task-id YOUR_TASK_ID --wait-seconds 7200 --poll-seconds 5 --execute
```

完整成功后停止追加导入日志；GPU问答会绑定该日志的SHA，并检查服务/集合/请求Embedding型号一致。临时上传文件清理与Milvus集合删除不同；脚本没有删除集合功能，不擅自清理。

### 4.3 入库完成并另批批准GPU/API范围后，才跑721题

两份TOML的GPU批准字段目前都为false。批准后登记对应run/config，在空卡上用项目tmux运行；两组分别执行，不自动串行启动另一组。

```bash
CUDA_VISIBLE_DEVICES=0 artifacts/envs/inference/bin/python -u -B experiments/03_benchmark/tempomed/partner_rag/run_online_pipeline.py --config experiments/03_benchmark/tempomed/partner_rag/partner_single_full.toml --execute --run-dir artifacts/runs/03_benchmark/tempomed/partner_single_full_20261110_01
```

```bash
CUDA_VISIBLE_DEVICES=0 artifacts/envs/inference/bin/python -u -B experiments/03_benchmark/tempomed/partner_rag/run_online_pipeline.py --config experiments/03_benchmark/tempomed/partner_rag/bge_single_full.toml --execute --run-dir artifacts/runs/03_benchmark/tempomed/bge_single_full_20261110_01
```

合作方最多721次实时检索；两组各最多2884次生成。真实耗时、显存和全库服务容量尚未测，不用20块Smoke外推承诺。当前准备的是逐题batch1、单卡入口；双卡分题和任何续跑需另行明确范围，不自动重试。

## 5 输出与还没确认的事

| 项目 | 说明 |
|---|---|
| 保存 | run.log、status（含最终评分）、manifest/源码快照、逐次model_calls、逐轮traces、逐题predictions；合作方另存原始API响应与映射候选，不另堆汇报JSON |
| 原文对应 | 按稳定ID恢复正文、Document ID、PMID及XML位置，不按数组下标拼接、不用生成摘要冒充原文 |
| 异常不中断全量 | 普通格式/空证据/逐题处理异常保留后继续，不丢题、不自动补答案；关键故障停止 |
| 服务信息 | config接口401，不绕过；实际Embedding修订版本/索引配置未知，不能用独立Embedding API的测量代替 |
| 全量服务 | 35,906条入库及5题请求通过；全721题限额、稳定性与问答耗时尚未测试，Collection删除/副本留存方式仍待合作方说明 |
| 已有证据 | 20块Smoke已证明服务器能够实时接上SetR/Qwen及多轮循环；它不用于评估检索或医学QA性能 |

完整建库及少量全库候选映射已确认，尚不代表问答效果通过。下一步准备同5题单轮完整问答，具体GPU/API批次另行确认，不自动开始正式评测。
