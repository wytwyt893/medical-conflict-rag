# TreeRAG：Qwen3.8-27B本地准备

先复用旧4B的4条失败推荐行，检查27B能否把主题、患者条件与原文引用对应好；再决定是否继续106行及真正建树。原文、Prompt、Schema和严格校验器保持一致，换模型不等于已经解决语义问题。

| 项目 | 本轮结果 |
|---|---|
| 模型 | 官方`Qwen/Qwen3.8-27B`，固定revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0` |
| 权重 | 18片，共55,563,006,776字节，1,199个BF16张量；官方Hash及文件索引/头部通过 |
| 复用方式 | 读取`/data/setr_repro/models/Qwen3.8-27B`的权重；项目内建立独立版本目录，权重不重复下载，旧目录不修改 |
| 配套小文件 | 本地旧聊天模板/Tokenizer配置等与当前官方版本不同；项目内按固定revision补齐，保持严格Hash检查 |
| 项目模型目录 | `artifacts/models/qwen3_8_27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0/` |
| 独立环境 | `artifacts/envs/treerag_qwen38`，Transformers5.8.0、Torch2.8.0；原Baseline仍4.57.1 |
| 运行方式 | Tree任务离线按需加载，用完释放GPU；无常驻API服务 |
| 架构 | 官方名称3.8，但config沿用`qwen3_5`及`Qwen3_5ForConditionalGeneration`；这与官方配置一致 |
| 角色 | 仅Tree语义抽取；不用S2G LoRA，不替换Judge/SetR/Extractor/Reasoner |

官方来源：[模型卡](https://huggingface.co/Qwen/Qwen3.8-27B)、[固定配置](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json)。模型仓库保留Apache-2.0许可原文。推理只用推荐行文本，不加入图片、答案、审计期望标签或后续轮次。

本轮记录：`artifacts/runs/02_research/07_treerag_reproduction/qwen38_preparation_20261124_01/`。

- `asset_validation_02/asset_identity.json`：完整权重/配套文件校验。
- `staging.json`：哪些小文件补齐、哪些权重复用及原始文件身份。
- `native_compatibility.json`：仅CPU读取配置、原生模型类和Tokenizer，未加载权重。
- `requirements.lock.txt/pip_plan.json`：独立环境增加的9个小包及Hash，复用旧环境Torch，不升级旧环境。
- `smoke_plan/`：固定4条输入、原文来源、原始Prompt、原生Tokenizer计数及尚未批准的GPU计划。

初次检查保留在`asset_validation/`：旧配套文件与新revision不一致，不能直接声称原目录整包等同当前官方版本。另已修正Tokenizer大文件应使用LFS内容Hash的检查方式；没有放宽一致性要求或改写旧文件。

## 4条GPU小测（原批接口错误，修复批已完成）

修复批于11月24日北京时间16:28:36完成4/4次生成；Schema、ID及原文字面来源门控4/4，旧4B来源门控0/4。输入4891、输出595 Token，生成45.55秒，worker306.38秒，allocated/reserved峰值51.53/51.74GiB。无截断/OOM/超时，GPU释放，批准关闭。医学完整性未经人工确认，有限字段门控不等于医学准确率；不自动扩106行或接QA。

运行器目前只在终端打印权重读取，生成结果直接写JSONL，所以`run.log`最后停在`Loading weights`不能用来判断任务是否仍在加载。请检查`completion.json`、`failure.json`和逐条结果。修复批CPU验收、逐条对照及只读审核页位于`artifacts/runs/02_research/07_treerag_reproduction/qwen38_repair_20261124_01/cpu_finalization_01/`。

| 项目 | 范围 |
|---|---|
| 数据 | 旧T3-Lite完全相同4条推荐行，一次1行，共最多4次生成 |
| Prompt | 原文及校验器不变；模型原生聊天模板；首组建议关闭thinking，与原4B非思考设置对照 |
| 真实输入 | 1202、1218、1223、1248 Token |
| 资源 | GPU0/1任一严格空闲A10080GB，两次间隔30秒检查0MiB/0%/无进程 |
| 参数 | 单卡、batch1、BF16、SDPA、greedy、无量化/LoRA |
| 长度 | 输入8192/总上下文10240/输出512，每批总输出最多2048 |
| 时间 | 预计5—15分钟，整批含本批权重复查/加载硬限20分钟，生成每次180秒；等卡另计 |
| 显存 | 原始权重约51.75GiB，另需运行空间；短输入单卡80GB为待实测方案，峰值尚无实测值 |
| 边界 | 不调用API、BGE、重排器、SetR或QA；不训练，不扩到106行；关键失败停止，不自动重试 |

CPU准备（完整身份校验完成后才可运行）：

```bash
artifacts/envs/treerag_qwen38/bin/python -B \
  experiments/02_research/07_treerag_reproduction/qwen38_local/run_smoke.py \
  --run NEW_INDEPENDENT_RUN \
  --asset-receipt artifacts/runs/02_research/07_treerag_reproduction/qwen38_preparation_20261124_01/asset_validation_02/asset_identity.json
```

真实执行需要新批次明确批准，并绑定`smoke_plan/manifest.json`；默认`gpu_approval.json=false`。仅获批后在同一run上用`--execute`，不能沿用旧4B批准。所有原始输出、Token、耗时、显存、逐行来源错误保留；来源门控通过不等于医学准确，未人审的医学指标仍NA。

11月24日用户明确批准该4次方案，已在独立tmux `tree_qwen38_smoke_20261124_01`启动；仅此批smoke_plan的批准为true，静态模板保持默认关闭。查看启动/权重加载日志：

```bash
tail -n 40 -F artifacts/tmux/tree_qwen38_smoke_20261124_01/run.log
```

逐次原始输出和结果写入`smoke_plan/gpu_run_01/{model_calls,per_unit_results}.jsonl`，最终看`completion.json`或`failure.json`。任务停止后批准关闭，不自动衔接106行。

### 修复后的当前批次

原批已因Transformers5.8不支持`use_model_defaults`停止：1次调用尝试、0输出Token、后3条未执行，原批准已关闭。权重加载成功，无OOM；此时没有可评价的27B语义结果。修复仅限Tree后端的接口参数，显式greedy等原设置保留；真实5.8配置校验及995项CPU检查通过，不影响旧4B/Llama后端。

用户已单独批准原4条重跑。当前run为`artifacts/runs/02_research/07_treerag_reproduction/qwen38_repair_20261124_01/smoke_plan/`，同数据/Prompt/模型/预算、新代码快照；旧运行保留。看当前日志：

```bash
tail -n 40 -F artifacts/tmux/tree_qwen38_repair_20261124_01/run.log
```

本批结果仍在当前run的`gpu_run_01/`，不得将旧失败目录当作新进度。当前也是最多4次，不追加106行、检索或QA。

当前合作方Full建库继续在原tmux运行。27B模型和后续Llama问答需要分卡或错峰；本轮没有自动占卡，也不自动扩大Tree开发。

## 原小库106条：复用4条，另跑102条（已完成，批准关闭）

102次在11月24日17:51完成，新增96通过/6拒收，合并原4条为100通过/6拒收；无截断/OOM/超时，批准关闭、GPU释放，不要重启本批。CPU复核入口`review_rows.py`不修改原输出、标签、引用或接受决定，定位6条主题字面变体误拒收及3条可表达条件的遗漏候选；规则来源支持不等于医学准确或完整。

复核结果在本run的`cpu_review_01/`：只读`review.html`展示全部106条及28条重点样本，`unit_review.jsonl`保留原错因、准确原句与XML/Chunk定位。53组等价原文52组标签一致、1组有风险标签差异；采样是诊断覆盖而非随机估计，human_verified=false、医学指标NA。没有新的GPU/模型/API调用，没有重跑6条或建索引。复现CPU检查时请指定新的独立输出目录，避免覆盖既有页面：

```bash
artifacts/envs/treerag_qwen38/bin/python -B experiments/02_research/07_treerag_reproduction/qwen38_local/review_rows.py --run artifacts/runs/02_research/07_treerag_reproduction/qwen38_rows_20261124_03 --output artifacts/runs/02_research/07_treerag_reproduction/qwen38_rows_20261124_03/cpu_review_new
```

11月24日17:26用户明确批准这102条GPU抽取，批准绑定正式包manifest及scope/call_limit，已启动tmux `tree_qwen38_rows_20261124_01`。先做两次30秒空卡检查与资产校验再生成，启动不等于通过；结束或关键错误停止后关闭本批批准，不自动衔接下一阶段。查看当前逐条日志：

```bash
tail -n 40 -F artifacts/tmux/tree_qwen38_rows_20261124_01/run.log
```

用户同意继续小库完整抽取。独立`run_rows.py`复用本目录Backend及原T3-Lite的messages/schema/parse，不修改旧四条运行器，不换模型/Prompt/校验器。正式CPU包：`artifacts/runs/02_research/07_treerag_reproduction/qwen38_rows_20261124_03/`；01/02为更早的CPU草稿，保留但不执行。全仓1008项CPU检查及独立27B环境20项专项检查通过；包含模拟102次循环/截断继续/超时立即停止/106行账本的检查，均非真实生成。发现并修复不同实验同名run_smoke模块的缓存冲突，使用完整包名导入，不修改原四条运行器。

- 原106条推荐行来自两篇文献（76＋30），保留106个位置身份及53组等价正文；不合并重复位置，不加入4条图注。
- 原4条完整Prompt、来源、模型参数及原始生成重新走原Parser/Validator通过，直接复用；剩102条一次一行。`initial_ledger.jsonl`明确区分4条复用与102条未执行。
- 2346个原Chunk片段及3074个行级上下文来源片段检查通过；100份历史文件Hash不变。实际新增输入128819 Token，单条1200—1577，不截断原文。
- 字段有限：未在Schema中表达的医学事实仍保留原文。空数组、未输出字段及字面遗漏候选不能解释成临床不适用，也不是人工Gold。

| 本批已批准GPU预算 | 设置 |
|---|---|
| 新增调用 | 102次、一次1行；旧4条不重跑，最终账本覆盖106条 |
| 模型与卡 | 固定原Qwen3.8-27B BF16、无LoRA、关闭thinking；GPU0/1任一严格空闲A10080GB、两次30秒归零检查 |
| 推理 | batch1、SDPA、greedy；输入8192／上下文10240／输出512，总输出≤52224 |
| 用时与显存 | 估20—40分钟，整批含权重检查/加载硬限60分钟，单次180秒；旧4条实测reserved峰值51.74GiB，不保证所有行完全相同 |
| 普通错误 | 格式、字段无原文支持、输出截断逐行保存并继续；不补字段、改引用、重试或重写原始输出 |
| 关键错误 | OOM、超时、设备、来源/模型身份及I/O故障停止，不自动重启 |
| 结束边界 | 仅抽取和逐条校验；不编码、建索引、检索、API、SetR/QA、训练或自动衔接 |

CPU复查（不加载模型权重，不访问GPU/API）：

```bash
artifacts/envs/treerag_qwen38/bin/python -B experiments/02_research/07_treerag_reproduction/qwen38_local/run_rows.py --run artifacts/runs/02_research/07_treerag_reproduction/qwen38_rows_20261124_03 --check
```

执行入口为上条命令将`--check`替换为`--execute`；本批已登记独立批准，旧4次批准没有沿用。默认批准false时会在GPU探测/加载前拒绝。运行时逐条打印进度，并保存`progress.json`、`model_calls.jsonl`、`per_unit_results.jsonl`、`final_ledger_106.jsonl`；失败调用与未执行行分开保留。`artifacts/tmux/tree_qwen38_rows_20261124_01/start.sh`本批已挂tmux，不要重复启动。
