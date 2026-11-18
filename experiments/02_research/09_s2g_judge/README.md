# S2G Qwen Judge接入：CPU准备

这里只换“证据够不够、还缺什么”的Judge。原SetR、提取器、回答模型、语料和历史结果保留。**11-17 Health batch4显存不足后，用户明确直接跑三套全量，取消剩余及后续batch Smoke**。双卡、每卡QA batch1，TempoMed721→Health81→Med284，保持主QA预算，到Med全量结束停止。新结果根目录=`artifacts/runs/02_research/09_s2g_judge/partner_full_20261117_01/`，入口=`smoke.py --config <该目录>/full.toml --execute`，日志=`artifacts/tmux/s2g_judge_partner_full_20261117_01/run.log`；只含3个Full任务，没有batch任务。原失败Smoke/auto_full记录不改，不伪称已完成全部Smoke。下文全量待选及等待batch等文字是历史状态，已由此次明确批准覆盖；BGE留后续，不训练或上传。

```mermaid
flowchart LR
    R["BGE或合作方检索"] --> S["原SetR"] --> E["原Qwen提取器"] --> J["原始Qwen或独立LoRA Judge"]
    J -->|"不足：完整Gap进入下一轮"| R
    J -->|"充分或达到4轮"| A["原Qwen回答"]
```

## 1 材料和已确认范围

| 内容 | 位置 / 状态 |
|---|---|
| 适配和Judge路由 | `src/medical_conflict_rag/s2g_judge.py`；原模块不改，显式选用才生效 |
| 配置 / CPU检查 | 本目录`judge.toml`、`prepare.py` |
| 单/双卡、batch、压力Smoke | 本目录`smoke.py`、`smoke.toml`；三套Benchmark共用一份入口 |
| 当前四板块队列 | `workflow.py`、`workflow.toml`；子配置与结果放`workflow_20261116_01/` |
| 底座、adapter、训练工作区路径 | `configs/local.toml`：`models.qwen3_4b_instruct_2507`、`models.s2g_qwen_judge_adapter_epoch3`、`paths.s2g_finetune`；只读引用 |
| 当前adapter | `checkpoint/qwen_full_gpu1_20261116/adapter`；最终epoch3、564步，非选模后的“最佳”版本 |
| 已有开发评测 | 工作区`experiment/judge_greedy_20261116/{comparison,acceptance}.json`；原始/LoRA各300条，已完成，不重跑 |
| 检查 | 同一底座三个分片、LoRA两个文件、504张量/33,030,144参数、600条预测文件及greedy参数指纹匹配；主项目已有PEFT0.18.0，无需安装 |

训练仅官方HotpotQA通用监督：3000训练／300开发，无医疗监督。开发集严格macro-F1为0.6155→0.9153，仅sufficient辅助F1为0.8342→0.9153；主指标包含类别命名对齐收益。不能据此声称医疗效果、Gap语义或完整pipeline成绩提升。

## 2 输入怎样对齐

| 输入方案 | 模型看到什么 | 用途 / 限制 |
|---|---|---|
| `pipeline_json` | 原system及证据JSON逐字保留 | 旧接口参照；LoRA没有按此格式训练 |
| `official_text_sources_v1` | 固定训练system；`QUESTION:`＋原问题；`CONTEXT:`＋按原顺序逐句证据和来源 | 更贴近训练外层格式；医学内容、来源标记和长度仍有分布差异，不称等价 |

文字方案每句格式为`SOURCE: {原证据ID/文段ID/文献ID/日期/版本/章节}`，随后`EVIDENCE:`及**完整原句**；最后保留原`SOURCE_METADATA`。不摘要、不删相反句、不凭年份推断版本关系；未知值仍为null。局部字符位置只指新CONTEXT，本地保留原JSON及证据ID映射，真实文段/XML位置仍由主Trace追踪。

训练system写`bridge entity`，严格输出要求`bridge_entity`。第一版保留两者原样，分别记录JSON合法、主解析器可读、严格schema合法及仅sufficient诊断；不自动替换类别、修答案或重试。

调用链仍是：`QwenRoles.judge`构造证据JSON → `SourceContextBackend`补来源 → `JudgeRouter`只改Judge输入/后端 → 原`parse_verdict` → 原停止和完整Gap查询逻辑。证据为空时不能因Judge说“充分”就提前停止；4轮耗尽仍按原流程回答。

## 3 长输入是接入前重点

CPU按历史输入长度选最短／中位／P95／最长状态，共12条，不按答对/答错选。正文和来源无损转换通过；改成文字基本不缩短输入：

| Benchmark | 中位JSON→文字token | 最长JSON→文字token |
|---|---:|---:|
| TempoMed | 1943→1957 | 19503→19521 |
| HealthContradict | 5550→5552 | 57026→56848 |
| MedEvidence | 1316→1333 | 56804→56697 |

训练序列上限2048，实际训练最长1069；这不是模型推理硬上限，但长证据的能力未验证。配置列出2K短输入、32K、Health48K及修复64K候选预算，**不是已批准的运行方案**。超限报错保留，不截断；长输入单独验收。同题两模型使用相同证据、格式和预算，不只缩短LoRA组或筛掉正式长题。

## 4 对照顺序（待审核，不自动运行）

| 顺序 | 做什么 | 能回答什么 |
|---|---|---|
| 合作方对照及32题补跑已验收 | 保留原结果，工程修复版另列 | 下一步切换Judge，不能把修复后混合分数当同配置对照 |
| 固定证据小批 | 每套选一个短非空和一个长状态，共6状态；原JSON／原始Qwen文字／LoRA文字三组，候选18次Judge调用 | 文字适配影响；同输入下LoRA自身影响；长输入是否可用 |
| 同题小批完整QA | 固定同一Retriever、SetR、提取/回答、轮数、Top20、题面与预算；只换Judge | 停止、Gap、最终答案及成本是否改变 |
| 再决定全量与组合 | 先Judge单因素，再讨论Retriever×Judge组合 | 不把多个模块变化归因给LoRA |

先看schema/超限/耗时，再看充分性与Gap人工检查，最后看ACC、分类Macro-F1、无效题、轮数、停止原因和检索/生成成本。医疗Benchmark没有逐轮充分性Gold，不能自动把“判充分但答错”全算成Judge误判；Gap词面相似或新文段数量也不等于医学有用性。完整循环中Judge改变Gap后，下轮Query/候选变化是预期行为；真正固定输入的判断对照放在前一步。

正式Benchmark题面、答案、Explanation及评分映射不进入训练监督，不用其成绩挑checkpoint；本次始终验证已交付epoch3。GPU卡数、题单、预算和执行范围在正式运行前另报并获批。

## 5 怎样使用代码

CPU检查（不启动模型；运行中`local.toml`受保护时可加`--workspace <只读训练目录>`临时检查）：

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  artifacts/envs/inference/bin/python -I -B experiments/02_research/09_s2g_judge/prepare.py --tokens
```

未来获批的新实验中，`QwenJudgeBackend.load_variant(variant="base"或"lora", ...)`创建独立Judge；`JudgeRouter(shared_qwen, judge_backend, profile=..., system=..., sink=...)`交给新建的`McqRoles/ClassificationRoles`，再调用原`assemble_pipeline`加来源和完整Gap。不能把LoRA装进共享Qwen后连带改变Extractor/Reasoner；不执行merge。CPU已检查路由与原停止/Gap循环，PEFT真实加载和端到端收益尚待GPU验收。

加载时的`files/base/adapter/system`使用`prepare.check_assets()`返回的已校验身份；不能省略检查自行换路径。完整QA多保留一份独立Judge底座，显存会增加，长输入峰值需在小批GPU中测，不沿用旧pipeline峰值作保证。

新实验须同时保存`model_calls`的实际模型消息，以及Router的原JSON→实际输入、证据位置映射和输出诊断。现有Trace包装器记录的Judge JSON不能冒充适配后真正送模型的文本；两者都要留，逐题/逐轮由新运行器关联。此步骤尚未接进任何冻结Benchmark入口。

## 6 Smoke设计与通用模板（当前执行见第7节）

两条路线：**BGE→原SetR/提取→LoRA Judge→原回答**；**合作方Retriever→同样的下游**。只读复用原三套语料及索引，不建新库、不上传。QA预算沿用各套冻结版；扩大长度只用于单独压力组。

| 组 | 每套Benchmark怎么测 | 看什么 |
|---|---|---|
| `interface` | 每套短非空/最长Judge状态×原JSON、原Qwen文字、LoRA文字；三套共18次 | 格式与权重影响分开，长输入超限原样记录 |
| `single` | 均匀取同10题，单张空卡逐题跑，4轮/Top20 | 完整链路、每题耗时、轮数、原句引用和异常 |
| `dual` | 上述同10题，GPU0/1各5题，每卡QA仍batch1 | 双卡实际用时、单/双卡答案是否一致 |
| `batch` | 固定8份/角色，共32份；batch1/2/4各一遍，另4次预热 | 生成吞吐、补齐开销、显存、相对batch1的输出变化；**不是整条QA批处理** |
| `long` | 历史原调用每角色最长2份，共8份，batch1 | 独立压力预算；不截断，不算新QA正确率 |

三套×两种Retriever×四组，外加接口组，共25个**候选组**，不是一次全部执行的批准。QA共120次题目运行；全部候选最多240次retrieve、2226条生成尝试记录（包括预热和可能的超限拦截）。先建议批准接口组与TempoMed单卡组，其他组按结果决定。batch8取消；OOM、连接、身份、写盘等关键错误停止，不降batch重试或自动续跑。

| 预算：输入／上下文／输出（token） | 原SetR | 提取器、Judge | 原回答 |
|---|---|---|---|
| Tempo、Med完整QA/batch | 16384／20480／4096 | 32768／36864／1024 | 16384／20480／1024 |
| Health完整QA/batch | 同上 | 49152／53248／1024 | 32768／36864／1024 |
| 独立压力组 | 32768／40960／8192 | 65536／69632／2048 | Tempo/Med 32768／36864／2048；Health 49152／53248／2048 |

压力组不加修复提示或重复惩罚，只放宽预算；不与主QA混成同一实验。LoRA独立加载一份Judge底座，不merge；额外模型占用显存，因此batch4也不保证可用。

```bash
# CPU准备：只用本地文件与tokenizer，第一次准备后不要重复覆盖该目录。
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  artifacts/envs/inference/bin/python -I -B experiments/02_research/09_s2g_judge/smoke.py --prepare
```

必要请求、指纹和源代码快照集中在`artifacts/runs/02_research/09_s2g_judge/smoke_20261116_01/`。未来结果按`<benchmark>/<bge或partner>/<base或lora>/<single等>/gpuN/`保存；接口组在`interface/gpuN/`。保留原始调用、Trace、Judge适配、候选响应；不额外生成JSON汇报或MD。

实际启动前，逐批明确数据、组名、卡数及预算，在`smoke.toml`登记`approved_jobs`和本批GPU批准；合作方QA另需API批准。未填的组绝不自动追加。只接受0MiB/0%/无计算进程、间隔30秒两次确认；单卡可选GPU0/1，双卡等两张均空。CPU准备不会启动监测。

```bash
# 仅在本批批准登记后，显式提供现有隧道地址；不创建隧道。
export PARTNER_RAG_BASE_URL=http://127.0.0.1:18191
artifacts/envs/inference/bin/python -I -B experiments/02_research/09_s2g_judge/smoke.py --execute
# 只读取已有结果，在终端输出表格；不调用模型/API。
artifacts/envs/inference/bin/python -I -B experiments/02_research/09_s2g_judge/smoke.py --report
```

正式执行时沿用项目tmux方式启动上述命令。子任务日志位于每组目录的`gpu0.log`／`gpu1.log`。汇报区分模型加载、QA、API、batch吞吐及显存；全量粗估按每卡题目耗时与完整题数计算，10题估时不保证全量时长。比较微调收益时，需同文字格式、同预算的原Qwen组（另版将`qa_variants`设为`["base", "lora"]`并重新准备），不能只与历史JSON成绩比较。

## 7 当前四板块队列：Smoke之后由用户选全量配置

| 顺序 | 板块 | 何时执行／何时停 |
|---|---|---|
| 1 | 合作方检索＋微调Judge Smoke | 本次已批准并启动；三套同10题单/双卡、long、batch1/2/4，含18次接口检查，共13组。最多240次retrieve、1122条生成尝试 |
| 2 | 合作方检索＋微调Judge全量 | **板块1后停下**。用户选单/双卡并批准才准备执行；共721＋81＋284题，主QA每卡batch1 |
| 3 | BGE＋同一微调Judge Smoke | 板块2正常完成后自动衔接，无需再次批准。12组，复用接口检查，不调用合作方API |
| 4 | BGE＋同一微调Judge全量 | **板块3后再次停下**。用户另选配置并批准，不照搬第一次全量选择 |

实际入口：`workflow.py --run`。队列根目录为`artifacts/runs/02_research/09_s2g_judge/workflow_20261116_01/`；每个板块单独子目录。Smoke运行时不修改受保护代码；普通逐题格式/超长异常记录继续，OOM/断网/身份或写盘错误停止，不自动重试或跳过板块。

```bash
# 查看当前板块；所有路径相对工程根目录。
tail -n 60 -f artifacts/tmux/s2g_judge_workflow_20261116_01/run.log
```

全量关口会退出并释放GPU，不持续占卡等待。用户明确选择后才使用以下CPU准备入口（这里以合作方双卡为示例，**不是当前授权**）：

```bash
artifacts/envs/inference/bin/python -I -B experiments/02_research/09_s2g_judge/workflow.py \
  --prepare-full partner --cards 2
```

该命令只准备完整题单和配置，`gpu_execution_approved`、`api_execution_approved`及`full_decision.approved`仍为false。收到用户明确批准后，登记实际卡数与原话，再在tmux重新执行`workflow.py --run`，队列从全量关口继续；失败状态不能用该命令自动重启。完整QA当前只支持每卡逐题，模块batch2/4测速不代表全量QA可直接设batch2/4。当前没有创建任何全量配置，也没有全量运行授权。

## 8 断线恢复与30秒监测

11-16第一批在TempoMed单卡第7题、第2轮检索时因`RemoteDisconnected`停止；接口组和前6题完整结果保留。VPN恢复后，`healthz`已恢复ready，但**失败队列不自动重启**。

| 内容 | 位置 / 行为 |
|---|---|
| 监测 | `scripts/watch_experiment.py`；每30秒看状态、进程、新增报错日志及healthz，只提醒，不检索/加载模型/重启 |
| 当前监测日志 | `artifacts/tmux/s2g_judge_workflow_20261117_01/monitor.log`；tmux session=`s2g_judge_error_monitor`；前两批监测均已退出 |
| 续跑 | `artifacts/runs/02_research/09_s2g_judge/workflow_20261117_01/`；VPN恢复及失败Query复查成功后，用户明确继续队列，11-17 00:58挂tmux；全量未批准 |
| 如何接着跑 | 只读引用原接口组和前6题；从第7题第1轮开始，原来第7题的部分Trace保留；新结果写新目录 |
| 耗时说明 | 恢复后的单卡组是两段运行拼接，不能当连续单卡测速；后续完整双卡组另报时间 |

```bash
tail -n 60 -f artifacts/tmux/s2g_judge_workflow_20261117_01/monitor.log
```

CPU准备入口为`workflow.py --prepare-recovery <失败队列目录> --output <新目录>`。已生成的02目录不得重复覆盖。本次批准已登记在新子配置runtime及manifest，执行`workflow.py --config <新目录>/workflow.toml --run`；两处全量关口仍保留。监测指向新目录，使用`--stop-after-stage partner_smoke`：Smoke完成进入全量确认处，或实验因关键错误停止后，自动退出；日志前缀记录发现时间，有原finished_at时另保留北京时间的任务结束时间。每组真实QA加载模型前新增一次healthz检查；父日志直接说明失败GPU、异常类型和详细日志位置。
