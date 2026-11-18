"""从已验收的离线统计生成一份中文报告；不重复输出第二套阅读报告。"""
from pathlib import Path


def percent(value):
    return 'NA' if value is None else f'{value*100:.2f}%'


def number(value):
    return 'NA' if value is None else f'{value:.2f}'


def write_report(path,output,manifest,results,checks,sampling):
    rel=str(output.relative_to(Path(__file__).resolve().parents[3]))
    rows=['''# Evidence Retrieval & Coverage Evaluation v1

本次只读检查G1/G2/G3和实现CPU指标，未改Pipeline、历史预测/标签/权重，未调用GPU、合作方API或训练。剩余7个无效题保留，不追加补跑。

## 1 冻结信息与最终计数

采用**逻辑快照**：记录文件SHA256、逐条预测/Trace的行号和行Hash、合并规则；不复制整套原始运行文件或模型。输出存在时拒绝覆盖，校验命令能发现源文件变化。这不是文件系统永久只读锁，源文件将来移动/删除仍会使快照失效。

| Benchmark | 组别 | 正确/错答/无效/E | ACC | Macro-F1 | 有效输出率 | 平均轮数 |
|---|---|---:|---:|---:|---:|---:|''']
    for ds in ('tempomed','healthcontradict','medevidence'):
        for group in ('G1','G2','G3'):
            r=results[group][ds];c=r['counts']
            counts='/'.join(str(c[k]) for k in ('correct','incorrect','invalid','abstain'))
            rows.append(f"| {ds} | {group} | {counts} | {percent(r['accuracy'])} | {percent(r['macro_f1'])} | {percent(r['valid_output_rate'])} | {r['mean_rounds']:.2f} |")
    rows.append(f'''
每组1,086题，九组共**{checks['question_records']}条评测记录、{checks['normalized_rounds']}轮**；不是3,258个独立医学问题。没有丢题或重复计分。有效输出率含Tempo的E；E仍算ACC未答对。Macro-F1使用全题分母下的逐类FP/FN，Tempo按A—D四个标准类别（E不作为Gold类别），Health两类，Med五类。

| 组别 | 最终结果生成规则 | 冻结来源 |
|---|---|---|
| G1 BGE＋原Judge | Tempo冻结r2；Health原52题＋续跑29题；Med原284题 | `experiment.toml`内逐Benchmark列全部Run；不覆盖原预测 |
| G2 合作方＋原Judge | 原Full＋32题完整QA替换＋8题最终回答重放 | 每题保存原预测、补跑预测/回答调用、实际Trace来源；回答重放沿用旧检索和证据 |
| G3 合作方＋通用S2G LoRA | 369条旧前缀＋717条新增只计一次，再替换32题完整QA | `partner_full_20261118_01`及`partner_repair_20261118_03`；epoch3独立Adapter，不合并底座 |

**G3与G2不能视为纯权重消融**：Judge的系统提示词、QUESTION＋CONTEXT输入适配也变了，补跑题单/预算不同。两组终版是工程修复混合成绩。

当前评估代码Git HEAD：`{manifest['evaluation_git_sha']}`，工作区有未提交修改，实际评估源文件Hash也已保存。历史Git SHA仅保留原Run确有记录的值；没有记录的保持null。历史源文件Hash/代码归档与当前评估代码身份分开，不用当前HEAD代替旧版本。

完整冻结Manifest：`{rel}/manifest.json`；校验清单：`file_hashes.jsonl`。引用源文件总量**{manifest['source_bytes']/1024**3:.2f} GiB**，没有大量物理复制。实际Checkpoint路径、LoRA权重Hash、检索Collection/开关、Judge真实提示词/输入格式/预算按组保存在Manifest的`groups`；最终调用配置以`model_calls.jsonl`为依据，不能用最新配置反推旧调用。

## 2 真实Trace字段与下一轮Query

| 需要的信息 | 实际来源 | 缺失/限制怎么处理 |
|---|---|---|
| 原问题/选项 | 只读`inputs/questions.jsonl`，通过完整Question ID连接 | 多数Trace不重复存题干；Tempo只取shuffle_1，不能接原始选项顺序 |
| 每轮实际Query | `trace.retrieval_query` | 每轮重新拼接后逐字对照，差异记mapping error |
| 上轮Gap | `query_gap_items` | 本轮输出在`gap_items`；不能把两者混为同一轮 |
| sufficient/完整Gap字段 | `sufficiency`、`gap_items[].category/target/slot/description` | 失败时可能为null；无效原JSON保留在`judge_raw.text`，不自动修 |
| 候选ID/正文/分数/排序 | `retrieval_hits[].candidate/id/text/source`及`rank/score` | 正文逐字与固定Corpus对照；分数缺失保持null，不重新排序 |
| SetR原顺序 | `setr_selected_ids`、`setr_raw`、`setr_parser_audit` | 保留实际序列；不把它冒充人工医学相关性等级 |
| 本轮提取原句 | `extracted_evidence`、`sentence_map` | 检查Chunk内start/end、正文、来源和是否来自选中块 |
| 历史累计证据 | `judge_evidence_view`、`evidence_changes` | 失败阶段可能尚未更新；累计指标用已成功提取的并集，不把null当真实空集合 |
| 最终证据/答案 | `predictions.final_evidence/answer`；回答阶段另有`reasoner_evidence_view` | G2八个最终答案取批准的重放，原Trace不改写 |
| 实际Prompt/预算/Token/时间 | `model_calls.jsonl` | 有些旧Trace本身无judge_messages，通过调用日志取；缺字段不编造 |
| Gold与评分 | 独立`evaluation/labels.jsonl` | 只在离线评估连接，模板第一轮不展示答案/Explanation |

字段的**present / null / absent**数量逐组保存在`metrics.json → checks.field_availability`，不把Trace初始化出的空字段当成已经执行该步骤。

已逐轮检查：第一轮为完整原题（Tempo含ABCDE）；随后为完整原题＋**最近一轮**Gap的target、slot、完整description。所有Gap拼成一段Query；category只记录、不拼接；sufficient用于停止判断。没有再压成关键词，也没有把历轮Gap全部叠加。

本地BGE和合作方共用这段构造逻辑；合作方保存的POST请求也与Trace Query/候选顺序逐项对照。服务内部Embedding/索引版本不能靠客户端日志反推，未知仍未知。Gold隔离还检查了真实模型消息中的评分字段、JSON原题和QUESTION＋CONTEXT原题身份，不声称能排除模型预训练记忆或上游语料本身重合。

## 3 现在可计算的指标：先明确是Source Proxy

### 3.1 第一轮文档来源指标

下表**都只是来源代理**，不是关键证据召回。文档排序是20块候选中按首次出现去重的文档序列；@5表示前5个不同文档，最多仍只观察到原Top20块。它不等于“前5块”，也不补查更多候选。nDCG用发布方来源名单的二值等级，仅供来源诊断。

| Benchmark | 组别 | Doc Recall@5 | @10 | @20 | Doc nDCG@10 | @20 | Doc MRR@20 |
|---|---|---:|---:|---:|---:|---:|---:|''')
    for ds in ('tempomed','healthcontradict','medevidence'):
        for group in ('G1','G2','G3'):
            f=results[group][ds]['first_round_source_proxy']
            keys=['document_recall@5','document_recall@10','document_recall@20','document_ndcg@10','document_ndcg@20','document_mrr@20']
            rows.append('| '+ds+' | '+group+' | '+' | '.join(percent(f[k]['value']) for k in keys)+' |')
    rows.append('''
G2/G3补跑会重新从首轮检索，因此这里也属于混合执行样本，不能把差异全归检索器或Judge。

### 3.2 跨轮三条路径分别统计

下表是**第4轮累计来源Recall**，早停/失败后沿用已获得集合，不虚构新调用。所有题保持同一个固定分母；第1/2/3/4轮分别保存在`metrics.json`，并检查不下降。

| Benchmark | 组别 | Retrieved Union | Selected Union | Extracted Evidence Union | SetR条件来源保留率 | 条件指标可算题数 | 第2轮起重复检索率 |
|---|---|---:|---:|---:|---:|---:|---:|''')
    for ds in ('tempomed','healthcontradict','medevidence'):
        for group in ('G1','G2','G3'):
            r=results[group][ds];c=r['cumulative_source_proxy'];ret=r['conditional_source_document_retention']
            values=[c[s]['4']['value'] for s in ('retrieved_union','selected_union','extracted_union')]
            rows.append(f"| {ds} | {group} | "+' | '.join(percent(v) for v in values)+f" | {percent(ret['value'])} | {ret['eligible']}/{r['n']} | {percent(r['repeated_retrieval_rate_round2plus']['value'])} |")
    rows.append('''
这是按**全部题目**复算的来源路径，不能直接套用之前“只看错题”的比例。高来源Recall意味着文章出现过，不保证关键比较、反方结论或限制条件被保住。不同来源的相同文字不合并；同一Chunk跨轮重复只按同身份计一次。

### 3.3 系统开销

| Benchmark | 组别 | 平均输入Token/题 | 平均输出Token/题 | 平均已记录整题耗时/秒 | 实际生成调用数 |
|---|---|---:|---:|---:|---:|''')
    for ds in ('tempomed','healthcontradict','medevidence'):
        for group in ('G1','G2','G3'):
            r=results[group][ds]
            rows.append(f"| {ds} | {group} | {number(r['mean_logged_input_tokens_per_question'])} | {number(r['mean_logged_output_tokens_per_question'])} | {number(r['mean_recorded_question_seconds'])} | {r['costs'].get('generated_calls',0)} |")
    rows.append('''
Token取实际生成的日志字段；超长拦截没有实际生成，不算已消耗推理Token。字段不齐则相应平均值为NA，覆盖率另存。耗时来自各题执行记录，G2回答重放加上重放耗时；它不是含等卡、建库、断网、失败旧批次的项目总墙钟成本。原失败整题被补跑替换时，旧尝试成本不混入此逻辑路径，原日志仍保留。

## 4 缺哪些可靠标签，哪些指标必须NA

| 指标/数据 | 当前状态 | 后续需要什么 |
|---|---|---|
| Document来源Recall/nDCG/MRR | 可算Source Proxy，见上表 | 如要称Gold Document Recall，需人工确认完整相关文档/等价组 |
| Chunk Recall@5/10/20、Gold Chunk nDCG@10/20、MRR@20 | **NA** | 有完整相关性等级及等价Chunk组；不把关联文章下所有块都贴正标签 |
| Conditional / End-to-end Gold Evidence Retention | **NA** | 人工Evidence Units及精确Quote，能判断检索/选择是否真正包含它 |
| Selected / Cumulative Evidence Coverage、Novel Evidence Gain | **NA** | 完整或明确限定范围的人工证据要求；独特Chunk数只是结构新颖度 |
| Conflict Pair Coverage | **NA** | 双方Unit、可比条件及人工确认关系；同题两来源不自动组成冲突对 |
| Missing Evidence Unit Count / Requirement Coverage | **NA** | 哪些事实必需、哪些组合可替代，且完整性经人工确认 |
| 医学支持关系、Judge误判充分率 | **NA** | 独立充分性/支持标注；QA错不自动说明Judge判错 |

| Benchmark | 现有来源标签 | 具体局限 |
|---|---|---|
| TempoMed | 发布方current/prior PMID及年份、版本题面 | 来源名单不是Gold段落；新旧不必必然矛盾，“新”也不必然适用。这里只对current来源算代理；不自动对prior判负面医学立场 |
| MedEvidence | 问题关联研究PMID、综述/来源组、原答案类别 | 关联列表没有原句位置和完整充分组合；摘要/全文可用性也需逐题检查；重复PMID按同身份去重 |
| HealthContradict | 只用官方920配对中的同标准立场文档，当前主任务81原问题 | 配对恰好覆盖固定1,840篇。更广的原始stance表含库外资料，不能整表作本次Recall分母；stance也不是每句话的医学真伪 |

Source Proxy回答“找到发布方关联文章没有”；Silver是单人/初筛/模型辅助候选；Gold必须人工回看原句、条件并完成双人复查。**当前没有新增Silver或Gold临床标签。**

## 5 72题抽样和标注包

| Benchmark | 已选题数 | 三组均正确 | 有效错答/证据使用 | 上游断点 | 无效/弃答 | 补位 | 覆盖来源组 |
|---|---:|---:|---:|---:|---:|---:|---:|''')
    for ds,s in sampling.items():
        c=s['actual']
        rows.append(f"| {ds} | {sum(c.values())} | {c.get('stable_correct',0)} | {c.get('valid_wrong',0)} | {c.get('upstream',0)} | {c.get('engineering_or_abstain',0)} | {c.get('quota_shortfall_fallback',0)} | {s['source_groups']} |")
    rows.append(f'''
固定seed=20261118；题面相同的不重复抽，优先分散原建议/综述来源组。同一批题用于比较三组。抽样按错误/结果分层，不能用这72题估算总体ACC，也不用于训练或挑checkpoint。

**临床冲突类型尚未人工确认。** 清单不按Benchmark自动填“冲突”；第一轮先看完整语料，确认真正相反、条件变化、版本更新、研究不一致及无明显冲突对照。每个Benchmark争取至少4个无明显冲突对照；目前只能交付筛查候选，不能宣称已经满足。若不足，用新版本替换，不覆盖首版清单。

标注包位于`{rel}/annotation/`：

| 文件 | 作用 |
|---|---|
| `sample_manifest.jsonl` | 72题身份、分层、来源组、三组结果/Trace指针；组织者用 |
| `annotation_template.jsonl` | 同72题空表，仅题面和待填字段；无答案/Explanation/自动Claim |
| `annotation_schema.json` | PICO/时间/条件、原句、关系、充分组合、完整性及复查状态 |
| `annotation_guideline.md` | 人工步骤、偏移范围、同义/替代关系和Gold标准 |
| `review_checklist.md` | 逐项检查身份、原句、临床可比性、双人复查和评估用途 |

72份均为pending/unlabelled，所有complete=false。**标注表准备好不等于Gold准备好。** 不完整时完整Recall保持NA；不得把自动Claim直接转Gold。原句偏移只在Chunk内部，XML节点的原始位置继续通过structure_refs追踪，不编造整篇连续偏移。

## 6 指标公式、单位和手算检查

定义：Document是带来源/版本身份的一篇资料；Chunk是当前冻结语料的candidate_id；Evidence Unit是经人工确认、带精确原句的最小必要事实，语义等价组只算一次。不同来源不因文本相同自动合并。

记G为当前层级完整相关集合；R、S、E分别为已检索、已选、已提取集合；∪≤r表示第1至r轮并集。全题宏平均按题平均，并报告可算题数；条件分母为0返回NA，不拿0或1替代。

| 指标 | 定义/公式 | 分母、粒度与NA规则 |
|---|---|---|
| Document Recall@k | 前k个首次出现的不同文档与G交集数 / 文档G数 | 每题首轮；Source Proxy/Gold分开；本版只观察原Top20块范围 |
| Chunk Recall@k | 前k个块的相关等价组命中数 / 所有相关等价组数 | 每题/轮；缺完整Chunk标签为NA |
| nDCG@k | DCG / 理想DCG；DCG＝Σ(2^grade−1)/log2(rank+1) | 同层级、同等级表；显式等价组首次出现定位置；完整标注不足为NA |
| MRR@20 | 首个相关组排名的倒数，无命中为0 | 只有参考集非空且可靠时可算；没有正例/标签则NA |
| Conditional Gold Retention | 所选命中的G数 / 已召回命中的G数 | SetR条件指标；无Gold被召回时NA，不能据此说SetR表现好 |
| End-to-end Gold Retention | 所选命中的G数 / 全部G数 | 衡量检索＋选择；当前只能另算文档来源代理 |
| Selected Evidence Coverage | 对每套可替代充分组合计算所选Unit覆盖比例，取最高值 | 组合内AND、组合间OR；不要求找齐所有替代组合 |
| Cumulative Recall@r | G∩(∪≤r阶段集合)的数量 / 全部G数 | Retrieved Union、Selected Union、Extracted Evidence分别算；r=1/2/3/4 |
| Cumulative Evidence Coverage | 按累计提取Unit，计算完整Unit Recall及最佳充分组合覆盖 | 两者分开命名；一套充分组合齐全可能不需要全部替代Unit |
| Novel Evidence Gain | 本轮新命中的相关Unit组数 / 全部Gold Unit组数；另给新命中个数 | 需Gold；当前仅另记新Chunk个数和来源代理变化 |
| Repeated Retrieval Rate | 第2轮起与历史重合的Chunk数加总 / 对应轮次返回的唯一Chunk数加总 | 真实调用轮次微平均；不按文字相似合并，不加入未调用轮次 |
| Conflict Pair Coverage | 两端都被覆盖的确认冲突对数 / 全部确认冲突对数 | 按等价Unit组去重；没有确认冲突对时NA，无明显冲突对照另报 |
| Missing Evidence Unit Count | 各替代充分组合中尚缺Unit数的最小值 | 无穷尽组合或未知完整性时NA |
| Evidence Requirement Coverage | 已满足的信息要求数 / 全部必要要求数 | 每项要求允许多个替代Unit组合；任一组合齐全即满足 |
| QA ACC / Macro-F1 | 正确/N；逐标准类别F1的平均 | 无效/E保留；无效预测计对应Gold类别FN，类别设置见第1节 |
| Valid Output Rate | 合法最终回答数/N | E与不确定性合法类别计有效；输入失败/非法字段无最终回答计无效 |
| 平均轮次/Token/延迟 | Σ已记录值/对应题数或调用数，标明覆盖率 | 日志缺失保持NA；停止后累计曲线carry-forward，但不增加实际轮次 |

无可定义排序的SetR集合不算nDCG/MRR；虽然本项目保留它的输出顺序，也没有用它制造人工Gold排序等级。不能比较不同检索器原始分数的绝对大小。

| 手算例子 | 预期 |
|---|---|
| G={{a,b,c}}，排名x,a,b，k=2 | Recall=1/3，MRR=1/2 |
| grade(a)=3、grade(b)=1，排名b,x,a | nDCG@3＝(1＋7/2)/(7＋1/log2(3)) |
| R={{a,b,x}}、S={{a}}、G={{a,b,c}} | 条件保留率1/2；端到端1/3 |
| 充分组合{{a,b}}或{{c}}，只找到c | 最佳组合覆盖1，最少缺失0；不把三个Unit强行加在同一分母 |
| 冲突对(a,b)、(a,c)，找到a,b | 冲突对覆盖1/2 |
| 各轮a → a,b → 空 → c | 累计Recall=1/3→2/3→2/3→1，不下降 |

本次新增**{checks['tests']['run']}项CPU单元测试全部通过**，包括上述手算、重复/等价组、NA、Unicode精确偏移、原句错配、Gap完整传递、旧Gap不混入、完整预测身份匹配和未完成文件尾的显式记录。完整日志见`unit_tests.log`。标注包使用的Schema约束已由标准库校验全部72份模板；现有环境未装jsonschema时不临时安装，第三方交叉验证状态为**{checks['annotations']['json_schema_cross_validation']}**。

## 7 数据问题、未决字段与检查边界

候选ID/原文/来源、SetR子集、Extractor原句/位置、轮次连接、最终证据、Query重建及累计不下降的严格检查已通过，mapping error为**{checks['mapping_errors']}**；无法关联时实现会直接报错，不补造映射。历史未完成的尾行如存在，只在不属于最终选中记录时登记并跳过，详情保留在checks.issues。

Health首次CPU计算使用了更广的stance池，检查发现其在51/81题中包含固定库外的目标文档。首个本地预检输出`freeze_20261118_01`保留作排查记录，**其Health来源代理指标停用**；正式使用本报告对应的`freeze_20261118_02`，按官方920配对范围重算。没有改历史QA或发布标签，也没有把库外文献算成检索器必然漏召回。

| 还缺什么 | 处理方式 |
|---|---|
| 历史Git SHA或完整代码归档 | 只列已保存值/Hash，未知填null；未来Run应保存HEAD＋dirty文件Hash及代码快照 |
| 合作方内部实际Embedding/索引版本 | 保留客户端请求/Collection和接口返回，未知不从名称猜；未来增加服务build/index revision |
| 人工Evidence Unit/等价组/必要条件/充分组合 | 72题先人工标，完整性不明保持false |
| 明确医学关系与判定依据 | 记录Unit两端、PICO/剂量/时间差异、原句及确认状态，不把同题文献对自动视作冲突 |
| 真实发表/生效/适用时间、版本继承关系 | 原文有依据才填；年份不能代替患者适用性 |
| Requirement到Unit、Gap到Requirement的映射 | 新增稳定ID及满足状态，区分“已满足”“缺失”“未知”，不覆盖原Gap |
| Gold精确句定位与原始XML位置 | Chunk quote/span与原structure_refs一起保存，不能将局部偏移改称整篇偏移 |

## 8 下一阶段最小接入建议

| 模块 | 最小输入/输出 | 先怎样验收 |
|---|---|---|
| Claim Builder | 原句＋稳定Chunk/Document ID → 带PICO/条件/时间和quote锚点的候选Unit | 放旁路，仅记录；对72题人工Gold查关键条件和反方是否保留，不直接替代旧Evidence Memory |
| Conflict Analyzer | 两个可追溯Unit＋条件 → 支持/矛盾/条件差异/版本变化/不可比/未知 | 先检查可比性再判断冲突；区分冲突存在与证据不足，输出可复查理由 |
| Evidence State | 要求ID、Unit及等价组、来源版本、支持关系、完整性、历史变更 | 不覆盖原三状态；记录哪条要求被哪句满足，未知不自动判完成 |
| Adaptive Retrieval | 当前明确缺口、未满足Requirement及历史覆盖 → 候选下一轮Query | 保留实际Query和策略版本；之后单因素比较Novel Gold Gain、Coverage、QA与成本 |

先完成人工筛查/独立标注和接口旁路设计，后续是否改Pipeline、启动模型或训练由用户另定。本任务没有用正式测试标签生成模型输入或训练监督。
''')
    with Path(path).open('x') as stream:stream.write('\n'.join(rows).replace('\n\n\n','\n\n'))
