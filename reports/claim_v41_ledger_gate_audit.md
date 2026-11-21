# Claim V4.1：结果账本与Evidence Gates

**本批两次B生成已结束：4个Result全部返回，最终仍0条合法Claim。** 账本解决了无声丢失，但字段关联任务没有完成。原汇总遇到文件已存在错误，已用保存的两次输出做CPU恢复，未重跑GPU；失败日志与原输出不改。

## 1. 原V4在哪一步丢失

固定qid3原G2两块26句，重放原A/B真实输出，结果与原保存记录相同。

| Stage A结果 | 原A发现 | 原B输入 | 原B返回 | 字段是否齐全 | 原CPU组装/接收 | 首个失败点 |
|---|---|---|---|---|---|---|
| S9，患者自报 | 是 | 是 | 是 | 9/11；缺dosage、guideline_version | 0/0 | 输出漏字段；另有4个已填原文值不匹配 |
| S10，医生评价 | 是 | 是 | **否** | 未处理 | 0/0 | missing_linking_output，原来无声丢失 |
| S19，测量定义 | 是，被当作结果 | **否** | 否 | 未处理 | 0/0 | 原V4来源初看排除；不能归成B漏处理 |
| S22，未显著改善汇总 | 是 | 是 | 是 | 10/11；缺dosage | 0/0 | 输出漏字段；另有4个已填原文值不匹配 |

原V4：B输入3/4个A结果，返回2/3个B输入结果；两个返回结果都漏字段，所以原Assembly未形成Claim。两份B输出共3处字段漏写、8处字面依据问题；这是字段次数，不是11个独立医学错误。8处字面问题含同义改写、引用错句、大小写及字符串`"null"`，不能一律算医学幻觉。

代码复现：`run.py:legacy()`严格重放原Validator；再将原有字段逐项投影为诊断，不填漏项或更改接收结论。回归测试`test_legacy_has_four_results_three_missing_keys_and_eight_literal_failures`固定检查上述计数。

## 2. V4.1新增什么

`26句原文 → 冻结A的4个Result → Gate 1登记 → B按Result关联 → Gate 2逐字段分类 → CPU共享Schema组装`

| 部分 | 规则 |
|---|---|
| Result Ledger | 每个原A Result ID有一行，包含文献/句子/Chunk/Span、三阶段状态、gap_type、全部未解决原因；B没返回也保留 |
| Gate 1 | 只验ID唯一、句子及原来源一致、测量类别合法或unknown；不要求先填PICO，不用后验答案修正A |
| B短接口 | 每个Result都返回状态；字段用`links`或显式unknown/not_applicable/unresolved记账，不输出完整Claim或位置 |
| Gate 2 | 漏字段、无可靠引用、语义无法确定分开记录；不把缺少字段键当“文献未报告” |
| CPU Assembly | 恢复原文/位置，检查局部短语，计算明确引用并集，使用原13 Schema/Validator；单Result失败不丢其他结果 |

原文短语与语义归一化分开存：`text`必须逐字出现在引用句中，`normalized_value`仅作待审说明，不能替代原文值。方向/显著性使用共享枚举并引用实际结果句；枚举合法不等于医学判断正确。没有约束解码，不声称能保证模型遵守Schema。

| Gate 2类别 | 例子 | 处理 |
|---|---|---|
| missing_output_field | 没写dosage，或关联条目漏了text/value键 | 保留未完成状态，阻止组装，不静默填unknown |
| missing_evidence_link | 显式说未找到；引用为空/错误；短语不在所引句中 | 保存原值与错误，不猜引用 |
| semantic_uncertainty | 引用可定位，但不确定是否对应同一人群/Outcome | needs_review，不假装医学验证通过 |

明确unknown可按协议序列化，但不代表已证实未报告：核心字段未知阻止组装；剂量/随访若已有词面线索，也不能用unknown跳过。词面线索只作保守提醒，不自动生成字段值；其他医学信息是否已有证据仍需人工。可编程接收的Claim也保持`needs_review`、`human_verified=false`。

短语在原句重复出现时，CPU保存全部真实匹配位置，不随意选一个；不会把整句直接填作Population/Outcome。出处真实性检查未放宽。

## 3. CPU验收与有限Smoke计划

| 项目 | 当前状态 |
|---|---|
| 原输入 | 两篇各13句，共26句；V4 A的4个Result全部登记并进入新B输入 |
| 旧结果冻结 | 原V4交付42份文件及更早204份历史文件，合计247份Hash检查；原始文件不改 |
| Adapter测试 | 虚构医学研究完成一次严格Claim组装；不能算真实病例成功 |
| CPU回归 | 新增36项、全仓771项通过；旧A/B逐条重放一致 |
| 真实原V4重放 | A、B均一致；S10漏返回、S19原先未入B、3字段漏写与8字面问题均保留 |
| 新版B真实输出 | 两次均自然结束，JSON与Result外层结构通过；4个Result都返回，字段Gate全未通过 |
| 新版真实Claim数量 | 0组装、0接收；不以模拟通过替代真实成功 |
| 医学Recall / Conflict F1 | NA，无人工完整Gold |

注意对照范围：V4的B输入只有3个结果；V4.1为保证账本覆盖，把冻结A的4个结果全部送B，包括原来排除的S19。配对分析应先看共同的S9/S10/S22，再单列S19，不能把变化都归因接口优化。A本轮不重跑，漏掉的SRT等结果不会被账本自动找回来。

用户批准本批两次B，实际GPU0、原Qwen3-4B无LoRA、batch1/BF16/SDPA/greedy；输入/上下文/输出16K/20K/4K，实际Prompt1821/1814 token。23:50:59和23:51:30两次严格空卡确认，23:51:33—23:51:56完成两次生成；没有重跑A、额外模型补查、Judge、API或训练。

局部补查入口已测试：每Result最多一次，只查原同篇Registry中的指定短语，返回候选位置且不自动改引用。本批默认0次，不在两次B之外增加模型调用；不会因dosage/version缺值无条件检索。

## 4. 真实B结果与对照

| Result | 模型返回状态 | 实际内容 | Gate/Assembly结论 |
|---|---|---|---|
| S9，患者自报 | linked | 只写一个Outcome；把整个S9塞入text，另混入value与normalized_value | 其余10字段未处理；整句不作为Outcome字段值，且literal link不允许混用value；拒收 |
| S10，医生评价 | needs_review | 明确说“这是医生评价，与题目要求的患者自报不符”；Outcome同时放入unknown和not_applicable | 不再无声消失，但B自行按问题相关性筛掉了字段关联；重复登记＋其余10字段缺失，拒收 |
| S19，方法定义 | linked | 把包含SRT和患者印象的测量定义仍作为Outcome；text首字母改小写，另带value | 方法/结果问题未修正；其余10字段缺失、字面不一致，拒收 |
| S22，汇总结果 | needs_review | 讨论患者方向不明确，引用S23指出那是医生趋势；direction同时放入unknown与unresolved | 有保留不确定性的线索，但没有完成统计状态或其他条件；重复登记＋其余10字段缺失，拒收 |

例如S10的原句是医生报告认知改善（p=.036）。B能看懂“医生”和“患者”不同，却据此说它不符合题目重点，便没有继续提取条件。**问题不在这里把医生看成了患者，而在B把“关联证据”做成了“挑选与问题最相关的结果”。** 这是职责/指令执行问题，不能直接证明需要更大的医学模型。

S22的解释区分了医生趋势与患者结果，也没有直接将“不显著”当“治疗无效”；这些是可追踪的语义线索，不是经过人工确认的正确性指标。它仍未填写相应字段。S19的错误继承自冻结A，本轮不通过后验诊断纠正模型输入。

| 指标（单位与分母） | V4历史 | V4.1 |
|---|---:|---:|
| 账本保留：原A候选有独立状态/4 | 由本轮CPU补录4/4 | 4/4 |
| 模型返回：B输入的Result数 | 2/3 | 4/4 |
| 共同S9/S10/S22的B返回 | 2/3 | 3/3 |
| 每Result的11字段完整记账 | 0/2个返回结果 | 0/4个返回结果 |
| 实际漏字段槽位 | 3/22（两个返回结果） | 40/44（四个返回结果） |
| 重复登记的字段槽位 | 0 | 2/44（S10 Outcome、S22 direction） |
| 字面值逐字位于所引句中 | 7/15个已填字面字段 | 1/2个text，但匹配的S9是整句，仍不满足字段协议 |
| 满足短语＋字段协议的literal links | 未按V4.1协议评分 | 0/2 |
| 已输出句子引用ID | 已填引用均合法、同篇 | 3/3提及均合法、同篇；不代表支持关系已验证 |
| 严格组装/接收Claim | 0/0 | 0/0 |

Gate 2汇总中`missing_output_field=42`包含**40个漏字段＋2个重复登记**，`missing_evidence_link=2`为两个不合格literal links。这些类别按程序阻断顺序记录，不是44个独立医学错误。S22原始输出有unresolved语义提议，但同一direction也登记了unknown，程序先记重复；不能由`semantic_uncertainty=0`推断没有医学不确定性。完整理由均保留在原始响应中，可按Result ID回溯。

不能声称引用错误已减少：V4.1只尝试了2个literal links，远少于V4的15个已填字面字段；且没有一个符合新字段协议。账本覆盖改善与提取质量改善是两回事。两篇文献没有出现跨论文ID混用；但当前0个可用Claim，不能据此确认医学条件和独立Outcome已完整保留。

| 成本/异常 | 实际值 |
|---|---|
| 新模型调用 | 2次B，A/Judge/局部模型补查均0 |
| 输入/输出Token | 3635 / 842（输入1821/1814，输出376/466） |
| 生成耗时 | 23.61秒（10.77＋12.84） |
| 运行到汇总错误的耗时 | 72.46秒，含30秒空卡确认、加载与身份检查 |
| allocated峰值 | 7.94 GiB，来自两次原始调用日志 |
| reserved峰值 | NA，汇总异常前未写入状态，不能猜测 |
| 长度/OOM | 两次自然结束，无输入超长、输出耗尽或OOM |
| 实际工程异常 | 两次输出保存后，汇总向已有CPU草稿路径以新建模式写入，触发FileExistsError |
| 恢复 | 原失败状态/日志保留；CPU重放原两次输出，在`cpu_finalization_01`新建交付文件，新增GPU调用0 |

未来CPU准备改为独立`cpu_preflight/`目录，避免草稿占用正式输出路径；这项修改在GPU结束后进行。原执行源码快照与Hash保留，CPU恢复核对归档源码；Prompt、模型生成、Parser和Validator均未在运行后改变。新增3项CPU回归复现文件冲突、验证独立恢复与禁止覆盖，39项相关检查及全仓774项通过。

## 5. 如何判断主要瓶颈

| 已有证据 | 能得出的结论 |
|---|---|
| V4.1四个Result都有响应，但40字段未处理、2字段重复登记 | **当前直接阻断主要是输出任务/接口履行**；更改为Ledger并没有使模型完成字段关联 |
| S10解释正确区分医生/患者，却以“不符合问题”停止关联 | B仍在做相关性筛选；应明确关联与下游筛选的职责，不能全归为医学知识不足 |
| Population、Intervention、Comparator等全部未输出 | **跨句医学条件关联能力暂时无法评价**；不能把“没执行”直接写成“执行了但医学推理错” |
| S19方法仍当结果、SRT仍未独立定位 | A的发现问题依然存在；本轮A被冻结，未测改进 |

**本例目前最直接的瓶颈是B没有按任务完成字段证据关联，而非已经证明它不会跨句医学推理。** A的发现也不完整，仍应单独处理；医学语义准确率/Recall/F1继续NA。全部判断限于qid3，不能推广为72题的错因比例。

生成后复查：S9/S10/S22都有响应但没有有效Claim；S25未被原A发现，本轮没有新建Result或借诊断补入；客观SRT仍没有独立结果，S19原文同时含SRT/自报定义，B仍只概括患者印象。诊断列表未出现在Prompt，不作为完整Gold。

下一步建议先在CPU上明确“每Result×字段”的固定关联请求和未完成状态，要求B保留已发现结果而不按问题相关性自行筛选；再讨论是否做更窄的单字段真实测试。暂不据本例直接选择医疗LoRA或更大模型，不自动继续GPU、Conflict Analyzer或其他模块。

## 6. 文件

原GPU记录目录：`artifacts/runs/02_research/17_claim_v41_ledger_gate/qid3_20261119_03/`；**最终交付文件在其`cpu_finalization_01/`子目录**。根目录同名文件是原CPU准备草稿，保留未覆盖。

| 文件 | 内容 |
|---|---|
| `cpu_finalization_01/result_ledger.jsonl` | 新版4个Result最终状态，均needs_review/拒收；不是根目录pending草稿 |
| `cpu_finalization_01/stage_transition_audit.jsonl` | 原V4与V4.1各4行，共8行供配对 |
| `cpu_finalization_01/field_link_diagnostics.jsonl` | V4的22＋V4.1的44字段诊断，mode区分；不将漏项补成未知 |
| `cpu_finalization_01/cpu_assembly_validation.jsonl` | 每Result组装/拒收状态及原共享Validator结果 |
| `frozen_stage_a_results.jsonl`、`frozen_result_ledger.jsonl` | 冻结A输入身份，原输出不改 |
| `stage_b_inputs.jsonl`、`stage_b_output.schema.json` | 完整实际Prompt与共享生成的短接口 |
| `legacy_v4_replay.json`、`protected_inputs.json` | 旧结果重放与Hash保护 |
| `model_calls.jsonl`、`stage_b_results.jsonl` | 原两次B完整输出及当时逐条验收，不覆盖 |
| `cpu_finalization_01/{acceptance,status,input_refs}.json` | CPU恢复结果、原失败状态和输入Hash；`accepted_claims.jsonl`为空 |
| `verify_completed.py` | 不调用模型的实际输出/原文/代码归档复核 |

代码：`experiments/02_research/17_claim_v41_ledger_gate/{ledger.py,run.py,finalize_cpu.py,experiment.toml}`。01/02仅CPU预检，未用卡；当前03及其CPU恢复分别保留，不覆盖V4。247份历史文件Hash和两次原始响应重放通过，GPU归零、批准false。没有修改正式G2、Benchmark、Judge、SetR或人工标注。
