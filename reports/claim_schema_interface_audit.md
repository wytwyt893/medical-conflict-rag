# Claim接口：Schema、Prompt与实际错误

只重解析旧11次调用，未调用模型。旧Prompt/Parser/Validator和完整原始输出均保留，修复放独立13目录。程序通过只确认格式和原文位置，不确认医学语义。

| 层 | 实际材料 | 发现 |
|---|---|---|
| 旧Prompt | 12_multispan_review_pilot/smoke.py:24—25 | 一句话说各字段都是value/anchors对象，随后又裸列direction/statistics枚举；没有完整嵌套示例、没有Schema约束解码 |
| 旧原始Parser | smoke.py:60—84 | 要求4个Claim键、11个fields、每个字段对象、scope三个键，任一错误整窗口抛异常 |
| 旧存储Schema | 12目录multispan_claim.schema.json | 描述转换后的Claim，而非模型原始输出；field_provenance、finding、document_scope嵌套约束不完整 |
| 真实来源Validator | 12目录domain.py:validate_claim | 逐字Quote/偏移、字段出处、同篇范围、未知与数字检查，不等于医学正确性 |
| 新共享原始Schema | 13目录claim_output.schema.json | Prompt与逐条Schema验证读取同一份定义；完整嵌套类型/必需键/枚举/ID与引用结构 |
| 推理后端 | src/medical_conflict_rag/generation.py:80 | 本地Transformers generate；当前未接入稳定Schema约束解码，也无相关已安装库；不把response_format直接塞进generate |

为什么direction变成字符串：不能得知模型内部原因。可确认Prompt的字段对象要求与枚举简写有歧义，输出确实违反Parser；不是JSON传输改写。新Prompt明确direction/statistical_status也必须是对象，且“上下文字段逐字复制”和“方向/显著性枚举＋原句依据”分开说。示例由同一Schema生成并自检，使用本次已有Span，所有未知项显式null/unknown；未新增医疗事实。

## Expected → Raw → Error

| 调用 | 模型原始候选数 | 通过Schema | 通过原文出处 | 最终接收 | 逐条错误 |
|---|---|---|---|---|---|
| X0_claim | 2 | 0 | 0 | 0 | type: expected ['object'], got str |
| X1_claim | 2 | 0 | 0 | 0 | type: expected ['object'], got str |
| X2_window_1 | 3 | 3 | 1 | 1 | anchor_outside_claim_sources: ID exists in window: True; not added automatically |
| X2_window_2 | 1 | 1 | 1 | 0 | value_not_in_anchor: Literal value is not in its cited text; not rewritten to unknown; missing_field_support: Known value needs a cited original quote |
| X2_window_3 | NA（JSON不合法） | 0 | 0 | 0 | Expecting ',' delimiter: line 35 column 266 (char 3170) |
| X2_window_4 | 3 | 0 | 0 | 0 | required: missing outcome_measurement |

错误分类按顺序检查：未过Schema的条目不猜测后续医学依据。unknown_span_id/anchor_outside_claim_sources是引用不一致；quote_not_verbatim是引文不符；value_not_in_anchor是字段取值不在所指原句中。某些锚点ID在窗口内，但没有列入该Claim的source_span_ids，仍必须拒收，不能猜测补上。

完整逐条错误和原调用行Hash：[artifacts/runs/02_research/13_preselection_x2_repair/cpu_repair_20261119_02/reparsed_claims.jsonl](../artifacts/runs/02_research/13_preselection_x2_repair/cpu_repair_20261119_02/reparsed_claims.jsonl)。4个窗口的完整原始文本在旧`gpu_smoke_01/model_calls.jsonl`第4—7行；X0/X1 Builder在第1/3行。没有修原JSON或重写模型原文。

## 不能放宽的检查

| 检查 | 处理 |
|---|---|
| 不存在/未提供的ID、跨文献合并 | 拒收对应Claim，不找近似ID、不自动补来源 |
| Quote/字符位置不符、引文多次出现无法定位 | 拒收；后者需要更长唯一引文，不猜位置 |
| 字段无引用或取值不在引用中 | 拒收；不自动把unsupported字段改成已支持字段或静默置空 |
| 重复Span/锚点/同一Claim | 重复来源拒收，精确重复Claim保留一份并记录；同原句不同命题允许多条 |
| 未知字段 | 模型显式null/unknown可接受；不要求填满PICO |
| 不同研究/亚组/Outcome | 同篇仍标needs_review；程序不自动判医学可比或冲突 |

新接收器按Claim隔离错误，保留每条失败路径。共享Schema只约束输出结构，医学字段仍逐字查原文；当前使用小型本地Schema子集校验器，不宣称是完整JSON Schema实现。请求未实现的结构化解码会显式报错，不静默当作已启用。

## J2依赖

| 输入 | 修复后 |
|---|---|
| 0条有效Claim | 返回no_valid_evidence；messages/payload为空，不调用Judge，不继承任何历史来源 |
| 有有效Claim | 仅从当前Claim实际引用的固定Selected Chunks重建Document/Chunk来源；旧来源中无关条目不会混入 |
| 旧J2输出 | 保留不改，明确仍属于空证据、不适用的历史对照 |
