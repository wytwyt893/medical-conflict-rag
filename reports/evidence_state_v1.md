# Evidence State V1：旁路实现与结果

```mermaid
flowchart LR
 Q[原问题] --> R[历史Retriever]
 R --> S[历史SetR]
 S --> X[历史Extractor]
 X --> C[Claim Builder旁路]
 C --> A[保守Conflict Analyzer]
 A --> E[Evidence State]
 E -.预览.-> P[下一轮Query]
 X --> J[保留原Judge判定]
```

| 组件 | V1实际实现 | 边界 |
|---|---|---|
| Claim Builder | 精确Quote/多位置来源、数值锚点、PICO/统计Schema；Question与Claim分开 | 未报告字段为null；一原句可保留不同结构Claim；自动结果无human_verified |
| Conflict Analyzer | 同结局/比较条件的词面候选筛选、条件差异、未知关系；离线Qwen另给Silver候选 | 相反方向不自动判真矛盾；日期新不自动判替代；关系图有数量上限 |
| State Manager | 按run＋query＋mode隔离；累计Claim/关系、首次出现、当前可见/未保留、未解决条件和历史Judge | 未核实提及不当成临床支持，充分不自动完成全部要求 |
| Query Adapter | Q0/Q1自然语言预览、原题完整保留、使用/省略字段清单、字符预算 | 只加入原题可追溯条件；不调用Retriever、不把完整JSON扔给BGE |

## 两种状态

Historical Observed只用当时实际累计证据；Enriched Analytical再加当轮已选原块最多24句，标posthoc_enrichment。所有Replay均不读Pool B或整题Qwen Claim标注，以避免未来上下文影响历史状态。Question-only模型条件可复用，因为它只读原题。

Replay中的医学结构为保守CPU词面候选；因此大量PICO与关系仍未知，没有通过字符串命中把条件标成已验证supported。这是V1的能力边界，不宣称已有临床冲突判别器。

## 实际回放

| 范围 | 结果 |
|---|---|
| 固定72题 | 150轮G2历史；两种状态共300条快照 |
| 额外展示 | Tempo5与Med3，共5轮/10条快照；Health117已在72题中 |
| 全部CPU Claim | 4572条，Observed 1502／Enriched 3070；不是822条Qwen Silver的重复推理 |
| 全部CPU候选关系 | 1798条，未确认医学真值 |
| 完整性缺失 | MedEvidence211第3轮累计证据视图缺失，沿用上一轮已见证据并标trace_complete=false |
| 自动确认临床条件 | 0项；仅记录字面提及或未知，不假装条件已满足 |
| 检查 | 310条快照通过来源、当前/未来隔离、跨题隔离与累计不下降检查 |

每轮保存before_judge和after_judge；前者的当前judge_decision为null，后者才接历史原判定。State不改历史Query或答案；原Trace完整引用保留。

未来Judge适配应读取state_input_views.jsonl：它在每轮Judge之前保存当时版本的Claim/来源/关系，不含被拒收的原建议。state_claims.jsonl是回放结束总表，可能追加后续来源位置，不能直接当作早期轮次的模型输入。state_events.jsonl另记每轮新增、未保留、未解决条件及原Judge。

## 三类医学材料如何适配

| Benchmark | 可表达的重点 | 当前缺口 |
|---|---|---|
| TempoMed | 病例条件、推荐句、指南年份分别存储 | 年份不是替代关系；缺少确切版本继承与条件匹配标签 |
| HealthContradict | 保存不同来源对同一结局的表述和剂量 | 网页噪声多，不能把相关疾病风险等同于治疗疗效 |
| MedEvidence | 分开保留各研究的干预、对照、结局、显著性 | 多研究综合与证据强度未实现；254篇固定视图只有摘要 |

## 未来接入约束

可以给Judge/Query Builder提供候选状态摘要；尚未在线启用。Study Design、时间适用范围及来源类别尚未可靠结构化，保持未知。先复核Claim语义、条件匹配和关系可比性，再固定同语料/模型/预算做单因素对照。

优先级建议：①先检查Extractor／Claim能否同时保住关键正反结论和比较条件；②再用人工确认的覆盖状态监督Judge停止；③最后比较Q0与Q1查询。当前回放未证明哪项能提高ACC，也不授权训练或在线消融。

## 验收问题5—10

5. 可保留原句/出处/数值与候选PICO/时间，未核实字段保留未知。
6. 可表达并保留候选冲突/条件差异/更新；尚未证明临床区分准确率。
7. CPU测试与真实回放检查累计、去重、未解决条件与历史隔离。
8. 当前限定输入可回放，不插入未来句/离线PoolB/答案。
9. 优先复核Extractor/Claim条件保留与Judge“已满足还是缺失”的对应，再讨论Query约束；这是建议，非新性能结论。
10. 已有旁路/预览工程基础，语义复核和用卡批准完成后才适合小规模在线消融。

**已验证**：出处/Schema/时间隔离与状态工程。**Silver**：Qwen的PICO/方向/关系候选，未经人工医学复核。**假设**：结构化状态能改善Gap和QA，本阶段未验证。
