# Tree04：T2-only检索与T3-Lite单行抽取结果

2026-11-21，两批独立批准并完成，结束即停止。**A的检索链可用，但还不能证明医学召回提升；B格式明显改善，原文依据仍不可靠，不建议扩106行或把标签接入索引。**

## 1. 实际运行范围

| 项目 | A：T2-only行级检索 | B：T3-Lite单行抽取 |
|---|---|---|
| 固定输入 | 56原Chunk、106推荐行＋4图注，精确去重57组；16查询 | V2实际失败的4个Unit，各输入1行 |
| 实际模型 | BGE-M3固定版，无Qwen/重排 | 原Qwen3-4B固定版，无LoRA |
| 实际执行 | 129段编码；3种方法×16题×2预算＝96份结果 | 4/4次调用，均自然结束 |
| GPU | GPU0，BF16、编码batch8 | GPU1，BF16/SDPA/greedy、batch1 |
| 真实成本 | 编码0.59秒；worker 51.32秒 | 输入4899/输出566 token；生成16.44秒；worker 73.29秒 |
| 显存峰值 allocated / reserved | 1.16 / 1.24 GiB | 7.82 / 7.89 GiB |
| 错误/停止 | 无OOM、超时或运行异常 | 无截断、OOM、超时或运行异常；4行均因原文支持问题拒收 |

worker时间包含30秒双次空卡检查及加载等开销；编码/生成耗时不能当完整建库时间。两卡分别执行，未把不同时间的峰值相加冒充同步峰值。A运行产物约31.67MiB，B约0.83MiB，均不含共用权重。原配置硬时限各600秒，B单次120秒；没有追加调用。

A的16条Query批量编码耗时0.029秒；逐题记录的共享CPU排序段为0.49—0.97毫秒，**未包含全部行排序、Token预算处理与原文恢复，不能当在线端到端检索延迟**，后者本批未单独计时。结构构建CPU时间0.148秒；新增向量文件共528,768字节，其他磁盘开销主要是来源映射和审核原文。

完整目录：[tree04_parallel_20261121_02](../artifacts/runs/02_research/07_treerag_reproduction/tree04_parallel_20261121_02/)。模型revision、代码Hash、配置和批准绑定分别保存在各分支Manifest与gpu_approval；旧CPU准备Manifest中的`gpu_used=false`是准备时状态，实际执行以`gpu_run_01/status.json`和新增运行产物Manifest为准。

## 2. A：能把行找出来，但映射回大Chunk后仍会损失优势

三种方法使用同16查询、相同56个原Chunk范围：Flat编码原Chunk；T0控制复用冻结旧标题向量；T2编码真实表头/栏目/推荐行，再以最高行分数映射回原Chunk。**本批没有LLM新标题、沿树意图扩展或前级重排**，因此主要验证行粒度和真实结构上下文，不是完整TreeRAG方法收益。

最终均按原Chunk ID去重、最多20块，使用原文拼接的精确4096/16384 Token预算，按排序前缀停，不截断正文、不跳过长块；不同原ID的重复正文仍保留。索引精确去重可逆，110个原Unit、56个原Chunk及重复位置未丢失。

### 来源提示诊断：不是医学Gold Recall

人工Gold目前为0。下表仅问：预先登记的**来源提示行及其继承上下文**是否完整出现在最终原Chunk中。按equivalence_id去重；每题全部来源提示覆盖才计1题。具体哪条推荐是必要医学证据、临床条件是否匹配，仍需人工确认。

| 查询类型 / 同一预算上限 | Flat BGE | 冻结旧标题控制 | T2-only |
|---|---:|---:|---:|
| 原文PICO，4096 | 4/12题 | 3/12题 | 4/12题 |
| 原文PICO，16384 | 12/12题 | 8/12题 | 12/12题 |
| 研究者条件探针，4096 | 1/4题 | 2/4题 | 1/4题 |
| 研究者条件探针，16384 | 3/4题 | 3/4题＋1题部分覆盖 | 4/4题 |

4096下，Flat/T2平均实际原文Token分别为：PICO 3699/3801、探针3721/3980。16384下三种方案全部先达到20块上限，平均实际原文约8.4K—9.1K，并没有填满16K。**不能把预算放宽后的改善全归因于行索引。**

4个条件探针单独看（覆盖数/来源提示数，非医学正确数）：

| 探针 | 4096：Flat / 旧标题 / T2 | 16384：Flat / 旧标题 / T2 |
|---|---|---|
| 门诊癌症＋COVID-19 | 8/8 · 8/8 · 0/8 | 8/8 · 8/8 · 8/8 |
| 住院、不吸氧 | 0/10 · 10/10 · 0/10 | 10/10 · 10/10 · 10/10 |
| 住院、吸氧WHO4–7 | 0/10 · 0/10 · 0/10 | 10/10 · 10/10 · 10/10 |
| 住院抗凝 | 0/4 · 0/4 · 4/4 | 0/4 · 2/4 · 4/4 |

例子：抗凝探针中，T2能把原登记的4种抗凝来源行带回，而Flat的Top20未完整带回这些行及上下文。这是值得审核的正向迹象。反例是门诊探针：T2原生行排序Top10已包含8种来源提示，但恢复成大Chunk并限制4K后，完整来源单元覆盖仍为0。**找到一条行与把该行全部必要原文交给下游，是两件事。**这里采用保守的完整来源/上下文口径，0也不等于正文中完全没有相关文字，更不等于已确认漏掉所有临床关键证据。

12条PICO本身出现在语料表格中，有自匹配优势；4条探针数量很少且来源提示不一定都是必要证据。因此正式Evidence Unit/Chunk Recall、临床条件命中与不匹配比例全部保留NA。历史完整T0使用另5道选择题、意图扩展和重排，单独保留，不能与当前控制版混称同协议复现。

**建议：保留A的技术实现和原文审核结果，先核对4个探针及相反条件；暂不直接接SetR或扩库。**4K未见总体优势，16K有有限来源级正向信号，尚不足以宣称提高医学证据召回。

[16题三路原文对照页（4096预算）](../artifacts/runs/02_research/07_treerag_reproduction/tree04_parallel_20261121_02/route_a_t2_only/gpu_run_01/candidate_comparison.html) · [两档预算完整候选](../artifacts/runs/02_research/07_treerag_reproduction/tree04_parallel_20261121_02/route_a_t2_only/gpu_run_01/retrieval_results.jsonl) · [来源提示逐题统计](../artifacts/runs/02_research/07_treerag_reproduction/tree04_parallel_20261121_02/final_audit_01/source_hint_diagnostics.jsonl)

## 3. B：简化后会写JSON，但仍会给错依据和补无据条件

4/4 JSON可解析、4/4 Schema合法、4/4 Unit/短引用ID有效。**4个主题都引用C1，但真正写主题的是T1；最终0/4行通过原文门控。**CPU没有替模型把C1改成T1，也没有删除错误条件后重新计为通过。

| 原表行 / Unit尾号 | C1实际说什么 | 新单行输出及问题 | 原V2双行状态 |
|---|---|---|---|
| Row3 / `ce34c1de` | Any patient | 主题引用C1；C1只有“任何患者”，没有抗病毒主题。无条件输出 | 所在批JSON错误 |
| Row4 / `0907d63a` | 未感染癌症患者，WHO0 | uninfected、WHO0有依据；主题仍引错C1 | 所在批JSON错误 |
| Row6 / `ad32225e` | 门诊癌症患者、COVID-19、WHO1–2 | ambulatory、WHO1–2有依据；额外加severe_or_critical无依据；主题引错C1 | 可解析但字段/来源拒收，曾无据填“不吸氧”等 |
| Row14 / `758715f4` | 住院癌症患者、COVID-19、不吸氧、WHO3 | hospitalized、不吸氧、WHO3有依据；额外填uninfected与本行无据且相冲突；主题引错C1 | 可解析但字段/来源拒收 |

总共13个标签断言：4个主题＋9个条件。其中7个条件有对应原文支持；6个不支持＝4个主题引用错误＋2个额外条件。它们是程序和assistant的来源对照，**不是13个独立医学Gold标签或医学准确率**。

WHO0、WHO1–2、WHO3被放在ordinal字段，并有真实表题确认量表身份；没有输出performance_status。真实4行未包含WHO/ECOG体能状态例子，不能声称已验证模型会区分所有体能量表。没有独立的吸氧阳性行对照；本次正确提到不吸氧，也不足以证明各种吸氧情况都可靠。

与旧双行相比，JSON和输出长度改善，旧门诊行的无据“不吸氧”本轮未再出现；但仍有重症/感染状态错误，主题引用仍4/4错。两轮同时改变了单行输入、稀疏协议和表头/量表上下文，**不能把改善单独归因于“改成一行”**。两轮这4行最终接收均为0。

有限字面规则没有提示额外已建模条件遗漏，不代表重要医学条件已提全。字段表尚不能完整表示自由Population和阳性COVID感染等，属于协议覆盖限制，不能记作模型漏检。不同研究比较/Outcome识别不在本批范围。

**建议：停止本批并冻结T3语义标签接入；不继续106行，不自动改Prompt、补GPU或换8B。**即使CPU确定性附加真实主题标题，也只能解决引用工程问题，不能消除重症/感染状态的语义错误。下一步如研究语义标签，应先由人工核对这些真实例子，再单独确定是否值得继续。

[4行原文、完整输出、字段错误和旧状态审核页](../artifacts/runs/02_research/07_treerag_reproduction/tree04_parallel_20261121_02/final_audit_01/single_row_review.html) · [逐行机器可读对照](../artifacts/runs/02_research/07_treerag_reproduction/tree04_parallel_20261121_02/final_audit_01/single_row_comparison.jsonl) · [原始4次调用/Token/耗时/显存](../artifacts/runs/02_research/07_treerag_reproduction/tree04_parallel_20261121_02/route_b_t3_lite/gpu_run_01/model_calls.jsonl)

## 4. 本轮结论与下一关口

| 问题 | 当前结论 | 下一步 |
|---|---|---|
| A已经足以证明更高正确证据召回吗？ | 不能。4K无总体优势，20块宽预算有来源提示优势 | 人工确认目标证据、条件与必要上下文；不要先扩大QA |
| B能可靠提主题和条件吗？ | 不能。格式已稳，仍有错引用和无据医学标签 | 保留失败样本，冻结语义建树扩大实验 |
| 把B标签接A？ | 当前不满足前提 | 不组合、不改索引 |
| 若后续人工检查仍无收益？ | 可冻结Tree路线 | 保留T2原文Evidence Unit供后续Evidence State复用 |

CPU验收重放通过：96份候选的ID/正文/来源/排序/精确Token预算，57向量组→110原Unit→56Chunk映射，4次原Prompt/输出与字段来源；100份受保护历史文件Hash不变。新增4个统计口径测试，全仓**907项CPU测试通过**。接口接收数、来源提示覆盖数和医学Gold指标分开，未修改Benchmark、旧输出、Baseline或SetR Pipeline。

两分支批准已关闭、两卡0MiB/0%/无计算进程；没有API、训练、QA或额外模型调用，不自动衔接下一阶段。

[验收与成本](../artifacts/runs/02_research/07_treerag_reproduction/tree04_parallel_20261121_02/final_audit_01/acceptance.json) · [逐次资源成本](../artifacts/runs/02_research/07_treerag_reproduction/tree04_parallel_20261121_02/final_audit_01/runtime_costs.json) · [CPU测试日志](../artifacts/runs/02_research/07_treerag_reproduction/tree04_parallel_20261121_02/final_audit_01/cpu_tests_after_gpu.log)
