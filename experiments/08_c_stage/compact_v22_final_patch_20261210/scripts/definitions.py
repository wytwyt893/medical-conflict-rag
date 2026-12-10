from util import ROOT,save
# Chinese name and exact denominator or scope for the downstream tables.
TABLE="""JSON Parse Rate|JSON解析率|可解析且含claims数组的Evidence/已生成Evidence
Evidence Coverage|证据覆盖率|有至少一条保留命题的Evidence/已生成Evidence
Field Declaration Rate|字段声明率|声明字段数/原始命题×11
Required Declaration Rate|必要字段声明率|已声明的必要字段/按预测类型矩阵的必要字段
Required Completeness|必要字段完整率|有效观察到的必要字段/必要字段
Enum Validity|枚举合法率|合法的已观察枚举值/已观察枚举字段
Field State Validity|字段状态合法率|使用四种合法状态的字段/已声明字段
Source Locatability|原文引用定位率|所有引用可定位的字段/历史V1已观察字段
Claim Retention Rate|命题保留率|至少一项有效实质字段的命题/原始预测命题
Masked Field Rate|字段屏蔽率|历史审计判为失败或未声明的字段/原始字段槽
Gold Claim Count|标准命题数|当前样本参考命题合计
Predicted Claim Count|预测命题数|字段屏蔽后仍保留的命题数
Claim Count Accuracy|命题数量准确率|解析成功且保留数等于参考数的Evidence/已生成Evidence
Identity Precision|命题识别精确率|无歧义身份匹配数/保留命题数，词面代理
Identity Recall|命题识别召回率|无歧义身份匹配数/参考命题数，词面代理
Identity F1|命题识别F1|2×身份匹配数/预测与参考数之和
Over-splitting Rate|过度拆分率|NA，数量不能证明同一命题被拆开
Under-splitting Rate|不足拆分率|NA，数量不能证明多个命题被合并
Duplicate Claim Rate|重复命题率|同Evidence重复的11字段值向量/保留命题
Ambiguous Alignment Rate|歧义匹配率|移除配对仍可得到同分最优解的边数/参考命题
Legacy Claim F1|旧版严格匹配F1|原V1命题匹配规则
Semantic Field Precision|字段语义精确率|对齐且有限归一后一致的有效字段/全部有效预测值，文本代理
Semantic Field Recall|字段语义召回率|上述一致字段/全部参考观察字段
Semantic Field F1|字段语义F1|2×一致字段数/预测与参考观察字段总数
Statement Type Accuracy|命题分类准确率|类型一致/身份对齐命题
Statement Type Macro F1|命题分类宏F1|对齐命题内对参考或预测出现的类别求宏平均
Polarity Direction Accuracy|极性方向准确率|正负中立一致/已对齐且有参考极性的命题
Polarity Adjacent Accuracy|极性相邻准确率|同方向且相差不超过一档/上述极性分母
Polarity Exact Accuracy|极性精确准确率|七级值一致/上述极性分母
Conditional Field Recall|条件字段召回率|对齐命题中人口限制对照字段匹配/参考观察的上述字段
Field State Accuracy|字段状态准确率|审计状态与参考一致/对齐命题×11
Quantitative Accuracy|定量信息准确率|数值及单位序列一致/对齐命题中参考有定量结果
Condition Binding Accuracy|条件绑定准确率|所有条件值一致且逐字段共享参考引用/已配对且有条件的命题，保守代理
Source Semantic Support|引用语义支持率|值匹配并共享参考原文片段/已配对且观察到的预测字段，严格锚点代理，其他进入待审
Semantic Completeness|整体语义完整率|允许动宾边界和程度跨字段保留后完整匹配/身份对齐命题，构造参考代理
Strict Claim Semantic F1|严格命题语义F1|2×整体匹配命题/预测与参考数之和，非人工判定
Conflict-ready Rate|冲突判断就绪率|核心三元组及极性齐全/保留的结果或推荐命题
Relation-ready Rate|关系判断就绪率|有合法类别及三元组/保留命题，未测试下游
Legacy Field F1|旧版字段匹配F1|原V1字段匹配规则
Evidence Count|证据数量|该列完成样本数
Inference Calls|推理调用次数|该组使用的原始调用；Repair与无Repair共享，不可相加
Total Generation Time|总生成耗时|生成秒数之和
Mean Evidence Latency|平均证据生成耗时|生成秒数/证据数
Mean Claim Latency|平均命题摊销生成耗时|生成秒数/原始生成命题数
Input Tokens|输入Token总量|真实聊天模板输入总长
Output Tokens|输出Token总量|含终止符的生成Token总数
Mean Output Tokens|平均输出Token|输出Token/调用数
Peak Allocated VRAM|峰值分配显存|实际分配GiB最高值
Peak Reserved VRAM|峰值预留显存|实际预留GiB最高值
Throughput|证据生成吞吐量|证据数/总生成秒数
Truncation Rate|输出截断率|以长度上限结束/调用数
Repair Events|后处理修改次数|确定性修改事件，不计跳过
Repair Latency|后处理耗时|逐Evidence后处理含验证的秒数之和
End-to-end Latency|端到端Pipeline耗时|生成加相应后处理的平均秒数；不含模型加载排队及磁盘耗时"""
DEFS={a:{"zh":b,"purpose":c} for a,b,c in (s.split("|") for s in TABLE.splitlines())}
if __name__=="__main__":save(ROOT/"reports/metric_definitions.json",DEFS)

