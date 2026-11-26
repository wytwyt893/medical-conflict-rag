

![alt text](image.png)


# MedEvidence qid3：补证据实验结论

## 原始问题
多发性硬化患者使用胆碱酯酶抑制剂后，
自评记忆改善的比例相对安慰剂是更高、更低还是相同？

## 原始错误
- SetR：成功选中两篇相关研究
- Extractor：只保留第一篇研究的 S9
- Judge：sufficient=true，停止检索
- Reasoner：higher
- Gold：uncertain effect

## A/B/C 实验

| 组别 | 操作 | 回答 | 引用 |
|---|---|---|---|
| A | 原始 S9 | higher | E1 |
| B | 补入 S19、S22、S25 | higher | E1 |
| C | B 的证据反转顺序 | higher | E1 |

## 阶段性结论
1. 已确认 Extractor 漏掉第二篇研究的重要结果句。
2. 补回这三句没有修复最终答案。
3. 改变证据顺序也没有改变最终答案。
4. Reasoner 未在输出中体现第二篇研究的结果。
5. 目前不能判断该现象在全部测试题中是否普遍。

## 实验文件
artifacts/runs/02_research/qid3_ab_replay_20261125_01/

## 后续
暂时停止 qid3 单题实验。
从现有疑似证据遗漏案例中选择少量其他题，
检查是否存在相似现象。
EOF
