# Document-wise Extractor v1 — 实验归档

## 实验设计

- Joint A：所有候选句子一起提取
- Document-wise B：按照来源文档分别提取，再合并
- 其他组件：固定 Retriever、SetR、Judge、Reasoner 和 Loop
- HealthContradict：同一组完整 81 题

## 全量结果

| 指标 | Joint A | Document-wise B |
|---|---:|---:|
| Correct | 57/81 | 65/81 |
| Valid | 72/81 | 76/81 |
| Accuracy | 70.37% | 80.25% |
| Macro-F1 | 74.54% | 82.94% |
| Extractor Calls | 162 | 1046 |

配对分析：54 题都正确，11 题仅 B 正确，
3 题仅 A 正确，13 题都错误。

精确 McNemar 双侧 p = 0.057373。

## 已知局限

1. HealthContradict 没有用于本实验的句子级 Gold。
2. B 的 Extractor 调用成本显著增加。
3. B 仍然存在 Sentence ID outside this call 错误。
4. 结果属于当前项目的实验协议，不等于官方排行榜成绩。
5. 源码可能包含尚未整理的独立全量 A/B 临时调度补丁。

## 复现及归档说明

- 正式可执行配置仍位于 healthcontradict 目录。
- 本目录 configs/ 下是只读归档副本，不用于直接运行。
- 原始运行目录内的 source_snapshot.tar.gz 是当次运行的源码快照。
- code/ 保存的是执行本归档命令时的源码副本。
- 原有运行结果、备份、源码均未修改。
- 进入 Judge 阶段前，Document-wise v1 暂时冻结。
