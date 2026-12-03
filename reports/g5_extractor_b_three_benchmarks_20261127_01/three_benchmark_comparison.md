# G5 Document-wise Extractor-B：三Benchmark对照

> 阅读整理版（2026-12-01）。补跑前的旧汇总：TempoMed为542/721，不能作为补跑后的最终成绩；最终为561/721，见G1–G5总表。
> [原始归档与同目录数据文件](<../../artifacts/runs/02_research/g5_extractor_b_three_benchmarks_20261127_01/three_benchmark_comparison.md>) · [最终G1–G5总表](<../../docs/g1_g5_status_matrix.md>)
> 文内仅写文件名的JSON/CSV及命令路径仍指原始运行目录；原始归档保持不变。

更新：2026-11-27T22:02:00.262248+08:00。当前TempoMed：completed，已提交721/721；不将部分进度算全量成绩。

| Benchmark | G1 ACC | G2 ACC | G3 ACC | G5正确/总数 | G5有效/无效 | G5 ACC | G5−G1 |
|---|---|---|---|---|---|---|---|
| tempomed | 75.73% | 79.61% | 78.92% | 542/721 | 691/30 | 75.17% | -4题 / -0.55pp |
| healthcontradict | 70.37% | 83.95% | 79.01% | 65/81 | 76/5 | 80.25% | +8题 / +9.88pp |
| medevidence | 48.59% | 50.00% | 47.89% | 135/284 | 279/5 | 47.54% | -3题 / -1.06pp |

| 组 | 三库Macro ACC | 1086题Micro ACC | 正确/1086 |
|---|---|---|---|
| G1 | 64.90% | 68.23% | 741 |
| G2 | 71.19% | 72.19% | 784 |
| G3 | 68.61% | 70.81% | 769 |
| G5 | 67.65% | 68.32% | 742 |

HealthContradict和MedEvidence复用已完成旧Run，禁止重复推理；TempoMed为本次新执行。跨数据集一致收益：未表现三库一致提高。三个不同标签空间的Macro-F1不直接平均成合并F1。

## 配置和归因

G5固定BGE-M3、SetR602、原Qwen3-4B无LoRA，仅按document_id拆分Extractor调用；每题4轮Top20，完整原问题＋上轮全部Gap，原来源和严格ID校验。所有G5沿用已完成Med-B的预算：SetR16K/20K/4K；Extractor/Judge48K/52K/1K；Reasoner32K/36K/1K。无新Prompt、重复惩罚或格式修复。

G1与G5：同BGE索引和SetR602，但Tempo/Med原G1的E/J为32K、回答16K，新G5为48K/32K，不是严格单变量；Health G1原本就是48K/32K，接口与模型保持，仅分文档方式改变，需结合归档源码/实际Prompt差异核查，部署/数值差异仍不能排除。G2/G3另有合作方Retriever、工程补跑；G3还改Judge权重与文本输入协议。旧G1/G2/G3保留11月18日定义，不混用G0命名。

## 逐题变化与停止

配对变化、平均/中位轮次、T1–T4分布、充分/max_turns、P95耗时、逐角色调用、Token及原句统计见metrics.json及两张CSV。G2回答重放保留原Trace停止代码；无效/E不从主ACC分母移除，Tempo E单列合法弃答。Macro-F1沿用既有证据检查口径：Tempo A–D，E/无效计漏答；Health yes/no；Med5类别。

## 尚未完成与恢复

全部G5已有完整结果；无需恢复。

检查进度：`cat artifacts/runs/03_benchmark/tempomed/full_document_wise_g5_20261127_01/status.json`。若关键故障停止，先检查日志与原因；不能自动重启。

用户明确同范围恢复后，准确命令：

```bash
artifacts/envs/inference/bin/python -B -u experiments/03_benchmark/tempomed/document_wise_g5.py --run artifacts/runs/03_benchmark/tempomed/full_document_wise_g5_20261127_01 --execute --resume --renew-same-scope-approval
```

恢复只选未有完整predictions行的题；所有旧批次/半题Trace保留独立路径。不得未经用户确认自行执行恢复命令。

## TempoMed单卡Smoke实测

```json
{
  "passed": true,
  "questions": 5,
  "score": {
    "scope": "fixed_corpus_mcq_adaptation",
    "denominator": 5,
    "counts": {
      "correct": 5
    },
    "accuracy": 1.0,
    "simulation_check_accuracy": null,
    "per_variant": {
      "shuffle_1": {
        "denominator": 5,
        "counts": {
          "correct": 5
        },
        "accuracy": 1.0
      }
    },
    "medical_support_evaluated": false,
    "details": [
      {
        "question_id": "tempomed:74b6f2246dd44df0612e3e1b24d56f6837d6428c:idx:0:view:shuffle_1",
        "variant": "shuffle_1",
        "status": "correct",
        "predicted_display_option": "C",
        "correct_display_option": "C"
      },
      {
        "question_id": "tempomed:74b6f2246dd44df0612e3e1b24d56f6837d6428c:idx:1:view:shuffle_1",
        "variant": "shuffle_1",
        "status": "correct",
        "predicted_display_option": "D",
        "correct_display_option": "D"
      },
      {
        "question_id": "tempomed:74b6f2246dd44df0612e3e1b24d56f6837d6428c:idx:2:view:shuffle_1",
        "variant": "shuffle_1",
        "status": "correct",
        "predicted_display_option": "D",
        "correct_display_option": "D"
      },
      {
        "question_id": "tempomed:74b6f2246dd44df0612e3e1b24d56f6837d6428c:idx:3:view:shuffle_1",
        "variant": "shuffle_1",
        "status": "correct",
        "predicted_display_option": "C",
        "correct_display_option": "C"
      },
      {
        "question_id": "tempomed:74b6f2246dd44df0612e3e1b24d56f6837d6428c:idx:4:view:shuffle_1",
        "variant": "shuffle_1",
        "status": "correct",
        "predicted_display_option": "A",
        "correct_display_option": "A"
      }
    ]
  },
  "valid": 5,
  "question_seconds": [
    87.88828326994553,
    152.4890158821363,
    37.89766881708056,
    31.226676082005724,
    24.518728598952293
  ],
  "mean_qa_seconds": 66.80407453002408,
  "mean_turns": 1.8,
  "document_calls": 12,
  "role_calls": {
    "setr": 9,
    "extractor": 12,
    "judge": 9,
    "reasoner": 5
  },
  "single_gpu_linear_hours": 13.379371593374268,
  "dual_gpu_ideal_hours": 6.689685796687134,
  "caveat": "First5 engineering Smoke, not representative random sample; ideal dual excludes imbalance/load/long-tail. No early cutoff.",
  "smoke_predictions_reused": true,
  "checked_at": "2026-11-27T02:27:57.191305+08:00"
}

```
