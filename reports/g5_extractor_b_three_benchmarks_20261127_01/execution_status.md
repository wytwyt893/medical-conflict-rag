# G5过夜执行状态

> 阅读整理版（2026-12-01）。历史过程快照，保留原记录日期和结论；当前医学最终成绩以docs/G1–G5总表为准。
> [原始归档与同目录数据文件](<../../artifacts/runs/02_research/g5_extractor_b_three_benchmarks_20261127_01/execution_status.md>) · [最终G1–G5总表](<../../docs/g1_g5_status_matrix.md>)
> 文内仅写文件名的JSON/CSV及命令路径仍指原始运行目录；原始归档保持不变。

{'state': 'completed', 'stage': 'finished', 'completed': 721, 'total': 721, 'parent_pid': 2159668, 'physical_gpus': [0], 'elapsed_seconds': 69952.45689740288, 'timing_scope': 'GPU0 continuation only; earlier smoke/dual attempts preserved', 'updated_at': '2026-11-27T22:00:45.186281+08:00'}

复用Health65/81、Med135/284。

新Run：`artifacts/runs/03_benchmark/tempomed/full_document_wise_g5_20261127_01`。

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
        "question_id": "tempomed:74b6f2246dd44df0612e3