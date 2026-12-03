# G5配置与已有结果复用检查

> 阅读整理版（2026-12-01）。历史过程快照，保留原记录日期和结论；当前医学最终成绩以docs/G1–G5总表为准。
> [原始归档与同目录数据文件](<../../artifacts/runs/02_research/g5_extractor_b_three_benchmarks_20261127_01/g5_config_audit.md>) · [最终G1–G5总表](<../../docs/g1_g5_status_matrix.md>)
> 文内仅写文件名的JSON/CSV及命令路径仍指原始运行目录；原始归档保持不变。

新增仅TempoMed721，先原前5题单卡完整链路，成功后复用5条完整结果，仅对剩余题分卡。已有Health81、Med284均完整、最终score与CPU评分一致、文档调用与模型日志对齐且Joint回退0，沿原路径复用。

模型：{"bge": "/data/wyt/medical_conflict_rag/artifacts/models/bge_m3/5617a9f61b028005a4858fdac845db406aefb181", "qwen": "/data/wyt/medical_conflict_rag/artifacts/models/qwen3_4b_instruct_2507/modelscope_20261030_01", "setr": "/data/setr_repro/outputs/medical_setr/checkpoints/round3_zh_e1_parent_ep1_v1/checkpoint-602", "bge_revision": "5617a9f61b028005a4858fdac845db406aefb181"}。

有效预算：{"setr": {"input_limit": 16384, "context_limit": 20480, "max_new_tokens": 4096}, "extractor": {"input_limit": 49152, "context_limit": 53248, "max_new_tokens": 1024}, "judge": {"input_limit": 49152, "context_limit": 53248, "max_new_tokens": 1024}, "reasoner": {"input_limit": 32768, "context_limit": 36864, "max_new_tokens": 1024}}。SetR身份由原8份文件Hash验证；真实Prompt、源码与输入Hash在新run manifest/source snapshot。没有加载27B/S2G LoRA，没有新Embedding或外部API。

G1/G5在Tempo/Med的预算差异明确保留，不为凑单变量悄悄修改已完成G5。Health长度相同，但不将跨日期运行与部署差异完全当作不存在。G2/G3只做描述性对照。

复用状态：{
  "healthcontradict": {
    "run": "artifacts/runs/03_benchmark/healthcontradict/full_document_wise_parallel_20261126_02",
    "state": "completed_reused",
    "score": {
      "total": 81,
      "correct": 65,
      "valid": 76,
      "invalid_or_missing": 5,
      "missing": 0,
      "accuracy_all": 0.8024691358024691,
      "valid_coverage": 0.9382716049382716,
      "macro_f1_all": 0.8294194390084801,
      "official_valid_subset": {
        "total": 76,
        "accuracy": 0.8552631578947368,
        "macro_f1": 0.8550372810820184,
        "scope": "官方有效类别子集的数学口径；非官方提示词/解析器完整复现"
      }
    },
    "questions": 81,
    "document_calls": {
      "T1": 424,
      "T2": 225,
      "T3": 214,
      "T4": 183
    },
    "joint_fallback_turns": 0,
    "role_calls": {
      "setr": 205,
      "extractor": 1046,
      "judge": 201,
      "reasoner": 76
    },
    "elapsed_seconds": 8294.339336309116,
    "mean_question_seconds": 101.70100265302132,
    "models": {
      "bge_m3": "artifacts/models/bge_m3/5617a9f61b028005a4858fdac845db406aefb181",
      "setr_round3_epoch1": "/data/setr_repro/outputs/medical_setr/checkpoints/round3_zh_e1_parent_ep1_v1/checkpoint-602",
      "qwen3_4b_instruct_2507": "artifacts/models/qwen3_4b_instruct_2507/modelscope_20261030_01"
    },
    "log": "experiments/03_benchmark/healthcontradict/extractor_ab_archive_20261126_01/logs/hc_full_docwise_parallel.log"
  },
  "medevidence": {
    "run": "artifacts/runs/03_benchmark/medevidence/full_document_wise_parallel_20261126_01",
    "state": "completed_reused",
    "score": {
      "total": 284,
      "correct": 135,
      "valid": 279,
      "invalid_or_missing": 5,
      "missing": 0,
      "accuracy_all": 0.4753521126760563,
      "valid_coverage": 0.9823943661971831,
      "macro_f1_all": 0.40269581841621066
    },
    "questions": 284,
    "document_calls": {
      "T1": 631,
      "T2": 307,
      "T3": 280,
      "T4": 247
    },
    "joint_fallback_turns": 0,
    "role_calls": {
      "setr": 706,
      "extractor": 1465,
      "judge": 703,
      "reasoner": 280
    },
    "elapsed_seconds": 24894.658580166986,
    "mean_question_seconds": 87.51296622480568,
    "models": {
      "bge_m3": "artifacts/models/bge_m3/5617a9f61b028005a4858fdac845db406aefb181",
      "setr_round3_epoch1": "/data/setr_repro/outputs/medical_setr/checkpoints/round3_zh_e1_parent_ep1_v1/checkpoint-602",
      "qwen3_4b_instruct_2507": "artifacts/models/qwen3_4b_instruct_2507/modelscope_20261030_01"
    },
    "log": "artifacts/tmux/med_docwise_b_20261126_01/run.log"
  }
}
