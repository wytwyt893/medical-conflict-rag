from pathlib import Path
from collections import Counter, defaultdict
import json, hashlib

root = Path("artifacts/data/derived")
source = root / "s2g_round2_stageA_20261130_01"
out = root / "s2g_round2_stageA_v3_20261130_01"

if out.exists():
    raise RuntimeError(f"Refusing overwrite: {out}")

def load(name):
    with (source / name).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def save(name, rows):
    with (out / name).open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

nli = load("pool_a_nli4ct_positive_candidates.jsonl")
drug = load("pool_b_drugcon_relations.jsonl")

states, auxiliary, rejected = [], [], []
counts = Counter()

for r in nli:
    ids = r["study_ids"]
    if len(ids) != 2 or len(set(ids)) != 2:
        counts["not_two_trials"] += 1
        continue

    evidence = r["evidence"]
    by_study = {
        sid: [e for e in evidence if e["trial_id"] == sid]
        for sid in ids
    }

    if any(not by_study[sid] for sid in ids):
        counts["missing_side"] += 1
        continue

    marker = "is the following statement entailed or contradicted? "
    if marker not in r["question"]:
        counts["question_parse_failed"] += 1
        continue

    statement = r["question"].split(marker, 1)[1].strip()
    if not statement:
        counts["empty_statement"] += 1
        continue

    sample_id = r["source_id"]
    split = r["original_split"]
    section = evidence[0]["section"]

    question = (
        f"Using the cited {section} evidence from BOTH clinical trials "
        f"{ids[0]} and {ids[1]}, summarize what EACH trial reports "
        f"regarding the following statement:\n{statement}\n"
        "Provide a separate evidence-grounded finding for each trial. "
        "Do not infer facts absent from the supplied passages."
    )

    base = {
        "source_dataset": "NLI4CT",
        "source_id": sample_id,
        "group_id": "nli4ct:" + sample_id,
        "study_ids": ids,
        "original_split": split,
        "original_nli_label": r["original_gold_label"],
        "question": question,
        "target_task": "s2g_sufficiency_gap",
        "derivation": "two_source_evidence_coverage_v1",
        "training_ready": False,
        "review_required": True,
        "split": "unassigned",
        "quality_note": (
            "Structural evidence-coverage supervision only; "
            "semantic sufficiency and clinical correctness not verified"
        )
    }

    positive = {
        **base,
        "state_id": sample_id + ":complete",
        "state_type": "complete",
        "visible_evidence": evidence,
        "target_candidate": {
            "sufficient": True,
            "gap_items": []
        }
    }

    missing_idx = int(
        hashlib.sha256(sample_id.encode()).hexdigest(), 16
    ) % 2

    missing = ids[missing_idx]
    retained = ids[1 - missing_idx]
    visible = by_study[retained]

    # 保守过滤：保留侧直接包含缺失试验ID时暂不判断
    if any(missing.lower() in e["text"].lower() for e in visible):
        rejected.append({
            "source_id": sample_id,
            "reason": "missing_trial_mentioned_in_retained_evidence"
        })
        counts["cross_trial_reference"] += 1
        continue

    negative = {
        **base,
        "state_id": sample_id + ":missing",
        "state_type": "missing_one_trial",
        "visible_evidence": visible,
        "missing_study_id": missing,
        "retained_study_id": retained,
        "target_candidate": {
            "sufficient": False,
            "gap_items": [{
                "category": "evidence_span",
                "target": missing,
                "slot": "trial_evidence",
                "description": (
                    f"The cited {section} evidence from clinical trial "
                    f"{missing} relevant to the question is missing."
                )
            }]
        }
    }

    # 确保完整/缺失状态属于同一问题，且缺失方没有可见证据
    assert positive["group_id"] == negative["group_id"]
    assert len(positive["visible_evidence"]) > len(visible)
    assert {e["trial_id"] for e in visible} == {retained}

    states.extend([positive, negative])
    counts[f"paired_{split}"] += 1

# DrugCon关系任务单独存放，避免混入S2G JSON标签
for r in drug:
    auxiliary.append({
        "source_dataset": "DrugCon-Bench",
        "source_id": r["source_id"],
        "study_ids": r["study_ids"],
        "claims": r["claims"],
        "target_task": "medical_claim_relation",
        "target": {
            "relation": r["original_gold_label"],
            "contextual_factors": r["contextual_factors"]
        },
        "factor_status": r["factor_label_status"],
        "split": "unassigned",
        "training_ready": False,
        "note": (
            "Null factors mean unannotated, not absence of differences. "
            "Auxiliary task requires separate training interface."
        )
    })

out.mkdir(parents=True)

save("pool_a_nli4ct_paired_candidates.jsonl", states)
save("pool_b_drugcon_aux_candidates.jsonl", auxiliary)
save("rejected_paired_candidates.jsonl", rejected)

report = {
    "stage": "A_v3",
    "training_started": False,
    "teacher_used": False,
    "training_ready": False,
    "nli4ct_state_count": len(states),
    "nli4ct_pair_count": len(states) // 2,
    "nli4ct_by_split": dict(counts),
    "drugcon_aux_count": len(auxiliary),
    "drugcon_relation_distribution": dict(
        Counter(x["target"]["relation"] for x in auxiliary)
    ),
    "rejected": len(rejected),
    "remaining_blockers": [
        "Semantic sufficiency not verified",
        "NLI4CT train/dev trial overlap",
        "Evidence Inference source split and evidence quality pending",
        "Study-level split assignment pending",
        "Round-2 Judge training format and auxiliary-task interface pending",
        "Cross-dataset and benchmark leakage checks pending"
    ]
}

(out / "summary.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, ensure_ascii=False, indent=2))
print("\n========== 配对样本预览 ==========")
for row in states[:2]:
    print(json.dumps({
        "state_id": row["state_id"],
        "state_type": row["state_type"],
        "question": row["question"][:300],
        "visible_trials": sorted({
            e["trial_id"] for e in row["visible_evidence"]
        }),
        "target_candidate": row["target_candidate"]
    }, ensure_ascii=False, indent=2))

print("\n输出目录:", out)
print("仅生成候选状态；尚未验收为训练Gold。")
