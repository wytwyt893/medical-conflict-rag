#!/usr/bin/env python3
"""Read imported training provenance to qualify the cpgQA engineering measurements.

Exact recorded IDs establish historical train/validation membership. This does not
audit pretraining, paraphrases, hidden training data, or create a new benchmark split.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "artifacts/runs") or output.exists():
        raise ValueError("Use a new project run directory")
    path = ROOT / "data/training_rounds/round2/record_provenance.jsonl"
    queries = ROOT / "artifacts/data/prepared/cpgqa_engineering_v1/inputs/questions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    cpgqa = [row for row in rows if row["source_dataset"] == "cpgqa"]
    by_id = {row["id"]: row for row in cpgqa}
    if len(by_id) != len(cpgqa):
        raise ValueError("Repeated training provenance ID needs explicit review")
    questions = [json.loads(line)["question_id"] for line in queries.read_text().splitlines()]
    groups = {}
    for row in cpgqa:
        groups.setdefault(row["group_id"], set()).add(row["output_split"])
    cross_split_groups = [group for group, splits in groups.items() if len(splits) > 1]
    groups_total = len(groups)
    subsets = {}
    for name, ids in [("all_1097", questions), ("first_10", questions[:10]), ("first_50", questions[:50])]:
        subsets[name] = {"questions": len(ids), "recorded_round2_membership": dict(Counter(
            by_id[key]["output_split"] if key in by_id else "not_found_in_imported_provenance" for key in ids))}
    result = {"status": "historical_question_id_overlap_audited", "dataset": "cpgQA",
        "membership_source": str(path.relative_to(ROOT)), "source_sha256": sha(path),
        "question_file_sha256": sha(queries), "subsets": subsets,
        "original_source_groups": groups_total, "source_groups_crossing_recorded_splits": cross_split_groups,
        "model_weights_loaded": False, "gpu_used": False, "new_split_created": False,
        "pretraining_or_paraphrase_contamination_audited": False,
        "inference_labels_changed_or_passed_to_model": False,
        "interpretation": "Reported cpgQA pipeline/selection measurements are historical engineering results; do not claim independent generalization. Round3 inherits the selected round2 parent according to the registered asset lineage.",
        "entry_sha256": sha(Path(__file__))}
    output.mkdir(parents=True)
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
