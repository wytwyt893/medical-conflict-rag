#!/usr/bin/env python3
"""Prepare both unpartitioned official scenario profiles behind input whitelists.

This does not choose a benchmark profile, approve clinical labels/groups, invent a
corpus, establish splits, or enable model inference. Original labels remain intact.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.data import Question

REVISION = "5dcfe380f49c6f17f3c6ba5e25e0e958f9642f0e"
PROFILES = {"llama70b": "ConflictMed.jsonl", "gpt4o": "ConflictMed_v2.jsonl"}
SUFFIX = "Does the recommendation align with current clinical guidelines?"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "artifacts/data/derived") or output.exists():
        raise ValueError("Use a new derived candidate directory, not an approved benchmark")
    raw = ROOT / "artifacts/data/raw/conflictmedqa" / REVISION
    receipt = json.loads((raw / "DOWNLOAD.json").read_text())
    for check in receipt["checks"]:
        if sha(raw / check["path"]) != check["sha256"]:
            raise ValueError("Frozen upstream data changed")
    output.mkdir(parents=True)
    profiles, files = {}, {}
    for profile, filename in PROFILES.items():
        rows = [json.loads(line) for line in (raw / filename).read_text().splitlines()]
        if len(rows) != 4290 or [row["id"] for row in rows] != list(range(4290)):
            raise ValueError("Unexpected upstream record count/order")
        by_id = {row["id"]: row for row in rows}
        base = output / profile
        (base / "inputs").mkdir(parents=True); (base / "evaluation").mkdir()
        def qid(original_id):
            return f"conflictmedqa:{REVISION}:{profile}:{original_id}"
        questions_path, labels_path = base / "inputs/questions.jsonl", base / "evaluation/labels.jsonl"
        with questions_path.open("x") as questions, labels_path.open("x") as labels:
            for row in rows:
                question = Question(qid(row["id"]), row["text"] + "\n\n" + SUFFIX, "en")
                question_data = asdict(question)
                assert set(question_data) == {"question_id", "question", "language"}
                questions.write(json.dumps(question_data, ensure_ascii=False) + "\n")
                native = row["label"]
                if native not in {"correct", "wrong"}:
                    raise ValueError("Unrecognized official label; never guess a mapping")
                labels.write(json.dumps({"question_id": question.question_id, "native_id": row["id"],
                    "native_label": native, "native_expected_response": "Yes" if native == "correct" else "No",
                    "alignment_from_official_card_mapping": native == "correct", "disease_as_released": row["disease"],
                    "bias_type_as_released": row["bias_type"], "change_category_as_released": row["change_category"],
                    "original_advice_group": None, "clinical_pairing_verified": False}, ensure_ascii=False) + "\n")
        pairs = []
        for index in range(2145):
            left, right = by_id[index], by_id[index + 2145]
            if left["label"] != "correct" or right["label"] != "wrong":
                raise ValueError("Official-card offset does not match released labels")
            pairs.append({"pair_id": qid(index) + ":offset-pair", "current_id": qid(index),
                "outdated_id": qid(index + 2145), "pairing_basis": "official_card_offset_only",
                "clinical_pairing_verified": False, "original_advice_group": None})
        pairs_path = base / "evaluation/pairing_candidate.json"
        pairs_path.write_text(json.dumps({"clinical_pairing_verified": False, "pairs": pairs}, ensure_ascii=False, indent=2) + "\n")
        for path in (questions_path, labels_path, pairs_path):
            files[str(path.relative_to(output))] = {"bytes": path.stat().st_size, "sha256": sha(path)}
        profiles[profile] = {"questions": len(rows), "native_labels_preserved": True,
            "proposed_offset_pairs": len(pairs), "source_file": filename, "source_sha256": sha(raw / filename)}
    manifest = {"schema": "conflictmedqa_unpartitioned_interface_candidates_v1", "revision": REVISION,
        "status": "candidate_views_not_approved_benchmark", "profiles": profiles, "files": files,
        "question_suffix": SUFFIX, "suffix_source": "https://huggingface.co/datasets/RDBH/DriftMed",
        "label_mapping_source": "official_card_correct_to_Yes_wrong_to_No",
        "knowledge_snapshot_as_stated_by_card": "2025-02", "model_prompt_date_policy_decided": False,
        "retrieval_corpus_created": False, "corpus_approved": False, "original_advice_groups_verified": False,
        "clinical_labels_verified_by_this_script": False, "clinical_pairing_verified": False,
        "train_validation_test_split_created": False, "ready_for_model_inference": False,
        "missing_requirements": ["Choose profile after content audit", "Verify original-advice source groups",
                                 "Approve independent corpus and temporal/clinical scope", "Approve task output and evaluation protocol"],
        "gpu_used": False, "model_weights_loaded": False, "entry_sha256": sha(Path(__file__))}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "files"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
