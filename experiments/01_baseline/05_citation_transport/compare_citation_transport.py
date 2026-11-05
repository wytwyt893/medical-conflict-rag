#!/usr/bin/env python3
"""Check an explicit citation-transport regression without reading reference labels.

Native outputs, stable evidence identities and all pre-answer stages are compared.
Answer semantics and clinical quality are not inferred from valid JSON or tokens.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIELDS = ["retrieval_query", "candidate_pool", "setr_messages", "setr_raw", "setr_selected_ids",
          "sentence_map", "extractor_raw", "extracted_evidence", "judge_evidence_view", "judge_raw",
          "sufficiency", "gap_items", "working_set_after", "evidence_changes"]


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def compare(old, new):
    for run in (old, new):
        if json.loads((run / "status.json").read_text())["state"] != "completed":
            raise ValueError("Compare completed frozen runs only")
    left, right = (json.loads((run / "manifest.json").read_text()) for run in (old, new))
    for key in ("question_ids", "data_manifest_sha256", "models", "setr_files", "prompts", "s2g_reference_commit"):
        if left[key] != right[key]:
            raise ValueError("Uncontrolled source/model/prompt difference: " + key)
    lcfg, rcfg = dict(left["config"]), dict(right["config"])
    old_gpu, new_gpu = lcfg.pop("physical_gpu"), rcfg.pop("physical_gpu")
    lcfg["generation"] = dict(lcfg["generation"]); rcfg["generation"] = dict(rcfg["generation"])
    old_mode = lcfg["generation"].pop("citation_id_mode", "stable")
    new_mode = rcfg["generation"].pop("citation_id_mode", "stable")
    if lcfg != rcfg or (old_mode, new_mode) != ("stable", "call_local"):
        raise ValueError("Only citation mode and recorded physical card may differ")
    ltraces, rtraces = (rows(run / "traces.jsonl") for run in (old, new))
    lmap = {(row["question_id"], row["turn"]): row for row in ltraces}
    rmap = {(row["question_id"], row["turn"]): row for row in rtraces}
    if len(lmap) != len(ltraces) or len(rmap) != len(rtraces):
        raise ValueError("Duplicate trace question/turn")
    differences = []
    for key in sorted(set(lmap) | set(rmap)):
        if key not in lmap or key not in rmap:
            differences.append({"question_turn": key, "fields": ["turn_presence"]})
            continue
        fields = [field for field in FIELDS if lmap[key].get(field) != rmap[key].get(field)]
        if fields:
            differences.append({"question_turn": key, "fields": fields})
    summaries = []
    for run in (old, new):
        calls = [row for row in rows(run / "model_calls.jsonl") if row["role"] == "reasoner"]
        predictions = rows(run / "predictions.jsonl")
        summaries.append({"run": str(run.relative_to(ROOT)), "questions": len(predictions),
            "valid_answer_records": sum(row["answer"] is not None for row in predictions),
            "stop_reasons": dict(Counter(row["stop_reason"] for row in predictions)),
            "reasoner_calls": len(calls), "reasoner_output_tokens": sum(row["output_tokens"] for row in calls),
            "reasoner_length_stops": sum(row.get("raw", {}).get("finish_reason") == "length" for row in calls)})
    return {"status": "completed_citation_transport_regression_comparison", "old": summaries[0], "new": summaries[1],
        "same_frozen_questions_models_prompts_budgets": True,
        "physical_cards": {"old": old_gpu, "new": new_gpu},
        "pre_answer_stages_identical": not differences, "pre_answer_differences": differences,
        "reference_labels_read": False, "qa_correctness_evaluated": False,
        "speed_benchmark_claimed": False,
        "interpretation": "Transport validity/length diagnostics only. Changed citation tokens can change answer wording and cited subset; semantic support still needs review."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-run", required=True)
    parser.add_argument("--new-run", required=True)
    args = parser.parse_args()
    old, new = (ROOT / args.old_run).resolve(), (ROOT / args.new_run).resolve()
    if not all(run.is_relative_to(ROOT / "artifacts/runs") for run in (old, new)):
        raise ValueError("Use project run directories")
    result = compare(old, new)
    with (new / "citation_transport_comparison.json").open("x") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
