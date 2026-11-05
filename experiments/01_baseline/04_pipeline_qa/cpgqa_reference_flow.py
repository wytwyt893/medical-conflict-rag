#!/usr/bin/env python3
"""Posthoc reference-preservation diagnostics for completed historical cpgQA runs.

Chunk/span coverage is not answer correctness: unannotated alternative passages
may support an answer too. Labels are opened after all model outputs are frozen.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.data import fingerprint, load_inputs


def span_covered(reference, evidence, original_text):
    start, end = reference["char_start"], reference["char_end"]
    if not 0 <= start < end <= len(original_text):
        raise ValueError("Reference span is outside the canonical original")
    spans = [(row["start"], row["end"]) for row in evidence
             if row["candidate_id"] == reference["chunk_id"]]
    return all(original_text[position].isspace() or any(left <= position < right for left, right in spans)
               for position in range(start, end))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run = (ROOT / args.run_dir).resolve()
    if not run.is_relative_to(ROOT / "artifacts/runs"):
        raise ValueError("Use a project run directory")
    if json.loads((run / "status.json").read_text())["state"] != "completed":
        raise ValueError("Posthoc evaluation requires completed frozen predictions")
    manifest = json.loads((run / "manifest.json").read_text())
    prepared = ROOT / manifest["config"]["prepared_data"]
    if fingerprint(prepared / "manifest.json")["sha256"] != manifest["data_manifest_sha256"]:
        raise ValueError("Prepared reference version changed")
    before = fingerprint(run / "predictions.jsonl")
    predictions = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
    traces = [json.loads(line) for line in (run / "traces.jsonl").read_text().splitlines()]
    if [row["question_id"] for row in predictions] != manifest["question_ids"]:
        raise ValueError("Predictions were dropped, duplicated or reordered")
    corpus, _ = load_inputs(prepared / "inputs")
    label_path = prepared / "evaluation/labels.jsonl"
    labels = {row["qid"]: row for row in [json.loads(line) for line in label_path.read_text().splitlines()]}
    diagnostics, counts = [], Counter()
    for prediction in predictions:
        qid = prediction["question_id"]
        label, turns = labels[qid], [row for row in traces if row["question_id"] == qid]
        primary, acceptable = label["source_chunk"], set(label["acceptable_source_chunks"])
        first = {hit["candidate"]["candidate_id"] for hit in turns[0]["retrieval_hits"]}
        history = {hit["candidate"]["candidate_id"] for turn in turns for hit in turn["retrieval_hits"]}
        selected = {key for turn in turns for key in (turn["setr_selected_ids"] or [])}
        final = set(prediction["final_working_set"])
        visible = prediction["final_evidence"]
        cited_ids = set(prediction["answer"]["citation_ids"]) if prediction["answer"] else set()
        cited = [row for row in visible if row["evidence_id"] in cited_ids]
        references = label["acceptable_evidence"]
        flags = {"primary_chunk_in_first_retrieval": primary in first,
            "acceptable_chunk_in_first_retrieval": bool(acceptable & first),
            "acceptable_chunk_in_any_retrieval": bool(acceptable & history),
            "acceptable_chunk_selected_in_any_turn": bool(acceptable & selected),
            "acceptable_chunk_in_final_working_set": bool(acceptable & final),
            "acceptable_reference_span_in_final_evidence": any(span_covered(ref, visible,
                corpus[ref["chunk_id"]].candidate.text) for ref in references),
            "acceptable_reference_span_in_cited_evidence": any(span_covered(ref, cited,
                corpus[ref["chunk_id"]].candidate.text) for ref in references),
            "valid_answer_record": prediction["answer"] is not None}
        for key, value in flags.items():
            counts[key] += int(value)
        diagnostics.append({"question_id": qid, "stop_reason": prediction["stop_reason"],
            "reference_chunks": sorted(acceptable), "flags": flags,
            "interpretation": "Missing reference coverage is a review signal, not proof that all alternative evidence or the answer is wrong."})
    if fingerprint(run / "predictions.jsonl") != before:
        raise ValueError("Predictions changed during posthoc evaluation")
    result = {"status": "completed_posthoc_reference_preservation_diagnostic", "questions": len(predictions),
        "denominator": "all_attempted_questions_including_invalid_model_outputs", "counts": dict(counts),
        "rates": {key: value / len(predictions) for key, value in counts.items()},
        "qa_accuracy_evaluated": False, "clinical_correctness_evaluated": False,
        "independent_conflict_benchmark_result": False, "gpu_used": False, "model_weights_loaded": False,
        "references_read_after_predictions_frozen": True,
        "labels": fingerprint(label_path), "predictions": before,
        "entry_sha256": fingerprint(Path(__file__))["sha256"], "cases": diagnostics}
    with (run / "reference_flow.json").open("x") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "cases"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
