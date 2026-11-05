#!/usr/bin/env python3
"""Replay saved outputs through the current state machine without loading models.

Explicitly CPU/cached outputs, never new predictions. Every stage verifies the
same input identity; a query/pool/evidence mismatch stops instead of forcing replay.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.contracts import Candidate, IdentityError, LoopConfig, RawOutput, RetrievalHit, SourceRef
from medical_conflict_rag.data import fingerprint
from medical_conflict_rag.pipeline import run_simulation


def json_value(value):
    return json.loads(json.dumps(value, ensure_ascii=False))


class RecordedPorts:
    simulation = True

    def __init__(self, question, traces):
        self.question, self.traces, self.current = question, traces, None
        self.document_order_mode = ("per_turn" if any("reasoner_document_selection_history" in row for row in traces)
                                    else "none")

    def retrieve(self, query, turn):
        if not 1 <= turn <= len(self.traces):
            raise IdentityError("Replay requested an unrecorded turn")
        self.current = self.traces[turn - 1]
        if query != self.current["retrieval_query"] or turn != self.current["turn"]:
            raise IdentityError("Replay query changed; cached retrieval is not an online alternative")
        hits = []
        for row in self.current["retrieval_hits"]:
            candidate, source = dict(row["candidate"]), dict(row["candidate"]["source"])
            source["section_path"] = tuple(source["section_path"])
            candidate["source"] = SourceRef(**source)
            hits.append(RetrievalHit(Candidate(**candidate), row["rank"], row["score"]))
        return tuple(hits)

    def raw(self, key):
        value = self.current.get(key)
        if not value:
            raise IdentityError("Requested an output stage absent from the source trace: " + key)
        return RawOutput(**value)

    def select(self, question, candidates):
        if question != self.question or [row.candidate_id for row in candidates] != [row["candidate_id"] for row in self.current["candidate_pool"]]:
            raise IdentityError("Replay SetR input differs from its recorded candidate pool")
        return self.raw("setr_raw")

    def split(self, candidate):
        return [(row["start"], row["end"]) for row in self.current["sentence_map"] if row["candidate_id"] == candidate.candidate_id]

    def extract(self, question, sentences):
        if question != self.question or json_value([asdict(row) for row in sentences]) != self.current["sentence_map"]:
            raise IdentityError("Replay extractor input changed")
        return self.raw("extractor_raw")

    def check_view(self, question, evidence, key):
        if question != self.question or json_value([asdict(row) for row in evidence]) != self.current[key]:
            raise IdentityError("Replay evidence view changed at " + key)

    def judge(self, question, evidence):
        self.check_view(question, evidence, "judge_evidence_view")
        return self.raw("judge_raw")

    def answer(self, question, evidence, *, document_selection_history=None):
        self.check_view(question, evidence, "reasoner_evidence_view")
        if document_selection_history != self.current.get("reasoner_document_selection_history"):
            raise IdentityError("Replay reasoner document order changed")
        return self.raw("reasoner_raw")

    def answer_citation_id_map(self, evidence):
        self.check_view(self.question, evidence, "reasoner_evidence_view")
        return self.current.get("reasoner_citation_id_map")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "artifacts/runs") or output.exists():
        raise ValueError("Use a new CPU replay run directory")
    output.mkdir(parents=True)
    checks, source_hashes = [], {}
    for value in args.source_run:
        run = (ROOT / value).resolve()
        if not run.is_relative_to(ROOT / "artifacts/runs"):
            raise ValueError("Source must be a project run")
        if json.loads((run / "status.json").read_text())["state"] != "completed":
            raise ValueError("Replay completed source runs only")
        before = {name: fingerprint(run / name) for name in ("manifest.json", "traces.jsonl", "predictions.jsonl")}
        source_hashes[value] = before
        manifest = json.loads((run / "manifest.json").read_text())
        config = LoopConfig(**{key: value for key, value in manifest["config"]["loop"].items() if key != "notes"})
        predictions = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
        traces = [json.loads(line) for line in (run / "traces.jsonl").read_text().splitlines()]
        if [row["question_id"] for row in predictions] != manifest["question_ids"]:
            raise IdentityError("Source predictions missing or reordered")
        for prediction in predictions:
            case_traces = [row for row in traces if row["question_id"] == prediction["question_id"]]
            ports = RecordedPorts(prediction["question"], case_traces)
            state = run_simulation(prediction["question_id"], prediction["question"], config, ports)
            expected = {"stop_reason": state.stop_reason, "answer": json_value(state.final_answer),
                "final_working_set": list(state.working.candidate_ids), "history_count": len(state.history.ids),
                "final_evidence": json_value([asdict(row) for row in state.memory.view()])}
            if any(prediction[key] != value for key, value in expected.items()):
                raise IdentityError("Replayed final state differs from frozen source prediction")
            if len(state.traces) != len(case_traces):
                raise IdentityError("Replayed turn count changed")
            checks.append({"source_run": value, "question_id": prediction["question_id"], "status": "same_state_from_cached_outputs",
                           "stop_reason": state.stop_reason, "turns": len(state.traces), "gpu_used": False})
        if any(fingerprint(run / name) != expected for name, expected in before.items()):
            raise IdentityError("Source result changed during replay")
        print("[replayed]", value, len(predictions), flush=True)
    result = {"status": "cpu_cached_output_replay_passed", "executions_checked": len(checks),
        "unique_questions": len({row["question_id"] for row in checks}), "source_runs": source_hashes,
        "gpu_used": False, "model_weights_loaded": False, "reference_labels_read": False,
        "new_model_predictions_generated": False, "entry_sha256": fingerprint(Path(__file__))["sha256"]}
    with (output / "replay_checks.jsonl").open("x") as stream:
        for row in checks: stream.write(json.dumps(row) + "\n")
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "source_runs"}, indent=2))


if __name__ == "__main__":
    main()
