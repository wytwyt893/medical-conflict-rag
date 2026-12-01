#!/usr/bin/env python3
"""O5d: CPU-only Oracle + original Gap state machine integration."""
import sys
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

R = Path("/data/wyt/medical_conflict_rag")
A = R / "artifacts/oracle_audits"

sys.path.insert(0, str(R / "src"))
sys.path.insert(0, str(R / "experiments/03_benchmark/tempomed"))
sys.path.insert(0, str(R / "experiments/oracle_bridge"))

# Imports execute the already-passing O5b/O5c CPU checks.
import o5c_hook_integration as c
# Python 3.10 compatibility for isolated Oracle test.
import importlib
sys.modules.setdefault('tomllib', importlib.import_module('pip._vendor.tomli'))
from run_gap_selection import ADAPTER
from medical_conflict_rag import pipeline_oracle_bridge

class GapOraclePorts(ADAPTER.GapAwarePorts):
    """Original Gap state manager + frozen O5c Oracle ports."""

    extractor_mode = "joint"
    document_order_mode = "per_turn"
    simulation = False
    runtime = {"model_weights_loaded": True, "gpu_used": True}

    def __init__(self, recorded):
        super().__init__(recorded)
        self.recorded = recorded

    def retrieve(self, query, turn):
        # Crucial: original Gap state transition is performed.
        return super().retrieve(query, turn)

    def select(self, question, candidates):
        return self.recorded.select(question, candidates)

    def split(self, candidate):
        return self.recorded.split(candidate)

    def extract(self, question, sentences):
        return self.recorded.extract(question, sentences)

    def judge(self, question, evidence):
        return self.recorded.judge(question, evidence)

    def answer(self, question, evidence, **kwargs):
        return self.recorded.answer(
            question, evidence, **kwargs
        )

    def answer_citation_id_map(self, evidence):
        return self.recorded.answer_citation_id_map(evidence)

    def oracle_sentence_additions(
        self, question_id, turn, sentences, picked
    ):
        return self.recorded.oracle_sentence_additions(
            question_id, turn, sentences, picked
        )

results = []

# Temporarily bind Oracle Pipeline in this isolated process.
original_runner = ADAPTER.run_pipeline
ADAPTER.run_pipeline = pipeline_oracle_bridge.run_pipeline

try:
    for qid, plan in c.plans.items():
        rows = sorted(
            c.z.by_q[qid], key=lambda row: row["turn"]
        )
        recorded = c.OraclePorts(rows, plan)
        ports = GapOraclePorts(recorded)
        question = c.z.query_rows[qid]["question"]

        try:
            ADAPTER.run_gap_pipeline(
                qid, question, c.z.config, ports
            )
            raise RuntimeError(
                "STOP: expected turn-2 Judge boundary"
            )
        except c.JudgeBoundary:
            pass

        if ports.turn != 2:
            raise RuntimeError("STOP: wrong Gap turn")

        print("\n=== O5d STATE DIAGNOSTIC ===", flush=True)
        print("qid =", qid, flush=True)
        print("gap_turn =", ports.turn, flush=True)
        print("gap_traces_count =", len(ports.traces), flush=True)
        print("gap_trace_turns =",
              [t.get("turn") for t in ports.traces], flush=True)
        print("previous_turn =",
              ports.previous.get("turn")
              if ports.previous else None, flush=True)
        print("recorded_turn =", recorded.current().get("turn"),
              flush=True)
        print("recorded_calls =", recorded.calls, flush=True)
        print("oracle_calls =", recorded.oracle_calls, flush=True)

        # The pipeline records the interrupted turn-2 trace
        # before propagating the intentional JudgeBoundary.
        # Validate both records instead of assuming only one.
        if [t.get("turn") for t in ports.traces] != [1, 2]:
            raise RuntimeError(
                "STOP: unexpected Gap trace turn sequence"
            )

        first, interrupted = ports.traces

        if (
            first.get("question_id") != qid
            or first.get("judge_raw") is None
            or first.get("sufficiency") is not False
        ):
            raise RuntimeError(
                "STOP: first-turn Judge trace incomplete"
            )

        if ports.previous != interrupted:
            raise RuntimeError(
                "STOP: Gap previous does not match last trace"
            )

        if (
            interrupted.get("question_id") != qid
            or interrupted.get("judge_raw") is not None
        ):
            raise RuntimeError(
                "STOP: interrupted turn unexpectedly has Judge output"
            )

        print("FIRST_TURN_TRACE=VERIFIED")
        print("TURN2_INTERRUPTED_TRACE=VERIFIED")

        expected_gap = ADAPTER.goals_from_previous_trace(
            ports.traces[0], qid, 2
        )
        if ports.context != expected_gap:
            raise RuntimeError(
                "STOP: Gap context mismatch"
            )

        if recorded.oracle_calls != 1:
            raise RuntimeError(
                "STOP: Oracle injection missing"
            )

        expected_view = c.shadows[qid][
            "oracle_judge_evidence"
        ]
        if c.z.canonical(
            recorded.captured_judge_view
        ) != c.z.canonical(expected_view):
            raise RuntimeError(
                "STOP: Oracle Judge evidence mismatch"
            )

        results.append({
            "question_id": qid,
            "original_gap_manager": True,
            "first_trace_accepted": True,
            "turn_2_gap_verified": True,
            "oracle_injected": True,
            "oracle_judge_view_verified": True,
            "status": "PASS"
        })

finally:
    ADAPTER.run_pipeline = original_runner

out = A / (
    "o5d_gap_" +
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
out.mkdir(parents=True, exist_ok=False)

report = {
    "phase": "O5d",
    "status": "CPU_GAP_INTEGRATION_PASS",
    "targets": results,
    "scope": (
        "Historical upstream replay with original "
        "Gap state manager and Oracle pipeline"
    ),
    "limitations": [
        "Recorded role outputs, not real model generation",
        "Real ExtractorGapPorts prompts not exercised",
        "Future-query retrieval cache not implemented",
        "Live GPU runner still requires implementation"
    ],
    "gpu_calls": 0,
    "api_calls": 0,
    "gpu_execution_approved": False
}

(out / "report.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n=== O5d GAP INTEGRATION ===")
print(json.dumps(report, indent=2, ensure_ascii=False))
print("OUTPUT_DIR=", out)
