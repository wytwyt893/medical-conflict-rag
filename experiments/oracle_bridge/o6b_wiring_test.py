#!/usr/bin/env python3
"""O6b: CPU-only wiring test of guards into Oracle+Gap pipeline."""
import sys
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

R = Path("/data/wyt/medical_conflict_rag")
A = R / "artifacts/oracle_audits"
sys.path[:0] = [
    str(R / "src"),
    str(R / "experiments/03_benchmark/tempomed"),
    str(R / "experiments/oracle_bridge"),
]

# Prior modules run their CPU checks during import.
import o5c_hook_integration as c
from run_gap_selection import ADAPTER
from medical_conflict_rag import pipeline_oracle_bridge
from o6_replay_guards import (
    ReplayLedger, FrozenRetrieval, GenerationGate,
    TRACE_FILE, MAX_GENERATIONS
)

class StopBeforeLiveJudge(Exception):
    pass

ledger = ReplayLedger()
cache = FrozenRetrieval(TRACE_FILE, ledger)
gate = GenerationGate(ledger, max_calls=MAX_GENERATIONS)

class FakeBackend:
    def generate(self, messages, *, role, config):
        return {"fake_only": True, "role": role}

guarded = gate.wrap(FakeBackend())

class GuardedOraclePorts(ADAPTER.GapAwarePorts):
    """Original Gap manager, frozen retrieval, recorded upstream."""

    extractor_mode = "joint"
    document_order_mode = "per_turn"
    simulation = False
    # CPU TEST ONLY: satisfy the original live-entry guard.
    # These flags are synthetic and MUST NOT be reused by
    # the production runner. FakeBackend remains CPU-only.
    runtime = {
        "model_weights_loaded": True,
        "gpu_used": True
    }

    def __init__(self, recorded, qid):
        super().__init__(recorded)
        self.recorded = recorded
        self.qid = qid
        self.captured = None

    def retrieve(self, query, turn):
        # Check before the historical port sees the request.
        expected = cache.lookup(self.qid, turn, query)
        result = super().retrieve(query, turn)

        import dataclasses
        got = [dataclasses.asdict(h) for h in result]
        if c.z.canonical(got) != c.z.canonical(expected):
            raise RuntimeError("Frozen retrieval content mismatch")
        return result

    def select(self, question, candidates):
        return self.recorded.select(question, candidates)

    def split(self, candidate):
        return self.recorded.split(candidate)

    def extract(self, question, sentences):
        return self.recorded.extract(question, sentences)

    def judge(self, question, evidence):
        if self.turn != 2:
            return self.recorded.judge(question, evidence)

        import dataclasses
        self.captured = [
            dataclasses.asdict(e) for e in evidence
        ]

        # This proves the pipeline calls THROUGH the shared gate.
        # It is NOT a real Qwen invocation.
        guarded.generate(
            messages=[{
                "role": "user",
                "content": "O6b fake Judge wiring only"
            }],
            role="judge",
            config=None,
        )
        raise StopBeforeLiveJudge()

    def answer(self, question, evidence, **kwargs):
        raise RuntimeError("Reasoner forbidden in CPU wiring test")

    def answer_citation_id_map(self, evidence):
        return self.recorded.answer_citation_id_map(evidence)

    def oracle_sentence_additions(
        self, question_id, turn, sentences, picked
    ):
        return self.recorded.oracle_sentence_additions(
            question_id, turn, sentences, picked
        )

results = []
original = ADAPTER.run_pipeline

try:
    ADAPTER.run_pipeline = pipeline_oracle_bridge.run_pipeline

    for qid, plan in c.plans.items():
        rows = sorted(
            c.z.by_q[qid], key=lambda x: x["turn"]
        )
        recorded = c.OraclePorts(rows, plan)
        ports = GuardedOraclePorts(recorded, qid)
        question = c.z.query_rows[qid]["question"]

        before = gate.attempts

        try:
            ADAPTER.run_gap_pipeline(
                qid, question, c.z.config, ports
            )
            raise RuntimeError("Judge stop boundary not reached")
        except StopBeforeLiveJudge:
            pass

        if gate.attempts != before + 1:
            raise RuntimeError("Generation gate not invoked once")

        expected = c.shadows[qid]["oracle_judge_evidence"]
        if c.z.canonical(ports.captured) != c.z.canonical(expected):
            raise RuntimeError("Oracle Judge view mismatch")

        if [t["turn"] for t in ports.traces] != [1, 2]:
            raise RuntimeError("Gap trace sequence mismatch")

        if recorded.oracle_calls != 1:
            raise RuntimeError("Oracle hook count mismatch")

        results.append({
            "question_id": qid,
            "cached_retrievals": 2,
            "oracle_sentence_count":
                len(plan["oracle_additions"]),
            "judge_gate_calls": 1,
            "oracle_view_match": True,
            "gap_trace_turns": [1, 2],
            "status": "PASS",
        })

finally:
    ADAPTER.run_pipeline = original

cache_hits = [
    e for e in ledger.events
    if e["event"] == "retrieval_cache_hit"
]
generations = [
    e for e in ledger.events
    if e["event"] == "generation_completed"
]

if len(cache_hits) != 4 or len(generations) != 2:
    raise RuntimeError("Guard ledger counts mismatch")

output = A / (
    "o6b_wiring_" +
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
output.mkdir(parents=True, exist_ok=False)

report = {
    "phase": "O6b",
    "status": "CPU_WIRING_PASS",
    "targets": results,
    "guarded_cache_hits": len(cache_hits),
    "guarded_fake_judge_calls": len(generations),
    "generation_cap": MAX_GENERATIONS,
    "real_model_calls": 0,
    "remote_api_calls": 0,
    "gpu_execution_approved": False,
    "limitations": [
        "Fake Judge used, not actual Qwen",
        "Original SourceContextBackend not yet connected",
        "Future-round SetR/Extractor not yet live",
        "Real model runner not yet authorized"
    ],
    "trace_sha256": hashlib.sha256(
        TRACE_FILE.read_bytes()
    ).hexdigest()
}

(output / "report.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)
ledger.save(output / "events.jsonl")

print("\n=== O6b GUARD WIRING ===")
print(json.dumps(report, ensure_ascii=False, indent=2))
print("OUTPUT_DIR=", output)
