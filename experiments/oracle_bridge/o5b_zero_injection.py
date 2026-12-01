#!/usr/bin/env python3
"""O5b: CPU-only historical-output replay.
No model generation, no API, no Gold injection.
"""
import sys, json, hashlib, dataclasses
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict

R = Path("/data/wyt/medical_conflict_rag")
B = R / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
L = B / "live_full_24"
A = R / "artifacts/oracle_audits"
O = A / ("o5b_zero_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))

sys.path.insert(0, str(R / "src"))
from medical_conflict_rag import pipeline as original
from medical_conflict_rag import pipeline_oracle_bridge as oracle
from medical_conflict_rag.contracts import (
    Candidate, SourceRef, RetrievalHit, RawOutput, LoopConfig
)

TARGETS = (
    "5a735bae55429901807dafef",
    "5ab296a6554299194fa93415"
)

def read(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def canonical(x):
    return json.loads(json.dumps(x, ensure_ascii=False, sort_keys=True))

def source_from_json(d):
    d = dict(d)
    d["section_path"] = tuple(d["section_path"])
    return SourceRef(**d)

def candidate_from_json(d):
    payload = dict(d)
    payload["source"] = source_from_json(payload["source"])
    allowed = {f.name for f in dataclasses.fields(Candidate)}
    extra = set(payload) - allowed
    if extra:
        raise RuntimeError(f"Unexpected Candidate fields: {extra}")
    return Candidate(**payload)

def hit_from_json(d):
    payload = dict(d)
    payload["candidate"] = candidate_from_json(payload["candidate"])
    return RetrievalHit(**payload)

class RecordedPorts:
    simulation = False
    runtime = {"model_weights_loaded": True, "gpu_used": True}
    extractor_mode = "joint"
    document_order_mode = "per_turn"

    def __init__(self, rows):
        self.rows = rows
        self.index = -1
        self.calls = []

    def current(self):
        if not 0 <= self.index < len(self.rows):
            raise RuntimeError("Replay turn not initialized")
        return self.rows[self.index]

    def retrieve(self, query, turn):
        if turn != self.index + 2:
            raise RuntimeError("Unexpected replay turn")
        self.index += 1
        t = self.current()
        if query != t["retrieval_query"]:
            raise RuntimeError(
                "Query divergence at turn "
                f"{turn}: expected {t['retrieval_query']!r}, got {query!r}"
            )
        self.calls.append(("retrieve",turn))
        return tuple(
            hit_from_json(h)
            for h in t["retrieval_hits"]
        )

    def select(self, question, candidates):
        t = self.current()
        self.calls.append(("setr",t["turn"]))
        return RawOutput(**t["setr_raw"])

    def split(self, candidate):
        t = self.current()
        return tuple(
            (s["start"],s["end"])
            for s in t["sentence_map"]
            if s["candidate_id"] == candidate.candidate_id
        )

    def extract(self, question, sentences):
        t = self.current()
        got = [dataclasses.asdict(s) for s in sentences]
        if canonical(got) != canonical(t["sentence_map"]):
            raise RuntimeError(
                f"Sentence map mismatch at turn {t['turn']}"
            )
        self.calls.append(("extractor",t["turn"]))
        return RawOutput(**t["extractor_raw"])

    def judge(self, question, evidence):
        t = self.current()
        got = [dataclasses.asdict(x) for x in evidence]
        if canonical(got) != canonical(t["judge_evidence_view"]):
            raise RuntimeError(
                f"Judge view mismatch at turn {t['turn']}"
            )
        self.calls.append(("judge",t["turn"]))
        return RawOutput(**t["judge_raw"])

    def answer_citation_id_map(self, evidence):
        return self.current().get("reasoner_citation_id_map")

    def answer(self, question, evidence, **kwargs):
        t = self.current()
        self.calls.append(("reasoner",t["turn"]))
        return RawOutput(**t["reasoner_raw"])

trace_rows = read(L / "traces.jsonl")
query_rows = {
    str(x["question_id"]): x
    for x in read(B / "queries_24.jsonl")
}
by_q = defaultdict(list)
for t in trace_rows:
    by_q[str(t["question_id"])].append(t)

config_json = json.loads(
    (L/"manifest.json").read_text(encoding="utf-8")
)["loop"]
config = LoopConfig(**config_json)

compare_fields = (
    "retrieval_query",
    "setr_selected_ids",
    "sentence_map",
    "extracted_evidence",
    "working_set_after",
    "judge_evidence_view",
    "sufficiency",
    "gap_items",
    "stop_reason"
)

results = []
for qid in TARGETS:
    rows = sorted(by_q[qid], key=lambda x:x["turn"])
    question = query_rows[qid]["question"]

    if [x["turn"] for x in rows] != list(range(1,len(rows)+1)):
        raise SystemExit(f"STOP: invalid original turn sequence {qid}")

    run_results = {}
    for label, runner in (
        ("original",original.run_pipeline),
        ("oracle_no_hook",oracle.run_pipeline)
    ):
        ports = RecordedPorts(rows)
        state = runner(qid, question, config, ports)
        if len(state.traces) != len(rows):
            raise SystemExit(
                f"STOP: {label} turn count mismatch {qid}"
            )

        for expected, actual in zip(rows,state.traces):
            for key in compare_fields:
                if canonical(expected.get(key)) != canonical(actual.get(key)):
                    raise SystemExit(
                        f"STOP: {label} differs from historical "
                        f"{qid} turn={expected['turn']} field={key}"
                    )

        run_results[label] = {
            "stop_reason":state.stop_reason,
            "final_answer":state.final_answer,
            "calls":ports.calls,
            "trace_projection":[
                {key:t.get(key) for key in compare_fields}
                for t in state.traces
            ]
        }

    if canonical(run_results["original"]) != canonical(
        run_results["oracle_no_hook"]
    ):
        raise SystemExit(
            f"STOP: original/oracle no-hook mismatch {qid}"
        )

    results.append({
        "question_id":qid,
        "original_vs_history":"PASS",
        "oracle_no_hook_vs_history":"PASS",
        "original_vs_oracle_no_hook":"PASS",
        "turns":len(rows),
        "stop_reason":run_results["original"]["stop_reason"],
        "recorded_calls_replayed":len(
            run_results["original"]["calls"]
        )
    })

O.mkdir(parents=True, exist_ok=False)
report = {
    "phase":"O5b",
    "status":"PASS",
    "questions":results,
    "scope":"core_pipeline_historical_output_replay",
    "not_yet_verified":[
        "Live ExtractorGapPorts internal state",
        "GPU model-generation equivalence",
        "Divergent future retrieval queries",
        "Real Judge/Reasoner after Oracle injection"
    ],
    "gpu_calls":0,
    "api_calls":0
}
(O/"report.json").write_text(
    json.dumps(report,ensure_ascii=False,indent=2),
    encoding="utf-8"
)

print("=== O5b ZERO-INJECTION REPLAY ===")
print(json.dumps(report,ensure_ascii=False,indent=2))
print("OUTPUT_DIR=",O)
