#!/usr/bin/env python3
"""Prepare independent Retriever, SetR and Judge Oracle audits; CPU only."""
import json
import hashlib
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
BASE = ROOT / (
    "artifacts/runs/03_benchmark/hotpotqa/"
    "g2_diagnostic_24_20261128_01"
)
SOURCE = BASE / "live_full_24/traces.jsonl"
GOLD = BASE / "gold_offline_24.jsonl"
OUT = ROOT / "artifacts/oracle_audits/bridge24_other_oracles_prep_v1"

def load_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def ids_from_hits(hits):
    result = []
    for hit in hits:
        if isinstance(hit, dict):
            candidate = hit.get("candidate", {})
            if isinstance(candidate, dict):
                cid = candidate.get("candidate_id")
                if cid is not None:
                    result.append(str(cid))
    return result

def parse_raw(raw):
    if isinstance(raw, dict):
        text = raw.get("text", "")
        if isinstance(text, str):
            try:
                return json.loads(text)
            except (ValueError, TypeError):
                return {"unparsed_text": text[:1000]}
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return {"unparsed_text": raw[:1000]}
    return {}

assert SOURCE.exists(), SOURCE
assert GOLD.exists(), GOLD

traces = load_jsonl(SOURCE)
gold = load_jsonl(GOLD)

assert len(gold) == 24, f"Expected 24 gold records, got {len(gold)}"

by_qid = defaultdict(list)
for trace in traces:
    by_qid[trace["question_id"]].append(trace)

assert len(by_qid) == 24, f"Expected 24 questions, got {len(by_qid)}"

for qid in by_qid:
    by_qid[qid].sort(key=lambda x: int(x["turn"]))
    turns = [int(t["turn"]) for t in by_qid[qid]]
    assert turns == list(range(1, len(turns) + 1)), (qid, turns)

OUT.mkdir(parents=True, exist_ok=True)

retriever_rows = []
setr_rows = []
judge_rows = []
summary = Counter()

for qid, records in sorted(by_qid.items()):
    for t in records:
        turn = int(t["turn"])
        hits = t.get("retrieval_hits", [])
        retrieved = ids_from_hits(hits)
        selected = [str(x) for x in t.get("setr_selected_ids", [])]
        selected_set = set(selected)

        # RETRIEVER:
        # Missing gold chunks must be identified using verified gold
        # sentence-to-corpus alignment, never fabricated from the answer.
        retriever_rows.append({
            "question_id": qid,
            "turn": turn,
            "query": t.get("retrieval_query"),
            "retrieved_candidate_ids": retrieved,
            "retrieved_count": len(retrieved),
            "gold_missing_candidate_ids": None,
            "gold_alignment_status": "requires_verified_gold_chunk_mapping",
            "oracle_action": "inject_missing_gold_chunks_only",
            "injection_ready": False
        })

        # SETR:
        # Only a retrieved-but-unselected candidate can be rescued here.
        unselected = [x for x in retrieved if x not in selected_set]
        setr_rows.append({
            "question_id": qid,
            "turn": turn,
            "retrieved_candidate_ids": retrieved,
            "selected_candidate_ids": selected,
            "unselected_candidate_ids": unselected,
            "unselected_count": len(unselected),
            "gold_unselected_candidate_ids": None,
            "gold_alignment_status": "requires_verified_gold_chunk_mapping",
            "oracle_action": "add_gold_ids_from_existing_retrieval_only",
            "injection_ready": False
        })

        # JUDGE:
        # A valid Judge Oracle needs a verified target judgement/Gap.
        # Do not assume that every incorrect final answer is a Judge error.
        judge_rows.append({
            "question_id": qid,
            "turn": turn,
            "evidence_view": t.get("judge_evidence_view", []),
            "judge_original": parse_raw(t.get("judge_raw")),
            "original_query": t.get("retrieval_query"),
            "target_judgement": None,
            "target_gap": None,
            "target_stop_decision": None,
            "oracle_action": "replace_judge_decision_only",
            "verification_status": "requires_evidence_sufficiency_audit",
            "injection_ready": False
        })

        summary["turns"] += 1
        summary["retrieved_candidates"] += len(retrieved)
        summary["setr_selected"] += len(selected)
        summary["setr_unselected"] += len(unselected)

assert summary["turns"] == len(traces)

write_jsonl(OUT / "retriever_candidates.jsonl", retriever_rows)
write_jsonl(OUT / "setr_candidates.jsonl", setr_rows)
write_jsonl(OUT / "judge_candidates.jsonl", judge_rows)

manifest = {
    "phase": "BRIDGE24_OTHER_ORACLES_PREPARATION",
    "status": "audit_only_not_executable_oracle",
    "question_count": len(by_qid),
    "trace_count": len(traces),
    "source_trace_sha256": digest(SOURCE),
    "source_gold_sha256": digest(GOLD),
    "retriever_rule": "only inject verified missing gold chunks",
    "setr_rule": "only add verified gold chunks already retrieved",
    "judge_rule": "freeze evidence; replace verified wrong judgement/gap",
    "no_gold_answer_leakage_to_reasoner": True,
    "gpu_calls": 0,
    "api_calls": 0,
    "summary": dict(summary)
}
(OUT / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8"
)

print("=== OTHER ORACLE PREPARATION ===")
print("QUESTIONS:", len(by_qid))
print("TRACE_TURNS:", len(traces))
print("TOTAL_RETRIEVED:", summary["retrieved_candidates"])
print("SETR_SELECTED:", summary["setr_selected"])
print("SETR_UNSELECTED:", summary["setr_unselected"])
print("OUTPUT_DIR:", OUT)

print("\n=== ACTUAL TRACE SCHEMA ===")
for key in (
    "retrieval_hits",
    "setr_selected_ids",
    "sentence_map",
    "extractor_raw",
    "judge_evidence_view",
    "judge_raw",
):
    value = traces[0].get(key)
    shape = (
        sorted(value[0].keys())
        if isinstance(value, list) and value and isinstance(value[0], dict)
        else sorted(value.keys()) if isinstance(value, dict)
        else type(value).__name__
    )
    print(key, ":", shape)

print("\n=== GOLD SCHEMA ===")
print("gold_keys:", sorted(gold[0].keys()))
print("GPU_CALLS=0 API_CALLS=0")
