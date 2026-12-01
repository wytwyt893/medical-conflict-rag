#!/usr/bin/env python3
"""Verify new Extractor Oracle sentence candidates; CPU only."""
import hashlib
import json
import re
from collections import defaultdict, Counter
from pathlib import Path

R = Path("/data/wyt/medical_conflict_rag")
B = R / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
P = R / "artifacts/oracle_audits/bridge24_oracle_prep_20261130T160957Z"
A = P / "extractor_attribution"

def load(p):
    if p.suffix == ".jsonl":
        return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]
    return json.loads(p.read_text(encoding="utf-8"))

def save(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().casefold()

source = B / "live_full_24/traces.jsonl"
prep = load(P / "report.json")
assert hashlib.sha256(source.read_bytes()).hexdigest() == prep["source_sha256"]["baseline_traces"]

traces = defaultdict(dict)
for t in load(source):
    qid, turn = t["question_id"], int(t["turn"])
    if turn in traces[qid]:
        raise RuntimeError(f"Duplicate trace: {qid} turn {turn}")
    traces[qid][turn] = t

cases = load(A / "cases.json")
existing = set(prep["existing_o6_preflight"]["targets"])

verified = []
rejected = []
summary = []

for case in cases:
    if case["case_status"] != "HAS_EXTRACTOR_MISS_CANDIDATE":
        continue

    qid = case["question_id"]
    assert qid not in existing
    accepted_supports = 0

    for sup in case["supports"]:
        if sup["status"] != "EXTRACTOR_MISS_CANDIDATE":
            continue

        support_index = sup["support_index"]
        options = sorted(
            sup["setr_sentence_matches"],
            key=lambda x: (x["turn"], x["local_id"])
        )

        support_verified = False
        reasons = []

        for s in options:
            turn = int(s["turn"])
            row = traces[qid][turn]
            cid = str(s["candidate_id"])
            local_id = int(s["local_id"])

            if row.get("extractor_raw") is None:
                reasons.append("extractor_not_executed")
                continue

            try:
                raw = json.loads(row["extractor_raw"]["text"])
                picked = {
                    int(x) for x in raw["evidence_global_ids"]
                }
            except (ValueError, TypeError, KeyError):
                reasons.append("extractor_output_unparseable")
                continue

            if local_id in picked:
                reasons.append("already_selected_by_extractor")
                continue

            if cid not in set(map(str, row["setr_selected_ids"])):
                reasons.append("not_selected_by_setr")
                continue

            hits = [
                h["candidate"]
                for h in row["retrieval_hits"]
                if str(h["candidate"]["candidate_id"]) == cid
            ]
            if len(hits) != 1:
                reasons.append("candidate_identity_ambiguous")
                continue

            candidate = hits[0]
            start, end = int(s["start"]), int(s["end"])
            content = candidate["text"]

            if not (
                0 <= start < end <= len(content)
                and content[start:end] == s["text"]
            ):
                reasons.append("sentence_span_mismatch")
                continue

            if norm(sup["gold_text"]) not in norm(s["text"]):
                reasons.append("gold_not_in_sentence")
                continue

            # Check whether the fact already reached Judge memory
            # in this turn or earlier completed turns.
            prior = [
                ev
                for previous_turn, t in traces[qid].items()
                if previous_turn <= turn
                for ev in t.get("judge_evidence_view", [])
            ]

            if any(
                norm(sup["gold_text"]) in norm(ev.get("text", ""))
                for ev in prior
            ):
                reasons.append("fact_already_visible_to_judge")
                continue

            # Check the current Extractor's actual evidence output.
            if any(
                norm(sup["gold_text"]) in norm(ev.get("text", ""))
                for ev in row.get("extracted_evidence", [])
            ):
                reasons.append("fact_already_extracted")
                continue

            # Keep exact frozen source data. Evidence ID must be
            # constructed later using original Evidence.from_sentence.
            verified.append({
                "question_id": qid,
                "support_index": support_index,
                "turn": turn,
                "candidate_id": cid,
                "local_id": local_id,
                "start": start,
                "end": end,
                "text": s["text"],
                "source": candidate.get("source"),
                "gold_supporting_fact": sup["supporting_fact"],
                "evidence_id": None,
                "identity_verified": True,
                "injection_approved": False,
                "trace_sha256": prep["source_sha256"]["baseline_traces"],
            })
            support_verified = True
            accepted_supports += 1
            break

        if not support_verified:
            rejected.append({
                "question_id": qid,
                "support_index": support_index,
                "reasons": sorted(set(reasons)),
            })

    summary.append({
        "question_id": qid,
        "verified_supports": accepted_supports,
        "status": (
            "READY_FOR_EVIDENCE_ID_CONSTRUCTION"
            if accepted_supports else "NO_VERIFIED_INJECTION"
        ),
    })

out = A / "verified_candidates"
out.mkdir(exist_ok=True)

save(out / "verified_sentences.json", verified)
save(out / "rejected_sentences.json", rejected)
save(out / "case_summary.json", summary)

counts = Counter(x["status"] for x in summary)

report = {
    "phase": "BRIDGE24_ORACLE_CANDIDATE_VERIFICATION",
    "questions_checked": len(summary),
    "verified_sentence_rows": len(verified),
    "rejected_supports": len(rejected),
    "case_status_counts": dict(counts),
    "new_injections_approved": 0,
    "next_step": (
        "Construct original Evidence.from_sentence IDs, "
        "freeze injection plan, attach to G2-derived live runner."
    ),
    "model_loads": 0,
    "gpu_calls": 0,
    "remote_api_calls": 0,
}
save(out / "report.json", report)

print("\n=== BRIDGE24 VERIFICATION ===")
for item in summary:
    print(
        item["question_id"],
        item["status"],
        "verified_supports=", item["verified_supports"]
    )

print("\nVERIFIED_SENTENCE_ROWS =", len(verified))
print("REJECTED_SUPPORTS =", len(rejected))
print("NEW_INJECTIONS_APPROVED = 0")
print("MODEL_LOADS = 0 GPU_CALLS = 0 API_CALLS = 0")
print("OUTPUT_DIR =", out)

if rejected:
    print("\nREJECTION_REASONS:")
    for item in rejected:
        print(
            item["question_id"],
            "support=", item["support_index"],
            "reasons=", ",".join(item["reasons"])
        )
