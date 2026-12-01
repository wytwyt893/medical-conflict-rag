#!/usr/bin/env python3
"""Bridge-24 Extractor attribution using frozen G2 trace. CPU only."""
import json
import hashlib
import re
from pathlib import Path
from collections import Counter, defaultdict

R = Path("/data/wyt/medical_conflict_rag")
B = R / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
P = R / "artifacts/oracle_audits/bridge24_oracle_prep_20261130T160957Z"

def load(p):
    if p.suffix == ".jsonl":
        return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]
    return json.loads(p.read_text(encoding="utf-8"))

def save(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def norm(x):
    return re.sub(r"\s+", " ", str(x)).strip().casefold()

def contains_gold(text, gold):
    return bool(gold) and norm(gold) in norm(text)

traces_path = B / "live_full_24/traces.jsonl"
gold_path = B / "gold_offline_24.jsonl"
prep = load(P / "report.json")

# Ensure the historical corpus has not changed.
assert hashlib.sha256(traces_path.read_bytes()).hexdigest() == (
    prep["source_sha256"]["baseline_traces"]
)
assert hashlib.sha256(gold_path.read_bytes()).hexdigest() == (
    prep["source_sha256"]["gold"]
)

traces = defaultdict(list)
for row in load(traces_path):
    traces[row["question_id"]].append(row)
for rows in traces.values():
    rows.sort(key=lambda x: x["turn"])

gold = {x["question_id"]: x for x in load(gold_path)}
assert len(gold) == len(traces) == 24

existing = set(prep["existing_o6_preflight"]["targets"])
results = []
candidates = []

for qid, g in sorted(gold.items()):
    turns = traces[qid]
    support_results = []

    for index, gold_text in enumerate(g.get("supporting_texts", [])):
        retrieval_matches = []
        selected_matches = []
        extracted_matches = []
        judge_matches = []
        exact_sentence_matches = []

        for t in turns:
            turn = t["turn"]
            selected_ids = set(map(str, t.get("setr_selected_ids", [])))

            hits = {
                str(h["candidate"]["candidate_id"]): h["candidate"]
                for h in t.get("retrieval_hits", [])
            }

            for cid, candidate in hits.items():
                if contains_gold(candidate.get("text", ""), gold_text):
                    retrieval_matches.append({
                        "turn": turn,
                        "candidate_id": cid,
                        "setr_selected": cid in selected_ids,
                    })

            for sentence in t.get("sentence_map", []):
                cid = str(sentence["candidate_id"])
                if not contains_gold(sentence.get("text", ""), gold_text):
                    continue

                item = {
                    "turn": turn,
                    "candidate_id": cid,
                    "local_id": sentence["local_id"],
                    "start": sentence["start"],
                    "end": sentence["end"],
                    "text": sentence["text"],
                    "setr_selected": cid in selected_ids,
                    "candidate_source": hits.get(cid, {}).get("source"),
                }
                exact_sentence_matches.append(item)
                if cid in selected_ids:
                    selected_matches.append(item)

            for ev in t.get("extracted_evidence", []):
                if contains_gold(ev.get("text", ""), gold_text):
                    extracted_matches.append({
                        "turn": turn,
                        "candidate_id": ev["candidate_id"],
                        "evidence_id": ev["evidence_id"],
                    })

            for ev in t.get("judge_evidence_view", []):
                if contains_gold(ev.get("text", ""), gold_text):
                    judge_matches.append({
                        "turn": turn,
                        "candidate_id": ev["candidate_id"],
                        "evidence_id": ev["evidence_id"],
                    })

        # Strict text coverage is a conservative test.
        # Segmented or paraphrased facts require separate review.
        if extracted_matches or judge_matches:
            status = "ALREADY_EXTRACTED"
        elif selected_matches:
            status = "EXTRACTOR_MISS_CANDIDATE"
        elif retrieval_matches:
            status = "UPSTREAM_OR_SEGMENTATION_GAP"
        else:
            status = "NOT_FOUND_EXACTLY_IN_RETRIEVAL"

        support_result = {
            "support_index": index,
            "gold_text": gold_text,
            "supporting_fact": (
                g.get("supporting_facts", [])[index]
                if index < len(g.get("supporting_facts", []))
                else None
            ),
            "status": status,
            "retrieval_matches": retrieval_matches,
            "setr_sentence_matches": selected_matches,
            "extractor_matches": extracted_matches,
            "judge_matches": judge_matches,
            "sentence_matches": exact_sentence_matches,
        }
        support_results.append(support_result)

        # Candidate only, NOT an approved injection.
        if status == "EXTRACTOR_MISS_CANDIDATE":
            for s in selected_matches:
                candidates.append({
                    "question_id": qid,
                    "support_index": index,
                    "turn": s["turn"],
                    "candidate_id": s["candidate_id"],
                    "local_id": s["local_id"],
                    "start": s["start"],
                    "end": s["end"],
                    "text": s["text"],
                    "candidate_source": s["candidate_source"],
                    "evidence_id": None,
                    "injection_approved": False,
                    "needs_verification": [
                        "Confirm exact sentence/span identity",
                        "Check whether overlapping selected evidence already covers the fact",
                        "Verify the sentence is absent from prior Evidence Memory",
                        "Verify candidate/source identity",
                        "Verify frozen historical-prefix replay",
                    ],
                })

    counts = Counter(x["status"] for x in support_results)

    if qid in existing:
        case_status = "EXISTING_VERIFIED_O6_PLAN"
    elif counts["EXTRACTOR_MISS_CANDIDATE"]:
        case_status = "HAS_EXTRACTOR_MISS_CANDIDATE"
    elif counts["UPSTREAM_OR_SEGMENTATION_GAP"] or counts[
        "NOT_FOUND_EXACTLY_IN_RETRIEVAL"
    ]:
        case_status = "UPSTREAM_OR_UNRESOLVED"
    else:
        case_status = "ALL_GOLD_SUPPORTS_ALREADY_EXTRACTED"

    results.append({
        "question_id": qid,
        "question": next(
            (x.get("question") for x in load(B / "queries_24.jsonl")
             if x["question_id"] == qid),
            None
        ),
        "case_status": case_status,
        "support_status_counts": dict(counts),
        "supports": support_results,
    })

out = P / "extractor_attribution"
out.mkdir(exist_ok=True)

save(out / "cases.json", results)
save(out / "injection_candidates.json", candidates)

summary = Counter(x["case_status"] for x in results)
support_summary = Counter(
    s["status"] for x in results for s in x["supports"]
)

report = {
    "phase": "BRIDGE24_EXTRACTOR_ATTRIBUTION",
    "status": "CPU_AUDIT_COMPLETE",
    "questions": 24,
    "case_classifications": dict(summary),
    "support_classifications": dict(support_summary),
    "candidate_sentence_rows": len(candidates),
    "new_injections_approved": 0,
    "existing_verified_targets": sorted(existing),
    "text_matching_policy": (
        "Normalized Gold support must be contained in the "
        "candidate sentence or evidence text. Non-exact and "
        "segmented matches are conservatively unresolved."
    ),
    "limitations": [
        "Exact text matching is not equivalent to semantic evidence coverage",
        "Missing exact text does not prove Retriever or SetR failure",
        "Candidate rows are not yet verified Evidence objects",
        "Historical traces may end before a full turn completes",
        "Overlapping evidence and prior memory must be checked before injection",
    ],
    "gpu_calls": 0,
    "remote_api_calls": 0,
}
save(out / "report.json", report)

print("\n=== BRIDGE24 EXTRACTOR ATTRIBUTION ===")
print("QUESTIONS = 24")
for k, v in sorted(summary.items()):
    print(f"{k} = {v}")

print("\nSUPPORT-LEVEL COUNTS:")
for k, v in sorted(support_summary.items()):
    print(f"{k} = {v}")

print("\nCANDIDATE_SENTENCE_ROWS =", len(candidates))
print("NEW_INJECTIONS_APPROVED = 0")
print("GPU_CALLS = 0")
print("API_CALLS = 0")
print("OUTPUT_DIR =", out)

print("\nPER QUESTION:")
for x in results:
    print(
        x["question_id"],
        x["case_status"],
        dict(x["support_status_counts"]),
    )
