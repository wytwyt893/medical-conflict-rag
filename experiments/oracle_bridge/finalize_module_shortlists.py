#!/usr/bin/env python3
"""Prepare bounded intervention review packets from Bridge-24 shortlist."""
import json
from pathlib import Path
from collections import defaultdict

R=Path("/data/wyt/medical_conflict_rag")
I=R/"artifacts/oracle_audits/bridge24_module_selection_v1"
O=R/"artifacts/oracle_audits/bridge24_module_selection_v2"
B=R/"artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"

def load(name):
    return [
        json.loads(s)
        for s in (I/name).read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]

def write(name,rows):
    with (O/name).open("x",encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x,ensure_ascii=False)+"\n")

O.mkdir(parents=True,exist_ok=False)
matrix=load("question_module_matrix.jsonl")
retr=load("retriever_oracle_candidates.jsonl")
setr=load("setr_oracle_candidates.jsonl")
judge=load("judge_oracle_review.jsonl")

# Retriever: earliest missing occurrence per support, with later-round
# real candidate IDs when available. No synthetic corpus candidates.
rp=[]
for q in matrix:
    qid=q["question_id"]
    for s in q["support_alignment"]:
        hits=s["matched_candidate_ids_by_turn"]
        hits={int(t):v for t,v in hits.items()}
        first_seen=min((t for t,v in hits.items() if v),default=None)
        first_missing=min((t for t,v in hits.items() if not v),default=None)
        if first_missing is None:
            continue
        if first_seen is None:
            status="corpus_mapping_required"
            sources=[]
        else:
            status="historical_chunk_available"
            sources=[
                {"turn":t,"candidate_ids":v}
                for t,v in sorted(hits.items()) if v
            ]
        rp.append({
            "question_id":qid,
            "support_index":s["index"],
            "gold_text":s["text"],
            "first_missing_turn":first_missing,
            "first_retrieved_turn":first_seen,
            "candidate_sources":sources,
            "status":status,
            "injection_ready":False,
            "reason":"Requires verified chunk snapshot and intervention-round policy"
        })

# SetR: concrete selected IDs and original candidate snapshots.
# Retain every eligible turn, designate the earliest per question.
sp=[]
for x in setr:
    assert x["add_candidate_ids"]
    snapshots=x["candidate_snapshot"]
    available={
        str(h["candidate"]["candidate_id"])
        for h in snapshots
    }
    assert set(x["add_candidate_ids"])<=available
    assert not (
        set(x["add_candidate_ids"]) &
        set(x["selected_candidate_ids"])
    )
    sp.append({
        **x,
        "recommended_first_intervention":False,
        "verification_status":"candidate_snapshot_present_needs_gold_alignment_review",
        "injection_ready":False
    })

for qid in {x["question_id"] for x in sp}:
    first=min(x["turn"] for x in sp if x["question_id"]==qid)
    for x in sp:
        if x["question_id"]==qid and x["turn"]==first:
            x["recommended_first_intervention"]=True

# Judge: only complete Gold visibility is prioritized for judgement
# auditing. Partial visibility is an upstream or mixed case.
jp=[]
for x in judge:
    jp.append({
        **x,
        "priority":"high" if x["all_gold_evidence_visible"] else "secondary",
        "verification_status":"requires_human_or_independent_evidence_audit",
        "injection_ready":False
    })

write("retriever_review.jsonl",rp)
write("setr_injection_review.jsonl",sp)
write("judge_evidence_review.jsonl",jp)

print("=== BRIDGE24 ORACLE REVIEW PACKETS ===")
for label,rows in (
    ("RETRIEVER",rp),
    ("SETR",sp),
    ("JUDGE",jp)
):
    print(label,"questions=",len({x["question_id"] for x in rows}),
          "records=",len(rows))

print("\n=== RETRIEVER SOURCE AVAILABILITY ===")
for status in ("historical_chunk_available","corpus_mapping_required"):
    group=[x for x in rp if x["status"]==status]
    print(status,"supports=",len(group),
          "questions=",len({x["question_id"] for x in group}))

print("\n=== SETR FIRST INTERVENTIONS ===")
for x in sp:
    if x["recommended_first_intervention"]:
        print(x["question_id"],"T"+str(x["turn"]),
              "ADD=",x["add_candidate_ids"])

print("\n=== JUDGE COMPLETE-GOLD-VIEW CASES ===")
high=[x for x in jp if x["priority"]=="high"]
for x in high:
    raw=x["original_judge"]
    print(x["question_id"],"T"+str(x["turn"]),
          "JUDGE=",json.dumps(raw,ensure_ascii=False)[:240])
print("TOTAL:",len(high),"turns in",
      len({x["question_id"] for x in high}),"questions")

print("\nOUTPUT_DIR=",O)
print("GPU_CALLS=0 API_CALLS=0")
