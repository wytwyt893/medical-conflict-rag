#!/usr/bin/env python3
"""Freeze strict Extractor Oracle injection targets. CPU only."""
import sys, json, hashlib, re
from pathlib import Path
from datetime import datetime, timezone
from dataclasses import asdict

R = Path("/data/wyt/medical_conflict_rag")
B = R / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
L = B / "live_full_24"
O = R / "artifacts/oracle_audits" / (
    "o4b_frozen_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)

sys.path.insert(0, str(R/"src"))
from medical_conflict_rag.contracts import (
    Candidate, SourceRef, Sentence, Evidence
)

TARGETS = {
    "5a735bae55429901807dafef": {
        "candidate_id": "166271",
        "sentence_ids": [11],
        "gold_indices": [1]
    },
    "5ab296a6554299194fa93415": {
        "candidate_id": "5134",
        "sentence_ids": [25,26],
        "gold_indices": [1,2]
    }
}

def read(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def normalized(s):
    return " ".join(str(s).split()).casefold()

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

traces = read(L/"traces.jsonl")
retrieval = read(L/"retrieval/retrieval_results.jsonl")
gold = {
    str(x["question_id"]):x
    for x in read(B/"gold_offline_24.jsonl")
}

plans = []
for qid, spec in TARGETS.items():
    turn = 2
    cid = spec["candidate_id"]
    matches = [
        t for t in traces
        if str(t["question_id"]) == qid and t["turn"] == turn
    ]
    assert len(matches) == 1
    trace = matches[0]
    assert cid in trace["setr_selected_ids"]

    docs = [
        h["candidate"]
        for r in retrieval
        if str(r["question_id"]) == qid and r["turn"] == turn
        for h in r.get("retrieval_hits",[])
        if str(h["candidate"]["candidate_id"]) == cid
    ]
    assert len(docs) == 1
    raw = docs[0]

    source = dict(raw["source"])
    source["section_path"] = tuple(source["section_path"])
    candidate = Candidate(
        candidate_id=str(raw["candidate_id"]),
        text=raw["text"],
        source=SourceRef(**source)
    )

    sentence_map = {
        x["local_id"]:x for x in trace["sentence_map"]
    }
    assert len(sentence_map) == len(trace["sentence_map"])

    original = trace.get("extracted_evidence") or []
    original_keys = {
        (str(e["candidate_id"]),e["start"],e["end"])
        for e in original
    }

    additions = []
    for sid,gi in zip(
        spec["sentence_ids"],spec["gold_indices"]
    ):
        s = sentence_map[sid]
        assert str(s["candidate_id"]) == cid

        sentence = Sentence(
            local_id=s["local_id"],
            candidate_id=str(s["candidate_id"]),
            start=s["start"],
            end=s["end"],
            text=s["text"]
        )
        assert (
            candidate.text[sentence.start:sentence.end]
            == sentence.text
        )

        gold_text = gold[qid]["supporting_texts"][gi]
        assert (
            normalized(gold_text)
            == normalized(sentence.text)
        ), f"STOP: Gold/Sentence mismatch {qid} {sid}"

        ev = Evidence.from_sentence(sentence,candidate)
        assert (
            ev.candidate_id,ev.start,ev.end
        ) not in original_keys, (
            "STOP: Evidence already extracted"
        )

        additions.append({
            "sentence_local_id":sid,
            "gold_fact_index":gi,
            "evidence":asdict(ev),
        })

    assert len(additions) == len(spec["sentence_ids"])

    plans.append({
        "question_id":qid,
        "intervention_turn":turn,
        "intervention_stage":"extractor_sentence_selection",
        "selected_candidate_id":cid,
        "original_extracted_evidence":original,
        "oracle_additions":additions,
        "expected_sentence_count":len(trace["sentence_map"]),
        "oracle_addition_count":len(additions),
        "baseline_sufficiency":trace["sufficiency"],
        "baseline_gap_items":trace["gap_items"],
        "execution_approved":False
    })

O.mkdir(parents=True,exist_ok=False)
(O/"injection_plan.json").write_text(
    json.dumps(plans,ensure_ascii=False,indent=2),
    encoding="utf-8"
)

summary = {
    "phase":"O4b",
    "question_count":len(plans),
    "gold_sentence_count":sum(
        x["oracle_addition_count"] for x in plans
    ),
    "method":"append_existing_sentence_selection",
    "first_affected_turn":2,
    "formatter":"B1-v1 frozen",
    "source_hashes":{
        str(p.relative_to(R)):sha(p)
        for p in [
            L/"traces.jsonl",
            L/"retrieval/retrieval_results.jsonl",
            B/"gold_offline_24.jsonl",
            R/"src/medical_conflict_rag/contracts.py",
            R/"src/medical_conflict_rag/pipeline.py"
        ]
    },
    "replay_ready":False,
    "next":"Implement and validate stateful replay hook",
    "gpu_calls":0,
    "api_calls":0
}
(O/"summary.json").write_text(
    json.dumps(summary,ensure_ascii=False,indent=2),
    encoding="utf-8"
)

print("=== O4b FROZEN INJECTION PLAN ===")
print(json.dumps(summary,ensure_ascii=False,indent=2))

for p in plans:
    print("\nQUESTION",p["question_id"])
    print("TURN",p["intervention_turn"])
    print("ORIGINAL EVIDENCE",len(p["original_extracted_evidence"]))
    for x in p["oracle_additions"]:
        e = x["evidence"]
        print(
            "ADD SENTENCE",x["sentence_local_id"],
            "SPAN",e["start"],e["end"],
            "ID",e["evidence_id"],
            "TEXT",repr(e["text"][:100])
        )

print("\nINJECTION_PLAN=",O/"injection_plan.json")
