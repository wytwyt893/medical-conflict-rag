#!/usr/bin/env python3
"""O4a: canonical evidence + exact replay hook inspection.
CPU only, no model weights or network.
"""
import sys, json, hashlib, re
from dataclasses import asdict
from pathlib import Path
from datetime import datetime, timezone

R = Path("/data/wyt/medical_conflict_rag")
B = R / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
L = B / "live_full_24"
OUT = R / "artifacts/oracle_audits" / (
    "o4a_hook_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
OUT.mkdir(parents=True, exist_ok=False)

sys.path.insert(0, str(R / "src"))
from medical_conflict_rag.contracts import (
    Candidate, SourceRef, Sentence, Evidence
)

TARGETS = {
    "5a735bae55429901807dafef": {
        "candidate_id": "166271",
        "spans": [(16, 245)]
    },
    "5ab296a6554299194fa93415": {
        "candidate_id": "5134",
        "spans": [(6, 134), (134, 186)]
    }
}

def read(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]

traces = read(L / "traces.jsonl")
retrieval = read(L / "retrieval/retrieval_results.jsonl")
gold = {str(x["question_id"]):x for x in
        read(B / "gold_offline_24.jsonl")}

def compact(s):
    return re.sub(r"\s+", " ", str(s)).strip().casefold()

packages = []
issues = []

for qid, spec in TARGETS.items():
    turn = 2
    trace = next(
        t for t in traces
        if str(t["question_id"]) == qid and t["turn"] == turn
    )

    docs = [
        h["candidate"]
        for r in retrieval
        if str(r["question_id"]) == qid and r["turn"] == turn
        for h in r.get("retrieval_hits", [])
        if str(h["candidate"].get("candidate_id")) ==
            spec["candidate_id"]
    ]
    if len(docs) != 1:
        raise SystemExit("STOP: candidate identity mismatch " + qid)

    raw = docs[0]
    if spec["candidate_id"] not in list(map(
        str, trace["setr_selected_ids"]
    )):
        raise SystemExit("STOP: candidate not selected " + qid)

    # Restore the immutable SourceRef contract after JSON loading.
    source_data = dict(raw["source"])
    section_path = source_data.get("section_path")
    if not isinstance(section_path, list):
        raise SystemExit(
            f"STOP: unexpected section_path type for {qid}"
        )
    if not all(isinstance(x, str) for x in section_path):
        raise SystemExit(
            f"STOP: non-string section_path for {qid}"
        )
    source_data["section_path"] = tuple(section_path)

    candidate = Candidate(
        candidate_id=str(raw["candidate_id"]),
        text=raw["text"],
        source=SourceRef(**source_data)
    )

    gold_texts = gold[qid]["supporting_texts"]
    expected_indices = [1] if qid.startswith("5a735") else [1,2]

    evidence_rows = []
    for idx, (start, end) in zip(
        expected_indices, spec["spans"]
    ):
        sentence = Sentence(
            local_id=idx + 1,
            candidate_id=candidate.candidate_id,
            start=start,
            end=end,
            text=candidate.text[start:end]
        )
        if compact(sentence.text) != compact(gold_texts[idx]):
            raise SystemExit(
                f"STOP: Gold quote mismatch: {qid}, fact {idx}"
            )

        ev = Evidence.from_sentence(sentence, candidate)
        evidence_rows.append({
            **asdict(ev),
            "gold_fact_index": idx,
            "gold_sent_id":gold[qid]["supporting_facts"][idx][1],
            "span_validated":True,
            "candidate_text_sha256":hashlib.sha256(
                candidate.text.encode()
            ).hexdigest()
        })

    sentence_map = trace.get("sentence_map")
    if sentence_map is None:
        issues.append(qid + ": sentence_map missing")

    packages.append({
        "question_id":qid,
        "turn":turn,
        "selected_candidate_id":spec["candidate_id"],
        "canonical_evidence":evidence_rows,
        "sentence_map":sentence_map,
        "original_extracted_evidence":
            trace.get("extracted_evidence", []),
        "original_judge_evidence_view":
            trace.get("judge_evidence_view", []),
        "original_sufficiency":trace.get("sufficiency"),
        "original_gap_items":trace.get("gap_items"),
        "original_stop_reason":trace.get("stop_reason"),
        "execution_approved":False
    })

def save(name,obj):
    (OUT/name).write_text(
        json.dumps(obj,ensure_ascii=False,indent=2),
        encoding="utf-8"
    )

save("canonical_evidence.json",packages)

sources = {
    "pipeline": (
        R/"src/medical_conflict_rag/pipeline.py",245,394
    ),
    "gap_ports": (
        R/"experiments/03_benchmark/tempomed/run_gap_selection.py",
        175,327
    ),
    "gap_pipeline": (
        R/"experiments/03_benchmark/tempomed/run_gap_selection.py",
        414,496
    )
}
for name,(p,a,b) in sources.items():
    lines=p.read_text(encoding="utf-8").splitlines()
    excerpt="\n".join(
        f"{i+1:4}: {lines[i]}"
        for i in range(a-1,min(b,len(lines)))
    )
    (OUT/f"{name}.txt").write_text(
        excerpt+"\n",encoding="utf-8"
    )

summary = {
    "phase":"O4a",
    "target_questions":len(packages),
    "canonical_evidence_count":sum(
        len(x["canonical_evidence"]) for x in packages
    ),
    "issues":issues,
    "replay_ready":False,
    "gpu_calls":0,
    "api_calls":0,
    "files":{
        name:str(OUT/f"{name}.txt")
        for name in sources
    }
}
save("summary.json",summary)

print("=== O4a SUMMARY ===")
print(json.dumps(summary,ensure_ascii=False,indent=2))

for p in packages:
    print("\n=== QUESTION",p["question_id"],"===")
    for ev in p["canonical_evidence"]:
        print("EVIDENCE",ev["evidence_id"],
              "SPAN",(ev["start"],ev["end"]))
    print("SENTENCE_MAP=",json.dumps(
        p["sentence_map"],ensure_ascii=False
    )[:7000])
    print("ORIGINAL_EVIDENCE_COUNT=",
          len(p["original_extracted_evidence"]))

print("\n=== PIPELINE LOOP ===")
print((OUT/"pipeline.txt").read_text())

print("\n=== GAP PIPELINE ===")
print((OUT/"gap_pipeline.txt").read_text())

print("\n=== GAP PORTS ===")
print((OUT/"gap_ports.txt").read_text())

print("\nOUTPUT_DIR=",OUT)
