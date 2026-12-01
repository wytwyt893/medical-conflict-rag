#!/usr/bin/env python3
"""O4c: baseline-vs-oracle Evidence Memory shadow replay.
CPU only. No model/API calls. No edits to original artifacts.
"""
import sys, json, copy, hashlib
from pathlib import Path
from dataclasses import asdict
from datetime import datetime, timezone

R = Path("/data/wyt/medical_conflict_rag")
B = R / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
L = B / "live_full_24"
A = R / "artifacts/oracle_audits"
O = A / ("o4c_shadow_" +
         datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))

sys.path.insert(0, str(R / "src"))
from medical_conflict_rag.contracts import Evidence, SourceRef
from medical_conflict_rag.pipeline import EvidenceMemory, WorkingSet

def read(p):
    with p.open(encoding="utf-8") as f:
        if p.suffix == ".jsonl":
            return [json.loads(s) for s in f if s.strip()]
        return json.load(f)

def filehash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def evidence(d):
    s = dict(d["source"])
    s["section_path"] = tuple(s["section_path"])
    return Evidence(
        evidence_id=d["evidence_id"],
        candidate_id=str(d["candidate_id"]),
        start=d["start"], end=d["end"],
        text=d["text"],
        source=SourceRef(**s)
    )

def serial(items):
    # JSON roundtrip restores tuples to lists, like the Trace.
    return json.loads(json.dumps(
        [asdict(e) for e in items],
        ensure_ascii=False
    ))

def advance(memory, trace, extracted):
    working = trace["working_set_after"]
    ws = WorkingSet(
        turn=working["turn"],
        candidate_ids=tuple(working["candidate_ids"])
    )
    policy = trace["evidence_view_policy"]
    memory.update(extracted, ws, policy, trace["turn"])
    return serial(memory.view())

plans = sorted(A.glob("o4b_frozen_*/injection_plan.json"))
if not plans:
    raise SystemExit("STOP: no frozen injection plan")
planfile = plans[-1]
plans = read(planfile)
traces = read(L / "traces.jsonl")
by_trace = {
    (str(t["question_id"]),t["turn"]):t
    for t in traces
}

outputs = []
for p in plans:
    q = p["question_id"]
    assert p["intervention_turn"] == 2
    t1, t2 = by_trace[(q,1)],by_trace[(q,2)]
    assert t1["stop_reason"] is None
    assert t2["working_set_update"]["committed"]

    mem = EvidenceMemory()

    # Restore the original first-turn evidence state.
    first = advance(
        mem, t1,
        tuple(evidence(x) for x in
              (t1["extracted_evidence"] or []))
    )
    if first != t1["judge_evidence_view"]:
        raise SystemExit(
            f"STOP: first-turn memory mismatch: {q}"
        )

    # Branch from the same turn-1 memory state.
    baseline_mem = copy.deepcopy(mem)
    oracle_mem = copy.deepcopy(mem)

    original = tuple(evidence(x) for x in
                     p["original_extracted_evidence"])
    additions = tuple(evidence(x["evidence"]) for x in
                      p["oracle_additions"])

    baseline_view = advance(baseline_mem,t2,original)
    if baseline_view != t2["judge_evidence_view"]:
        raise SystemExit(
            f"STOP: original turn-2 Judge input mismatch: {q}"
        )

    original_ids = {e.evidence_id for e in original}
    if any(e.evidence_id in original_ids for e in additions):
        raise SystemExit(
            f"STOP: duplicate Oracle evidence: {q}"
        )

    oracle_view = advance(
        oracle_mem,t2,original + additions
    )
    base_ids = {x["evidence_id"] for x in baseline_view}
    oracle_ids = {x["evidence_id"] for x in oracle_view}
    added = sorted(oracle_ids - base_ids)

    if not set(x.evidence_id for x in additions) <= set(added):
        raise SystemExit(
            f"STOP: Oracle additions not visible to Judge: {q}"
        )

    outputs.append({
        "question_id":q,
        "intervention_turn":2,
        "baseline_judge_evidence":baseline_view,
        "oracle_judge_evidence":oracle_view,
        "added_evidence_ids":added,
        "baseline_count":len(baseline_view),
        "oracle_count":len(oracle_view),
        "baseline_prefix_verified":True,
        "original_turn2_judge_input_verified":True,
        "live_judge_executed":False
    })

O.mkdir(parents=True, exist_ok=False)
(O/"shadow_views.json").write_text(
    json.dumps(outputs,indent=2,ensure_ascii=False),
    encoding="utf-8"
)
summary = {
    "phase":"O4c",
    "status":"CPU_SHADOW_VALIDATED",
    "questions":len(outputs),
    "added_evidence":sum(
        len(x["added_evidence_ids"]) for x in outputs
    ),
    "original_judge_views_verified":True,
    "source_fingerprints":{
        str(p.relative_to(R)):filehash(p)
        for p in [
            planfile,L/"traces.jsonl",
            R/"src/medical_conflict_rag/pipeline.py"
        ]
    },
    "live_replay_ready":False,
    "remaining":"Implement bounded live ports and divergent-query policy",
    "gpu_calls":0,
    "api_calls":0
}
(O/"summary.json").write_text(
    json.dumps(summary,indent=2,ensure_ascii=False),
    encoding="utf-8"
)

print("=== O4c SHADOW REPLAY ===")
print(json.dumps(summary,indent=2,ensure_ascii=False))
for row in outputs:
    print(
        row["question_id"],
        "Judge evidence:",
        row["baseline_count"], "->", row["oracle_count"],
        "Added:", row["added_evidence_ids"]
    )
print("OUTPUT_DIR=", O)
