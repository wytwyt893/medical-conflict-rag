#!/usr/bin/env python3
"""Bridge-24 conservative Gold alignment and module-specific Oracle plans. CPU only."""
import json, re, hashlib, unicodedata
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
BASE = ROOT/"artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
PREP = ROOT/"artifacts/oracle_audits/bridge24_other_oracles_prep_v1"
OUT = ROOT/"artifacts/oracle_audits/bridge24_module_selection_v1"
GOLD = BASE/"gold_offline_24.jsonl"
TRACE = BASE/"live_full_24/traces.jsonl"

def read(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

def write(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False, default=str)+"\n")

def norm(x):
    x = unicodedata.normalize("NFKC", str(x)).casefold()
    return re.sub(r"\s+", " ", x).strip()

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def support_texts(obj):
    """Extract explicit support text, not answer strings or page titles."""
    values = []
    def walk(x):
        if isinstance(x, str):
            if len(norm(x)) >= 18:
                values.append(x)
        elif isinstance(x, dict):
            keys = ("text", "sentence", "supporting_text",
                    "supporting_sentence", "content")
            matched = [k for k in keys if k in x]
            if matched:
                for k in matched: walk(x[k])
            else:
                for v in x.values(): walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x: walk(v)
    walk(obj)
    return list(dict.fromkeys(values))

def candidate_id(h):
    c = h.get("candidate", {})
    return str(c.get("candidate_id", ""))

def candidate_text(h):
    c = h.get("candidate", {})
    for key in ("text", "content", "chunk_text"):
        if isinstance(c.get(key), str) and c[key]:
            return c[key]
    return ""

def match(gold_text, body):
    a, b = norm(gold_text), norm(body)
    return bool(a and b and a in b)

def judge_output(t):
    raw = t.get("judge_raw", {})
    txt = raw.get("text", "") if isinstance(raw,dict) else str(raw)
    try:
        return json.loads(txt)
    except (TypeError, ValueError):
        return {"unparsed_text":txt[:2000]}

assert TRACE.is_file() and GOLD.is_file()
assert (PREP/"manifest.json").is_file()

previous=json.loads((PREP/"manifest.json").read_text())
assert previous["source_trace_sha256"]==sha(TRACE)
assert previous["source_gold_sha256"]==sha(GOLD)

traces=read(TRACE)
golds=read(GOLD)
assert len(traces)==67 and len(golds)==24
byqid=defaultdict(list)
for t in traces:
    byqid[str(t["question_id"])].append(t)
for q in byqid:
    byqid[q].sort(key=lambda x:int(x["turn"]))

OUT.mkdir(parents=True,exist_ok=True)
all_rows=[]
rplans=[]
splans=[]
jplans=[]
counts=Counter()
unresolved=[]

for gold in golds:
    qid=str(gold["question_id"])
    ts=byqid[qid]
    supports=support_texts(gold.get("supporting_texts", []))
    counts["support_items"]+=len(supports)
    if not supports:
        unresolved.append({"question_id":qid,"reason":"no_parseable_supporting_texts"})
        all_rows.append({
            "question_id":qid,"support_count":0,
            "classification":"requires_gold_schema_review"
        })
        continue

    # Preserve actual retrieved hit objects for possible later replay.
    hits_by_turn={}
    sel_by_turn={}
    for t in ts:
        turn=int(t["turn"])
        hits_by_turn[turn]=t.get("retrieval_hits",[])
        sel_by_turn[turn]=set(map(str,t.get("setr_selected_ids",[])))

    matches={}
    for i,s in enumerate(supports):
        per_turn={}
        for turn,hits in hits_by_turn.items():
            per_turn[turn]=[
                candidate_id(h)
                for h in hits if match(s,candidate_text(h))
            ]
        matches[i]=per_turn

    # Identifying a missing support is not equivalent to knowing
    # its corpus chunk ID; unresolved IDs must not be invented.
    global_hit_library=defaultdict(list)
    for turn,hits in hits_by_turn.items():
        for h in hits:
            global_hit_library[candidate_id(h)].append((turn,h))

    q_retriever=[]
    q_setr=[]
    q_judge=[]
    for turn,hits in hits_by_turn.items():
        selected=sel_by_turn[turn]
        missing=[]
        dropped=[]
        in_judge=[]
        ev=tsevidence=next(
            t.get("judge_evidence_view",[])
            for t in ts if int(t["turn"])==turn
        )

        for i,s in enumerate(supports):
            retrieved=matches[i][turn]
            if not retrieved:
                # A prior/other-round hit is a verified original retrieved
                # object, not an invented corpus candidate.
                alternative=[
                    {"source_turn":other,
                     "candidate_id":cid}
                    for other,ids in matches[i].items()
                    if other!=turn for cid in ids
                ]
                missing.append({
                    "support_index":i,"gold_text":s,
                    "existing_other_turn_hits":alternative
                })
            elif not any(cid in selected for cid in retrieved):
                dropped.append({
                    "support_index":i,"gold_text":s,
                    "retrieved_candidate_ids":retrieved
                })

            if any(match(s,e.get("text","")) for e in ev):
                in_judge.append(i)

        if missing:
            q_retriever.append({
                "question_id":qid,"turn":turn,
                "missing_supports":missing,
                "retrieval_query":next(
                    t.get("retrieval_query")
                    for t in ts if int(t["turn"])==turn
                ),
                "candidate_source":"historical_round_hits_or_corpus_alignment",
                "oracle_ready":False,
                "next_action":"verify source chunk from frozen corpus and TopK replacement policy"
            })
        if dropped:
            add=sorted({
                cid for d in dropped
                for cid in d["retrieved_candidate_ids"]
            })
            q_setr.append({
                "question_id":qid,"turn":turn,
                "gold_dropped":dropped,
                "add_candidate_ids":add,
                "selected_candidate_ids":sorted(selected),
                "candidate_snapshot":[
                    h for h in hits if candidate_id(h) in add
                ],
                "oracle_ready_for_review":True,
                "next_action":"validate exact support and SetR selection contract"
            })

        judge=judge_output(next(
            t for t in ts if int(t["turn"])==turn
        ))
        all_covered=len(in_judge)==len(supports)
        # Gold coverage alone is a diagnostic; do not fabricate a
        # replacement Judge decision or Gap.
        if all_covered or in_judge:
            q_judge.append({
                "question_id":qid,"turn":turn,
                "covered_support_indices":in_judge,
                "gold_support_count":len(supports),
                "all_gold_evidence_visible":all_covered,
                "original_judge":judge,
                "frozen_evidence_view":ev,
                "replacement_judge_raw":None,
                "oracle_ready":False,
                "next_action":"verify evidence sufficiency and correct Gap"
            })

    row={
        "question_id":qid,
        "support_count":len(supports),
        "support_texts":supports,
        "support_alignment": [
            {
                "index":i,"text":s,
                "matched_candidate_ids_by_turn":matches[i],
                "found_in_any_retrieval":any(matches[i].values())
            }
            for i,s in enumerate(supports)
        ],
        "retriever_candidate_turns":[x["turn"] for x in q_retriever],
        "setr_candidate_turns":[x["turn"] for x in q_setr],
        "judge_review_turns":[x["turn"] for x in q_judge],
        "all_supports_found_somewhere":all(any(v.values()) for v in matches.values())
    }
    all_rows.append(row)
    rplans.extend(q_retriever)
    splans.extend(q_setr)
    jplans.extend(q_judge)
    counts["retriever_candidate_turns"]+=len(q_retriever)
    counts["setr_candidate_turns"]+=len(q_setr)
    counts["judge_review_turns"]+=len(q_judge)

write(OUT/"question_module_matrix.jsonl",all_rows)
write(OUT/"retriever_oracle_candidates.jsonl",rplans)
write(OUT/"setr_oracle_candidates.jsonl",splans)
write(OUT/"judge_oracle_review.jsonl",jplans)
write(OUT/"unresolved.jsonl",unresolved)

manifest={
    "phase":"BRIDGE24_ORACLE_MODULE_SELECTION",
    "status":"conservative_candidate_plans_not_final_interventions",
    "source_trace_sha256":sha(TRACE),
    "source_gold_sha256":sha(GOLD),
    "questions":24,
    "trace_turns":67,
    "counts":dict(counts),
    "rules":{
        "retriever":"gold text absent from current TopK; corpus mapping pending",
        "setr":"gold text present in retrieved chunk but no matching chunk selected",
        "judge":"gold text visible in Judge; correctness still requires evidence audit",
        "overlap_allowed":True,
        "gold_answer_not_used_as_oracle_evidence":True
    }
}
(OUT/"manifest.json").write_text(
    json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",
    encoding="utf-8"
)

print("=== BRIDGE24 MODULE SHORTLIST ===")
print("SUPPORT_TEXTS:",counts["support_items"])
for name,plans in [
    ("RETRIEVER",rplans),
    ("SETR",splans),
    ("JUDGE_REVIEW",jplans)
]:
    qids=sorted({x["question_id"] for x in plans})
    print(f"\n{name}: {len(qids)} questions; {len(plans)} turns")
    for q in qids:
        turns=[x["turn"] for x in plans if x["question_id"]==q]
        print(" ",q,"turns=",turns)

print("\nUNRESOLVED:",len(unresolved))
print("OUTPUT_DIR:",OUT)
print("GPU_CALLS=0 API_CALLS=0")
