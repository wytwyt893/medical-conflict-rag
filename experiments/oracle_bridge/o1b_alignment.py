#!/usr/bin/env python3
"""O1b: G1/G2 provenance and Gold-to-candidate mapping audit.
No GPU, API, project imports, or modifications to existing runs.
"""
import json, hashlib, re
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone

R = Path("/data/wyt/medical_conflict_rag")
BASE = R / "artifacts/runs/03_benchmark/hotpotqa"
G2 = BASE / "g2_diagnostic_24_20261128_01"
G1 = BASE / "g1_full_gpu1_20261130_01"
DERIVED = R / "artifacts/data/derived/hotpotqa/s2g_v1_20261123"
OUT = R / "artifacts/oracle_audits" / (
    "o1b_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
OUT.mkdir(parents=True, exist_ok=False)

def rel(p):
    return str(p.relative_to(R))

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def load(p):
    if not p.is_file():
        return None
    try:
        if p.suffix == ".jsonl":
            with p.open(encoding="utf-8") as f:
                return [json.loads(x) for x in f if x.strip()]
        return json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as e:
        return {"parse_error": str(e)[:180]}

def qid(x):
    if not isinstance(x, dict):
        return None
    for k in ("question_id", "_id", "qid", "id"):
        v = x.get(k)
        if isinstance(v, (str, int)) and str(v):
            return str(v)
    return None

def ids(obj):
    if isinstance(obj, list):
        result = []
        for x in obj:
            if isinstance(x, (str, int)):
                result.append(str(x))
            elif isinstance(x, dict) and qid(x):
                result.append(qid(x))
        return result
    if isinstance(obj, dict):
        for k in ("question_ids", "ids", "questions"):
            if isinstance(obj.get(k), list):
                return ids(obj[k])
    return []

def structure(x, depth=0):
    if isinstance(x, dict):
        if depth >= 2:
            return {"keys": list(x)[:50]}
        return {k: structure(v, depth+1)
                for k,v in list(x.items())[:55]}
    if isinstance(x, list):
        return {"length":len(x),
                "first":structure(x[0],depth+1) if x else None}
    return type(x).__name__

paths = {
    "g2_trace":G2/"live_full_24/traces.jsonl",
    "g2_predictions":G2/"live_full_24/predictions.jsonl",
    "g2_manifest":G2/"live_full_24/manifest.json",
    "g2_gold":G2/"gold_offline_24.jsonl",
    "g2_queries":G2/"queries_24.jsonl",
    "g2_retrieval":G2/"live_full_24/retrieval/retrieval_results.jsonl",
    "g1_status":G1/"status.json",
    "g1_frozen_ids":G1/"frozen_question_ids.json",
    "g1_parameters":G1/"frozen_g1_parameters.json",
    "g1_models":G1/"model_identity.json",
    "g1_provenance":G1/"provenance.json",
    "g1_preflight":G1/"preflight_report.md",
    "validation_gold":DERIVED/"offline/validation_labels.jsonl",
    "validation_queries":DERIVED/"queries/validation.jsonl"
}
raw = {k:load(p) for k,p in paths.items() if p.suffix in (".json",".jsonl")}
trace = raw.get("g2_trace") or []
gold = raw.get("g2_gold") or []
queries = raw.get("g2_queries") or []
validation = raw.get("validation_gold") or []

groups = defaultdict(list)
for t in trace:
    if isinstance(t,dict) and qid(t):
        groups[qid(t)].append(t)
trace_ids = set(groups)
gold_by_id = {qid(x):x for x in gold if qid(x)}
validation_by_id = {qid(x):x for x in validation if qid(x)}

def sf_pairs(x):
    if not isinstance(x,dict):
        return []
    sf = x.get("supporting_facts")
    if isinstance(sf,dict):
        a,b = sf.get("title",[]),sf.get("sent_id",[])
        if isinstance(a,list) and isinstance(b,list):
            return [[str(t),str(i)] for t,i in zip(a,b)]
    if isinstance(sf,list):
        pairs = []
        for item in sf:
            if isinstance(item,(list,tuple)) and len(item)>=2:
                pairs.append([str(item[0]),str(item[1])])
            elif isinstance(item,dict):
                t=item.get("title")
                i=item.get("sent_id")
                if t is not None and i is not None:
                    pairs.append([str(t),str(i)])
        return pairs
    return []

per_question = []
for q in sorted(trace_ids):
    g = gold_by_id.get(q) or validation_by_id.get(q)
    ts = sorted(groups[q],key=lambda x:x.get("turn",0))
    candidates=set()
    selected=set()
    extracted=set()
    all_candidate_fields=set()
    for t in ts:
        for c in t.get("candidate_pool",[]) or []:
            if isinstance(c,dict):
                all_candidate_fields.update(c.keys())
                if c.get("candidate_id") is not None:
                    candidates.add(str(c["candidate_id"]))
        selected.update(map(str,t.get("setr_selected_ids",[]) or []))
        for e in t.get("extracted_evidence",[]) or []:
            if isinstance(e,dict) and e.get("candidate_id") is not None:
                extracted.add(str(e["candidate_id"]))
    facts = sf_pairs(g)
    per_question.append({
        "question_id":q,
        "turn_count":len(ts),
        "gold_source":"g2_gold" if q in gold_by_id else (
            "validation_gold" if q in validation_by_id else "missing"),
        "gold_facts":facts,
        "gold_fact_count":len(facts),
        "candidate_count":len(candidates),
        "selected_count":len(selected),
        "extracted_source_count":len(extracted),
        "candidate_fields":sorted(all_candidate_fields),
        "sufficiency_timeline":[
            {"turn":t.get("turn"),
             "sufficiency":t.get("sufficiency"),
             "gap_count":len(t.get("gap_items",[]) or [])}
            for t in ts
        ]
    })

# Report schema and metadata without dumping medical or benchmark text.
file_info={}
for k,p in paths.items():
    obj=raw.get(k)
    file_info[k]={
        "path":rel(p),
        "exists":p.exists(),
        "bytes":p.stat().st_size if p.is_file() else None,
        "sha256":sha(p) if p.is_file() and p.stat().st_size<100_000_000 else None,
        "row_count":len(obj) if isinstance(obj,list) else None,
        "schema":structure(obj[0] if isinstance(obj,list) and obj else obj)
            if k in ("g2_retrieval","g2_gold","g2_trace",
                     "g2_predictions","g1_frozen_ids") else None
    }

g1_ids=ids(raw.get("g1_frozen_ids"))
g2_query_ids=ids(queries)
report={
    "phase":"O1b",
    "files":file_info,
    "g2_trace_unique_ids":len(trace_ids),
    "g2_gold_id_overlap":len(trace_ids & set(gold_by_id)),
    "validation_gold_overlap":len(trace_ids & set(validation_by_id)),
    "g2_queries_overlap":len(trace_ids & set(g2_query_ids)),
    "g1_frozen_id_count":len(g1_ids),
    "g1_g2_overlap":len(trace_ids & set(g1_ids)),
    "g1_g2_exact_set_equal":set(g1_ids)==trace_ids if g1_ids else None,
    "g1_g2_exact_order_equal":g1_ids==g2_query_ids if g1_ids else None,
    "g1_run_artifacts":[
        {"path":rel(p),"bytes":p.stat().st_size}
        for p in sorted(G1.rglob("*"))
        if p.is_file() and not p.is_symlink()
    ][:200] if G1.exists() else [],
    "per_question":per_question,
    "gold_mapping_status":"NOT_VERIFIED",
    "g1_comparability_status":"NOT_VERIFIED"
}
(OUT/"alignment.json").write_text(
    json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8"
)

lines=[
    "# O1b Oracle Gold and provenance audit","",
    f"- G2 unique questions: {len(trace_ids)}",
    f"- G2 gold overlap: {report['g2_gold_id_overlap']}",
    f"- Validation gold overlap: {report['validation_gold_overlap']}",
    f"- G1 frozen IDs: {len(g1_ids)}",
    f"- G1/G2 overlap: {report['g1_g2_overlap']}",
    f"- G1/G2 exact set equal: {report['g1_g2_exact_set_equal']}",
    "- Gold-to-candidate coverage: NOT VERIFIED",
    "- Model/API calls: 0","",
    "## Files and schemas",""
]
for k,x in file_info.items():
    lines += [
        f"### {k}",
        f"- Path: `{x['path']}`",
        f"- Exists: {x['exists']}",
        f"- Size: {x['bytes']}",
        f"- SHA256: {x['sha256']}",
        f"- Schema: `{json.dumps(x['schema'],ensure_ascii=False)[:1800]}`",
        ""
    ]
lines += ["## Per-question Gold facts",""]
for x in per_question:
    lines += [
        f"### {x['question_id']}",
        f"- Gold source: {x['gold_source']}",
        f"- Gold facts (title, sent_id): {json.dumps(x['gold_facts'],ensure_ascii=False)}",
        f"- Candidate / selected / extracted: "
        f"{x['candidate_count']} / {x['selected_count']} / "
        f"{x['extracted_source_count']}",
        f"- Candidate fields: {x['candidate_fields']}",
        f"- Judge timeline: {x['sufficiency_timeline']}",
        ""
    ]
lines += ["## G1 run files",""]
lines += [f"- `{x['path']}`" for x in report["g1_run_artifacts"]]
(OUT/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")

print("=== O1b GOLD ALIGNMENT ===")
for k in ("g2_trace_unique_ids","g2_gold_id_overlap",
          "validation_gold_overlap","g2_queries_overlap",
          "g1_frozen_id_count","g1_g2_overlap",
          "g1_g2_exact_set_equal","g1_g2_exact_order_equal"):
    print(k,report[k])
print("\n=== CRITICAL SCHEMAS ===")
for k in ("g2_gold","g2_retrieval","g2_predictions","g1_frozen_ids"):
    print(k,json.dumps(file_info[k]["schema"],ensure_ascii=False)[:2400])
print("\n=== G1 STATUS / PARAMETERS / IDENTITY ===")
for k in ("g1_status","g1_parameters","g1_models","g1_provenance"):
    print(k,json.dumps(raw.get(k),ensure_ascii=False)[:3500])
print("\n=== GOLD FACT COUNT DISTRIBUTION ===")
print(dict(Counter(x["gold_fact_count"] for x in per_question)))
print("\n=== G1 OUTPUT FILES ===")
for x in report["g1_run_artifacts"][:45]:
    print(x["path"])
print("\nREPORT_PATH="+str(OUT/"REPORT.md"))
print("JSON_PATH="+str(OUT/"alignment.json"))
