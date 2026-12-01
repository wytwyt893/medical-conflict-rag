#!/usr/bin/env python3
"""O1c: conservative Gold evidence reachability audit."""
import json, re, hashlib
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone

R = Path("/data/wyt/medical_conflict_rag")
B = R / "artifacts/runs/03_benchmark/hotpotqa"
D = B / "g2_diagnostic_24_20261128_01"
L = D / "live_full_24"
O = R / "artifacts/oracle_audits" / (
    "o1c_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
O.mkdir(parents=True, exist_ok=False)

def read(path):
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]
    return json.loads(path.read_text(encoding="utf-8"))

def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().casefold()

def flatten(x, prefix="", depth=0):
    if depth > 5:
        return {}
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(flatten(v, prefix + "." + str(k), depth+1))
        return out
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x[:30]):
            out.update(flatten(v, prefix + f"[{i}]", depth+1))
        return out
    if isinstance(x, (str, int, float)):
        return {prefix.lstrip("."): str(x)}
    return {}

def text_fields(obj):
    flat = flatten(obj)
    return {
        k:v for k,v in flat.items()
        if re.search(
            r"(^|\.)(text|content|body|snippet|passage|"
            r"raw_text|document|sentence)$", k, re.I
        )
    }

def cid(obj):
    if isinstance(obj, dict):
        for k in ("candidate_id", "id", "chunk_id", "doc_id"):
            if obj.get(k) is not None:
                return str(obj[k])
    return None

gold = read(D / "gold_offline_24.jsonl")
traces = read(L / "traces.jsonl")
retrieval = read(L / "retrieval/retrieval_results.jsonl")
preds = read(L / "predictions.jsonl")
g1ids = read(
    B / "g1_full_gpu1_20261130_01/frozen_question_ids.json"
)

g2ids = {str(x["question_id"]) for x in gold}
fullids = set(map(str, g1ids.get("full", [])))

trace_by_q = defaultdict(list)
for t in traces:
    trace_by_q[str(t["question_id"])].append(t)

ret_by_q = defaultdict(list)
for r in retrieval:
    ret_by_q[str(r.get("question_id"))].append(r)

pred_by_q = {
    str(x["question_id"]):x for x in preds
}

def gold_facts(g):
    sf = g.get("supporting_facts", [])
    texts = g.get("supporting_texts", [])
    facts = []
    if isinstance(sf, list):
        for i, p in enumerate(sf):
            if not isinstance(p, (list, tuple)) or len(p)<2:
                continue
            facts.append({
                "title":str(p[0]),
                "sent_id":p[1],
                "text":str(texts[i]) if i<len(texts) else ""
            })
    return facts

# Construct an index from actual retrieval results, not guessed IDs.
def retrieval_candidates(q):
    records = {}
    structure = []
    for r in ret_by_q[q]:
        for hit in r.get("retrieval_hits", []) or []:
            if not isinstance(hit, dict):
                continue
            candidate = hit.get("candidate")
            if not isinstance(candidate, dict):
                continue
            key = cid(candidate)
            if key is None:
                continue
            records.setdefault(key, []).append(candidate)
            if len(structure) < 3:
                structure.append({
                    "hit_keys":list(hit.keys()),
                    "candidate_keys":list(candidate.keys()),
                    "flat_keys":list(flatten(candidate).keys())[:65]
                })
    return records, structure

def matches_gold_text(fact, candidates):
    quote = norm(fact["text"])
    if len(quote) < 25:
        return []
    found = []
    for candidate_id, values in candidates.items():
        for obj in values:
            fields = text_fields(obj)
            for field, value in fields.items():
                if quote in norm(value):
                    found.append({
                        "candidate_id":candidate_id,
                        "field":field,
                        "match_type":"full_gold_text_containment"
                    })
                    break
            else:
                continue
            break
    return found

rows = []
diagnostics = []
for g in gold:
    q = str(g["question_id"])
    ts = sorted(
        trace_by_q[q], key=lambda x:x.get("turn",0)
    )
    ret, schemas = retrieval_candidates(q)

    selected = set()
    extracted_ids = set()
    evidence = []
    trace_candidate_ids = set()

    for t in ts:
        selected.update(
            map(str, t.get("setr_selected_ids",[]) or [])
        )
        for c in t.get("candidate_pool",[]) or []:
            if isinstance(c,dict) and cid(c):
                trace_candidate_ids.add(cid(c))
        for e in t.get("extracted_evidence",[]) or []:
            if not isinstance(e,dict):
                continue
            if e.get("candidate_id") is not None:
                extracted_ids.add(str(e["candidate_id"]))
            evidence.append(e)

    facts = []
    for f in gold_facts(g):
        candidate_matches = matches_gold_text(f, ret)
        candidate_ids = {
            x["candidate_id"] for x in candidate_matches
        }
        chosen = candidate_ids & selected
        extracted_source = candidate_ids & extracted_ids

        quote = norm(f["text"])
        extracted_full_quote = bool(
            len(quote)>=25 and any(
                quote in norm(e.get("text",""))
                for e in evidence
            )
        )

        facts.append({
            **f,
            "gold_text_length":len(quote),
            "text_containment_candidate_ids":sorted(candidate_ids),
            "text_containment_selected_ids":sorted(chosen),
            "text_containment_extractor_source_ids":
                sorted(extracted_source),
            "full_gold_text_in_extractor":extracted_full_quote,
            "strict_provenance_verified":False,
            "match_details":candidate_matches
        })

    rows.append({
        "question_id":q,
        "gold_facts":facts,
        "gold_count":len(facts),
        "candidate_text_matches":sum(
            bool(f["text_containment_candidate_ids"])
            for f in facts
        ),
        "selected_text_matches":sum(
            bool(f["text_containment_selected_ids"])
            for f in facts
        ),
        "extractor_full_quote_matches":sum(
            f["full_gold_text_in_extractor"] for f in facts
        ),
        "trace_turns":len(ts),
        "retrieval_rows":len(ret_by_q[q]),
        "retrieval_candidate_ids":len(ret),
        "candidate_id_overlap":len(
            set(ret) & trace_candidate_ids
        ),
        "prediction_present":q in pred_by_q
    })
    if len(diagnostics)<4:
        diagnostics.append({
            "question_id":q,
            "retrieval_schema":schemas,
            "first_trace_candidate_keys":
                list((ts[0].get("candidate_pool") or [{}])[0])
                if ts and ts[0].get("candidate_pool") else [],
            "first_extractor_keys":
                list(evidence[0]) if evidence else []
        })

summary = {
    "phase":"O1c",
    "question_count":len(rows),
    "gold_facts":sum(x["gold_count"] for x in rows),
    "g2_subset_of_g1_full":g2ids.issubset(fullids),
    "g1_full_id_count":len(fullids),
    "g1_g2_overlap":len(g2ids & fullids),
    "retrieval_candidate_text_hits":sum(
        x["candidate_text_matches"] for x in rows
    ),
    "setr_selected_text_hits":sum(
        x["selected_text_matches"] for x in rows
    ),
    "extractor_full_quote_hits":sum(
        x["extractor_full_quote_matches"] for x in rows
    ),
    "candidate_id_overlap_total":sum(
        x["candidate_id_overlap"] for x in rows
    ),
    "strict_gold_recall":"NOT_YET_VERIFIED",
    "match_warning":
        "Full text containment is a proxy, not verified "
        "title+sentence_id provenance. Zero hits may reflect "
        "missing candidate text or altered formatting.",
    "gpu_calls":0,
    "api_calls":0
}

(O/"summary.json").write_text(
    json.dumps(summary,ensure_ascii=False,indent=2),
    encoding="utf-8"
)
(O/"per_question.json").write_text(
    json.dumps(rows,ensure_ascii=False,indent=2),
    encoding="utf-8"
)
(O/"field_diagnostics.json").write_text(
    json.dumps(diagnostics,ensure_ascii=False,indent=2),
    encoding="utf-8"
)

lines = [
    "# Bridge Oracle O1c: Gold Reachability",
    "",
    "## Summary",
    "```json",
    json.dumps(summary,ensure_ascii=False,indent=2),
    "```",
    "",
    "## Per-question evidence containment",
    "",
    "| QID | Turns | Gold | Retriever | SetR | Extractor |",
    "|---|---:|---:|---:|---:|---:|"
]
for r in rows:
    lines.append(
        f"| {r['question_id']} | {r['trace_turns']} | "
        f"{r['gold_count']} | "
        f"{r['candidate_text_matches']} | "
        f"{r['selected_text_matches']} | "
        f"{r['extractor_full_quote_matches']} |"
    )
lines += [
    "",
    "## Important limitation",
    "The above hits are text-containment indicators.",
    "They are NOT strict supporting-fact recall until",
    "title/sentence provenance and corpus mapping are verified.",
    "Missing text fields may produce false negatives."
]
(O/"REPORT.md").write_text(
    "\n".join(lines)+"\n",encoding="utf-8"
)

print("\n=== O1c SUMMARY ===")
print(json.dumps(summary,ensure_ascii=False,indent=2))
print("\n=== FIELD DIAGNOSTICS ===")
print(json.dumps(diagnostics,ensure_ascii=False,indent=2)[:9000])
print("\n=== PER QUESTION ===")
for r in rows:
    print(
        r["question_id"],
        "gold=",r["gold_count"],
        "ret=",r["candidate_text_matches"],
        "setr=",r["selected_text_matches"],
        "ext=",r["extractor_full_quote_matches"],
        "candidate_id_overlap=",r["candidate_id_overlap"]
    )
print("\nREPORT_PATH="+str(O/"REPORT.md"))
print("DETAIL_PATH="+str(O/"per_question.json"))
