#!/usr/bin/env python3
"""O1d: provenance-aware, turn-aware Bridge evidence audit."""
import json, re, csv, hashlib
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict, Counter

R = Path("/data/wyt/medical_conflict_rag")
D = R / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
L = D / "live_full_24"
OUT = R / "artifacts/oracle_audits" / (
    "o1d_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
OUT.mkdir(parents=True, exist_ok=False)

FILES = {
    "gold": D/"gold_offline_24.jsonl",
    "trace": L/"traces.jsonl",
    "retrieval": L/"retrieval/retrieval_results.jsonl",
    "predictions": L/"predictions.jsonl",
}
def read(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):
            h.update(chunk)
    return h.hexdigest()

def normalize(x):
    return re.sub(r"\s+"," ",str(x)).strip().casefold()

def title_key(x):
    x = str(x).replace("_"," ")
    return normalize(x)

def quoted(needle, haystack):
    n = normalize(needle)
    return len(n) >= 25 and n in normalize(haystack)

def fact_list(g):
    facts=[]
    sf=g.get("supporting_facts",[])
    texts=g.get("supporting_texts",[])
    for i,pair in enumerate(sf):
        if isinstance(pair,(list,tuple)) and len(pair)>=2:
            facts.append({
                "title":str(pair[0]),
                "sent_id":pair[1],
                "text":str(texts[i]) if i<len(texts) else ""
            })
    return facts

gold=read(FILES["gold"])
traces=read(FILES["trace"])
retrieval=read(FILES["retrieval"])
predictions=read(FILES["predictions"])

tr=defaultdict(list)
ret=defaultdict(list)
for x in traces:
    tr[str(x["question_id"])].append(x)
for x in retrieval:
    ret[str(x["question_id"])].append(x)

pred_ids={str(x["question_id"]) for x in predictions}

rows=[]
diagnostics=[]
for g in gold:
    q=str(g["question_id"])
    turns=sorted(tr[q],key=lambda x:x["turn"])

    # Retrieval records grouped by actual turn.
    candidates=defaultdict(dict)
    for r in ret[q]:
        turn=r.get("turn")
        for hit in r.get("retrieval_hits",[]) or []:
            c=hit.get("candidate") if isinstance(hit,dict) else None
            if not isinstance(c,dict):
                continue
            cid=c.get("candidate_id")
            if cid is None or not isinstance(turn,int):
                continue
            candidates[turn][str(cid)]=c

    selected=defaultdict(set)
    extracted=defaultdict(list)
    pool=defaultdict(set)
    for t in turns:
        turn=t["turn"]
        selected[turn].update(
            map(str,t.get("setr_selected_ids",[]) or [])
        )
        for c in t.get("candidate_pool",[]) or []:
            if isinstance(c,dict) and c.get("candidate_id") is not None:
                pool[turn].add(str(c["candidate_id"]))
        extracted[turn].extend(
            e for e in (t.get("extracted_evidence",[]) or [])
            if isinstance(e,dict)
        )

    for index,f in enumerate(fact_list(g)):
        matches=[]
        for turn,docs in candidates.items():
            for cid,c in docs.items():
                refs=c.get("structure_refs") or {}
                if not isinstance(refs,dict):
                    refs={}
                title=refs.get("title")
                verified=refs.get("article_identity_verified") is True
                same_title=(
                    title is not None and
                    title_key(title)==title_key(f["title"])
                )
                text_match=quoted(f["text"],c.get("text",""))
                if text_match or same_title:
                    matches.append({
                        "turn":turn,
                        "candidate_id":cid,
                        "title_match":same_title,
                        "article_verified":verified,
                        "text_match":text_match,
                        "selected_same_turn":cid in selected[turn],
                        "in_trace_pool":cid in pool[turn]
                    })

        # Conservative accepted match:
        # verified article + same title + full Gold quote.
        strict=[
            m for m in matches
            if m["title_match"] and m["article_verified"]
            and m["text_match"]
        ]
        text_only=[m for m in matches if m["text_match"]]
        strict_selected=[
            m for m in strict if m["selected_same_turn"]
        ]

        # Extractor: exact quotation plus candidate provenance.
        # This is NOT semantic evidence sufficiency.
        strict_source_ids={
            m["candidate_id"] for m in strict
        }
        extracted_matches=[]
        for turn,es in extracted.items():
            for e in es:
                cid=str(e.get("candidate_id",""))
                if (cid in strict_source_ids and
                    quoted(f["text"],e.get("text",""))):
                    extracted_matches.append({
                        "turn":turn,"candidate_id":cid
                    })

        first=lambda seq: min(
            (x["turn"] for x in seq),default=None
        )

        if not text_only:
            group="R_NOT_TEXT_MATCHED"
        elif not strict:
            group="PROVENANCE_UNVERIFIED"
        elif not strict_selected:
            group="S_NOT_SELECTED_SAME_TURN"
        elif not extracted_matches:
            group="E_FULL_QUOTE_NOT_PRESERVED"
        else:
            group="E_FULL_QUOTE_PRESERVED"

        rows.append({
            "question_id":q,
            "fact_index":index,
            "gold_title":f["title"],
            "gold_sent_id":f["sent_id"],
            "gold_quote_len":len(normalize(f["text"])),
            "first_retrieval_turn":first(strict),
            "first_selected_turn":first(strict_selected),
            "first_extracted_turn":first(extracted_matches),
            "text_match":bool(text_only),
            "strict_article_quote_match":bool(strict),
            "selected_same_turn":bool(strict_selected),
            "extracted_full_quote":bool(extracted_matches),
            "group":group,
            "matching_candidate_ids":sorted({
                x["candidate_id"] for x in strict
            }),
            "possible_matches":matches[:60],
        })

    diagnostics.append({
        "question_id":q,
        "trace_turns":len(turns),
        "retrieval_turns":sorted(candidates),
        "candidate_counts":{
            str(k):len(v) for k,v in candidates.items()
        },
        "selected_counts":{
            str(k):len(v) for k,v in selected.items()
        },
        "retrieval_selected_id_overlap":{
            str(k):len(set(v)&selected[k])
            for k,v in candidates.items()
        },
        "prediction_present":q in pred_ids
    })

counts=Counter(x["group"] for x in rows)
complete={}
for q in {x["question_id"] for x in rows}:
    subset=[x for x in rows if x["question_id"]==q]
    complete[q]={
        "gold_facts":len(subset),
        "all_strict_retrieved":all(
            x["strict_article_quote_match"] for x in subset
        ),
        "all_strict_selected":all(
            x["selected_same_turn"] for x in subset
        ),
        "all_full_quotes_extracted":all(
            x["extracted_full_quote"] for x in subset
        ),
        "fact_groups":Counter(x["group"] for x in subset)
    }

summary={
    "phase":"O1d",
    "question_count":len(complete),
    "fact_count":len(rows),
    "group_counts":dict(counts),
    "strict_retrieved_facts":sum(
        x["strict_article_quote_match"] for x in rows
    ),
    "strict_selected_facts":sum(
        x["selected_same_turn"] for x in rows
    ),
    "full_quote_extracted_facts":sum(
        x["extracted_full_quote"] for x in rows
    ),
    "questions_all_strict_retrieved":sum(
        x["all_strict_retrieved"] for x in complete.values()
    ),
    "questions_all_strict_selected":sum(
        x["all_strict_selected"] for x in complete.values()
    ),
    "questions_all_full_quotes_extracted":sum(
        x["all_full_quotes_extracted"] for x in complete.values()
    ),
    "source_hashes":{k:sha(p) for k,p in FILES.items()},
    "limitations":[
        "Strict here means verified article title plus full Gold quote.",
        "Original sentence index is not independently resolved.",
        "Text extraction may preserve sufficient meaning without full quote.",
        "One-question multi-hop coverage uses all observed turns.",
        "No counterfactual replay or causal attribution performed."
    ],
    "gpu_calls":0,"api_calls":0
}

def write_json(name,obj):
    (OUT/name).write_text(
        json.dumps(obj,ensure_ascii=False,indent=2),
        encoding="utf-8"
    )
write_json("summary.json",summary)
write_json("facts.json",rows)
write_json("question_diagnostics.json",diagnostics)
write_json("question_summary.json",complete)

with (OUT/"facts.csv").open("w",encoding="utf-8",newline="") as f:
    fields=[
        "question_id","fact_index","gold_title","gold_sent_id",
        "first_retrieval_turn","first_selected_turn",
        "first_extracted_turn","text_match",
        "strict_article_quote_match","selected_same_turn",
        "extracted_full_quote","group"
    ]
    writer=csv.DictWriter(f,fieldnames=fields,
                          extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)

lines=[
    "# Bridge Oracle O1d",
    "",
    "## Summary","```json",
    json.dumps(summary,ensure_ascii=False,indent=2),
    "```","",
    "## Question matrix",
    "| Question ID | Gold | All retrieved | All selected | All quoted |",
    "|---|---:|---|---|---|"
]
for q,x in sorted(complete.items()):
    lines.append(
        f"| {q} | {x['gold_facts']} | "
        f"{x['all_strict_retrieved']} | "
        f"{x['all_strict_selected']} | "
        f"{x['all_full_quotes_extracted']} |"
    )
lines += [
    "",
    "Important: This is evidence-reachability auditing,",
    "not a measured Oracle intervention outcome."
]
(OUT/"REPORT.md").write_text(
    "\n".join(lines)+"\n",encoding="utf-8"
)

print("=== O1d STRICT ALIGNMENT ===")
print(json.dumps(summary,ensure_ascii=False,indent=2))
print("\n=== PER-FACT GROUP COUNTS ===")
for k,v in sorted(counts.items()):
    print(k,v)
print("\n=== QUESTION-LEVEL COVERAGE ===")
for q,x in sorted(complete.items()):
    print(q,"gold=",x["gold_facts"],
          "R=",x["all_strict_retrieved"],
          "S=",x["all_strict_selected"],
          "E=",x["all_full_quotes_extracted"])
print("\nREPORT_PATH="+str(OUT/"REPORT.md"))
print("FACT_CSV_PATH="+str(OUT/"facts.csv"))
