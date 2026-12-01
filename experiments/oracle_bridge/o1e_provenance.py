#!/usr/bin/env python3
"""O1e: diagnose Gold provenance and same-turn transfer.
No GPU, API calls, model imports or original-file modifications.
"""
import json, re
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone

ROOT = Path("/data/wyt/medical_conflict_rag")
BASE = ROOT / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
LIVE = BASE / "live_full_24"
OUT = ROOT / "artifacts/oracle_audits" / (
    "o1e_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
OUT.mkdir(parents=True, exist_ok=False)

def read_jsonl(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def norm(x):
    return re.sub(r"\s+", " ", str(x)).strip().casefold()

def norm_title(x):
    return norm(str(x).replace("_", " "))

def quote_match(needle, haystack):
    n = norm(needle)
    return len(n) >= 25 and n in norm(haystack)

gold = read_jsonl(BASE / "gold_offline_24.jsonl")
traces = read_jsonl(LIVE / "traces.jsonl")
retrieval = read_jsonl(
    LIVE / "retrieval/retrieval_results.jsonl"
)

T = defaultdict(dict)
R = defaultdict(lambda: defaultdict(dict))

for t in traces:
    T[str(t["question_id"])][t["turn"]] = t

for r in retrieval:
    q, turn = str(r["question_id"]), r["turn"]
    for hit in r.get("retrieval_hits", []) or []:
        c = hit.get("candidate") if isinstance(hit, dict) else None
        if isinstance(c, dict) and c.get("candidate_id") is not None:
            R[q][turn][str(c["candidate_id"])] = c

facts = []
flag_counts = Counter()
title_counts = Counter()
per_question = defaultdict(list)
examples = []

for g in gold:
    q = str(g["question_id"])
    support = g["supporting_facts"]
    texts = g["supporting_texts"]

    for i, pair in enumerate(support):
        gt, sid = str(pair[0]), pair[1]
        sentence = texts[i] if i < len(texts) else ""
        matches = []

        for turn, candidates in R[q].items():
            trace = T[q].get(turn, {})
            selected = set(map(
                str, trace.get("setr_selected_ids", []) or []
            ))
            extracted = trace.get("extracted_evidence", []) or []

            for cid, c in candidates.items():
                refs = c.get("structure_refs") or {}
                if not isinstance(refs, dict):
                    refs = {}

                title = refs.get("title")
                flag = refs.get("article_identity_verified")
                qm = quote_match(sentence, c.get("text", ""))
                tm = (
                    title is not None and
                    norm_title(gt) == norm_title(title)
                )

                flag_counts[str(flag)] += 1
                if qm:
                    title_counts[
                        "quote_yes_title_" + str(tm)
                    ] += 1

                if not (qm or tm):
                    continue

                same_turn_extracted = [
                    e for e in extracted
                    if isinstance(e, dict)
                    and str(e.get("candidate_id")) == cid
                ]

                matches.append({
                    "turn": turn,
                    "candidate_id": cid,
                    "quote": qm,
                    "title": tm,
                    "flag": flag,
                    "selected": cid in selected,
                    "extracted_source": bool(same_turn_extracted),
                    "extracted_full_quote": any(
                        quote_match(sentence, e.get("text", ""))
                        for e in same_turn_extracted
                    ),
                    "candidate_title": str(title)[:180],
                    "source_document_id":
                        str((c.get("source") or {}).get(
                            "document_id", ""
                        ))[:180]
                })

        quote = [m for m in matches if m["quote"]]
        title_quote = [
            m for m in quote if m["title"]
        ]
        strict = [
            m for m in title_quote if m["flag"] is True
        ]

        record = {
            "question_id": q,
            "fact_index": i,
            "gold_title": gt,
            "gold_sent_id": sid,
            "gold_text_length": len(norm(sentence)),
            "quote_found": bool(quote),
            "title_quote_found": bool(title_quote),
            "strict_found": bool(strict),
            "quote_selected_same_turn": any(
                m["selected"] for m in quote
            ),
            "title_quote_selected_same_turn": any(
                m["selected"] for m in title_quote
            ),
            "quote_extracted_source_same_turn": any(
                m["selected"] and m["extracted_source"]
                for m in quote
            ),
            "quote_extracted_full_same_turn": any(
                m["selected"] and m["extracted_full_quote"]
                for m in quote
            ),
            "matches": matches[:100]
        }
        facts.append(record)
        per_question[q].append(record)

        if quote and len(examples) < 8:
            examples.append({
                "qid": q,
                "gold_title": gt,
                "matches": quote[:3]
            })

metrics = [
    "quote_found",
    "title_quote_found",
    "strict_found",
    "quote_selected_same_turn",
    "title_quote_selected_same_turn",
    "quote_extracted_source_same_turn",
    "quote_extracted_full_same_turn"
]

summary = {
    "phase": "O1e",
    "questions": len(per_question),
    "gold_facts": len(facts),
    "fact_metrics": {
        k: sum(bool(x[k]) for x in facts)
        for k in metrics
    },
    "question_all_facts": {
        k: sum(
            all(x[k] for x in rows)
            for rows in per_question.values()
        )
        for k in metrics
    },
    "article_verified_flag_distribution":
        dict(flag_counts),
    "quote_title_cross_tab": dict(title_counts),
    "limitations": [
        "Article+quote is not independent sentence-ID verification.",
        "Full-quote matching can miss useful partial extraction.",
        "Candidate reappearance in working memory is not fully audited.",
        "No counterfactual Oracle intervention was executed."
    ],
    "gpu_calls": 0,
    "api_calls": 0
}

for name, obj in [
    ("summary.json", summary),
    ("facts.json", facts)
]:
    (OUT / name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

lines = [
    "# O1e Provenance Diagnosis",
    "",
    "## Summary",
    "```json",
    json.dumps(summary, ensure_ascii=False, indent=2),
    "```",
    "",
    "## Representative candidate mappings",
    "```json",
    json.dumps(examples, ensure_ascii=False, indent=2),
    "```",
    "",
    "## Limitations",
    *["- " + x for x in summary["limitations"]]
]
(OUT / "REPORT.md").write_text(
    "\n".join(lines) + "\n", encoding="utf-8"
)

print("=== O1e SUMMARY ===")
print(json.dumps(summary, ensure_ascii=False, indent=2))

print("\n=== REPRESENTATIVE MAPPINGS ===")
print(json.dumps(
    examples[:5], ensure_ascii=False, indent=2
)[:9000])

print("\nREPORT_PATH=" + str(OUT / "REPORT.md"))
print("FACTS_PATH=" + str(OUT / "facts.json"))
