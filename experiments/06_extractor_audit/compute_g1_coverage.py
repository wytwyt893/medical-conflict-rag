import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean

R = Path.cwd()

G = R / (
    "artifacts/runs/03_benchmark/tempomed/"
    "frozen_shuffle_A_20261108_01"
)

P = R / (
    "artifacts/runs/05_reasoner_ablation/"
    "g1_reasoner27b_full_replay_20261202_01/"
    "paired_cases_full.jsonl"
)

O = R / "artifacts/ablation_audits/extractor_g1_coverage_v1"

assert not O.exists(), f"Output already exists: {O}"

def readl(p):
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def writel(p, rows):
    with p.open("w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False)+"\n")

def fingerprint(x):
    return hashlib.sha256(json.dumps(
        x, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")
    ).encode()).hexdigest()

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def key(qid, messages, raw):
    return qid, fingerprint(messages), fingerprint(raw)

def pct(a, b):
    return f"{100*a/b:.2f}%" if b else "NA"

def ratio(a, b):
    return a/b if b else None

pairs = {x["question_id"]: x for x in readl(P)}

assert len(pairs) == 721
assert sum(x["correct_4b"] for x in pairs.values()) == 546

print("=== 1. BASELINE CHECK ===")
print("QUESTIONS:", len(pairs))
print("BASELINE_4B_CORRECT:", 546)

rows = []
chunk_rows = []
zero_rows = []
issues = []
source_hashes = {str(P): sha(P)}

q_input = defaultdict(set)
q_selected = defaultdict(set)

role_counts = Counter()
trace_total = 0
trace_without_extractor = []

print("\n=== 2. CALL-TRACE ALIGNMENT ===")

for shard in ("gpu0", "gpu1"):
    traces = defaultdict(list)

    tp = G/shard/"traces.jsonl"
    cp = G/shard/"model_calls.jsonl"

    source_hashes[str(tp)] = sha(tp)
    source_hashes[str(cp)] = sha(cp)

    for t in readl(tp):
        trace_total += 1

        messages = t.get("extractor_messages")
        raw = t.get("extractor_raw")

        if not messages or not isinstance(raw, dict):
            trace_without_extractor.append({
                "shard": shard,
                "question_id": t["question_id"],
                "turn": t.get("turn"),
                "setr_selected_ids": t.get("setr_selected_ids"),
                "stop_reason": t.get("stop_reason")
            })
            continue

        k = key(t["question_id"], messages, raw)

        traces[k].append({
            "turn": t["turn"],
            "setr": t.get("setr_selected_ids"),
            "working": (t.get(
                "working_set_after"
            ) or {}).get("candidate_ids"),
            "sentence_map": t.get("sentence_map"),
            "evidence": t.get("extracted_evidence"),
            "judge_view": t.get("judge_evidence_view")
        })

    for x in readl(cp):
        role_counts[x.get("role")] += 1

        if x.get("role") != "extractor":
            continue

        qid = x["question_id"]

        ident = {
            "question_id": qid,
            "shard": shard,
            "call": x.get("call")
        }

        try:
            payloads = []

            for m in x["messages"]:
                if m["role"] != "user":
                    continue
                try:
                    data = json.loads(m["content"])
                except (TypeError, ValueError):
                    continue

                if isinstance(data, dict) and "SENTENCES" in data:
                    payloads.append(data)

            assert len(payloads) == 1

            data = payloads[0]
            sentences = data["SENTENCES"]

            smap = {}
            chunks = defaultdict(list)

            for s in sentences:
                sid = s["id"]
                assert type(sid) is int
                assert sid not in smap
                smap[sid] = s
                chunks[s["candidate_id"]].append(s)

            ids = json.loads(
                x["raw"]["text"]
            )["evidence_global_ids"]

            assert isinstance(ids, list)

        except Exception as e:
            issues.append({
                **ident,
                "type": "unusable_call",
                "error": repr(e)
            })
            continue

        valid = [
            i for i in ids
            if type(i) is int and i in smap
        ]

        valid_ids = set(valid)

        input_ids = set(chunks)

        selected = {
            smap[i]["candidate_id"] for i in valid_ids
        }

        omitted = input_ids-selected

        q_input[qid].update(input_ids)
        q_selected[qid].update(selected)

        k = key(qid, x["messages"], x["raw"])
        matches = traces.get(k, [])

        t = matches[0] if len(matches) == 1 else None

        row = {
            **ident,
            "turn": t["turn"] if t else None,
            "trace_match": (
                "unique" if t else
                "ambiguous" if matches else "missing"
            ),
            "input_chunks": len(input_ids),
            "selected_chunks": len(selected),
            "zero_chunks": len(omitted),
            "input_sentences": len(smap),
            "selected_sentences": len(valid_ids),
            "empty_output": not ids,
            "invalid_ids": len(ids)-len(valid),
            "duplicate_ids": len(valid)-len(valid_ids),
            "committed_chunks": None,
            "judge_visible_chunks": None,
            "setr_selected": None,
            "setr_missing": None,
            "working_missing": None
        }

        committed = None
        judge_visible = None

        trace_missing_fields = []

        if t:
            trace_missing_fields = [
                f for f in (
                    "sentence_map",
                    "evidence",
                    "judge_view",
                    "setr",
                    "working"
                )
                if not isinstance(t.get(f), list)
            ]

            if trace_missing_fields:
                issues.append({
                    **ident,
                    "turn": t["turn"],
                    "type": "trace_null_or_invalid_fields",
                    "fields": trace_missing_fields
                })

        row["trace_missing_fields"] = trace_missing_fields

        if t and not trace_missing_fields:
            call_map = {
                i: (s["candidate_id"], s["text"])
                for i, s in smap.items()
            }

            trace_map = {
                s["local_id"]: (s["candidate_id"], s["text"])
                for s in t["sentence_map"]
            }

            if call_map != trace_map:
                issues.append({
                    **ident,
                    "turn": t["turn"],
                    "type": "sentence_map_mismatch"
                })
            else:
                committed = {
                    e["candidate_id"]
                    for e in t["evidence"]
                }

                judge_visible = {
                    e["candidate_id"]
                    for e in t["judge_view"]
                }

                setr = set(t["setr"])
                working = set(t["working"])

                row.update({
                    "committed_chunks": len(
                        committed & input_ids
                    ),
                    "judge_visible_chunks": len(
                        judge_visible & input_ids
                    ),
                    "setr_selected": len(setr),
                    "setr_missing": len(setr-input_ids),
                    "working_missing": len(working-input_ids)
                })

                if committed != selected:
                    issues.append({
                        **ident,
                        "turn": t["turn"],
                        "type": "commit_selection_mismatch",
                        "selected_not_committed":
                            sorted(selected-committed),
                        "committed_not_selected":
                            sorted(committed-selected)
                    })

        rows.append(row)

        for cid, ss in chunks.items():
            picked = [
                s for s in ss if s["id"] in valid_ids
            ]

            c = {
                **ident,
                "turn": row["turn"],
                "candidate_id": cid,
                "input_sentences": len(ss),
                "selected_sentences": len(picked),
                "selected": bool(picked),
                "committed": (
                    cid in committed
                    if committed is not None else None
                ),
                "judge_visible": (
                    cid in judge_visible
                    if judge_visible is not None else None
                )
            }

            chunk_rows.append(c)

            if not picked:
                zero_rows.append({
                    **c,
                    "question": data["ORIGINAL QUESTION"],
                    "sentences": ss,
                    "source_metadata":
                        data.get("SOURCE_METADATA"),
                    "correct_4b": pairs[qid]["correct_4b"],
                    "correct_27b": (
                        pairs[qid]["correct_new"]
                        if pairs[qid]["source"] == "27b_replay"
                        else None
                    )
                })

    print("FINISHED:", shard, flush=True)

def summarize(rs):
    inp = sum(x["input_chunks"] for x in rs)
    sel = sum(x["selected_chunks"] for x in rs)

    sn = sum(x["input_sentences"] for x in rs)
    ss = sum(x["selected_sentences"] for x in rs)

    aligned = [
        x for x in rs
        if x["committed_chunks"] is not None
    ]

    aligned_input = sum(x["input_chunks"] for x in aligned)

    committed = sum(x["committed_chunks"] for x in aligned)
    visible = sum(x["judge_visible_chunks"] for x in aligned)

    return {
        "calls": len(rs),
        "questions": len({x["question_id"] for x in rs}),
        "input_chunks": inp,
        "selected_chunks": sel,
        "zero_chunks": inp-sel,
        "chunk_coverage": pct(sel, inp),
        "zero_chunk_rate": pct(inp-sel, inp),
        "fully_covered_calls": sum(
            x["input_chunks"] > 0 and x["zero_chunks"] == 0
            for x in rs
        ),
        "empty_input_calls": sum(
            x["input_chunks"] == 0 for x in rs
        ),
        "empty_output_calls": sum(
            x["empty_output"] for x in rs
        ),
        "zero_selection_calls": sum(
            x["selected_chunks"] == 0 for x in rs
        ),
        "input_sentences": sn,
        "selected_sentences": ss,
        "sentence_selection_rate": pct(ss, sn),
        "invalid_sentence_ids": sum(
            x["invalid_ids"] for x in rs
        ),
        "duplicate_sentence_ids": sum(
            x["duplicate_ids"] for x in rs
        ),
        "verified_trace_calls": len(aligned),
        "verified_trace_input_chunks": aligned_input,
        "committed_chunks": committed,
        "committed_coverage": pct(
            committed, aligned_input
        ),
        "judge_visible_current_chunks": visible,
        "judge_visible_current_coverage": pct(
            visible, aligned_input
        ),
        "setr_selected_chunks": sum(
            x["setr_selected"] for x in aligned
        ),
        "setr_missing_from_input": sum(
            x["setr_missing"] for x in aligned
        ),
        "working_set_missing_from_input": sum(
            x["working_missing"] for x in aligned
        )
    }

print("\n=== 3. OVERALL EXTRACTOR COVERAGE ===")

overall = summarize(rows)
print(json.dumps(overall, indent=2))

print("\n=== 4. COVERAGE BY TURN ===")

by_turn = {}

for turn in (1, 2, 3, 4, None):
    s = summarize([x for x in rows if x["turn"] == turn])
    by_turn[str(turn)] = s

    print(
        f"TURN={turn} "
        f"calls={s['calls']} "
        f"input={s['input_chunks']} "
        f"selected={s['selected_chunks']} "
        f"zero={s['zero_chunks']} "
        f"coverage={s['chunk_coverage']}"
    )

print("\n=== 5. QUESTION-LEVEL COVERAGE ===")

questions = []

for qid in sorted(q_input):
    inp = q_input[qid]
    sel = q_selected[qid]

    questions.append({
        "question_id": qid,
        "unique_input_chunks": len(inp),
        "unique_selected_chunks": len(sel),
        "never_selected_chunks": len(inp-sel),
        "coverage": ratio(len(sel), len(inp)),
        "never_selected_ids": sorted(inp-sel)
    })

print("QUESTIONS:", len(questions))
print("QUESTIONS_WITH_NEVER_SELECTED_CHUNKS:", sum(
    x["never_selected_chunks"] > 0 for x in questions
))
print("QUESTIONS_WITH_FULL_COVERAGE:", sum(
    x["coverage"] == 1 for x in questions
))

print("\n=== 6. COVERAGE VS ANSWER CORRECTNESS ===")

groups = defaultdict(list)

for row in rows:
    p = pairs[row["question_id"]]
    c4 = p["correct_4b"]

    groups["4B_correct" if c4 else "4B_wrong"].append(row)

    if p["source"] == "27b_replay":
        name = {
            (True, True): "both_correct",
            (False, True): "27B_recovered",
            (True, False): "27B_regressed",
            (False, False): "both_wrong"
        }[(c4, p["correct_new"])]

        groups[name].append(row)

by_outcome = {}

for name, rs in groups.items():
    s = summarize(rs)
    by_outcome[name] = s

    print(
        f"{name}: "
        f"questions={s['questions']} "
        f"input={s['input_chunks']} "
        f"zero={s['zero_chunks']} "
        f"coverage={s['chunk_coverage']}"
    )

print("\n=== 7. AUDIT COMPLETENESS ===")

issue_counts = dict(Counter(x["type"] for x in issues))

trace_match = dict(Counter(
    x["trace_match"] for x in rows
))

accounted = len(rows)+issue_counts.get("unusable_call", 0)

assert role_counts["extractor"] == 1649
assert accounted == 1649
assert len(zero_rows) == overall["zero_chunks"]
assert len(chunk_rows) == overall["input_chunks"]

print("ROLE_COUNTS:", dict(role_counts))
print("ACCOUNTED_EXTRACTOR_CALLS:", accounted)
print("USABLE_CALLS:", len(rows))
print("TRACE_MATCH:", trace_match)
print("ISSUES:", issue_counts)
print("TOTAL_TRACE_STATES:", trace_total)
print("TRACE_WITHOUT_EXTRACTOR:", len(trace_without_extractor))

O.mkdir(parents=True, exist_ok=False)

summary = {
    "source_run": str(G),
    "source_sha256": source_hashes,
    "overall": overall,
    "by_turn": by_turn,
    "by_outcome": by_outcome,
    "role_counts": dict(role_counts),
    "trace_match": trace_match,
    "issues": issue_counts,
    "accounted_calls": accounted,
    "gpu_calls": 0,
    "retrieval_calls": 0
}

(O/"summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

for name, records in (
    ("call_coverage.jsonl", rows),
    ("chunk_coverage.jsonl", chunk_rows),
    ("question_coverage.jsonl", questions),
    ("zero_extraction_chunks.jsonl", zero_rows),
    ("issues.jsonl", issues),
    ("trace_without_extractor.jsonl", trace_without_extractor)
):
    writel(O/name, records)

print("\nOUTPUT:", O)
print("COVERAGE_COMPUTED=YES")
print("GPU_CALLS=0")
print("RETRIEVAL_CALLS=0")
