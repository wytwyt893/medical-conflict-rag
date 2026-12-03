#!/usr/bin/env python3
"""Judge-S Oracle v3: frozen data, candidate review, no GPU/API."""
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
B = ROOT / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
OUT = ROOT / "artifacts/oracle_audits/bridge24_judge_s_oracle_v3"
TRACE = B / "live_full_24/traces.jsonl"
GOLD = B / "gold_offline_24.jsonl"
QUESTIONS = B / "queries_24.jsonl"
OLD = ROOT / "artifacts/oracle_audits/bridge24_judge_oracle_v1/koufax_t2_plan.json"

def readl(p):
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]

def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()

def sha_file(p):
    return sha_bytes(p.read_bytes())

def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def fingerprint(obj):
    return sha_bytes(canonical(obj).encode("utf-8"))

def save(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def savel(p, rows):
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def norm(s):
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    return re.sub(r"\s+", " ", s).strip()

def support_texts(value):
    found = []
    def visit(x):
        if isinstance(x, str):
            if len(norm(x)) >= 18:
                found.append(x)
        elif isinstance(x, list):
            for item in x:
                visit(item)
        elif isinstance(x, dict):
            keys = ("text", "sentence", "content", "supporting_text")
            fields = [k for k in keys if k in x]
            for k in fields:
                visit(x[k])
            if not fields:
                for item in x.values():
                    visit(item)
    visit(value)
    return list(dict.fromkeys(found))

traces = readl(TRACE)
golds = {x["question_id"]: x for x in readl(GOLD)}
questions = {x["question_id"]: x for x in readl(QUESTIONS)}

assert len(traces) == 67
assert len(golds) == len(questions) == 24
assert len({(t["question_id"], int(t["turn"])) for t in traces}) == 67
assert OLD.exists()

byqid = defaultdict(list)
for t in traces:
    byqid[t["question_id"]].append(t)

for qid, items in byqid.items():
    items.sort(key=lambda x: int(x["turn"]))
    assert [int(t["turn"]) for t in items] == list(range(1, len(items)+1))

old = json.loads(OLD.read_text(encoding="utf-8"))
assert old["source_trace_sha256"] == sha_file(TRACE)

KOUFAX = "5adf8c375542995534e8c7dd"
assert old["question_id"] == KOUFAX
assert int(old["injection_turn"]) == 2
assert old["replacement_judge"] == {
    "sufficient": True,
    "gap_items": []
}

OUT.mkdir(parents=True, exist_ok=True)

audit = []
review = []
stats = Counter()
verified = []

for qid, items in sorted(byqid.items()):
    supports = support_texts(golds[qid]["supporting_texts"])
    assert supports, qid
    previous_gap = None
    previous_sufficient = None

    for t in items:
        turn = int(t["turn"])
        raw = t["judge_raw"]
        evidence = t["judge_evidence_view"]

        try:
            judge = json.loads(raw["text"])
            assert type(judge["sufficient"]) is bool
            assert isinstance(judge["gap_items"], list)
            parse_ok = True
        except (ValueError, KeyError, TypeError, AssertionError):
            judge = None
            parse_ok = False

        visible = [
            i for i, s in enumerate(supports)
            if any(norm(s) in norm(e["text"]) for e in evidence)
        ]
        full = len(visible) == len(supports)

        flags = []
        if not parse_ok:
            flags.append("PARSE_FAILURE")
        elif judge["sufficient"] is False:
            if full:
                flags.append("FULL_GOLD_TEXT_VISIBLE_BUT_INSUFFICIENT")
            else:
                flags.append("PARTIAL_GOLD_COVERAGE")
            if previous_sufficient is False and previous_gap is not None:
                current_gap = [
                    (norm(g.get("target", "")), norm(g.get("slot", "")))
                    for g in judge["gap_items"] if isinstance(g, dict)
                ]
                if current_gap == previous_gap:
                    flags.append("REPEATED_GAP")

        row = {
            "question_id": qid,
            "turn": turn,
            "question": questions[qid]["question"],
            "original_judge": judge,
            "judge_raw": raw,
            "frozen_evidence_view": evidence,
            "evidence_sha256": fingerprint(evidence),
            "original_judge_sha256": fingerprint(raw),
            "visible_support_indices_exact": visible,
            "support_count": len(supports),
            "all_gold_text_visible_exact": full,
            "flags": flags
        }
        audit.append(row)
        stats["turns"] += 1
        for flag in flags:
            stats[flag] += 1

        if parse_ok:
            previous_sufficient = judge["sufficient"]
            previous_gap = [
                (norm(g.get("target", "")), norm(g.get("slot", "")))
                for g in judge["gap_items"] if isinstance(g, dict)
            ]
        else:
            previous_sufficient = None
            previous_gap = None

        # Prior verified case: two explicitly linked facts.
        if qid == KOUFAX and turn == 2:
            assert judge == old["original_judge"]
            assert evidence == old["original_evidence_view"]
            assert full

            texts = [e["text"] for e in evidence]
            assert any("Koufax" in s and "series MVP" in s for s in texts)
            assert any("Koufax" in s and "1972" in s
                       and "elected" in s for s in texts)

            replacement = old["replacement_judge"]
            replacement_raw = {
                **raw,
                "text": json.dumps(
                    replacement,
                    ensure_ascii=False,
                    separators=(",", ":")
                )
            }

            plan = {
                "question_id": qid,
                "injection_turn": turn,
                "oracle_type": "judge_sufficiency_only",
                "intervention": "false_to_true",
                "original_judge_raw": raw,
                "replacement_judge_raw": replacement_raw,
                "expected_evidence_sha256": fingerprint(evidence),
                "expected_original_judge_sha256": fingerprint(raw),
                "expected_evidence_count": len(evidence),
                "trace_sha256": sha_file(TRACE),
                "verified": True,
                "verification_basis": (
                    "Visible evidence links the 1965 World Series MVP "
                    "to Sandy Koufax and states his Hall of Fame "
                    "election year as 1972."
                ),
                "gold_answer_in_runtime_payload": False,
                "runtime_evidence_policy": "unchanged",
                "runtime_gap_policy": "empty_only_when_sufficient_true"
            }
            verified.append(plan)

        # Only false-insufficient cases for this experiment.
        if parse_ok and judge["sufficient"] is False and not (
            qid == KOUFAX and turn == 2
        ):
            review.append({
                **row,
                "gold_supporting_texts_for_offline_review": supports,
                "candidate_target_sufficient": True if full else None,
                "candidate_only": True,
                "semantic_entailment_verified": False,
                "oracle_ready": False,
                "review_question": (
                    "Can the visible evidence, without any outside "
                    "facts, establish the answer and its reasoning chain?"
                )
            })

assert len(verified) == 1
assert len(audit) == 67

# Runtime file intentionally contains no Gold Answer or Gold Fact text.
savel(OUT / "verified_injection_plans.jsonl", verified)
savel(OUT / "all_67_audit.jsonl", audit)
savel(OUT / "sufficiency_review_queue.jsonl", review)

# Earliest candidate per question, favoring full Gold text visibility.
selected = {}
for row in sorted(
    review,
    key=lambda x: (
        not x["all_gold_text_visible_exact"],
        x["turn"]
    )
):
    selected.setdefault(row["question_id"], row)
savel(OUT / "priority_review_per_question.jsonl", list(selected.values()))

# Final no-leakage and identity checks.
for plan in verified:
    assert plan["replacement_judge_raw"]["text"]
    obj = json.loads(plan["replacement_judge_raw"]["text"])
    assert obj == {"sufficient": True, "gap_items": []}
    assert plan["gold_answer_in_runtime_payload"] is False
    assert plan["expected_evidence_sha256"]
    assert plan["expected_original_judge_sha256"]

manifest = {
    "phase": "BRIDGE24_JUDGE_SUFFICIENCY_ONLY_ORACLE_V3",
    "source_trace_sha256": sha_file(TRACE),
    "source_gold_sha256": sha_file(GOLD),
    "questions": 24,
    "turns": 67,
    "intervention": "verified false -> true only",
    "gap_generation_oracle": False,
    "verified_plan_count": len(verified),
    "review_turn_count": len(review),
    "review_question_count": len(selected),
    "flag_counts": dict(stats),
    "runtime_plan_sha256": sha_file(
        OUT / "verified_injection_plans.jsonl"
    ),
    "status": "data_prepared_gpu_runner_not_yet_validated",
    "api_calls": 0,
    "gpu_calls": 0
}
save(OUT / "manifest.json", manifest)

print("=== JUDGE-S ORACLE V3 PREPARATION ===")
print("QUESTIONS:", 24)
print("AUDITED_TURNS:", len(audit))
print("VERIFIED_PLANS:", len(verified))
print("REVIEW_CANDIDATE_TURNS:", len(review))
print("REVIEW_CANDIDATE_QUESTIONS:", len(selected))
print("\n=== FLAGS ===")
for k, v in stats.most_common():
    print(k, v)
print("\n=== VERIFIED ===")
for p in verified:
    print(p["question_id"], "T"+str(p["injection_turn"]),
          p["intervention"])
print("\n=== PRIORITY REVIEW ===")
for row in selected.values():
    print(
        row["question_id"],
        "T"+str(row["turn"]),
        "FULL_GOLD_VISIBLE="+str(row["all_gold_text_visible_exact"]),
        "EVIDENCE="+str(len(row["frozen_evidence_view"]))
    )
print("\nOUTPUT_DIR:", OUT)
print("GPU_CALLS=0 API_CALLS=0")
