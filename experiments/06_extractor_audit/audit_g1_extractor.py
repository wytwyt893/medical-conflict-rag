#!/usr/bin/env python3
"""CPU-only inventory of frozen G1 Extractor calls."""

import json
import re
from pathlib import Path
from collections import Counter
from statistics import mean, median

R = Path.cwd()

G = R / (
    "artifacts/runs/03_benchmark/tempomed/"
    "frozen_shuffle_A_20261108_01"
)

O = R / "artifacts/ablation_audits/extractor_g1_v1"
O.mkdir(parents=True, exist_ok=True)

def readl(p):
    with p.open(encoding="utf-8") as f:
        for s in f:
            if s.strip():
                yield json.loads(s)

def describe(xs):
    if not xs:
        return None
    xs = sorted(xs)
    return {
        "min": xs[0],
        "median": median(xs),
        "mean": round(mean(xs), 2),
        "p95": xs[int((len(xs)-1)*0.95)],
        "max": xs[-1]
    }

def shape(x, depth=0):
    if depth >= 5:
        return type(x).__name__
    if isinstance(x, dict):
        return {
            k: shape(v, depth+1)
            for k, v in x.items()
        }
    if isinstance(x, list):
        return {
            "count": len(x),
            "first": shape(x[0], depth+1) if x else None
        }
    if isinstance(x, str):
        return f"str({len(x)} chars)"
    return x

def preview(s, n=6000):
    if len(s) <= n:
        return s
    return (
        s[:n//2]
        + "\n... OMITTED FOR DISPLAY ...\n"
        + s[-n//2:]
    )

def largest_json(text):
    # Structural inspection only, not coverage scoring.
    decoder = json.JSONDecoder()
    best = None
    size = 0

    for m in re.finditer(r"[\{\[]", text):
        try:
            obj, consumed = decoder.raw_decode(
                text[m.start():]
            )
        except ValueError:
            continue
        if consumed > size:
            size = consumed
            best = obj

    return best

roles = Counter()
finish = Counter()
raw_status = Counter()
budget_status = Counter()

input_lengths = []
output_lengths = []
times = []
qids = set()

records = []
exceptions = []

sample = None
sample_source = None

print("=== 1. FULL G1 EXTRACTOR INVENTORY ===")

for shard in ("gpu0", "gpu1"):
    path = G/shard/"model_calls.jsonl"
    shard_roles = Counter()

    for x in readl(path):
        role = x.get("role", "unknown")
        roles[role] += 1
        shard_roles[role] += 1

        if role != "extractor":
            continue

        qid = x.get("question_id")
        qids.add(qid)

        raw = x.get("raw")
        cfg = x.get("config") or {}

        row = {
            "question_id": qid,
            "shard": shard,
            "call": x.get("call"),
            "turn": x.get("turn"),
            "input_tokens": x.get("input_tokens"),
            "output_tokens": x.get("output_tokens"),
            "input_limit": cfg.get("input_limit"),
            "max_new_tokens": cfg.get("max_new_tokens")
        }

        if isinstance(row["input_tokens"], int):
            input_lengths.append(row["input_tokens"])

        if isinstance(row["output_tokens"], int):
            output_lengths.append(row["output_tokens"])

        if isinstance(x.get("elapsed_seconds"), (int, float)):
            times.append(x["elapsed_seconds"])

        if (
            isinstance(row["input_tokens"], int)
            and isinstance(row["input_limit"], int)
        ):
            budget_status[
                "above_limit"
                if row["input_tokens"] > row["input_limit"]
                else "within_limit"
            ] += 1
        else:
            budget_status["unknown"] += 1

        if not isinstance(raw, dict):
            status = "missing_raw"
        elif not isinstance(raw.get("text"), str):
            status = "missing_raw_text"
        else:
            text = raw["text"]
            finish[str(raw.get("finish_reason"))] += 1

            if not text.strip():
                status = "empty_text"
            else:
                try:
                    parsed = json.loads(text)
                    status = "json_" + type(parsed).__name__

                    if sample is None:
                        sample = x
                        sample_source = path

                except ValueError:
                    status = "not_plain_json"

        raw_status[status] += 1
        row["raw_status"] = status

        if isinstance(raw, dict):
            row["finish_reason"] = raw.get("finish_reason")

        if (
            not status.startswith("json_")
            or row.get("finish_reason") != "stop"
        ):
            exceptions.append(row)

        records.append(row)

    print(shard, dict(shard_roles))

print("TOTAL_ROLES:", dict(roles))
print("EXTRACTOR_CALLS:", len(records))
print("UNIQUE_QUESTIONS:", len(qids))

print("\n=== 2. OUTPUT AND TOKEN STATISTICS ===")

print("RAW_STATUS:", dict(raw_status))
print("FINISH_REASONS:", dict(finish))
print("INPUT_BUDGET_STATUS:", dict(budget_status))
print("INPUT_TOKENS:", describe(input_lengths))
print("OUTPUT_TOKENS:", describe(output_lengths))
print("ELAPSED_SECONDS:", describe(times))

print("\n=== 3. ACTUAL EXTRACTOR INTERFACE ===")

if sample is not None:
    print("SOURCE:", sample_source)
    print("QUESTION_ID:", sample["question_id"])
    print("CALL:", sample.get("call"))

    for m in sample.get("messages", []):
        content = m.get("content", "")

        print("\nMESSAGE_ROLE:", m.get("role"))

        if isinstance(content, str):
            print(preview(content))

            obj = largest_json(content)

            if obj is not None:
                print("EMBEDDED_JSON_SCHEMA:")
                print(json.dumps(
                    shape(obj),
                    ensure_ascii=False,
                    indent=2
                ))

    print("\nRAW_EXTRACTOR_OUTPUT:")
    print(preview(sample["raw"]["text"], 8000))

    print("\nRAW_OUTPUT_SCHEMA:")
    print(json.dumps(
        shape(json.loads(sample["raw"]["text"])),
        ensure_ascii=False,
        indent=2
    ))
else:
    print("No plain JSON sample found; inspect original parser.")

print("\n=== 4. TRACE SCHEMA ===")

for shard in ("gpu0", "gpu1"):
    p = G/shard/"traces.jsonl"

    first = next(readl(p), None)

    if first is not None:
        print("TRACE_FILE:", p)
        print(json.dumps(
            shape(first),
            ensure_ascii=False,
            indent=2
        ))
        break

print("\n=== 5. SAVE AUDIT ===")

summary = {
    "source_run": str(G),
    "role_counts": dict(roles),
    "extractor_calls": len(records),
    "unique_questions": len(qids),
    "raw_status": dict(raw_status),
    "finish_reasons": dict(finish),
    "input_budget_status": dict(budget_status),
    "input_tokens": describe(input_lengths),
    "output_tokens": describe(output_lengths),
    "elapsed_seconds": describe(times),
    "coverage_computed": False,
    "gpu_calls": 0,
    "retrieval_calls": 0
}

(O/"inventory.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

for name, rows in (
    ("call_inventory.jsonl", records),
    ("exception_calls.jsonl", exceptions)
):
    with (O/name).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")

print("OUTPUT:", O)
print("INVENTORY_STATUS=PASS")
print("GPU_CALLS=0")
print("RETRIEVAL_CALLS=0")
