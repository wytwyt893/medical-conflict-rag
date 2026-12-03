import json
import random
import copy
import hashlib
from pathlib import Path
from collections import Counter

G = Path(
    "artifacts/runs/03_benchmark/tempomed/"
    "frozen_shuffle_A_20261108_01"
)

O = Path(
    "artifacts/ablation_audits/"
    "extractor_e1_smoke_20261202_01"
)

SEED = 20261202
N = 12

assert not O.exists(), f"Output already exists: {O}"

def readl(p):
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def digest(x):
    return hashlib.sha256(
        json.dumps(
            x, ensure_ascii=False, sort_keys=True
        ).encode()
    ).hexdigest()

def get_payload(messages):
    for m in messages:
        if m["role"] != "user":
            continue

        try:
            d = json.loads(m["content"])
        except (ValueError, TypeError):
            continue

        if isinstance(d, dict) and "SENTENCES" in d:
            return d

    raise ValueError("Missing SENTENCES")

def make_e1(messages):
    result = copy.deepcopy(messages)

    old1 = (
        "Select sentences that explicitly help "
        "answer the original question."
    )

    new1 = (
        "The supplied chunks have already been selected "
        "by an upstream selection module. "
        "Your responsibility is information extraction, "
        "not chunk filtering. "
        "For every supplied candidate_id, select at least "
        "one original sentence representing the core "
        "information of that chunk. "
        "Use the original question to guide extraction "
        "without discarding any entire chunk."
    )

    old2 = "If none is useful,\nreturn an empty array."

    new2 = (
        "Every supplied candidate_id must be represented "
        "by at least one selected sentence. "
        "Preserve important conditions, limitations, "
        "and context. "
        "Do not return an empty array when sentences "
        "are available."
    )

    matched = 0

    for m in result:
        if m["role"] != "system":
            continue

        text = m["content"]

        if old1 in text and old2 in text:
            m["content"] = (
                text.replace(old1, new1)
                    .replace(old2, new2)
            )
            matched += 1

    assert matched == 1, (
        "Original system prompt mismatch", messages[0]
    )

    # User input must be completely unchanged.
    assert [
        m for m in messages if m["role"] != "system"
    ] == [
        m for m in result if m["role"] != "system"
    ]

    return result

records = []

for shard in ("gpu0", "gpu1"):
    path = G / shard / "model_calls.jsonl"

    for line_no, x in enumerate(readl(path), 1):
        if x.get("role") != "extractor":
            continue

        messages = x["messages"]
        payload = get_payload(messages)
        sentences = payload["SENTENCES"]

        smap = {
            s["id"]: s["candidate_id"]
            for s in sentences
        }

        chunks = set(smap.values())

        old_ids = json.loads(
            x["raw"]["text"]
        )["evidence_global_ids"]

        old_selected = {
            smap[i] for i in old_ids
            if type(i) is int and i in smap
        }

        records.append({
            "key": f"{shard}:{line_no}",
            "question_id": x["question_id"],
            "shard": shard,
            "messages": messages,
            "e0_ids": old_ids,
            "input_chunks": len(chunks),
            "e0_selected_chunks": len(old_selected),
            "input_sentences": len(sentences),
            "input_chars": sum(
                len(m["content"]) for m in messages
            )
        })

assert len(records) == 1649
assert sum(x["input_chunks"] for x in records) == 6632
assert sum(x["e0_selected_chunks"] for x in records) == 3288

print("=== BASELINE VERIFIED ===")
print("CALLS:", len(records))
print("CHUNKS:", 6632)
print("E0_SELECTED:", 3288)
print("E0_COVERAGE:", "49.58%")

rng = random.Random(SEED)

chosen = {}

def add(rows, n, group):
    count = 0

    for x in rows:
        if x["key"] in chosen:
            continue

        chosen[x["key"]] = (x, group)
        count += 1

        if count >= n:
            break

# Include empty extraction cases.
add([
    x for x in records
    if x["e0_selected_chunks"] == 0
], 2, "empty_e0")

# Include calls with the most chunks.
add(sorted(
    records,
    key=lambda x: x["input_chunks"],
    reverse=True
), 2, "many_chunks")

# Include long inputs.
add(sorted(
    records,
    key=lambda x: x["input_chars"],
    reverse=True
), 2, "long_input_chars")

partial = [
    x for x in records
    if 0 < x["e0_selected_chunks"] < x["input_chunks"]
]

full = [
    x for x in records
    if x["e0_selected_chunks"] == x["input_chunks"]
]

rng.shuffle(partial)
rng.shuffle(full)

add(partial, 3, "partial_e0")
add(full, 3, "full_e0")

assert len(chosen) == N

cases = []

for x, group in chosen.values():
    old = x["messages"]
    new = make_e1(old)

    cases.append({
        **x,
        "smoke_group": group,
        "e1_messages": new,
        "e0_messages_sha256": digest(old),
        "e1_messages_sha256": digest(new)
    })

O.mkdir(parents=True, exist_ok=False)

with (O/"smoke_inputs.jsonl").open(
    "w", encoding="utf-8"
) as f:
    for x in cases:
        f.write(json.dumps(
            x, ensure_ascii=False
        )+"\n")

manifest = {
    "seed": SEED,
    "smoke_calls": len(cases),
    "source_calls": len(records),
    "groups": dict(Counter(
        x["smoke_group"] for x in cases
    )),
    "smoke_input_chunks": sum(
        x["input_chunks"] for x in cases
    ),
    "smoke_e0_selected_chunks": sum(
        x["e0_selected_chunks"] for x in cases
    ),
    "changed": "extractor_system_prompt_only",
    "gpu_calls": 0
}

(O/"manifest.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)

print("\n=== SMOKE CASES ===")

for i, x in enumerate(cases, 1):
    print(
        f"{i:02d}",
        x["smoke_group"],
        f"E0={x['e0_selected_chunks']}/"
        f"{x['input_chunks']}",
        f"sentences={x['input_sentences']}"
    )

print("\n=== E0 PROMPT ===")
print(cases[0]["messages"][0]["content"])

print("\n=== E1 PROMPT ===")
print(cases[0]["e1_messages"][0]["content"])

print("\n=== MANIFEST ===")
print(json.dumps(manifest, indent=2))

print("OUTPUT:", O)
print("SMOKE_PREPARE=PASS")
