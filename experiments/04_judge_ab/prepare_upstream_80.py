#!/usr/bin/env python3
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
P = ROOT / "experiments/04_judge_ab/pilot_candidates_20261201_01"
OUT = P / "real_upstream80_inputs_v1"

SOURCES = {
    "HealthContradict":
        ROOT / "artifacts/data/derived/healthcontradict/preparation_v1/inputs/questions.jsonl",
    "TempoMed":
        P / "tempomed_options_shuffled_v1/questions.jsonl",
    "HotpotQA":
        ROOT / "artifacts/data/derived/hotpotqa/s2g_v1_20261123/queries/validation.jsonl",
    "2WikiMultiHopQA":
        ROOT / "artifacts/data/derived/2wikimultihopqa/s2g_v1_20261123/queries/validation.jsonl",
}

def load(path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{n}: {e}") from e
    return rows

def row_id(row):
    return str(row.get("question_id") or row.get("_id") or row.get("id") or "")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

candidates_path = P / "candidate_questions.jsonl"
candidates = load(candidates_path)

assert len(candidates) == 80
assert len({
    (x["benchmark"], x["question_id"])
    for x in candidates
}) == 80

source_maps = {}
for bench, path in SOURCES.items():
    assert path.is_file(), path

    wanted = {
        str(r["question_id"])
        for r in candidates
        if r["benchmark"] == bench
    }

    found = {}
    for row in load(path):
        qid = row_id(row)
        if qid in wanted:
            assert qid not in found, (bench, qid)
            found[qid] = row

    assert set(found) == wanted, (
        bench, "missing=", sorted(wanted-set(found))[:8]
    )
    source_maps[bench] = found

out_rows = []
for row in candidates:
    bench = row["benchmark"]
    qid = str(row["question_id"])
    question = source_maps[bench][qid].get("question")
    assert isinstance(question, str) and question.strip(), (bench, qid)

    out_rows.append({
        "question_id": qid,
        "benchmark": bench,
        "domain": row["domain"],
        "question": question,
        "max_turns": 4,
    })

assert len(out_rows) == 80

print("========== REAL UPSTREAM INPUTS ==========")
print("Questions:", len(out_rows))
print("Distribution:", dict(Counter(x["benchmark"] for x in out_rows)))

print("\n========== EXISTING INDEXES ==========")
idx = ROOT / "artifacts/indexes"
manifests = sorted(idx.rglob("manifest.json")) if idx.exists() else []
print("Index manifests:", len(manifests))
for path in manifests:
    print(path.parent.relative_to(ROOT))

print("\n========== EXISTING BENCHMARK RUNNERS ==========")
for path in sorted((ROOT / "experiments").rglob("run_smoke.py")):
    if "03_benchmark" in path.parts:
        print(path.relative_to(ROOT))
for path in sorted((ROOT / "experiments").rglob("run_multiturn.py")):
    print(path.relative_to(ROOT))

assert not OUT.exists(), f"Output already exists: {OUT}"
OUT.mkdir(parents=True)

with (OUT / "questions.jsonl").open("x", encoding="utf-8") as f:
    for row in out_rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

manifest = {
    "purpose": "real_upstream_80_force_four_turn_collection",
    "status": "input_prepared_not_executed",
    "questions": 80,
    "max_turns": 4,
    "oracle_evidence_used": False,
    "gold_in_model_inputs": False,
    "reference_gap_policy": "to_be_pinned_from_existing_pipeline",
    "source_sha256": {
        str(p): sha(p)
        for p in [candidates_path, *SOURCES.values()]
    },
}
(OUT / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n========== READY ==========")
print("Output:", OUT)
print("No model loaded; no GPU used")
