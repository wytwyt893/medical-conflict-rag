import json
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
BASE = ROOT / (
    "artifacts/runs/02_research/"
    "extractor_validation_20261125_01"
)
AUDIT = ROOT / (
    "artifacts/runs/02_research/"
    "18_extractor_failure_attribution/"
    "audit_20261120_01/"
    "extractor_failure_cases.jsonl"
)
EXT = BASE / "evaluation_abc_v1"

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f if line.strip()
        ]

def read_line(path, number):
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if i == int(number):
                return json.loads(line)
    raise ValueError(f"Missing {path}:{number}")

def preview(name, value):
    print(f"\n{name}: {type(value).__name__}")

    if isinstance(value, list):
        print("  count:", len(value))
        if value:
            item = value[0]
            if isinstance(item, dict):
                print("  first item keys:", list(item))
            print("  first item:", repr(item)[:650])

    elif isinstance(value, dict):
        print("  keys:", list(value)[:20])
        if value:
            k = next(iter(value))
            item = value[k]
            print("  first key:", repr(k))
            print("  first value:", repr(item)[:650])

    else:
        print("  value:", repr(value)[:300])

manifest = {
    x["sample_index"]: x
    for x in read_jsonl(
        BASE / "validation_manifest.jsonl"
    )
}
replay = {
    x["sample_index"]: x
    for x in read_jsonl(
        BASE / "preflight_v3/replay_manifest.jsonl"
    )
}

assert len(manifest) == len(replay) == 40

results = []
focus = (12, 31, 35)

for idx in sorted(manifest):
    m = manifest[idx]

    audit = read_line(AUDIT, m["audit_line"])
    round_idx = int(m["round_index_zero_based"])
    rounds = audit["rounds"]
    rd = rounds[round_idx]

    # 按原版 accumulate 的顺序：
    # 历史轮次优先，重复 evidence_id 不再插入。
    seen = set()
    expected_ids = []

    for previous_round in rounds[:round_idx + 1]:
        for ev in previous_round.get(
            "extracted_evidence", []
        ) or []:
            eid = ev["evidence_id"]
            if eid not in seen:
                seen.add(eid)
                expected_ids.append(eid)

    ref = replay[idx]["judge_call_ref"]
    path = Path(ref["path"])
    if not path.is_absolute():
        path = ROOT / path

    judge_call = read_line(path, ref["line"])
    assert judge_call["role"] == "judge"
    assert judge_call["question_id"] == m["question_id"]

    judge = json.loads(
        judge_call["messages"][-1]["content"]
    )
    actual_ids = [
        ev["evidence_id"]
        for ev in judge["CONTEXT"]
    ]

    exact_order = expected_ids == actual_ids
    same_set = set(expected_ids) == set(actual_ids)

    metadata = judge["SOURCE_METADATA"]
    judge_docs = {
        ev["document_id"] for ev in judge["CONTEXT"]
    }
    judge_candidates = {
        (ev["candidate_id"], ev["document_id"])
        for ev in judge["CONTEXT"]
    }

    meta_docs = {
        x["document_id"]
        for x in metadata["documents"]
    }
    meta_candidates = {
        (x["candidate_id"], x["document_id"])
        for x in metadata["candidate_sources"]
    }

    metadata_exact = (
        judge_docs == meta_docs
        and judge_candidates == meta_candidates
    )

    results.append({
        "sample_index": idx,
        "round_index": round_idx,
        "expected_count": len(expected_ids),
        "actual_count": len(actual_ids),
        "exact_order": exact_order,
        "same_set": same_set,
        "metadata_exact": metadata_exact,
    })

    if idx in focus:
        print(f"\n{'=' * 55}")
        print(f"Sample {idx:02d}")
        print("round:", round_idx)
        print("Judge evidence count:", len(actual_ids))
        print("ordered Evidence ID match:", exact_order)
        print("metadata match:", metadata_exact)

        for name in (
            "sentence_registry",
            "sentence_map",
            "selected_chunks",
            "extracted_evidence",
            "judge_evidence_view",
        ):
            preview(name, rd.get(name))

        prepared = read_json(
            EXT / "prepared" / f"sample_{idx:02d}.json"
        )

        print("\nprepared keys:", list(prepared))
        print("document groups:", len(prepared["parts"]))

        part = prepared["parts"][0]
        print("first group keys:", list(part))

        extractor_payload = json.loads(
            part["B"]["messages"][-1]["content"]
        )
        preview(
            "extractor SENTENCES",
            extractor_payload.get("SENTENCES")
        )
        preview(
            "extractor SOURCE_METADATA",
            extractor_payload.get("SOURCE_METADATA")
        )

print("\n========== 40 题汇总 ==========")
print("总题数:", len(results))
print(
    "Evidence ID 集合一致:",
    sum(x["same_set"] for x in results),
    "/40"
)
print(
    "Evidence ID 顺序完全一致:",
    sum(x["exact_order"] for x in results),
    "/40"
)
print(
    "SOURCE_METADATA 与当前可见证据匹配:",
    sum(x["metadata_exact"] for x in results),
    "/40"
)

for x in results:
    if not (
        x["exact_order"] and x["metadata_exact"]
    ):
        print("[CHECK]", x)

print("\n完成：未调用模型，未修改 Pipeline")
