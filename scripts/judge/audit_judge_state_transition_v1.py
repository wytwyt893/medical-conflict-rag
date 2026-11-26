import json
from collections import Counter
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
BASE = ROOT / (
    "artifacts/runs/02_research/"
    "extractor_validation_20261125_01"
)
EXT = BASE / "evaluation_abc_v1"
AUDIT = ROOT / (
    "artifacts/runs/02_research/"
    "18_extractor_failure_attribution/"
    "audit_20261120_01/"
    "extractor_failure_cases.jsonl"
)
OUT = BASE / "judge_state_transition_audit_v1"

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
    raise ValueError(f"Missing: {path}:{number}")

def signature(ev):
    if not isinstance(ev, dict):
        return None

    cid = ev.get("candidate_id")
    txt = ev.get("text")

    if not isinstance(cid, str):
        return None
    if not isinstance(txt, str):
        return None

    return (cid, " ".join(txt.split()))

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
summary = read_json(EXT / "summary_latest.json")
cases = {
    x["sample_index"]: x
    for x in summary["cases"]
}

assert (
    len(manifest) == len(replay)
    == len(cases) == 40
)

results = []
stats = Counter()

for idx in sorted(cases):
    case = cases[idx]
    prepared = read_json(
        EXT / "prepared" / f"sample_{idx:02d}.json"
    )

    # 历史 Judge 输入
    ref = replay[idx]["judge_call_ref"]
    path = Path(ref["path"])
    if not path.is_absolute():
        path = ROOT / path

    call = read_line(path, ref["line"])
    assert call["role"] == "judge"
    assert call["question_id"] == prepared["question_id"]

    payload = json.loads(
        call["messages"][-1]["content"]
    )
    context = payload["CONTEXT"]
    judge_keys = {
        k for ev in context
        if (k := signature(ev)) is not None
    }

    assert len(judge_keys) <= len(context)

    # 当前轮 Extractor A 的句子
    registry = {}
    for part in prepared["parts"]:
        data = json.loads(
            part["B"]["messages"][-1]["content"]
        )
        for sent in data["SENTENCES"]:
            sid = sent["id"]
            assert sid not in registry
            registry[sid] = sent

    a_ids = set(case["historical_A_ids"])
    assert a_ids <= registry.keys()

    current_keys = {
        signature(registry[sid])
        for sid in a_ids
    }
    assert None not in current_keys

    # 历史轮次中实际提取过的证据
    selection = manifest[idx]
    audit = read_line(
        AUDIT, selection["audit_line"]
    )

    round_idx = selection["round_index_zero_based"]
    assert 0 <= round_idx < len(audit["rounds"])

    previous = []
    for rd in audit["rounds"][:round_idx]:
        previous.extend(
            rd.get("extracted_evidence", [])
        )

    previous_keys = {
        k for ev in previous
        if (k := signature(ev)) is not None
    }
    previous_unmapped = sum(
        signature(ev) is None
        for ev in previous
    )

    # 当前证据是否全部传递到 Judge
    current_missing = current_keys - judge_keys

    # Judge 中除本轮 A 以外的证据
    extra_keys = judge_keys - current_keys

    # 额外证据能否在前轮找到
    extra_from_previous = (
        extra_keys & previous_keys
    )
    extra_unexplained = (
        extra_keys - previous_keys
    )

    # 历史提取证据保留情况
    previous_retained = (
        previous_keys & judge_keys
    )
    previous_missing = (
        previous_keys - judge_keys
    )

    # 判断是否与前轮并集完全相同
    expected_union = (
        previous_keys | current_keys
    )
    exact_union = (
        judge_keys == expected_union
    )

    result = {
        "sample_index": idx,
        "dataset": prepared["dataset"],
        "round_index_zero_based": round_idx,
        "current_A": len(current_keys),
        "judge_context": len(context),
        "judge_unique": len(judge_keys),
        "judge_duplicate_items": (
            len(context) - len(judge_keys)
        ),
        "previous_extracted_unique": (
            len(previous_keys)
        ),
        "previous_unmapped_records": (
            previous_unmapped
        ),
        "previous_retained": (
            len(previous_retained)
        ),
        "previous_missing": (
            len(previous_missing)
        ),
        "current_missing": (
            len(current_missing)
        ),
        "extra_context": len(extra_keys),
        "extra_from_previous": (
            len(extra_from_previous)
        ),
        "extra_unexplained": (
            len(extra_unexplained)
        ),
        "exact_union_compatible": exact_union,
    }
    results.append(result)

    stats["total_cases"] += 1

    if previous_keys:
        stats["cases_with_previous_extraction"] += 1

    if exact_union:
        stats["exact_union_compatible"] += 1

    if previous_missing:
        stats["cases_with_previous_missing"] += 1

    if extra_unexplained:
        stats["cases_with_unexplained_extra"] += 1

    if current_missing:
        stats["cases_with_current_missing"] += 1

    if previous_unmapped:
        stats["cases_with_unmapped_previous"] += 1

    if len(context) != len(judge_keys):
        stats["cases_with_context_duplicates"] += 1

    stats["total_previous_extracted_unique"] += (
        len(previous_keys)
    )
    stats["total_previous_retained"] += (
        len(previous_retained)
    )
    stats["total_previous_missing"] += (
        len(previous_missing)
    )
    stats["total_extra_from_previous"] += (
        len(extra_from_previous)
    )

OUT.mkdir(parents=True, exist_ok=True)
outfile = OUT / "report.json"

content = json.dumps(
    {
        "summary": dict(stats),
        "cases": results,
        "matching_policy": (
            "candidate_id + whitespace-normalized text"
        ),
        "interpretation_limit": (
            "Historical audit extracted_evidence may not "
            "represent the full prior evidence state. "
            "Set equality does not prove implementation."
        ),
    },
    ensure_ascii=False,
    indent=2
) + "\n"

if outfile.exists():
    assert outfile.read_text(encoding="utf-8") == content
else:
    outfile.write_text(content, encoding="utf-8")

print("\n===== Judge 跨轮状态审计 =====")
for key, value in stats.items():
    print(f"{key}: {value}")

print("\n===== 四个重点样本 =====")
for r in results:
    if r["sample_index"] in (12, 14, 24, 31):
        print(
            f"Sample {r['sample_index']:02d} | "
            f"历史提取={r['previous_extracted_unique']} "
            f"历史保留={r['previous_retained']} "
            f"历史未保留={r['previous_missing']} "
            f"本轮A={r['current_A']} "
            f"Judge={r['judge_context']} "
            f"并集一致={r['exact_union_compatible']}"
        )

print("\n===== 不符合简单并集的案例 =====")
for r in results:
    if not r["exact_union_compatible"]:
        print(
            f"Sample {r['sample_index']:02d} | "
            f"轮次索引={r['round_index_zero_based']} "
            f"前轮未保留={r['previous_missing']} "
            f"无法解释的额外证据={r['extra_unexplained']} "
            f"前轮记录缺字段={r['previous_unmapped_records']}"
        )

print("\n报告:", outfile)
print("只读审计；未调用模型，未修改 Pipeline")
