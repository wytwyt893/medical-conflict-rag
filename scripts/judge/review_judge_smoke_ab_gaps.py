import json
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
BASE = ROOT / (
    "artifacts/runs/02_research/"
    "extractor_validation_20261125_01"
)
SMOKE = BASE / "judge_smoke_ab_base_v2"
INPUT = BASE / "judge_replay_inputs_ab_v2"

samples = (1, 6, 12, 24, 35)
lines = ["# Judge A/B Smoke：Gap 对照审核", ""]

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def format_gaps(gaps):
    if not gaps:
        return ["- （无）"]

    result = []
    for n, gap in enumerate(gaps, 1):
        result.extend([
            f"**Gap {n}**",
            f"- category: {gap.get('category')}",
            f"- target: {gap.get('target')}",
            f"- slot: {gap.get('slot')}",
            f"- description: {gap.get('description')}",
            "",
        ])
    return result

for idx in samples:
    a = load(
        SMOKE / "results" / "A" /
        f"sample_{idx:02d}.json"
    )
    b = load(
        SMOKE / "results" / "B" /
        f"sample_{idx:02d}.json"
    )

    request = load(
        INPUT / "A" / f"sample_{idx:02d}.json"
    )
    question = json.loads(
        request["messages"][-1]["content"]
    )["ORIGINAL QUESTION"]

    av = a["verdict"]
    bv = b["verdict"]
    hist = a["historical_A"]

    lines.extend([
        f"## Sample {idx:02d}",
        "",
        "### 原始问题",
        question,
        "",
        "### 判断汇总",
        f"- 历史 A sufficient: {hist['sufficient']}",
        f"- 回放 A sufficient: {av['sufficient']}",
        f"- 回放 B sufficient: {bv['sufficient']}",
        f"- A Gap 数量: {len(av['gap_items'])}",
        f"- B Gap 数量: {len(bv['gap_items'])}",
        "- 历史与回放 A Gap 完全一致: "
        + str(hist["gap_items"] == av["gap_items"]),
        "",
        "### 历史 A Gap",
        "",
    ])

    lines.extend(format_gaps(hist["gap_items"]))
    lines.extend(["", "### 回放 A Gap", ""])
    lines.extend(format_gaps(av["gap_items"]))
    lines.extend(["", "### 回放 B Gap", ""])
    lines.extend(format_gaps(bv["gap_items"]))
    lines.extend(["", "---", ""])

output = SMOKE / "gap_review.md"
content = "\n".join(lines) + "\n"

if output.exists():
    assert output.read_text(encoding="utf-8") == content
else:
    output.write_text(content, encoding="utf-8")

print("===== Gap 审核报告 =====")
print("文件:", output)
print()

for idx in samples:
    a = load(
        SMOKE / "results" / "A" /
        f"sample_{idx:02d}.json"
    )
    b = load(
        SMOKE / "results" / "B" /
        f"sample_{idx:02d}.json"
    )

    print(
        f"Sample {idx:02d} | "
        f"历史 A Gap 完全复现: "
        f"{a['historical_A']['gap_items'] == a['verdict']['gap_items']} | "
        f"A/B Gap 不同: "
        f"{a['verdict']['gap_items'] != b['verdict']['gap_items']}"
    )

print("\n纯 CPU；未调用模型，未修改实验结果")
