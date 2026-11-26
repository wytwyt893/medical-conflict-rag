import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
OUT = ROOT / (
    "artifacts/runs/02_research/"
    "extractor_validation_20261125_01/evaluation_abc_v1"
)

summary = json.loads(
    (OUT / "summary_latest.json").read_text(encoding="utf-8")
)
cases = summary["cases"]
assert len(cases) == 40

def load_prepared(i):
    return json.loads(
        (OUT / "prepared" / f"sample_{i:02d}.json")
        .read_text(encoding="utf-8")
    )

def classify(text):
    s = " ".join(text.split())

    if re.fullmatch(
        r"(?:fig(?:ure)?|table)\.?\s*"
        r"(?:\d+(?:\([a-z]\))?)?\.?",
        s, flags=re.I
    ):
        return "figure_or_table_marker"

    if (
        len(s) <= 18
        and not re.search(r"[A-Za-z]{3,}", s)
        and re.search(r"[\d*]", s)
    ):
        return "numeric_fragment"

    if (
        len(s) > 180
        and sum(ch.isdigit() for ch in s) / len(s) > 0.20
    ):
        return "possible_flattened_table"

    return None

counts = {"A": Counter(), "B": Counter(), "C": Counter()}
by_case = []

for case in cases:
    i = case["sample_index"]
    prepared = load_prepared(i)

    sentences = {}
    for part in prepared["parts"]:
        payload = json.loads(
            part["B"]["messages"][-1]["content"]
        )
        for s in payload["SENTENCES"]:
            assert s["id"] not in sentences
            sentences[s["id"]] = s["text"]

    sets = {
        "A": set(case["historical_A_ids"]),
        "B": set(case["B"]["merged_ids_if_all_valid"]),
        "C": set(case["C"]["merged_ids_if_all_valid"]),
    }

    record = {"sample_index": i, "dataset": case["dataset"]}

    for v, ids in sets.items():
        assert ids <= sentences.keys()
        flagged = Counter()

        for sid in ids:
            kind = classify(sentences[sid])
            if kind:
                flagged[kind] += 1

        counts[v]["selected"] += len(ids)
        counts[v].update(flagged)
        record[v] = dict(flagged)

    by_case.append(record)

print("===== 40 道题：结构噪声代理统计 =====")

for v in ("A", "B", "C"):
    print(f"\n版本 {v}")
    for key, count in counts[v].items():
        print(f"  {key}: {count}")

print("\n===== 结构噪声最多的 B 方案案例 =====")
for row in sorted(
    by_case,
    key=lambda x: -sum(x["B"].values())
)[:10]:
    print(
        f"Sample {row['sample_index']:02d} "
        f"{row['dataset']} | "
        f"B={row['B']} C={row['C']}"
    )

print("\n===== Sample 06：未恢复的指南原文 =====")

p = load_prepared(6)
target = "pubmed:39053855"
found = False
pattern = re.compile(
    r"blood pressure|heart rate|recovery|"
    r"stress|baseline|rhythm|monitor",
    flags=re.I
)

for part in p["parts"]:
    if part["document_id"] != target:
        continue

    found = True
    payload = json.loads(
        part["B"]["messages"][-1]["content"]
    )
    sentences = payload["SENTENCES"]
    matched = [
        s for s in sentences
        if pattern.search(s["text"])
    ]

    print("目标文献:", target)
    print("候选总句数:", len(sentences))
    print("关键词匹配句数:", len(matched))

    for s in matched[:30]:
        print(f"\nS{s['id']}:")
        print(s["text"][:1000])

assert found, "目标文献不在 Sample 06 的输入中"

print("\n说明：这些只是结构噪声代理指标，")
print("不能直接当作 Evidence Precision 或 Gold Recall。")
print("未修改任何实验文件，未调用模型。")
