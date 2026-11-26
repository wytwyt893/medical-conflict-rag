import json
import random
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
OUT = ROOT / (
    "artifacts/runs/02_research/"
    "extractor_validation_20261125_01/"
    "evaluation_abc_v1"
)

summary = json.loads(
    (OUT / "summary_latest.json").read_text(encoding="utf-8")
)

cases = summary["cases"]
assert len(cases) == 40
by_id = {x["sample_index"]: x for x in cases}

def load_prepared(i):
    return json.loads(
        (OUT / "prepared" / f"sample_{i:02d}.json")
        .read_text(encoding="utf-8")
    )

def get_sets(case):
    a = set(case["historical_A_ids"])
    b = set(case["B"]["merged_ids_if_all_valid"])
    c = set(case["C"]["merged_ids_if_all_valid"])
    return a, b, c

def build_source_map(prepared):
    sid_to_data = {}
    doc_order = {}

    for j, part in enumerate(prepared["parts"]):
        doc = part["document_id"]
        doc_order[doc] = j

        payload = json.loads(
            part["B"]["messages"][-1]["content"]
        )

        for s in payload["SENTENCES"]:
            sid = s["id"]
            assert sid not in sid_to_data
            assert sid in part["sentence_ids"]
            sid_to_data[sid] = {
                "document": doc,
                "text": s["text"]
            }

    return sid_to_data, doc_order

def missed_proxy(case, variant, mapping):
    selected = set(
        case[variant]["merged_ids_if_all_valid"]
    )
    activated = {
        mapping[sid]["document"] for sid in selected
    }
    return (
        set(case["proxy_omitted_document_ids"])
        - activated
    )

# 1. 预先指定的 B/C 大分歧样本
chosen = {1, 31, 35}
reasons = {i: {"B/C 大分歧"} for i in chosen}

# 2. 加入仍有疑似漏摘来源未恢复的样本
for case in cases:
    i = case["sample_index"]
    mapping, _ = build_source_map(load_prepared(i))

    for v in ("B", "C"):
        if missed_proxy(case, v, mapping):
            chosen.add(i)
            reasons.setdefault(i, set()).add(
                f"{v} 未恢复全部疑似来源"
            )

# 3. 加入历史证据丢失最多的样本
loss_rank = sorted(
    cases,
    key=lambda x: -sum(
        len(get_sets(x)[0] - get_sets(x)[j])
        for j in (1, 2)
    )
)

for case in loss_rank[:4]:
    i = case["sample_index"]
    chosen.add(i)
    reasons.setdefault(i, set()).add(
        "历史证据丢失较多"
    )

# 4. 各数据集固定随机抽两个样本，避免只看极端情况
rng = random.Random(20261125)

for ds in sorted({x["dataset"] for x in cases}):
    pool = [
        x["sample_index"] for x in cases
        if x["dataset"] == ds
    ]
    rng.shuffle(pool)

    for i in pool[:2]:
        chosen.add(i)
        reasons.setdefault(i, set()).add(
            "固定随机抽查"
        )

lines = [
    "# Extractor A/B/C 证据质量审核包",
    "",
    "本文件只包含模型实际输入和输出。",
    "疑似漏摘来源不等于 Gold 相关证据。",
    "所有证据仍需按问题、人群、干预、比较、结局判断。",
    "",
]

print("===== 审核样本 =====")

for i in sorted(chosen):
    case = by_id[i]
    prepared = load_prepared(i)
    mapping, order = build_source_map(prepared)
    a, b, c = get_sets(case)

    missed_b = missed_proxy(case, "B", mapping)
    missed_c = missed_proxy(case, "C", mapping)

    original_question = json.loads(
        prepared["parts"][0]["B"]["messages"][-1]["content"]
    )["ORIGINAL QUESTION"]

    lines += [
        f"## Sample {i:02d} | {case['dataset']}",
        "",
        f"**抽查原因：** {', '.join(sorted(reasons[i]))}",
        "",
        f"**Question ID:** `{prepared['question_id']}`",
        "",
        "**原始问题：**",
        "",
        original_question,
        "",
        f"**已选文献数：** {len(prepared['parts'])}",
        "",
        f"**A/B/C 句子数：** {len(a)} / {len(b)} / {len(c)}",
        "",
        f"**B 独有：** {len(b-c)}；"
        f"**C 独有：** {len(c-b)}",
        "",
        f"**A 在 B 中丢失：** {sorted(a-b)}",
        "",
        f"**A 在 C 中丢失：** {sorted(a-c)}",
        "",
        f"**B 未恢复来源：** {sorted(missed_b)}",
        "",
        f"**C 未恢复来源：** {sorted(missed_c)}",
        "",
        "### 所有 A/B/C 已选句子的原文",
        "",
    ]

    union = a | b | c
    ordered_ids = sorted(
        union,
        key=lambda sid: (
            order[mapping[sid]["document"]],
            sid
        )
    )

    current_doc = None

    for sid in ordered_ids:
        info = mapping[sid]
        doc = info["document"]

        if doc != current_doc:
            current_doc = doc
            proxy = (
                " [疑似漏摘来源]"
                if doc in case["proxy_omitted_document_ids"]
                else ""
            )
            lines += [
                "",
                f"#### {doc}{proxy}",
                "",
            ]

        tags = [
            v for v, ids in (("A", a), ("B", b), ("C", c))
            if sid in ids
        ]
        text = " ".join(info["text"].split())

        lines += [
            f"**S{sid} [{'/'.join(tags)}]**",
            "",
            text,
            "",
        ]

    lines += ["---", ""]

    print(
        f"Sample {i:02d} | {case['dataset']:<17} | "
        f"A/B/C={len(a)}/{len(b)}/{len(c)} | "
        f"B-only={len(b-c)} C-only={len(c-b)} | "
        f"原因={','.join(sorted(reasons[i]))}"
    )

path = OUT / "analysis_v2_review_pack.md"
content = "\n".join(lines)

if path.exists():
    assert path.read_text(encoding="utf-8") == content
else:
    path.write_text(content, encoding="utf-8")

print("\n审核案例数:", len(chosen))
print("审核文件:", path)
print("未修改历史实验数据，未调用 GPU")
