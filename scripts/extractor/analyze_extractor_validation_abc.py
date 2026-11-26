#!/usr/bin/env python3
"""CPU-only analysis of frozen 40-case Extractor A/B/C results."""

import csv
import io
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
OUT = ROOT / (
    "artifacts/runs/02_research/"
    "extractor_validation_20261125_01/evaluation_abc_v1"
)
SUMMARY = OUT / "summary_latest.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze_text(path, content):
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise RuntimeError(
                f"Existing analysis differs; refusing overwrite: {path}"
            )
    else:
        path.write_text(content, encoding="utf-8")


data = read_json(SUMMARY)
rows = data["cases"]

assert len(rows) == 40
assert data["overview"]["completed_cases_B_C"] == [40, 40]
assert data["overview"]["strict_valid_cases_B_C"] == [40, 40]

stats = {v: Counter() for v in ("B", "C")}
by_dataset = {
    v: defaultdict(Counter) for v in ("B", "C")
}

case_table = []
bc_changes = []
original_errors = Counter()

for case in rows:
    i = case["sample_index"]

    prepared = read_json(
        OUT / "prepared" / f"sample_{i:02d}.json"
    )
    assert prepared["sample_index"] == i

    baseline = set(case["historical_A_ids"])
    proxy_docs = set(case["proxy_omitted_document_ids"])
    docs = prepared["parts"]

    sid_to_doc = {}

    for part in docs:
        for sid in part["sentence_ids"]:
            assert sid not in sid_to_doc
            sid_to_doc[sid] = part["document_id"]

    assert proxy_docs <= {
        p["document_id"] for p in docs
    }, i

    assert not any(
        sid_to_doc[sid] in proxy_docs
        for sid in baseline
    ), i

    ds = case["dataset"]
    original_errors[
        str(case["A_raw_validation_error"])
    ] += 1

    cr = {
        "sample_index": i,
        "dataset": ds,
        "question_id": prepared["question_id"],
        "document_count": len(docs),
        "proxy_doc_count": len(proxy_docs),
        "baseline_id_count": len(baseline),
        "A_raw_validation_error": (
            case["A_raw_validation_error"]
        ),
    }

    merged = {}

    for v in ("B", "C"):
        row = case[v]

        assert row["all_groups_strict_valid"], (i, v)
        assert row["completed_groups"] == len(docs), (i, v)

        ids = set(row["merged_ids_if_all_valid"])
        assert ids <= sid_to_doc.keys(), (i, v)

        added = ids - baseline
        lost = baseline - ids

        assert added == set(
            row["added_vs_historical_if_all_valid"]
        ), (i, v)

        assert lost == set(
            row["lost_vs_historical_if_all_valid"]
        ), (i, v)

        active_proxy_docs = {
            sid_to_doc[sid] for sid in ids
        } & proxy_docs

        proxy_new = [
            sid for sid in added
            if sid_to_doc[sid] in proxy_docs
        ]

        merged[v] = ids
        st = stats[v]

        st["cases"] += 1
        st["groups"] += len(docs)
        st["ids_total"] += len(ids)
        st["added_ids"] += len(added)
        st["lost_ids"] += len(lost)

        st["proxy_docs_total"] += len(proxy_docs)
        st["proxy_docs_activated"] += len(active_proxy_docs)
        st["proxy_added_ids"] += len(proxy_new)

        st["cases_any_proxy_activated"] += bool(
            active_proxy_docs
        )
        st["cases_any_baseline_lost"] += bool(lost)
        st["cases_no_baseline_lost"] += not bool(lost)
        st["cases_no_proxy_activated"] += not bool(
            active_proxy_docs
        )

        st["input_tokens"] += row["input_tokens_observed"]
        st["output_tokens"] += row["output_tokens_observed"]
        st["elapsed_seconds"] += row[
            "elapsed_seconds_observed"
        ]

        dst = by_dataset[v][ds]
        dst["cases"] += 1
        dst["added_ids"] += len(added)
        dst["lost_ids"] += len(lost)
        dst["proxy_docs_total"] += len(proxy_docs)
        dst["proxy_docs_activated"] += len(active_proxy_docs)
        dst["cases_any_proxy_activated"] += bool(
            active_proxy_docs
        )

        cr[f"{v}_ids_total"] = len(ids)
        cr[f"{v}_added_ids"] = len(added)
        cr[f"{v}_lost_ids"] = len(lost)
        cr[f"{v}_proxy_docs_activated"] = len(
            active_proxy_docs
        )
        cr[f"{v}_proxy_new_ids"] = len(proxy_new)
        cr[f"{v}_input_tokens"] = row[
            "input_tokens_observed"
        ]
        cr[f"{v}_output_tokens"] = row[
            "output_tokens_observed"
        ]
        cr[f"{v}_elapsed_seconds"] = row[
            "elapsed_seconds_observed"
        ]

    only_b = merged["B"] - merged["C"]
    only_c = merged["C"] - merged["B"]

    cr["B_only_ids"] = len(only_b)
    cr["C_only_ids"] = len(only_c)
    cr["BC_exact_same"] = not only_b and not only_c

    union = merged["B"] | merged["C"]
    intersection = merged["B"] & merged["C"]

    cr["BC_jaccard"] = (
        round(len(intersection) / len(union), 4)
        if union else 1.0
    )

    cr["B_only_proxy_ids"] = sum(
        sid_to_doc[sid] in proxy_docs
        for sid in only_b
    )
    cr["C_only_proxy_ids"] = sum(
        sid_to_doc[sid] in proxy_docs
        for sid in only_c
    )

    if only_b or only_c:
        bc_changes.append(
            (i, ds, len(only_b), len(only_c))
        )

    case_table.append(cr)


result = {
    "note": (
        "Exploratory known-wrong source-proxy subset. "
        "Proxy activation is not gold relevance "
        "or final answer accuracy."
    ),
    "source_summary": str(SUMMARY),
    "A_raw_validation_error_distribution": (
        dict(original_errors)
    ),
    "variants": {
        v: dict(stats[v]) for v in ("B", "C")
    },
    "dataset_breakdown": {
        v: {
            ds: dict(x)
            for ds, x in sorted(by_dataset[v].items())
        }
        for v in ("B", "C")
    },
    "B_C_exact_agreement_cases": sum(
        x["BC_exact_same"] for x in case_table
    ),
    "B_C_different_cases": len(bc_changes),
    "B_C_only_ids_total": {
        "B_only": sum(
            x["B_only_ids"] for x in case_table
        ),
        "C_only": sum(
            x["C_only_ids"] for x in case_table
        ),
    },
    "B_C_mean_case_Jaccard": round(
        statistics.mean(
            x["BC_jaccard"] for x in case_table
        ), 4
    ),
    "cases_ranked_by_BC_disagreement": [
        {
            "sample": i,
            "dataset": ds,
            "B_only": b,
            "C_only": c,
        }
        for i, ds, b, c in sorted(
            bc_changes,
            key=lambda z: -(z[2] + z[3])
        )
    ],
}

jsontext = json.dumps(
    result,
    ensure_ascii=False,
    indent=2,
    sort_keys=True
) + "\n"

freeze_text(OUT / "analysis_v1.json", jsontext)

buf = io.StringIO()
writer = csv.DictWriter(
    buf,
    fieldnames=list(case_table[0].keys()),
    lineterminator="\n"
)
writer.writeheader()
writer.writerows(case_table)

freeze_text(
    OUT / "analysis_v1_cases.csv",
    buf.getvalue()
)

print("===== A 历史原始输出 =====")
print(
    "格式错误分布:",
    result["A_raw_validation_error_distribution"]
)

for v in ("B", "C"):
    s = stats[v]

    print(f"\n===== {v} =====")

    print(
        "新增 / 丢失句次:",
        s["added_ids"], "/", s["lost_ids"]
    )

    print(
        "疑似漏摘来源重新出现证据: "
        f'{s["proxy_docs_activated"]}/'
        f'{s["proxy_docs_total"]} 篇'
    )

    print(
        "涉及题目:",
        f'{s["cases_any_proxy_activated"]}/'
        f'{s["cases"]}'
    )

    print(
        "来自疑似漏摘来源的新增句次:",
        s["proxy_added_ids"]
    )

    print(
        "出现历史证据丢失的题数:",
        s["cases_any_baseline_lost"]
    )

    print(
        "输入 / 输出 tokens:",
        s["input_tokens"],
        "/",
        s["output_tokens"]
    )

    print(
        "累计生成耗时(秒):",
        round(s["elapsed_seconds"], 1)
    )

    for ds, x in sorted(by_dataset[v].items()):
        print(
            f"  {ds}: "
            f'来源激活 {x["proxy_docs_activated"]}/'
            f'{x["proxy_docs_total"]}, '
            f'题目激活 {x["cases_any_proxy_activated"]}/'
            f'{x["cases"]}, '
            f'新增/丢失 {x["added_ids"]}/'
            f'{x["lost_ids"]}'
        )

print("\n===== B 与 C 差异 =====")

print(
    "完全一致的题目:",
    result["B_C_exact_agreement_cases"], "/40"
)
print(
    "结果不同的题目:",
    result["B_C_different_cases"], "/40"
)
print(
    "B 独有 / C 独有句次:",
    result["B_C_only_ids_total"]
)
print(
    "逐题平均 Jaccard:",
    result["B_C_mean_case_Jaccard"]
)
print(
    "差异最大的样本:",
    result["cases_ranked_by_BC_disagreement"][:8]
)

print("\n分析报告:", OUT / "analysis_v1.json")
print("逐题 CSV:", OUT / "analysis_v1_cases.csv")
