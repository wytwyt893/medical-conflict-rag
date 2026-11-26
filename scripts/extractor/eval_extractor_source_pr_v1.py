#!/usr/bin/env python3
"""CPU-only reference-source P/R proxies. No Judge or annotation."""
import json
from collections import defaultdict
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
OUT = BASE / "extractor_source_pr_v1"

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

manifest = {
    x["sample_index"]: x
    for x in read_jsonl(BASE / "validation_manifest.jsonl")
}
summary = read_json(BASE / "evaluation_abc_v1/summary_latest.json")
cases = {
    x["sample_index"]: x
    for x in summary["cases"]
}

assert set(manifest) == set(cases) == set(range(1, 41))

needed = {int(x["audit_line"]) for x in manifest.values()}
audits = {}
with AUDIT.open(encoding="utf-8") as f:
    for number, line in enumerate(f, 1):
        if number in needed:
            audits[number] = json.loads(line)

assert set(audits) == needed

rows = []

for idx in range(1, 41):
    m = manifest[idx]
    audit = audits[int(m["audit_line"])]
    rd = audit["rounds"][int(m["round_index_zero_based"])]
    case = cases[idx]

    # The existing label is associated-source proxy,
    # NOT a necessary-evidence Gold annotation.
    proxy = audit["source_proxy"]
    assert proxy["tier"] == "source_proxy_not_necessary_evidence"

    selected_docs = {
        x["document_id"]
        for x in rd["selected_chunks"]
    }
    reference_docs = set(proxy["target_documents"])

    # Evaluate only references available to the current Extractor.
    available_references = reference_docs & selected_docs

    registry = {
        x["extractor_local_id"]: x["document_id"]
        for x in rd["sentence_registry"]
    }
    assert len(registry) == len(rd["sentence_registry"])

    def selected_output_docs(ids):
        assert all(x in registry for x in ids)
        docs = {registry[x] for x in ids}
        assert docs <= selected_docs
        return docs

    assert case["B"]["all_groups_strict_valid"]

    a_docs = selected_output_docs(case["historical_A_ids"])
    b_docs = selected_output_docs(
        case["B"]["merged_ids_if_all_valid"]
    )

    # Validate A against actual historical extraction.
    historical_a_docs = {
        x["source"]["document_id"]
        for x in rd["extracted_evidence"]
    }
    assert a_docs == historical_a_docs

    result = {
        "sample_index": idx,
        "dataset": audit["dataset"],
        "available_reference_documents": sorted(
            available_references
        ),
        "reference_count": len(available_references),
        "variants": {},
    }

    for variant, docs in (("A", a_docs), ("B", b_docs)):
        hits = docs & available_references

        recall = (
            len(hits) / len(available_references)
            if available_references else None
        )
        precision = (
            len(hits) / len(docs)
            if available_references and docs else None
        )

        result["variants"][variant] = {
            "extracted_document_count": len(docs),
            "reference_hits": len(hits),
            "recall_proxy": recall,
            "precision_proxy": precision,
        }

    rows.append(result)

def report_group(items, name):
    print("\n" + name)
    print("题目数:", len(items))

    usable = [
        r for r in items if r["reference_count"] > 0
    ]
    print("有当前轮参考文献的题目:", len(usable))

    for variant in ("A", "B"):
        recall_values = [
            r["variants"][variant]["recall_proxy"]
            for r in usable
        ]
        precision_values = [
            r["variants"][variant]["precision_proxy"]
            for r in usable
            if r["variants"][variant]["precision_proxy"]
               is not None
        ]

        macro_recall = (
            sum(recall_values) / len(recall_values)
            if recall_values else None
        )
        macro_precision = (
            sum(precision_values) / len(precision_values)
            if precision_values else None
        )

        def fmt(v):
            return "N/A" if v is None else f"{v:.4f}"

        print(
            f"{variant} | "
            f"Recall proxy={fmt(macro_recall)} "
            f"(n={len(recall_values)}) | "
            f"Precision proxy={fmt(macro_precision)} "
            f"(n={len(precision_values)})"
        )

print("===== Extractor 文档级双指标 =====")
report_group(rows, "全部 40 题")

for dataset in sorted({x["dataset"] for x in rows}):
    report_group(
        [r for r in rows if r["dataset"] == dataset],
        dataset
    )

report_group(
    [r for r in rows if r["sample_index"] != 35],
    "排除 Sample 35 的敏感性检查"
)

print("\n===== 重点案例 =====")
for r in rows:
    if r["sample_index"] in (1, 6, 12, 24, 35):
        a = r["variants"]["A"]
        b = r["variants"]["B"]
        print(
            f"Sample {r['sample_index']:02d} "
            f"| reference={r['reference_count']} "
            f"| A_hit={a['reference_hits']} "
            f"| B_hit={b['reference_hits']} "
            f"| A_docs={a['extracted_document_count']} "
            f"| B_docs={b['extracted_document_count']}"
        )

report = {
    "metric_scope": "current-round selected documents only",
    "reference_tier": "source_proxy_not_necessary_evidence",
    "warning": (
        "These are document-level associated-source proxies, "
        "not sentence-level Gold Evidence Recall/Precision."
    ),
    "cases": rows,
}

OUT.mkdir(parents=True, exist_ok=True)
path = OUT / "report.json"
content = json.dumps(
    report, ensure_ascii=False, indent=2
) + "\n"

if path.exists():
    assert path.read_text(encoding="utf-8") == content
else:
    path.write_text(content, encoding="utf-8")

print("\n报告:", path)
print("CPU-only，无人工标注，无模型推理")
