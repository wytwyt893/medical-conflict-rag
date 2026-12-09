import sys
import json
import statistics
import importlib.util
from pathlib import Path
from collections import Counter

R = Path(sys.argv[1])
M = sys.argv[2]
E = Path(__file__).resolve().parents[1]
OUT = R/M

spec = importlib.util.spec_from_file_location(
    "audit",E/"scripts/04_protocol_audit.py"
)

A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

gs = A.B.readl(R/"data/gold.jsonl")
ps = A.B.readl(OUT/"predictions.jsonl")

assert len(ps) == 24

# Ensure frozen protocol files still match the evaluator.
for name in [
    "schema_v22.json",
    "field_matrix_v1.json",
    "classification_rules.json"
]:
    assert (
        E/"configs"/name
    ).read_bytes() == (
        R/"configs"/name
    ).read_bytes(),name

for name in [
    "03_evaluate.py",
    "04_protocol_audit.py"
]:
    assert (
        E/"scripts"/name
    ).read_bytes() == (
        R/"configs"/name
    ).read_bytes(),name

report,audited,review,base = A.evaluate(gs,ps)

# Raw source locatability, BEFORE masking.
gmap = {
    r["evidence_id"]:r["evidence"]
    for r in gs
}

source_total = 0
source_valid = 0

for r in ps:
    if not r["parse_ok"]:
        continue

    for c in r["claims"]:
        if not isinstance(c,dict):
            continue

        fields = c.get("fields",{})
        spans = c.get("source_span",{})

        if not isinstance(fields,dict):
            continue

        if not isinstance(spans,dict):
            spans = {}

        for f,v in fields.items():
            if not isinstance(v,dict):
                continue

            if v.get("state") != "observed":
                continue

            source_total += 1

            source_valid += A.B.source_ok(
                {"source_span":spans},
                f,gmap[r["evidence_id"]]
            )

raw = [
    json.loads(p.read_text())
    for p in sorted((OUT/"raw").glob("*.json"))
]

assert len(raw) == 24

report["raw_source_locatability"] = A.B.ratio(
    source_valid,source_total
)

report["efficiency"] = {
    "calls":len(raw),
    "generation_seconds_total":sum(
        x["seconds"] for x in raw
    ),
    "generation_seconds_mean":statistics.mean(
        x["seconds"] for x in raw
    ),
    "input_tokens_total":sum(
        x["input_tokens"] for x in raw
    ),
    "output_tokens_total":sum(
        x["output_tokens"] for x in raw
    ),
    "peak_GiB":max(x["peak_GiB"] for x in raw),
    "peak_reserved_GiB":max(
        x["peak_reserved_GiB"] for x in raw
    ),
    "finish_reasons":dict(Counter(
        x["finish_reason"] for x in raw
    ))
}

def save(name,x):
    (OUT/name).write_text(
        json.dumps(x,ensure_ascii=False,indent=2)+"\n"
    )

save("protocol_report.json",report)
save("base_report.json",base)

A.save_jsonl(
    OUT/"audited_claims.jsonl",audited
)

A.save_jsonl(
    OUT/"semantic_review.jsonl",review
)

e0 = report["E0_format"]
e1 = report["E1_retention"]
e2 = report["E2_field_quality"]
e3 = report["E3_claim_quality"]

metrics = {
    "json_parse_rate":e0["json_parse_rate"]["value"],
    "evidence_coverage":e1["evidence_coverage"]["value"],
    "required_declaration_rate":
        e2["required_declaration_rate"]["value"],
    "required_completeness":
        e2["required_completeness"]["value"],
    "claim_match_f1_proxy":
        e3["claim_match_proxy"]["f1"]["value"],
    "field_match_f1_proxy":
        e3["field_match_proxy"]["f1"]["value"],
    "type_accuracy_matched":
        e3["type_accuracy_matched"]["value"],
    "polarity_direction":
        e3["polarity_direction"]["value"],
    "polarity_exact":
        e3["polarity_exact"]["value"],
    "raw_source_locatability":
        report["raw_source_locatability"]["value"]
}

cfg = json.loads(
    (R/"configs/run_config.json").read_text()
)

thresholds = cfg["thresholds"]

summary = {
    "model":M,
    "metrics":metrics,
    "thresholds":thresholds,
    "passed":{
        k:v is not None and v >= thresholds[k]
        for k,v in metrics.items()
    },
    "efficiency":report["efficiency"],
    "semantic_review_count":len(review),
    "gold_semantically_verified":False
}

save("summary.json",summary)

print("SCORING_COMPLETE",M)

for k,v in metrics.items():
    print(k,round(v*100,2) if v is not None else "N/A")

print("Semantic review items:",len(review))
