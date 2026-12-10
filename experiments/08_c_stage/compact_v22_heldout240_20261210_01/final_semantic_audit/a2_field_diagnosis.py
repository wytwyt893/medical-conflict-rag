import json
import csv
import sys
import re
from pathlib import Path
from collections import Counter, defaultdict

E = Path(sys.argv[1])
O = Path(sys.argv[2])
R = E / "reports/semantic_review/new_test"
A = E / "final_cpu_acceptance"

def readl(p):
    return [
        json.loads(x)
        for x in p.read_text().splitlines()
        if x.strip()
    ]

def save(name, obj):
    (O / name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2)
    )

gold = {
    x["evidence_id"]: x
    for x in readl(E / "data/new_gold.jsonl")
}

groups = json.loads(
    (A / "group_ids.json").read_text()
)["new_test"]

cross = set(groups["cross_sentence"])
quant = set(groups["quantitative"])

def observed(state, value):
    return state == "observed" and value is not None

def classify(r):
    gs = r["reference_state"]
    ps = r["predicted_state"]
    gv = r["reference"]
    pv = r["prediction"]

    g = observed(gs, gv)
    p = observed(ps, pv)

    if g and not p:
        return "missing_observed_field"

    if p and not g:
        return "extra_observed_field"

    if g and p:
        if gv == pv:
            return "same_value_proxy_difference"
        return "observed_value_difference"

    if gs != ps:
        return "empty_state_difference"

    return "other_proxy_difference"

def nums(v):
    if v is None:
        return set()
    return set(re.findall(
        r"[-+]?\d+(?:\.\d+)?",
        str(v)
    ))

all_reports = {}

for model in ("27B", "8B"):

    rows = readl(
        R / f"{model} P3+Repair_field_votes.jsonl"
    )

    by_claim = defaultdict(list)

    for r in rows:
        key = (r["evidence_id"], r["gold_index"])
        by_claim[key].append(r)

    print(f"\n========== {model} ==========")
    print("Field votes:", len(rows))
    print("Aligned claims:", len(by_claim))
    print("Proxy decisions:",
          dict(Counter(r["proxy_decision"] for r in rows)))

    bad = [
        r for r in rows
        if r["proxy_decision"] != "correct"
    ]

    field_stats = Counter()
    error_stats = Counter()
    cross_stats = Counter()
    cases = []

    for r in bad:
        kind = classify(r)

        field_stats[r["field"]] += 1
        error_stats[kind] += 1

        if r["evidence_id"] in cross:
            cross_stats[(r["field"], kind)] += 1

        cases.append({
            **r,
            "diagnostic_type": kind,
            "group": gold[r["evidence_id"]]["group"],
            "evidence": gold[r["evidence_id"]]["evidence"]
        })

    print("\n--- Non-correct votes by field ---")
    for k, v in field_stats.most_common():
        print(f"{k:24s} {v:4d}")

    print("\n--- Difference categories ---")
    for k, v in error_stats.most_common():
        print(f"{k:35s} {v:4d}")

    print("\n--- Cross-sentence TOP 15 ---")
    for (field, kind), n in cross_stats.most_common(15):
        print(f"{field:20s} {kind:32s} {n}")

    claim_cases = []

    for (eid, gi), rs in by_claim.items():

        diffs = [
            r for r in rs
            if r["proxy_decision"] != "correct"
            or r["reference_state"] != r["predicted_state"]
        ]

        if not diffs:
            continue

        claim_cases.append({
            "evidence_id": eid,
            "gold_index": gi,
            "group": gold[eid]["group"],
            "evidence": gold[eid]["evidence"],
            "differences": diffs,
            "all_fields": rs
        })

    save(f"{model}_field_differences.json", cases)
    save(f"{model}_claim_differences.json", claim_cases)

    print("\n--- Claims with diagnostic differences ---")
    print("Count:", len(claim_cases))
    print("Note: diagnostic count, not strict-F1 recomputation")

    # Cross-sentence condition diagnostics
    condition_cases = []

    for (eid, gi), rs in by_claim.items():

        if eid not in cross:
            continue

        fs = {r["field"]: r for r in rs}

        for field in ("population", "restriction", "comparator"):

            r = fs.get(field)
            if not r:
                continue

            gv = r["reference"]
            pv = r["prediction"]

            if (
                r["proxy_decision"] == "correct"
                and r["reference_state"] == r["predicted_state"]
            ):
                continue

            elsewhere = [
                k for k, v in fs.items()
                if k != field
                and gv is not None
                and v["prediction"] is not None
                and str(gv).lower() in str(v["prediction"]).lower()
            ]

            duplicated = [
                k for k, v in fs.items()
                if k != field
                and pv is not None
                and v["prediction"] is not None
                and str(pv).lower() == str(v["prediction"]).lower()
            ]

            condition_cases.append({
                "evidence_id": eid,
                "gold_index": gi,
                "evidence": gold[eid]["evidence"],
                "field": field,
                "reference": gv,
                "prediction": pv,
                "kind": classify(r),
                "reference_found_elsewhere": elsewhere,
                "prediction_duplicated_in": duplicated,
                "shared_reference_offset":
                    r["shared_reference_offset"]
            })

    save(f"{model}_cross_condition_cases.json", condition_cases)

    print("\n--- Cross-sentence condition diagnostics ---")
    print("Condition differences:", len(condition_cases))
    print("Reference found elsewhere:",
          sum(bool(x["reference_found_elsewhere"])
              for x in condition_cases))
    print("Prediction duplicated elsewhere:",
          sum(bool(x["prediction_duplicated_in"])
              for x in condition_cases))

    # Quantitative diagnostics
    quant_cases = []

    for (eid, gi), rs in by_claim.items():

        if eid not in quant:
            continue

        fs = {r["field"]: r for r in rs}
        r = fs.get("quantitative_result")

        if not r:
            continue

        expected = nums(r["reference"])
        direct = nums(r["prediction"])

        elsewhere = set()

        for k, v in fs.items():
            if k != "quantitative_result":
                elsewhere |= nums(v["prediction"])

        missing = expected - direct

        quant_cases.append({
            "evidence_id": eid,
            "gold_index": gi,
            "evidence": gold[eid]["evidence"],
            "reference": r["reference"],
            "prediction": r["prediction"],
            "expected_numbers": sorted(expected),
            "direct_numbers": sorted(direct),
            "missing_numbers": sorted(missing),
            "missing_found_elsewhere": sorted(missing & elsewhere),
            "all_numbers_present_directly":
                bool(expected) and expected <= direct,
            "all_numbers_present_across_fields":
                bool(expected) and expected <= (direct | elsewhere),
            "proxy_decision": r["proxy_decision"]
        })

    save(f"{model}_quantitative_cases.json", quant_cases)

    print("\n--- Quantitative diagnostics ---")
    print("Aligned quantitative claims:", len(quant_cases))
    print("All numbers in correct field:",
          sum(x["all_numbers_present_directly"]
              for x in quant_cases))
    print("All numbers across fields:",
          sum(x["all_numbers_present_across_fields"]
              for x in quant_cases))

    all_reports[model] = {
        "field_votes": len(rows),
        "aligned_claims": len(by_claim),
        "field_differences": dict(field_stats),
        "difference_categories": dict(error_stats),
        "claim_diagnostic_cases": len(claim_cases),
        "cross_condition_cases": len(condition_cases),
        "quantitative_cases": len(quant_cases)
    }

    print("\n--- Representative condition cases ---")

    for x in condition_cases[:5]:
        print(
            x["evidence_id"],
            x["field"],
            "Gold:", x["reference"],
            "| Pred:", x["prediction"],
            "| duplicate:", x["prediction_duplicated_in"]
        )

    print("\n--- Representative quantitative cases ---")

    for x in quant_cases[:3]:
        print(
            x["evidence_id"],
            "Gold:", x["reference"],
            "| Pred:", x["prediction"],
            "| elsewhere:", x["missing_found_elsewhere"]
        )

print("\n========== Repair negative effects ==========")

s = json.loads(
    (A / "repair_paired_sensitivity.json").read_text()
)

losses = {}

for arm, metrics in s.items():
    for metric, values in metrics.items():
        if values.get("loss"):
            losses[f"{arm}/{metric}"] = values["loss"]
            print(arm, metric, len(values["loss"]))

save("repair_negative_cases.json", losses)
save("a2_summary.json", all_reports)

print("\n========== Limitations ==========")
print("Numeric presence does not establish correct units or binding.")
print("Field duplication does not establish semantic equivalence.")
print("Proxy differences are not verified medical errors.")
print("Original evaluator and predictions unchanged.")

print("\nCPU_AUDIT_A2_DONE")
