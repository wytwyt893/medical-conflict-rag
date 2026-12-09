import json
import os
from pathlib import Path
from collections import Counter

ROOT = Path(os.environ["EXP"])
SCHEMA = json.loads(
    (ROOT / "configs/schema_v22.json").read_text()
)
MATRIX = json.loads(
    (ROOT / "configs/field_matrix_v1.json").read_text()
)

FIELDS = SCHEMA["semantic_fields"]
CASES = []

def claim(t, s, p, o, **kwargs):
    values = {
        "statement_type": t,
        "subject": s,
        "predicate": p,
        "object": o,
        **kwargs
    }
    assert set(values) <= set(FIELDS)
    return values

def add(group, text, *claims):
    eid = f"G{len(CASES)+1:02d}"
    CASES.append({
        "evidence_id": eid,
        "chunk_id": f"synthetic_chunk_{eid}",
        "document_id": f"synthetic_doc_{eid}",
        "group": group,
        "evidence": text,
        "claims": list(claims)
    })

# G01-02: result
add("single_result",
    "In adults with hypertension, Drug A reduced systolic blood pressure by 10 mmHg compared with placebo (p = 0.01).",
    claim("result", "Drug A", "reduced",
          "systolic blood pressure",
          population="adults with hypertension",
          comparator="placebo",
          polarity=2, effect_direction="lower",
          statistical_status="significant",
          quantitative_result="10 mmHg; p = 0.01"))

add("single_result",
    "Drug B completely inhibited enzyme X activity.",
    claim("result", "Drug B", "completely inhibited",
          "enzyme X activity",
          polarity=0, effect_direction="lower"))

# G03-04: recommendation
add("single_recommendation",
    "The 2024 Guideline A strongly recommends Drug C for adults with condition X.",
    claim("recommendation", "2024 Guideline A",
          "strongly recommends", "Drug C",
          population="adults with condition X",
          polarity=10))

add("single_recommendation",
    "The 2020 Guideline A does not recommend Drug C for adults with condition X.",
    claim("recommendation", "2020 Guideline A",
          "does not recommend", "Drug C",
          population="adults with condition X",
          polarity=2))

# G05-06: definition
add("single_definition",
    "Condition Y is defined as persistent elevation of biomarker M.",
    claim("definition", "Condition Y", "is defined as",
          "persistent elevation of biomarker M"))

add("single_definition",
    "In this protocol, response is defined as a reduction of at least 20% in symptom score.",
    claim("definition", "response", "is defined as",
          "a reduction of at least 20% in symptom score",
          restriction="In this protocol",
          quantitative_result="at least 20%"))

# G07-08: condition
add("single_condition",
    "Study A included only patients aged 65 years or older.",
    claim("condition", "Study A", "included only",
          "patients aged 65 years or older",
          population="patients aged 65 years or older",
          restriction="aged 65 years or older"))

add("single_condition",
    "Protocol B excludes patients with severe renal impairment.",
    claim("condition", "Protocol B", "excludes",
          "patients with severe renal impairment",
          population="patients with severe renal impairment",
          restriction="severe renal impairment"))

# G09-10: method
add("single_method",
    "Study C used a double-blind randomized controlled design.",
    claim("method", "Study C", "used",
          "a double-blind randomized controlled design"))

add("single_method",
    "Biomarker N was measured using enzyme-linked immunosorbent assay.",
    claim("method", "Biomarker N", "was measured using",
          "enzyme-linked immunosorbent assay"))

# G11-12: background
add("single_background",
    "Hypertension is an important risk factor for cardiovascular disease.",
    claim("background", "Hypertension",
          "is an important risk factor for",
          "cardiovascular disease", polarity=8))

add("single_background",
    "Enzyme X is primarily located in vascular endothelial cells.",
    claim("background", "Enzyme X",
          "is primarily located in",
          "vascular endothelial cells", polarity=5))

# G13-14: same-type multiple claims
add("same_type_multiple",
    "Drug A reduced systolic blood pressure by 10 mmHg and reduced heart rate by 5 beats/min.",
    claim("result", "Drug A", "reduced",
          "systolic blood pressure", polarity=2,
          effect_direction="lower",
          quantitative_result="10 mmHg"),
    claim("result", "Drug A", "reduced",
          "heart rate", polarity=2,
          effect_direction="lower",
          quantitative_result="5 beats/min"))

add("same_type_multiple",
    "Drug D increased biomarker M, reduced biomarker N, and left biomarker P unchanged.",
    claim("result", "Drug D", "increased",
          "biomarker M", polarity=8,
          effect_direction="higher"),
    claim("result", "Drug D", "reduced",
          "biomarker N", polarity=2,
          effect_direction="lower"),
    claim("result", "Drug D", "left unchanged",
          "biomarker P", polarity=5,
          effect_direction="unchanged"))

# G15-16: mixed categories
add("mixed_types",
    "Enzyme X is primarily located in vascular endothelial cells. The 2024 Guideline B recommends Drug E.",
    claim("background", "Enzyme X",
          "is primarily located in",
          "vascular endothelial cells", polarity=5),
    claim("recommendation", "2024 Guideline B",
          "recommends", "Drug E", polarity=8))

add("mixed_types",
    "Study D used a randomized design. Drug F increased biomarker Q.",
    claim("method", "Study D", "used",
          "a randomized design"),
    claim("result", "Drug F", "increased",
          "biomarker Q", polarity=8,
          effect_direction="higher"))

# G17-18: different conditions
add("population_binding",
    "Drug A reduced systolic blood pressure by 12 mmHg in patients younger than 65 years but increased it by 3 mmHg in patients aged 65 years or older.",
    claim("result", "Drug A", "reduced",
          "systolic blood pressure",
          population="patients younger than 65 years",
          restriction="younger than 65 years",
          polarity=2, effect_direction="lower",
          quantitative_result="12 mmHg"),
    claim("result", "Drug A", "increased",
          "systolic blood pressure",
          population="patients aged 65 years or older",
          restriction="aged 65 years or older",
          polarity=8, effect_direction="higher",
          quantitative_result="3 mmHg"))

add("dose_binding",
    "At 5 mg/day, Drug G reduced biomarker M by 4 units. At 20 mg/day, Drug G reduced biomarker M by 15 units.",
    claim("result", "Drug G", "reduced",
          "biomarker M", restriction="5 mg/day",
          polarity=2, effect_direction="lower",
          quantitative_result="4 units"),
    claim("result", "Drug G", "reduced",
          "biomarker M", restriction="20 mg/day",
          polarity=2, effect_direction="lower",
          quantitative_result="15 units"))

# G19-20: cross-sentence grounding
add("cross_sentence",
    "Adults with condition Z received Drug H for 12 weeks. The treatment reduced symptom score by 8 points. This reduction was statistically significant (p = 0.02).",
    claim("result", "Drug H", "reduced",
          "symptom score",
          population="Adults with condition Z",
          restriction="12 weeks",
          polarity=2, effect_direction="lower",
          statistical_status="significant",
          quantitative_result="8 points; p = 0.02"))

add("cross_sentence",
    "The 2025 Guideline C addresses adults with condition W. It advises against Drug I in this population.",
    claim("recommendation", "2025 Guideline C",
          "advises against", "Drug I",
          population="adults with condition W",
          polarity=2))

# G21-22: uncertainty and statistical status
add("negation_uncertainty",
    "Drug J reduced biomarker R by 2 units, but the difference was not statistically significant (p = 0.31).",
    claim("result", "Drug J", "reduced",
          "biomarker R", polarity=2,
          effect_direction="lower",
          statistical_status="nonsignificant",
          quantitative_result="2 units; p = 0.31"))

add("negation_uncertainty",
    "The effect of Drug K on biomarker S remains uncertain. Drug K did not change biomarker T.",
    claim("result", "Drug K", "effect remains uncertain",
          "biomarker S",
          polarity=None, effect_direction=None),
    claim("result", "Drug K", "did not change",
          "biomarker T", polarity=5,
          effect_direction="unchanged"))

# G23-24: graded polarity and synonyms
add("graded_polarity",
    "Drug L slightly decreased biomarker U and slightly increased biomarker V.",
    claim("result", "Drug L", "slightly decreased",
          "biomarker U", polarity=4,
          effect_direction="lower"),
    claim("result", "Drug L", "slightly increased",
          "biomarker V", polarity=6,
          effect_direction="higher"))

add("graded_polarity",
    "The 2023 Guideline D leans against Drug M. The 2025 Guideline D states that Drug M may be considered.",
    claim("recommendation", "2023 Guideline D",
          "leans against", "Drug M", polarity=4),
    claim("recommendation", "2025 Guideline D",
          "may be considered", "Drug M", polarity=6))

# Explicit provenance for normalized or discontinuous fields.
# Do not use automatic substring search to decide semantic binding.
SPECIAL = {
    ("G01", 0, "statistical_status"): ["p = 0.01"],
    ("G01", 0, "quantitative_result"): ["10 mmHg", "p = 0.01"],
    ("G14", 2, "predicate"): ["left biomarker P unchanged"],
    ("G17", 1, "object"): ["systolic blood pressure", "increased it"],
    ("G19", 0, "subject"): ["Drug H", "The treatment"],
    ("G19", 0, "quantitative_result"): ["8 points", "p = 0.02"],
    ("G20", 0, "subject"): ["2025 Guideline C", "It advises"],
    ("G21", 0, "quantitative_result"): ["2 units", "p = 0.31"],
    ("G22", 0, "predicate"): ["effect of Drug K on biomarker S remains uncertain"]
}

def all_spans(text, quote):
    out = []
    start = 0
    while True:
        i = text.find(quote, start)
        if i < 0:
            break
        out.append({
            "quote": quote,
            "start": i,
            "end": i + len(quote)
        })
        start = i + len(quote)
    return out

def wrap(case, idx, values):
    result = {}
    text = case["evidence"]
    t = values["statement_type"]
    for f, spec in FIELDS.items():
        if f not in values:
            applicable = MATRIX["fields"][f][t]
            result[f] = {
                "state": (
                    "not_applicable" if applicable == "N"
                    else "not_reported"
                ),
                "value": None
            }
            continue

        v = values[f]
        if v is None:
            result[f] = {"state": "uncertain", "value": None}
            continue

        if "enum" in spec:
            assert v in spec["enum"], (case["evidence_id"], f, v)

        result[f] = {"state": "observed", "value": v}

    spans = {}
    for f, rec in result.items():
        if rec["state"] != "observed":
            continue

        v = rec["value"]
        key = (case["evidence_id"], idx, f)
        quotes = SPECIAL.get(key)

        if quotes is None:
            if f == "statement_type":
                quotes = [values["predicate"]]
            elif f in ("polarity", "effect_direction"):
                quotes = [values["predicate"]]
            elif f == "statistical_status":
                quotes = {
                    "significant": ["statistically significant"],
                    "nonsignificant": ["not statistically significant"]
                }.get(v, [])
            else:
                quotes = [str(v)]

        # Use explicitly defined predicate spans for semantic enums.
        if f in ("statement_type", "polarity", "effect_direction"):
            quotes = SPECIAL.get(
                (case["evidence_id"], idx, "predicate"),
                quotes
            )

        found = []
        for q in quotes:
            found.extend(all_spans(text, q))

        spans[f] = {
            "candidates": found,
            "status": (
                "missing" if not found
                else "candidate_offsets"
            )
        }

    return {
        "claim_id": f"{case['evidence_id']}_C{idx+1:02d}",
        "evidence_id": case["evidence_id"],
        "chunk_id": case["chunk_id"],
        "document_id": case["document_id"],
        "fields": result,
        "source_span": spans
    }

gold = []
evidence = []
missing = []
types = Counter()
polarity = Counter()

for case in CASES:
    claims = [
        wrap(case, i, c)
        for i, c in enumerate(case["claims"])
    ]

    for c in claims:
        types[c["fields"]["statement_type"]["value"]] += 1
        p = c["fields"]["polarity"]["value"]
        if p is not None:
            polarity[p] += 1

        for f, spans in c["source_span"].items():
            if spans["status"] == "missing":
                missing.append((c["claim_id"], f))

            for span in spans["candidates"]:
                assert case["evidence"][
                    span["start"]:span["end"]
                ] == span["quote"]

    gold.append({
        **{k:v for k,v in case.items() if k != "claims"},
        "schema_version": "compact_v2.2",
        "gold_status": "constructed_reference",
        "claims": claims
    })

    evidence.append({
        k: v for k, v in case.items() if k != "claims"
    })

def save_jsonl(path, rows):
    path.write_text("".join(
        json.dumps(r, ensure_ascii=False) + "\n"
        for r in rows
    ))

assert len(gold) == 24
assert sum(types.values()) == 34
assert set(types) == set(FIELDS["statement_type"]["enum"])

save_jsonl(ROOT/"data/gold/standard_claims.jsonl", gold)
save_jsonl(ROOT/"data/D0_template/evidence.jsonl", evidence)

report = {
    "evidence_count": len(gold),
    "claim_count": sum(types.values()),
    "statement_types": dict(types),
    "polarity_distribution": dict(sorted(polarity.items())),
    "missing_polarity_levels": sorted(
        set(FIELDS["polarity"]["enum"]) - set(polarity)
    ),
    "missing_source_candidates": missing,
    "status": "PASS_WITH_REVIEW" if missing else "PASS",
    "note": "Candidate source offsets are not verified semantic bindings."
}

(ROOT/"reports/02_gold_audit.json").write_text(
    json.dumps(report, indent=2) + "\n"
)

print("Evidence:", len(gold))
print("Gold Claims:", sum(types.values()))
print("Types:", dict(types))
print("Polarity:", dict(sorted(polarity.items())))
print("Missing polarity levels:", report["missing_polarity_levels"])
print("Missing source candidates:", len(missing))
for item in missing[:15]:
    print("REVIEW:", *item)
print("Gold construction:", report["status"])
