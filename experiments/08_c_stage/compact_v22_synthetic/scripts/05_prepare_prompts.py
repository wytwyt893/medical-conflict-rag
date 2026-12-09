import json
import os
import re
from pathlib import Path
from collections import Counter

ROOT = Path(os.environ["EXP"])
CFG = ROOT/"configs"

def load(name):
    return json.loads((CFG/name).read_text())

S = load("schema_v22.json")
M = load("field_matrix_v1.json")
R = load("classification_rules.json")

def pretty(x):
    return json.dumps(x,ensure_ascii=False,indent=2)

# Extraction prompt: P2
# Category definitions + six questions + semantic Mask.
extraction = """
You are an evidence-level semantic claim extractor.

Extract atomic propositions from the supplied Evidence only.
Do not answer a medical question or use external knowledge.

Each claim must express one indivisible semantic relation
with its applicable conditions, subject, predicate and object.

CLAIM SEGMENTATION:
- Adapt the number of claims to the actual evidence.
- Split independent outcomes, conditions and propositions.
- Split propositions with different statement categories.
- Do not split one proposition merely because it contains
  multiple quantitative or statistical attributes.
- Combine information across sentences when it belongs
  to the same proposition.
- Preserve shared conditions in every applicable claim.
- Do not invent missing claims or fields.

CLASSIFICATION:
Assign exactly one statement_type to each claim.
Use the following definitions and diagnostic questions:
"""

for t,r in R["categories"].items():
    extraction += (
        f"\n{t}: {r['definition']}\n"
        f"Diagnostic question: {r['question']}\n"
    )

extraction += "\nBOUNDARY RULES:\n"
extraction += "\n".join(
    "- "+x for x in R["boundary_rules"]
)

extraction += """

SEMANTIC MASK:
Mentally distinguish a restriction modifier from the
central proposition.

A treatment result restricted to older patients is
still a result.

A recommendation restricted to older patients is
still a recommendation.

Only classify a proposition as condition when its
central relation defines scope, eligibility,
prerequisites or restrictions.

Never remove restrictions from the final output.
Do not output your reasoning process.

FIELD SPECIFICATIONS:
"""

extraction += pretty(S["semantic_fields"])

extraction += "\n\nFIELD APPLICABILITY MATRIX:\n"
extraction += pretty(M["fields"])

extraction += """

R means required for completeness.
C means conditional on source content.
N means normally not applicable.

The matrix does not justify inventing values.
Missing fields do not invalidate an otherwise useful claim.

FIELD CONTENT RULES:
- Preserve guideline organization, year and version.
- Preserve population attributes and restriction logic.
- Preserve dose, duration, comparator and outcome identity.
- Predicate normalization is permitted only when meaning,
  negation, intensity and uncertainty are preserved.
- Preserve numbers, units, confidence intervals and p-values.
- Statistical nonsignificance does not imply no effect.
- Do not confuse uncertain direction with neutral direction.

POLARITY:
Use only integers 0, 2, 4, 5, 6, 8, 10.

For result:
0: explicitly complete suppression or elimination
2: ordinary decrease or inhibition
4: explicitly slight decrease
5: explicitly unchanged or neutral
6: explicitly slight increase
8: ordinary increase or promotion
10: explicitly complete promotion or activation

For recommendation:
0: explicit prohibition
2: not recommended or advised against
4: explicitly leaning against
5: explicitly neutral position
6: may be considered
8: recommended or advised
10: strongly recommended

Do not infer intensity from statistical significance,
numerical magnitude or clinical desirability alone.
Use ordinary levels 2 or 8 when intensity is unspecified.
For other statement types, assign polarity only when
its semantic direction is supported.

FIELD STATES:
observed: supported value extracted from the evidence
not_reported: applicable information is absent
not_applicable: field does not apply
uncertain: evidence does not support a definite value

Declare every semantic field.
For non-observed states, use null as the value.

SOURCE GROUNDING:
Every observed field must cite exact evidence substrings.
Multiple source quotations are allowed.
Include enough context to resolve repeated phrases,
cross-sentence references and condition binding.

Do not generate character offsets or provenance IDs.
Python will assign them.

OUTPUT:
Return exactly one JSON object with a claims array.
Each claim must contain fields and source_span.
Return no Markdown or explanatory text.
"""

example = {
    "claims":[{
        "fields":{
            f:{
                "state":"not_reported",
                "value":None
            }
            for f in S["semantic_fields"]
        },
        "source_span":{}
    }]
}

example["claims"][0]["fields"]["statement_type"] = {
    "state":"observed",
    "value":"result"
}
example["claims"][0]["fields"]["subject"] = {
    "state":"observed",
    "value":"Drug A"
}
example["claims"][0]["source_span"] = {
    "statement_type":["Drug A reduced biomarker X"],
    "subject":["Drug A"]
}

extraction += (
    "\nIllustrative output FORMAT only "
    "(not a complete extraction):\n"
    +pretty(example)
)

synthesis = """
Rewrite the supplied synthetic medical Evidence into
natural English medical prose.

Preserve every supplied reference proposition.
Preserve all populations, restrictions, interventions,
comparators, outcomes, numbers, units, statistical
status, guideline identities and versions.

Preserve polarity, intensity, negation and uncertainty.

You may change sentence order, wording, syntax,
coreference and discourse structure.

Do not add independent propositions.
Do not remove propositions.
Do not change medical meaning.
Do not add external medical knowledge.

Return exactly:
{"evidence": "rewritten evidence"}

These are fictional controlled experimental examples,
not clinical recommendations.
"""

audit = """
Audit the extracted claims against the supplied Evidence
and constructed reference claims.

Do not assume the reference is necessarily exhaustive
or semantically flawless.

Check:
1. Atomicity and claim segmentation.
2. Statement category and classification boundary.
3. Subject, predicate and object identity.
4. Population, restriction and comparator binding.
5. Polarity direction and intensity.
6. Quantitative values, units and statistical meaning.
7. Source support and cross-sentence references.
8. Missing, duplicated or invented propositions.

Accept genuine semantic equivalence even when the
surface wording differs.

For each disputed field or proposition, assign:
correct, incorrect, partial, uncertain, not_applicable.

Provide exact evidence quotations supporting each decision.
Distinguish reference defects from extraction defects.
Do not treat model agreement as human-verified Gold.

Return structured JSON only.
"""

P = ROOT/"prompts"

for name,text in [
    ("extraction_p2.txt",extraction),
    ("synthesis.txt",synthesis),
    ("semantic_audit.txt",audit)
]:
    (P/name).write_text(text.strip()+"\n")

# Static Gold audit
rows = [
    json.loads(x)
    for x in (
        ROOT/"data/gold/standard_claims.jsonl"
    ).read_text().splitlines()
    if x.strip()
]

issues = []
counts = Counter()
review = []

for r in rows:
    for c in r["claims"]:
        counts["claims"] += 1
        fs = c["fields"]

        if set(fs) != set(S["semantic_fields"]):
            issues.append(
                (c["claim_id"],"field_set")
            )

        for f,x in fs.items():
            st,v = x["state"],x["value"]

            if st not in S["model_states"]:
                issues.append(
                    (c["claim_id"],f,"state")
                )

            if st == "observed":
                counts["observed"] += 1

                if v is None:
                    issues.append(
                        (c["claim_id"],f,"null_observed")
                    )

                spans = c["source_span"].get(
                    f,{}
                ).get("candidates",[])

                if not spans:
                    issues.append(
                        (c["claim_id"],f,"missing_source")
                    )

                for z in spans:
                    if r["evidence"][
                        z["start"]:z["end"]
                    ] != z["quote"]:
                        issues.append(
                            (c["claim_id"],f,"offset")
                        )

            elif v is not None:
                issues.append(
                    (c["claim_id"],f,"nonobserved_value")
                )

    if r["group"] in {
        "cross_sentence",
        "population_binding",
        "dose_binding",
        "negation_uncertainty",
        "graded_polarity"
    }:
        review.append({
            "evidence_id":r["evidence_id"],
            "group":r["group"],
            "reason":"semantic_boundary_review"
        })

report = {
    "evidence_count":len(rows),
    "counts":dict(counts),
    "static_issues":issues,
    "semantic_review":review,
    "semantic_gold_verified":False
}

(ROOT/"reports/05_gold_preflight.json").write_text(
    pretty(report)+"\n"
)

print("Prompts created: 3")
print("Extraction strategy: P2")
print("Classification questions:",len(R["categories"]))
print("Matrix cells:",len(M["fields"])*6)
print("Gold Evidence:",len(rows))
print("Gold Claims:",counts["claims"])
print("Static Gold issues:",len(issues))
print("Semantic review cases:",len(review))

assert not issues, issues
print("CPU preflight: PASS")
