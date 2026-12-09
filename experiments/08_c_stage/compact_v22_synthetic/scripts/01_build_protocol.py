import json
import os
from pathlib import Path

ROOT = Path(os.environ["EXP"])
CFG = ROOT / "configs"

def save(name, data):
    p = CFG / name
    if p.exists():
        old = json.loads(p.read_text())
        if old != data:
            raise RuntimeError(f"Refusing to overwrite changed config: {p}")
    else:
        p.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        )

TYPES = [
    "result", "recommendation", "definition",
    "condition", "method", "background"
]

FIELDS = {
    "statement_type": {
        "type": "string",
        "enum": TYPES,
        "description": "Exactly one semantic category."
    },
    "population": {
        "type": "string",
        "description": "Complete population and identity attributes."
    },
    "restriction": {
        "type": "string",
        "description": "Preserve explicit restrictions, dose, duration and logical qualifiers."
    },
    "subject": {
        "type": "string",
        "description": "Complete subject including identity, organization, year and version."
    },
    "predicate": {
        "type": "string",
        "description": "One atomic relation. Limited normalization without semantic change."
    },
    "object": {
        "type": "string",
        "description": "Complete relation target including relevant identity attributes."
    },
    "polarity": {
        "type": "integer",
        "enum": [0, 2, 4, 5, 6, 8, 10],
        "description": "Ordinal semantic direction and explicitly expressed intensity."
    },
    "comparator": {
        "type": "string",
        "description": "Explicit comparison reference."
    },
    "effect_direction": {
        "type": "string",
        "enum": [
            "higher", "lower", "unchanged",
            "mixed", "no_effect_reported"
        ]
    },
    "statistical_status": {
        "type": "string",
        "enum": [
            "significant", "nonsignificant",
            "mixed", "descriptive"
        ]
    },
    "quantitative_result": {
        "type": "string",
        "description": "Preserve values, units, intervals and statistical quantities."
    }
}

schema = {
    "schema_version": "compact_v2.2",
    "semantic_fields": FIELDS,
    "provenance_fields": {
        "claim_id": "python",
        "evidence_id": "python",
        "chunk_id": "python",
        "document_id": "python",
        "source_span": "model_quote_python_offset"
    },
    "model_states": [
        "observed", "not_reported",
        "not_applicable", "uncertain"
    ],
    "audit_states": [
        "undeclared", "extraction_failed"
    ],
    "retention": {
        "min_valid_content_fields": 1,
        "excluded_content_fields": ["statement_type"],
        "reject_on_missing_field": False,
        "mask_invalid_fields": True,
        "preserve_original_evidence": True
    },
    "atomicity": {
        "adaptive_claim_count": True,
        "single_statement_type": True,
        "one_atomic_semantic_relation": True
    },
    "polarity_levels": {
        "0": "strong_negative",
        "2": "negative",
        "4": "weak_negative",
        "5": "neutral",
        "6": "weak_positive",
        "8": "positive",
        "10": "strong_positive"
    },
    "polarity_rules": [
        "Use 2 or 8 for ordinary directional expressions.",
        "Do not infer intensity from statistical significance.",
        "Do not equate uncertainty with neutrality.",
        "Preserve explicitly stated direction and intensity."
    ]
}

save("schema_v22.json", schema)

# R = required for completeness
# C = conditional on source content
# N = normally not applicable
# These are NOT whole-claim rejection rules.

rows = {
    "statement_type":     "RRRRRR",
    "population":         "CCCCCC",
    "restriction":        "CCCCCC",
    "subject":            "RRRRRR",
    "predicate":          "RRRRRR",
    "object":             "RRRRRR",
    "polarity":           "RRCCCC",
    "comparator":         "CCNNCN",
    "effect_direction":   "CNNNNN",
    "statistical_status": "CNNNCN",
    "quantitative_result":"CCCCCC"
}

matrix = {
    "schema_version": "compact_v2.2",
    "matrix_version": "v1",
    "purpose": "completeness_only",
    "reject_claim_on_missing": False,
    "legend": {
        "R": "required",
        "C": "conditional",
        "N": "normally_not_applicable"
    },
    "statement_types": TYPES,
    "fields": {
        f: dict(zip(TYPES, values))
        for f, values in rows.items()
    },
    "condition_rule":
        "Require an explicit scope or restriction relation, "
        "not necessarily nonempty population and restriction fields.",
    "polarity_rule":
        "Required declaration does not force a numeric value "
        "when the source is genuinely uncertain."
}

assert set(rows) == set(FIELDS)
assert all(len(v) == len(TYPES) for v in rows.values())

save("field_matrix_v1.json", matrix)

rules = {
    "version": "classification_v1",
    "categories": {
        "result": {
            "definition":
                "Effect, change, mechanism or explicitly reported finding.",
            "question":
                "What effect, change or finding is reported?"
        },
        "recommendation": {
            "definition":
                "Recommendation, opposition or advice about an action.",
            "question":
                "What action is recommended or discouraged?"
        },
        "definition": {
            "definition":
                "Concept definition or explicit diagnostic criterion.",
            "question":
                "What is the concept and how is it defined?"
        },
        "condition": {
            "definition":
                "The central proposition defines scope, eligibility, "
                "prerequisites or restrictions.",
            "question":
                "What is the scope or condition of applicability?"
        },
        "method": {
            "definition":
                "How a study, examination or operation is performed.",
            "question":
                "How is the procedure performed?"
        },
        "background": {
            "definition":
                "General fact, attribute, membership or background association.",
            "question":
                "What general fact is stated?"
        }
    },
    "boundary_rules": [
        "Explicit findings and mechanisms belong to result.",
        "General background associations belong to background.",
        "Polarity alone does not determine statement_type.",
        "A result with a restriction remains result.",
        "A recommendation with a restriction remains recommendation.",
        "Condition requires scope restriction as the central proposition.",
        "Split independent propositions into separate claims.",
        "Preserve shared conditions for each applicable claim."
    ],
    "semantic_mask": {
        "enabled": True,
        "actual_input_masking": False,
        "extra_model_calls": False,
        "instruction":
            "Mentally distinguish a scope modifier from the central "
            "proposition. Never remove restrictions from the final claim."
    },
    "decision_order": "not_frozen"
}

save("classification_rules.json", rules)

print("Schema version:", schema["schema_version"])
print("Semantic fields:", len(FIELDS))
print("Provenance fields:", len(schema["provenance_fields"]))
print("Statement types:", len(TYPES))
print("Matrix cells:", len(FIELDS) * len(TYPES))
print("Polarity levels:", FIELDS["polarity"]["enum"])
print("Minimum valid content fields: 1")
print("Protocol validation: PASS")
