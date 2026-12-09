import json
import re
import copy
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import importlib.util

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "base_eval", ROOT/"scripts/03_evaluate.py"
)
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

SCHEMA = B.SCHEMA
FIELDS = B.FIELDS
TYPES = B.TYPES
MATRIX = json.loads(
    (ROOT/"configs/field_matrix_v1.json").read_text()
)
RULES = json.loads(
    (ROOT/"configs/classification_rules.json").read_text()
)

STATES = set(SCHEMA["model_states"])
AUDIT_STATES = set(SCHEMA["audit_states"])

CONTENT = [
    f for f in FIELDS
    if f not in ("statement_type", "polarity")
]

CORE = ["subject", "predicate", "object"]
CONFLICT_TYPES = {"result", "recommendation"}

assert set(MATRIX["fields"]) == set(FIELDS)
assert set(RULES["categories"]) == set(TYPES)

def ratio(n,d):
    return B.ratio(n,d)

def state(c,f):
    r = c.get("fields",{}).get(f)
    if not isinstance(r,dict):
        return "undeclared"
    return r.get("state","undeclared")

def audit_claim(raw,evidence,eid,cid,did,index):
    if not isinstance(raw,dict):
        raw = {}

    fields = raw.get("fields",{})
    if not isinstance(fields,dict):
        fields = {}

    spans = raw.get("source_span",{})
    if not isinstance(spans,dict):
        spans = {}

    out = {
        "claim_id":f"{eid}_P{index+1:03d}",
        "evidence_id":eid,
        "chunk_id":cid,
        "document_id":did,
        "fields":{},
        "source_span":{},
        "audit":{}
    }

    for f in FIELDS:
        r = fields.get(f)
        reason = None

        if f not in fields:
            s,v = "undeclared",None
            reason = "missing_key"

        elif not isinstance(r,dict):
            s,v = "extraction_failed",None
            reason = "invalid_field_record"

        else:
            s = r.get("state")
            v = r.get("value")

            if s not in STATES:
                s,v = "extraction_failed",None
                reason = "invalid_model_state"

            elif s == "observed":
                if not B.valid_value(f,v):
                    s,v = "extraction_failed",None
                    reason = "invalid_value_or_enum"

                elif not B.source_ok(
                    {"source_span":spans},f,evidence
                ):
                    s,v = "extraction_failed",None
                    reason = "source_not_locatable"

            elif v is not None:
                s,v = "extraction_failed",None
                reason = "nonobserved_with_value"

        out["fields"][f] = {"state":s,"value":v}

        out["audit"][f] = {
            "reason":reason,
            "raw_state":state(raw,f)
                if isinstance(raw.get("fields"),dict)
                else "undeclared",
            "semantic_support":"not_verified"
                if s == "observed" else None
        }

        if s == "observed":
            rr = spans.get(f,[])
            if isinstance(rr,dict):
                rr = rr.get(
                    "candidates",rr.get("spans",[])
                )

            resolved = []
            for item in rr:
                q = item if isinstance(item,str) else item["quote"]

                if isinstance(item,dict) and \
                   item.get("start") is not None:
                    resolved.append({
                        "quote":q,
                        "start":item["start"],
                        "end":item["end"]
                    })
                else:
                    for m in re.finditer(
                        re.escape(q),evidence
                    ):
                        resolved.append({
                            "quote":q,
                            "start":m.start(),
                            "end":m.end()
                        })

            unique = {
                (x["start"],x["end"]):x
                for x in resolved
            }

            out["source_span"][f] = {
                "candidates":list(unique.values()),
                "binding_status":"not_verified"
            }

    valid = [
        f for f in CONTENT
        if B.value(out,f) is not None
    ]

    t = B.value(out,"statement_type")
    core = all(
        B.value(out,f) is not None for f in CORE
    )

    out["retained"] = bool(valid)
    out["valid_content_fields"] = len(valid)

    out["quality"] = (
        "empty" if not valid
        else "core_complete" if core and t in TYPES
        else "partial"
    )

    out["readiness"] = {
        "core_triple":core,
        "typed_core":core and t in TYPES,
        "conflict_feature_ready":
            core and t in CONFLICT_TYPES
            and B.value(out,"polarity") is not None,
        "population_present":
            B.value(out,"population") is not None,
        "restriction_present":
            B.value(out,"restriction") is not None
    }

    out["extra_field_keys"] = sorted(
        set(fields)-set(FIELDS)
    )

    return out

def numeric_tokens(v):
    if not isinstance(v,str):
        return []
    return re.findall(
        r"[-+]?\d+(?:\.\d+)?",v
    )

def evaluate(gold_rows,pred_rows):
    pmap = {r["evidence_id"]:r for r in pred_rows}
    if len(pmap) != len(pred_rows):
        raise ValueError("Duplicate evidence_id")

    gids = {r["evidence_id"] for r in gold_rows}
    if set(pmap)-gids:
        raise ValueError("Unexpected evidence_id")

    C = Counter()
    status = Counter()
    state_confusion = Counter()
    type_confusion = defaultdict(Counter)
    by_type = defaultdict(Counter)
    by_group = defaultdict(Counter)
    by_field = defaultdict(Counter)

    semantic_review = []
    audited_rows = []
    raw_rows = []

    for row in gold_rows:
        eid = row["evidence_id"]
        evidence = row["evidence"]
        gs = row["claims"]
        group = row.get("group","unknown")

        record = pmap.get(eid,{})
        parsed = record.get("parse_ok") is True
        raw = record.get("claims",[])

        if not parsed or not isinstance(raw,list):
            raw = []

        raw = [
            x if isinstance(x,dict) else {}
            for x in raw
        ]

        ps = [
            audit_claim(
                p,evidence,eid,
                row["chunk_id"],
                row["document_id"],i
            )
            for i,p in enumerate(raw)
        ]

        kept = [p for p in ps if p["retained"]]

        C["evidence"] += 1
        C["parsed"] += parsed
        C["pred_claims"] += len(ps)
        C["retained"] += len(kept)
        C["covered"] += bool(kept)

        by_group[group]["evidence"] += 1
        by_group[group]["gold"] += len(gs)
        by_group[group]["pred"] += len(ps)

        for p in ps:
            t = B.value(p,"statement_type")

            C["field_slots"] += len(FIELDS)
            C["quality_"+p["quality"]] += 1
            C["extra_fields"] += len(
                p["extra_field_keys"]
            )

            if t in TYPES:
                by_type[t]["pred"] += 1

            for f in FIELDS:
                s = state(p,f)
                status[s] += 1
                by_field[f][s] += 1

                if s != "undeclared":
                    C["declared"] += 1

                if s == "observed":
                    C["valid_observed"] += 1

                if s == "extraction_failed":
                    C["masked_fields"] += 1

                if t not in TYPES:
                    continue

                app = MATRIX["fields"][f][t]

                if app == "R":
                    C["required_slots"] += 1
                    by_type[t]["required_slots"] += 1

                    if s in STATES:
                        C["required_declared"] += 1
                        by_type[t]["required_declared"] += 1

                    # Polarity requires a declaration;
                    # uncertainty may legitimately be null.
                    complete = (
                        s == "observed"
                        or (
                            f == "polarity"
                            and s in {
                                "uncertain",
                                "not_applicable"
                            }
                        )
                    )

                    C["required_complete"] += complete
                    by_type[t]["required_complete"] += complete

                elif app == "N":
                    C["normally_na_slots"] += 1
                    C["normally_na_observed"] += (
                        s == "observed"
                    )

            if p["retained"]:
                C["core_ready"] += p["readiness"]["typed_core"]

                if t in CONFLICT_TYPES:
                    C["conflict_type_retained"] += 1
                    C["conflict_ready"] += (
                        p["readiness"]["conflict_feature_ready"]
                    )

        # Matching uses audited predictions.
        # Invalid fields cannot earn semantic match credit.
        pairs = B.match(gs,ps)

        gi = {i for i,j in pairs}
        pj = {j for i,j in pairs}

        by_group[group]["matched"] += len(pairs)

        for i,g in enumerate(gs):
            gt = B.value(g,"statement_type")
            by_type[gt]["gold"] += 1

            if i not in gi:
                type_confusion[gt]["UNMATCHED"] += 1

                semantic_review.append({
                    "evidence_id":eid,
                    "reason":"unmatched_gold",
                    "gold_index":i
                })

        for j,p in enumerate(ps):
            if j not in pj:
                semantic_review.append({
                    "evidence_id":eid,
                    "reason":"unmatched_prediction",
                    "pred_index":j
                })

        for i,j in pairs:
            g,p = gs[i],ps[j]
            gt = B.value(g,"statement_type")
            pt = B.value(p,"statement_type")

            type_confusion[gt][pt or "INVALID"] += 1

            C["matched"] += 1
            C["type_correct"] += gt == pt
            by_group[group]["type_correct"] += gt == pt

            if gt != pt:
                semantic_review.append({
                    "evidence_id":eid,
                    "reason":"classification_boundary",
                    "gold_index":i,
                    "pred_index":j,
                    "gold_type":gt,
                    "pred_type":pt
                })

            for f in FIELDS:
                a,b = B.value(g,f),B.value(p,f)
                sa,sb = state(g,f),state(p,f)

                state_confusion[f"{sa}->{sb}"] += 1
                C["matched_state_slots"] += 1
                C["matched_state_correct"] += sa == sb

                if a is not None:
                    C["matched_gold_observed"] += 1

                    if b is None:
                        C["matched_missing"] += 1

                    elif B.equal(a,b,f):
                        C["matched_correct"] += 1

                    else:
                        C["matched_value_disagreement"] += 1

                elif b is not None:
                    C["matched_extra_observed"] += 1

                if a is not None and b is not None \
                   and not B.equal(a,b,f):

                    semantic_review.append({
                        "evidence_id":eid,
                        "reason":"field_value_disagreement",
                        "gold_index":i,
                        "pred_index":j,
                        "field":f,
                        "gold":a,
                        "pred":b
                    })

                if f in {
                    "subject","object","population",
                    "restriction","quantitative_result"
                } and numeric_tokens(a):

                    C["numeric_attribute_slots"] += 1

                    C["numeric_attribute_exact"] += (
                        Counter(numeric_tokens(a))
                        == Counter(numeric_tokens(b))
                    )

        audited_rows.append({
            "evidence_id":eid,
            "parse_ok":parsed,
            "claims":ps,
            "retained_claims":kept
        })

        raw_rows.append({
            "evidence_id":eid,
            "parse_ok":parsed,
            "claims":raw
        })

    # End-to-end conditional recall:
    # include unmatched Gold claims in denominator.
    conditional_gold = 0
    conditional_correct = 0

    amap = {
        r["evidence_id"]:r for r in audited_rows
    }

    for row in gold_rows:
        gs = row["claims"]
        ps = amap[row["evidence_id"]]["claims"]
        mapping = dict(B.match(gs,ps))

        for i,g in enumerate(gs):
            t = B.value(g,"statement_type")

            for f in FIELDS:
                a = B.value(g,f)

                if MATRIX["fields"][f][t] != "C":
                    continue
                if a is None:
                    continue

                conditional_gold += 1

                if i in mapping:
                    p = ps[mapping[i]]
                    conditional_correct += B.equal(
                        a,B.value(p,f),f
                    )

    base = B.evaluate(gold_rows,audited_rows)

    report = {
        "schema_version":SCHEMA["schema_version"],
        "matrix_version":MATRIX["matrix_version"],
        "classification_version":RULES["version"],

        "E0_format":{
            "json_parse_rate":
                ratio(C["parsed"],C["evidence"]),
            "field_declaration_rate":
                ratio(C["declared"],C["field_slots"]),
            "field_state_counts":dict(status),
            "extra_fields":C["extra_fields"]
        },

        "E1_retention":{
            "evidence_coverage":
                ratio(C["covered"],C["evidence"]),
            "claim_retention":
                ratio(C["retained"],C["pred_claims"]),
            "masked_fields":C["masked_fields"],
            "quality_counts":{
                k:C["quality_"+k]
                for k in [
                    "empty","partial","core_complete"
                ]
            }
        },

        "E2_field_quality":{
            "required_declaration_rate":
                ratio(
                    C["required_declared"],
                    C["required_slots"]
                ),
            "required_completeness":
                ratio(
                    C["required_complete"],
                    C["required_slots"]
                ),
            "conditional_field_recall_proxy":
                ratio(
                    conditional_correct,
                    conditional_gold
                ),
            "normally_na_observed_rate":
                ratio(
                    C["normally_na_observed"],
                    C["normally_na_slots"]
                ),
            "matched_state_accuracy":
                ratio(
                    C["matched_state_correct"],
                    C["matched_state_slots"]
                ),
            "state_confusion":dict(state_confusion),
            "numeric_attribute_match_proxy":
                ratio(
                    C["numeric_attribute_exact"],
                    C["numeric_attribute_slots"]
                ),
            "by_field":{
                k:dict(v)
                for k,v in by_field.items()
            },
            "by_type":{
                k:{
                    **dict(v),
                    "required_completeness":
                        ratio(
                            v["required_complete"],
                            v["required_slots"]
                        )
                }
                for k,v in by_type.items()
            }
        },

        "E3_claim_quality":{
            "claim_match_proxy":
                base["claim_match_proxy"],
            "field_match_proxy":
                base["field_match_proxy"],
            "type_accuracy_matched":
                base["type_accuracy_matched"],
            "type_macro_f1":
                base["type_macro_f1"],
            "type_confusion":{
                k:dict(v)
                for k,v in type_confusion.items()
            },
            "polarity_exact":
                base["polarity_exact_end_to_end"],
            "polarity_direction":
                base["polarity_direction_end_to_end"],
            "polarity_adjacent":
                base["polarity_adjacent_end_to_end"],
            "by_group":{
                k:{
                    **dict(v),
                    "claim_match_proxy":
                        B.prf(
                            v["matched"],
                            v["pred"],
                            v["gold"]
                        )
                }
                for k,v in by_group.items()
            }
        },

        "E4_downstream_readiness":{
            "typed_core_ready":
                ratio(C["core_ready"],C["retained"]),
            "conflict_feature_ready":
                ratio(
                    C["conflict_ready"],
                    C["conflict_type_retained"]
                ),
            "note":
                "Structural readiness only; "
                "not semantic correctness or Stage 2 accuracy."
        },

        "counts":dict(C),
        "semantic_review_count":len(semantic_review),

        "limitations":[
            "Source locatability is not semantic entailment.",
            "Normally-not-applicable observations are flags, not automatic errors.",
            "Gold matching uses limited normalization.",
            "Atomicity and open semantic equivalence require further review.",
            "Numeric attribute matching is a proxy, not full unit or binding validation."
        ]
    }

    return report,audited_rows,semantic_review,base

def self_test():
    gs = B.readl(
        ROOT/"data/gold/standard_claims.jsonl"
    )

    ps = copy.deepcopy(gs)
    for r in ps:
        r["parse_ok"] = True

    r,a,q,b = evaluate(gs,ps)

    assert r["E1_retention"]["claim_retention"]["value"] == 1
    assert r["E3_claim_quality"]["claim_match_proxy"]["f1"]["value"] == 1
    assert r["E2_field_quality"]["matched_state_accuracy"]["value"] == 1
    print("PASS: perfect reference round-trip")

    # Missing required fields must not reject partial claims.
    p = copy.deepcopy(ps)
    c = p[0]["claims"][0]
    del c["fields"]["object"]

    r,a,q,b = evaluate(gs,p)

    assert a[0]["claims"][0]["retained"]
    assert a[0]["claims"][0]["quality"] == "partial"
    assert state(a[0]["claims"][0],"object") == "undeclared"
    print("PASS: missing required field retained")

    # Invalid enum is masked independently.
    p = copy.deepcopy(ps)
    p[0]["claims"][0]["fields"]["polarity"]["value"] = 99

    r,a,q,b = evaluate(gs,p)

    assert state(a[0]["claims"][0],"polarity") == "extraction_failed"
    assert a[0]["claims"][0]["retained"]
    print("PASS: invalid enum independently masked")

    # Unsupported source is masked.
    p = copy.deepcopy(ps)
    p[0]["claims"][0]["source_span"]["subject"] = [
        "nonexistent source phrase"
    ]

    r,a,q,b = evaluate(gs,p)

    assert state(a[0]["claims"][0],"subject") == "extraction_failed"
    assert a[0]["claims"][0]["retained"]
    print("PASS: unsupported source independently masked")

    # A type-only claim is not substantive.
    p = copy.deepcopy(ps)
    c = p[0]["claims"][0]
    c["fields"] = {
        "statement_type":c["fields"]["statement_type"]
    }

    r,a,q,b = evaluate(gs,p)

    assert not a[0]["claims"][0]["retained"]
    print("PASS: type-only claim rejected")

    # Invalid type must not reject valid content.
    p = copy.deepcopy(ps)
    p[0]["claims"][0]["fields"]["statement_type"]["value"] = "invalid"

    r,a,q,b = evaluate(gs,p)

    assert a[0]["claims"][0]["retained"]
    assert not a[0]["claims"][0]["readiness"]["typed_core"]
    print("PASS: invalid type preserves content")

    # Uncertainty is not neutrality.
    p = copy.deepcopy(ps)
    c = p[21]["claims"][0]

    assert c["fields"]["polarity"]["state"] == "uncertain"

    r,a,q,b = evaluate(gs,p)

    assert state(a[21]["claims"][0],"polarity") == "uncertain"
    print("PASS: uncertainty preserved")

    # Classification boundary must remain visible.
    p = copy.deepcopy(ps)
    p[0]["claims"][0]["fields"]["statement_type"]["value"] = "background"

    r,a,q,b = evaluate(gs,p)

    assert r["E3_claim_quality"]["type_confusion"]["result"]["background"] == 1
    print("PASS: classification confusion recorded")

    # Conditional recall must include missing claims.
    p = copy.deepcopy(ps)
    p[0]["claims"] = []

    r,a,q,b = evaluate(gs,p)

    assert r["E2_field_quality"]["conditional_field_recall_proxy"]["value"] < 1
    print("PASS: end-to-end conditional recall")

    # Failed JSON must not deliver claims.
    p = copy.deepcopy(ps)
    p[0]["parse_ok"] = False

    r,a,q,b = evaluate(gs,p)

    assert not a[0]["retained_claims"]
    print("PASS: parse failure handled")

    print("ALL 10 PROTOCOL TESTS PASSED")

def save_jsonl(path,rows):
    path.write_text("".join(
        json.dumps(x,ensure_ascii=False)+"\n"
        for x in rows
    ))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--gold")
    ap.add_argument("--pred")
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.self_test:
        self_test()
    else:
        out = Path(args.out)
        out.mkdir(parents=True,exist_ok=True)

        report,audited,review,base = evaluate(
            B.readl(args.gold),
            B.readl(args.pred)
        )

        for name,data in [
            ("protocol_report.json",report),
            ("base_report.json",base)
        ]:
            (out/name).write_text(
                json.dumps(
                    data,ensure_ascii=False,indent=2
                )+"\n"
            )

        save_jsonl(
            out/"audited_claims.jsonl",audited
        )
        save_jsonl(
            out/"semantic_review.jsonl",review
        )

        print("Protocol audit completed")
        print("Semantic review items:",len(review))
