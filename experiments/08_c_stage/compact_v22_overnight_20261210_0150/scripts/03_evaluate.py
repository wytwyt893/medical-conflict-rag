import json
import re
import argparse
from pathlib import Path
from collections import Counter
from functools import lru_cache
from fractions import Fraction

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads(
    (ROOT / "configs/schema_v22.json").read_text()
)
FIELDS = list(SCHEMA["semantic_fields"])
TYPES = SCHEMA["semantic_fields"]["statement_type"]["enum"]
LEVELS = [0, 2, 4, 5, 6, 8, 10]

# Deliberately limited normalization.
# Never remove negation, intensity or uncertainty.
ALIASES = {
    "reduced": "decrease",
    "decreased": "decrease",
    "lowered": "decrease",
    "increased": "increase",
    "raised": "increase",
    "recommends": "recommend",
    "advises": "recommend",
    "does not recommend": "recommend_against",
    "advises against": "recommend_against",
    "did not change": "unchanged",
    "left unchanged": "unchanged",
    "remained unchanged": "unchanged",
    "slightly reduced": "slightly decrease",
    "slightly decreased": "slightly decrease",
    "slightly increased": "slightly increase",
    "strongly recommends": "strongly recommend",
}

def readl(path):
    return [
        json.loads(x)
        for x in Path(path).read_text().splitlines()
        if x.strip()
    ]

def norm(v, field):
    if v is None or not isinstance(v, str):
        return v
    v = re.sub(r"\s+", " ", v.strip().lower())
    v = v.rstrip(".")
    if field == "predicate":
        v = ALIASES.get(v, v)
    return v

def value(c, f):
    r = c.get("fields", {}).get(f, {})
    if not isinstance(r, dict):
        return None
    if r.get("state") != "observed":
        return None
    v = r.get("value")
    return None if v == "" else v

def valid_value(f, v):
    spec = SCHEMA["semantic_fields"][f]
    if spec["type"] == "integer":
        if type(v) is not int:
            return False
    elif not isinstance(v, str) or not v.strip():
        return False
    return "enum" not in spec or v in spec["enum"]

def equal(a, b, f):
    return (
        a is not None and b is not None
        and valid_value(f, a)
        and valid_value(f, b)
        and norm(a, f) == norm(b, f)
    )

def ratio(n, d):
    return {
        "num": n,
        "den": d,
        "value": round(n / d, 6) if d else None
    }

def prf(tp, pred, gold):
    return {
        "precision": ratio(tp, pred),
        "recall": ratio(tp, gold),
        "f1": ratio(2 * tp, pred + gold)
    }

def source_ok(c, f, evidence):
    r = c.get("source_span", {}).get(f, [])
    if isinstance(r, dict):
        r = r.get("candidates", r.get("spans", []))
    if not isinstance(r, list) or not r:
        return False

    for span in r:
        if isinstance(span, str):
            if not span or span not in evidence:
                return False
        elif isinstance(span, dict):
            q = span.get("quote", "")
            s, e = span.get("start"), span.get("end")
            if not q or q not in evidence:
                return False
            if s is not None or e is not None:
                if type(s) is not int or type(e) is not int:
                    return False
                if not (0 <= s < e <= len(evidence)):
                    return False
                if evidence[s:e] != q:
                    return False
        else:
            return False
    return True

def retained(c, evidence):
    # Numeric polarity alone is not substantive content.
    return any(
        valid_value(f, value(c, f))
        and source_ok(c, f, evidence)
        for f in FIELDS
        if f not in ("statement_type", "polarity")
    )

def match_score(g, p):
    # Candidate identity requires exact/normalized subject,
    # predicate and object.
    # Classification is deliberately excluded.
    core = ["subject", "predicate", "object"]
    if not all(equal(value(g,f), value(p,f), f) for f in core):
        return None

    score = 10
    for f in [
        "population", "restriction", "comparator",
        "quantitative_result"
    ]:
        a, b = value(g,f), value(p,f)
        if a is not None and b is not None:
            score += 2 if equal(a,b,f) else -2

    return score

def match(gold, pred):
    # Exact maximum-cardinality, maximum-score assignment.
    # Complexity is exponential in Gold count, not prediction count.
    # Appropriate for the small controlled Smoke.
    if len(gold) > 16:
        raise ValueError("Gold count exceeds Smoke matcher capacity")

    @lru_cache(None)
    def solve(j, mask):
        if j == len(pred):
            return (0, 0, ())

        best = solve(j+1, mask)

        for i, g in enumerate(gold):
            if mask & (1 << i):
                continue
            score = match_score(g, pred[j])
            if score is None:
                continue

            n, s, pairs = solve(j+1, mask | (1 << i))
            candidate = (n+1, s+score, ((i,j),)+pairs)
            if candidate[:2] > best[:2]:
                best = candidate

        return best

    return list(solve(0,0)[2])

def direction(v):
    if v not in LEVELS:
        return None
    return -1 if v < 5 else 1 if v > 5 else 0

def evaluate(gold_rows, pred_rows):
    pmap = {r["evidence_id"]: r for r in pred_rows}
    if len(pmap) != len(pred_rows):
        raise ValueError("Duplicate prediction evidence_id")

    gids = {r["evidence_id"] for r in gold_rows}
    if set(pmap) - gids:
        raise ValueError("Unexpected prediction evidence_id")

    cnt = Counter()
    fs = {f: Counter() for f in FIELDS}
    cls = {t: Counter() for t in TYPES}
    details = []

    for row in gold_rows:
        eid = row["evidence_id"]
        evidence = row["evidence"]
        gs = row["claims"]
        record = pmap.get(eid, {})
        ps = record.get("claims", [])
        if not isinstance(ps, list):
            ps = []

        parsed = record.get("parse_ok", False) is True
        cnt["evidence"] += 1
        cnt["parsed"] += parsed
        cnt["gold"] += len(gs)
        cnt["pred"] += len(ps)

        kept = [p for p in ps if retained(p, evidence)]
        cnt["retained"] += len(kept)
        cnt["covered"] += bool(kept)

        pairs = match(gs, ps)
        cnt["matched"] += len(pairs)

        cnt["count_over"] += len(ps) > len(gs)
        cnt["count_under"] += len(ps) < len(gs)

        for g in gs:
            for f in FIELDS:
                fs[f]["gold"] += value(g,f) is not None

            gt = value(g,"statement_type")
            if gt in cls:
                cls[gt]["gold"] += 1

            if value(g,"polarity") in LEVELS:
                cnt["polarity_gold"] += 1

        for p in ps:
            for f in FIELDS:
                v = value(p,f)
                if v is not None:
                    fs[f]["pred"] += 1
                    cnt["source_total"] += 1
                    cnt["source_ok"] += source_ok(p,f,evidence)

            pt = value(p,"statement_type")
            if pt in cls:
                cls[pt]["pred"] += 1

        errors = []

        for i,j in pairs:
            g,p = gs[i],ps[j]

            for f in FIELDS:
                a,b = value(g,f),value(p,f)

                if equal(a,b,f):
                    fs[f]["correct"] += 1
                elif a is not None or b is not None:
                    errors.append({
                        "gold_index":i,
                        "pred_index":j,
                        "field":f,
                        "gold":a,
                        "pred":b
                    })

            gt = value(g,"statement_type")
            pt = value(p,"statement_type")

            if gt == pt and gt in cls:
                cnt["type_correct"] += 1
                cls[gt]["correct"] += 1

            a,b = value(g,"polarity"),value(p,"polarity")

            if a in LEVELS and b in LEVELS:
                cnt["polarity_matched"] += 1
                cnt["polarity_exact"] += a == b
                cnt["polarity_direction"] += (
                    direction(a) == direction(b)
                )
                cnt["polarity_adjacent"] += (
                    abs(LEVELS.index(a)-LEVELS.index(b)) <= 1
                )

        details.append({
            "evidence_id":eid,
            "gold_count":len(gs),
            "pred_count":len(ps),
            "retained_count":len(kept),
            "pairs":pairs,
            "unmatched_gold":[
                i for i in range(len(gs))
                if i not in {x[0] for x in pairs}
            ],
            "unmatched_pred":[
                j for j in range(len(ps))
                if j not in {x[1] for x in pairs}
            ],
            "field_mismatches":errors
        })

    totals = Counter()
    for x in fs.values():
        totals.update(x)

    class_scores = {
        t: prf(x["correct"],x["pred"],x["gold"])
        for t,x in cls.items()
    }
    supported = [
        Fraction(2*x["correct"], x["pred"]+x["gold"])
        for x in cls.values() if x["gold"]
    ]

    report = {
        "scoring_scope":
            "Deterministic normalized matching; not final semantic accuracy",
        "counts":dict(cnt),
        "json_parse_rate":ratio(cnt["parsed"],cnt["evidence"]),
        "coverage":ratio(cnt["covered"],cnt["evidence"]),
        "retention":ratio(cnt["retained"],cnt["pred"]),
        "claim_match_proxy":prf(
            cnt["matched"],cnt["pred"],cnt["gold"]
        ),
        "field_match_proxy":prf(
            totals["correct"],totals["pred"],totals["gold"]
        ),
        "fields":{
            f:prf(x["correct"],x["pred"],x["gold"])
            for f,x in fs.items()
        },
        "type_accuracy_matched":ratio(
            cnt["type_correct"],cnt["matched"]
        ),
        "type_macro_f1":(
            float(sum(supported)/len(supported))
            if supported else None
        ),
        "types":class_scores,
        "polarity_exact_end_to_end":ratio(
            cnt["polarity_exact"],cnt["polarity_gold"]
        ),
        "polarity_direction_end_to_end":ratio(
            cnt["polarity_direction"],cnt["polarity_gold"]
        ),
        "polarity_adjacent_end_to_end":ratio(
            cnt["polarity_adjacent"],cnt["polarity_gold"]
        ),
        "polarity_exact_matched":ratio(
            cnt["polarity_exact"],cnt["polarity_matched"]
        ),
        "source_locatability":ratio(
            cnt["source_ok"],cnt["source_total"]
        ),
        "claim_count_over_proxy":ratio(
            cnt["count_over"],cnt["evidence"]
        ),
        "claim_count_under_proxy":ratio(
            cnt["count_under"],cnt["evidence"]
        ),
        "details":details
    }
    return report

def self_test():
    import copy

    gs = readl(ROOT/"data/gold/standard_claims.jsonl")
    ps = copy.deepcopy(gs)

    for r in ps:
        r["parse_ok"] = True

    perfect = evaluate(gs,ps)
    assert perfect["claim_match_proxy"]["f1"]["value"] == 1
    assert perfect["field_match_proxy"]["f1"]["value"] == 1
    assert perfect["type_accuracy_matched"]["value"] == 1
    assert perfect["polarity_exact_end_to_end"]["value"] == 1
    print("PASS: perfect prediction")

    empty = evaluate(gs,[])
    assert empty["claim_match_proxy"]["recall"]["value"] == 0
    assert empty["coverage"]["value"] == 0
    print("PASS: empty prediction")

    dup = copy.deepcopy(ps)
    dup[0]["claims"].append(
        copy.deepcopy(dup[0]["claims"][0])
    )
    r = evaluate(gs,dup)
    assert r["counts"]["matched"] == 34
    assert r["counts"]["pred"] == 35
    print("PASS: duplicate claim penalty")

    wrong_type = copy.deepcopy(ps)
    wrong_type[0]["claims"][0]["fields"]["statement_type"]["value"] = "background"
    r = evaluate(gs,wrong_type)
    assert r["counts"]["matched"] == 34
    assert r["counts"]["type_correct"] == 33
    print("PASS: independent type scoring")

    synonym = copy.deepcopy(ps)
    synonym[0]["claims"][0]["fields"]["predicate"]["value"] = "decreased"
    r = evaluate(gs,synonym)
    assert r["counts"]["matched"] == 34
    print("PASS: limited synonym normalization")

    wrong_polarity = copy.deepcopy(ps)
    wrong_polarity[0]["claims"][0]["fields"]["polarity"]["value"] = 8
    r = evaluate(gs,wrong_polarity)
    assert r["counts"]["matched"] == 34
    assert r["polarity_direction_end_to_end"]["value"] < 1
    print("PASS: polarity reversal penalty")

    wrong_binding = copy.deepcopy(ps)
    cs = wrong_binding[16]["claims"]
    a = cs[0]["fields"]["quantitative_result"]
    b = cs[1]["fields"]["quantitative_result"]
    cs[0]["fields"]["quantitative_result"] = b
    cs[1]["fields"]["quantitative_result"] = a
    r = evaluate(gs,wrong_binding)
    assert r["fields"]["quantitative_result"]["recall"]["value"] < 1
    print("PASS: quantitative binding penalty")

    print("ALL 7 TESTS PASSED")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--gold")
    ap.add_argument("--pred")
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.self_test:
        self_test()
    else:
        report = evaluate(readl(args.gold),readl(args.pred))
        Path(args.out).write_text(
            json.dumps(report,ensure_ascii=False,indent=2)+"\n"
        )
        print(json.dumps({
            k:v for k,v in report.items()
            if k not in ("details","fields","types")
        },ensure_ascii=False,indent=2))
