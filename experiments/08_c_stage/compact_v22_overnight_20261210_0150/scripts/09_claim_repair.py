import copy
import re

RULES = ("R1", "R2", "R3", "R4")

TYPES = {
    "result", "recommendation", "definition",
    "condition", "method", "background"
}

# Conservative exact predicate mappings.
# No Gold labels are accessed by this module.
DIRECTION_MAP = {
    "reduced": ("lower", 2),
    "decreased": ("lower", 2),
    "lowered": ("lower", 2),
    "inhibited": ("lower", 2),
    "increased": ("higher", 8),
    "raised": ("higher", 8),
    "slightly decreased": ("lower", 4),
    "slightly reduced": ("lower", 4),
    "slightly increased": ("higher", 6),
    "completely inhibited": ("lower", 0),
    "completely suppressed": ("lower", 0),
    "did not change": ("unchanged", 5),
    "left unchanged": ("unchanged", 5),
    "remained unchanged": ("unchanged", 5),
}

RECOMMENDATION_MAP = {
    "prohibits": 0,
    "does not recommend": 2,
    "advises against": 2,
    "leans against": 4,
    "may be considered": 6,
    "may consider": 6,
    "recommends": 8,
    "strongly recommends": 10,
}

EXTRACTIVE_FIELDS = {
    "population", "restriction", "subject",
    "predicate", "object", "comparator",
    "quantitative_result"
}

def norm(x):
    return " ".join(str(x or "").lower().split())

def get_quotes(x):
    if isinstance(x, str):
        return [x]
    if isinstance(x, list):
        return [q for y in x for q in get_quotes(y)]
    if isinstance(x, dict):
        if isinstance(x.get("quote"), str):
            return [x["quote"]]
        return get_quotes(
            x.get("candidates", x.get("spans", []))
        )
    return []

def repair_claim(raw, evidence, enabled=RULES):
    c = copy.deepcopy(raw)
    events = []
    fs = c.get("fields", {})
    spans = c.get("source_span", {})

    if not isinstance(fs, dict):
        return c, events

    if not isinstance(spans, dict):
        return c, events

    c["source_span"] = spans

    def observed(f):
        x = fs.get(f, {})
        if isinstance(x, dict) and x.get("state") == "observed":
            return x.get("value")
        return None

    def exact_quotes(f):
        qs = get_quotes(spans.get(f))
        if qs and all(q and q in evidence for q in qs):
            return qs
        return []

    def set_field(rule, f, new):
        old = copy.deepcopy(fs.get(f))
        if old != new:
            fs[f] = new
            events.append({
                "rule": rule, "field": f,
                "kind": "value",
                "before": old, "after": new
            })

    def set_source(rule, f, qs):
        old = copy.deepcopy(spans.get(f))
        if old != qs:
            spans[f] = list(qs)
            events.append({
                "rule": rule, "field": f,
                "kind": "source_span",
                "before": old, "after": qs
            })

    # R1: unambiguous state repair.
    if "R1" in enabled:
        x = fs.get("statement_type", {})
        if isinstance(x, dict):
            s, v = x.get("state"), x.get("value")
            if isinstance(v, str) and v in TYPES and s == v:
                set_field("R1", "statement_type", {
                    "state": "observed", "value": v
                })

    # R4: exact unique substring candidate.
    # Do not replace an existing, nonempty citation.
    if "R4" in enabled:
        for f in sorted(EXTRACTIVE_FIELDS):
            v = observed(f)
            if not isinstance(v, str) or not v.strip():
                continue
            if get_quotes(spans.get(f)):
                continue

            pattern = (
                r"(?<!\w)" + re.escape(v) + r"(?!\w)"
            )
            matches = list(re.finditer(pattern, evidence))
            if len(matches) == 1:
                set_source("R4", f, [matches[0].group()])

    # Require the predicate itself to have exact source support.
    typ = observed("statement_type")
    pred = norm(observed("predicate"))
    pq = exact_quotes("predicate")

    supported = (
        len(pq) == 1
        and norm(pq[0]) == pred
        and evidence.count(pq[0]) == 1
    )

    expected_direction = None
    expected_polarity = None

    if supported and typ == "result":
        mapping = DIRECTION_MAP.get(pred)
        if mapping:
            expected_direction, expected_polarity = mapping

    if supported and typ == "recommendation":
        expected_polarity = RECOMMENDATION_MAP.get(pred)

    # R2: repair only explicit result-direction contradictions.
    # Do not invent missing or uncertain polarity values.
    if "R2" in enabled and typ == "result":
        direction = observed("effect_direction")
        polarity = observed("polarity")

        if (
            expected_direction is not None
            and direction == expected_direction
            and type(polarity) is int
            and polarity in {0, 2, 4, 5, 6, 8, 10}
        ):
            contradiction = (
                (direction == "lower" and polarity >= 5)
                or (direction == "higher" and polarity <= 5)
                or (direction == "unchanged" and polarity != 5)
            )

            if contradiction:
                set_field("R2", "polarity", {
                    "state": "observed",
                    "value": expected_polarity
                })
                set_source("R2", "polarity", pq)

    # R3: share predicate citations only when the
    # extracted value agrees with the conservative mapping.
    if "R3" in enabled and supported:
        if (
            expected_direction is not None
            and observed("effect_direction") == expected_direction
            and not get_quotes(spans.get("effect_direction"))
        ):
            set_source("R3", "effect_direction", pq)

        if (
            expected_polarity is not None
            and observed("polarity") == expected_polarity
            and not get_quotes(spans.get("polarity"))
        ):
            set_source("R3", "polarity", pq)

    return c, events


def repair_rows(rows, evidence_map, enabled=RULES):
    repaired, logs = [], []

    for raw in rows:
        row = copy.deepcopy(raw)
        eid = row["evidence_id"]

        if isinstance(row.get("claims"), list):
            claims = []
            for i, c in enumerate(row["claims"]):
                if not isinstance(c, dict):
                    claims.append(c)
                    continue

                fixed, events = repair_claim(
                    c, evidence_map[eid], enabled
                )
                claims.append(fixed)

                for event in events:
                    logs.append({
                        "evidence_id": eid,
                        "claim_index": i,
                        **event
                    })

            row["claims"] = claims

        repaired.append(row)

    return repaired, logs
