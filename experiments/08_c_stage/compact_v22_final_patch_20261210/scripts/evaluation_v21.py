"""Final-patch semantic acceptance rules.

Historical evaluator and observed-field metrics remain intact.
Only the relaxed whole-claim acceptance rule is changed.
"""
import evaluation as V2
from pipeline import A, FIELDS, value

EMPTY = {"not_reported", "not_applicable"}

def state(c, f):
    return A.state(c, f)

def redundant_population(g, p, f):
    # Narrow, auditable exception:
    # population duplicates an already matched object.
    if f != "population":
        return False

    if value(g, f) is not None:
        return False

    if state(g, f) not in EMPTY:
        return False

    if value(g, "statement_type") != "condition":
        return False

    return (
        value(p, f) is not None
        and V2.equal("object", value(g, "object"),
                     value(p, "object"))
        and V2.equal(f, value(p, f), value(p, "object"))
        and bool(V2.quotes(p, f))
    )

def empty_compatible(gs, ps, required=False):
    if gs == ps:
        return gs not in {"undeclared", "extraction_failed"}

    return (
        not required
        and gs in EMPTY
        and ps in EMPTY
    )

def semantic(g, p):
    fields, _ = ORIGINAL(g, p)

    def relation(c):
        words = list(V2.tokens(" ".join(
            str(value(c, f) or "")
            for f in ("predicate", "object")
        )))

        if value(c, "polarity") in (4, 6) \
                and "slightly" in words:
            words.remove("slightly")

        return words

    whole = relation(g) == relation(p)

    for f in FIELDS:
        gv, pv = value(g, f), value(p, f)
        gs, ps = state(g, f), state(p, f)

        # Preserve uncertainty as a distinct semantic state.
        if (gs == "uncertain") != (ps == "uncertain"):
            whole = False
            continue

        if ps in {"undeclared", "extraction_failed"}:
            whole = False
            continue

        if gv is None and pv is None:
            # Core R fields must contain valid observed values.
            required = f in {
                "statement_type", "subject",
                "predicate", "object"
            }

            if required or not empty_compatible(gs, ps):
                whole = False

        elif gv is not None and pv is None:
            whole = False

        elif gv is None and pv is not None:
            if not redundant_population(g, p, f):
                whole = False

        elif f not in ("predicate", "object"):
            if not fields[f]:
                whole = False

    # Keep original field TP accounting unchanged:
    # extra redundant fields are not added as new true positives.
    return fields, whole

ORIGINAL = V2.semantic

def evaluate(refs, records, cut):
    before = V2.semantic
    V2.semantic = semantic

    try:
        return V2.evaluate(refs, records, cut)
    finally:
        V2.semantic = before

def selftest():
    assert empty_compatible(
        "not_reported", "not_applicable"
    )
    assert empty_compatible(
        "not_applicable", "not_reported"
    )
    assert not empty_compatible(
        "not_reported", "not_applicable", required=True
    )
    assert not empty_compatible(
        "uncertain", "not_reported"
    )
    assert not empty_compatible(
        "not_reported", "uncertain"
    )
    assert not empty_compatible(
        "uncertain", "not_applicable"
    )
    assert not empty_compatible(
        "observed", "not_reported"
    )
    assert not empty_compatible(
        "extraction_failed", "extraction_failed"
    )
    print("EVALUATOR_V21_BASIC_TESTS_PASS")

if __name__ == "__main__":
    selftest()
