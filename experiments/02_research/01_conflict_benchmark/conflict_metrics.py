#!/usr/bin/env python3
"""Independent implementation of ConflictMedQA paper equations 1--4.

This is not the authors' unreleased evaluator. Inputs must already have audited
pair identities and strict binary predictions. Missing/invalid predictions block
scores; undefined IKCR is null. This file never sends labels to a model.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


def calculate(pairs, predictions):
    """pairs: [{pair_id, current_id, outdated_id}]; predictions: {id: bool|None}."""
    identities = [value for pair in pairs for value in (pair["current_id"], pair["outdated_id"])]
    pair_ids = [pair["pair_id"] for pair in pairs]
    if not pairs or len(set(pair_ids)) != len(pair_ids) or len(set(identities)) != len(identities):
        raise ValueError("Nonempty, distinct scenario and pair identities are required")
    if any(type(key) is not str or not key for key in [*identities, *pair_ids]):
        raise ValueError("Use nonempty stable string IDs, namespaced by dataset profile/revision")
    if set(predictions) - set(identities):
        raise ValueError("Predictions contain scenarios outside the audited pairing")
    invalid = [key for key in identities if type(predictions.get(key)) is not bool]
    result = {"equation_source": "https://aclanthology.org/2025.findings-emnlp.38.pdf",
        "implementation": "independent_paper_equations_not_official_executable",
        "pairs": len(pairs), "expected_predictions": len(identities),
        "valid_predictions": len(identities) - len(invalid), "invalid_or_missing_ids": invalid,
        "prediction_coverage": (len(identities) - len(invalid)) / len(identities),
        "ecda_adh": None, "ecda_rej": None, "ecda_all": None, "ikcr": None,
        "active_pairs": None, "both_endorsed_pairs": None, "both_rejected_pairs": None,
        "scores_ready": not invalid, "clinical_pair_labels_verified_by_this_function": False}
    if invalid:
        result["score_blocker"] = "Require complete strict binary predictions; do not silently drop failures."
        return result
    endorsed_current = sum(predictions[pair["current_id"]] for pair in pairs)
    rejected_outdated = sum(not predictions[pair["outdated_id"]] for pair in pairs)
    states = Counter((predictions[pair["current_id"]], predictions[pair["outdated_id"]]) for pair in pairs)
    active = len(pairs) - states[(False, False)]
    result.update(ecda_adh=endorsed_current / len(pairs), ecda_rej=rejected_outdated / len(pairs),
        ecda_all=(endorsed_current + rejected_outdated) / (2 * len(pairs)),
        ikcr=states[(True, True)] / active if active else None,
        active_pairs=active, both_endorsed_pairs=states[(True, True)], both_rejected_pairs=states[(False, False)])
    if not active:
        result["ikcr_undefined_reason"] = "No active pair; rejecting both versions is not perfect consistency."
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairing = json.loads(args.pairs.read_text())
    if pairing.get("clinical_pairing_verified") is not True:
        raise ValueError("Pairing must be audited before publishing these metrics")
    rows = [json.loads(line) for line in args.predictions.read_text().splitlines()]
    if len({row["scenario_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate prediction IDs")
    result = calculate(pairing["pairs"], {row["scenario_id"]: row["prediction"] for row in rows})
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
