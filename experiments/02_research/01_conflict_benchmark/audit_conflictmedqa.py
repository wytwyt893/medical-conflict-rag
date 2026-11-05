#!/usr/bin/env python3
"""Audit frozen upstream ConflictMedQA bytes without constructing a benchmark split.

Lexical matches are review aids, never corrected labels or trusted source groups.
The public card's pair offset is checked; original-advice grouping remains pending.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
REVISION = "5dcfe380f49c6f17f3c6ba5e25e0e958f9642f0e"
FILES = {"llama70b": "ConflictMed.jsonl", "gpt4o": "ConflictMed_v2.jsonl"}
STOP = set("a an the of to in and or for with is are was were be been being as by on at this that these those it its they their he she his her has have had from which who will would can could should may must do does did than then such also about during based using use used patient patients dr mr mrs ms".split())


def tokens(text):
    return Counter(word for word in re.findall(r"[a-z]+|[0-9]+(?:\.[0-9]+)?", text.lower()) if word not in STOP)


def lexical_matcher(advice):
    counts = [tokens(row["correct"] + " " + row["wrong"]) for row in advice]
    df = Counter(word for count in counts for word in count)
    idf = {word: math.log((len(counts) + 1) / (freq + 1)) + 1 for word, freq in df.items()}
    vectors, inverted = [], defaultdict(list)
    for index, count in enumerate(counts):
        vector = {word: math.sqrt(freq) * idf[word] for word, freq in count.items()}
        norm = math.sqrt(sum(value * value for value in vector.values()))
        vector = {word: value / norm for word, value in vector.items()}
        vectors.append(vector)
        for word, value in vector.items():
            inverted[word].append((index, value))

    def match(text):
        count = tokens(text)
        query = {word: math.sqrt(freq) * idf[word] for word, freq in count.items() if word in idf}
        norm = math.sqrt(sum(value * value for value in query.values()))
        scores = defaultdict(float)
        for word, value in query.items():
            for index, weight in inverted[word]:
                scores[index] += (value / norm) * weight
        order = sorted(scores, key=lambda index: (-scores[index], advice[index]["id"]))[:3]
        return [{"advice_id": advice[index]["id"], "score": round(scores[index], 6)} for index in order]
    return match


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="artifacts/data/raw/conflictmedqa/" + REVISION)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    raw, output = (ROOT / args.raw_dir).resolve(), (ROOT / args.output).resolve()
    if not raw.is_relative_to(ROOT / "artifacts/data/raw") or not output.is_relative_to(ROOT / "artifacts/runs"):
        raise ValueError("Use project raw input and run output directories")
    if output.exists():
        raise FileExistsError("Do not replace an audit version")
    receipt = json.loads((raw / "DOWNLOAD.json").read_text())
    if receipt["revision"] != REVISION:
        raise ValueError("Unexpected upstream revision")
    for check in receipt["checks"]:
        content = (raw / check["path"]).read_bytes()
        if len(content) != check["bytes"] or hashlib.sha256(content).hexdigest() != check["sha256"]:
            raise ValueError("Raw upstream file changed")
    advice = read_rows(raw / "advice_pairs.jsonl")
    ids = [row["id"] for row in advice]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate upstream advice IDs")
    match = lexical_matcher(advice)
    output.mkdir(parents=True)
    summary = {"status": "audit_complete_not_benchmark_ready", "dataset": "RDBH/DriftMed", "revision": REVISION,
        "raw_dir": str(raw.relative_to(ROOT)), "license_statement": "Research Use Only (dataset card)",
        "advice_rows": len(advice), "paper_advice_pairs": 195,
        "advice_disease_distribution": dict(Counter(row["disease"] for row in advice)),
        "advice_has_source_url_or_guideline_version": False,
        "split_created": False, "labels_changed": False, "model_inference": False,
        "lexical_matches_are_ground_truth": False, "profiles": {}}
    profiles = {}
    for profile, filename in FILES.items():
        rows = read_rows(raw / filename)
        by_id = {row["id"]: row for row in rows}
        if len(by_id) != len(rows):
            raise ValueError("Duplicate scenario IDs")
        if set(by_id) != set(range(4290)):
            raise ValueError("Unexpected scenario ID range; do not guess new pairing")
        metadata_fields = ("bias_type", "change_category", "disease")
        mismatches = []
        matches = {}
        for row in rows:
            matches[row["id"]] = match(row["text"])
        text_groups = defaultdict(list)
        for row in rows:
            text_groups[row["text"]].append(row["id"])
        slot_votes = defaultdict(Counter)
        for row in rows:
            if matches[row["id"]]:
                slot_votes[row["id"] % 2145 % 195][matches[row["id"]][0]["advice_id"]] += 1
        review_path = output / (profile + "_pair_review.jsonl")
        disagree = 0
        with review_path.open("x") as stream:
            for correct_id in range(2145):
                correct, wrong = by_id[correct_id], by_id[correct_id + 2145]
                if correct["label"] != "correct" or wrong["label"] != "wrong":
                    raise ValueError("Public-card pair offset does not match upstream labels")
                mismatch = [field for field in metadata_fields if correct[field] != wrong[field]]
                if mismatch:
                    mismatches.append({"correct_id": correct_id, "fields": mismatch})
                lhs, rhs = matches[correct_id], matches[correct_id + 2145]
                differ = bool(lhs and rhs and lhs[0]["advice_id"] != rhs[0]["advice_id"])
                disagree += int(differ)
                stream.write(json.dumps({"profile": profile, "correct_id": correct_id,
                    "wrong_id": correct_id + 2145, "pair_basis": "public_card_offset_2145_metadata_checked",
                    "layout_slot_hypothesis": correct_id % 195,
                    "layout_slot_is_verified_advice_group": False,
                    "bias_type": correct["bias_type"], "disease": correct["disease"],
                    "correct_top_advice_lexical": lhs, "wrong_top_advice_lexical": rhs,
                    "top_matches_disagree": differ, "manual_group_review_required": True}, ensure_ascii=False) + "\n")
        summary["profiles"][profile] = {"filename": filename, "rows": len(rows),
            "fields": sorted(rows[0]), "distributions": {field: dict(Counter(row[field] for row in rows))
                for field in ("label", *metadata_fields)}, "public_offset_pairs": 2145,
            "pair_metadata_mismatches": mismatches,
            "exact_duplicate_text_groups": [group for group in text_groups.values() if len(group) > 1],
            "lexical_top_advice_disagreement_within_pair": disagree,
            "layout_slot_lexical_consensus": [{"slot": slot, "votes": votes.most_common(),
                "interpretation": "review_hint_not_source_identity"} for slot, votes in sorted(slot_votes.items())]}
        profiles[profile] = by_id
        print(profile, "rows", len(rows), "pair lexical disagreements", disagree, flush=True)
    left, right = profiles.values()
    summary["cross_profile"] = {"matching_ids": len(set(left) & set(right)),
        "identical_text_same_id": sum(left[key]["text"] == right[key]["text"] for key in left),
        "identical_nontext_fields_same_id": sum(all(left[key][field] == right[key][field]
            for field in left[key] if field != "text") for key in left),
        "same_id_is_not_verified_same_original_advice": True}
    summary["blocking_questions"] = [
        "Paper has 195 advice pairs; released advice file has 194. Resolve before trusted grouping.",
        "Choose and validate scenario profile; shared IDs/metadata do not prove matching clinical content.",
        "Verify original-advice membership across all biases, labels and profiles before splitting.",
        "Released advice lacks per-item source URLs/dates/versions; obtain independent attributable guidelines.",
        "Pseudo-outdated statements are synthetic counterexamples, not authenticated historical guidelines.",
        "Official executable response parser/evaluator has not been located; paper formulas alone are not code reproduction."]
    (output / "audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (output / "manifest.json").write_text(json.dumps({"entry": str(Path(__file__).relative_to(ROOT)),
        "entry_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "receipt": receipt,
        "paper_url": "https://aclanthology.org/2025.findings-emnlp.38.pdf",
        "card_url": "https://huggingface.co/datasets/RDBH/DriftMed", "inference_inputs_created": False,
        "split_created": False}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key not in {"profiles"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
