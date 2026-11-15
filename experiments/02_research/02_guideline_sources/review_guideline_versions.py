#!/usr/bin/env python3
"""Prepare human review links across two official snapshots, without conflict labels.

Unique matching bookmark paths link destination pages as review candidates only.
Full pages may include adjacent sections. All source versions/pages stay intact;
neither lexical difference nor matching titles prove a medical contradiction.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_title(path):
    # Matching key only: original strings remain in the review record.
    return tuple(" ".join(title.split()).casefold() for title in path)


def nonspace(text):
    return "".join(c for c in text if not c.isspace())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", default="artifacts/data/derived/暂时不用/guidelines/hhs_inventory_v1")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    inventory, output = (ROOT / args.inventory).resolve(), (ROOT / args.output).resolve()
    if not inventory.is_relative_to(ROOT / "artifacts/data/derived") or not output.is_relative_to(ROOT / "artifacts/runs"):
        raise ValueError("Use project inventory and run directories")
    if output.exists():
        raise FileExistsError("Never overwrite a review batch")
    manifest = json.loads((inventory / "manifest.json").read_text())
    for name, expected in manifest["output_files"].items():
        if fingerprint(inventory / name) != expected["sha256"]:
            raise ValueError("Extracted inventory changed")
    pages = [json.loads(line) for line in (inventory / "pages.jsonl").read_text().splitlines()]
    outlines = [json.loads(line) for line in (inventory / "outlines.jsonl").read_text().splitlines()]
    by_page = {(row["source"]["version"], row["pdf_page_index"]): row for row in pages}
    versions = sorted({row["source"]["version"] for row in pages})
    if len(versions) != 2:
        raise ValueError("This preparation expects exactly two snapshots")
    fidelity = []
    for page in pages:
        plain, layout = nonspace(page["plain_text"]), nonspace(page["layout_text"])
        same_chars = Counter(plain) == Counter(layout)
        same_order = plain == layout
        if not same_order:
            fidelity.append({"page_id": page["page_id"], "plain_layout_same_nonspace_character_bag": same_chars,
                "plain_layout_same_nonspace_order": False,
                "review_reason": "possible_reading_order_difference" if same_chars else "possible_character_difference",
                "is_proven_pdf_error": False})
    paths = defaultdict(lambda: defaultdict(list))
    for item in outlines:
        paths[item["source"]["version"]][normalized_title(item["title_path"])].append(item)
    left, right = paths[versions[0]], paths[versions[1]]
    shared = sorted(set(left) & set(right))
    pairs, ambiguous = [], []
    for key in shared:
        if len(left[key]) != 1 or len(right[key]) != 1:
            ambiguous.append({"title_key": key, "left_occurrences": len(left[key]), "right_occurrences": len(right[key])})
            continue
        lhs, rhs = left[key][0], right[key][0]
        if lhs["pdf_page_index"] is None or rhs["pdf_page_index"] is None:
            ambiguous.append({"title_key": key, "reason": "unresolved_destination"})
            continue
        lp, rp = by_page[(versions[0], lhs["pdf_page_index"])], by_page[(versions[1], rhs["pdf_page_index"])]
        pair_id = "version-review:" + hashlib.sha256(json.dumps([lp["page_id"], rp["page_id"], key]).encode()).hexdigest()[:20]
        pairs.append({"review_pair_id": pair_id, "alignment_basis": "unique_matching_native_bookmark_path",
            "left": {"page_id": lp["page_id"], "pdf_page_label": lp["pdf_page_label"], "source": lp["source"], "title_path": lhs["title_path"]},
            "right": {"page_id": rp["page_id"], "pdf_page_label": rp["pdf_page_label"], "source": rp["source"], "title_path": rhs["title_path"]},
            "whole_destination_page_text_equal": lp["plain_text"] == rp["plain_text"],
            "whole_destination_page_lexical_similarity": SequenceMatcher(None, lp["plain_text"], rp["plain_text"], autojunk=False).ratio(),
            "clinical_conflict_status": "unannotated", "conflict_registry_update_created": False,
            "limitation": "Destination pages can contain multiple sections; alignment is a review hint, not an evidence-pair label."})
    output.mkdir(parents=True)
    with (output / "review_pairs.jsonl").open("x") as stream:
        for pair in pairs:
            stream.write(json.dumps(pair, ensure_ascii=False) + "\n")
    result = {"status": "cpu_review_links_prepared_no_conflicts_predicted", "inventory": str(inventory.relative_to(ROOT)),
        "pages_preserved": len(pages), "versions": versions, "unique_bookmark_page_pairs": len(pairs),
        "ambiguous_bookmark_matches": ambiguous,
        "unmatched_bookmark_paths": {versions[0]: len(set(left) - set(right)), versions[1]: len(set(right) - set(left))},
        "plain_layout_order_or_character_review_pages": len(fidelity),
        "nonspace_character_bag_difference_pages": sum(not item["plain_layout_same_nonspace_character_bag"] for item in fidelity),
        "clinical_conflicts_identified": False, "gold_labels_created": False,
        "active_corpus_created": False, "source_versions_merged": False, "gpu_used": False,
        "model_weights_loaded": False, "entry_sha256": fingerprint(Path(__file__)),
        "inventory_manifest_sha256": fingerprint(inventory / "manifest.json")}
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    (output / "text_order_review.json").write_text(json.dumps(fidelity, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
