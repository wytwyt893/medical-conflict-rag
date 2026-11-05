#!/usr/bin/env python3
"""Experimental provenance adapter, independent of any TreeRAG/MedGraph runtime.

Generated graph descriptions/summaries recover their supporting original passages.
All expanded passages remain in History; the shared loop alone applies SetR's
20-candidate pool budget. Static index references never depend on query traversal.
This adapter is infrastructure, not a conflict detector or invariance method.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Sequence

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.contracts import Candidate, IdentityError, RetrievalHit
from medical_conflict_rag.data import load_inputs


@dataclass(frozen=True)
class BackendUnit:
    unit_id: str
    kind: str
    text: str
    source_candidate_ids: tuple[str, ...]


@dataclass(frozen=True)
class UnitHit:
    unit_id: str
    rank: int
    score: float | None = None


class ProvenanceAdapter:
    def __init__(self, backend: str, revision: str, candidates: Sequence[Candidate], units: Sequence[BackendUnit]):
        if not backend or not revision:
            raise IdentityError("Backend and immutable index revision are required")
        self.backend, self.revision = backend, revision
        frozen = copy.deepcopy(tuple(candidates))
        self._candidates = {row.candidate_id: row for row in frozen}
        if len(self._candidates) != len(frozen):
            raise IdentityError("Canonical original candidate IDs must be unique")
        frozen_units = copy.deepcopy(tuple(units))
        self._units = {row.unit_id: row for row in frozen_units}
        if len(self._units) != len(frozen_units):
            raise IdentityError("Backend unit IDs must be unique within this index")
        refs = {key: [] for key in self._candidates}
        for unit in sorted(frozen_units, key=lambda row: row.unit_id):
            if (type(unit.unit_id) is not str or not unit.unit_id or type(unit.text) is not str
                    or unit.kind not in {"original_passage", "generated_summary", "graph_description"}
                    or type(unit.source_candidate_ids) is not tuple
                    or not unit.source_candidate_ids or len(set(unit.source_candidate_ids)) != len(unit.source_candidate_ids)
                    or not set(unit.source_candidate_ids) <= set(self._candidates)):
                raise IdentityError("Every backend unit needs explicit, known, distinct original-source anchors")
            if unit.kind == "original_passage" and (len(unit.source_candidate_ids) != 1
                    or unit.text != self._candidates[unit.source_candidate_ids[0]].text):
                raise IdentityError("Original passage cannot be a generated or changed description")
            for key in unit.source_candidate_ids:
                refs[key].append({"unit_id": unit.unit_id, "kind": unit.kind})
        # Bind the complete catalog, independent of which node/path a query visits.
        self._references = refs
        payload = {"backend": backend, "revision": revision,
            "candidates": [asdict(row) for row in sorted(frozen, key=lambda row: row.candidate_id)],
            "units": [asdict(row) for row in sorted(frozen_units, key=lambda row: row.unit_id)]}
        self.catalog_sha256 = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                                        allow_nan=False).encode()).hexdigest()

    def recover(self, hits: Sequence[UnitHit]):
        if [hit.rank for hit in hits] != list(range(1, len(hits) + 1)):
            raise IdentityError("Backend hit order/rank must be complete")
        if len({hit.unit_id for hit in hits}) != len(hits):
            raise IdentityError("Duplicate backend unit hit; retain raw output for review")
        expanded, occurrences, seen = [], [], set()
        for hit in hits:
            if hit.unit_id not in self._units or (hit.score is not None and not math.isfinite(hit.score)):
                raise IdentityError("Unknown backend unit or invalid retrieval score")
            unit = self._units[hit.unit_id]
            for key in unit.source_candidate_ids:
                occurrences.append({"unit_id": unit.unit_id, "retrieval_rank": hit.rank,
                    "candidate_id": key, "already_expanded_this_query": key in seen})
                if key in seen:
                    continue
                seen.add(key)
                candidate = copy.deepcopy(self._candidates[key])
                metadata = copy.deepcopy(candidate.structure_refs)
                if "backend_catalog" in metadata:
                    raise IdentityError("Canonical source metadata already uses reserved backend_catalog")
                metadata["backend_catalog"] = {"backend": self.backend, "revision": self.revision,
                    "catalog_sha256": self.catalog_sha256, "static_units": copy.deepcopy(self._references[key])}
                original = Candidate(candidate.candidate_id, candidate.text, candidate.source, metadata)
                expanded.append(RetrievalHit(original, len(expanded) + 1, hit.score))
        trace = {"backend": self.backend, "revision": self.revision, "catalog_sha256": self.catalog_sha256,
            "raw_unit_hits": [asdict(hit) for hit in hits],
            "raw_units": [asdict(self._units[hit.unit_id]) for hit in hits],
            "source_expansion_occurrences": occurrences,
            "expanded_candidate_ids": [hit.candidate.candidate_id for hit in expanded],
            "expanded_candidates": len(expanded), "candidate_pool_budget_applied": False,
            "budget_stage": "shared_loop.make_pool_at_most_20", "clinical_support_verified": False,
            "description": "Source anchors preserve original text; they do not prove a generated relation is medically true."}
        return tuple(expanded), trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "artifacts/runs") or output.exists():
        raise ValueError("Use a new project run directory")
    corpus, _ = load_inputs(ROOT / "artifacts/data/prepared/cpgqa_engineering_v1/inputs")
    candidates = [row.candidate for row in corpus.values()]
    groups = {}
    for candidate in candidates:
        groups.setdefault(candidate.source.section_path, []).append(candidate.candidate_id)
    # Fixture containment links use existing section metadata; no clinical graph is inferred.
    units = [BackendUnit("fixture:section:" + str(index), "generated_summary",
                "Fixture section membership; not a generated clinical summary.", tuple(ids))
             for index, (_, ids) in enumerate(groups.items())]
    adapter = ProvenanceAdapter("fixture_section_membership_not_official_tree_or_graph", "cpu_fixture_v1", candidates, units)
    hits, trace = adapter.recover([UnitHit(unit.unit_id, index + 1) for index, unit in enumerate(units)])
    assert len(hits) == len(candidates)
    assert all(hit.candidate.text == corpus[hit.candidate.candidate_id].candidate.text for hit in hits)
    output.mkdir(parents=True)
    (output / "result.json").write_text(json.dumps({"status": "cpu_provenance_fixture_passed", "gpu_used": False,
        "model_weights_loaded": False, "official_tree_graph_reproduced": False,
        "structure_invariant_method_implemented": False, "trace": trace}, ensure_ascii=False, indent=2) + "\n")
    print("CPU source recovery passed:", len(candidates), "original passages; no models, no clinical graph")


if __name__ == "__main__":
    main()
