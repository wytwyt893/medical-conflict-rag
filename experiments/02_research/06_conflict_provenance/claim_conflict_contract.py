#!/usr/bin/env python3
"""Draft anchored-claim conflict registry; not wired into the running pipeline.

Only externally supplied potential relationships are recorded. Distinct claims can
share a paragraph. Exact original spans/source versions are checked; no clinical
conflict prediction, latest-source preference, resolution, or stop rule is added.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.contracts import Candidate, Evidence, IdentityError, Sentence, SourceRef


def anchored_claim(candidate, start, end):
    return Evidence.from_sentence(Sentence(0, candidate.candidate_id, start, end,
                                          candidate.text[start:end]), candidate)


class ClaimRegistryDraft:
    def __init__(self):
        self.records, self.changes = {}, []
        self._known_candidates = {}

    def record_potential(self, relation_id, parties, known_candidates, *, reporter, note, turn):
        if not relation_id or not reporter.strip() or not note.strip():
            raise ValueError("External annotations need identity, reporter and explanation")
        if len(parties) < 2 or len({party.evidence_id for party in parties}) != len(parties):
            raise IdentityError("Potential conflict parties are distinct anchored claims")
        for party in parties:
            candidate = known_candidates.get(party.candidate_id)
            if candidate is None or anchored_claim(candidate, party.start, party.end) != party:
                raise IdentityError("Claim does not preserve an exact known source/version/span")
            previous = self._known_candidates.get(candidate.candidate_id)
            if previous is not None and previous != candidate:
                raise IdentityError("Known candidate identity changed across annotations")
        before = self.records.get(relation_id)
        if before and before["party_claim_ids"] != [party.evidence_id for party in parties]:
            raise IdentityError("Relation identity cannot be reused for different claims")
        candidate_ids = list(dict.fromkeys(party.candidate_id for party in parties))
        record = {"relation_id": relation_id, "party_kind": "anchored_original_claim",
            "party_claim_ids": [party.evidence_id for party in parties], "parties": [asdict(party) for party in parties],
            "candidate_ids": candidate_ids, "status": "potential", "reporter": reporter, "note": note,
            "automatic_detection": False, "clinical_truth_verified": False,
            "compatible_with_current_candidate_level_registry": len(candidate_ids) == len(parties)}
        self.records[relation_id] = record
        for party in parties:
            self._known_candidates[party.candidate_id] = copy.deepcopy(known_candidates[party.candidate_id])
        self.changes.append({"turn": turn, "before": copy.deepcopy(before), "after": copy.deepcopy(record)})

    def view(self, working_ids, visible_evidence):
        for evidence in visible_evidence:
            original = self._known_candidates.get(evidence.candidate_id)
            if original is not None and anchored_claim(original, evidence.start, evidence.end) != evidence:
                raise IdentityError("Visible evidence changed a registered party's source/version/text")
        rows = []
        for record in self.records.values():
            row = copy.deepcopy(record)
            row["visibility"] = []
            for party in record["parties"]:
                matching = [e for e in visible_evidence if e.candidate_id == party["candidate_id"]]
                row["visibility"].append({"claim_id": party["evidence_id"],
                    "in_working_set": party["candidate_id"] in working_ids,
                    "evidence_ids_covering_whole_claim": [e.evidence_id for e in matching
                        if e.start <= party["start"] and e.end >= party["end"]]})
            rows.append(row)
        return {"schema": "claim_registry_draft_v1", "policy": "record_external_potential_only",
                "records": rows, "history": copy.deepcopy(self.changes), "active_pipeline_changed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "artifacts/runs") or output.exists():
        raise ValueError("Use a new project run directory")
    text = "Fixture statement A. Fixture statement B."
    candidate = Candidate("fixture:paragraph", text, SourceRef("fixture_source", "fixture_v1"))
    left, right = anchored_claim(candidate, 0, 20), anchored_claim(candidate, 21, len(text))
    registry = ClaimRegistryDraft()
    registry.record_potential("fixture:relation", [left, right], {candidate.candidate_id: candidate},
        reporter="explicit_cpu_fixture_annotation", note="External test annotation, no medical facts or prediction.", turn=1)
    before = registry.view([candidate.candidate_id], [left, right])
    after = registry.view([], [])
    assert len(after["records"]) == 1 and len(after["records"][0]["parties"]) == 2
    assert before["records"][0]["compatible_with_current_candidate_level_registry"] is False
    output.mkdir(parents=True)
    result = {"status": "draft_claim_registry_cpu_fixture_passed", "before": before, "after": after,
              "gpu_used": False, "model_weights_loaded": False, "clinical_conflicts_detected": False,
              "final_research_schema_approved": False,
              "entry_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("Draft registry checked: two claims in one paragraph, retained after exit; no clinical detector")


if __name__ == "__main__":
    main()
