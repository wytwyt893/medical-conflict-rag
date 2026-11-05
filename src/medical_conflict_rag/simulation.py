"""Scripted fixtures for CPU state tests, not medical data or model predictions."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Sequence

from .contracts import (Candidate, ConflictUpdate, Evidence, IdentityError, RawOutput,
                        RetrievalHit, Sentence, SourceRef)


@dataclass
class ScriptedPorts:
    retrievals: Sequence[Sequence[Candidate]]
    selections: Sequence[Sequence[str]]
    verdicts: Sequence[RawOutput]
    extraction_candidates: Sequence[Sequence[str]] | None = None
    selection_raw: dict[int, RawOutput] = field(default_factory=dict)
    extraction_raw: dict[int, RawOutput] = field(default_factory=dict)
    answer_raw: RawOutput | None = None
    simulation: bool = True
    turn: int = 0
    queries: list[str] = field(default_factory=list)
    selector_inputs: list[dict] = field(default_factory=list)
    extractor_inputs: list[dict] = field(default_factory=list)
    judge_views: list[tuple[Evidence, ...]] = field(default_factory=list)
    answer_views: list[tuple[Evidence, ...]] = field(default_factory=list)

    def retrieve(self, query: str, turn: int) -> tuple[RetrievalHit, ...]:
        self.turn = turn
        self.queries.append(query)
        return tuple(RetrievalHit(candidate, index, 1.0 / index)
                     for index, candidate in enumerate(self.retrievals[turn - 1], start=1))

    def select(self, question: str, candidates: Sequence[Candidate]) -> RawOutput:
        ids = [item.candidate_id for item in candidates]
        self.selector_inputs.append({"question": question, "candidate_ids": ids})
        if self.turn in self.selection_raw:
            return self.selection_raw[self.turn]
        wanted = self.selections[self.turn - 1]
        if not set(wanted) <= set(ids):
            raise IdentityError("Script selected an ID not offered by the candidate pool")
        final = " ".join(f"[{ids.index(key) + 1}]" for key in wanted) or "[]"
        return RawOutput("CPU scripted example.\n### Final Selection: " + final)

    def split(self, candidate: Candidate) -> tuple[tuple[int, int], ...]:
        # Fixture documents are deliberately single sentences; not a medical splitter.
        return ((0, len(candidate.text)),)

    def extract(self, question: str, sentences: Sequence[Sentence]) -> RawOutput:
        self.extractor_inputs.append({"question": question,
                                      "candidate_ids": [item.candidate_id for item in sentences]})
        if self.turn in self.extraction_raw:
            return self.extraction_raw[self.turn]
        wanted = (None if self.extraction_candidates is None
                  else set(self.extraction_candidates[self.turn - 1]))
        return RawOutput(json.dumps({"evidence_global_ids": [item.local_id for item in sentences
                                  if wanted is None or item.candidate_id in wanted]}))

    def judge(self, question: str, evidence: Sequence[Evidence]) -> RawOutput:
        self.judge_views.append(tuple(evidence))
        return self.verdicts[self.turn - 1]

    def answer(self, question: str, evidence: Sequence[Evidence]) -> RawOutput:
        self.answer_views.append(tuple(evidence))
        return self.answer_raw or RawOutput(json.dumps({
            "answer": "CPU simulation only; this is not a medical answer.",
            "citation_ids": [item.evidence_id for item in evidence]}))


def verdict(sufficient: bool, *, gap: str = "version_two_details") -> RawOutput:
    gaps = [] if sufficient else [{"category": "evidence_span", "target": "Rule X",
                                   "slot": gap, "description": "CPU fixture missing information"}]
    return RawOutput(json.dumps({"sufficient": sufficient, "gap_items": gaps}))


def demo_fixture(strategy: str, old_max: int) -> tuple[ScriptedPorts, dict]:
    a = Candidate("fixture:A:v1", "Tool X has purpose P.",
                  SourceRef("fixture:source-A", "v1", dataset="cpu_fixture"))
    b = Candidate("fixture:B:v1", "Rule X permits condition Y.",
                  SourceRef("fixture:source-B", "v1", dataset="cpu_fixture"))
    c = Candidate("fixture:C:v1", "This is a background sentence.",
                  SourceRef("fixture:source-C", "v1", dataset="cpu_fixture"))
    d = Candidate("fixture:D:v2", "Rule X restricts condition Y.",
                  SourceRef("fixture:source-B", "v2", dataset="cpu_fixture"))
    selected_two = [a.candidate_id, d.candidate_id] if strategy == "B" and old_max else [d.candidate_id]
    ports = ScriptedPorts([[a, b, c], [d, c]],
                          [[a.candidate_id, b.candidate_id], selected_two],
                          [verdict(False), verdict(True)])
    annotations = {2: (ConflictUpdate("fixture:conflict:1", (b.candidate_id, d.candidate_id),
                                    "potential", "explicit_cpu_fixture_annotation",
                                    "Two hypothetical versions; no conflict model was run."),)}
    return ports, annotations
