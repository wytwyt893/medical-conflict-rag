"""CPU-only value objects and ports for the C.0 loop prototype."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol, Sequence


class IdentityError(RuntimeError):
    """A source, candidate or evidence identity changed; stop without retry."""


class OutputFormatError(ValueError):
    """Keep the raw generation and mark this question; never substitute a ranking."""


@dataclass(frozen=True)
class SourceRef:
    document_id: str
    version: str | None = None
    date: str | None = None
    dataset: str | None = None
    section_path: tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.document_id) is not str or not self.document_id:
            raise IdentityError("Source document ID must be nonempty text")
        if any(value is not None and type(value) is not str
               for value in (self.version, self.date, self.dataset)):
            raise IdentityError("Source version/date/dataset must be text or explicitly missing")
        if type(self.section_path) is not tuple or not all(type(x) is str for x in self.section_path):
            raise IdentityError("Source section path must be an immutable tuple of text")


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    text: str
    source: SourceRef
    structure_refs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if (type(self.candidate_id) is not str or not self.candidate_id
                or type(self.text) is not str or not self.text.strip()
                or not isinstance(self.source, SourceRef) or type(self.structure_refs) is not dict):
            raise IdentityError("Candidate ID, original text and source document are required")
        # Do not merge different IDs/sources/versions on text similarity.
        json.dumps(asdict(self), ensure_ascii=False, allow_nan=False)


@dataclass(frozen=True)
class RetrievalHit:
    candidate: Candidate
    rank: int
    score: float | None = None

    def __post_init__(self):
        if type(self.rank) is not int or self.rank < 1:
            raise IdentityError("Retrieval rank must be a positive integer")
        if self.score is not None and not math.isfinite(self.score):
            raise IdentityError("Retrieval scores must be finite")


@dataclass(frozen=True)
class RawOutput:
    text: str
    finish_reason: str = "stop"


@dataclass(frozen=True)
class Sentence:
    local_id: int
    candidate_id: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    candidate_id: str
    start: int
    end: int
    text: str
    source: SourceRef

    @classmethod
    def from_sentence(cls, sentence: Sentence, candidate: Candidate) -> Evidence:
        if (sentence.candidate_id != candidate.candidate_id
                or type(sentence.start) is not int or type(sentence.end) is not int
                or not 0 <= sentence.start < sentence.end <= len(candidate.text)
                or candidate.text[sentence.start:sentence.end] != sentence.text):
            raise IdentityError("Evidence must be an exact span of its original candidate")
        payload = [candidate.candidate_id, asdict(candidate.source), sentence.start,
                   sentence.end, sentence.text]
        digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False,
                                          sort_keys=True).encode()).hexdigest()
        return cls("ev:" + digest, candidate.candidate_id, sentence.start, sentence.end,
                   sentence.text, candidate.source)


@dataclass(frozen=True)
class GapItem:
    category: str
    target: str
    slot: str
    description: str


@dataclass(frozen=True)
class Verdict:
    sufficient: bool
    gap_items: tuple[GapItem, ...]


@dataclass(frozen=True)
class Answer:
    answer: str
    citation_ids: tuple[str, ...]


@dataclass(frozen=True)
class LoopConfig:
    # No production strategy or old/new ratio is selected by this constructor.
    strategy: Literal["A", "B"]
    candidate_limit: int
    old_max: int
    new_min: int
    pool_order: Literal["old_first", "new_first"]
    novelty: Literal["retrieval_batch", "first_seen"]
    max_turns: int = 4
    query_mode: Literal["legacy_keywords", "full_gap_v1"] = "legacy_keywords"

    def __post_init__(self):
        if self.strategy not in {"A", "B"}:
            raise ValueError("Choose loop strategy A or B explicitly")
        if (type(self.candidate_limit) is not int or not 1 <= self.candidate_limit <= 20
                or type(self.old_max) is not int or not 0 <= self.old_max <= self.candidate_limit
                or type(self.new_min) is not int or not 0 <= self.new_min <= self.candidate_limit
                or type(self.max_turns) is not int or self.max_turns < 1):
            raise ValueError("Invalid candidate allocation or turn budget")
        if self.strategy == "A" and self.old_max:
            raise ValueError("Strategy A does not refill candidates from the old Working Set")
        if self.pool_order not in {"old_first", "new_first"}:
            raise ValueError("Unknown candidate order")
        if self.novelty not in {"retrieval_batch", "first_seen"}:
            raise ValueError("Unknown definition of new retrieval candidates")
        if self.query_mode not in {"legacy_keywords", "full_gap_v1"}:
            raise ValueError("Unknown gap-to-query mode")

    @property
    def evidence_view_policy(self) -> str:
        return "accumulate" if self.strategy == "A" else "current_extraction"


@dataclass(frozen=True)
class ConflictUpdate:
    """Externally supplied annotation, not an automatic conflict prediction."""
    conflict_id: str
    party_candidate_ids: tuple[str, ...]
    status: Literal["potential", "under_review", "resolved", "dismissed"]
    reporter: str
    note: str


class SimulationPorts(Protocol):
    """Only scripted CPU ports are accepted by this prototype.

    Gap objects are intentionally absent from SetR, extractor and answer inputs.
    A later real-model runner requires a separately authorized GPU deployment.
    """
    simulation: bool

    def retrieve(self, query: str, turn: int) -> Sequence[RetrievalHit]: ...
    def select(self, question: str, candidates: Sequence[Candidate]) -> RawOutput: ...
    def split(self, candidate: Candidate) -> Sequence[tuple[int, int]]: ...
    def extract(self, question: str, sentences: Sequence[Sentence]) -> RawOutput: ...
    def judge(self, question: str, evidence: Sequence[Evidence]) -> RawOutput: ...
    def answer(self, question: str, evidence: Sequence[Evidence]) -> RawOutput: ...
