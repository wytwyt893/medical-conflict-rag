"""SetR and prompt-only Qwen role adapters; model-free imports and explicit provenance.

Judge prompt reproduced from pinned S2G utils/prompt_template.py, SUFF_SYSTEM_PROMPT.
Extractor adapted to the agreed original-question-only interface (no missing facts/K).
Answer JSON is this project's citation contract, not official S2G answer formatting.
"""
from __future__ import annotations

import json
from typing import Sequence

from .adapters import build_setr_messages, make_citation_id_map
from .contracts import Candidate, Evidence, IdentityError, RawOutput, Sentence
from .generation import GenerationConfig

S2G_COMMIT = "a891e5652a8521e4ddbea1fa76771ff6819819e7"
SUFF_SYSTEM_PROMPT = """You are a QA/RAG sufficiency judge.
Given a QUESTION and a CONTEXT (documents retrieved so far), 
decide whether the CONTEXT alone contains enough information to reliably answer the QUESTION. 
If not, list the gap items that describe what information is still missing.

You MUST respond with a single JSON object with the following shape:

{
  "sufficient": true/false,
  "gap_items": [
    {
      "category": "bridge_entity | attribute | relation | evidence_span | other",
      "target": "string",
      "slot": "string",
      "description": "string"
    },
    ...
  ]
}

If the information is sufficient, "gap_items" MUST be an empty list [].
"""
EXTRACTOR_SYSTEM_PROMPT = """You are a sentence-level evidence selector for a RAG system.
Read the ORIGINAL QUESTION and numbered SENTENCES from the selected documents.
Select sentences that explicitly help answer the original question. Preserve enough nearby
context for the selected evidence to remain understandable. Do not infer, rewrite or generate
evidence. Only return supplied integer sentence IDs, without duplicates. If none is useful,
return an empty array. Return exactly one JSON object and no other text:
{"evidence_global_ids": [1, 5]}
"""
ANSWER_SYSTEM_PROMPT = """Answer the ORIGINAL QUESTION using only the supplied EVIDENCE.
Do not invent facts or sources. If the evidence is insufficient, state what remains unknown.
Return exactly one JSON object, without Markdown or other text:
{"answer": "your answer", "citation_ids": ["exact evidence ID"]}
Use only exact evidence IDs present in the input, with no duplicate IDs. Cite the evidence
supporting the answer; if there is no supporting evidence, return an empty citation array.
"""


ANSWER_DOCUMENT_ORDER_NOTE = """
document_selection_history records selected document IDs in SetR output order separately
for each retrieval turn. It describes document selection history, not sentence rankings,
medical credibility, or a global priority across turns. Historical document IDs do not
provide additional facts: support the answer only with the supplied EVIDENCE text.
"""


def answer_system_prompt(document_order_mode: str = "none") -> str:
    if document_order_mode not in {"none", "per_turn"}:
        raise ValueError("Unknown reasoner document order mode")
    return ANSWER_SYSTEM_PROMPT + (ANSWER_DOCUMENT_ORDER_NOTE if document_order_mode == "per_turn" else "")


def document_order_payload(history, evidence: Sequence[Evidence]) -> list[dict]:
    """Copy document-level selections; never invent sentence ranks or global scores."""
    if type(history) is not list or not history:
        raise IdentityError("Document order mode requires explicit per-turn selections")
    result, known = [], set()
    for turn, row in enumerate(history, 1):
        if (type(row) is not dict or set(row) != {"turn", "selected_candidate_ids"}
                or type(row["turn"]) is not int or row["turn"] != turn):
            raise IdentityError("Document selections must preserve consecutive retrieval turns")
        ids = row["selected_candidate_ids"]
        if (type(ids) is not list or len(ids) > 20
                or any(type(key) is not str or not key for key in ids)
                or len(ids) != len(set(ids))):
            raise IdentityError("Document selections require unique stable IDs within each turn")
        result.append({"turn": turn, "selected_candidate_ids": list(ids)})
        known.update(ids)
    if any(row.candidate_id not in known for row in evidence):
        raise IdentityError("Evidence source absent from document selection history")
    return result


def _messages(system: str, question: str, field: str, values: list, **extra_fields) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content":
            json.dumps({"ORIGINAL QUESTION": question, field: values, **extra_fields}, ensure_ascii=False)}]


def _evidence_payload(evidence: Sequence[Evidence]) -> list[dict]:
    return [{"evidence_id": row.evidence_id, "text": row.text,
             "candidate_id": row.candidate_id, "document_id": row.source.document_id,
             "version": row.source.version, "date": row.source.date,
             "section_path": list(row.source.section_path)} for row in evidence]


class SetRSelector:
    def __init__(self, backend, config: GenerationConfig):
        self.backend, self.config = backend, config

    def select(self, question: str, candidates: Sequence[Candidate]) -> RawOutput:
        return self.backend.generate(build_setr_messages(question, candidates), role="setr", config=self.config)


class QwenRoles:
    def __init__(self, backend, configs: dict[str, GenerationConfig], *, citation_id_mode="stable",
                 document_order_mode="none"):
        if set(configs) != {"extractor", "judge", "reasoner"}:
            raise ValueError("All three Qwen role budgets must be explicit")
        self.backend, self.configs = backend, configs
        if citation_id_mode not in {"stable", "call_local"}:
            raise ValueError("Unknown citation identifier mode")
        self.citation_id_mode = citation_id_mode
        self.answer_system_prompt = answer_system_prompt(document_order_mode)
        self.document_order_mode = document_order_mode
        self._segmenter = None

    def split(self, candidate: Candidate) -> tuple[tuple[int, int], ...]:
        if self._segmenter is None:
            import pysbd
            self._segmenter = pysbd.Segmenter(language="en", clean=False, char_span=True)
        result = []
        previous = 0
        for span in self._segmenter.segment(candidate.text):
            if (not 0 <= span.start < span.end <= len(candidate.text)
                    or candidate.text[span.start:span.end] != span.sent):
                raise IdentityError("Sentence splitter changed source positions or text")
            start, end = span.start, span.end
            if start < previous:
                # pysbd可能把重复标点定位到前一句已用过的位置。
                # 仅顺序重定位纯标点，允许去掉其外围空白；原文字符必须完全相同。
                punctuation = span.sent.strip()
                if (sum(not c.isspace() for c in punctuation) < 2
                        or any(not c.isspace() and c not in '.?!' for c in punctuation)):
                    raise IdentityError("Sentence splitter changed source positions or text")
                start = candidate.text.find(punctuation, previous)
                if start < 0:
                    raise IdentityError("Sentence splitter repeated source text")
                end = start + len(punctuation)
            if candidate.text[previous:start].strip():
                raise IdentityError("Sentence splitter omitted non-whitespace source text")
            result.append((start, end))
            previous = end
        if candidate.text[previous:].strip():
            raise IdentityError("Sentence splitter omitted trailing source text")
        return tuple(result)

    def extract(self, question: str, sentences: Sequence[Sentence]) -> RawOutput:
        payload = [{"id": row.local_id, "candidate_id": row.candidate_id, "text": row.text} for row in sentences]
        return self.backend.generate(_messages(EXTRACTOR_SYSTEM_PROMPT, question, "SENTENCES", payload),
                                     role="extractor", config=self.configs["extractor"])

    def judge(self, question: str, evidence: Sequence[Evidence]) -> RawOutput:
        return self.backend.generate(_messages(SUFF_SYSTEM_PROMPT, question, "CONTEXT", _evidence_payload(evidence)),
                                     role="judge", config=self.configs["judge"])

    def answer(self, question: str, evidence: Sequence[Evidence], *, document_selection_history=None) -> RawOutput:
        payload = _evidence_payload(evidence)
        mapping = self.answer_citation_id_map(evidence)
        if mapping is not None:
            inverse = {value: key for key, value in mapping.items()}
            for row in payload:
                row["evidence_id"] = inverse[row["evidence_id"]]
        extras = {}
        if self.document_order_mode == "per_turn":
            extras["document_selection_history"] = document_order_payload(document_selection_history, evidence)
        elif document_selection_history is not None:
            raise ValueError("Document selections require explicit per_turn mode")
        return self.backend.generate(_messages(self.answer_system_prompt, question, "EVIDENCE", payload, **extras),
                                     role="reasoner", config=self.configs["reasoner"])

    def answer_citation_id_map(self, evidence):
        return make_citation_id_map(evidence, self.citation_id_mode)


class ModelPorts:
    simulation = False

    def __init__(self, retriever, selector: SetRSelector, roles: QwenRoles):
        if (retriever.encoder.spec.simulation or not selector.backend.model_weights_loaded
                or not roles.backend.model_weights_loaded):
            raise ValueError("Real model ports cannot use fake encoders or generation backends")
        self.retriever, self.selector, self.roles = retriever, selector, roles
        self.runtime = {"model_weights_loaded": True, "gpu_used": True}

    def retrieve(self, query, turn): return self.retriever.retrieve(query, turn)
    def select(self, question, candidates): return self.selector.select(question, candidates)
    def split(self, candidate): return self.roles.split(candidate)
    def extract(self, question, sentences): return self.roles.extract(question, sentences)
    def judge(self, question, evidence): return self.roles.judge(question, evidence)
    @property
    def document_order_mode(self): return self.roles.document_order_mode
    def answer(self, question, evidence, **kwargs): return self.roles.answer(question, evidence, **kwargs)
    def answer_citation_id_map(self, evidence): return self.roles.answer_citation_id_map(evidence)
