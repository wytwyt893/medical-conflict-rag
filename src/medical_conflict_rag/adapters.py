"""Text adapters for the CPU prototype; no tokenizer/model imports.

SetR template: read-only legacy SetR/eval_setr_50.py.
Strict parser: read-only legacy experiments/medical_setr/20_evaluation/00_validate_selector.py.
The pure parse_response function below is reused verbatim; the upstream module
is never imported because other legacy files contain GPU launch code.
S2G JSON contracts follow third_party/S2G-RAG-checkout at a891e5652a8521e4ddbea1fa76771ff6819819e7.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict
from typing import Sequence

from .contracts import (Answer, Candidate, Evidence, GapItem, IdentityError, OutputFormatError,
                        RawOutput, Sentence, Verdict)

LEGACY_SOURCES = {'SetR/eval_setr_50.py': 'b241531af9de2ca96468249910fd2ba8b80edbde12202052850a436786b8b1fb', 'experiments/medical_setr/20_evaluation/00_validate_selector.py': '2b15e5204b5c3d4c6a582cf9351e8148d34f271e206c6740f65518ee1a7a5fa3'}
SYSTEM_PROMPT = 'You are RankLLM, an intelligent assistant that can rank and select passages based on their relevancy to the query.'
USER_TEMPLATE = "I will provide you with {num} passages, each indicated by a numerical identifier []. Select the passages based on their relevance to the search query: {question}.\n\n{context}\n\n\nSearch Query: {question}\n\n\nPlease follow the steps below:\nStep 1. Please list up the information requirements to answer the query.\nStep 2. for each requirement in Step 1, find the passages that has the information of the requirement.\nStep 3. Choose the passages that mostly covers clear and diverse informations to answer the query. Number of passages is unlimited. The format of final output should be '### Final Selection: [] []', e.g., ### Final Selection: [4] [2]."
PARSER_POLICY = 'anchored_final_selection_v2'

def require(condition, message):
    if not condition:
        raise OutputFormatError(message)


def parse_response(text, count, finish_reason="stop"):
    """Parse model output, never silently repair IDs or alter historical results.

    Only standalone, unfenced headings are authoritative. Identical ordered
    selections may be repeated; conflicting selections must be manually reviewed.
    Invalid output has selected_ids=None, distinct from a valid empty selection.
    """
    require(isinstance(text, str) and type(count) is int and 1 <= count <= 20,
            "Parser requires text and the actual candidate count (1..20)")
    # Preserve the historical parser exactly as a diagnostic, NOT the primary selection.
    legacy_marker = re.search(r"###\s*Final Selection\s*:\s*(.*)", text, re.I)
    legacy_raw = [int(x) for x in re.findall(r"\[(\d+)\]", legacy_marker[1])] if legacy_marker else []
    legacy = list(dict.fromkeys(x for x in legacy_raw if 1 <= x <= count))
    pattern = r"^[ \t]*(?:#{1,6}[ \t]*)?Final Selection[ \t]*:[ \t]*([^\n\r]*)"
    markers, ignored, fence, offset = [], 0, None, 0
    for line in text.splitlines(keepends=True):
        fence_line = re.match(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$", line.rstrip("\r\n"))
        if fence_line:
            delimiter, suffix = fence_line.groups()
            if fence is None:
                fence = (delimiter[0], len(delimiter))
            elif delimiter[0] == fence[0] and len(delimiter) >= fence[1] and not suffix.strip():
                fence = None
        match = re.match(pattern, line, re.I)
        if match and fence is None:
            payload = match[1].strip()
            markers.append({"payload": payload, "ids": [int(x) for x in re.findall(r"\[(\d+)\]", payload)],
                            "start": offset, "end": offset + match.end()})
        elif match or re.match(r"^[ \t]*>[ \t]*(?:#{1,6}[ \t]*)?Final Selection[ \t]*:", line, re.I):
            ignored += 1
        offset += len(line)
    raw = markers[-1]["ids"] if markers else []
    errors, warnings = [], []
    if not markers:
        errors.append("missing_final_selection")
    for marker in markers:
        if not re.fullmatch(r"(?:\[\d+\][ \t]*)+|\[\]", marker["payload"]):
            errors.append("malformed_final_selection")
        if any(x < 1 or x > count for x in marker["ids"]):
            errors.append("out_of_range_id")
        if len(marker["ids"]) != len(set(marker["ids"])):
            errors.append("duplicate_selected_id")
    if len(markers) > 1:
        if any(marker["ids"] != raw for marker in markers):
            errors.append("conflicting_final_selections")
        else:
            warnings.append("repeated_identical_final_selection")
        if any(text[a["end"]:b["start"]].strip() for a, b in zip(markers, markers[1:])):
            errors.append("text_between_final_selections")
    if markers:
        if text[markers[-1]["end"]:].strip():
            errors.append("text_after_final_selection")
    if finish_reason != "stop":
        errors.append("not_naturally_stopped")
    if ignored:
        warnings.append("quoted_or_fenced_selection_ignored")
    errors = list(dict.fromkeys(errors))
    # Repeated blocks are warnings, not a new relevance/metric rule.
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= 40]
    repeated = any(n >= 4 for n in Counter(lines).values())
    usable = not errors
    return {"parser_policy": PARSER_POLICY,
            "selection_status": "invalid_output" if errors else ("valid_selection" if raw else "valid_empty"),
            "selected_ids": list(raw) if usable else None,
            "final_selection_occurrences": [marker["ids"] for marker in markers],
            "ignored_quoted_or_fenced_headers": ignored, "warnings": warnings,
            "legacy_parseable": bool(legacy_marker), "legacy_selected_ids": legacy,
            "raw_selected_ids": raw, "strict_usable": not errors,
            "valid_empty": not errors and not raw, "errors": errors,
            "legacy_strict_disagree": bool(markers) and (not legacy_marker or legacy != raw),
            "repeated_line_warning": repeated}


def build_setr_messages(question: str, candidates: Sequence[Candidate]) -> list[dict]:
    require(1 <= len(candidates) <= 20, "SetR needs 1..20 actual candidates")
    # Historical rendering only; original text and offsets stay in History.
    numbered = [f'[{index}] ' + re.sub(r"\n+", " ", item.text.strip())
                for index, item in enumerate(candidates, start=1)]
    user = USER_TEMPLATE.format(num=len(candidates), question=question,
                                context="\n\n\n".join(numbered))
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_selection(raw: RawOutput, count: int) -> tuple[tuple[int, ...], dict]:
    audit = parse_response(raw.text, count, raw.finish_reason)
    if not audit["strict_usable"]:
        raise OutputFormatError(",".join(audit["errors"]))
    return tuple(audit["selected_ids"]), audit


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def strict_json(raw: RawOutput) -> dict:
    require(raw.finish_reason == "stop", "Generation did not stop naturally")
    try:
        value = json.loads(raw.text, object_pairs_hook=_unique_object)
    except (ValueError, TypeError) as exc:
        raise OutputFormatError("Invalid JSON object") from exc
    require(isinstance(value, dict), "Expected one JSON object")
    return value


def parse_extraction(raw: RawOutput, sentences: Sequence[Sentence]) -> tuple[Sentence, ...]:
    payload = strict_json(raw)
    ids = payload.get("evidence_global_ids")
    require(isinstance(ids, list), "evidence_global_ids must be an array")
    require(all(type(item) is int for item in ids), "Sentence IDs must be integers")
    require(len(ids) == len(set(ids)), "Duplicate sentence IDs")
    mapping = {item.local_id: item for item in sentences}
    require(all(item in mapping for item in ids), "Sentence ID outside this call")
    return tuple(mapping[item] for item in ids)


def parse_verdict(raw: RawOutput) -> Verdict:
    payload = strict_json(raw)
    sufficient, gaps = payload.get("sufficient"), payload.get("gap_items")
    require(type(sufficient) is bool, "sufficient must be a JSON boolean")
    require(isinstance(gaps, list), "gap_items must be an array")
    require(not sufficient or not gaps, "A sufficient verdict must have no gaps")
    items = []
    for gap in gaps:
        require(isinstance(gap, dict), "Gap must be an object")
        keys = ("category", "target", "slot", "description")
        require(all(type(gap.get(key)) is str for key in keys), "Missing/invalid gap field")
        require(gap["category"] in {"bridge_entity", "attribute", "relation", "evidence_span", "other"},
                "Unknown gap category")
        items.append(GapItem(**{key: gap[key] for key in keys}))
    return Verdict(sufficient, tuple(items))


def build_query(question: str, gaps: Sequence[GapItem], *, mode: str = "legacy_keywords") -> str:
    """旧模式保持原查询；新模式完整传递语义字段，不补写定义、不调用模型或截断。"""
    if mode not in {"legacy_keywords", "full_gap_v1"}:
        raise ValueError("Unknown gap-to-query mode")
    if mode == "full_gap_v1":
        if not gaps:
            return question
        details = [f"Gap {i}:\nTarget: {gap.target}\nSlot: {gap.slot}\nRequirement: {gap.description}"
                   for i, gap in enumerate(gaps, 1)]
        return question + "\n\nMISSING INFORMATION TO RETRIEVE:\n" + "\n\n".join(details)
    phrases = []
    for gap in gaps:
        phrase = f"{gap.target.strip()} {gap.slot.strip()}" if gap.target.strip() and gap.slot.strip() else gap.description.strip()
        if phrase:
            phrases.append(phrase)
    return question + (" " + " ".join(phrases) if phrases else "")


def make_citation_id_map(visible_evidence: Sequence[Evidence], mode: str) -> dict[str, str] | None:
    """Call-local transport aliases; persistent evidence identities never change."""
    if mode == "stable":
        return None
    if mode != "call_local":
        raise ValueError("Choose stable or call_local citation identifiers explicitly")
    ids = [item.evidence_id for item in visible_evidence]
    if len(ids) != len(set(ids)):
        raise IdentityError("Evidence view contains duplicate stable identities")
    return {"E" + str(index): key for index, key in enumerate(ids, 1)}


def parse_answer(raw: RawOutput, visible_evidence: Sequence[Evidence], *,
                 citation_id_map: dict[str, str] | None = None) -> Answer:
    payload = strict_json(raw)
    answer, citations = payload.get("answer"), payload.get("citation_ids")
    require(type(answer) is str and bool(answer.strip()), "answer must be nonempty text")
    require(isinstance(citations, list) and all(type(item) is str for item in citations),
            "citation_ids must be an array of evidence IDs")
    require(len(citations) == len(set(citations)), "Duplicate answer citations")
    allowed = {item.evidence_id for item in visible_evidence}
    if citation_id_map is not None:
        if (type(citation_id_map) is not dict or not all(type(key) is str and type(value) is str
                for key, value in citation_id_map.items()) or set(citation_id_map.values()) != allowed
                or len(citation_id_map) != len(allowed)):
            raise IdentityError("Citation map must bijectively identify this exact evidence view")
        require(set(citations) <= set(citation_id_map), "Answer cites an unknown call-local identifier")
        citations = [citation_id_map[key] for key in citations]
    else:
        require(set(citations) <= allowed, "Answer cites evidence outside its visible input")
    return Answer(answer, tuple(citations))
