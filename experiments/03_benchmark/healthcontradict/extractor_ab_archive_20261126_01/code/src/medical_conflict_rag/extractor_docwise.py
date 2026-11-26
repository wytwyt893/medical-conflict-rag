"""Strict document-wise extractor; original ports and prompts are reused."""

from collections import OrderedDict
from dataclasses import asdict

from .adapters import parse_extraction
from .contracts import IdentityError


def extract_document_wise(question, sentences, selected, ports, call_log):
    """
    Group globally numbered sentences by SourceRef.document_id.
    Fail closed: no fallback to joint extraction or silent ID repair.
    """
    candidates = {}
    for candidate in selected:
        cid = candidate.candidate_id
        if cid in candidates:
            raise IdentityError("Duplicate selected candidate ID")
        candidates[cid] = candidate

    groups = OrderedDict()
    seen_sentence_ids = set()

    for sentence in sentences:
        sid = sentence.local_id
        cid = sentence.candidate_id

        if sid in seen_sentence_ids:
            raise IdentityError("Duplicate global sentence ID")
        if cid not in candidates:
            raise IdentityError("Sentence outside selected candidates")

        seen_sentence_ids.add(sid)
        document_id = candidates[cid].source.document_id
        groups.setdefault(document_id, []).append(sentence)

    picked = []
    picked_ids = set()

    for document_id, rows in groups.items():
        group = tuple(rows)

        record = {
            "document_id": document_id,
            "sentence_count": len(group),
            "candidate_ids": list(dict.fromkeys(
                sentence.candidate_id for sentence in group
            )),
            "allowed_global_ids": [
                sentence.local_id for sentence in group
            ],
            "raw": None,
            "selected_global_ids": None,
            "status": "started",
        }
        call_log.append(record)

        try:
            # Original Extractor implementation, same system prompt.
            raw = ports.extract(question, group)
            record["raw"] = asdict(raw)

            # Validate IDs against THIS document's sentence subset.
            parsed = parse_extraction(raw, group)

            for sentence in parsed:
                if sentence.local_id in picked_ids:
                    raise IdentityError(
                        "Evidence sentence selected more than once"
                    )
                picked_ids.add(sentence.local_id)
                picked.append(sentence)

            record["selected_global_ids"] = [
                sentence.local_id for sentence in parsed
            ]
            record["status"] = "validated"

        except Exception as error:
            record["status"] = "failed"
            record["error_type"] = type(error).__name__
            record["error"] = str(error)
            raise

    return tuple(picked)
