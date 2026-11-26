#!/usr/bin/env python3
"""Strict CPU-only construction of historical A / counterfactual B Judge inputs."""

import copy
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

from preflight_judge_replay_ab_v2 import read_call_ref

ROOT = Path("/data/wyt/medical_conflict_rag")
BASE = ROOT / (
    "artifacts/runs/02_research/"
    "extractor_validation_20261125_01"
)
EXT = BASE / "evaluation_abc_v1"
AUDIT = ROOT / (
    "artifacts/runs/02_research/"
    "18_extractor_failure_attribution/"
    "audit_20261120_01/"
    "extractor_failure_cases.jsonl"
)
OUT = BASE / "judge_replay_inputs_ab_v2"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f if line.strip()
        ]


def sha(obj):
    raw = json.dumps(
        obj, ensure_ascii=False, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def unique_evidence(rows):
    result = OrderedDict()
    for ev in rows:
        eid = ev["evidence_id"]
        if eid in result:
            assert result[eid] == ev, (
                f"Stable Evidence ID collision: {eid}"
            )
        else:
            result[eid] = copy.deepcopy(ev)
    return result


def make_evidence(sentence, candidates):
    """Reproduce Evidence.from_sentence() exactly."""
    cid = sentence["candidate_id"]
    assert cid in candidates

    candidate = candidates[cid]
    text = sentence["quote"]
    start = sentence["start"]
    end = sentence["end"]
    source = candidate["source"]

    assert isinstance(start, int)
    assert isinstance(end, int)
    assert candidate["text"][start:end] == text
    assert source["document_id"] == sentence["document_id"]
    assert candidate["document_id"] == sentence["document_id"]

    identity = [cid, source, start, end, text]

    digest = hashlib.sha256(
        json.dumps(
            identity,
            ensure_ascii=False,
            sort_keys=True
        ).encode("utf-8")
    ).hexdigest()

    return {
        "evidence_id": "ev:" + digest,
        "candidate_id": cid,
        "start": start,
        "end": end,
        "text": text,
        "source": copy.deepcopy(source),
    }


def judge_row(ev):
    src = ev["source"]
    return {
        "evidence_id": ev["evidence_id"],
        "text": ev["text"],
        "candidate_id": ev["candidate_id"],
        "document_id": src["document_id"],
        "version": src["version"],
        "date": src["date"],
        "section_path": copy.deepcopy(src["section_path"]),
    }


def merged_metadata(original_meta, prepared, context):
    """Use real historical/source metadata, never invented values."""
    docs = {}
    sources = {}

    def insert(mapping, key, value):
        if key in mapping:
            assert mapping[key] == value, (
                f"Inconsistent source metadata: {key}"
            )
        else:
            mapping[key] = copy.deepcopy(value)

    for row in original_meta["documents"]:
        insert(docs, row["document_id"], row)

    for row in original_meta["candidate_sources"]:
        insert(sources, row["candidate_id"], row)

    for part in prepared["parts"]:
        payload = json.loads(
            part["B"]["messages"][-1]["content"]
        )
        meta = payload["SOURCE_METADATA"]

        for row in meta["documents"]:
            insert(docs, row["document_id"], row)

        for row in meta["candidate_sources"]:
            insert(sources, row["candidate_id"], row)

    visible_candidates = OrderedDict()
    visible_documents = OrderedDict()

    for ev in context:
        cid = ev["candidate_id"]
        doc = ev["document_id"]

        assert cid in sources, f"Unknown candidate: {cid}"
        assert doc in docs, f"Unknown document: {doc}"
        assert sources[cid]["document_id"] == doc

        visible_candidates[cid] = True
        visible_documents[doc] = True

    # Retain the original metadata order where possible.
    old_candidate_order = [
        x["candidate_id"]
        for x in original_meta["candidate_sources"]
        if x["candidate_id"] in visible_candidates
    ]
    old_document_order = [
        x["document_id"]
        for x in original_meta["documents"]
        if x["document_id"] in visible_documents
    ]

    candidate_order = list(dict.fromkeys(
        old_candidate_order + list(visible_candidates)
    ))
    document_order = list(dict.fromkeys(
        old_document_order + list(visible_documents)
    ))

    assert set(candidate_order) == set(visible_candidates)
    assert set(document_order) == set(visible_documents)

    return {
        "documents": [
            copy.deepcopy(docs[k])
            for k in document_order
        ],
        "candidate_sources": [
            copy.deepcopy(sources[k])
            for k in candidate_order
        ],
    }


def validate_metadata(context, meta):
    ids = [e["evidence_id"] for e in context]
    assert len(ids) == len(set(ids))

    cand = {}
    for ev in context:
        cid = ev["candidate_id"]
        doc = ev["document_id"]
        if cid in cand:
            assert cand[cid] == doc
        cand[cid] = doc

    sources = {
        e["candidate_id"]: e["document_id"]
        for e in meta["candidate_sources"]
    }
    docs = {
        e["document_id"]
        for e in meta["documents"]
    }

    assert len(sources) == len(meta["candidate_sources"])
    assert len(docs) == len(meta["documents"])
    assert sources == cand
    assert docs == set(cand.values())


def make_request(call, messages):
    return {
        "role": "judge",
        "question_id": call["question_id"],
        "asset_id": call.get("asset_id"),
        "do_sample": call["do_sample"],
        "config": copy.deepcopy(call["config"]),
        "messages": copy.deepcopy(messages),
    }


def main():
    manifest = {
        x["sample_index"]: x
        for x in read_jsonl(
            BASE / "validation_manifest.jsonl"
        )
    }
    replay = {
        x["sample_index"]: x
        for x in read_jsonl(
            BASE / "preflight_v3/replay_manifest.jsonl"
        )
    }
    summary = read_json(EXT / "summary_latest.json")
    cases = {
        x["sample_index"]: x
        for x in summary["cases"]
    }

    assert len(manifest) == len(replay) == len(cases) == 40

    needed_lines = {
        int(m["audit_line"]) for m in manifest.values()
    }
    audit_rows = {}

    with AUDIT.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line_no in needed_lines:
                audit_rows[line_no] = json.loads(line)

    assert set(audit_rows) == needed_lines

    files = {}
    report = []
    totals = {
        "A_exact_reconstructed": 0,
        "A_judge_view_exact": 0,
        "A_metadata_valid": 0,
        "B_inputs_valid": 0,
        "A_total_context": 0,
        "B_total_context": 0,
    }

    for idx in sorted(manifest):
        m = manifest[idx]
        case = cases[idx]
        prepared = read_json(
            EXT / "prepared" / f"sample_{idx:02d}.json"
        )
        audit = audit_rows[int(m["audit_line"])]
        ri = int(m["round_index_zero_based"])
        rd = audit["rounds"][ri]

        assert rd["evidence_view_policy"] == "accumulate"
        assert case["B"]["all_groups_strict_valid"]
        assert prepared["question_id"] == m["question_id"]

        call, hash_method = read_call_ref(
            replay[idx]["judge_call_ref"]
        )
        assert call["role"] == "judge"
        assert call["question_id"] == m["question_id"]
        assert call["do_sample"] is False

        messages_a = copy.deepcopy(call["messages"])
        assert [x["role"] for x in messages_a] == [
            "system", "user"
        ]

        payload_a = json.loads(messages_a[-1]["content"])

        assert set(payload_a) == {
            "ORIGINAL QUESTION",
            "CONTEXT",
            "SOURCE_METADATA",
        }

        # Keep the exact historical serialization for A.
        # B must use the same JSON serialization convention.
        canonical_a = json.dumps(
            payload_a, ensure_ascii=False
        )
        assert canonical_a == messages_a[-1]["content"], (
            f"Sample {idx:02d}: "
            "Judge original JSON serialization differs"
        )

        # Reconstruct candidates and sentence registry.
        candidates = {}
        for chunk in rd["selected_chunks"]:
            cid = chunk["candidate_id"]
            if cid in candidates:
                assert candidates[cid] == chunk
            else:
                candidates[cid] = chunk

        registry = {}
        for sent in rd["sentence_registry"]:
            sid = sent["extractor_local_id"]
            assert sid not in registry

            registry[sid] = make_evidence(
                sent, candidates
            )

        # Validate against the frozen Extractor input.
        frozen_sentences = {}

        for part in prepared["parts"]:
            prompt = json.loads(
                part["B"]["messages"][-1]["content"]
            )
            for sent in prompt["SENTENCES"]:
                sid = sent["id"]
                assert sid not in frozen_sentences
                frozen_sentences[sid] = sent

        assert set(registry) == set(frozen_sentences)

        for sid, sent in frozen_sentences.items():
            ev = registry[sid]
            assert ev["candidate_id"] == sent["candidate_id"]
            assert ev["text"] == sent["text"]

        # A: strict recreation of current-round extraction.
        original_a = rd["extracted_evidence"] or []
        a_ids = case["historical_A_ids"]

        reconstructed_a = [
            registry[sid] for sid in a_ids
        ]

        actual_a_map = unique_evidence(original_a)
        rebuilt_a_map = unique_evidence(reconstructed_a)

        assert dict(actual_a_map) == dict(rebuilt_a_map), (
            f"Sample {idx:02d}: A Evidence reconstruction mismatch"
        )
        totals["A_exact_reconstructed"] += 1

        # Recreate the previous visible evidence in original order.
        historical = []
        for previous in audit["rounds"][:ri]:
            historical.extend(
                previous.get("extracted_evidence") or []
            )

        previous_view = unique_evidence(historical)

        # A: accumulate + deduplicate by Evidence ID.
        expected_a = unique_evidence(
            list(previous_view.values()) + original_a
        )
        expected_a_rows = list(expected_a.values())

        assert expected_a_rows == rd["judge_evidence_view"]
        assert [
            judge_row(x) for x in expected_a_rows
        ] == payload_a["CONTEXT"], (
            f"Sample {idx:02d}: Historical Judge mismatch"
        )
        totals["A_judge_view_exact"] += 1

        validate_metadata(
            payload_a["CONTEXT"],
            payload_a["SOURCE_METADATA"],
        )
        totals["A_metadata_valid"] += 1

        # B: rebuild precisely from frozen Document-wise IDs.
        b_ids = case["B"]["merged_ids_if_all_valid"]
        assert isinstance(b_ids, list)
        assert len(b_ids) == len(set(b_ids))
        assert set(b_ids) <= set(registry)

        current_b = [
            registry[sid] for sid in b_ids
        ]

        b_view = unique_evidence(
            list(previous_view.values()) + current_b
        )
        b_rows = list(b_view.values())
        b_context = [judge_row(x) for x in b_rows]

        b_meta = merged_metadata(
            payload_a["SOURCE_METADATA"],
            prepared,
            b_context,
        )
        validate_metadata(b_context, b_meta)

        payload_b = copy.deepcopy(payload_a)
        payload_b["CONTEXT"] = b_context
        payload_b["SOURCE_METADATA"] = b_meta

        # Same question and all other top-level fields.
        assert payload_b["ORIGINAL QUESTION"] == (
            payload_a["ORIGINAL QUESTION"]
        )

        messages_b = copy.deepcopy(messages_a)
        messages_b[-1]["content"] = json.dumps(
            payload_b, ensure_ascii=False
        )

        assert messages_b[0] == messages_a[0]
        assert json.loads(
            messages_b[-1]["content"]
        ) == payload_b

        # Current-round A may be absent in B, but previous
        # history must always be retained.
        assert set(previous_view) <= set(b_view)

        request_a = make_request(call, messages_a)
        request_b = make_request(call, messages_b)

        for key in (
            "role", "question_id", "asset_id",
            "do_sample", "config"
        ):
            assert request_a[key] == request_b[key]

        totals["B_inputs_valid"] += 1
        totals["A_total_context"] += len(payload_a["CONTEXT"])
        totals["B_total_context"] += len(b_context)

        old_docs = {
            x["document_id"]
            for x in payload_a["SOURCE_METADATA"]["documents"]
        }
        new_docs = {
            x["document_id"]
            for x in b_meta["documents"]
        }

        report.append({
            "sample_index": idx,
            "dataset": prepared["dataset"],
            "round_index_zero_based": ri,
            "judge_hash_method": hash_method,
            "previous_evidence_count": len(previous_view),
            "A_current_count": len(original_a),
            "B_current_count": len(current_b),
            "A_judge_context_count": len(payload_a["CONTEXT"]),
            "B_judge_context_count": len(b_context),
            "new_visible_document_ids": sorted(
                new_docs - old_docs
            ),
            "A_request_sha256": sha(request_a),
            "B_request_sha256": sha(request_b),
        })

        files[f"A/sample_{idx:02d}.json"] = request_a
        files[f"B/sample_{idx:02d}.json"] = request_b

    assert all(
        totals[key] == 40
        for key in (
            "A_exact_reconstructed",
            "A_judge_view_exact",
            "A_metadata_valid",
            "B_inputs_valid",
        )
    )

    result = {
        "summary": totals,
        "cases": report,
        "design": (
            "Frozen historical A; replace only current-round "
            "Extractor evidence with Document-wise B; "
            "preserve previous accumulate state."
        ),
        "no_model_inference": True,
    }

    files["report.json"] = result

    # All 40 cases must pass BEFORE any outputs are written.
    for rel, obj in files.items():
        path = OUT / rel
        text = json.dumps(
            obj, ensure_ascii=False, indent=2
        ) + "\n"

        if path.exists():
            assert path.read_text(encoding="utf-8") == text, (
                f"Existing output differs: {path}"
            )

    for rel, obj in files.items():
        path = OUT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(
                json.dumps(
                    obj, ensure_ascii=False, indent=2
                ) + "\n",
                encoding="utf-8",
            )

    print("\n===== Judge A/B Replay 输入自检 =====")

    for key, value in totals.items():
        print(f"{key}: {value}")

    print("\n===== 重点案例 =====")
    for x in report:
        if x["sample_index"] in (1, 6, 12, 24, 31, 35):
            print(
                f"Sample {x['sample_index']:02d} "
                f"{x['dataset']} | "
                f"history={x['previous_evidence_count']} "
                f"A={x['A_judge_context_count']} "
                f"B={x['B_judge_context_count']} "
                f"new_docs={len(x['new_visible_document_ids'])}"
            )

    print("\n输出目录:", OUT)
    print("A/B 各 40 份输入；未调用模型")
    print("所有输入均使用原历史 Judge 配置")


if __name__ == "__main__":
    main()
