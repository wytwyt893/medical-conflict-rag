#!/usr/bin/env python3
"""CPU-only historical Judge A/B replay feasibility audit."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
SEL = ROOT / (
    "artifacts/runs/02_research/"
    "extractor_validation_20261125_01"
)
EXT = SEL / "evaluation_abc_v1"
PRE = SEL / "preflight_v3"
OUT = SEL / "judge_replay_preflight_v2"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f if line.strip()
        ]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hash_modes(raw):
    """Verify using recognized historical JSONL hash formats."""
    obj = json.loads(raw)

    variants = {
        "with_newline": sha(raw),
        "without_newline": sha(raw.rstrip(b"\r\n")),
        "stripped": sha(raw.strip()),
    }

    for ensure in (False, True):
        for sorted_keys in (False, True):
            for compact in (False, True):
                opts = {
                    "ensure_ascii": ensure,
                    "sort_keys": sorted_keys,
                }
                if compact:
                    opts["separators"] = (",", ":")

                key = (
                    f"json_ascii{int(ensure)}"
                    f"_sorted{int(sorted_keys)}"
                    f"_compact{int(compact)}"
                )
                encoded = json.dumps(
                    obj, **opts
                ).encode("utf-8")
                variants[key] = sha(encoded)

    return obj, variants


def read_call_ref(ref):
    path = Path(ref["path"])
    if not path.is_absolute():
        path = ROOT / path

    path = path.resolve()

    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError("Call path outside project")

    line_number = int(ref["line"])
    assert line_number >= 1

    with path.open("rb") as f:
        for i, raw in enumerate(f, 1):
            if i != line_number:
                continue

            call, variants = hash_modes(raw)
            expected = ref.get("row_sha256")

            matches = [
                name for name, value in variants.items()
                if value == expected
            ]

            if not matches:
                raise ValueError(
                    f"Judge SHA256 mismatch: {path}:{i}"
                )

            return call, matches[0]

    raise ValueError(
        f"Judge line not found: {path}:{line_number}"
    )


def analyze_case(replay, baseline, prepared):
    idx = replay["sample_index"]

    assert idx == baseline["sample_index"]
    assert idx == prepared["sample_index"]
    assert replay["question_id"] == prepared["question_id"]
    assert baseline["B"]["all_groups_strict_valid"]

    # 从冻结的历史调用引用读取 Judge。
    ref = replay["judge_call_ref"]
    judge, hash_method = read_call_ref(ref)

    assert judge["question_id"] == prepared["question_id"]
    assert judge["role"] == "judge"
    assert judge["do_sample"] is False

    messages = judge["messages"]
    assert isinstance(messages, list)
    assert messages[-1]["role"] == "user"

    payload = json.loads(messages[-1]["content"])
    assert isinstance(payload, dict)

    evidence = payload.get("CONTEXT")

    if not isinstance(evidence, list):
        raise ValueError(
            "Judge CONTEXT missing; "
            f"payload keys={list(payload)}"
        )

    assert all(isinstance(x, dict) for x in evidence)

    # 还原原始 Extractor 输入的 Sentence ID 映射。
    sentences = {}

    for part in prepared["parts"]:
        source = json.loads(
            part["B"]["messages"][-1]["content"]
        )

        for s in source["SENTENCES"]:
            sid = s["id"]
            assert sid not in sentences

            sentences[sid] = {
                "candidate_id": s["candidate_id"],
                "text": s["text"],
                "document_id": part["document_id"],
            }

    original_ids = set(
        prepared["baseline_A"]["historical_effective_ids"]
    )
    new_ids = set(
        baseline["B"]["merged_ids_if_all_valid"]
    )

    assert original_ids <= sentences.keys()
    assert new_ids <= sentences.keys()

    # 通过来源和句子原文匹配历史 Judge 输入。
    # 此处仅作映射审计，不修改原文。
    lookup = defaultdict(list)

    for sid in original_ids:
        s = sentences[sid]
        key = (
            s["candidate_id"],
            s["text"].strip(),
        )
        lookup[key].append(sid)

    matched = set()
    ambiguous = 0

    for ev in evidence:
        text = ev.get("text")
        key = (
            ev.get("candidate_id"),
            text.strip() if isinstance(text, str) else None,
        )

        candidates = lookup.get(key, [])

        if len(candidates) == 1:
            matched.add(candidates[0])
        elif len(candidates) > 1:
            ambiguous += 1

    unmatched = sorted(original_ids - matched)

    return {
        "sample_index": idx,
        "dataset": prepared["dataset"],
        "round_number": prepared["round_number"],
        "judge_ref": ref,
        "judge_hash_method": hash_method,
        "judge_asset_id": judge.get("asset_id"),
        "judge_config": judge.get("config"),
        "judge_input_tokens": judge.get("input_tokens"),
        "judge_payload_keys": list(payload),
        "judge_evidence_item_keys": sorted({
            k for item in evidence
            for k in item.keys()
        }),
        "judge_evidence_count": len(evidence),
        "historical_A_sentence_count": len(original_ids),
        "new_B_sentence_count": len(new_ids),
        "A_sentences_matched": len(matched),
        "A_sentences_unmatched": unmatched,
        "ambiguous_matches": ambiguous,
        "possible_extra_or_previous_evidence": (
            len(evidence) > len(matched)
        ),
        "ready_for_exact_replacement": (
            not unmatched
            and not ambiguous
            and len(evidence) == len(matched)
        ),
        "judge_messages_sha256": sha(
            json.dumps(
                messages,
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ),
    }


def main():
    upstream = load(PRE / "preflight_report.json")

    assert upstream["replayable"] == 40
    assert not upstream["failures"]

    summary = load(EXT / "summary_latest.json")

    assert summary["overview"]["completed_cases_B_C"] == [
        40, 40
    ]

    cases = {
        x["sample_index"]: x
        for x in summary["cases"]
    }

    replay = load_jsonl(
        PRE / "replay_manifest.jsonl"
    )

    assert len(cases) == len(replay) == 40

    results = []

    for item in replay:
        i = item["sample_index"]

        try:
            prepared = load(
                EXT / "prepared" / f"sample_{i:02d}.json"
            )

            result = analyze_case(
                item, cases[i], prepared
            )
            result["error"] = None

        except Exception as e:
            result = {
                "sample_index": i,
                "dataset": item.get("dataset"),
                "error": f"{type(e).__name__}: {e}",
            }

        results.append(result)

    successful = [
        x for x in results if x["error"] is None
    ]
    failures = [
        x for x in results if x["error"] is not None
    ]
    exact = [
        x for x in successful
        if x["ready_for_exact_replacement"]
    ]
    extra = [
        x for x in successful
        if x["possible_extra_or_previous_evidence"]
    ]

    shapes = Counter(
        str(x["judge_evidence_item_keys"])
        for x in successful
    )

    report = {
        "total_cases": len(results),
        "judge_calls_verified": len(successful),
        "exact_A_evidence_mapping_cases": len(exact),
        "possible_extra_evidence_cases": len(extra),
        "judge_evidence_shapes": dict(shapes),
        "results": results,
    }

    OUT.mkdir(parents=True, exist_ok=True)

    path = OUT / "report.json"
    content = json.dumps(
        report, ensure_ascii=False, indent=2
    ) + "\n"

    if path.exists():
        assert path.read_text(encoding="utf-8") == content
    else:
        path.write_text(content, encoding="utf-8")

    print("\n===== Judge A/B CPU 预检 =====")
    print(
        "历史 Judge 调用定位:",
        len(successful), "/40"
    )
    print(
        "A 证据能够完整映射:",
        len(exact), "/40"
    )
    print(
        "可能包含额外或跨轮证据:",
        len(extra)
    )
    print("证据对象字段结构:", dict(shapes))

    for x in results:
        if x["error"]:
            print(
                f"[FAIL] Sample {x['sample_index']:02d}: "
                f"{x['error']}"
            )
        elif (
            x["A_sentences_unmatched"]
            or x["possible_extra_or_previous_evidence"]
        ):
            print(
                f"[CHECK] Sample {x['sample_index']:02d}: "
                f"Judge={x['judge_evidence_count']} "
                f"A={x['historical_A_sentence_count']} "
                f"matched={x['A_sentences_matched']} "
                f"unmatched={x['A_sentences_unmatched']}"
            )

    print("\n报告:", path)
    print("未运行 GPU，未替换 Judge 证据")


if __name__ == "__main__":
    main()
