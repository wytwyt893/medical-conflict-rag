#!/usr/bin/env python3
"""Bridge-24 Extractor Oracle preparation. CPU only, read-only inputs."""
import hashlib
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
BENCH = ROOT / (
    "artifacts/runs/03_benchmark/hotpotqa/"
    "g2_diagnostic_24_20261128_01"
)
HIST = BENCH / "live_full_24"
EXPS = ROOT / "experiments/oracle_bridge"
AUDITS = ROOT / "artifacts/oracle_audits"

sys.path.insert(0, str(EXPS))

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    if not path.is_file():
        raise FileNotFoundError(str(path))
    if path.suffix == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return json.loads(path.read_text(encoding="utf-8"))

def write(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().casefold()

def qid(row):
    return str(row["question_id"])

def walk_strings(value, path="$", depth=0):
    if depth > 14:
        return
    if isinstance(value, dict):
        for k, v in value.items():
            yield from walk_strings(v, path + "." + str(k), depth+1)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from walk_strings(v, path + f"[{i}]", depth+1)
    elif isinstance(value, str) and len(value.strip()) > 20:
        yield path, value

def classify_path(path):
    p = path.casefold()
    if any(w in p for w in (
        "retrieval", "candidate", "document", "hit", "source"
    )):
        return "retrieval_or_candidate_text"
    if any(w in p for w in (
        "sentence_map", "extractor", "selected", "picked"
    )):
        return "extractor_related_text"
    return "other_trace_text"

def locate_support(sentence, traces):
    """Text location only; NOT a verified sentence/evidence identity."""
    target = norm(sentence)
    found = []
    for t in traces:
        turn = t.get("turn")
        for path, value in walk_strings(t):
            hay = norm(value)
            if not target or target not in hay:
                continue
            found.append({
                "turn": turn,
                "trace_path": path,
                "location_type": classify_path(path),
                "excerpt": value[:220],
            })
    return found[:20]

def unique_by_id(rows, label):
    out = {}
    for row in rows:
        key = qid(row)
        if key in out:
            raise ValueError(f"{label}: duplicate question_id={key}")
        out[key] = row
    return out

def main():
    # Existing two-question provenance and runtime preflight.
    import o6_live_runner as runner
    checked = runner.preflight()
    dry = checked[-1]

    if dry.get("status") != "DRY_RUN_PASS":
        raise RuntimeError("Existing O6 preflight did not pass")

    targets = set(dry["targets"])
    if len(targets) != 2:
        raise RuntimeError("Expected exactly two frozen Oracle targets")

    gold_path = BENCH / "gold_offline_24.jsonl"
    query_path = BENCH / "queries_24.jsonl"
    pred_path = HIST / "predictions.jsonl"
    trace_path = HIST / "traces.jsonl"
    model_path = HIST / "model_calls.jsonl"
    manifest_path = HIST / "manifest.json"

    gold = unique_by_id(read(gold_path), "gold")
    queries = unique_by_id(read(query_path), "queries")
    predictions = unique_by_id(read(pred_path), "predictions")
    traces = read(trace_path)
    model_calls = read(model_path)
    manifest = read(manifest_path)

    if not (
        len(gold) == len(queries) == len(predictions) == 24
    ):
        raise RuntimeError(
            "Bridge-24 identity coverage mismatch: "
            f"gold={len(gold)} queries={len(queries)} "
            f"predictions={len(predictions)}"
        )

    if set(gold) != set(queries) or set(gold) != set(predictions):
        raise RuntimeError("Gold/query/prediction IDs differ")

    if not targets.issubset(gold):
        raise RuntimeError("Frozen O6 target not in Bridge-24")

    grouped = defaultdict(list)
    for t in traces:
        if "question_id" not in t:
            raise RuntimeError("Trace missing question_id")
        grouped[qid(t)].append(t)

    if set(grouped) != set(gold):
        raise RuntimeError("Trace question identity mismatch")

    if sha256(trace_path) != dry["trace_sha256"]:
        raise RuntimeError("Historical trace SHA changed")
    if sha256(manifest_path) != dry["manifest_sha256"]:
        raise RuntimeError("Historical manifest SHA changed")

    for k in grouped:
        grouped[k].sort(key=lambda t: t.get("turn", 0))

    created = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )
    out = AUDITS / ("bridge24_oracle_prep_" + created)
    out.mkdir(parents=True, exist_ok=False)

    audit_rows = []
    support_rows = []
    findings = []

    for key in sorted(gold):
        g = gold[key]
        p = predictions[key]
        q = queries[key]
        ts = grouped[key]
        support_texts = g.get("supporting_texts", [])
        supporting_facts = g.get("supporting_facts", [])

        if not isinstance(support_texts, list):
            support_texts = []

        support_ids = []
        matched_support_count = 0

        for i, text in enumerate(support_texts):
            if not isinstance(text, str):
                continue

            locations = locate_support(text, ts)
            if locations:
                matched_support_count += 1

            item = {
                "question_id": key,
                "support_index": i,
                "gold_support_text": text,
                "gold_supporting_fact": (
                    supporting_facts[i]
                    if i < len(supporting_facts) else None
                ),
                "text_locations": locations,
                "text_seen_in_trace": bool(locations),
                "provenance_verified": False,
                "extractor_miss_verified": False,
                "oracle_sentence_id": None,
                "oracle_evidence_id": None,
                "note": (
                    "Text match is discovery only. Verify original "
                    "candidate identity, sentence span, and actual "
                    "Extractor omission before adding to injection."
                ),
            }
            support_rows.append(item)
            support_ids.append(i)

        if key in targets:
            stage = "EXISTING_FROZEN_O6_PLAN"
            explanation = (
                "Reuse the existing verified two-question "
                "plan; do not regenerate it."
            )
        elif not support_texts:
            stage = "NO_GOLD_SUPPORT_TEXT"
            explanation = "No supporting text supplied."
        elif matched_support_count:
            stage = "TEXT_CANDIDATES_NEED_PROVENANCE"
            explanation = (
                "Gold support text occurs somewhere in the "
                "trace. This does not prove SetR delivery or "
                "Extractor omission."
            )
        else:
            stage = "NO_EXACT_TEXT_MATCH"
            explanation = (
                "No exact normalized support text match "
                "found in trace. Inspect candidate text and "
                "sentence segmentation before attribution."
            )

        answer = p.get("answer")
        if isinstance(answer, dict):
            answer = answer.get("answer")

        audit_rows.append({
            "question_id": key,
            "question": q.get("question", p.get("question")),
            "gold_answers": g.get("answers", []),
            "baseline_answer": answer,
            "baseline_stop_reason": p.get("stop_reason"),
            "baseline_turns": p.get("turns"),
            "trace_turns": [t.get("turn") for t in ts],
            "gold_support_count": len(support_texts),
            "supports_with_text_match": matched_support_count,
            "classification": stage,
            "explanation": explanation,
            "approved_for_new_extractor_injection": False,
            "support_indices": support_ids,
        })

    # Preserve the two already-approved plans by reference.
    # Never invent evidence identities for the other 22.
    plan_pointer = {
        "existing_approved_targets": sorted(targets),
        "existing_plan_sha256": dry["plan_sha256"],
        "existing_shadow_sha256": dry["shadow_sha256"],
        "new_targets": [],
        "new_injections": [],
        "ready_for_24_question_gpu": False,
        "reason": (
            "Remaining questions require verified candidate, "
            "sentence-span and Extractor omission provenance. "
            "A Gold answer or mere support-text match is not "
            "sufficient for Extractor Oracle."
        ),
    }

    files = {
        "gold": gold_path,
        "queries": query_path,
        "baseline_predictions": pred_path,
        "baseline_traces": trace_path,
        "baseline_model_calls": model_path,
        "baseline_manifest": manifest_path,
        "live_runner": EXPS / "o6_live_runner.py",
        "oracle_pipeline": (
            ROOT / "src/medical_conflict_rag/"
            "pipeline_oracle_bridge.py"
        ),
    }

    source_hashes = {
        k: sha256(v) for k, v in files.items()
    }

    summary_counts = defaultdict(int)
    for x in audit_rows:
        summary_counts[x["classification"]] += 1

    report = {
        "phase": "BRIDGE24_EXTRACTOR_ORACLE_PREP",
        "status": "AUDIT_PREPARED_NOT_GPU_APPROVED",
        "question_count": len(audit_rows),
        "existing_verified_oracle_questions": len(targets),
        "remaining_questions": len(audit_rows) - len(targets),
        "classifications": dict(summary_counts),
        "trace_rows": len(traces),
        "historical_model_call_records": len(model_calls),
        "source_sha256": source_hashes,
        "existing_o6_preflight": dry,
        "constraints": {
            "original_g2_unchanged": True,
            "retriever_fixed": True,
            "setr_fixed": True,
            "extractor_only_intervention": True,
            "remote_api_calls_now": 0,
            "model_loads_now": 0,
            "gpu_calls_now": 0,
            "automatic_gpu_approval": False,
            "no_gold_answer_in_prompts": True,
        },
        "blocking_requirements": [
            "Verify original candidate identity for each support",
            "Verify sentence start/end and Evidence ID",
            "Verify candidate was delivered to Extractor",
            "Verify original Extractor actually omitted sentence",
            "Freeze new injection plan and verify zero-hook replay",
            "Make full-24 runner use the verified plan",
            "Approve generation budget and GPU scope separately",
        ],
    }

    write(out / "report.json", report)
    write(out / "bridge24_cases.json", audit_rows)
    write(out / "support_candidates.json", support_rows)
    write(out / "injection_plan_status.json", plan_pointer)

    with (out / "bridge24_cases.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for x in audit_rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    print("\n=== BRIDGE-24 ORACLE PREPARATION ===")
    print("STATUS =", report["status"])
    print("QUESTIONS =", len(audit_rows))
    print("EXISTING_APPROVED =", len(targets))
    print("REMAINING_TO_AUDIT =", len(audit_rows)-len(targets))
    for k, v in sorted(summary_counts.items()):
        print(k, "=", v)
    print("SOURCE_HASHES_RECORDED = YES")
    print("MODEL_LOADS = 0")
    print("GPU_CALLS = 0")
    print("REMOTE_API_CALLS = 0")
    print("GPU_APPROVED = NO")
    print("OUTPUT_DIR =", out)
    print("\nCASE_CLASSIFICATIONS:")
    for row in audit_rows:
        print(
            row["question_id"],
            row["classification"],
            f"support_matches={row['supports_with_text_match']}"
            f"/{row['gold_support_count']}"
        )

if __name__ == "__main__":
    main()
