#!/usr/bin/env python3
"""Read-only, label-free audit of a completed real-model smoke run.

Checks provenance and execution, not medical correctness or research superiority.
The generated audit is separate from the immutable prediction/trace files.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.adapters import build_setr_messages, parse_answer, parse_selection, parse_verdict
from medical_conflict_rag.contracts import Evidence, OutputFormatError, RawOutput, Sentence, SourceRef
from medical_conflict_rag.data import load_inputs
from medical_conflict_rag.paths import resolve_data_path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit(run):
    manifest = json.loads((run / "manifest.json").read_text())
    status = json.loads((run / "status.json").read_text())
    result = json.loads((run / "result.json").read_text())
    assert status["state"] == "completed", "Run has not completed"
    items, _ = load_inputs(resolve_data_path(manifest["config"]["prepared_data"], ROOT) / "inputs")
    corpus = {key: item.candidate for key, item in items.items()}
    predictions, traces, calls = (rows(run / name) for name in
                                 ("predictions.jsonl", "traces.jsonl", "model_calls.jsonl"))
    assert [row["question_id"] for row in predictions] == manifest["question_ids"]
    assert len(set(manifest["question_ids"])) == len(predictions) == result["questions"]
    source_checks = {}
    for rel, expected in manifest["source_sha256"].items():
        archived = run / "source_snapshot" / rel
        p = archived if archived.exists() else ROOT / rel
        assert hashlib.sha256(p.read_bytes()).hexdigest() == expected, rel
        source_checks[rel] = "archived_snapshot" if archived.exists() else "current_source"
    by_question = defaultdict(list)
    for trace in traces:
        assert trace["mode"] == "model_inference" and trace["gpu_used"] is True
        by_question[trace["question_id"]].append(trace)
    diagnostics = []
    checked_spans, retained_format_errors = 0, 0
    for prediction in predictions:
        qid, question = prediction["question_id"], prediction["question"]
        turns = by_question[qid]
        assert len(turns) == prediction["turns"]
        history, working, previous_visible, visible_order = set(), [], set(), []
        evidence_archive = {}
        previous_gap = []
        summaries = []
        for number, trace in enumerate(turns, 1):
            assert trace["turn"] == number
            assert trace["working_set_before"]["candidate_ids"] == working
            for hit in trace["retrieval_hits"]:
                raw = hit["candidate"]
                expected = asdict(corpus[raw["candidate_id"]])
                # JSON serializes immutable section paths as arrays.
                assert raw == json.loads(json.dumps(expected)), "Candidate source/text drift"
                history.add(raw["candidate_id"])
            pool = trace["candidate_pool"]
            ids = [row["candidate_id"] for row in pool]
            assert len(ids) <= 20 and len(ids) == len(set(ids))
            assert set(ids) <= history
            assert [row["position"] for row in pool] == list(range(1, len(pool) + 1))
            expected_messages = build_setr_messages(question, [corpus[key] for key in ids])
            assert trace["setr_messages"] == expected_messages, "SetR prompt changed"
            try:
                selected, _ = parse_selection(RawOutput(**trace["setr_raw"]), len(ids))
            except OutputFormatError:
                assert trace["stop_reason"] == "invalid_setr_output" and trace.get("format_error")
                assert trace["working_set_after"]["candidate_ids"] == working
                assert trace["working_set_update"]["committed"] is False
                retained_format_errors += 1
                summaries.append({"turn": number, "stop_reason": trace["stop_reason"], "retained_format_error": True})
                break
            assert [ids[index - 1] for index in selected] == trace["setr_selected_ids"]
            assert trace["working_set_proposed"] == trace["setr_selected_ids"]
            if trace["working_set_update"]["committed"] is False:
                assert trace["stop_reason"] == "invalid_extractor_output" and trace.get("extractor_raw")
                assert trace["working_set_after"]["candidate_ids"] == working
                retained_format_errors += 1
                summaries.append({"turn": number, "stop_reason": trace["stop_reason"], "retained_format_error": True})
                break
            assert trace["working_set_after"]["candidate_ids"] == trace["setr_selected_ids"]
            working = trace["working_set_after"]["candidate_ids"]
            for evidence in trace["extracted_evidence"]:
                candidate = corpus[evidence["candidate_id"]]
                assert candidate.candidate_id in working
                sentence = Sentence(0, candidate.candidate_id, evidence["start"], evidence["end"], evidence["text"])
                expected = asdict(Evidence.from_sentence(sentence, candidate))
                assert evidence == json.loads(json.dumps(expected)), "Evidence span/source/hash drift"
                evidence_archive[evidence["evidence_id"]] = evidence
                checked_spans += 1
            visible = [e["evidence_id"] for e in trace["judge_evidence_view"]]
            assert trace["judge_evidence_view"] == [evidence_archive[key] for key in visible]
            extracted = [e["evidence_id"] for e in trace["extracted_evidence"]]
            if trace["config"]["strategy"] == "B":
                assert visible == list(dict.fromkeys(extracted)), "Old evidence entered B view"
                assert all(evidence_archive[key]["candidate_id"] in working for key in visible)
            else:
                assert set(visible) == previous_visible | set(extracted), "A accumulation lost evidence"
            previous_visible = set(visible)
            visible_order = visible
            if number == 1:
                assert trace["retrieval_query"] == question
            elif previous_gap:
                assert trace["retrieval_query"].startswith(question)
                assert all(gap["target"] in trace["retrieval_query"] for gap in previous_gap)
            previous_gap = trace["gap_items"]
            if trace["sufficiency"] is True:
                assert not trace["gap_items"]
            if trace["stop_reason"] == "invalid_judge_output":
                try:
                    parse_verdict(RawOutput(**trace["judge_raw"]))
                except OutputFormatError:
                    retained_format_errors += 1
                else:
                    raise AssertionError("Judge was flagged invalid but strict output is valid")
            if trace.get("reasoner_evidence_view") is not None:
                assert trace["reasoner_evidence_view"] == trace["judge_evidence_view"]
            summaries.append({"turn": number, "query": trace["retrieval_query"],
                "retrieved": len(trace["retrieval_hits"]), "candidates": len(pool),
                "selected": len(working), "visible_evidence": len(visible),
                "removed_working_ids": trace["working_set_update"]["removed"],
                "sufficient": trace["sufficiency"], "stop_reason": trace["stop_reason"]})
        assert len(history) == prediction["history_count"]
        assert working == prediction["final_working_set"]
        assert prediction["final_evidence"] == [evidence_archive[key] for key in visible_order]
        evidence = []
        for raw in prediction["final_evidence"]:
            item, source = dict(raw), dict(raw["source"])
            source["section_path"] = tuple(source["section_path"])
            item["source"] = SourceRef(**source)
            evidence.append(Evidence(**item))
        if prediction["answer"]:
            assert set(prediction["answer"]["citation_ids"]) <= previous_visible
            parsed = parse_answer(RawOutput(**turns[-1]["reasoner_raw"]), evidence,
                                  citation_id_map=turns[-1].get("reasoner_citation_id_map"))
            assert prediction["answer"] == json.loads(json.dumps(asdict(parsed)))
        if prediction["stop_reason"] == "invalid_reasoner_output":
            # All evidence identities/spans were already independently validated.
            try:
                parse_answer(RawOutput(**turns[-1]["reasoner_raw"]), evidence,
                             citation_id_map=turns[-1].get("reasoner_citation_id_map"))
            except OutputFormatError:
                retained_format_errors += 1
            else:
                raise AssertionError("Answer was flagged invalid but strict output is valid")
        assert prediction["stop_reason"] == turns[-1]["stop_reason"]
        if prediction["stop_reason"] == "sufficient":
            assert turns[-1]["sufficiency"] is True
        if prediction["stop_reason"] == "max_turns":
            assert turns[-1]["sufficiency"] is False
            assert len(turns) == turns[-1]["config"]["max_turns"]
        diagnostics.append({"question_id": qid, "question": question, "turns": summaries,
                            "answer": prediction["answer"], "needs_review": prediction["needs_review"]})
    actual_counts = dict(Counter(row["role"] for row in calls))
    assert actual_counts == result["model_calls_by_role"]
    assert all(call.get("raw") is not None and call["do_sample"] is False for call in calls)
    document_order_calls_checked = 0
    if manifest["config"]["generation"].get("document_order_mode", "none") == "per_turn":
        reasoner_prompt = manifest["prompts"].get("reasoner")
        if reasoner_prompt is None:
            # TempoMed在加载MCQ角色后把实际提示写入environment，不改写原manifest。
            reasoner_prompt = json.loads((run / "environment.json").read_text())["reasoner_prompt"]
        for call in calls:
            if call["role"] != "reasoner":
                continue
            case = by_question[call["question_id"]]
            expected = [{"turn": t["turn"], "selected_candidate_ids": t["setr_selected_ids"]}
                        for t in case if t["working_set_update"]["committed"]]
            assert case[-1]["reasoner_document_selection_history"] == expected
            body = json.loads(call["messages"][1]["content"])
            assert set(body) == {"ORIGINAL QUESTION", "EVIDENCE", "document_selection_history"}
            assert body["document_selection_history"] == expected
            assert call["messages"][0]["content"] == reasoner_prompt
            mapping = case[-1].get("reasoner_citation_id_map")
            inverse = {v: k for k, v in mapping.items()} if mapping is not None else None
            expected_evidence = [{"evidence_id": inverse[e["evidence_id"]] if inverse is not None else e["evidence_id"],
                "text": e["text"], "candidate_id": e["candidate_id"], "document_id": e["source"]["document_id"],
                "version": e["source"]["version"], "date": e["source"]["date"], "section_path": e["source"]["section_path"]}
                for e in case[-1]["reasoner_evidence_view"]]
            assert body["EVIDENCE"] == expected_evidence, "Document metadata changed evidence text/order/identity"
            document_order_calls_checked += 1
    return {"status": "passed_label_free_integrity_checks", "run": str(run.relative_to(ROOT)),
        "questions": len(predictions), "turns": len(traces), "model_calls": len(calls),
        "exact_evidence_spans_checked": checked_spans, "source_files": source_checks,
        "retained_model_format_errors": retained_format_errors,
        "reasoner_document_order_calls_checked": document_order_calls_checked,
        "stop_reasons": result["stop_reasons"], "questions_needing_review": result["questions_needing_review"],
        "qa_correctness_evaluated": False, "research_effect_evaluated": False,
        "semantic_citation_support_evaluated": False, "reference_labels_read": False,
        "limits": ["Citation membership and exact quotes do not establish semantic support.",
                   ("TempoMed Smoke is a small engineering check, not a full benchmark result."
                    if "tempomed" in manifest["config"]["prepared_data"] else
                    "cpgQA is historical engineering data, not a blind medical conflict benchmark.")],
        "cases": diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--audit-name", default="integrity_audit.json")
    args = parser.parse_args()
    run = (ROOT / args.run_dir).resolve()
    if not run.is_relative_to(ROOT / "artifacts/runs"):
        raise ValueError("Expected a project run directory")
    result = audit(run)
    if Path(args.audit_name).name != args.audit_name or not args.audit_name.endswith(".json"):
        raise ValueError("Audit name must be a JSON filename, without directories")
    with (run / args.audit_name).open("x") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in {"cases", "source_files"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
