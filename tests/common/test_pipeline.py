"""C.0 contract/state tests: no models, GPU, network or original-data changes."""
from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import replace
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from medical_conflict_rag.adapters import (LEGACY_SOURCES, SYSTEM_PROMPT, USER_TEMPLATE,
                                          build_setr_messages, parse_extraction,
                                          build_query, parse_response, parse_selection, parse_verdict)
from medical_conflict_rag.contracts import (Candidate, ConflictUpdate, Evidence, IdentityError,
                                           GapItem, LoopConfig, OutputFormatError, RawOutput, Sentence,
                                           SourceRef)
from medical_conflict_rag.pipeline import (CandidateHistory, ConflictRegistry, EvidenceMemory,
                                          LoopState, WorkingSet, make_pool, run_simulation)
from medical_conflict_rag.simulation import ScriptedPorts, demo_fixture, verdict


def config(strategy="B", *, old_max=6, new_min=4, max_turns=4,
           pool_order="old_first", novelty="retrieval_batch"):
    return LoopConfig(strategy, 20, old_max if strategy == "B" else 0, new_min,
                      pool_order, novelty, max_turns)


def candidate(key, text=None, version="v1"):
    return Candidate(key, text or (key + " original text."),
                     SourceRef("source:" + key, version, dataset="cpu_fixture"),
                     {"tree_path": ["root", key]})


class PipelineTests(unittest.TestCase):
    def test_full_gap_query_preserves_conditions_and_multiple_requirements_without_invention(self):
        gaps = (GapItem('attribute', 'life expectancy', 'prognosis',
                    'Does beyond 6–9 months qualify as prolonged for this pancreatic cancer setting?'),
                GapItem('relation', '', '',
                    'Find explicit selection criteria; do not assume that a numeric threshold exists.'))
        original = 'Original question and options.'
        legacy = build_query(original, gaps)
        self.assertEqual(legacy, original + ' life expectancy prognosis ' + gaps[1].description)
        updated = build_query(original, gaps, mode='full_gap_v1')
        self.assertTrue(updated.startswith(original + '\n\n'))
        for gap in gaps:
            for detail in (gap.target, gap.slot, gap.description): self.assertIn(detail, updated)
        self.assertEqual(build_query(original, (), mode='full_gap_v1'), original)
        with self.assertRaises(ValueError): build_query(original, gaps, mode='typo')
        with self.assertRaises(ValueError): replace(config(), query_mode='typo')

    def test_full_gap_reaches_next_retrieval_and_trace_without_changing_selection_question(self):
        ports, _ = demo_fixture('A', 0)
        first_gap = GapItem('attribute', 'life expectancy', 'prognosis',
                            'Find the applicable selection criteria; preserve disease and guideline version.')
        ports.verdicts = [RawOutput(json.dumps({'sufficient': False,
            'gap_items': [first_gap.__dict__]})), verdict(True)]
        state = run_simulation('q', 'Original question?',
            replace(config('A'), query_mode='full_gap_v1'), ports)
        self.assertEqual(ports.queries[0], 'Original question?')
        self.assertIn(first_gap.description, ports.queries[1])
        self.assertEqual(state.traces[0]['query_gap_items'], [])
        self.assertEqual(state.traces[1]['query_gap_items'], [first_gap.__dict__])
        self.assertEqual(state.traces[1]['query_mode'], 'full_gap_v1')
        self.assertEqual(state.traces[1]['retrieval_query'], ports.queries[1])
        self.assertTrue(all(row['question'] == 'Original question?' for row in ports.selector_inputs))
        self.assertTrue(all(row['question'] == 'Original question?' for row in ports.extractor_inputs))

    def test_a_accumulates_without_equating_memory_and_working_set(self):
        ports, annotations = demo_fixture("A", 0)
        state = run_simulation("q", "Original question?", config("A"), ports,
                               conflict_updates=annotations)
        self.assertEqual(state.working.candidate_ids, ("fixture:D:v2",))
        self.assertEqual({x.candidate_id for x in state.memory.view()},
                         {"fixture:A:v1", "fixture:B:v1", "fixture:D:v2"})
        self.assertEqual(state.stop_reason, "sufficient")
        self.assertEqual(state.conflicts.records["fixture:conflict:1"]["status"], "potential")

    def test_b_replaces_visible_evidence_but_archives_history(self):
        ports, annotations = demo_fixture("B", 6)
        state = run_simulation("q", "Original question?", config(), ports,
                               conflict_updates=annotations)
        self.assertEqual(state.working.candidate_ids, ("fixture:A:v1", "fixture:D:v2"))
        self.assertEqual({x.candidate_id for x in state.memory.view()},
                         {"fixture:A:v1", "fixture:D:v2"})
        self.assertIn("fixture:B:v1", state.history.ids)
        self.assertIn("fixture:B:v1", {x.candidate_id for x in state.memory.records.values()})
        self.assertTrue(any(row.get("reason") == "source_left_working_set"
                            for row in state.memory.changes))
        self.assertEqual(ports.judge_views[-1], ports.answer_views[-1])
        pair = state.conflicts.snapshot(state.working, state.memory)["records"][0]
        self.assertEqual(pair["status"], "potential")
        self.assertFalse(pair["visibility"][0]["visible_evidence_ids"])
        self.assertTrue(pair["visibility"][1]["visible_evidence_ids"])

    def test_allocation_matrix_never_exceeds_twenty_and_reserves_available_new(self):
        old = [candidate("old:" + str(i)) for i in range(20)]
        new = [candidate("new:" + str(i)) for i in range(25)]
        from medical_conflict_rag.contracts import RetrievalHit
        state = LoopState("q", "Question")
        state.history.ingest([RetrievalHit(row, i + 1) for i, row in enumerate(old)], 1, "q1")
        state.working = WorkingSet(1, tuple(row.candidate_id for row in old))
        seen = set(state.history.ids)
        hits = [RetrievalHit(row, i + 1) for i, row in enumerate(new)]
        state.history.ingest(hits, 2, "q2")
        for old_max in (0, 1, 3, 10, 19, 20):
            for new_min in (0, 1, 5, 17, 20):
                for order in ("old_first", "new_first"):
                    with self.subTest(old_max=old_max, new_min=new_min, order=order):
                        pool = make_pool(state, hits, config(old_max=old_max, new_min=new_min,
                                                           pool_order=order), 2, seen)
                        self.assertLessEqual(len(pool), 20)
                        self.assertLessEqual(sum(x["allocation"] == "old" for x in pool), old_max)
                        self.assertGreaterEqual(sum(x["allocation"] == "new" for x in pool), new_min)
                        self.assertEqual(len({x["candidate_id"] for x in pool}), len(pool))
        self.assertEqual(len(state.history.ids), 45)  # Includes candidates outside the 20-slot pool.

    def test_seen_unselected_candidate_can_be_retrieved_again(self):
        a, b, c = [candidate(key) for key in ("a", "b", "c")]
        ports = ScriptedPorts([[a, b], [b, c]], [["a"], ["b"]],
                              [verdict(False), verdict(True)])
        state = run_simulation("q", "Question", config("A"), ports)
        row = state.traces[1]["candidate_pool"][0]
        self.assertEqual(row["candidate_id"], "b")
        self.assertTrue(row["seen_before_turn"])
        self.assertEqual(len(state.history._records["b"]["occurrences"]), 2)

    def test_first_seen_policy_is_explicit_and_different(self):
        a, b, c = [candidate(key) for key in ("a", "b", "c")]
        ports = ScriptedPorts([[a, b], [b, c]], [["a"], ["c"]],
                              [verdict(False), verdict(True)])
        state = run_simulation("q", "Question", config("A", novelty="first_seen"), ports)
        self.assertEqual([x["candidate_id"] for x in state.traces[1]["candidate_pool"]], ["c"])
        self.assertIn("b", state.history.ids)

    def test_retrieval_overlap_does_not_duplicate_or_bypass_old_quota(self):
        a, b, c = [candidate(key) for key in ("a", "b", "c")]
        ports = ScriptedPorts([[a, b], [a, b, c]], [["a", "b"], ["a", "c"]],
                              [verdict(False), verdict(True)])
        state = run_simulation("q", "Question", config(old_max=1), ports)
        self.assertEqual([x["candidate_id"] for x in state.traces[1]["candidate_pool"]], ["a", "c"])
        self.assertIn("b", state.history.ids)
        self.assertTrue(state.traces[1]["candidate_pool"][0]["retrieved_this_turn"])

    def test_same_text_with_different_sources_versions_is_not_merged(self):
        a, b = candidate("a", "Identical text.", "v1"), candidate("b", "Identical text.", "v2")
        ports = ScriptedPorts([[a, b]], [["a", "b"]], [verdict(True)])
        state = run_simulation("q", "Question", config(), ports)
        self.assertEqual(len(state.history.ids), 2)
        self.assertEqual(len(state.memory.records), 2)
        self.assertEqual({x.source.version for x in state.memory.view()}, {"v1", "v2"})

    def test_gap_only_changes_retrieval_query_not_setr_or_extractor_question(self):
        ports, _ = demo_fixture("B", 6)
        state = run_simulation("q", "Original question?", config(), ports)
        self.assertIn("version_two_details", ports.queries[1])
        self.assertTrue(all(x["question"] == "Original question?" for x in ports.selector_inputs))
        self.assertTrue(all(x["question"] == "Original question?" for x in ports.extractor_inputs))
        self.assertNotIn("version_two_details", str(state.traces[1]["setr_messages"]))
        self.assertNotIn("gap", inspect.signature(ports.select).parameters)
        self.assertNotIn("gap", inspect.signature(ports.extract).parameters)

    def test_historical_setr_prompt_and_order_are_preserved(self):
        # Independent frozen fingerprints from the read-only legacy source.
        self.assertEqual(hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
                         "4a1c4bab96ee5492799dc13a9223734b2a6ef1599b6efac38d5669ee0cc46f79")
        self.assertEqual(hashlib.sha256(USER_TEMPLATE.encode()).hexdigest(),
                         "a440adcb5d9c7697bb6a08fe0593b37003396e98693fa4fd13ca675f18fae5f8")
        self.assertEqual(hashlib.sha256(inspect.getsource(parse_response).strip().encode()).hexdigest(),
                         "0fe408c34ea988514206493d4262a6d3c7e6550e2806efddc93bd52a286f9da2")
        rows = [candidate("c", " Line one\nLine two "), candidate("a")]
        messages = build_setr_messages("Q?", rows)
        expected = USER_TEMPLATE.format(num=2, question="Q?",
                                        context="[1] Line one Line two\n\n\n[2] a original text.")
        self.assertEqual(messages, [{"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": expected}])
        self.assertTrue(LEGACY_SOURCES)
        self.assertEqual(rows[0].text, " Line one\nLine two ")

    def test_setr_does_not_force_three_and_preserves_output_order(self):
        rows = [candidate(str(i)) for i in range(5)]
        ports = ScriptedPorts([rows], [["4", "1", "3", "0"]], [verdict(True)])
        state = run_simulation("q", "Question", config(), ports)
        self.assertEqual(state.working.candidate_ids, ("4", "1", "3", "0"))

    def test_position_numbers_are_remapped_each_turn(self):
        a, b, c = [candidate(key) for key in ("a", "b", "c")]
        ports = ScriptedPorts([[a, b], [c]], [["b"], ["c"]], [verdict(False), verdict(True)])
        state = run_simulation("q", "Question", config("A"), ports)
        self.assertEqual(state.traces[0]["setr_selected_ids"], ["b"])
        self.assertEqual(state.traces[1]["setr_selected_ids"], ["c"])

    def test_working_document_may_produce_zero_or_multiple_evidence_items(self):
        a, b = candidate("a", "First.|Second."), candidate("b")
        ports = ScriptedPorts([[a, b]], [["a", "b"]], [verdict(True)],
                              extraction_candidates=[["a"]])
        ports.split = lambda row: ((0, 6), (7, len(row.text))) if row.candidate_id == "a" else ((0, len(row.text)),)
        state = run_simulation("q", "Question", config(), ports)
        self.assertEqual(len(state.working.candidate_ids), 2)
        self.assertEqual([x.text for x in state.memory.view()], ["First.", "Second."])
        self.assertTrue(all(x.candidate_id == "a" for x in state.memory.view()))

    def test_b_reextracting_active_document_can_deactivate_old_sentence(self):
        a = candidate("a", "First.|Second.")
        ports = ScriptedPorts([[a], []], [["a"], ["a"]], [verdict(False), verdict(True)],
                              extraction_raw={1: RawOutput('{"evidence_global_ids":[1]}'),
                                              2: RawOutput('{"evidence_global_ids":[2]}')})
        ports.split = lambda row: ((0, 6), (7, len(row.text)))
        state = run_simulation("q", "Question", config(), ports)
        self.assertEqual([x.text for x in state.memory.view()], ["Second."])
        self.assertEqual(len(state.memory.records), 2)
        self.assertTrue(any(x.get("reason") == "not_in_latest_extraction" for x in state.memory.changes))

    def test_invalid_selection_keeps_raw_and_does_not_fallback(self):
        a = candidate("a")
        for text in ("No final selection", "### Final Selection: [21]",
                     "### Final Selection: [1] [1]",
                     "### Final Selection: [1]\n### Final Selection: []"):
            with self.subTest(text=text):
                ports = ScriptedPorts([[a]], [["a"]], [verdict(True)],
                                      selection_raw={1: RawOutput(text)})
                state = run_simulation("q", "Question", config(), ports)
                self.assertEqual(state.stop_reason, "invalid_setr_output")
                self.assertEqual(state.traces[0]["setr_raw"]["text"], text)
                self.assertFalse(state.working.candidate_ids)
                self.assertIsNone(state.traces[0]["setr_selected_ids"])
                self.assertIsNone(state.traces[0]["sufficiency"])
                self.assertIsNone(state.traces[0]["gap_items"])
                self.assertIn("a", state.history.ids)
                self.assertFalse(ports.answer_views)

    def test_valid_empty_selection_is_not_invalid_output(self):
        ids, audit = parse_selection(RawOutput("### Final Selection: []"), 1)
        self.assertEqual(ids, ())
        self.assertEqual(audit["selection_status"], "valid_empty")

    def test_truncated_selection_is_not_silently_accepted(self):
        with self.assertRaises(OutputFormatError):
            parse_selection(RawOutput("### Final Selection: [1]", "length"), 1)

    def test_judge_rejects_string_boolean_and_duplicate_json_keys(self):
        for text in ('{"sufficient":"false","gap_items":[]}',
                     '{"sufficient":false,"sufficient":true,"gap_items":[]}',
                     '{"sufficient":true,"gap_items":[{}]}'):
            with self.subTest(text=text), self.assertRaises(OutputFormatError):
                parse_verdict(RawOutput(text))

    def test_empty_evidence_cannot_prematurely_stop_as_sufficient(self):
        ports = ScriptedPorts([[], []], [[], []], [verdict(True), verdict(True)])
        state = run_simulation("q", "Question", config(max_turns=2), ports)
        self.assertEqual(state.stop_reason, "max_turns")
        self.assertEqual(len(state.traces), 2)
        self.assertTrue(state.traces[0]["empty_evidence_sufficiency_overridden"])

    def test_extraction_error_does_not_partially_commit_new_working_set(self):
        ports, _ = demo_fixture("B", 6)
        ports.extraction_raw[2] = RawOutput('{"evidence_global_ids":[999]}')
        state = run_simulation("q", "Question", config(), ports)
        self.assertEqual(state.stop_reason, "invalid_extractor_output")
        self.assertEqual(state.working.candidate_ids, ("fixture:A:v1", "fixture:B:v1"))
        self.assertIn("fixture:D:v2", state.history.ids)
        self.assertEqual(len(ports.judge_views), 1)

    def test_forged_span_and_candidate_identity_are_critical(self):
        row = candidate("a")
        with self.assertRaises(IdentityError):
            Evidence.from_sentence(Sentence(1, "a", 0, 1, "wrong"), row)
        ports = ScriptedPorts([[row], [replace(row, source=SourceRef("source:a", "v2"))]],
                              [["a"], ["a"]], [verdict(False), verdict(True)])
        events = []
        with self.assertRaises(IdentityError):
            run_simulation("q", "Question", config(), ports, trace_sink=events.append)
        self.assertEqual(events[-1]["stop_reason"], "critical_retrieval_error")
        self.assertEqual(len(ports.queries), 2)  # No automatic retry.

    def test_history_copies_metadata_instead_of_exposing_mutable_inputs(self):
        from medical_conflict_rag.contracts import RetrievalHit
        row = candidate("a")
        history = CandidateHistory()
        history.ingest([RetrievalHit(row, 1)], 1, "Question")
        row.structure_refs["tree_path"].append("mutated outside")
        self.assertEqual(history.get("a").structure_refs["tree_path"], ["root", "a"])

    def test_answer_cannot_cite_archived_but_invisible_evidence(self):
        ports, _ = demo_fixture("B", 6)
        b = ports.retrievals[0][1]
        hidden = Evidence.from_sentence(Sentence(1, b.candidate_id, 0, len(b.text), b.text), b)
        ports.answer_raw = RawOutput(json.dumps({"answer": "CPU only", "citation_ids": [hidden.evidence_id]}))
        state = run_simulation("q", "Question", config(), ports)
        self.assertEqual(state.stop_reason, "invalid_reasoner_output")
        self.assertIsNone(state.final_answer)

    def test_trace_is_deterministic_and_contains_required_transitions(self):
        results = []
        for _ in range(2):
            ports, updates = demo_fixture("B", 6)
            state = run_simulation("q", "Question", config(), ports, conflict_updates=updates)
            results.append(json.dumps(state.traces, sort_keys=True))
        self.assertEqual(results[0], results[1])
        for trace in state.traces:
            for key in ("candidate_pool", "setr_selected_ids", "extracted_evidence", "sufficiency",
                        "gap_items", "working_set_update", "stop_reason", "judge_raw",
                        "judge_evidence_view", "evidence_changes", "conflict_registry"):
                self.assertIn(key, trace)
        self.assertEqual(state.traces[-1]["stop_reason"], "sufficient")

    def test_live_ports_are_rejected_and_budget_cannot_exceed_twenty(self):
        ports, _ = demo_fixture("B", 6)
        ports.simulation = False
        with self.assertRaises(ValueError):
            run_simulation("q", "Question", config(), ports)
        with self.assertRaises(ValueError):
            LoopConfig("B", 21, 3, 1, "old_first", "retrieval_batch")
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)

    def test_archived_evidence_can_reactivate_without_changing_its_identity(self):
        a, b = candidate("a"), candidate("b")
        ports = ScriptedPorts([[a], [b], [a]], [["a"], ["b"], ["a"]],
                              [verdict(False), verdict(False), verdict(True)])
        state = run_simulation("q", "Question", config(old_max=0), ports)
        self.assertEqual(state.memory.visible_ids,
                         (state.traces[0]["extracted_evidence"][0]["evidence_id"],))
        self.assertEqual(len(state.memory.records), 2)
        self.assertTrue(any(row["event"] == "reactivated" for row in state.memory.changes))

    def test_trace_io_error_is_not_retried(self):
        ports, _ = demo_fixture("B", 6)
        calls = []
        def broken_sink(trace):
            calls.append(trace)
            raise OSError("Scripted disk failure")
        with self.assertRaises(OSError):
            run_simulation("q", "Question", config(), ports, trace_sink=broken_sink)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(ports.queries), 1)


if __name__ == "__main__":
    unittest.main()
