"""Document selection order reaches the reasoner without ranking evidence sentences."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.contracts import Candidate, Evidence, IdentityError, LoopConfig, RawOutput, Sentence, SourceRef
from medical_conflict_rag.generation import GenerationConfig
from medical_conflict_rag.model_ports import ANSWER_SYSTEM_PROMPT, QwenRoles, document_order_payload
from medical_conflict_rag.pipeline import run_simulation
from medical_conflict_rag.simulation import demo_fixture


class Recorder:
    def __init__(self): self.calls = []
    def generate(self, messages, **kwargs):
        self.calls.append((messages, kwargs)); return RawOutput("{}")


class DocumentOrderTests(unittest.TestCase):
    def setUp(self):
        candidate = Candidate("P3:v2", "First. Second.", SourceRef("guideline", "v2"))
        self.evidence = [Evidence.from_sentence(Sentence(1, candidate.candidate_id, 0, 6, "First."), candidate),
                         Evidence.from_sentence(Sentence(2, candidate.candidate_id, 7, 14, "Second."), candidate)]
        self.history = [{"turn": 1, "selected_candidate_ids": ["P1", "P3:v2"]},
                        {"turn": 2, "selected_candidate_ids": ["P3:v2", "Q1"]}]
        self.configs = {role: GenerationConfig(100, 200, 100) for role in ["extractor", "judge", "reasoner"]}

    def test_default_answer_input_remains_unchanged(self):
        backend = Recorder(); adapter = QwenRoles(backend, self.configs)
        adapter.answer("Q?", self.evidence)
        messages = backend.calls[0][0]
        self.assertEqual(messages[0]["content"], ANSWER_SYSTEM_PROMPT)
        self.assertEqual(set(json.loads(messages[1]["content"])), {"ORIGINAL QUESTION", "EVIDENCE"})
        with self.assertRaises(ValueError):
            adapter.answer("Q?", self.evidence, document_selection_history=self.history)

    def test_document_order_is_separate_from_unchanged_evidence_and_citation_aliases(self):
        baseline = Recorder(); QwenRoles(baseline, self.configs, citation_id_mode="call_local").answer("Q?", self.evidence)
        backend = Recorder(); adapter = QwenRoles(backend, self.configs, citation_id_mode="call_local", document_order_mode="per_turn")
        adapter.answer("Q?", self.evidence, document_selection_history=self.history)
        body = json.loads(backend.calls[0][0][1]["content"])
        self.assertEqual(body["EVIDENCE"], json.loads(baseline.calls[0][0][1]["content"])["EVIDENCE"])
        self.assertEqual(body["document_selection_history"], self.history)
        self.assertEqual([row["evidence_id"] for row in body["EVIDENCE"]], ["E1", "E2"])
        self.assertEqual([row["candidate_id"] for row in body["EVIDENCE"]], ["P3:v2", "P3:v2"])
        self.assertTrue(all("selection_events" not in row and "rank" not in row for row in body["EVIDENCE"]))

    def test_judge_does_not_receive_document_order(self):
        backend = Recorder(); adapter = QwenRoles(backend, self.configs, document_order_mode="per_turn")
        adapter.judge("Q?", self.evidence)
        self.assertEqual(set(json.loads(backend.calls[0][0][1]["content"])), {"ORIGINAL QUESTION", "CONTEXT"})

    def test_malformed_or_unmapped_history_is_rejected_before_generation(self):
        invalid = [None, [], [{"turn": True, "selected_candidate_ids": ["P3:v2"]}],
                   [{"turn": 2, "selected_candidate_ids": ["P3:v2"]}],
                   [{"turn": 1, "selected_candidate_ids": ["P3:v2", "P3:v2"]}],
                   [{"turn": 1, "selected_candidate_ids": ["other"]}],
                   [{"turn": 1, "selected_candidate_ids": ["P3:v2"], "priority": 1}]]
        backend = Recorder(); adapter = QwenRoles(backend, self.configs, document_order_mode="per_turn")
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(IdentityError):
                adapter.answer("Q?", self.evidence, document_selection_history=value)
        self.assertEqual(backend.calls, [])

    def test_repeated_documents_and_empty_selection_turns_keep_their_history(self):
        history = self.history + [{"turn": 3, "selected_candidate_ids": []}]
        result = document_order_payload(history, self.evidence)
        self.assertEqual(result, history)
        result[0]["selected_candidate_ids"].reverse()
        self.assertEqual(history[0]["selected_candidate_ids"], ["P1", "P3:v2"])

    def test_loop_preserves_order_and_views_in_A_and_B(self):
        for strategy in ["A", "B"]:
            with self.subTest(strategy=strategy):
                old_max = 0 if strategy == "A" else 6
                config = LoopConfig(strategy, 20, old_max, 4, "old_first", "retrieval_batch")
                baseline, _ = demo_fixture(strategy, old_max)
                baseline.selections[0].reverse()
                original = run_simulation("q", "Q?", config, baseline)
                ports, _ = demo_fixture(strategy, old_max)
                ports.selections[0].reverse(); ports.document_order_mode = "per_turn"
                answer, captured = ports.answer, []
                def ordered_answer(question, evidence, *, document_selection_history):
                    captured.append(copy.deepcopy(document_selection_history))
                    document_selection_history[0]["selected_candidate_ids"].clear()
                    return answer(question, evidence)
                ports.answer = ordered_answer
                updated = run_simulation("q", "Q?", config, ports)
                expected = [{"turn": t["turn"], "selected_candidate_ids": t["setr_selected_ids"]} for t in updated.traces]
                self.assertEqual(captured, [expected])
                self.assertEqual(updated.document_selection_history, expected)
                self.assertEqual(updated.traces[-1]["reasoner_document_selection_history"], expected)
                self.assertEqual(updated.memory.snapshot(), original.memory.snapshot())
                self.assertEqual(updated.final_answer, original.final_answer)
                self.assertEqual(ports.selector_inputs, baseline.selector_inputs)

    def test_failed_extraction_does_not_commit_document_history(self):
        ports, _ = demo_fixture("A", 0)
        ports.extraction_raw[1] = RawOutput("not JSON")
        state = run_simulation("q", "Q?", LoopConfig("A", 20, 0, 4, "old_first", "retrieval_batch"), ports)
        self.assertEqual(state.stop_reason, "invalid_extractor_output")
        self.assertEqual(state.document_selection_history, [])

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError): QwenRoles(Recorder(), self.configs, document_order_mode="global_rank")


if __name__ == "__main__": unittest.main()
