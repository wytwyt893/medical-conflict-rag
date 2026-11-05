"""Short citation transport must preserve source identity and reject unknown IDs."""
import importlib.util
import json
from pathlib import Path
import unittest

ENTRY = Path(__file__).resolve().parents[1] / "experiments/01_baseline/05_citation_transport/citation_alias_probe.py"
SPEC = importlib.util.spec_from_file_location("citation_alias", ENTRY)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
from medical_conflict_rag.contracts import Candidate, Evidence, IdentityError, LoopConfig, OutputFormatError, RawOutput, Sentence, SourceRef
from medical_conflict_rag.adapters import make_citation_id_map
from medical_conflict_rag.generation import GenerationConfig
from medical_conflict_rag.model_ports import QwenRoles
from medical_conflict_rag.pipeline import run_simulation
from medical_conflict_rag.simulation import demo_fixture


class CitationAliasTests(unittest.TestCase):
    def setUp(self):
        self.evidence = []
        for version in ("v1", "v2"):
            c = Candidate("c:" + version, "Original.", SourceRef("doc", version))
            self.evidence.append(Evidence.from_sentence(Sentence(1, c.candidate_id, 0, 9, c.text), c))
        self.mapping = {"E1": self.evidence[0].evidence_id, "E2": self.evidence[1].evidence_id}

    def test_resolves_identical_text_to_its_own_version(self):
        raw = RawOutput('{"answer":"Answer", "citation_ids":["E2"]}')
        self.assertEqual(MODULE.resolve(raw, self.mapping, self.evidence).citation_ids, (self.evidence[1].evidence_id,))

    def test_unknown_id_is_not_repaired(self):
        with self.assertRaises(OutputFormatError):
            MODULE.resolve(RawOutput('{"answer":"Answer", "citation_ids":["E3"]}'), self.mapping, self.evidence)

    def test_duplicate_alias_rejected(self):
        with self.assertRaises(OutputFormatError):
            MODULE.resolve(RawOutput('{"answer":"Answer", "citation_ids":["E1","E1"]}'), self.mapping, self.evidence)

    def test_stable_id_in_local_id_mode_is_not_silently_accepted(self):
        with self.assertRaises(OutputFormatError):
            MODULE.resolve(RawOutput(json.dumps({"answer": "Answer", "citation_ids": [self.evidence[0].evidence_id]})), self.mapping, self.evidence)

    def test_length_limited_native_output_remains_invalid(self):
        with self.assertRaises(OutputFormatError):
            MODULE.resolve(RawOutput('{"answer":"Answer", "citation_ids":["E1"]}', "length"), self.mapping, self.evidence)

    def test_input_quote_source_and_original_messages_unchanged(self):
        payload = {"ORIGINAL QUESTION": "Q?", "EVIDENCE": [{"evidence_id": e.evidence_id,
                    "text": e.text, "version": e.source.version} for e in self.evidence]}
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": json.dumps(payload)}]
        original = json.dumps(messages)
        updated, mapping = MODULE.alias_messages(messages)
        self.assertEqual(json.dumps(messages), original)
        values = json.loads(updated[1]["content"])["EVIDENCE"]
        self.assertEqual(values[1]["version"], "v2")
        self.assertEqual(values[1]["text"], self.evidence[1].text)
        self.assertEqual(mapping["E2"], self.evidence[1].evidence_id)

    def test_map_cannot_include_evidence_from_another_view(self):
        with self.assertRaises(IdentityError):
            MODULE.resolve(RawOutput('{"answer":"Answer", "citation_ids":["E1"]}'),
                {"E1": "ev:outside", "E2": self.evidence[1].evidence_id}, self.evidence)

    def test_mapping_is_bijective_and_default_transport_unchanged(self):
        self.assertIsNone(make_citation_id_map(self.evidence, "stable"))
        self.assertEqual(make_citation_id_map(self.evidence, "call_local"), self.mapping)
        with self.assertRaises(IdentityError):
            MODULE.resolve(RawOutput('{"answer":"Answer", "citation_ids":["E1"]}'),
                {"E1": self.evidence[0].evidence_id, "E2": self.evidence[0].evidence_id}, self.evidence)

    def test_live_role_payload_only_replaces_citation_identifiers(self):
        class Recorder:
            def __init__(self): self.calls = []
            def generate(self, messages, **kwargs): self.calls.append(messages); return RawOutput("{}")
        backend = Recorder()
        roles = QwenRoles(backend, {key: GenerationConfig(100, 200, 100) for key in
                          ["extractor", "judge", "reasoner"]}, citation_id_mode="call_local")
        roles.judge("Q?", self.evidence); roles.answer("Q?", self.evidence)
        judge = json.loads(backend.calls[0][1]["content"])["CONTEXT"]
        answer = json.loads(backend.calls[1][1]["content"])["EVIDENCE"]
        for row in answer: row["evidence_id"] = self.mapping[row["evidence_id"]]
        self.assertEqual(judge, answer)

    def test_loop_trace_keeps_native_aliases_but_persistent_answer_uses_stable_ids(self):
        ports, _ = demo_fixture("B", 6)
        ports.answer_citation_id_map = lambda view: make_citation_id_map(view, "call_local")
        native = '{"answer":"Fixture answer", "citation_ids":["E1"]}'
        ports.answer = lambda question, evidence: RawOutput(native)
        state = run_simulation("q", "Question?", LoopConfig("B", 20, 6, 4, "old_first", "retrieval_batch"), ports)
        self.assertEqual(state.traces[-1]["reasoner_raw"]["text"], native)
        self.assertEqual(state.final_answer["citation_ids"], (state.memory.view()[0].evidence_id,))
        self.assertIn("E1", state.traces[-1]["reasoner_citation_id_map"])


if __name__ == "__main__":
    unittest.main()
