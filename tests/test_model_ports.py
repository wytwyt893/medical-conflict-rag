"""Model-call contracts without importing torch, loading weights, or using a GPU."""
from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medical_conflict_rag.adapters import build_setr_messages, parse_selection
from medical_conflict_rag.contracts import Candidate, Evidence, LoopConfig, OutputFormatError, RawOutput, Sentence, SourceRef
from medical_conflict_rag.generation import GenerationConfig, TransformersChatBackend
from medical_conflict_rag.model_ports import ModelPorts, QwenRoles, SetRSelector, SUFF_SYSTEM_PROMPT
from medical_conflict_rag.pipeline import run_pipeline, run_simulation
from medical_conflict_rag.simulation import demo_fixture


class Recorder:
    model_weights_loaded = False
    def __init__(self): self.calls = []
    def generate(self, messages, *, role, config):
        self.calls.append((messages, role, config))
        return RawOutput("### Final Selection: [2] [1]" if role == "setr" else "{}")


def roles():
    backend = Recorder()
    return QwenRoles(backend, {key: GenerationConfig(100, 200, 100)
                              for key in ["extractor", "judge", "reasoner"]}), backend


class Tensor:
    shape = (1, 3)
    def to(self, device): return self


class Tokenizer:
    eos_token_id, pad_token_id = 9, 0
    def apply_chat_template(self, messages, **kwargs): return "rendered prompt"
    def __call__(self, prompt, **kwargs): return {"input_ids": Tensor()}
    def get_vocab(self): return {}
    def decode(self, ids, **kwargs): return "raw generated text"


def backend_stub(tokens):
    logs, calls = [], []
    class Model:
        generation_config = SimpleNamespace(eos_token_id=None)
        config = SimpleNamespace(eos_token_id=[9, 10])
        def generate(self, **kwargs):
            calls.append(kwargs)
            class Generated:
                def __getitem__(self, key):
                    assert key == (0, slice(3, None))
                    return SimpleNamespace(tolist=lambda: tokens)
            return Generated()
    backend = TransformersChatBackend()
    backend.tokenizer, backend.model = Tokenizer(), Model()
    backend.torch = SimpleNamespace(inference_mode=nullcontext,
                                    cuda=SimpleNamespace(max_memory_allocated=lambda _: 0))
    backend.device, backend.asset_id, backend.call_sink, backend.calls = "cuda:0", "cpu_stub", logs.append, 0
    return backend, logs, calls


class ModelPortTests(unittest.TestCase):
    def test_setr_uses_the_exact_existing_prompt_and_preserves_variable_order(self):
        backend = Recorder()
        candidates = [Candidate(str(i), "Original text " + str(i), SourceRef("doc")) for i in range(3)]
        selector = SetRSelector(backend, GenerationConfig(100, 200, 100))
        raw = selector.select("Original question?", candidates)
        self.assertEqual(backend.calls[0][0], build_setr_messages("Original question?", candidates))
        self.assertEqual(parse_selection(raw, 3)[0], (2, 1))

    def test_extractor_only_receives_original_question_and_numbered_original_sentences(self):
        adapter, recorder = roles()
        adapter.extract("Original question?", [Sentence(1, "c", 0, 9, "Original.")])
        payload = json.loads(recorder.calls[0][0][1]["content"])
        self.assertEqual(set(payload), {"ORIGINAL QUESTION", "SENTENCES"})
        self.assertEqual(payload["SENTENCES"][0], {"id": 1, "candidate_id": "c", "text": "Original."})
        with self.assertRaises(TypeError):
            adapter.extract("Original question?", [], gap="must not be passed")

    def test_judge_and_reasoner_receive_identical_evidence_and_source_identity(self):
        adapter, recorder = roles()
        candidate = Candidate("c:v2", "Original evidence.", SourceRef("doc", "v2", "2026"))
        evidence = Evidence.from_sentence(Sentence(1, "c:v2", 0, 18, candidate.text), candidate)
        adapter.judge("Question?", [evidence]);adapter.answer("Question?", [evidence])
        judge = json.loads(recorder.calls[0][0][1]["content"])["CONTEXT"]
        answer = json.loads(recorder.calls[1][0][1]["content"])["EVIDENCE"]
        self.assertEqual(judge, answer)
        self.assertEqual(answer[0]["version"], "v2")
        self.assertEqual(answer[0]["evidence_id"], evidence.evidence_id)

    def test_official_s2g_judge_prompt_is_frozen(self):
        self.assertEqual(hashlib.sha256(SUFF_SYSTEM_PROMPT.encode()).hexdigest(),
                         "02abcb4cc7603386f881ccdc51aabe8b6391bcbf4adc5cea576c4a0a6e53aae9")

    def test_sentence_spans_preserve_abbreviations_numbers_and_whitespace(self):
        adapter, _ = roles()
        text = "Dr. Smith recorded 3.5 mg.\n\nThe original next sentence.  "
        candidate = Candidate("c", text, SourceRef("doc"))
        spans = adapter.split(candidate)
        joined = "".join(text[a:b] for a, b in spans)
        self.assertEqual("".join(joined.split()), "".join(text.split()))
        self.assertTrue(any("Dr. Smith" in text[a:b] for a, b in spans))
        self.assertTrue(any("3.5" in text[a:b] for a, b in spans))

    def test_real_entry_rejects_scripted_or_unverified_ports(self):
        ports, _ = demo_fixture("B", 6)
        config = LoopConfig("B", 20, 6, 4, "old_first", "retrieval_batch")
        with self.assertRaises(ValueError):run_pipeline("q", "Question?", config, ports)
        ports.simulation = False
        with self.assertRaises(ValueError):run_pipeline("q", "Question?", config, ports)
        with self.assertRaises(ValueError):run_simulation("q", "Question?", config, ports)

    def test_real_model_ports_reject_fake_embedding_backend(self):
        adapter, backend = roles()
        retriever = SimpleNamespace(encoder=SimpleNamespace(spec=SimpleNamespace(simulation=True)))
        with self.assertRaises(ValueError):
            ModelPorts(retriever, SetRSelector(backend, GenerationConfig(100, 200, 100)), adapter)

    def test_generation_budget_rejects_incompatible_limits(self):
        for args in [(100, 150, 100), (True, 200, 100), (0, 200, 100)]:
            with self.assertRaises(ValueError):GenerationConfig(*args)

    def test_eos_from_model_config_and_raw_generation_are_preserved(self):
        backend, logs, calls = backend_stub([2, 10])
        raw = backend.generate([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                               role="setr", config=GenerationConfig(10, 20, 10))
        self.assertEqual(raw, RawOutput("raw generated text", "stop"))
        self.assertEqual(calls[0]["eos_token_id"], [9, 10])
        self.assertEqual(calls[0]["pad_token_id"], 0)
        self.assertFalse(calls[0]["do_sample"])
        self.assertEqual(logs[0]["output_token_ids"], [2, 10])
        self.assertEqual(logs[0]["raw"]["text"], raw.text)

    def test_output_length_is_not_mislabeled_as_natural_stop(self):
        backend, _, _ = backend_stub([2, 3])
        raw = backend.generate([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                               role="judge", config=GenerationConfig(10, 20, 10))
        self.assertEqual(raw.finish_reason, "length")

    def test_input_overflow_is_recorded_without_calling_model_or_truncating(self):
        backend, logs, calls = backend_stub([9])
        with self.assertRaises(OutputFormatError):
            backend.generate([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                             role="setr", config=GenerationConfig(2, 20, 10))
        self.assertEqual(calls, [])
        self.assertEqual(logs[0]["error_type"], "OutputFormatError")
        self.assertEqual(logs[0]["input_tokens"], 3)
        self.assertIsNone(logs[0]["raw"])

    def test_call_log_io_error_propagates_without_generation_retry(self):
        backend, _, calls = backend_stub([9])
        def fail(record):raise OSError("trace write failed")
        backend.call_sink = fail
        with self.assertRaises(OSError):
            backend.generate([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                             role="reasoner", config=GenerationConfig(10, 20, 10))
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":unittest.main()
