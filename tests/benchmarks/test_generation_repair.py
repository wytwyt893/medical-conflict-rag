"""工程修复的输入保护、预算、重复惩罚与失败范围；不加载权重或使用GPU。"""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
ENTRY = ROOT / "experiments/03_benchmark/common/repair_generation.py"
SPEC = importlib.util.spec_from_file_location("repair_generation_tests", ENTRY)
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)

from medical_conflict_rag.adapters import parse_extraction, parse_selection, parse_verdict, strict_json
from medical_conflict_rag.contracts import Candidate, IdentityError, RawOutput, Sentence, SourceRef
from medical_conflict_rag.generation import TransformersChatBackend
from medical_conflict_rag.model_ports import QwenRoles, SetRSelector


def messages(payload):
    return [{"role": "system", "content": "Original task instructions."},
            {"role": "user", "content": json.dumps(payload)}]


class GenerationRepairTests(unittest.TestCase):
    def config(self):
        return R.load_config(ROOT / R.DEFAULT_CONFIG)

    def test_setr_keeps_question_gap_candidate_order_and_sources(self):
        from medical_conflict_rag.adapters import build_setr_messages
        candidates = [Candidate(str(i), "Original " + str(i), SourceRef("doc", "version2"))
                      for i in range(1, 4)]
        original = build_setr_messages("Original question plus full Gap", candidates)
        saved = deepcopy(original)
        result = R.guarded_messages(original, "setr")
        self.assertEqual(original, saved)
        self.assertEqual(result[1], original[1])
        self.assertTrue(result[0]["content"].startswith(original[0]["content"]))
        self.assertIn("[1] through [3]", result[0]["content"])
        self.assertIn("only ONCE", result[0]["content"])
        self.assertIn("Final Selection: []", result[0]["content"])
        raw = RawOutput("### Final Selection: [3] [1]")
        self.assertEqual(parse_selection(raw, 3)[0], (3, 1))

    def test_extractor_keeps_exact_sentences_and_nonconsecutive_id_whitelist(self):
        original = messages({"ORIGINAL QUESTION": "Q", "SENTENCES": [
            {"id": 2, "candidate_id": "c1", "text": "Keep 3.5 mg and not X."},
            {"id": 5, "candidate_id": "c2", "text": "Different population."}]})
        result = R.guarded_messages(original, "extractor")
        self.assertEqual(result[1], original[1])
        self.assertIn("[2, 5]", result[0]["content"])
        selected = parse_extraction(RawOutput('{"evidence_global_ids":[5,2]}'),
            [Sentence(2, "c1", 0, 2, "AA"), Sentence(5, "c2", 0, 2, "BB")])
        self.assertEqual([r.local_id for r in selected], [5, 2])
        for value in [True, "2", 0]:
            bad = deepcopy(original)
            payload = json.loads(bad[1]["content"])
            payload["SENTENCES"][0]["id"] = value
            bad[1]["content"] = json.dumps(payload)
            with self.assertRaises(IdentityError):
                R.guarded_messages(bad, "extractor")

    def test_judge_keeps_evidence_and_does_not_normalize_invalid_output(self):
        original = messages({"ORIGINAL QUESTION": "Q", "CONTEXT": [{"text": "Original evidence"}]})
        result = R.guarded_messages(original, "judge")
        self.assertEqual(result[1], original[1])
        self.assertIn("bridge_entity, attribute, relation, evidence_span, other", result[0]["content"])
        self.assertIn("gap_items MUST be []", result[0]["content"])
        for value in [
            {"sufficient": False, "gap_items": [{"category": "recommendation", "target": "x",
              "slot": "y", "description": "original gap"}]},
            {"sufficient": True, "gap_items": [{"category": "other", "target": "x",
              "slot": "y", "description": "original gap"}]},
        ]:
            with self.assertRaises(R.OutputFormatError):
                parse_verdict(RawOutput(json.dumps(value)))

    def test_reasoner_whitelists_evidence_ids_not_document_ids(self):
        original = messages({"ORIGINAL QUESTION": "Q", "EVIDENCE": [
            {"evidence_id": "E1", "candidate_id": "pubmed:123:chunk", "text": "Original."}],
            "document_selection_history": [{"turn": 1, "selected_candidate_ids": ["pubmed:123:chunk"]}]})
        result = R.guarded_messages(original, "reasoner")
        self.assertEqual(result[1], original[1])
        self.assertIn('whitelist: ["E1"]', result[0]["content"])
        self.assertIn("PMID", result[0]["content"])
        with self.assertRaises(IdentityError):
            R.guarded_messages(messages({"EVIDENCE": [{"evidence_id": "pubmed:123"}]}), "reasoner")

    def test_budget_profile_covers_known_overflows_and_keeps_compatible_contexts(self):
        cfg = self.config()
        for dataset, role, length in [("tempomed", "reasoner", 18053),
                ("healthcontradict", "judge", 57026), ("healthcontradict", "reasoner", 41368),
                ("medevidence", "judge", 56804), ("medevidence", "extractor", 33798),
                ("medevidence", "reasoner", 27890)]:
            budget = R.budget_for(cfg, dataset, role)
            self.assertGreater(budget.input_limit, length)
            self.assertLessEqual(budget.input_limit + budget.max_new_tokens, budget.context_limit)
        self.assertEqual(R.budget_for(cfg, "tempomed", "setr").max_new_tokens, 8192)
        self.assertEqual(R.budget_for(cfg, "healthcontradict", "extractor").max_new_tokens, 2048)
        self.assertFalse(cfg["runtime"]["gpu_execution_approved"])
        self.assertEqual(cfg["network_requests"], 0)

    def test_failed_call_validation_uses_each_benchmark_answer_contract(self):
        payload = messages({"EVIDENCE": [{"evidence_id": "E1"}]})
        for dataset, answer in [("tempomed", "B"), ("healthcontradict", "yes"),
                                ("medevidence", "uncertain effect")]:
            raw = RawOutput(json.dumps({"answer": answer, "citation_ids": ["E1"]}))
            self.assertTrue(R.output_view(dataset, "reasoner", raw, payload)["valid"])
            self.assertFalse(R.output_view(dataset, "reasoner", RawOutput(raw.text, "length"),
                                           payload)["valid"])
            bad = RawOutput(json.dumps({"answer": answer, "citation_ids": ["pubmed:1"]}))
            self.assertFalse(R.output_view(dataset, "reasoner", bad, payload)["valid"])
        self.assertFalse(R.output_view("tempomed", "reasoner",
            RawOutput('{"answer":"yes","citation_ids":[]}'), payload)["valid"])

    def test_unapproved_run_stops_before_waiting_or_loading_assets(self):
        with patch.object(R, "wait_empty") as wait:
            with self.assertRaisesRegex(ValueError, "Explicit user approval"):
                R.execute(ROOT / R.DEFAULT_CONFIG, 0)
            wait.assert_not_called()

    def test_baseline_has_no_extra_options_and_repair_only_penalizes_new_setr_tokens(self):
        self.assertEqual(TransformersChatBackend().generation_options("setr", 3), ({}, {}))
        backend = R.RepairChatBackend()
        for role in ("extractor", "judge", "reasoner"):
            options, meta = backend.generation_options(role, 3)
            self.assertEqual(options, {})
            self.assertEqual(meta["repetition_penalty"], 1.0)
        # 真正的CPU logits检查放子进程，主测试进程保持不导入模型库。
        code = f'''
import importlib.util
spec = importlib.util.spec_from_file_location("repair_cpu", {str(ENTRY)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
import torch
assert not torch.cuda.is_initialized()
options, meta = module.RepairChatBackend().generation_options("setr", 3)
processor = options["logits_processor"][0]
scores = torch.ones((1, 6))
assert torch.equal(processor(torch.tensor([[1, 2, 3]]), scores.clone()), scores)
after = processor(torch.tensor([[1, 2, 3, 4]]), scores.clone())
assert after[0, 1].item() == 1.0
assert abs(after[0, 4].item() - 1 / 1.05) < 1e-6
assert meta["repetition_scope"] == "generated_tokens_only"
assert not torch.cuda.is_initialized()
'''
        subprocess.run([sys.executable, "-I", "-B", "-c", code], check=True,
                       capture_output=True, text=True, timeout=60,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})


if __name__ == "__main__":
    unittest.main()
