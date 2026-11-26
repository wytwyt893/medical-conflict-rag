"""CPU provenance and role/approval guards for the independent Tree 27B backend."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'experiments/02_research/07_treerag_reproduction/qwen38_local'


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


asset = load('tree27_asset_test', 'asset.py')
backend = load('tree27_backend_test', 'backend.py')
from medical_conflict_rag.contracts import IdentityError, OutputFormatError
from medical_conflict_rag.generation import GenerationConfig


class Qwen38PreparationTests(unittest.TestCase):
    def test_lfs_and_git_files_use_their_actual_content_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tokenizer.json'; path.write_text('synthetic tokenizer data')
            actual = asset.identity(path)
            self.assertTrue(asset.official_match(actual, {'size': actual['bytes'], 'blobId': actual['git_blob_sha1']}))
            self.assertTrue(asset.official_match(actual, {'size': actual['bytes'], 'blobId': 'pointer-not-content',
                'lfs': {'sha256': actual['sha256']}}))
            self.assertFalse(asset.official_match(actual, {'size': actual['bytes'] + 1, 'blobId': actual['git_blob_sha1']}))
            self.assertFalse(asset.official_match(actual, {'size': actual['bytes'], 'blobId': 'wrong'}))

    def test_truncated_tensor_header_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.safetensors'; path.write_bytes(b'bad')
            with self.assertRaises(ValueError): asset.headers(path)
            path.write_bytes((100).to_bytes(8, 'little') + b'{}')
            with self.assertRaises(ValueError): asset.headers(path)

    def test_thinking_policy_is_explicit_and_goes_to_the_native_template(self):
        tokenizer = Mock(); tokenizer.apply_chat_template.return_value = 'prompt'
        messages = [{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': 'U'}]
        self.assertEqual(backend.render(tokenizer, messages, thinking=False), 'prompt')
        self.assertIs(tokenizer.apply_chat_template.call_args.kwargs['enable_thinking'], False)
        self.assertIs(tokenizer.apply_chat_template.call_args.kwargs['preserve_thinking'], False)
        with self.assertRaises(IdentityError): backend.render(tokenizer, messages, thinking=None)

    def test_new_tree_model_refuses_all_non_tree_roles(self):
        model = backend.TreeQwen38Backend()
        for role in ['setr', 'extractor', 'judge', 'reasoner']:
            with self.subTest(role=role), self.assertRaises(IdentityError):
                model.generate([], role=role, config=GenerationConfig(8192, 10240, 512))

    def test_pinned_generation_config_consumes_all_options_and_keeps_greedy_mode(self):
        from transformers import GenerationConfig as NativeConfig
        native = NativeConfig(do_sample=True, temperature=1.0, top_p=0.95, top_k=20)
        options = backend.generation_kwargs(GenerationConfig(8192, 10240, 512),
            stop_ids={248046, 248044}, pad_token_id=248000)
        # A real Transformers validator, without allocating any model tensors.
        self.assertEqual(native.update(**options), {})
        self.assertEqual(native.get_generation_mode().value, 'greedy_search')
        self.assertNotIn('use_model_defaults', options)
        self.assertIs(native.do_sample, False)
        self.assertIsNone(native.temperature)
        self.assertEqual(native.eos_token_id, [248044, 248046])
        self.assertEqual(native.max_new_tokens, 512)

    def test_false_gpu_approval_is_rejected_before_any_model_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'receipt.json'; path.write_text('{}')
            sys.path.insert(0, str(HERE))
            with self.assertRaises(ValueError):
                backend.TreeQwen38Backend.from_approved(path, approval={'approved': False},
                    manifest_identity={}, device='cuda:0', thinking=False, sink=lambda _: None)

    def test_overlong_input_records_failure_without_truncation_or_generation(self):
        model = backend.TreeQwen38Backend(); model.thinking = False; model.tokenizer = Mock()
        model.tokenizer.apply_chat_template.return_value = 'long prompt'
        tensor = Mock(); tensor.shape = [1, 10]
        model.tokenizer.return_value = {'input_ids': tensor}
        records = []; model.sink = records.append
        with self.assertRaises(OutputFormatError):
            model.generate([{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': 'U'}],
                           role='tree_semantic_unit', config=GenerationConfig(2, 4, 2))
        self.assertEqual(records[0]['input_tokens'], 10)
        self.assertEqual(records[0]['error_type'], 'OutputFormatError')
        self.assertIsNone(records[0]['raw'])
        self.assertIs(model.tokenizer.call_args.kwargs['truncation'], False)


if __name__ == '__main__': unittest.main()
