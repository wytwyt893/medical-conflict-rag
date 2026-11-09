"""吞吐入口的CPU检查：不导入torch、不读权重；重点防补齐、EOS、身份错配。"""
from contextlib import nullcontext
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import tomllib
from types import SimpleNamespace
from unittest.mock import patch
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('tempomed_throughput',
    ROOT / 'experiments/03_benchmark/tempomed/throughput.py')
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


class Matrix:
    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]))
    def to(self, device): return self
    def sum(self, dim): return SimpleNamespace(tolist=lambda: [sum(r) for r in self.rows])
    def __getitem__(self, key):
        i, span = key
        return SimpleNamespace(tolist=lambda: self.rows[i][span])


def fixture():
    logs, calls = [], []
    requests = []
    for i, count in enumerate([3, 5]):
        prompt = 'x' * count
        requests.append({'question_id': f'q:{i}', 'call': i + 1, 'role': 'extractor',
            'messages': [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': prompt}],
            'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(), 'input_tokens': count,
            'raw': {'text': '{}', 'finish_reason': 'stop'}, 'output_token_ids': [4, 9]})
    class Tokenizer:
        eos_token_id, pad_token_id, padding_side = 9, 0, 'right'
        def apply_chat_template(self, messages, **kwargs): return messages[1]['content']
        def get_vocab(self): return {}
        def decode(self, ids, **kwargs): return '{}'
        def __call__(self, prompts, **kwargs):
            calls.append(('tokenize', kwargs))
            width = max(map(len, prompts))
            return {'input_ids': Matrix([[0] * (width - len(p)) + [1] * len(p) for p in prompts]),
                'attention_mask': Matrix([[0] * (width - len(p)) + [1] * len(p) for p in prompts])}
    class Model:
        generation_config = SimpleNamespace(eos_token_id=9)
        config = SimpleNamespace(eos_token_id=[9, 10])
        def generate(self, **kwargs):
            calls.append(('generate', kwargs))
            return Matrix([[0, 0, 1, 1, 1, 4, 9, 0, 0], [1, 1, 1, 1, 1, 5, 6, 7, 10]])
    cuda = SimpleNamespace(synchronize=lambda _: None, reset_peak_memory_stats=lambda _: None,
        max_memory_allocated=lambda _: 1234, max_memory_reserved=lambda _: 2000)
    backend = SimpleNamespace(tokenizer=Tokenizer(), model=Model(), device='cuda:0',
        asset_id='fixture', torch=SimpleNamespace(cuda=cuda, inference_mode=nullcontext))
    return backend, requests, logs, calls


class ThroughputTests(unittest.TestCase):
    def contrast_row(self):
        evidence = [{'evidence_id': 'E' + str(i), 'text': text,
                     'candidate_id': candidate, 'document_id': document}
            for i, text, candidate, document in [(1, 'General advice.', 'new', 'pubmed:36920680'),
                (2, 'Conditional advice.', 'new', 'pubmed:36920680'),
                (3, 'Prior advice.', 'old', 'pubmed:32132516')]]
        payload = {'ORIGINAL QUESTION': 'Unchanged question and options', 'EVIDENCE': evidence,
                   'document_selection_history': [{'turn': 1, 'selected_candidate_ids': ['new', 'old']}]}
        return {'question_id': 'q5', 'asset_id': 'qwen3_4b_instruct_2507', 'role': 'reasoner',
            'do_sample': False, 'raw': {'text': '{"answer":"C","citation_ids":["E1"]}', 'finish_reason': 'stop'},
            'messages': [{'role': 'system', 'content': 'Unchanged instruction'},
                         {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
            'input_tokens': 100, 'prompt_sha256': 'historical'}

    def test_contrast_changes_only_third_evidence_and_preserves_history_and_sources(self):
        original = self.contrast_row(); before = json.dumps(original, sort_keys=True)
        control, reduced = M.select_contrast_requests([original], 'q5')
        self.assertEqual(control['messages'], original['messages'])
        old_payload = json.loads(original['messages'][1]['content'])
        new_payload = json.loads(reduced['messages'][1]['content'])
        self.assertEqual(new_payload.pop('EVIDENCE'), old_payload['EVIDENCE'][:2])
        old_payload.pop('EVIDENCE')
        self.assertEqual(new_payload, old_payload)
        self.assertEqual(reduced['messages'][0], original['messages'][0])
        self.assertIsNone(reduced['input_tokens']); self.assertIsNone(reduced['prompt_sha256'])
        self.assertEqual(json.dumps(original, sort_keys=True), before)

    def test_contrast_rejects_ambiguous_call_or_wrong_source_identity(self):
        row = self.contrast_row()
        with self.assertRaises(M.IdentityError): M.select_contrast_requests([row, row], 'q5')
        with self.assertRaises(M.IdentityError): M.select_contrast_requests([row], 'missing')
        payload = json.loads(row['messages'][1]['content'])
        payload['EVIDENCE'][2]['document_id'] = 'pubmed:36920680'
        row['messages'][1]['content'] = json.dumps(payload)
        with self.assertRaises(M.IdentityError): M.select_contrast_requests([row], 'q5')

    def test_contrast_requires_its_own_gpu_approval_before_preparation_or_probe(self):
        path = 'experiments/03_benchmark/tempomed/evidence_contrast.toml'
        cfg = tomllib.loads((ROOT / path).read_text())
        with patch.object(M.smoke, 'probe_gpu') as probe, patch.object(M, 'prepare_contrast') as prepare:
            with self.assertRaises(ValueError): M.run_stress(path, 'artifacts/runs/03_benchmark/tempomed/not_approved_contrast')
            probe.assert_not_called(); prepare.assert_not_called()

    def stress_rows(self):
        rows = []
        for role in M.ROLES:
            for count in [3, 5, 7]:
                rows.append({'question_id': f'q:{len(rows)}', 'role': role, 'input_tokens': count,
                    'source_log': 'gpu0/model_calls.jsonl', 'call': len(rows) + 1,
                    'asset_id': 'setr' if role == 'setr' else 'qwen',
                    'config': {'input_limit': 10}, 'raw': {'finish_reason': 'stop'}})
        for role in ['extractor', 'judge']:
            rows.append(dict(rows[0], question_id='long:' + role, role=role, asset_id='qwen',
                call=len(rows) + 1, input_tokens=20, raw=None, error_type='OutputFormatError'))
        return rows

    def test_stress_keeps_all_overflows_and_longest_completed_controls_without_gold(self):
        rows = self.stress_rows()
        selected = M.select_stress_requests(rows, 2)
        self.assertEqual(len(selected), 10)
        self.assertEqual({r['question_id'] for r in selected[:2]}, {'long:extractor', 'long:judge'})
        for role in M.ROLES:
            controls = [r['input_tokens'] for r in selected if r['role'] == role
                        and r['stress_group'] == 'longest_completed_control']
            self.assertEqual(controls, [7, 5])
        self.assertTrue(all('stress_group' not in r for r in rows))
        self.assertEqual(M.select_stress_requests(list(reversed(rows)), 2), selected)

    def test_stress_rejects_duplicate_calls_and_excludes_unfinished_outputs_from_controls(self):
        rows = self.stress_rows()
        with self.assertRaises(M.IdentityError): M.select_stress_requests(rows + rows[:1])
        # 两个模型的调用计数可能相同，必须与模型身份共同定位。
        other = dict(rows[0], asset_id='qwen', role='extractor', question_id='other')
        M.select_stress_requests(rows + [other])
        long = dict(rows[0], call=100, input_tokens=9, raw={'finish_reason': 'length'})
        self.assertFalse(any(r['call'] == 100 for r in M.select_stress_requests(rows + [long])))
        with self.assertRaises(M.IdentityError): M.select_stress_requests(rows, 4)
        with self.assertRaises(ValueError): M.select_stress_requests(rows, True)

    def test_stress_source_excludes_old_incomplete_and_unreused_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); old = root / 'old'; new = root / 'new'
            for folder in [old, new]:
                for gpu in [0, 1]: (folder / f'gpu{gpu}').mkdir(parents=True)
            def write(path, rows): path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            write(old / 'gpu0/model_calls.jsonl', [{'question_id': 'q0', 'marker': 'reused'}])
            write(old / 'gpu1/model_calls.jsonl', [{'question_id': 'q1', 'marker': 'incomplete_old'}])
            write(new / 'gpu0/model_calls.jsonl', [{'question_id': 'q1', 'marker': 'new'}])
            write(new / 'gpu1/model_calls.jsonl', [{'question_id': 'q0', 'marker': 'duplicate_old'}])
            ids = [f'q{i}' for i in range(721)]
            write(new / 'predictions.jsonl', [{'question_id': qid} for qid in ids])
            (new / 'status.json').write_text(json.dumps({'state': 'completed'}))
            manifest = {'question_ids': ids, 'reused_question_ids': ['q0'], 'config': {'physical_gpus': [0, 1]},
                'resume': {'source_run': 'old', 'files': {f'old/gpu{gpu}/model_calls.jsonl':
                    M.fingerprint(old / f'gpu{gpu}/model_calls.jsonl') for gpu in [0, 1]}}}
            (new / 'manifest.json').write_text(json.dumps(manifest))
            with patch.object(M, 'ROOT', root), patch.object(M.smoke.task, 'local', side_effect=lambda value, *_: root / value):
                rows, _, _ = M.stress_sources('new')
                self.assertEqual([r['marker'] for r in rows], ['reused', 'new'])
                write(old / 'gpu0/model_calls.jsonl', [{'question_id': 'q0', 'marker': 'changed'}])
                with self.assertRaises(M.IdentityError): M.stress_sources('new')

    def test_stress_budget_and_gpu_approval_are_separate_from_baseline(self):
        cfg = tomllib.loads((ROOT / 'experiments/03_benchmark/tempomed/length_stress.toml').read_text())
        budgets = M.check_stress_config(cfg)
        self.assertEqual(budgets['extractor'], M.GenerationConfig(32768, 36864, 1024))
        self.assertEqual(budgets['reasoner'], M.GenerationConfig(16384, 20480, 1024))
        with patch.object(M.smoke, 'probe_gpu') as probe, patch.object(M, 'prepare_stress') as prepare:
            with self.assertRaises(ValueError): M.run_stress('experiments/03_benchmark/tempomed/length_stress.toml', 'artifacts/runs/unapproved')
            probe.assert_not_called(); prepare.assert_not_called()
        with self.assertRaises(ValueError): M.check_stress_config({**cfg, 'generation_batch_size': 2})
        changed = {**cfg, 'generation': {**cfg['generation'], 'reasoner_max_new_tokens': 2048}}
        with self.assertRaises(ValueError): M.check_stress_config(changed)

    def test_left_padding_preserves_per_row_eos_and_source_ids(self):
        backend, requests, logs, calls = fixture()
        result = M.generate_batch(backend, requests, M.GenerationConfig(10, 20, 10), logs.append)
        self.assertEqual(backend.tokenizer.padding_side, 'left')
        self.assertEqual(result['input_tokens'], [3, 5])
        self.assertEqual(result['padding_tokens'], 2)
        self.assertEqual([o['output_token_ids'] for o in result['outputs']], [[4, 9], [5, 6, 7, 10]])
        self.assertEqual([o['source_call'] for o in result['outputs']], [1, 2])
        self.assertEqual([o['raw']['finish_reason'] for o in result['outputs']], ['stop', 'stop'])
        generated = next(value for key, value in calls if key == 'generate')
        self.assertEqual(generated['attention_mask'].rows, [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
        self.assertFalse(generated['do_sample'])
        self.assertEqual(generated['max_new_tokens'], 10)
        self.assertEqual(len(logs), 1)

    def test_changed_template_or_token_identity_stops_before_generation(self):
        for key, replacement in [('prompt_sha256', 'bad'), ('input_tokens', 7)]:
            backend, requests, logs, calls = fixture()
            requests[0][key] = replacement
            with self.assertRaises(M.IdentityError):
                M.generate_batch(backend, requests, M.GenerationConfig(10, 20, 10), logs.append)
            self.assertFalse(any(key == 'generate' for key, _ in calls))
            self.assertEqual(logs[0]['error']['type'], 'IdentityError')

    def test_overflow_is_not_truncated_and_is_logged(self):
        backend, requests, logs, calls = fixture()
        with self.assertRaises(M.OutputFormatError):
            M.generate_batch(backend, requests, M.GenerationConfig(4, 20, 10), logs.append)
        self.assertFalse(any(key == 'generate' for key, _ in calls))
        self.assertFalse(calls[0][1]['truncation'])
        self.assertEqual(logs[0]['padded_input_width'], 5)

    def test_oom_and_sink_failure_propagate_without_retry(self):
        backend, requests, logs, calls = fixture()
        def oom(**kwargs):
            calls.append(('oom', kwargs))
            raise RuntimeError('CUDA out of memory fixture')
        backend.model.generate = oom
        with self.assertRaisesRegex(RuntimeError, 'out of memory'):
            M.generate_batch(backend, requests, M.GenerationConfig(10, 20, 10), logs.append)
        self.assertEqual(sum(k == 'oom' for k, _ in calls), 1)
        self.assertIn('error', logs[0])
        backend, requests, logs, calls = fixture()
        def fail(row): raise OSError('disk failure')
        with self.assertRaises(OSError):
            M.generate_batch(backend, requests, M.GenerationConfig(10, 20, 10), fail)
        self.assertEqual(sum(k == 'generate' for k, _ in calls), 1)

    def test_no_eos_remains_length_not_stop(self):
        self.assertEqual(M.trim_generated([1, 2, 3], {9}), ([1, 2, 3], 'length'))
        self.assertEqual(M.trim_generated([1, 9, 0, 0], {9}), ([1, 9], 'stop'))

    def test_selection_uses_first_call_per_question_without_gold(self):
        rows = []
        for role in M.ROLES:
            for qid in ['q0', 'q1', 'q0', 'q2']:
                rows.append({'role': role, 'question_id': qid, 'messages': [
                    {'role': 'system'}, {'role': 'user'}], 'do_sample': False,
                    'raw': {'text': '{}'}, 'call': len(rows)})
        selected = M.select_requests(rows, 2)
        self.assertEqual([r['question_id'] for r in selected['setr']], ['q0', 'q1'])
        self.assertEqual(selected['setr'][0]['call'], 0)
        with self.assertRaises(M.IdentityError): M.select_requests(rows, 4)

    def test_role_formats_and_unknown_citations_are_reported_not_fixed(self):
        messages = [{'role': 'system', 'content': ''}, {'role': 'user', 'content': json.dumps({
            'EVIDENCE': [{'evidence_id': 'E1'}]})}]
        good = M.RawOutput('{"answer":"C","citation_ids":["E1"]}')
        bad = M.RawOutput('{"answer":"C","citation_ids":["E2"]}')
        self.assertTrue(M.output_view('reasoner', good, messages)['valid'])
        self.assertFalse(M.output_view('reasoner', bad, messages)['valid'])
        self.assertFalse(M.output_view('reasoner', M.RawOutput(good.text, 'length'), messages)['valid'])
        duplicate = M.RawOutput('{"answer":"C","answer":"A","citation_ids":[]}')
        self.assertFalse(M.output_view('reasoner', duplicate, messages)['valid'])

    def test_historical_smoke_authorization_cannot_launch_this_suite(self):
        with self.assertRaises(ValueError):
            M.run('experiments/03_benchmark/tempomed/smoke.toml', 'artifacts/runs/unapproved')


if __name__ == '__main__': unittest.main()
