"""LoRA工程补跑：保护历史、路由模型、保留证据与Gap、限制新调用，不加载权重。"""
from copy import deepcopy
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('s2g_repair_tests', ROOT / 'experiments/02_research/09_s2g_judge/repair.py')
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
from medical_conflict_rag.contracts import Candidate, IdentityError, RawOutput, RetrievalHit, SourceRef
from medical_conflict_rag.data import CorpusItem
from medical_conflict_rag.model_ports import ModelPorts
from medical_conflict_rag.pipeline import run_simulation


class S2gRepairTests(unittest.TestCase):
    def test_scope_is_all32_full_questions_without_fixed_gpu_replay_training_or_batch_tests(self):
        cfg, profile = R.config(R.DEFAULT)
        self.assertEqual(sum(cfg['expected_invalid'].values()), 32)
        self.assertEqual(sum(cfg['expected_qa'].values()), 32)
        self.assertEqual(cfg['expected_qa'], cfg['expected_invalid'])
        self.assertEqual(cfg['max_generation_calls'], 32 * 13)
        self.assertEqual(cfg['max_retrieve_requests'], 32 * 4)
        self.assertFalse(cfg['runtime']['training'])
        self.assertFalse(cfg['runtime']['automatic_retry'])
        self.assertEqual(profile['setr_repetition_penalty'], 1.05)

    def test_judge_guard_keeps_official_text_and_source_characters_exactly(self):
        original = [{'role': 'system', 'content': 'Pinned official prompt.'},
                    {'role': 'user', 'content': 'QUESTION:\nCase\n\nCONTEXT:\nSOURCE: PMID123\nEVIDENCE:\nnot 5 mg; age > 60\n\nReturn only the JSON object.'}]
        frozen = deepcopy(original)
        guarded = R.guarded_judge_messages(original)
        self.assertEqual(original, frozen)
        self.assertEqual(guarded[1], original[1])
        self.assertTrue(guarded[0]['content'].startswith(original[0]['content']))
        self.assertIn('bridge_entity', guarded[0]['content'])
        self.assertIn('gap_items MUST be []', guarded[0]['content'])
        with self.assertRaises(IdentityError):
            R.guarded_judge_messages([original[0], {'role': 'user', 'content': '{"CONTEXT":[]}'}])

    def test_lora_guard_keeps_judge_loading_and_decoding_options(self):
        backend = R.RepairJudgeBackend(); backend.variant = 'lora'; backend.before_generate = Mock()
        messages = [{'role': 'system', 'content': 'Official'},
                    {'role': 'user', 'content': 'QUESTION:\nQ\n\nCONTEXT:\nEvidence.'}]
        with patch.object(R.M.QwenJudgeBackend, 'generate', return_value=RawOutput('{}')) as parent:
            backend.generate(messages, role='judge', config=None)
            backend.before_generate.assert_called_once()
            self.assertEqual(parent.call_args.args[0][1], messages[1])
        for role in ('setr', 'extractor', 'reasoner'):
            with self.assertRaises(IdentityError): backend.generate(messages, role=role, config=None)
        options, meta = backend.generation_options('judge', 66713)
        self.assertIs(options['use_model_defaults'], False)
        self.assertEqual(options['num_beams'], 1)
        self.assertEqual(meta['judge_variant'], 'lora')
        self.assertFalse(meta['adapter_merged'])

    def test_budget_covers_66713_token_judge_while_old_64k_does_not(self):
        cfg, profile = R.config(R.DEFAULT)
        old = R.R.budget_for(profile, 'healthcontradict', 'judge')
        new = R.budget(cfg, profile, 'healthcontradict', 'judge')
        self.assertLess(old.input_limit, 66713)
        self.assertGreater(new.input_limit, 66713 + 200)
        self.assertLessEqual(new.input_limit + new.max_new_tokens, new.context_limit)
        for ds in R.M.DATASETS:
            for role in ('setr', 'extractor', 'reasoner'):
                self.assertEqual(R.budget(cfg, profile, ds, role), R.R.budget_for(profile, ds, role))
        self.assertEqual(R.budget(cfg, profile, 'tempomed', 'setr').max_new_tokens, 8192)

    def test_unapproved_execution_stops_before_read_wait_service_or_loading(self):
        cfg, profile = R.config(R.DEFAULT)
        cfg = deepcopy(cfg)
        cfg['runtime'].update(gpu_execution_approved=False, api_execution_approved=False)
        with patch.object(R, 'config', return_value=(cfg, profile)), \
             patch.object(R.M, 'read') as read, patch.object(R.M.online, 'PartnerRetriever') as api, \
             patch.object(R.M.QwenJudgeBackend, 'load_variant') as load, patch.object(R.M.shared, 'choose_gpu') as wait:
            with self.assertRaisesRegex(ValueError, 'Explicit user approval'): R.execute(R.DEFAULT)
            read.assert_not_called(); api.assert_not_called(); load.assert_not_called(); wait.assert_not_called()

    def test_explicit_authorization_needs_scope_and_exact_run_config_and_api(self):
        cfg, _ = R.config(R.DEFAULT)
        cfg = deepcopy(cfg)
        cfg['runtime'].update(gpu_execution_approved=True, api_execution_approved=True,
            authorization_scope='per_run_explicit_approval_required', approved_run=cfg['planned_run'],
            approved_config=R.W.relative(R.DEFAULT), user_instruction='CPU authorization fixture')
        with patch.dict(R.os.environ, {cfg['base_url_env']: cfg['expected_base_url']}):
            R.require_approval(cfg, R.DEFAULT)
            for key, value in [('authorization_scope', ''), ('approved_run', 'another_run'),
                               ('approved_config', 'another_config'), ('api_execution_approved', False)]:
                invalid = deepcopy(cfg); invalid['runtime'][key] = value
                with self.assertRaises(ValueError): R.require_approval(invalid, R.DEFAULT)

    def test_generation_limit_and_stop_do_not_make_an_extra_call(self):
        cfg, _ = R.config(R.DEFAULT)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); status = {'generation_calls': 415}
            R.reserve_generation(status, cfg, root)
            self.assertEqual(status['generation_calls'], 416)
            with self.assertRaises(IdentityError): R.reserve_generation(status, cfg, root)
            self.assertEqual(status['generation_calls'], 416)
            status['generation_calls'] = 0; (root / 'STOP').touch()
            with self.assertRaises(RuntimeError): R.reserve_generation(status, cfg, root)
            self.assertEqual(status['generation_calls'], 0)

    def test_interrupted_tail_stays_byte_identical_but_middle_corruption_is_fatal(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(R.W, 'relative', side_effect=str):
            path = Path(temp) / 'trace.jsonl'
            data = b'{"question_id":"done"}\n{"question_id":"unfinished'
            path.write_bytes(data); partials = []
            self.assertEqual(list(R.stream_rows(path, partials)), [(1, {'question_id': 'done'})])
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(len(partials), 1)
            path.write_text('{"broken":\n{"ok":true}\n')
            with self.assertRaises(IdentityError): list(R.stream_rows(path, []))

    def test_merged_predictions_counts_reused_prefix_once_and_rejects_duplicates(self):
        key = 'tempomed:partner:lora:full'
        manifest = {'datasets': {'tempomed': {'question_ids': ['q0', 'q1', 'q2', 'q3']}}}
        with patch.object(R.M, 'previous_predictions', side_effect=lambda m, k, slot: [{'question_id': f'q{slot}'}]), \
             patch.object(R.M, 'rows', side_effect=[[{'question_id': 'q2'}], [{'question_id': 'q3'}]]):
            rows = R.merged_predictions(manifest, Path('/unused'), 'tempomed')
            self.assertEqual([row['question_id'] for row in rows], ['q0', 'q1', 'q2', 'q3'])
        with patch.object(R.M, 'previous_predictions', return_value=[{'question_id': 'q0'}]), \
             patch.object(R.M, 'rows', return_value=[{'question_id': 'q2'}]):
            with self.assertRaises(IdentityError): R.merged_predictions(manifest, Path('/unused'), 'tempomed')

    def test_strict_parser_still_rejects_invented_citations_and_duplicate_sentences(self):
        messages = [{'role': 'system', 'content': 's'},
                    {'role': 'user', 'content': '{"EVIDENCE":[{"evidence_id":"E1"}]}'}]
        raw = RawOutput('{"answer":"B","citation_ids":["PMID123"]}')
        self.assertFalse(R.R.output_view('tempomed', 'reasoner', raw, messages)['valid'])
        messages[1]['content'] = '{"SENTENCES":[{"id":1}]}'
        self.assertFalse(R.R.output_view('tempomed', 'extractor', RawOutput('{"evidence_global_ids":[1,1]}'), messages)['valid'])

    def test_two_round_pipeline_preserves_gap_sources_and_three_answer_contracts(self):
        cfg, profile = R.config(R.DEFAULT)
        frozen = tomllib_read(ROOT / 'experiments/03_benchmark/tempomed/frozen_shuffle.toml')
        for ds in R.M.DATASETS:
            with self.subTest(dataset=ds):
                candidates = [Candidate(f'c{i}', f'Original condition and dose {i}.', SourceRef(f'doc{i}')) for i in (1, 2)]
                corpus = {c.candidate_id: CorpusItem(c, c.text) for c in candidates}; queries = []; actual = []
                def retrieve(query, turn):
                    queries.append(query); return (RetrievalHit(candidates[turn-1], 1, .9),)
                retriever = SimpleNamespace(retrieve=retrieve)
                class CpuPorts(ModelPorts):
                    simulation = True; runtime = {'model_weights_loaded': False, 'gpu_used': False}
                    def __init__(self, selector, roles): self.retriever, self.selector, self.roles = retriever, selector, roles
                gap = 'Find the exact numeric dose and patient subgroup.'
                rounds = []
                def judge_generate(messages, *, role, config):
                    actual.append((role, R.guarded_judge_messages(messages)))
                    rounds.append(1)
                    return RawOutput(json.dumps({'sufficient': len(rounds) == 2, 'gap_items': [] if len(rounds) == 2 else [
                        {'category': 'attribute', 'target': 'treatment', 'slot': 'condition', 'description': gap}]}))
                def ordinary(messages, *, role, config):
                    actual.append((role, R.R.guarded_messages(messages, role)))
                    if role == 'setr': return RawOutput('### Final Selection: [1]')
                    if role == 'extractor': return RawOutput('{"evidence_global_ids":[1]}')
                    if role != 'reasoner': raise AssertionError('Judge must use the independent engine')
                    return RawOutput(json.dumps({'answer': {'tempomed': 'A', 'healthcontradict': 'yes', 'medevidence': 'higher'}[ds],
                                                 'citation_ids': ['E1'], 'explanation': 'CPU fixture.'}))
                shared = SimpleNamespace(generate=ordinary, model_weights_loaded=False)
                judge = SimpleNamespace(generate=judge_generate, model_weights_loaded=False)
                records = []
                ports, pipeline = R.M.assemble(ds, frozen, retriever, shared, shared, judge,
                    {role: R.budget(cfg, profile, ds, role) for role in R.M.ROLES}, corpus, R.M.qa.TextCatalog(corpus),
                    sink=records.append, system='Official pinned prompt', backend='partner', cpu_ports=CpuPorts)
                import run_gap_selection
                with patch.object(run_gap_selection.ADAPTER, 'run_pipeline', run_simulation):
                    state = pipeline('fixture', 'Question and displayed options.', R.M.qa.LoopConfig(**frozen['loop']), ports)
                self.assertEqual(state.stop_reason, 'sufficient')
                self.assertEqual(len(state.traces), 2)
                self.assertIn(gap, queries[1])
                self.assertEqual([role for role, _ in actual], ['setr', 'extractor', 'judge', 'setr', 'extractor', 'judge', 'reasoner'])
                self.assertIn('SOURCE_METADATA', json.loads(records[0]['original_messages'][1]['content']))
                payload = json.loads(actual[-1][1][1]['content'])
                self.assertEqual([e['candidate_id'] for e in payload['EVIDENCE']], ['c1', 'c2'])
                self.assertEqual(state.final_answer['answer'], {'tempomed': 'A', 'healthcontradict': 'yes', 'medevidence': 'higher'}[ds])


def tomllib_read(path):
    import tomllib
    return tomllib.loads(path.read_text())


if __name__ == '__main__': unittest.main()
