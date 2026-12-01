"""CPU-only cohort, scoped backend, output-contract and scoring regression."""
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import json

M=import_module('experiments.03_benchmark.tempomed.repair_g5')


def original():
    return [dict(question_id=f'tempomed:frozen:idx:{i}:view:shuffle_1',
                 stop_reason='invalid_judge_output' if i in M.EXPECTED_INDICES else 'sufficient',
                 answer=None if i in M.EXPECTED_INDICES else dict(answer='A')) for i in range(721)]


class G5RepairTests(TestCase):
    def test_select_exact_invalid_cohort(self):
        rows=original();ids=M.select_ids(rows)
        self.assertEqual(len(ids),30)
        self.assertEqual([int(q.split(':idx:')[1].split(':')[0]) for q in ids],M.EXPECTED_INDICES)

    def test_merge_preserves_other_691_and_order(self):
        rows=original();before=deepcopy(rows);ids=M.select_ids(rows)
        new=[dict(question_id=q,answer=dict(answer='B'),stop_reason='sufficient') for q in reversed(ids)]
        merged=M.merge(rows,new,ids)
        self.assertEqual(rows,before)
        self.assertEqual([p['question_id'] for p in rows],[p['question_id'] for p in merged])
        self.assertEqual(sum(a==b for a,b in zip(rows,merged)),691)

    def test_e_abstention_is_not_invalid_or_repaired(self):
        rows=original();rows[0]['answer']={'answer':'E'}
        self.assertNotIn(rows[0]['question_id'],M.select_ids(rows))

    def test_missing_duplicate_or_foreign_replacements_refused(self):
        rows=original();ids=M.select_ids(rows);new=[dict(question_id=q,answer=None) for q in ids]
        for bad in [new[:-1],new+[new[0]],new[:-1]+[dict(question_id='foreign',answer=None)],new[:-1]+[new[0]]]:
            with self.subTest(size=len(bad)),self.assertRaises(M.G.IdentityError):M.merge(rows,bad,ids)

    def test_changed_invalid_cohort_refused(self):
        rows=original();rows[0].update(stop_reason='invalid_setr_output',answer=None)
        with self.assertRaises(M.G.IdentityError):M.select_ids(rows)

    def test_docwise_noncontiguous_global_ids_are_explicit(self):
        payload=dict(SENTENCES=[dict(id=i,text='sentence') for i in [23,25,29]],QUESTION='question')
        old=[dict(role='system',content='extract'),dict(role='user',content=json.dumps(payload))]
        saved=deepcopy(old);new=M.R.guarded_messages(old,'extractor')
        self.assertIn('[23, 25, 29]',new[0]['content']);self.assertIn('distinct integer',new[0]['content'])
        self.assertEqual(old,saved);self.assertEqual(new[1],old[1])

    def test_judge_enum_and_empty_gap_rule(self):
        old=[dict(role='system',content='judge'),dict(role='user',content='{"CONTEXT": []}')]
        note=M.R.guarded_messages(old,'judge')[0]['content']
        self.assertIn('bridge_entity, attribute, relation, evidence_span, other',note)
        self.assertIn('gap_items MUST be []',note)

    def test_reasoner_current_citation_whitelist_only(self):
        old=[dict(role='system',content='answer'),dict(role='user',content=json.dumps(
            dict(EVIDENCE=[dict(evidence_id='E1'),dict(evidence_id='E3')])))]
        note=M.R.guarded_messages(old,'reasoner')[0]['content']
        self.assertIn('["E1", "E3"]',note);self.assertIn('distinct strings',note)

    def test_budgets_cover_known_overflows_without_4096_qwen_outputs(self):
        for value in M.BUDGETS.values():M.G.GenerationConfig(**value)
        self.assertGreater(M.BUDGETS['judge']['input_limit'],54839+300)
        self.assertGreater(M.BUDGETS['reasoner']['input_limit'],37665+300)
        self.assertEqual(M.BUDGETS['setr']['max_new_tokens'],8192)
        for role in ['extractor','judge','reasoner']:self.assertEqual(M.BUDGETS[role]['max_new_tokens'],2048)

    def test_worker_injection_is_local_and_restored_after_failure(self):
        old_validate=M.G.validate;old_backend=M.G.TransformersChatBackend
        def fake_worker(run,job):
            self.assertIs(M.G.TransformersChatBackend,M.R.RepairChatBackend)
            raise RuntimeError('simulated failure')
        with patch.object(M,'validate'),patch.object(M,'read',return_value={'physical_gpu':0}),patch.object(M.G,'worker',fake_worker):
            with self.assertRaises(RuntimeError):M.worker(Path('/tmp/run'),Path('/tmp/job'))
        self.assertIs(M.G.validate,old_validate);self.assertIs(M.G.TransformersChatBackend,old_backend)

    def test_worker_never_uses_gpu1(self):
        with patch.object(M,'validate'),patch.object(M,'read',return_value={'physical_gpu':1}),patch.object(M.G,'worker') as w:
            with self.assertRaises(PermissionError):M.worker(Path('/tmp/run'),Path('/tmp/job'))
            w.assert_not_called()

    def test_worker_denied_before_model_or_gpu_probe(self):
        with patch.object(M,'validate',side_effect=PermissionError('not approved')),patch.object(M.G,'worker') as w:
            with self.assertRaises(PermissionError):M.worker(Path('/tmp/run'),Path('/tmp/job'))
            w.assert_not_called()

    def test_cost_audit_accepts_recorded_input_error_but_not_wrong_profile(self):
        call=dict(role='judge',config=M.BUDGETS['judge'],raw=None)
        M.validate_call(call)
        call.update(raw={'text':'{}'},generation_options=dict(format_profile=M.R.PROFILE,repetition_penalty=1.0))
        M.validate_call(call)
        call['generation_options']['repetition_penalty']=1.05
        with self.assertRaises(M.G.IdentityError):M.validate_call(call)
