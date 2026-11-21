import importlib
import json
import unittest

M = importlib.import_module('experiments.02_research.18_extractor_failure_attribution.audit')


def evidence(cid='c1', start=0, end=3, text='yes'):
    return dict(candidate_id=cid, start=start, end=end, text=text, evidence_id='ev:1',
                source=dict(document_id='d1'))


class AttributionTest(unittest.TestCase):
    def prediction(self, **kw):
        return dict(dataset='medevidence', source_proxy_documents=['d1', 'd2'],
                    outcome='incorrect', gold_offline='uncertain effect', **kw)

    def turn(self, selected=None, view=None):
        return dict(retrieved=[dict(document_id='d1', candidate_id='c1'), dict(document_id='d2', candidate_id='c2')],
                    selected_ids=['c1'] if selected is None else selected,
                    extracted=[] if view is None else view,
                    accumulated=[] if view is None else view, accumulated_view_available=True)

    def test_partial_study_loss_not_hidden_by_first_study(self):
        p = self.prediction(); t = self.turn(['c1', 'c2'], [dict(document_id='d1')])
        f = M.source_profile(p, [t])
        self.assertEqual(f['final_excerpt'], ['d1'])
        self.assertEqual(f['per_document'][1]['earliest_source_absence'], 'extractor_omission_candidate')
        self.assertEqual(M.old_category(p, [t], {}), 'evidence_uncertain')

    def test_invalid_has_precedence_over_source_missing(self):
        p = self.prediction(); p['outcome'] = 'invalid'
        self.assertEqual(M.old_category(p, [self.turn()], {'format_error': 'Input exceeds 10'}), 'input_limit')

    def test_abstain_is_not_invalid(self):
        p = self.prediction(); p['outcome'] = 'abstain'
        self.assertEqual(M.old_category(p, [self.turn()], {}), 'abstain')

    def test_span_cannot_match_by_document_only_or_partial_quote(self):
        e = evidence()
        self.assertFalse(M.contained(e, [evidence('c2')]))
        self.assertFalse(M.contained(e, [evidence(end=2)]))
        self.assertTrue(M.contained(e, [e]))

    def test_bad_registry_quote_rejected(self):
        raw = dict(turn=1, setr_selected_ids=['c1'], sentence_map=[dict(local_id=1,
            candidate_id='c1', start=0, end=3, text='bad')])
        with self.assertRaisesRegex(ValueError, 'mapping'):
            M.flow_round(raw, {}, dict(corpus={'c1': dict(text='yes')}), [])

    def test_unexecuted_view_is_not_memory_loss(self):
        raw = dict(turn=1, retrieval_query='q', query_gap_items=[], setr_selected_ids=[],
                   extracted_evidence=None, judge_evidence_view=None, reasoner_evidence_view=None)
        n = dict(trace_ref={}, retrieved=[], field_availability={})
        result = M.flow_round(raw, n, dict(corpus={}), [evidence()])
        self.assertEqual(result['memory_loss_candidates'], [])
        self.assertIsNone(result['judge_evidence_view'])

    def test_cumulative_view_actual_loss_is_flagged(self):
        raw = dict(turn=2, retrieval_query='q', query_gap_items=[], setr_selected_ids=[],
                   extracted_evidence=[], judge_evidence_view=[], reasoner_evidence_view=[])
        n = dict(trace_ref={}, retrieved=[], field_availability={})
        result = M.flow_round(raw, n, dict(corpus={}), [evidence()])
        self.assertEqual(len(result['memory_loss_candidates']), 1)

    def test_source_present_not_upgraded_to_gold(self):
        f = M.source_profile(self.prediction(), [self.turn(['c1'], [dict(document_id='d1')])])
        self.assertEqual(f['tier'], 'source_proxy_not_necessary_evidence')

    def test_actual_model_view_requires_correct_chunk_and_order(self):
        e = evidence(); p = dict(original_question='q', answer_override=None)
        t = dict(round=1, judge_evidence_view=[e])
        payload = {'ORIGINAL QUESTION': 'q', 'CONTEXT': [dict(candidate_id='c2', document_id='d1', text='yes')]}
        call = dict(role='judge', messages=[dict(role='user', content=json.dumps(payload))])
        with self.assertRaisesRegex(ValueError, 'differs'):
            M.inspect_call(call, {}, p, t)
        payload['CONTEXT'][0]['candidate_id'] = 'c1'
        call['messages'][0]['content'] = json.dumps(payload)
        self.assertEqual(M.inspect_call(call, {}, p, t)['evidence_mapping'], 'exact_id_text_order')

    def test_answer_replay_explicit_fallback_not_fake_trace(self):
        e = evidence(); p = dict(original_question='q', answer_override={'path': 'replay'})
        t = dict(round=1, reasoner_evidence_view=None, judge_evidence_view=[e])
        call = dict(role='reasoner', messages=[dict(role='user', content=json.dumps({
            'ORIGINAL QUESTION': 'q', 'EVIDENCE': [dict(candidate_id='c1', document_id='d1', text='yes')]}))])
        r = M.inspect_call(call, {}, p, t)
        self.assertTrue(r['trace_view_fallback_for_answer_replay'])
        self.assertIsNone(t['reasoner_evidence_view'])

    def test_gold_field_in_actual_input_is_rejected(self):
        call = dict(role='judge', messages=[dict(role='user', content=json.dumps({'gold_answer': 'yes'}))])
        with self.assertRaisesRegex(ValueError, 'Scoring'):
            M.inspect_call(call, {}, dict(original_question='q'), dict(round=1))

    def test_negation_is_only_unreviewed_cue(self):
        self.assertIn('negation_uncertainty', M.cue_tags('No parking next to the hospital.'))
        self.assertNotIn('gold', M.cue_tags('No significant treatment effects.'))


if __name__ == '__main__':
    unittest.main()
