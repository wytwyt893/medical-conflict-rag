"""医学旁路组件的原句、条件隔离和状态边界；无模型/网络。"""
from copy import deepcopy
from importlib import import_module
import unittest

K=import_module('experiments.02_research.11_medical_evidence_state.core')
A=import_module('experiments.02_research.11_medical_evidence_state.annotate')
S=import_module('experiments.02_research.11_medical_evidence_state.state')
V=import_module('experiments.02_research.11_medical_evidence_state.silver_validation')
Z=import_module('experiments.02_research.11_medical_evidence_state.verify')

class ClaimChecks(unittest.TestCase):
    def setUp(self):
        self.text='In adults, Treatment A had lower mortality than placebo at 6 months (RR 0.8, 95% CI 0.6–1.1). No statistically significant difference was found.'
        self.corpus={'c':dict(text=self.text,source=dict(document_id='d'))}
        self.source=dict(document_id='d',chunk_id='c',quote=self.text,span=[0,len(self.text)])
    def test_exact_original_and_numerical_anchors(self):
        c=K.make_claim(self.source,self.corpus);self.assertTrue(K.validate_claim(c,self.corpus))
        self.assertEqual(c['source']['quote'],self.text)
        self.assertIn('6 months',[x['text'] for x in c['numerical_anchors']])
    def test_non_significance_is_not_no_effect(self):
        f=K.literal_findings('No statistically significant difference was found.')
        self.assertEqual(f['direction'],'no_significant_difference')
        self.assertNotEqual(f['direction'],'no_effect')
    def test_wrong_quote_span_and_document_rejected(self):
        for edit in [dict(quote='invented'),dict(span=[1,len(self.text)]),dict(document_id='other')]:
            with self.assertRaises(ValueError):K.make_claim({**self.source,**edit},self.corpus)
    def test_semantic_fields_cannot_import_question_conditions(self):
        sem=dict(unit_id='s',claim_kind='trial_result',**{k:None for k in K.SLOTS},direction='lower',direction_evidence='lower',statistical_status='unknown',statistical_evidence=None)
        sem['population']='children'
        with self.assertRaisesRegex(ValueError,'literal support'):K.make_claim(self.source,self.corpus,semantic=sem)
    def test_unknown_not_filled_from_medical_knowledge(self):
        c=K.make_claim(self.source,self.corpus)
        self.assertIsNone(c['context']['population']);self.assertIsNone(c['time_scope'])
    def test_auto_process_cannot_grant_human_verified(self):
        c=K.make_claim(self.source,self.corpus);c['human_verified']=True
        with self.assertRaises(ValueError):K.validate_claim(c,self.corpus)
    def test_different_sources_not_deduplicated(self):
        c=K.make_claim(self.source,self.corpus)
        corpus={'x':dict(text=self.text,source=dict(document_id='another'))}
        d=K.make_claim(dict(document_id='another',chunk_id='x',quote=self.text,span=[0,len(self.text)]),corpus)
        self.assertNotEqual(c['claim_id'],d['claim_id'])
    def test_opposite_directions_without_ico_do_not_prove_conflict(self):
        a=K.make_claim(self.source,self.corpus);b=deepcopy(a);b['claim_id']='b';a['finding']['direction']='higher';b['finding']['direction']='lower'
        self.assertEqual(K.compare_claims(a,b)['relation_type'],'unknown')
    def test_population_difference_keeps_both_claims(self):
        a=K.make_claim(self.source,self.corpus);b=deepcopy(a);b['claim_id']='b';a['context']['population']='adults';b['context']['population']='children'
        r=K.compare_claims(a,b);self.assertEqual(r['relation_type'],'context_differs');self.assertIn('population',r['mismatched_slots'])
    def test_scoring_fields_blocked_recursively(self):
        for field in K.OFFLINE:
            with self.assertRaises(ValueError):K.clean_input(dict(nested=[{field:'secret'}]))
        self.assertEqual(K.clean_input(dict(question='Is there no difference?')),dict(question='Is there no difference?'))
    def test_requirements_must_be_from_question(self):
        x=dict(requirements={**{k:None for k in K.SLOTS},'target_time':None},answer_type='binary',other_constraints=[])
        self.assertEqual(A.validate_requirements(x,'Question'),x)
        x['requirements']['population']='invented'
        with self.assertRaises(ValueError):A.validate_requirements(x,'Question')
    def test_real_claim_schema(self):
        c=K.make_claim(self.source,self.corpus)
        self.assertTrue(K.C.validate_schema(c,K.schemas()['medical_claim']))
    def test_silver_rejection_preserves_original_proposal(self):
        value=dict(unit_id='s',claim_kind='trial_result',**{k:None for k in K.SLOTS},direction='lower',direction_evidence='lower',statistical_status='unknown',statistical_evidence=None)
        value['population']='children';value['guideline_version']='2026'
        c=V.claim(value,self.source,self.corpus,'q')
        self.assertIsNone(c['context']['population']);self.assertEqual(c['raw_semantic_proposal']['population'],'children')
        self.assertEqual(len(c['issues']),2);self.assertFalse(c['human_verified'])
    def test_silver_requirements_keep_only_question_anchored_fields(self):
        value=dict(requirements={**{k:None for k in K.SLOTS},'target_time':None},answer_type='binary',other_constraints=['Adults','invented'])
        value['requirements']['population']='Adults'
        result,rejected=V.requirements(value,'Adults comparing A and B')
        self.assertEqual(result['requirements']['population'],'Adults');self.assertEqual(result['other_constraints'],['Adults']);self.assertEqual(len(rejected),1)
    def test_silver_unanchored_direction_is_unknown_with_reason(self):
        value=dict(unit_id='s',claim_kind='trial_result',**{k:None for k in K.SLOTS},direction='higher',direction_evidence='invented',statistical_status='unknown',statistical_evidence=None)
        c=V.claim(value,self.source,self.corpus,'q');self.assertEqual(c['finding']['direction'],'unknown');self.assertTrue(c['issues'])


class StateChecks(unittest.TestCase):
    def setUp(self):
        self.corpus={'c':dict(text='Adults had lower risk at 6 months.',source=dict(document_id='d')),
                     'future':dict(text='Future higher risk.',source=dict(document_id='future_doc'))}
        self.src=dict(document_id='d',chunk_id='c',quote=self.corpus['c']['text'],span=[0,len(self.corpus['c']['text'])])
        self.claim=K.make_claim(self.src,self.corpus,question_id='q')
        self.req=S.requirements_from_question('Adults at 6 months',dict(requirements=dict(population='Adults',follow_up='6 months')))
        self.m=S.StateManager('run1','q','Adults at 6 months',self.req,'historical_observed',self.corpus)
    def ingest(self,n,claims=None):
        return self.m.ingest(n,[self.claim] if claims is None else claims,[],visible_chunk_ids={'c'},allowed_sources=[self.src])
    def test_judge_true_does_not_resolve_requirements(self):
        before=self.ingest(1);after=self.m.attach_historical_judge(dict(sufficient=True,gap_items=[]))
        self.assertIsNone(before['judge_decision'])
        self.assertTrue(after['unresolved_requirements'])
        self.assertTrue(all(r['status']!='supported' for r in after['requirements']))
    def test_no_future_or_offline_pool_sources(self):
        src=dict(document_id='future_doc',chunk_id='future',quote='Future higher risk.',span=[0,19])
        bad=K.make_claim(src,self.corpus,question_id='q')
        with self.assertRaisesRegex(ValueError,'Future or offline'):self.ingest(1,[bad])
    def test_cross_query_claim_rejected(self):
        bad=deepcopy(self.claim);bad['question_id']='q2'
        with self.assertRaisesRegex(ValueError,'Cross-query'):self.ingest(1,[bad])
    def test_missing_round_is_reported(self):
        self.ingest(1)
        with self.assertRaisesRegex(ValueError,'Non-contiguous'):self.ingest(3)
    def test_repeat_preserves_identity_and_first_seen(self):
        a=self.ingest(1);self.m.attach_historical_judge(dict(sufficient=False,gap_items=[]));b=self.ingest(2)
        self.assertEqual(a['claim_ids'],b['claim_ids']);self.assertFalse(b['new_claim_ids'])
        self.assertEqual(self.m.claims[self.claim['claim_id']]['first_seen_round'],1)
    def test_omitted_evidence_is_tracked_not_deleted(self):
        a=self.ingest(1);b=self.ingest(2,[])
        self.assertEqual(a['claim_ids'],b['claim_ids']);self.assertEqual(b['evidence_not_preserved_in_current_view'],a['visible_claim_ids'])
    def test_old_snapshot_is_not_mutated(self):
        a=self.ingest(1);original=deepcopy(a);self.m.attach_historical_judge(dict(sufficient=True,gap_items=[]));self.ingest(2)
        self.assertEqual(a,original)
    def test_future_relation_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'future/missing'):
            self.m.ingest(1,[self.claim],[dict(claim_ids=[self.claim['claim_id'],'future'])],visible_chunk_ids={'c'},allowed_sources=[self.src])
    def test_preview_retains_original_and_has_no_retriever(self):
        state=self.ingest(1);gap=[dict(category='attribute',target='risk',slot='follow up',description='need comparable risk')]
        p=S.build_next_query('Adults at 6 months',gap,state)
        self.assertTrue(p['q1_preview'].startswith('Adults at 6 months'));self.assertFalse(p['retriever_called'])
    def test_preview_budget_does_not_truncate_original(self):
        state=self.ingest(1)
        with self.assertRaises(ValueError):S.build_next_query('A'*101,[],state,max_chars=100)
    def test_preview_blocks_scoring_fields(self):
        state=self.ingest(1);state['gold_answer']='secret'
        with self.assertRaisesRegex(ValueError,'scoring'):S.build_next_query('Adults',[],state)
    def test_incomplete_trace_is_explicit(self):
        row=self.m.ingest(1,[],[],visible_chunk_ids=set(),allowed_sources=[],trace_complete=False)
        self.assertFalse(row['trace_complete']);self.assertTrue(row['unresolved_requirements'])
    def test_multiple_claims_from_one_quote(self):
        text='Treatment A increased survival but decreased pain.'
        corpus={'c':dict(text=text,source=dict(document_id='d'))};source=dict(document_id='d',chunk_id='c',quote=text,span=[0,len(text)])
        common=dict(unit_id='u',claim_kind='trial_result',**{k:None for k in K.SLOTS},statistical_status='unknown',statistical_evidence=None)
        sem=[dict(common,outcome='survival',direction='higher',direction_evidence='increased'),
             dict(common,outcome='pain',direction='lower',direction_evidence='decreased')]
        claims=S.ClaimBuilder(corpus).build([source],question_id='q',origin='posthoc_enrichment',semantic_by_source={K.E.digest(source):sem})
        self.assertEqual(len(claims),2);self.assertNotEqual(claims[0]['claim_id'],claims[1]['claim_id'])
    def test_rejected_proposals_not_passed_to_future_conflict_input(self):
        claim=deepcopy(self.claim);claim['raw_semantic_proposal']={'population':'invented'};claim['issues']=[{'field':'population'}]
        visible=S.ConflictAnalyzer.input_view(claim)
        self.assertNotIn('raw_semantic_proposal',visible);self.assertNotIn('issues',visible)
    def test_judge_input_view_is_immutable_and_only_current_claims(self):
        self.ingest(1);view=self.m.judge_input_view();original=deepcopy(view)
        self.m.attach_historical_judge(dict(sufficient=False,gap_items=[]));self.ingest(2,[])
        self.assertEqual(view,original);self.assertIsNone(view['evidence_state']['judge_decision'])
        self.assertEqual(view['claims'][0]['source']['quote'],self.src['quote'])
        self.assertNotIn('raw_semantic_proposal',view['claims'][0])
    def test_judge_input_view_cannot_be_captured_after_current_judge(self):
        self.ingest(1);self.m.attach_historical_judge(dict(sufficient=True,gap_items=[]))
        with self.assertRaisesRegex(ValueError,'before current Judge'):self.m.judge_input_view()


class ActualInputChecks(unittest.TestCase):
    def record(self,job,payload):
        import json
        return dict(job=job,messages=[dict(role='system',content='test'),dict(role='user',content=json.dumps(payload))])
    def test_json_encoded_scoring_field_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'scoring'):
            Z.check_messages(self.record('requirements',dict(question='Q',nested=dict(reference_answer='secret'))),'Q',set())
    def test_model_quote_must_be_from_this_question_pool(self):
        r=self.record('claims',dict(units=[dict(unit_id='S1',document_id='d',quote='Actual quote')]))
        self.assertEqual(Z.check_messages(r,'Q',{('d','Actual quote')})['units'][0]['quote'],'Actual quote')
        with self.assertRaisesRegex(ValueError,'candidate pool'):Z.check_messages(r,'Q',set())
    def test_requirements_cannot_silently_use_rewritten_question(self):
        with self.assertRaisesRegex(ValueError,'original question'):
            Z.check_messages(self.record('requirements',dict(question='rewritten')),'original',set())
    def test_model_relation_cannot_reference_another_question_quote(self):
        r=self.record('relations',dict(question='Q',pairs=[dict(pair_id='P1',claims=[dict(source=dict(document_id='foreign',quote='foreign text'))])]))
        with self.assertRaisesRegex(ValueError,'crossed question'):Z.check_messages(r,'Q',{('d','Actual quote')})

if __name__=='__main__':unittest.main()
