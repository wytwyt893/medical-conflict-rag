"""Meaningful CPU budget/provenance/Gold gates. Vectors and XML below are synthetic."""
from importlib import import_module
import copy,json
from pathlib import Path
import sys
import unittest
import numpy as np
import tempfile

ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
B='experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.'
C=import_module(B+'common');A=import_module(B+'route_a');L=import_module(B+'route_b')
F=import_module('tests.research.test_tree_semantic_audit')
from medical_conflict_rag.contracts import RawOutput


def clinical(uid,eq,cid):
    return dict(unit_id=uid,equivalence_id=eq,kind='table_recommendation',extraction_status='supported',
        parent_chunk_ids=[cid],source_spans=[dict(origin=dict(char_start=0,char_end=3),
        chunk_links=[dict(chunk_id=cid,origin_start=0,origin_end=3)])],context=[])


class RowRetrievalTests(unittest.TestCase):
    def test_independent_branches_cannot_claim_same_project_gpu(self):
        snapshot={i:dict(uuid=f'test-{i}',used=0,util=0,pids=[],total=100) for i in (0,1)}
        with tempfile.TemporaryDirectory(dir='/tmp') as d:
            a,lock_a,_=C.reserve_idle(reader=lambda _:copy.deepcopy(snapshot),sleeper=lambda _:None,lock_directory=Path(d))
            try:
                b,lock_b,_=C.reserve_idle(reader=lambda _:copy.deepcopy(snapshot),sleeper=lambda _:None,lock_directory=Path(d))
                try:self.assertNotEqual(a,b)
                finally:lock_b.close()
            finally:lock_a.close()

    def test_busy_gpu_is_not_claimed_by_local_lock(self):
        snapshot={i:dict(uuid=f'test-{i}',used=1,util=0,pids=[],total=100) for i in (0,1)}
        with tempfile.TemporaryDirectory(dir='/tmp') as d:
            with self.assertRaises(RuntimeError):C.reserve_idle(reader=lambda _:snapshot,sleeper=lambda _:None,lock_directory=Path(d))
    def test_exact_dedup_reverses_all_duplicate_locations(self):
        cs,reader=F.fixture(duplicate=True);units,_,_,registry=C.U.recover(cs,reader=reader)
        index=A.build(cs,units,registry=registry)
        self.assertEqual(sum(len(g['alias_unit_ids']) for g in index['groups']),len(units))
        self.assertEqual({cid for g in index['groups'] for cid in g['parent_chunk_ids']},{c.candidate_id for c in cs})
        self.assertTrue(any(len(g['alias_unit_ids'])==2 for g in index['groups']))
        self.assertTrue(all(n['kind']!='generated_group' for n in index['nodes']))

    def test_distinct_oxygen_conditions_never_fuzzy_merge(self):
        cs,reader=F.fixture();units,_,_,registry=C.U.recover(cs,reader=reader);index=A.build(cs,units,registry=registry)
        no=next(u['unit_id'] for u in units if 'no oxygen' in u['evidence_quote'])
        yes=next(u['unit_id'] for u in units if 'oxygen therapy (WHO 4' in u['evidence_quote'])
        self.assertNotEqual(next(g['group_id'] for g in index['groups'] if no in g['alias_unit_ids']),
            next(g['group_id'] for g in index['groups'] if yes in g['alias_unit_ids']))

    def test_dense_scores_and_stable_tie(self):
        rank=A.rank_vectors(np.eye(2,dtype=np.float32),np.array([1,1],np.float32)/np.sqrt(2),['a','b'])
        self.assertEqual([r['id'] for r in rank],['a','b'])
        with self.assertRaises(ValueError):A.rank_vectors(np.array([[2.,0.]]),np.array([1.,0.]),['a'])

    def test_chunk_projection_uses_max_not_sum(self):
        groups=[dict(group_id='g1',parent_chunk_ids=['c1'],alias_unit_ids=['u1','u1copy']),
            dict(group_id='g2',parent_chunk_ids=['c1','c2'],alias_unit_ids=['u2'])]
        rank=A.project_groups([dict(id='g1',score=.6),dict(id='g2',score=.7)],groups,['c1','c2'])
        self.assertEqual([r['candidate_id'] for r in rank],['c1','c2']);self.assertEqual(rank[0]['score'],.7)
        self.assertEqual(len(rank[0]['supporting_rows']),2)

    def test_missing_projection_rank_rejected(self):
        with self.assertRaises(ValueError):A.project_groups([], [dict(group_id='g',parent_chunk_ids=['c'],alias_unit_ids=['u'])],['c'])

    def test_exact_token_budget_stops_before_large_chunk_without_skipping(self):
        cs,_=F.fixture();rank=[dict(candidate_id=c.candidate_id,score=1.) for c in cs]
        counts={c.candidate_id:len(c.text) for c in cs};budget=len(cs[0].text)+1
        final=A.final_context(rank,cs,counts,budget=budget,token_counter=len)
        self.assertEqual(final['chunk_ids'],[cs[0].candidate_id]);self.assertEqual(final['hits'][0]['text'],cs[0].text)
        self.assertLessEqual(final['tokens'],budget)

    def test_first_chunk_over_budget_is_empty_not_truncated(self):
        cs,_=F.fixture();rank=[dict(candidate_id=c.candidate_id,score=1.) for c in cs]
        result=A.final_context(rank,cs,{c.candidate_id:len(c.text) for c in cs},budget=1,token_counter=len)
        self.assertEqual(result['hits'],[])

    def test_unknown_or_duplicate_chunk_rejected(self):
        cs,_=F.fixture();r=[dict(candidate_id=cs[0].candidate_id,score=1.)]*2
        with self.assertRaises(ValueError):A.final_context(r,cs,{c.candidate_id:1 for c in cs},budget=100)

    def test_no_gold_means_na_despite_target_source_hint(self):
        u=[clinical('u','eq','c')]
        result=A.metrics([dict(alias_unit_ids=['u'])],['c'],u,
            dict(human_verified=False,gold_complete=False,candidate_target_unit_ids=['u']),20)
        self.assertIsNone(result['unit_recall']);self.assertIsNone(result['condition_mismatch_rate'])

    def test_hand_calculated_recall_and_mismatch_with_equivalent_aliases(self):
        units=[clinical('u1','e1','c1'),clinical('u1copy','e1','c1'),clinical('u2','e2','c2')]
        ann=dict(human_verified=True,gold_complete=True,required_evidence_groups=[dict(alternative_unit_ids=['u1','u1copy']),dict(alternative_unit_ids=['u2'])],
            required_chunk_groups=[dict(alternative_chunk_ids=['c1']),dict(alternative_chunk_ids=['c2'])],
            condition_labels_human_verified=True,query_conditions={'oxygen_status':'no_oxygen_therapy'},
            unit_condition_labels={'u1':{'oxygen_status':{'value':'oxygen_therapy'}}})
        result=A.metrics([dict(alias_unit_ids=['u1copy','u1'])],['c1'],units,ann,1)
        self.assertEqual(result['unit_recall'],.5);self.assertEqual(result['evidence_recall'],.5);self.assertEqual(result['chunk_recall'],.5)
        self.assertEqual(result['condition_mismatch_rate'],1.);self.assertEqual(result['condition_known_denominator'],1)

    def test_partial_chunk_does_not_equal_full_evidence_unit(self):
        unit=clinical('u','e','c1');unit['parent_chunk_ids']=['c1','c2']
        unit['source_spans']=[dict(origin=dict(char_start=0,char_end=4),chunk_links=[
            dict(chunk_id='c1',origin_start=0,origin_end=2),dict(chunk_id='c2',origin_start=2,origin_end=4)])]
        ann=dict(human_verified=True,gold_complete=True,required_evidence_groups=[dict(alternative_unit_ids=['u'])])
        self.assertEqual(A.metrics(None,['c1'],[unit],ann,1)['evidence_recall'],0.)
        self.assertEqual(A.metrics(None,['c1','c2'],[unit],ann,2)['evidence_recall'],1.)
        self.assertIsNone(A.metrics(None,['c1'],[unit],ann,1)['unit_recall'])

    def test_conflicting_alias_gold_condition_labels_are_not_silently_chosen(self):
        us=[clinical('u','e','c'),clinical('copy','e','c')]
        ann=dict(human_verified=True,gold_complete=True,required_evidence_groups=[dict(alternative_unit_ids=['u','copy'])],
            condition_labels_human_verified=True,query_conditions={'setting':'ambulatory'},
            unit_condition_labels={'u':{'setting':{'value':'ambulatory'}},'copy':{'setting':{'value':'hospitalized'}}})
        with self.assertRaises(ValueError):A.metrics([dict(alias_unit_ids=['u','copy'])],['c'],us,ann,1)

    def test_overlapping_who_ranges_are_unknown_not_false_conflicts(self):
        self.assertEqual(A.condition_relation({'who_scale':{'value':'WHO 3–4'}},{'who_scale':'WHO 4–7'}),'unknown')
        self.assertEqual(A.condition_relation({'who_scale':{'value':'WHO 3'}},{'who_scale':'WHO 4–7'}),'incompatible')


class LiteTests(unittest.TestCase):
    def setUp(self):
        cs,reader=F.fixture();units,_,_,registry=C.U.recover(cs,reader=reader)
        self.u=units[0];self.sp=C.V.compact_spans(self.u)
        self.sp['K1']=dict(span_id='synthetic:caption',kind='table_caption',text='WHO Ordinal Scale Patient State',source_spans=[])

    def row(self):return dict(unit_id=self.u['unit_id'],topics=[dict(value='anticoagulation',ref='T1')],
        observed_conditions=[dict(field='setting',value='hospitalized',ref='C1'),
            dict(field='oxygen_status',value='no_oxygen_therapy',ref='C1'),
            dict(field='who_ordinal_scale',value='WHO 3',ref='C1')])

    def test_sparse_valid_row_needs_no_unknown_list(self):
        payload,check=L.parse(RawOutput(json.dumps(self.row())),self.u,self.sp)
        self.assertTrue(check['schema_valid']);self.assertTrue(check['accepted_by_source_gate']);self.assertFalse(check['human_verified'])
        self.assertNotIn('unknown_fields',payload);self.assertIn('age',check['unobserved_fields'])

    def test_empty_arrays_are_valid_abstention_not_medical_recall(self):
        row=dict(unit_id=self.u['unit_id'],topics=[],observed_conditions=[])
        check=L.inspect(row,self.u,self.sp)
        self.assertTrue(check['accepted_by_source_gate']);self.assertTrue(check['lexical_omission_candidates']);self.assertIsNone(check['medical_omission_rate'])

    def test_schema_field_enum_pair_rejected_before_grounding(self):
        row=self.row();row['observed_conditions'][0]['value']='WHO 3'
        with self.assertRaises(ValueError):C.P.T.C.validate_schema(row,L.schema(self.u,self.sp))

    def test_no_evidence_cannot_fill_age(self):
        row=self.row();row['observed_conditions'].append(dict(field='age',value='at_least_12',ref='C1'))
        check=L.inspect(row,self.u,self.sp)
        self.assertTrue(check['schema_valid']);self.assertFalse(check['accepted_by_source_gate'])
        self.assertTrue(any(e.get('field')=='age' for e in check['errors']))

    def test_who_number_does_not_become_performance_status(self):
        row=self.row();row['observed_conditions'][-1]=dict(field='performance_status',value='WHO performance status 3',ref='C1')
        self.assertFalse(L.inspect(row,self.u,self.sp)['accepted_by_source_gate'])

    def test_ordinal_system_requires_real_context_not_number_only(self):
        sp=dict(self.sp);sp.pop('K1')
        self.assertIn('scale_identity_unconfirmed',[e['code'] for e in L.inspect(self.row(),self.u,sp)['errors']])

    def test_title_can_support_topic_not_patient_condition(self):
        row=self.row();row['observed_conditions'][0]['ref']='T1'
        self.assertIn('wrong_condition_scope',[e['code'] for e in L.inspect(row,self.u,self.sp)['errors']])

    def test_invented_short_ref_or_unit_rejected(self):
        for key in ('id','ref'):
            row=self.row()
            if key=='id':row['unit_id']='neighbor:row'
            else:row['observed_conditions'][0]['ref']='neighbor:C1'
            self.assertTrue(any(e['category']=='identity' for e in L.inspect(row,self.u,self.sp)['errors']))

    def test_topic_wrong_anchor_is_not_repaired(self):
        row=self.row();row['topics'][0]['ref']='C1'
        self.assertFalse(L.inspect(row,self.u,self.sp)['accepted_by_source_gate'])
        self.assertEqual(row['topics'][0]['ref'],'C1')

    def test_duplicate_fields_and_unknown_observed_value_rejected(self):
        row=self.row();row['observed_conditions'].append(copy.deepcopy(row['observed_conditions'][0]))
        self.assertIn('duplicate_or_missing_field',[e['code'] for e in L.inspect(row,self.u,self.sp)['errors']])
        row=self.row();row['observed_conditions'][0]['value']='unknown'
        self.assertFalse(L.inspect(row,self.u,self.sp)['accepted_by_source_gate'])

    def test_prompt_shares_schema_and_contains_exactly_one_unit(self):
        msgs=L.messages(self.u,self.sp);payload=json.loads(msgs[1]['content'])
        self.assertEqual(set(payload),{'unit_id','condition_scope_ref','source_text'})
        self.assertEqual(payload['unit_id'],self.u['unit_id'])
        self.assertEqual(json.loads(msgs[0]['content'].split('\n',1)[1]),L.schema(self.u,self.sp))
        self.assertNotIn('candidate_target',msgs[1]['content']);self.assertNotIn('unknown_fields',msgs[1]['content'])

    def test_truncation_is_not_auto_closed(self):
        with self.assertRaises(ValueError):L.parse(RawOutput(json.dumps(self.row()),finish_reason='length'),self.u,self.sp)


if __name__=='__main__':unittest.main()
