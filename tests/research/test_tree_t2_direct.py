"""Hand-computable CPU tests for direct delivery, source safety and Gold gates."""
from importlib import import_module
import copy
import unittest

B='experiments.02_research.07_treerag_reproduction.tree04_t2_direct_v1.'
D=import_module(B+'adapter');E=import_module(B+'evaluate')


def group(gid,row='Complete recommendation',context='Header with conditions',kind='table_recommendation'):
    return dict(group_id=gid,alias_unit_ids=[gid+'a',gid+'b'],parent_chunk_ids=['c'+gid],kind=kind,
        representative=dict(unit_id=gid+'a',document_id='doc',row_number=3,kind=kind,
        row=dict(text=row),contexts=[dict(context_id='ctx:fixed',kind='table_footnote',text=context)],
        context_incomplete=False,unresolved_reasons=[]))


class DirectTests(unittest.TestCase):
    def test_shared_context_remains_visible_and_referenced(self):
        gs=[group('a'),group('b')];text,refs=D.render(gs)
        self.assertEqual(text.count('Header with conditions'),1)
        self.assertEqual(len(refs),2);self.assertTrue(all(x['context_ids']==['ctx:fixed'] for x in refs))
        self.assertIn('Complete recommendation',text);self.assertIn('doc',text)

    def test_repeated_context_diagnostic_keeps_all_context(self):
        text,_=D.render([group('a'),group('b')],share_context=False)
        self.assertEqual(text.count('Header with conditions'),2)

    def test_no_half_row_and_no_skip_over_large_item(self):
        gs=[group('a'),group('b',row='x'*10000),group('c')]
        rank=[dict(id=g['group_id'],score=1-i/10) for i,g in enumerate(gs)]
        r=D.pack(rank,gs,len,budget=600)
        self.assertEqual(r['selected_group_ids'],['a']);self.assertEqual(r['blocked_group'],'b')
        self.assertNotIn('cb',r['text'])

    def test_first_over_budget_returns_empty_without_fake_evidence(self):
        r=D.pack([dict(id='a',score=1)],[group('a')],len,budget=1)
        self.assertEqual(r['tokens'],0);self.assertEqual(r['text'],'');self.assertEqual(r['references'],[])

    def test_invented_or_missing_rank_rejected(self):
        with self.assertRaises(ValueError):D.pack([dict(id='invented',score=1)],[group('a')],len)

    def test_navigation_not_medical_row(self):
        g=group('a',kind='navigation_caption');r=D.pack([dict(id='a',score=1)],[g],len)
        self.assertEqual(r['medical_rows'],0);self.assertEqual(r['navigation_count'],1)
        self.assertIn('NAVIGATION ONLY',r['text'])

    def test_alias_context_divergence_cannot_be_silently_deduplicated(self):
        a=group('a')['representative'];a.update(equivalence_id='e')
        b=copy.deepcopy(a);a['unit_id']='u1';b['unit_id']='u2';b['contexts'][0]['text']='Different actual footnote'
        with self.assertRaises(ValueError):D.build_groups([dict(group_id='g',alias_unit_ids=['u1','u2'],parent_chunk_ids=['c'])],[a,b])

    def test_quote_mismatch_strictly_rejected(self):
        class Registry:
            def resolve(self,origin):return 'real'
        s=dict(text='fake',source_spans=[dict(origin=dict(char_start=0,char_end=4),quote='fake',unit_start=0,unit_end=4,chunk_links=[])])
        with self.assertRaises(ValueError):D.verify_segment(s,Registry())

    def test_source_outside_frozen_chunk_scope_rejected(self):
        class Registry:
            def resolve(self,origin):return 'real'
        s=dict(text='real',source_spans=[dict(origin=dict(char_start=0,char_end=4),quote='real',unit_start=0,unit_end=4,chunk_links=[])])
        with self.assertRaises(ValueError):D.verify_segment(s,Registry())

    def test_complete_quote_requires_all_source_ranges(self):
        s=dict(source_spans=[dict(origin=dict(char_start=0,char_end=4),chunk_links=[
            dict(chunk_id='c1',origin_start=0,origin_end=2),dict(chunk_id='c2',origin_start=2,origin_end=4)])])
        self.assertFalse(D.segment_present(s,{'c1'}));self.assertTrue(D.segment_present(s,{'c1','c2'}))

    def test_no_oxygen_not_also_positive_oxygen(self):
        u=dict(kind='table_recommendation',table_layout='treatment',columns=[dict(column=1,
            text='Hospitalised patients, no oxygen therapy (WHO 3)',source_spans=[])])
        r=D.conditions(u)
        self.assertEqual([x['value'] for x in r if x['field']=='oxygen_status'],['no_oxygen_therapy'])
        self.assertNotIn('clinical_severity',[x['field'] for x in r])

    def test_who_partial_overlap_is_unknown_not_mismatch(self):
        obs=[dict(field='who_scale',value='WHO 3–4')]
        self.assertEqual(D.lexical_relation(obs,{'who_scale':'WHO 4–7'}),'unknown')
        self.assertEqual(D.lexical_relation(obs,{'who_scale':'WHO 5–6'}),'different_explicit_condition')

    def test_different_condition_is_review_flag_not_clinical_error(self):
        self.assertEqual(D.lexical_relation([dict(field='setting',value='ambulatory')],{'setting':'hospitalized'}),
                         'different_explicit_condition')

    def test_gold_zero_no_recall_from_source_hints(self):
        a=dict(human_verified=False,gold_complete=False,candidate_target_unit_ids=['u'])
        self.assertIsNone(D.recall(['u'],a,{'u':dict(equivalence_id='e')}))

    def test_gold_requires_named_reviewer(self):
        a=dict(human_verified=True,gold_complete=True,required_evidence_groups=[dict(alternative_unit_ids=['u'])])
        self.assertIsNone(D.recall(['u'],a,{'u':dict(equivalence_id='e')}))

    def test_hand_calculated_gold_recall_and_aliases(self):
        us={'u':dict(equivalence_id='a'),'copy':dict(equivalence_id='a'),'v':dict(equivalence_id='b')}
        a=dict(human_verified=True,gold_complete=True,reviewer='synthetic_test_only',required_evidence_groups=[
            dict(alternative_unit_ids=['u','copy']),dict(alternative_unit_ids=['v'])])
        self.assertEqual(D.recall(['copy'],a,us),.5)

    def test_empty_gold_group_is_error(self):
        a=dict(human_verified=True,gold_complete=True,reviewer='synthetic',required_evidence_groups=[dict(alternative_unit_ids=[])])
        with self.assertRaises(ValueError):D.recall([],a,{})

    def test_string_flags_never_make_human_gold(self):
        a=dict(human_verified='false',gold_complete='true',reviewer='synthetic',required_evidence_groups=[dict(alternative_unit_ids=['u'])])
        self.assertIsNone(D.recall(['u'],a,{'u':dict(equivalence_id='e')}))

    def test_no_query_condition_is_unknown_not_vacuous_match(self):
        self.assertEqual(D.lexical_relation([dict(field='setting',value='ambulatory')],{}),'unknown')

    def test_body_present_but_topic_missing_is_identified_precisely(self):
        def segment(cid):return dict(source_spans=[dict(origin=dict(char_start=0,char_end=3),
            chunk_links=[dict(chunk_id=cid,origin_start=0,origin_end=3)])])
        u=dict(unit_id='u',kind='table_recommendation',equivalence_id='e',row=segment('row'),
            contexts=[dict(kind='topic_context',**segment('title'))],condition_observations=[],context_incomplete=False,unresolved_reasons=[])
        r=D.delivery([u],chunk_ids={'row'})[0]
        self.assertTrue(r['row_present']);self.assertFalse(r['required_source_context_present'])
        self.assertEqual(r['missing_context_kinds'],['topic_context']);self.assertIsNone(r['medical_self_contained'])
