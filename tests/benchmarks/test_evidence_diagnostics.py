"""SetR顺序手算、部分序标注、逐轮进展与G2/G3退化统计边界；仅CPU。"""
from copy import deepcopy
from importlib import import_module
from math import log2
import unittest

R=import_module('experiments.03_benchmark.evidence_audit_v1.setr_ranking')
D=import_module('experiments.03_benchmark.evidence_audit_v1.paired_diagnosis')


def turn():
    return dict(dataset='tempomed', question_id='q', round=1, question_sha256='identity', query='question plus gap',
        retrieved=[dict(candidate_id=c,document_id=d) for c,d in [('a','good'),('b','bad'),('c','another')]],
        selected_ids=['b','a'],setr_order_kind='emitted_preference_order_not_gold_ranking',
        judge=dict(sufficient=False,gap_items=[dict(target='x',slot='y',description='need z')]),
        extracted=[],accumulated=[],accumulated_view_available=True)


def labelled(t):
    a=R.ranking_template(t)
    a.update(annotation_status='adjudicated', label_tier='gold', reviewers=['r1','r2'],
             relevance_grades={'a':3,'b':0,'c':1},complete_for_pool=True)
    return a


class SetRRankingTests(unittest.TestCase):
    def test_fixed_selection_order_reversal_is_worse(self):
        t=turn();r=R.evaluate_setr_ranking(t,labelled(t),k=2)
        self.assertAlmostEqual(r['order_only']['setr']['ndcg']['value'],1/log2(3))
        self.assertEqual(r['order_only']['retriever_restricted']['ndcg']['value'],1)
        self.assertLess(r['order_only']['delta']['ndcg'],0)
        self.assertEqual(r['order_only']['setr']['mrr']['value'],1/2)

    def test_selected_only_does_not_hide_selection_loss(self):
        t=turn();a=labelled(t);r=R.evaluate_setr_ranking(t,a,k=2)
        self.assertEqual(r['order_only']['setr']['recall']['value'],1)
        self.assertEqual(r['selection_and_order']['recall']['value'],1/2)
        self.assertAlmostEqual(r['selection_and_order']['ndcg']['value'],(7/log2(3))/(7+1/log2(3)))

    def test_unselected_items_are_not_padded_into_setr_output(self):
        t=turn();t['selected_ids']=['b'];r=R.evaluate_setr_ranking(t,labelled(t),k=20)
        self.assertEqual(r['selection_and_order']['mrr']['value'],0)
        self.assertEqual(r['selection_and_order']['recall']['value'],0)

    def test_unknown_grades_are_na_not_zero(self):
        t=turn();r=R.evaluate_setr_ranking(t)
        self.assertIsNone(r['order_only']['setr']['ndcg']['value'])
        self.assertIsNone(r['selection_and_order']['mrr']['value'])

    def test_partial_pool_can_still_score_fully_labelled_selection(self):
        t=turn();a=labelled(t);a['relevance_grades']['c']=None;a['complete_for_pool']=False
        r=R.evaluate_setr_ranking(t,a)
        self.assertIsNotNone(r['order_only']['setr']['ndcg']['value'])
        self.assertIsNone(r['selection_and_order']['ndcg']['value'])

    def test_unordered_set_is_never_rank_scored(self):
        t=turn();a=labelled(t);t['setr_order_kind']='unordered_set'
        self.assertEqual(R.evaluate_setr_ranking(t,a)['order_only']['setr']['ndcg']['reason'],'unordered_setr_output')

    def test_strict_pairs_do_not_require_total_order(self):
        t=turn();a=labelled(t);a['complete_for_pool']=False;a['relevance_grades']={x:None for x in 'abc'}
        a['strict_preferences']=[dict(better='a',worse='b',reason='closer patient condition'),
                                 dict(better='a',worse='c',reason='needed comparison')]
        r=R.evaluate_setr_ranking(t,a)
        self.assertEqual(r['pairwise_accuracy']['value'],0)
        self.assertEqual(r['preference_pair_retention']['value'],1/2)
        self.assertIsNone(r['order_only']['setr']['ndcg']['value'])

    def test_equivalent_chunks_do_not_duplicate_gain(self):
        t=turn();t['selected_ids']=['b','a','c'];a=labelled(t)
        a['relevance_grades']={'a':3,'b':3,'c':0};a['equivalence_groups']={'a':'unit1','b':'unit1'}
        r=R.evaluate_setr_ranking(t,a,k=2)
        self.assertEqual(r['selection_and_order']['recall']['denominator'],1)
        self.assertEqual(r['selection_and_order']['ndcg']['value'],1)

    def test_wrong_round_or_query_mapping_rejected(self):
        for field,value in [('round',2),('query_sha256','wrong'),('candidate_ids',['a','c','b'])]:
            t=turn();a=labelled(t);a[field]=value
            with self.assertRaisesRegex(ValueError,'identity'):R.evaluate_setr_ranking(t,a)

    def test_false_completeness_and_unreviewed_gold_rejected(self):
        for edit in [dict(reviewers=['r1']),dict(relevance_grades={'a':3,'b':0,'c':None})]:
            t=turn();a=labelled(t);a.update(edit)
            with self.assertRaises(ValueError):R.evaluate_setr_ranking(t,a)

    def test_bad_selection_and_grade_rejected(self):
        t=turn();t['selected_ids']=['a','a']
        with self.assertRaises(ValueError):R.evaluate_setr_ranking(t)
        t=turn();a=labelled(t);a['relevance_grades']['a']=4
        with self.assertRaises(ValueError):R.evaluate_setr_ranking(t,a)

    def test_proxy_is_document_only_and_requires_informative_mix(self):
        t=turn();r=R.source_proxy_order(t,['good'])
        self.assertEqual(r['tier'],'source_proxy');self.assertEqual(r['unit'],'document')
        self.assertLess(r['ndcg_delta'],0)
        self.assertFalse(R.source_proxy_order(t,['good','bad'])['eligible'])


class PairedProgressTests(unittest.TestCase):
    def test_frozen_outcome_invalid_takes_precedence(self):
        t=turn();t['judge']['sufficient']=True
        self.assertEqual(D.stop_path(dict(outcome='invalid'),[t]),'engineering_invalid')
        self.assertEqual(D.stop_path(dict(outcome='incorrect'),[t]),'sufficient_round1')

    def test_insufficient_four_rounds_is_observed_not_conflict_label(self):
        ts=[turn() for _ in range(4)]
        self.assertEqual(D.stop_path(dict(outcome='incorrect'),ts),'insufficient_at_round4')

    def test_retrieval_stagnation_is_not_gold_evidence_failure(self):
        a=turn();b=deepcopy(a);b['round']=2
        b['extracted']=[dict(candidate_id='a',start=1,end=3,text_sha256='quote')]
        r=D.progression([a,b])
        self.assertTrue(r['all_later_no_new_chunks']);self.assertFalse(r['all_later_no_new_exact_spans'])
        self.assertEqual(r['transitions'][0]['new_exact_spans'],1)
        self.assertEqual(r['exact_gap_repeat_transitions'],1)

    def test_repeated_quote_is_not_counted_new_by_citation_alias(self):
        a=turn();a['extracted']=[dict(evidence_id='E1',candidate_id='a',start=1,end=3,text_sha256='quote')]
        b=deepcopy(a);b['round']=2;b['extracted'][0]['evidence_id']='different_alias'
        self.assertTrue(D.progression([a,b])['all_later_no_new_exact_spans'])

    def test_single_round_does_not_claim_stagnation(self):
        p=D.progression([turn()]);self.assertFalse(p['last_no_new_exact_spans'])
        self.assertEqual(p['exact_gap_comparable_transitions'],0)


if __name__=='__main__':unittest.main()
