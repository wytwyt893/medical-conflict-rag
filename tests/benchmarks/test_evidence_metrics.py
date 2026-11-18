"""手算指标、NA语义、标注原句与跨轮数据边界；无网络或模型。"""
from copy import deepcopy
from importlib import import_module
import json
from math import log2
from pathlib import Path
import tempfile
import unittest

M=import_module('experiments.03_benchmark.evidence_audit_v1.metrics')
A=import_module('experiments.03_benchmark.evidence_audit_v1.annotations')
S=import_module('experiments.03_benchmark.evidence_audit_v1.sources')
T=import_module('experiments.03_benchmark.evidence_audit_v1.trace_io')
C=import_module('experiments.03_benchmark.evidence_audit_v1.checks')


class EvidenceMetricsTests(unittest.TestCase):
    def test_recall_hand_calculation(self):
        result=M.ranking_metrics(['x','a','b'],{'a':1,'b':1,'c':1},2,complete=True)
        self.assertEqual(result['recall']['value'],1/3)
        self.assertEqual(result['mrr']['value'],1/2)

    def test_graded_ndcg_hand_calculation(self):
        result=M.ranking_metrics(['b','x','a'],{'a':3,'b':1},3,complete=True)
        self.assertAlmostEqual(result['ndcg']['value'],(1+7/2)/(7+1/log2(3)))

    def test_mrr_cutoff(self):
        for k,expected in [(2,0),(3,1/3)]:
            self.assertEqual(M.ranking_metrics(['x','y','a'],{'a':1},k,complete=True)['mrr']['value'],expected)

    def test_perfect_ndcg(self):
        self.assertEqual(M.ranking_metrics(['a','b'],{'a':3,'b':1},20,complete=True)['ndcg']['value'],1)

    def test_equivalent_locations_count_once(self):
        values=M.ranking_metrics(['a','a2','b'],{'a':1,'a2':1,'b':1},2,complete=True,equivalence={'a2':'a'})
        self.assertEqual(values['recall']['denominator'],2)
        self.assertEqual(values['recall']['value'],1)

    def test_no_labels_is_na_not_zero(self):
        for item in M.ranking_metrics(['a'],None,20).values():self.assertIsNone(item['value'])

    def test_incomplete_labels_is_na(self):
        self.assertIsNone(M.ranking_metrics(['a'],{'a':1},20,complete=False)['recall']['value'])

    def test_empty_positive_reference_is_na(self):
        self.assertIsNone(M.ranking_metrics(['a'],{},20,complete=True)['mrr']['value'])

    def test_bad_k_and_grade_rejected(self):
        for k in (0,-1,False):
            with self.assertRaises(ValueError):M.ranking_metrics([],{},k,complete=True)
        with self.assertRaises(ValueError):M.ranking_metrics(['a'],{'a':-1},5,complete=True)

    def test_retention_conditional_vs_end_to_end(self):
        result=M.retention({'a','b','x'},{'a'}, {'a','b','c'},complete=True)
        self.assertEqual(result['conditional']['value'],1/2)
        self.assertEqual(result['end_to_end']['value'],1/3)

    def test_no_retrieved_gold_conditional_na_e2e_zero(self):
        result=M.retention({'x'},{'x'},{'a'},complete=True)
        self.assertIsNone(result['conditional']['value'])
        self.assertEqual(result['end_to_end']['value'],0)

    def test_selected_outside_retrieval_rejected(self):
        with self.assertRaises(ValueError):M.retention({'a'},{'b'},{'b'},complete=True)

    def test_unit_coverage_hand_calculation(self):
        self.assertEqual(M.coverage({'a','x'},{'a','b'},complete=True)['value'],.5)

    def test_sufficient_sets_are_alternatives(self):
        sets=[['a','b'],['c']]
        self.assertEqual(M.requirement_coverage({'c'},sets,complete=True)['value'],1)
        self.assertEqual(M.missing_units({'c'},sets,complete=True)['value'],0)
        self.assertEqual(M.missing_units({'a'},sets,complete=True)['value'],1)

    def test_requirement_coverage_has_own_denominator(self):
        requirements=[{'alternative_unit_sets':[['a','b'],['c']]},{'alternative_unit_sets':[['d']]}]
        self.assertEqual(M.evidence_requirement_coverage({'c'},requirements,complete=True)['value'],.5)

    def test_conflict_pair_needs_both_sides(self):
        self.assertEqual(M.conflict_pair_coverage({'a','b'},[['a','b'],['a','c']],complete=True)['value'],.5)

    def test_conflict_pair_dedup(self):
        result=M.conflict_pair_coverage({'a','b'},[['a','b'],['b','a']],complete=True)
        self.assertEqual(result['denominator'],1)
        self.assertEqual(result['value'],1)

    def test_no_confirmed_conflict_pairs_is_na(self):
        self.assertIsNone(M.conflict_pair_coverage([],[],complete=True)['value'])

    def test_cumulative_recall_monotonic(self):
        values=M.cumulative([['a'],['a','b'],[],['c']],{'a','b','c'},complete=True)
        self.assertEqual([r['recall']['value'] for r in values],[1/3,2/3,2/3,1])
        self.assertEqual(values[1]['repeated']['value'],.5)
        self.assertEqual(values[1]['novel_gold_gain']['value'],1/3)

    def test_early_stop_carry_forward_not_extra_calls(self):
        values=M.cumulative([['a']],{'a','b'},complete=True)
        self.assertEqual([r['recall']['value'] for r in values],[.5]*4)
        self.assertEqual([r['called'] for r in values],[True,False,False,False])

    def test_unknown_cumulative_gold_na_but_novelty_available(self):
        values=M.cumulative([['a'],['a','b']])
        self.assertIsNone(values[1]['novel_gold_gain']['value'])
        self.assertEqual(values[1]['novel_unique_count'],1)

    def test_unordered_selected_not_assigned_ranking(self):
        # SetR只调用集合指标；排序指标入口保留给有人工等级且有定义的Retriever排名。
        result=M.retention(['a','b'],['b','a'],['a','b'],complete=True)
        self.assertEqual(set(result),{'conditional','end_to_end'})


class AnnotationAndTraceTests(unittest.TestCase):
    def blank(self):
        return A.blank_annotation({'dataset':'tempomed','question_id':'q','question':'question'})

    def annotated(self):
        row=self.blank();row.update(label_tier='gold',annotation_status='adjudicated',evidence_set_complete=True,
                                   sufficiency_sets_complete=True,reviewers=['r1','r2'])
        row['evidence_units']=[dict(unit_id='u',equivalence_group='g',claim='ABC',
            context=dict(population=None,intervention=None,comparator=None,outcome=None,
                         time=dict(publication=None,effective=None,question_as_of=None),conditions=[]),
            supports=[dict(document_id='d',chunk_id='c',quote='ABC',start=2,end=5)],requirement_ids=['r'])]
        row['requirements']=[dict(requirement_id='r',description='required',alternative_unit_sets=[['u']])]
        row['sufficient_evidence_sets']=[['u']]
        return row

    def test_blank_is_valid_but_not_gold(self):
        row=self.blank();self.assertTrue(A.validate_annotation(row));self.assertFalse(row['evidence_set_complete'])
        result=M.annotation_metrics(row,{'retrieved':{'chunks':['c']},'selected':{'chunks':['c']},'extracted':{'extracted':[]}})
        self.assertIsNone(result['retrieved']['coverage']['value'])

    def test_unicode_quote_offsets_and_source(self):
        row=self.annotated();corpus={'c':dict(text='甲乙ABC',source={'document_id':'d'})}
        self.assertTrue(A.validate_annotation(row,corpus))
        result=M.annotation_metrics(row,{'retrieved':{'chunks':['c']},'selected':{'chunks':['c']},
            'extracted':{'extracted':[dict(candidate_id='c',start=2,end=5)]}},corpus=corpus)
        self.assertEqual(result['extracted']['coverage']['value'],1)

    def test_partial_quote_does_not_count_unit(self):
        self.assertEqual(M.hit_units(self.annotated(),extracted=[dict(candidate_id='c',start=2,end=4)]),set())

    def test_source_id_does_not_imply_quote_coverage(self):
        self.assertEqual(M.hit_units(self.annotated(),chunks=['another_chunk_same_document']),set())

    def test_wrong_quote_is_mapping_error(self):
        with self.assertRaisesRegex(ValueError,'mapping'):
            A.validate_annotation(self.annotated(),{'c':dict(text='甲乙DEF',source={'document_id':'d'})})

    def test_gold_needs_two_reviewers(self):
        row=self.annotated();row['reviewers']=['r1']
        with self.assertRaises(ValueError):A.validate_annotation(row)

    def test_pending_cannot_claim_complete(self):
        row=self.blank();row['evidence_set_complete']=True
        with self.assertRaises(ValueError):A.validate_annotation(row)

    def test_annotation_schema_rejects_unknown_clinical_category(self):
        row=self.blank();row['conflict_types']=['automatically_conflict_because_tempomed']
        with self.assertRaises(ValueError):A.validate_annotation(row)

    def test_annotation_schema_rejects_extra_fields(self):
        row=self.blank();row['gold_answer']='A'
        with self.assertRaises(ValueError):A.validate_annotation(row)

    def test_label_field_in_model_json_is_rejected(self):
        payload={'ORIGINAL QUESTION':'Q','CONTEXT':[{'text':'text','answer_as_released':'yes'}]}
        with self.assertRaises(ValueError):C.check_model_input([{'role':'user','content':json.dumps(payload)}],'Q')

    def test_medical_yes_no_words_are_not_false_leakage(self):
        payload={'ORIGINAL QUESTION':'Q','CONTEXT':[{'text':'The answer was no significant difference.'}]}
        self.assertEqual(C.check_model_input([{'role':'user','content':json.dumps(payload)}],'Q'),1)

    def test_official_text_question_identity_checked(self):
        self.assertEqual(C.check_model_input([{'role':'user','content':'QUESTION:\nQ\n\nCONTEXT:\nsource'}],'Q'),1)
        with self.assertRaises(ValueError):C.check_model_input([{'role':'user','content':'QUESTION:\nOther\n\nCONTEXT:\nsource'}],'Q')

    def test_unmapped_unit_reference_rejected(self):
        row=self.annotated();row['sufficient_evidence_sets']=[['missing']]
        with self.assertRaises(ValueError):A.validate_annotation(row)

    def test_all_gap_descriptions_are_transmitted(self):
        gap=[dict(category='attribute',target='life expectancy',slot='prognosis',description='Need detailed numerical definition.')]
        current=dict(query_gap_items=gap,query_mode='full_gap_v1',retrieval_query=T.full_query('Q and options',gap))
        self.assertTrue(T.check_query('Q and options',current,{'gap_items':gap}))
        current['retrieval_query']='Q and options life expectancy prognosis'
        with self.assertRaises(ValueError):T.check_query('Q and options',current,{'gap_items':gap})

    def test_old_gap_not_silently_accumulated(self):
        old=dict(category='other',target='old',slot='old',description='old')
        new=dict(category='other',target='new',slot='new',description='new')
        current=dict(query_gap_items=[old,new],query_mode='full_gap_v1',retrieval_query=T.full_query('Q',[old,new]))
        with self.assertRaises(ValueError):T.check_query('Q',current,{'gap_items':[new]})

    def test_duplicate_question_not_overwritten(self):
        with self.assertRaises(ValueError):S.keyed([({'question_id':'q'},{}),({'question_id':'q'},{})])

    def test_complete_row_not_answer_only_owner_matching(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);(p/'predictions.jsonl').write_text(json.dumps({'question_id':'q','answer':'a','elapsed_seconds':1})+'\n')
            record={'question_id':'q','answer':'a','elapsed_seconds':2};ref={'row_sha256':S.digest(record)}
            with self.assertRaisesRegex(ValueError,'Unmapped|unmapped|Ambiguous'):
                S.choose_owners(S.ReadOnlyStore(p),{'q':(record,ref)},[p])

    def test_incomplete_tail_explicitly_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);f=p/'partial.jsonl';f.write_bytes(b'{"question_id":"q"}\n{"question_id":')
            store=S.ReadOnlyStore(p)
            self.assertEqual(len(list(store.rows(f,tolerate_unfinished_tail=True))),1)
            self.assertEqual(store.issues[0]['kind'],'unused_incomplete_tail')


if __name__=='__main__':unittest.main()
