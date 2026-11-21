"""多Span出处、人工意见隔离、显式裁决及Judge当前轮引用；全部CPU。"""
from copy import deepcopy
from importlib import import_module
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

D=import_module('experiments.02_research.12_multispan_review_pilot.domain')
R=import_module('experiments.02_research.12_multispan_review_pilot.reviews')
S=import_module('experiments.02_research.12_multispan_review_pilot.smoke')
P=import_module('experiments.02_research.12_multispan_review_pilot.prepare')

class SourceChecks(unittest.TestCase):
    def setUp(self):
        self.text='Adults with MS received Treatment A or placebo. No significant difference in self-reported memory at 12 weeks.'
        self.corpus={'c':dict(candidate_id='c',text=self.text,source=dict(document_id='d'))}
        pivot=self.text.index('No significant')
        self.first=D.span(dict(document_id='d',chunk_id='c',quote=self.text[:pivot],span=[0,pivot]))
        self.second=D.span(dict(document_id='d',chunk_id='c',quote=self.text[pivot:],span=[pivot,len(self.text)]))
    def raw(self):
        fields={k:dict(value=None,anchors=[]) for k in D.FIELDS}
        for field,value,s in [('population','Adults with MS',self.first),('intervention','Treatment A',self.first),
            ('comparator','placebo',self.first),('outcome','self-reported memory',self.second),('follow_up','12 weeks',self.second),
            ('direction','no_significant_difference',self.second),('statistical_status','not_significant',self.second)]:
            anchor='No significant difference' if field in {'direction','statistical_status'} else value
            fields[field]=dict(value=value,anchors=[dict(span_id=s['span_id'],quote=anchor)])
        return dict(claims=[dict(atomic_proposition='No significant difference in self-reported memory at 12 weeks.',
            source_span_ids=[self.first['span_id'],self.second['span_id']],fields=fields,
            study_scope=dict(study_id=None,comparison_id=None,subgroup_id=None))])
    def claim(self):return S.parse_claims(self.raw(),[self.first,self.second],self.corpus)[0]
    def test_multi_sentence_same_document_preserves_field_provenance(self):
        c=self.claim();self.assertTrue(D.validate_claim(c,self.corpus));self.assertEqual(len(c['source_spans']),2)
        self.assertEqual(c['context']['population'],'Adults with MS');self.assertEqual(c['field_provenance']['population'][0]['span_id'],self.first['span_id'])
        self.assertEqual(c['document_scope']['same_study_status'],'needs_review')
    def test_no_significance_not_relabelled_zero_effect(self):
        self.assertEqual(self.claim()['finding']['direction'],'no_significant_difference')
    def test_unknown_not_forced_to_fill_all_pico_fields(self):
        self.assertIsNone(self.claim()['context']['dosage']);self.assertFalse(self.claim()['human_verified'])
    def test_quote_span_tamper_rejected(self):
        c=self.claim();c['source_spans'][0]['span'][0]=1
        with self.assertRaises(ValueError):D.validate_claim(c,self.corpus)
    def test_cross_document_studies_not_merged(self):
        c=self.claim();c['source_spans'][0]['document_id']='foreign'
        with self.assertRaises(ValueError):D.validate_claim(c,self.corpus)
    def test_syntactically_valid_cross_document_sources_rejected(self):
        c=self.claim();corpus=deepcopy(self.corpus);corpus['other']=dict(candidate_id='other',text=self.first['quote'],source=dict(document_id='foreign'))
        c['source_spans'][0]=D.span(dict(document_id='foreign',chunk_id='other',quote=self.first['quote'],span=[0,len(self.first['quote'])]))
        with self.assertRaisesRegex(ValueError,'Cross-document'):D.validate_claim(c,corpus)
    def test_field_cannot_borrow_question_condition(self):
        raw=self.raw();raw['claims'][0]['fields']['population']['value']='Children'
        with self.assertRaisesRegex(ValueError,'literally grounded'):S.parse_claims(raw,[self.first,self.second],self.corpus)
    def test_field_support_cannot_point_to_another_window(self):
        raw=self.raw();raw['claims'][0]['fields']['population']['anchors'][0]['span_id']='future'
        with self.assertRaisesRegex(ValueError,'Unknown field support'):S.parse_claims(raw,[self.first,self.second],self.corpus)
    def test_proposition_cannot_invent_medical_number(self):
        c=self.claim();c['atomic_proposition']='A 90 percent improvement at 12 weeks.'
        with self.assertRaisesRegex(ValueError,'number'):D.validate_claim(c,self.corpus)
    def test_one_sentence_can_form_two_atomic_claims(self):
        raw=self.raw();second=deepcopy(raw['claims'][0]);second['atomic_proposition']='Adults with MS received Treatment A or placebo.';raw['claims'].append(second)
        cs=S.parse_claims(raw,[self.first,self.second],self.corpus);self.assertEqual(len(cs),2);self.assertNotEqual(cs[0]['claim_id'],cs[1]['claim_id'])
    def test_automatic_claim_cannot_set_human_confirmed(self):
        c=self.claim();c['human_verified']=True
        with self.assertRaisesRegex(ValueError,'human'):D.validate_claim(c,self.corpus)
    def test_gold_evaluation_fields_rejected_recursively(self):
        for key in D.OFFLINE:
            with self.assertRaises(ValueError):D.clean(dict(nested=[{key:'hidden'}]))
    def test_windows_use_only_supplied_sentence_ids(self):
        rows=[dict(local_id=i,candidate_id='c',text=t) for i,t in enumerate(['Trial title.','Adults with MS received Treatment A.','No significant memory change.','12 weeks follow-up.'],1)]
        windows=D.windows('MS memory change',rows)
        self.assertLessEqual(len(windows),2);self.assertTrue(all(set(w['sentence_ids'])<={1,2,3,4} for w in windows))
    def test_untrusted_source_cannot_close_embedded_json_script(self):
        value=P.safe_json(dict(quote='</script><img src=x onerror=alert(1)> & text'))
        self.assertNotIn('<',value);self.assertNotIn('&',value)
    def test_repeated_support_spans_count_once_in_quote_budget(self):
        class Tokenizer:
            def encode(self,text,add_special_tokens=False):return text.split()
        self.assertEqual(S.quote_tokens([self.first,self.first],Tokenizer()),len(self.first['quote'].split()))
    def test_unextracted_candidate_never_becomes_verified_medical_claim(self):
        turn=dict(question_id='q',round=1,query='Q',selected_ids=['c'],extracted=[],trace_ref=dict(path='run/traces.jsonl'),
            retrieved=[dict(candidate_id='c',document_id='d',rank=1,score=.5,corpus_ref={})])
        row=D.candidate_memory(turn,dict(extractor_raw=dict(text='{"evidence_global_ids":[]}')))
        item=row['entries'][0];self.assertTrue(item['unextracted_candidate']);self.assertIsNone(item['relevant_claim_extracted']);self.assertFalse(item['observed_verified_medical_claim'])

class ReviewChecks(unittest.TestCase):
    setUp=SourceChecks.setUp
    raw=SourceChecks.raw
    claim=SourceChecks.claim
    def setup_review(self):
        source={k:v for k,v in self.second.items() if k!='span_id'};c=self.claim()
        unit=dict(unit_id='unit1',supports=[{k:v for k,v in self.first.items() if k!='span_id'},source])
        case=dict(question_id='q',cohort_role='review_pilot',highlight_unit_ids=['unit1'],candidates=[unit],silver_claims=[c],silver_relations=[])
        bundle=dict(cases=[case]);bundle['bundle_id']=D.K.E.digest(bundle)
        return R.template(case,bundle['bundle_id']),bundle
    def submitted(self,actor='A'):
        r,b=self.setup_review();r.update(annotator=actor,status='submitted',reviewed_at='2026-11-19T10:00:00+08:00')
        r['evidence_reviews']['unit1'].update(review_status='reviewed',relevance='partial',review_notes='Synthetic unit test; clinical uncertainty retained')
        return r,b
    def test_pending_template_valid_without_fake_reviewer(self):
        r,b=self.setup_review();self.assertEqual(R.validate(r,b,self.corpus)['status'],'pending')
    def test_submitted_needs_explicit_review_and_reviewer(self):
        r,b=self.setup_review();r.update(status='submitted',reviewed_at='2026-11-19T02:00:00Z')
        with self.assertRaisesRegex(ValueError,'annotator'):R.validate(r,b,self.corpus)
    def test_gold_flag_in_raw_review_is_rejected(self):
        r,b=self.submitted();r['human_verified']=True
        with self.assertRaisesRegex(ValueError,'Gold'):R.validate(r,b,self.corpus)
    def test_wrong_bundle_and_cross_question_unit_rejected(self):
        r,b=self.setup_review();r['bundle_id']='wrong'
        with self.assertRaises(ValueError):R.validate(r,b,self.corpus)
        r,b=self.setup_review();r['evidence_reviews']['foreign']=r['evidence_reviews'].pop('unit1')
        with self.assertRaisesRegex(ValueError,'cross-question'):R.validate(r,b,self.corpus)
    def test_answer_reveal_requires_initial_blind_review(self):
        r,b=self.setup_review();r['reference_revealed_at']='2026-11-19T03:00:00Z'
        with self.assertRaisesRegex(ValueError,'before initial'):R.validate(r,b,self.corpus)
    def test_highlight_only_cannot_claim_complete_gold(self):
        r,b=self.submitted();r['question_review']['evidence_complete']=True
        with self.assertRaisesRegex(ValueError,'complete evidence'):R.validate(r,b,self.corpus)
    def test_unknown_clinical_fields_need_notes_after_review(self):
        r,b=self.submitted();r['evidence_reviews']['unit1']['review_notes']=''
        with self.assertRaisesRegex(ValueError,'uncertain'):R.validate(r,b,self.corpus)
    def test_one_review_not_promoted_to_gold(self):
        r,b=self.submitted();summary,gold,_=R.merge([r],b,self.corpus);self.assertFalse(gold);self.assertFalse(summary[0]['human_verified'])
    def test_two_equal_votes_still_require_explicit_adjudication(self):
        a,b=self.submitted('A');c,_=self.submitted('B');summary,gold,_=R.merge([a,c],b,self.corpus)
        self.assertFalse(gold);self.assertEqual(summary[0]['status'],'needs_adjudication')
    def test_disagreements_are_preserved(self):
        a,b=self.submitted('A');c,_=self.submitted('B');c['evidence_reviews']['unit1']['relevance']='irrelevant'
        summary,gold,_=R.merge([a,c],b,self.corpus);self.assertTrue(summary[0]['differing_fields']);self.assertFalse(gold)
    def test_same_person_duplicate_final_exports_rejected(self):
        a,b=self.submitted()
        with self.assertRaisesRegex(ValueError,'Duplicate final'):R.merge([a,deepcopy(a)],b,self.corpus)
    def test_only_explicit_adjudication_after_two_reviews_creates_gold(self):
        a,b=self.submitted('A');c,_=self.submitted('B')
        a['question_review']['review_notes']='Synthetic explicit uncertainty decision'
        decision=dict(bundle_id=b['bundle_id'],question_id='q',adjudicator='test_C',status='adjudicated',reviewed_at='2026-11-19T04:00:00Z',review_notes='Synthetic explicit adjudication test',final_review=a)
        _,gold,_=R.merge([a,c],b,self.corpus,[decision]);self.assertEqual(len(gold),1);self.assertFalse(gold[0]['evidence_set_complete'])
    def test_one_reviewer_plus_adjudicator_not_enough(self):
        a,b=self.submitted();decision=dict(bundle_id=b['bundle_id'],question_id='q',adjudicator='test_C',status='adjudicated',reviewed_at='2026-11-19T04:00:00Z',review_notes='Synthetic',final_review=a)
        with self.assertRaisesRegex(ValueError,'two independent'):R.merge([a],b,self.corpus,[decision])
    def test_pending_auto_items_cannot_be_promoted_with_the_reviewed_item(self):
        a,b=self.submitted('A');c,_=self.submitted('B');a['evidence_reviews']['unit1']['review_status']='pending'
        # 另一条明确已审核项使submitted格式成立，但不能顺带将pending项升级。
        b['cases'][0]['candidates'].append(dict(unit_id='unit2',supports=b['cases'][0]['candidates'][0]['supports']))
        a['evidence_reviews']['unit2']=deepcopy(c['evidence_reviews']['unit1'])
        a['question_review']['review_notes']='Synthetic uncertainty'
        decision=dict(bundle_id=b['bundle_id'],question_id='q',adjudicator='test_C',status='adjudicated',reviewed_at='2026-11-19T04:00:00Z',review_notes='Synthetic',final_review=a)
        with self.assertRaisesRegex(ValueError,'Pending items'):R.merge([a,c],b,self.corpus,[decision])
    def test_sufficient_set_can_explicitly_require_two_context_spans(self):
        r,b=self.submitted();r['question_review']['sufficient_evidence_sets']=[[self.first['span_id'],self.second['span_id']]]
        self.assertTrue(R.validate(r,b,self.corpus))
    def setup_relation(self):
        r,b=self.submitted();case=b['cases'][0]
        cs=[D.sentence_claim({k:v for k,v in s.items() if k!='span_id'},self.corpus) for s in [self.first,self.second]]
        case['silver_claims']=cs;case['silver_relations']=[dict(relation_id='rel',claim_ids=[c['claim_id'] for c in cs])]
        b['bundle_id']=D.K.E.digest({k:v for k,v in b.items() if k!='bundle_id'});r['bundle_id']=b['bundle_id']
        r['relation_reviews']={'rel':dict(review_status='reviewed',relation_type='comparable_disagreement',comparability_confirmed=False,
            source_span_ids=[self.first['span_id'],self.second['span_id']],review_notes='Synthetic comparison review')}
        return r,b
    def test_direction_difference_requires_human_comparability_check(self):
        r,b=self.setup_relation()
        with self.assertRaisesRegex(ValueError,'comparability'):R.validate(r,b,self.corpus)
    def test_reviewed_relation_needs_original_support_from_both_sides(self):
        r,b=self.setup_relation();r['relation_reviews']['rel'].update(comparability_confirmed=True,source_span_ids=[self.first['span_id']])
        with self.assertRaisesRegex(ValueError,'both Claims'):R.validate(r,b,self.corpus)

class JudgeChecks(unittest.TestCase):
    def decision(self):return dict(sufficient=False,decision_basis='Outcome measurement is not established in the quoted material.',supporting_claim_ids=['c1'],unresolved_requirement_ids=['r1'],unresolved_relation_ids=[],gap_items=[dict(category='attribute',target='outcome',slot='measurement',description='Need the same patient-reported measurement')])
    def test_current_ids_accepted_without_claiming_semantic_verification(self):
        r=S.validate_decision(self.decision(),[dict(claim_id='c1')],[dict(requirement_id='r1')],[])
        self.assertIsNone(r['unsupported_decision_basis']);self.assertFalse(r['requirements_auto_resolved'])
    def test_future_or_missing_claim_citation_rejected(self):
        v=self.decision();v['supporting_claim_ids']=['future']
        with self.assertRaisesRegex(ValueError,'unsupported_decision_basis'):S.validate_decision(v,[dict(claim_id='c1')],[dict(requirement_id='r1')],[])
    def test_true_does_not_automatically_resolve_requirements(self):
        v=self.decision();v.update(sufficient=True,gap_items=[])
        r=S.validate_decision(v,[dict(claim_id='c1')],[dict(requirement_id='r1')],[])
        self.assertTrue(r['true_with_unresolved_requirements']);self.assertFalse(r['requirements_auto_resolved'])
    def test_empty_sufficient_basis_citations_rejected(self):
        v=self.decision();v.update(sufficient=True,gap_items=[],supporting_claim_ids=[])
        with self.assertRaisesRegex(ValueError,'without visible'):S.validate_decision(v,[dict(claim_id='c1')],[dict(requirement_id='r1')],[])
    def test_original_question_unchanged_requirements_are_question_only(self):
        q='Is memory higher, lower, or the same when comparing A to placebo in patients with MS?'
        rs=S.requirements(q);self.assertTrue(all(r['description'] in q for r in rs));self.assertTrue(all(r['status']=='unresolved' for r in rs))
    def test_gpu_guard_blocks_model_load(self):
        with patch.dict(D.CFG,dict(gpu_approved=False)):
            with self.assertRaises(PermissionError):S.execute(True)

class BrowserIntegration(unittest.TestCase):
    def test_workbench_edit_export_import_with_answer_hidden_by_default(self):
        path=D.RUN/'annotation/review_pilot/index.html'
        if not path.exists() or not shutil.which('node'):self.skipTest('Generated local package/Node unavailable')
        probe=subprocess.run(['node','-e',"require('jsdom')"],capture_output=True,text=True)
        if probe.returncode:self.skipTest('Existing jsdom unavailable; no dependency installation')
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'export.jsonl'
            result=subprocess.run(['node',str(Path(__file__).with_name('test_multispan_workbench.cjs')),str(path),str(target)],capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            bundle,corpus=R.load_bundle(path.parent)
            rows=list(D.K.read_rows(target));self.assertEqual(len(rows),15)
            for row in rows:R.validate(row,bundle,corpus)
            self.assertTrue(all(r['human_verified'] is False for r in rows))

if __name__=='__main__':unittest.main()
