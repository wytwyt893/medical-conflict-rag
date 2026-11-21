"""12句真实规则复现、逐Claim错误隔离和J2当前来源；不加载模型。"""
from copy import deepcopy
from collections import Counter
from importlib import import_module
import json
from math import log
import unittest

I=import_module('experiments.02_research.13_preselection_x2_repair.claim_interface')
A=import_module('experiments.02_research.13_preselection_x2_repair.audit')
D=I.D

class ClaimRepairTests(unittest.TestCase):
    def setUp(self):
        self.text='Adults with MS received Treatment A or placebo. No significant difference in self-reported memory at 12 weeks.'
        self.corpus={'c':dict(candidate_id='c',text=self.text,source=dict(document_id='d',title='Current paper'))}
        pivot=self.text.index('No significant')
        self.spans=[D.span(dict(document_id='d',chunk_id='c',quote=self.text[:pivot],span=[0,pivot])),D.span(dict(document_id='d',chunk_id='c',quote=self.text[pivot:],span=[pivot,len(self.text)]))]
        self.raw=dict(atomic_proposition='No significant difference in self-reported memory at 12 weeks.',source_span_ids=[s['span_id'] for s in self.spans],
            fields={k:dict(value='unknown' if k in {'direction','statistical_status'} else None,anchors=[]) for k in D.FIELDS},
            study_scope=dict(study_id=None,comparison_id=None,subgroup_id=None))
        for key,value,source,quote in [('population','Adults with MS',self.spans[0],'Adults with MS'),('outcome','self-reported memory',self.spans[1],'self-reported memory'),
            ('direction','no_significant_difference',self.spans[1],'No significant difference'),('statistical_status','not_significant',self.spans[1],'No significant difference')]:
            self.raw['fields'][key]=dict(value=value,anchors=[dict(span_id=source['span_id'],quote=quote)])
    def receive(self,claims):return I.receive(json.dumps({'claims':claims}),self.spans,self.corpus)
    def test_same_schema_validates_nested_enums_and_example(self):
        self.assertFalse(I.schema_errors({'claims':[self.raw]}));prompt=I.prompt(self.spans)
        schema,example=prompt.split('\nOUTPUT_SCHEMA\n')[1].split('\nFORMAT_EXAMPLE\n')
        self.assertFalse(I.schema_errors(json.loads(example),json.loads(schema)))
        self.assertEqual(set(I.schema()['$defs']['fields']['required']),set(D.FIELDS))
    def test_direction_bare_string_is_not_normalized(self):
        r=deepcopy(self.raw);r['fields']['direction']='higher';result=self.receive([r])
        self.assertEqual(result['schema_pass'],0);self.assertFalse(result['accepted_claims'])
        self.assertIn('fields.direction',result['claim_checks'][0]['errors'][0]['path'])
    def test_legal_claim_survives_other_invalid_claim(self):
        bad=deepcopy(self.raw);bad['fields']['population']['value']='Children'
        result=self.receive([self.raw,bad]);self.assertEqual(len(result['accepted_claims']),1)
        self.assertEqual(result['source_pass'],2);self.assertEqual(result['fields_pass'],1)
        self.assertEqual(result['claim_checks'][1]['errors'][0]['stage'],'field_support')
    def test_unknown_id_does_not_get_guessed(self):
        r=deepcopy(self.raw);r['source_span_ids'][0]='nearby_id';result=self.receive([r,self.raw])
        self.assertEqual(result['claim_checks'][0]['errors'][0]['code'],'unknown_span_id');self.assertEqual(len(result['accepted_claims']),1)
    def test_anchor_in_window_but_not_claim_sources_is_rejected(self):
        r=deepcopy(self.raw);r['source_span_ids']=r['source_span_ids'][1:];result=self.receive([r])
        self.assertEqual(result['schema_pass'],1);self.assertEqual(result['source_pass'],0)
        self.assertEqual(result['claim_checks'][0]['errors'][0]['code'],'anchor_outside_claim_sources')
    def test_field_quote_not_verbatim_is_rejected(self):
        r=deepcopy(self.raw);r['fields']['population']['anchors'][0]['quote']='Children with MS'
        self.assertEqual(self.receive([r])['claim_checks'][0]['errors'][0]['code'],'quote_not_verbatim')
    def test_unsupported_field_not_cleared_or_rewritten(self):
        r=deepcopy(self.raw);r['fields']['population']['value']='Children';result=self.receive([r])
        self.assertEqual(result['fields_pass'],0);self.assertEqual(r['fields']['population']['value'],'Children')
    def test_known_direction_needs_anchor(self):
        r=deepcopy(self.raw);r['fields']['direction']['anchors']=[]
        self.assertEqual(self.receive([r])['claim_checks'][0]['errors'][0]['code'],'missing_field_support')
    def test_explicit_unknown_fields_accepted_without_filling(self):
        r=deepcopy(self.raw)
        for key in D.FIELDS:r['fields'][key]=dict(value='unknown' if key in {'direction','statistical_status'} else None,anchors=[])
        c=self.receive([r])['accepted_claims'][0];self.assertIsNone(c['context']['comparator']);self.assertFalse(c['human_verified'])
    def test_multiple_source_spans_preserved(self):
        c=self.receive([self.raw])['accepted_claims'][0];self.assertEqual(len(c['source_spans']),2);self.assertEqual(c['document_scope']['same_study_status'],'needs_review')
    def test_one_sentence_can_support_different_claims(self):
        other=deepcopy(self.raw);other['atomic_proposition']='Adults with MS received Treatment A or placebo.'
        self.assertEqual(len(self.receive([self.raw,other])['accepted_claims']),2)
    def test_duplicate_claim_rejected_individually(self):
        r=self.receive([self.raw,self.raw]);self.assertEqual(len(r['accepted_claims']),1)
        self.assertEqual(r['claim_checks'][1]['errors'][0]['code'],'duplicate_claim')
    def test_duplicate_span_rejected(self):
        r=deepcopy(self.raw);r['source_span_ids'].append(r['source_span_ids'][0]);self.assertEqual(self.receive([r])['schema_pass'],0)
    def test_duplicate_anchor_rejected(self):
        r=deepcopy(self.raw);r['fields']['population']['anchors']*=2;self.assertEqual(self.receive([r])['schema_pass'],0)
    def test_inconsistent_registry_cannot_be_silently_deduplicated(self):
        with self.assertRaises(I.IdentityError):I.receive(json.dumps({'claims':[self.raw]}),[self.spans[0],*self.spans],self.corpus)
    def test_ambiguous_phrase_is_not_given_a_guessed_offset(self):
        text='memory memory';source=D.span(dict(document_id='r',chunk_id='r',quote=text,span=[0,len(text)]));raw=deepcopy(self.raw)
        raw['source_span_ids']=[source['span_id']]
        for key in raw['fields']:raw['fields'][key]=dict(value=None,anchors=[])
        raw['fields']['outcome']=dict(value='memory',anchors=[dict(span_id=source['span_id'],quote='memory')])
        result=I.receive(json.dumps({'claims':[raw]}),[source],{'r':dict(text=text,source=dict(document_id='r'))})
        self.assertEqual(result['claim_checks'][0]['errors'][0]['code'],'ambiguous_quote_position')
    def test_cross_document_claim_is_not_merged(self):
        foreign=D.span(dict(document_id='f',chunk_id='f',quote='Another study.',span=[0,14]));corpus={**self.corpus,'f':dict(text='Another study.',source=dict(document_id='f'))}
        raw=deepcopy(self.raw);raw['source_span_ids'].append(foreign['span_id'])
        r=I.receive(json.dumps({'claims':[raw]}),self.spans+[foreign],corpus)
        self.assertEqual(r['claim_checks'][0]['errors'][0]['code'],'cross_document_claim')
    def test_malformed_json_and_duplicate_keys_not_repaired(self):
        for text in ['{"claims":[','{"claims":[],"claims":[]}']:
            r=I.receive(text,self.spans,self.corpus);self.assertEqual(r['status'],'invalid_json');self.assertIsNone(r['proposed_count'])
    def test_output_exhaustion_not_accepted_even_with_json(self):
        self.assertEqual(I.receive('{"claims":[]}',self.spans,self.corpus,'length')['status'],'invalid_json')
    def test_no_silent_truncation_of_excess_claims(self):
        r=self.receive([self.raw]*4);self.assertEqual(r['status'],'invalid_envelope');self.assertFalse(r['accepted_claims'])
    def test_numbers_not_found_in_sources_rejected(self):
        r=deepcopy(self.raw);r['atomic_proposition']='90 percent improvement.';self.assertEqual(self.receive([r])['fields_pass'],0)
    def test_structured_decoding_not_falsely_advertised(self):
        with self.assertRaises(NotImplementedError):I.prompt(self.spans,structured_decoding=True)
    def test_cpu_replay_does_not_authorize_new_gpu_generation(self):
        class LoadedBackend:model_weights_loaded=True;gpu_used=True
        with self.assertRaises(PermissionError):I.run_x2({},LoadedBackend(),None,None,None,None,approved=True)
    def test_empty_judge_does_not_inherit_any_metadata(self):
        result=I.judge_request({'original_module_calls':{'judge':'old data'}},[])
        self.assertEqual(result['status'],'no_valid_evidence');self.assertIsNone(result['payload']);self.assertIsNone(result['messages']);self.assertFalse(result['model_call_required'])
    def test_judge_metadata_comes_only_from_visible_claims(self):
        c=self.receive([self.raw])['accepted_claims'][0]
        data=dict(question='Memory change?',selected_chunks=list(self.corpus.values()),span_registry={str(i):s for i,s in enumerate(self.spans)},
            original_module_calls=dict(judge=dict(record=dict(messages=[{},dict(content='old irrelevant metadata')]))))
        result=I.judge_request(data,[c]);payload=result['payload']
        self.assertEqual([d['document_id'] for d in payload['SOURCE_METADATA']['documents']],['d'])
        self.assertEqual(payload['SOURCE_METADATA']['documents'][0]['title'],'Current paper');D.clean(payload)
    def test_native_date_and_title_mapped_without_copying_legacy_metadata(self):
        c=self.receive([self.raw])['accepted_claims'][0]
        self.corpus['c']['source']=dict(document_id='d',date='2011-04-27',version=None,section_path=['Actual current title'])
        data=dict(question='Memory?',selected_chunks=list(self.corpus.values()),span_registry=dict(enumerate(self.spans)))
        meta=I.judge_request(data,[c])['payload']['SOURCE_METADATA']['documents'][0]
        self.assertEqual(meta['title'],'Actual current title');self.assertEqual(meta['publication_year_as_released'],'2011')
        self.assertIsNone(meta['confirmed_guideline_version'])
    def test_overlapping_repeated_quote_not_given_first_offset(self):
        source=D.span(dict(document_id='r',chunk_id='r',quote='aaa',span=[0,3]));r=deepcopy(self.raw);r['source_span_ids']=[source['span_id']]
        for key in r['fields']:r['fields'][key]=dict(value=None,anchors=[])
        r['fields']['outcome']=dict(value='aa',anchors=[dict(span_id=source['span_id'],quote='aa')])
        result=I.receive(json.dumps({'claims':[r]}),[source],{'r':dict(text='aaa',source=dict(document_id='r'))})
        self.assertEqual(result['claim_checks'][0]['errors'][0]['code'],'ambiguous_quote_position')
    def test_future_span_cannot_enter_judge(self):
        c=self.receive([self.raw])['accepted_claims'][0]
        data=dict(question='Memory?',selected_chunks=list(self.corpus.values()),span_registry={})
        with self.assertRaises(ValueError):I.judge_request(data,[c])

class PreselectionTests(unittest.TestCase):
    def unit(self,i,score,doc,origins):return dict(unit_id=str(i),score=score,source=dict(quote='Some adequately long original candidate sentence.',document_id=doc),origins=origins)
    def test_full_pool_a_does_not_equal_preselection_a_lane(self):
        u=self.unit(1,1,'d',[dict(group='G2',component='retriever')]);self.assertEqual(A.membership(u),'A_only');self.assertFalse(A.historical_seen(u))
    def test_overlap_partition_is_exclusive(self):
        a=dict(group='G2',component='extractor');b=dict(pool='B',component='independent_global_bm25')
        self.assertEqual([A.membership(self.unit(1,1,'d',events)) for events in [[a],[b],[a,b]]],['A_only','B_only','AB'])
    def test_fallback_can_exceed_3_per_document(self):
        units=[self.unit(i,100-i,'d',[dict(group='G2',component='retriever')]) for i in range(15)]
        chosen,phases,_=A.replay_selection(dict(candidate_units=units));self.assertEqual(len(chosen),12);self.assertTrue(all(v=='fallback' for v in phases.values()))
    def test_lanes_stop_at_total_multiple_of_three_not_fixed_quota(self):
        units=[self.unit(i,100-i,'d'+str(i),[dict(pool='B',component='independent_global_bm25')]) for i in range(2)]
        units+=[self.unit(i,100-i,'d'+str(i),[dict(group='G2',component='extractor')]) for i in range(2,10)]
        _,phases,_=A.replay_selection(dict(candidate_units=units));self.assertEqual(Counter(phases.values())['A2'],1)
    def test_exact_score_then_stable_id_tie_break_no_random(self):
        units=[self.unit(i,1,'d'+str(i),[dict(pool='B',component='independent_global_bm25')]) for i in [3,2,1]]
        a=A.replay_selection(dict(candidate_units=units))[0];b=A.replay_selection(dict(candidate_units=list(reversed(units))))[0];self.assertEqual(a,b)
    def test_boilerplate_uncertainty_is_not_medical_negative_gold(self):
        u=self.unit(1,1,'d',[]);u['source']['quote']='Uncertainty of market acceptance and commercial success.'
        h=A.hints(u);self.assertTrue(h['negative_uncertain']);self.assertTrue(h['boilerplate_risk'])
    def test_sentence_idf_formula_counts_unique_terms_once(self):
        score=A.sentence_score('memory memory placebo','memory memory placebo unrelated',10,{'memory':2,'placebo':4})
        self.assertAlmostEqual(score,log(1+10/3)+log(1+10/5))
    def test_not_no_removed_from_original_lexical_matching(self):
        self.assertEqual(A.sentence_score('not no','not no',10,{}),0)

class HistoricalRegression(unittest.TestCase):
    def test_real_legacy_outputs_per_claim_and_no_mutation(self):
        fixed=json.loads((D.RUN/'qid3_fixed_input.json').read_text());corpus={r['candidate_id']:r for r in fixed['selected_chunks']}
        rows={r['job']:r for r in D.K.read_rows(D.RUN/'gpu_smoke_01/model_calls.jsonl')}
        accepted=[]
        for name in ['X0_claim','X1_claim',*[f'X2_window_{i}' for i in range(1,5)]]:
            row=rows[name];original=deepcopy(row);spans=json.loads(row['messages'][1]['content'])['source_spans'];r=I.receive(row['raw']['text'],spans,corpus)
            self.assertEqual(row,original)
            if name.startswith('X2'):accepted+=r['accepted_claims']
            if name in {'X0_claim','X1_claim'}:self.assertEqual(r['schema_pass'],0)
            if name=='X2_window_3':self.assertEqual(r['status'],'invalid_json');self.assertIsNone(r['proposed_count'])
        self.assertEqual(len(accepted),1);self.assertFalse(accepted[0]['human_verified'])
        self.assertEqual(accepted[0]['outcome_measurement'],'Selective Reminding Test (SRT)')
    def test_all_72_original_preselections_reproduced(self):
        rows=[r for r in D.K.read_rows(D.SOURCE/'candidate_pools.jsonl') if not r['case_only']]
        self.assertEqual(len(rows),72)
        for r in rows:self.assertEqual(A.replay_selection(r)[0],r['model_unit_ids'],r['question_id'])
    def test_supplement_preserves_sources_scores_and_excludes_old12(self):
        rows=[r for r in D.K.read_rows(D.SOURCE/'candidate_pools.jsonl') if not r['case_only']]
        corpus={c['candidate_id']:c for c in D.K.read_rows(D.SOURCE/'corpus_subset.jsonl')}
        for row in [next(r for r in rows if r['dataset']==ds) for ds in D.K.E.DATASETS]:
            original=deepcopy(row);result=A.supplement(row,corpus);units={u['unit_id']:u for u in row['candidate_units']}
            self.assertEqual(row,original)
            for u in result['candidates']:
                self.assertNotIn(u['unit_id'],row['model_unit_ids']);self.assertEqual(u['supports'],units[u['unit_id']]['supports'])
                self.assertEqual(u['original_score'],units[u['unit_id']]['score']);self.assertEqual(u['origins'],units[u['unit_id']]['origins'])
                self.assertFalse(u['human_verified'])
    def run_fake_x2(self,empty=False,select_empty=False,failure=None):
        fixed=json.loads((D.RUN/'qid3_fixed_input.json').read_text());legacy={r['job']:r for r in D.K.read_rows(D.RUN/'gpu_smoke_01/model_calls.jsonl')}
        class FakeBackend:
            model_weights_loaded=False
            def __init__(self):self.calls=[]
            def generate(self,messages,role,config):
                self.calls.append((role,messages))
                if role.startswith('repair_X2_window_'):
                    if role=='repair_X2_window_1' and failure:raise failure('Synthetic failure only')
                    raw={'text':'{"claims":[]}','finish_reason':'stop'} if empty else legacy[role.replace('repair_','')]['raw']
                    return I.RawOutput(**raw)
                payload=json.loads(messages[1]['content'])
                if role=='repair_X2_select':return I.RawOutput(json.dumps(dict(selected_claim_ids=[] if select_empty else [c['claim']['claim_id'] for c in payload['candidates']])))
                return I.RawOutput(json.dumps(dict(sufficient=False,decision_basis='Synthetic interface test, no medical conclusion.',supporting_claim_ids=[],
                    unresolved_requirement_ids=[r['requirement_id'] for r in payload['REQUIREMENTS']],unresolved_relation_ids=[],gap_items=[dict(category='other',target='unknown',slot='unknown',description='Synthetic only')])) )
        class Tokenizer:
            def encode(self,text,**kwargs):return text.split()
        backend=FakeBackend();result=I.run_x2(fixed,backend,Tokenizer(),None,None,None)
        return result,backend.calls
    def test_injected_backend_pipeline_uses_accepted_claims_and_fresh_sources(self):
        result,calls=self.run_fake_x2();self.assertEqual(len(calls),6);self.assertTrue(result['judge_executed'])
        self.assertEqual(len(result['selected_claims']),1);self.assertEqual(result['judge_request']['payload']['SOURCE_METADATA']['documents'][0]['publication_year_as_released'],'2004')
    def test_all_invalid_or_empty_windows_skip_selector_and_judge(self):
        result,calls=self.run_fake_x2(empty=True);self.assertEqual(len(calls),4)
        self.assertEqual(result['status'],'no_valid_evidence');self.assertFalse(result['selection_executed']);self.assertFalse(result['judge_executed'])
    def test_empty_selected_set_skips_judge(self):
        result,calls=self.run_fake_x2(select_empty=True);self.assertEqual(len(calls),5);self.assertEqual(result['status'],'no_valid_evidence')
        self.assertIsNone(result['judge_request']['payload']);self.assertFalse(result['judge_executed'])
    def test_window_generation_format_error_records_and_continues(self):
        result,calls=self.run_fake_x2(failure=I.OutputFormatError);self.assertEqual(len(calls),4)
        self.assertEqual(len(result['window_results']),4);self.assertEqual(result['window_results'][0]['status'],'generation_format_error')
    def test_critical_identity_error_propagates_without_retry(self):
        with self.assertRaises(I.IdentityError):self.run_fake_x2(failure=I.IdentityError)

if __name__=='__main__':unittest.main()
