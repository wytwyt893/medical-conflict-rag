"""V4定位/关联/组装的机械保证；不把模拟输出当医学效果。"""
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

P=import_module('experiments.02_research.16_claim_v4_decoupled.interfaces')
W=import_module('experiments.02_research.16_claim_v4_decoupled.run')


class DecoupledTests(unittest.TestCase):
    def setUp(self):
        context='Adults with episodic migraine received Zeta-A or placebo for 8 weeks.\n'
        effect='Zeta-A reduced monthly headache days compared with placebo (p = 0.02).'
        self.corpus={'fictional:c':dict(candidate_id='fictional:c',text=context+effect,source=dict(document_id='fictional:d'))}
        self.rows=[]
        for n,(quote,start,end) in enumerate([(context,0,len(context)),(effect,len(context),len(context+effect))],1):
            span=P.D.span(dict(document_id='fictional:d',chunk_id='fictional:c',quote=quote,span=[start,end]))
            self.rows.append(dict(sentence_id=f'F{n}',document_id='fictional:d',chunk_id='fictional:c',original_quote=quote,
                character_start=start,character_end=end,span_id=span['span_id']))
        self.a=P.receive_a(self.raw(dict(results=[dict(result_sentence_id='F2',measurement_type='other',result_kind='observed_outcome')])),self.rows,'fictional:d')
        fields={}
        for name,value in P.V.defaults().items():fields[name]=dict(value=value['value'],sentence_ids=[])
        for key,value,sid in [('population','Adults with episodic migraine','F1'),('intervention','Zeta-A','F1'),
            ('comparator','placebo','F1'),('outcome','monthly headache days','F2'),('follow_up','8 weeks','F1'),
            ('outcome_measurement','monthly headache days','F2'),('direction','lower','F2'),('statistical_status','significant','F2')]:
            fields[key]=dict(value=value,sentence_ids=[sid])
        self.link=dict(result_ref=self.a['accepted'][0]['result_ref'],fields=fields,context_scope='same_study_proposed')

    def raw(self,value):return P.I.RawOutput(json.dumps(value),'stop')
    def assemble(self,links):return P.assemble(self.raw(dict(links=links)),self.rows,'fictional:d',self.a['accepted'],self.corpus)

    def test_full_registry_stable_and_covers26(self):
        data=P.R.fixed_input();a=P.registry(data);b=P.registry(deepcopy(data))
        self.assertEqual(a,b);self.assertEqual(len(a),26);self.assertEqual(len({r['sentence_id'] for r in a}),26)
        self.assertEqual([sum(r['document_id']==d for r in a) for d in W.docs(a)],[13,13])
        corpus={c['candidate_id']:c for c in data['selected_chunks']};P.verify_registry(a,corpus)
        for doc in W.docs(a):
            current=[r for r in a if r['document_id']==doc];chunk=corpus[current[0]['chunk_id']]
            self.assertEqual(''.join(r['original_quote'] for r in current),chunk['text'])

    def test_registry_offset_or_quote_tampering_fails(self):
        rows=deepcopy(self.rows);rows[0]['character_end']-=1
        with self.assertRaises((P.I.IdentityError,ValueError)):P.verify_registry(rows,self.corpus)
        rows=deepcopy(self.rows);rows[0]['original_quote']='invented'
        with self.assertRaises((P.I.IdentityError,ValueError)):P.verify_registry(rows,self.corpus)

    def test_a_is_short_and_disallows_generated_quotes(self):
        item=dict(result_sentence_id='F2',measurement_type='other',result_kind='observed_outcome',quote='invented')
        r=P.receive_a(self.raw(dict(results=[item])),self.rows,'fictional:d')
        self.assertFalse(r['accepted']);self.assertFalse(r['checks'][0]['schema_pass'])

    def test_a_bad_id_does_not_discard_valid_peer(self):
        good=dict(result_sentence_id='F2',measurement_type='other',result_kind='observed_outcome')
        bad=dict(good,result_sentence_id='missing')
        r=P.receive_a(self.raw(dict(results=[bad,good])),self.rows,'fictional:d')
        self.assertEqual(len(r['accepted']),1);self.assertEqual(r['checks'][0]['errors'][0]['code'],'unknown_sentence_id')

    def test_a_does_not_correct_measurement_label(self):
        r=P.receive_a(self.raw(dict(results=[dict(result_sentence_id='F2',measurement_type='patient_reported',result_kind='observed_outcome')])),self.rows,'fictional:d')
        self.assertEqual(r['accepted'][0]['measurement_type'],'patient_reported')
        self.assertEqual(r['accepted'][0]['measurement_status'],'model_proposed_unverified')

    def test_a_duplicate_does_not_inflate_counts_and_one_sentence_can_have_two_outcomes(self):
        first=dict(result_sentence_id='F2',measurement_type='patient_reported',result_kind='observed_outcome')
        second=dict(first,measurement_type='objective_test')
        r=P.receive_a(self.raw(dict(results=[first,first,second])),self.rows,'fictional:d')
        self.assertEqual(len(r['accepted']),2);self.assertEqual(r['checks'][1]['errors'][0]['code'],'duplicate_result')

    def test_b_fields_derive_values_and_enums_from_shared_schema(self):
        schema=P.stage_schema('b')['properties']['links']['items']['properties']['fields']
        self.assertEqual(schema['required'],P.I.schema()['$defs']['fields']['required'])
        self.assertEqual(schema['properties']['direction']['properties']['value'],P.I.schema()['$defs']['direction_field']['properties']['value'])

    def test_cpu_assembly_unions_explicit_sources_and_copies_exact_quotes(self):
        r=self.assemble([self.link]);self.assertEqual(len(r['accepted']),1)
        c=r['accepted'][0];self.assertEqual({s['span_id'] for s in c['source_spans']},{s['span_id'] for s in self.rows})
        self.assertEqual(c['field_provenance']['population'][0]['quote'],self.rows[0]['original_quote'])
        self.assertIn('direction=lower',c['atomic_proposition']);self.assertFalse(c['human_verified'])
        self.assertEqual(c['document_scope']['same_study_status'],'needs_review')

    def test_b_disallows_quotes_offsets_and_redundant_union(self):
        for name,value in [('quote','invented'),('character_start',0),('source_span_ids',[])]:
            bad=deepcopy(self.link);bad[name]=value
            r=self.assemble([bad,self.link]);self.assertEqual(len(r['accepted']),1)
            self.assertFalse(r['checks'][0]['stage_b_schema_pass'])

    def test_unsupported_literal_not_cleared_or_rewritten(self):
        bad=deepcopy(self.link);bad['fields']['population']['value']='Patients with an invented disease'
        r=self.assemble([bad,self.link]);self.assertEqual(len(r['accepted']),1)
        self.assertIn('value_not_in_anchor',[e['code'] for e in r['checks'][0]['errors']])
        self.assertEqual(r['assembled'][0]['fields']['population']['value'],'Patients with an invented disease')

    def test_semantic_enum_is_not_required_to_appear_literally(self):
        self.assertNotIn('lower',self.rows[1]['original_quote'])
        self.assertEqual(len(self.assemble([self.link])['accepted']),1)
        bad=deepcopy(self.link);bad['fields']['direction']['value']='decreased'
        self.assertFalse(self.assemble([bad])['accepted'])

    def test_enum_and_evidence_presence_are_not_medical_correctness(self):
        proposed=deepcopy(self.link);proposed['fields']['direction']['value']='higher'
        r=self.assemble([proposed])
        self.assertEqual(len(r['accepted']),1)
        self.assertEqual(r['accepted'][0]['finding']['direction'],'higher')
        self.assertEqual(r['checks'][0]['semantic_status'],'pending_review')
        self.assertFalse(r['accepted'][0]['human_verified'])

    def test_known_finding_must_cite_selected_result_not_only_method(self):
        bad=deepcopy(self.link);bad['fields']['direction']['sentence_ids']=['F1']
        r=self.assemble([bad]);self.assertFalse(r['accepted'])
        self.assertEqual(r['checks'][0]['errors'][0]['code'],'finding_missing_result_anchor')

    def test_unknown_fields_stay_unknown(self):
        r=self.assemble([self.link]);c=r['accepted'][0]
        self.assertIsNone(c['context']['dosage']);self.assertEqual(c['field_provenance']['dosage'],[])

    def test_missing_or_cross_paper_context_is_not_guessed(self):
        bad=deepcopy(self.link);bad['fields']['population']['sentence_ids']=['missing']
        r=self.assemble([bad]);self.assertEqual(r['checks'][0]['errors'][0]['code'],'unknown_sentence_id')
        # 另一篇原文允许存在registry中，但不能拿来补当前论文条件。
        extra=P.D.span(dict(document_id='other:d',chunk_id='other:c',quote='Adults',span=[0,6]))
        row=dict(sentence_id='X1',document_id='other:d',chunk_id='other:c',original_quote='Adults',character_start=0,character_end=6,span_id=extra['span_id'])
        corpus=dict(self.corpus,**{'other:c':dict(text='Adults',source=dict(document_id='other:d'))})
        bad=deepcopy(self.link);bad['fields']['population']['sentence_ids']=['X1']
        r=P.assemble(self.raw(dict(links=[bad])),self.rows+[row],'fictional:d',self.a['accepted'],corpus)
        self.assertEqual(r['checks'][0]['errors'][0]['code'],'cross_document_context')

    def test_different_study_rejected_and_uncertain_is_not_verified(self):
        bad=deepcopy(self.link);bad['context_scope']='different_study'
        self.assertFalse(self.assemble([bad])['accepted'])
        uncertain=deepcopy(self.link);uncertain['context_scope']='uncertain'
        r=self.assemble([uncertain]);self.assertEqual(len(r['accepted']),1)
        self.assertEqual(r['checks'][0]['context_scope'],'uncertain');self.assertFalse(r['checks'][0]['human_verified'])

    def test_duplicate_claim_and_unknown_result_ref(self):
        r=self.assemble([self.link,self.link]);self.assertEqual(len(r['accepted']),1)
        self.assertEqual(r['checks'][1]['errors'][0]['code'],'duplicate_claim')
        bad=deepcopy(self.link);bad['result_ref']='unknown'
        self.assertEqual(self.assemble([bad])['checks'][0]['errors'][0]['code'],'unknown_result_ref')

    def test_review_gate_is_explicit_and_cannot_add_unseen_result(self):
        rows=[dict(validation=self.a)];ref=self.a['accepted'][0]['result_ref']
        with self.assertRaises(P.I.IdentityError):P.stage_b_jobs('Question',self.rows,rows,{})
        review={ref:dict(allow_stage_b=True,reason='Source contains a reported result; semantics pending',reviewer_type='cpu_test',human_verified=False)}
        self.assertEqual(len(P.stage_b_jobs('Question',self.rows,rows,review)),1)
        review[ref]['allow_stage_b']=False
        self.assertEqual(P.stage_b_jobs('Question',self.rows,rows,review),[])
        review[ref]['human_verified']=True
        with self.assertRaises(ValueError):P.stage_b_jobs('Question',self.rows,rows,review)

    def test_b_input_has_no_quotes_to_generate_or_offsets_and_keeps_a_unverified(self):
        messages=P.stage_b_messages('Question',self.rows,'fictional:d',self.a['accepted'])
        payload=json.loads(messages[1]['content']);P.D.clean(payload)
        self.assertNotIn('source_span_ids',payload)
        self.assertEqual(set(payload['sentences'][0]),{'sentence_id','text'})
        self.assertIn('unverified proposals',messages[0]['content'])

    def test_malformed_json_is_not_repaired(self):
        r=P.receive_a(P.I.RawOutput('{"results":[','stop'),self.rows,'fictional:d')
        self.assertIsNone(r['proposed_count']);self.assertFalse(r['accepted'])
        r=P.assemble(P.I.RawOutput('{"links":[','stop'),self.rows,'fictional:d',self.a['accepted'],self.corpus)
        self.assertIsNone(r['proposed_count']);self.assertFalse(r['accepted'])

    def test_mock_backend_two_complete_a_requests_and_no_automatic_b(self):
        data=P.R.fixed_input();records=P.registry(data);jobs=W.a_jobs(data,records)
        class Fake:
            def __init__(self):self.roles=[]
            def generate(self,messages,*,role,config):
                self.roles.append(role);return P.I.RawOutput('{"results":[]}','stop')
        backend=Fake();saved=[]
        W.generate('a',data,records,iter(jobs),backend,None,saved.append)
        self.assertEqual(backend.roles,['A_1','A_2']);self.assertEqual(len(saved),2)
        for job in jobs:self.assertEqual(len(json.loads(job['messages'][1]['content'])['sentences']),13)

    def test_critical_error_stops_without_retry(self):
        data=P.R.fixed_input();records=P.registry(data)
        class Fake:
            def __init__(self):self.calls=0
            def generate(self,*args,**kwargs):self.calls+=1;raise RuntimeError('device failure')
        backend=Fake()
        with self.assertRaises(RuntimeError):W.generate('a',data,records,W.a_jobs(data,records),backend,None,lambda _:None)
        self.assertEqual(backend.calls,1)

    def test_authorization_cannot_expand_beyond_a2_conditional_b2(self):
        with TemporaryDirectory() as directory:
            p=Path(directory);(p/'run_manifest.json').write_text('{}')
            a=dict(gpu_approved=False,approval_text='test',max_stage_a_calls=2,max_stage_b_calls=2,max_total_calls=4,manifest_sha256=P.S.file_hash(p/'run_manifest.json'))
            P.K.write_json(p/'gpu_approval.json',a)
            with self.assertRaises(PermissionError):W.authorized(p)
            a['gpu_approved']=True;P.K.write_json(p/'gpu_approval.json',a);self.assertTrue(W.authorized(p)['gpu_approved'])
            a['max_total_calls']=5;P.K.write_json(p/'gpu_approval.json',a)
            with self.assertRaises(PermissionError):W.authorized(p)


if __name__=='__main__':unittest.main()
