"""V4.1测试只用虚构原文；不把模拟通过当医学收益。"""
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

L=import_module('experiments.02_research.17_claim_v41_ledger_gate.ledger')
T=import_module('experiments.02_research.17_claim_v41_ledger_gate.run')

class LedgerGateTests(unittest.TestCase):
    def setUp(self):
        quotes=['Adults with episodic migraine received Zeta-A 5 mg or placebo for 8 weeks. ',
            'Zeta-A reduced monthly headache days compared with placebo (p = 0.02).']
        self.doc='fictional:d';self.corpus={'fictional:c':dict(candidate_id='fictional:c',text=''.join(quotes),source=dict(document_id=self.doc))}
        self.records=[];start=0
        for n,q in enumerate(quotes,1):
            span=L.D.span(dict(document_id=self.doc,chunk_id='fictional:c',quote=q,span=[start,start+len(q)]))
            self.records.append(dict(sentence_id=f'F{n}',document_id=self.doc,chunk_id='fictional:c',original_quote=q,character_start=start,character_end=start+len(q),span_id=span['span_id']));start+=len(q)
        a=L.P.receive_a(self.raw(dict(results=[dict(result_sentence_id='F2',measurement_type='other',result_kind='observed_outcome')])),self.records,self.doc)
        self.a=[dict(document_id=self.doc,validation=a)];self.base=L.gate1(self.a,self.records);self.rid=self.base[0]['result_id']
        self.item=dict(result_id=self.rid,status='linked',links=[],unknown_fields=[],not_applicable_fields=[],unresolved_fields=[],reason='')
        for f,text,sid in [('population','Adults with episodic migraine','F1'),('intervention','Zeta-A','F1'),('comparator','placebo','F1'),
            ('dosage','5 mg','F1'),('follow_up','8 weeks','F1'),('outcome','monthly headache days','F2'),('outcome_measurement','monthly headache days','F2')]:
            self.item['links'].append(dict(field=f,text=text,sentence_ids=[sid]))
        for f,v in [('direction','lower'),('statistical_status','significant')]:self.item['links'].append(dict(field=f,value=v,sentence_ids=['F2']))
        self.item['not_applicable_fields']=[dict(field=f,reason='Fictional trial supplies no such classification; provisional') for f in ('disease_stage','guideline_version')]

    def raw(self,value):return L.I.RawOutput(json.dumps(value),'stop')
    def receive(self,items=None,base=None):return L.receive(self.raw(dict(results=[self.item] if items is None else items)),base or self.base,self.records,self.doc,self.corpus)
    def link(self,name,item=None):return next(f for f in (item or self.item)['links'] if f['field']==name)
    def field(self,result,name):return next(f for f in result['field_diagnostics'] if f['field']==name)

    def test_gate1_keeps_frozen_four_and_validates_registry(self):
        a=T.read(T.V4/'stage_a_results.jsonl');r=T.read(T.V4/'sentence_registry.jsonl');base=L.gate1(a,r)
        self.assertEqual(len(base),4);self.assertEqual(len({b['result_id'] for b in base}),4)
        self.assertEqual({s for b in base for s in b['result_sentence_ids']},{'S9','S10','S19','S22'})
        self.assertTrue(all(b['gate_1_status']=='passed' and not b['human_verified'] for b in base))

    def test_gate1_duplicate_identity_is_critical(self):
        bad=deepcopy(self.a);bad[0]['validation']['accepted']*=2
        with self.assertRaises(L.I.IdentityError):L.gate1(bad,self.records)

    def test_gate1_source_tamper_rejected_not_guessed(self):
        bad=deepcopy(self.a);bad[0]['validation']['accepted'][0]['source']['original_quote']='invented'
        result=L.gate1(bad,self.records);self.assertEqual(result[0]['gate_1_status'],'rejected')

    def test_complete_fictional_claim_shared_validator_accepts(self):
        r=self.receive();claim=r['assembly_validation'][0]['accepted'][0]
        self.assertFalse(claim['human_verified']);self.assertEqual(r['ledger'][0]['assembly_status'],'needs_review')
        self.assertEqual(len(claim['source_spans']),2)
        self.assertEqual(claim['context']['dosage'],'5 mg')

    def test_missing_result_does_not_disappear(self):
        r=self.receive([]);self.assertEqual(len(r['ledger']),1)
        self.assertEqual(r['ledger'][0]['stage_b_status'],'missing_linking_output')

    def test_missing_output_field_is_not_unknown(self):
        self.item['links']=[f for f in self.item['links'] if f['field']!='dosage']
        r=self.receive();f=self.field(r,'dosage')
        self.assertEqual(f['gap_type'],'missing_output_field');self.assertFalse(f['serialize_unknown'])
        self.assertFalse(r['assembly_validation'][0]['accepted'])

    def test_explicit_unknown_is_distinct_and_existing_dose_blocks(self):
        self.item['links']=[f for f in self.item['links'] if f['field']!='dosage']
        self.item['unknown_fields']=[dict(field='dosage',reason='Did not identify dose')]
        f=self.field(self.receive(),'dosage');self.assertEqual(f['gap_type'],'missing_evidence_link')
        self.assertEqual(f['known_evidence_hint_ids'],['F1']);self.assertTrue(f['blocking'])

    def test_not_applicable_cannot_hide_known_dose(self):
        self.item['links']=[f for f in self.item['links'] if f['field']!='dosage']
        self.item['not_applicable_fields'].append(dict(field='dosage',reason='Not applicable'))
        f=self.field(self.receive(),'dosage');self.assertTrue(f['blocking']);self.assertFalse(f['serialize_unknown'])

    def test_explicit_unknown_optional_preserves_uncertainty(self):
        self.item['not_applicable_fields']=[f for f in self.item['not_applicable_fields'] if f['field']!='guideline_version']
        self.item['unknown_fields']=[dict(field='guideline_version',reason='Could not identify a guideline version')]
        r=self.receive();f=self.field(r,'guideline_version')
        self.assertTrue(f['serialize_unknown']);self.assertFalse(f['absence_confirmed'])
        self.assertIsNone(r['assembly_validation'][0]['accepted'][0]['context']['guideline_version'])
        self.assertEqual(r['ledger'][0]['assembly_status'],'needs_review')

    def test_unresolved_with_source_is_semantic_uncertainty(self):
        self.item['links']=[f for f in self.item['links'] if f['field']!='population']
        self.item['unresolved_fields']=[dict(field='population',sentence_ids=['F1'],reason='Subgroup applicability unclear')]
        f=self.field(self.receive(),'population');self.assertEqual(f['gap_type'],'semantic_uncertainty')

    def test_unresolved_without_source_is_missing_evidence(self):
        self.item['links']=[f for f in self.item['links'] if f['field']!='population']
        self.item['unresolved_fields']=[dict(field='population',sentence_ids=[],reason='No reliable source identified')]
        self.assertEqual(self.field(self.receive(),'population')['gap_type'],'missing_evidence_link')

    def test_normalized_value_never_substitutes_literal(self):
        f=self.link('population');f['normalized_value']='migraine cohort'
        r=self.receive();self.assertEqual(self.field(r,'population')['normalized_value'],'migraine cohort')
        self.assertEqual(r['assembly_validation'][0]['accepted'][0]['context']['population'],'Adults with episodic migraine')

    def test_paraphrase_rejected_without_repair(self):
        self.link('population')['text']='patients with migraine'
        f=self.field(self.receive(),'population');self.assertIn('literal_not_in_cited_sentence',f['errors'])
        self.assertEqual(f['literal_value'],'patients with migraine')

    def test_exact_short_phrase_positions(self):
        f=self.field(self.receive(),'dosage');p=f['literal_occurrences'][0]
        self.assertEqual(self.corpus['fictional:c']['text'][p['character_start']:p['character_end']],'5 mg')

    def test_whole_sentence_not_population(self):
        self.link('population')['text']=self.records[0]['original_quote'].strip()
        self.assertIn('whole_sentence_field_value',self.field(self.receive(),'population')['errors'])

    def test_bad_sentence_id_rejected(self):
        self.link('population')['sentence_ids']=['invented']
        self.assertIn('unknown_sentence_id',self.field(self.receive(),'population')['errors'])

    def test_cross_paper_not_repaired(self):
        row=deepcopy(self.records[0]);row['sentence_id']='OTHER';row['document_id']='another:paper';self.records.append(row)
        self.link('population')['sentence_ids']=['OTHER']
        self.assertIn('cross_document_reference',self.field(self.receive(),'population')['errors'])

    def test_result_enum_requires_actual_result_anchor(self):
        self.link('direction')['sentence_ids']=['F1']
        self.assertIn('missing_actual_result_anchor',self.field(self.receive(),'direction')['errors'])

    def test_direction_enum_not_literal_or_medically_verified(self):
        self.link('direction')['value']='higher'
        r=self.receive();self.assertTrue(r['assembly_validation'][0]['accepted'])
        self.assertIsNone(self.field(r,'direction')['medical_correct'])
        self.link('direction')['value']='decreased'
        self.assertIn('invalid_semantic_value',self.field(self.receive(),'direction')['errors'])

    def test_duplicate_field_not_silently_selected(self):
        self.item['unknown_fields'].append(dict(field='population',reason='Unknown'))
        self.assertIn('duplicate_field_accounting',self.field(self.receive(),'population')['errors'])

    def test_duplicate_result_not_selected(self):
        r=self.receive([self.item,self.item]);self.assertEqual(r['ledger'][0]['gap_type'],'duplicate_result_id')

    def test_unknown_result_orphan_retained(self):
        bad=deepcopy(self.item);bad['result_id']='not-provided'
        r=self.receive([bad]);self.assertEqual(len(r['orphan_results']),1);self.assertEqual(len(r['ledger']),1)

    def test_one_bad_result_does_not_discard_good_peer(self):
        base=deepcopy(self.base);other=deepcopy(base[0]);other['result_id']='fictional:second';base.append(other)
        bad=deepcopy(self.item);bad['result_id']=other['result_id'];bad['links']=[f for f in bad['links'] if f['field']!='population']
        r=self.receive([self.item,bad],base);self.assertEqual([len(a['accepted']) for a in r['assembly_validation']],[1,0])

    def test_invalid_json_preserves_all_result_statuses(self):
        r=L.receive(L.I.RawOutput('{"results":[','stop'),self.base,self.records,self.doc,self.corpus)
        self.assertEqual(len(r['ledger']),1);self.assertFalse(r['assembly_validation'][0]['accepted'])

    def test_no_arbitrary_extra_output_keys(self):
        self.item['quote']='invented'
        self.assertEqual(self.receive()['ledger'][0]['gap_type'],'invalid_output_field')

    def test_empty_links_are_missing_evidence_not_missing_field(self):
        self.link('population')['sentence_ids']=[]
        f=self.field(self.receive(),'population');self.assertEqual(f['gap_type'],'missing_evidence_link')
        self.assertIn('empty_evidence_link',f['errors'])

    def test_missing_literal_key_is_output_omission(self):
        del self.link('population')['text']
        f=self.field(self.receive(),'population');self.assertEqual(f['gap_type'],'missing_output_field')

    def test_missing_semantic_key_is_output_omission(self):
        del self.link('direction')['value']
        f=self.field(self.receive(),'direction');self.assertEqual(f['gap_type'],'missing_output_field')

    def test_explicit_insufficiency_is_not_hidden_by_missing_fields(self):
        self.item['status']='insufficient_local_evidence';self.item['reason']='Cannot assign result to one outcome'
        self.assertEqual(self.receive()['ledger'][0]['first_failure'],'insufficient_local_evidence')

    def test_repeated_phrase_records_all_offsets_without_picking_one(self):
        self.link('intervention')['sentence_ids']=['F1','F2']
        r=self.receive();f=self.field(r,'intervention')
        self.assertEqual(len(f['literal_occurrences']),2);self.assertEqual(f['localization_status'],'all_matching_offsets_recorded')
        self.assertTrue(r['assembly_validation'][0]['accepted'])

    def test_legacy_has_four_results_three_missing_keys_and_eight_literal_failures(self):
        data=T.get(T.V4/'fixed_input.json');records=T.read(T.V4/'sentence_registry.jsonl');a=T.read(T.V4/'stage_a_results.jsonl')
        old=T.legacy(data,records,L.gate1(a,records))
        self.assertEqual(len(old['ledger']),4);self.assertEqual(len(old['fields']),22)
        self.assertEqual(sum(f['gap_type']=='missing_output_field' for f in old['fields']),3)
        self.assertEqual(sum(f['gap_type']=='missing_evidence_link' for f in old['fields']),8)
        by_sid={r['result_sentence_ids'][0]:r for r in old['ledger']}
        self.assertEqual(by_sid['S9']['first_failure'],'missing_output_field')
        self.assertEqual(by_sid['S10']['first_failure'],'missing_linking_output')
        self.assertEqual(by_sid['S19']['first_failure'],'prior_source_review_excluded')
        self.assertEqual(by_sid['S22']['first_failure'],'missing_output_field')

    def test_local_probe_one_only_and_never_applies_repair(self):
        f=dict(field='intervention',literal_value='Zeta-A');r=self.base[0]
        out=L.local_recheck(r,f,self.records);self.assertEqual(len(out['matches']),2)
        self.assertEqual(out['applied_changes'],0);self.assertEqual(out['model_calls'],0)
        with self.assertRaises(PermissionError):L.local_recheck(r,f,self.records)

    def test_prompt_has_all_four_frozen_results_no_diagnostic_targets(self):
        records=T.read(T.V4/'sentence_registry.jsonl');a=T.read(T.V4/'stage_a_results.jsonl');base=L.gate1(a,records)
        jobs=T.jobs(T.get(T.V4/'fixed_input.json'),records,base);ids=[]
        for j in jobs:
            payload=json.loads(j['messages'][1]['content']);L.D.clean(payload)
            self.assertEqual(set(payload),{'question','document_id','results','sentences'})
            self.assertEqual(len(payload['sentences']),13);ids += [r['result_id'] for r in payload['results']]
            self.assertNotIn('S25',j['messages'][0]['content'])
            self.assertNotIn('gold',payload)
        self.assertEqual(set(ids),{r['result_id'] for r in base});self.assertEqual(len(ids),4)

    def test_fake_backend_only_two_b_calls(self):
        class Fake:
            def __init__(self):self.roles=[]
            def generate(self,messages,*,role,config):self.roles.append(role);return L.I.RawOutput('{"results":[]}','stop')
        jobs=[dict(job=f'B{i}',document_id=self.doc,messages=[]) for i in range(2)];fake=Fake();saved=[]
        T.generate(jobs,self.base,self.records,self.corpus,fake,None,saved.append)
        self.assertEqual(fake.roles,['B0','B1']);self.assertEqual(len(saved),2)

    def test_critical_backend_error_has_no_retry(self):
        class Fake:
            calls=0
            def generate(self,*args,**kw):self.calls+=1;raise RuntimeError('device failure')
        f=Fake();j=dict(job='B',document_id=self.doc,messages=[])
        with self.assertRaises(RuntimeError):T.generate([j,j],self.base,self.records,self.corpus,f,None,lambda _:None)
        self.assertEqual(f.calls,1)

    def test_authorization_is_fresh_and_cannot_expand(self):
        with TemporaryDirectory() as d:
            run=Path(d);(run/'run_manifest.json').write_text('{}')
            a=dict(gpu_approved=False,approval_text='test',max_calls=2,manifest_sha256=L.S.file_hash(run/'run_manifest.json'))
            L.K.write_json(run/'gpu_approval.json',a)
            with self.assertRaises(PermissionError):T.authorized(run)
            a['gpu_approved']=True;L.K.write_json(run/'gpu_approval.json',a);self.assertTrue(T.authorized(run))
            a['max_calls']=3;L.K.write_json(run/'gpu_approval.json',a)
            with self.assertRaises(PermissionError):T.authorized(run)

if __name__=='__main__':unittest.main()
