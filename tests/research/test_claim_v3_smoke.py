"""完整输入、Schema示例、来源隔离与严格两次调用；不加载模型。"""
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

V=import_module('experiments.02_research.15_claim_v3_smoke.run')


class ClaimV3Tests(unittest.TestCase):
    def setUp(self):
        self.data=V.R.fixed_input()

    def test_complete_26_original_spans_and_exact_chunk_text(self):
        documents=V.full_documents(self.data)
        self.assertEqual([d['actual_sentences'] for d in documents],[13,13])
        corpus={c['candidate_id']:c for c in self.data['selected_chunks']}
        for doc in documents:
            self.assertEqual(''.join(s['quote'] for s in doc['source_spans']),corpus[doc['chunk_id']]['text'])
            for source in doc['source_spans']:
                self.assertEqual(source,self.data['span_registry'][str(next(r['local_id'] for r in self.data['sentence_map'] if r['candidate_id']==source['chunk_id'] and r['start']==source['span'][0]))])

    def test_missing_sentence_is_not_silently_filled(self):
        self.data['sentence_map'].pop(8)
        with self.assertRaises(V.I.IdentityError):V.full_documents(self.data)

    def test_truncated_selected_chunk_is_critical(self):
        self.data['selected_chunks'][0]['text']+='new content'
        with self.assertRaises(V.I.IdentityError):V.full_documents(self.data)

    def test_reordered_sentences_are_critical(self):
        self.data['sentence_map'][0],self.data['sentence_map'][1]=self.data['sentence_map'][1],self.data['sentence_map'][0]
        with self.assertRaises(V.I.IdentityError):V.full_documents(self.data)

    def test_fictional_example_passes_shared_schema_source_and_fields(self):
        example,checked=V.fictional_example()
        self.assertFalse(V.I.schema_errors(example['output']))
        self.assertEqual((checked['schema_pass'],checked['source_pass'],checked['fields_pass']),(1,1,1))
        self.assertEqual(len(checked['accepted_claims']),1)
        self.assertFalse(checked['accepted_claims'][0]['human_verified'])

    def test_example_is_unrelated_and_its_ids_cannot_enter_current_claim(self):
        example,_=V.fictional_example()
        self.assertNotIn('donepezil',json.dumps(example).lower())
        self.assertNotIn('memory',json.dumps(example).lower())
        real={s['span_id'] for s in self.data['span_registry'].values()}
        fake={s['span_id'] for s in example['source_spans']}
        self.assertFalse(fake & real)
        spans=V.full_documents(self.data)[0]['source_spans']
        corpus={c['candidate_id']:c for c in self.data['selected_chunks']}
        result=V.I.receive(json.dumps(example['output']),spans,corpus)
        self.assertEqual(len(result['accepted_claims']),0)
        self.assertIn('unknown_span_id',[e['code'] for c in result['claim_checks'] for e in c['errors']])

    def test_field_guide_and_unknown_template_come_from_schema(self):
        spec=V.I.schema();guide=V.format_guide();fields=V.defaults()
        self.assertEqual([r['field'] for r in guide['fields']],spec['$defs']['fields']['required'])
        for row in guide['fields']:
            self.assertEqual(fields[row['field']]['value'],row['unknown'])
            self.assertEqual(fields[row['field']]['anchors'],[])
        direction=next(r for r in guide['fields'] if r['field']=='direction')
        self.assertEqual(direction['allowed_enum'],spec['$defs']['direction_field']['properties']['value']['enum'])
        self.assertEqual(guide['max_claims'],3)
        self.assertFalse(guide['schema_decoding_enabled'])

    def test_schema_is_shared_and_unchanged_in_actual_prompt(self):
        system=V.prompt()
        raw=system.split('\nSHARED_OUTPUT_SCHEMA\n')[1].split('\nSCHEMA_DERIVED_FIELD_GUIDE\n')[0]
        self.assertEqual(json.loads(raw),V.I.schema())
        self.assertIn('source_span_ids',system)
        self.assertNotIn('sentence 9',system)
        self.assertNotIn('sentence 22',system)
        self.assertNotIn('p = 0.006',system)

    def test_current_payload_has_only_question_and_one_document(self):
        for job in V.prepare_jobs(self.data):
            payload=json.loads(job['messages'][1]['content'])
            self.assertEqual(set(payload),{'ORIGINAL QUESTION','document_id','chunk_id','source_spans'})
            V.D.clean(payload)
            self.assertEqual({s['document_id'] for s in payload['source_spans']},{payload['document_id']})
            self.assertEqual(len(payload['source_spans']),13)

    def test_bad_claim_does_not_reject_legal_peer(self):
        example,_=V.fictional_example();raw=deepcopy(example['output']['claims'][0])
        bad=deepcopy(raw);bad['fields']['population']['value']='Unsupported population'
        spans=example['source_spans'];cid=spans[0]['chunk_id'];doc=spans[0]['document_id']
        corpus={cid:dict(candidate_id=cid,text=''.join(s['quote'] for s in spans),source=dict(document_id=doc))}
        result=V.I.receive(json.dumps({'claims':[bad,raw]}),spans,corpus)
        self.assertEqual(len(result['accepted_claims']),1)
        self.assertFalse(result['claim_checks'][0]['accepted']);self.assertTrue(result['claim_checks'][1]['accepted'])

    def fake(self,error=None):
        class Backend:
            def __init__(self):self.roles=[]
            def generate(self,messages,*,role,config):
                self.roles.append(role)
                if error and len(self.roles)==1:raise error('controlled failure')
                return V.I.RawOutput('{"claims":[]}','stop')
        return Backend()

    def test_exactly_two_calls_materializes_real_jsonl_reader(self):
        jobs=V.prepare_jobs(self.data)
        with TemporaryDirectory() as directory:
            path=Path(directory)/'inputs.jsonl';V.K.write_rows(path,jobs)
            backend=self.fake();saved=[]
            V.generate_two(self.data,V.K.read_rows(path),backend,None,saved.append)
            self.assertEqual(backend.roles,['V3_document_1','V3_document_2']);self.assertEqual(len(saved),2)

    def test_partial_or_wrong_order_rejected_before_generation(self):
        jobs=V.prepare_jobs(self.data)
        for wrong in [jobs[:1],jobs[::-1],jobs+[jobs[0]]]:
            backend=self.fake()
            with self.assertRaises(V.I.IdentityError):V.generate_two(self.data,wrong,backend,None,lambda _:None)
            self.assertFalse(backend.roles)

    def test_ordinary_format_failure_continues_once(self):
        backend=self.fake(V.I.OutputFormatError);saved=[]
        V.generate_two(self.data,V.prepare_jobs(self.data),backend,None,saved.append)
        self.assertEqual(len(backend.roles),2);self.assertEqual(saved[0]['validation']['status'],'generation_format_error')

    def test_critical_failure_stops_without_retry(self):
        backend=self.fake(RuntimeError);saved=[]
        with self.assertRaises(RuntimeError):V.generate_two(self.data,V.prepare_jobs(self.data),backend,None,saved.append)
        self.assertEqual(len(backend.roles),1);self.assertFalse(saved)

    def test_no_gpu_without_scope_matched_user_receipt(self):
        with TemporaryDirectory() as directory:
            p=Path(directory);(p/'run_manifest.json').write_text('{}')
            proof=dict(gpu_approved=False,max_calls=2,manifest_sha256=V.S.file_hash(p/'run_manifest.json'),approval_text='test')
            V.K.write_json(p/'gpu_approval.json',proof)
            with self.assertRaises(PermissionError):V.authorized(p)
            proof['gpu_approved']=True;proof['max_calls']=4;V.K.write_json(p/'gpu_approval.json',proof)
            with self.assertRaises(PermissionError):V.authorized(p)
            proof['max_calls']=2;V.K.write_json(p/'gpu_approval.json',proof)
            self.assertTrue(V.authorized(p)['gpu_approved'])
            (p/'run_manifest.json').write_text('{"changed":true}')
            with self.assertRaises(PermissionError):V.authorized(p)


if __name__=='__main__':unittest.main()
