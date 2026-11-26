"""CPU checks of public QA isolation, upstream data transforms and corpus identity."""
import importlib.util
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('s2g_public_data',ROOT/'experiments/03_benchmark/common/prepare_s2g_data.py')
data=importlib.util.module_from_spec(spec);spec.loader.exec_module(data)


class S2gDataTests(unittest.TestCase):
    def hotpot(self):
        return {'id':'q1','question':'Who wrote Book A?','answer':'Person B','type':'bridge',
                'context':{'title':['Book A','Person B'],'sentences':[['Book A was written by Person B.'],['Person B was born in City C.']]},
                'supporting_facts':{'title':['Book A'],'sent_id':[0]}}

    def test_runtime_query_allowlist_excludes_answers_and_supporting_titles(self):
        query,gold=data.split_queries(self.hotpot(),'hotpotqa','validation')
        self.assertEqual(set(query),{'question_id','question','dataset','split'})
        self.assertEqual(gold['answers'],['Person B'])
        self.assertEqual(gold['use'],'offline_scoring_only')
        self.assertNotIn('supporting_facts',query)
        self.assertNotIn('context',query)

    def test_trivia_all_aliases_remain_offline(self):
        item={'question_id':'q2','question':'Where is X?','answer':{'normalized_value':'new york',
            'value':'New York','aliases':['NYC','New York'],'normalized_aliases':['nyc']}}
        q,g=data.split_queries(item,'triviaqa','validation')
        self.assertEqual(g['answers'],['new york','New York','NYC','nyc'])
        self.assertNotIn('answers',q)

    def test_unlabelled_test_is_not_given_an_invented_answer(self):
        q,g=data.split_queries({'_id':'t1','question':'Unknown test Q?'},'2wikimultihopqa','test')
        self.assertEqual(g['answers'],[]);self.assertFalse(g['label_available'])

    def test_missing_question_identity_is_rejected(self):
        with self.assertRaises(ValueError):data.split_queries({'question':'Q'},'hotpotqa','validation')

    def test_official_hotpot_csv_transform_keeps_supporting_fact_positions(self):
        helper=data.upstream_functions('data/prepare_hotpotqa.py',['build_row'])['build_row']
        row=helper(self.hotpot())
        self.assertEqual(row[:3],['q1','Who wrote Book A?','Person B'])
        self.assertEqual(json.loads(row[4]),[['Book A',0]])
        self.assertEqual(json.loads(row[5]),['Book A was written by Person B.'])

    def test_2wiki_corpus_uses_all_contexts_and_not_gold(self):
        helpers=data.upstream_functions('bm25_search/bm25_init_2wikiqa.py',['iter_context_documents','make_doc_id'])
        row={'context':[['Title',['One.','Two.']]],'answer':'Gold A','supporting_facts':[['Other',99]]}
        first=list(helpers['iter_context_documents'](row))
        row.update(answer='Different Gold',supporting_facts=[])
        self.assertEqual(first,list(helpers['iter_context_documents'](row)))
        self.assertEqual(first,[('Title','One. Two.')])
        self.assertNotEqual(helpers['make_doc_id']('Title','One.'),helpers['make_doc_id']('Title','Other.'))

    def test_trivia_chunking_reuses_upstream_rules_without_generator(self):
        h=data.trivia_helpers()
        original='First sentence. Second sentence. Third sentence.'
        chunks=h['split_text_into_chunks'](original,max_chars=20,overlap_sentences=0)
        self.assertEqual(chunks,['First sentence.','Second sentence.','Third sentence.'])
        self.assertEqual(h['_normalize_whitespace'](' X\n  Y '),'X Y')

    def test_local_source_cache_cannot_silently_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'raw';path.write_bytes(b'Changed')
            with self.assertRaises(ValueError):
                data.fetch_file({'url':'https://unused.invalid/','bytes':7,'sha256':'0'*64},path)

    def test_published_catalog_has_no_runtime_or_upload_authorization(self):
        catalog=json.loads(data.CATALOG.read_text())
        self.assertFalse(catalog['partner_upload_authorized']);self.assertFalse(catalog['gpu_execution_authorized'])
        self.assertEqual([x['dataset'] for x in catalog['datasets']],['hotpotqa','2wikimultihopqa','triviaqa'])
        for ds in catalog['datasets']:
            for f in ds['files']:
                self.assertTrue(f['url'].startswith('https://'))
                if ds['dataset']!='2wikimultihopqa':self.assertEqual(len(f['sha256']),64)

    def test_explicit_range_resume_preserves_prefix_and_checks_final_hash(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as tmp:
            target=Path(tmp)/'file';target.with_name('file.partial').write_bytes(b'ab')
            response=io.BytesIO(b'cde');response.status=206;response.headers={'Content-Range':'bytes 2-4/5'}
            entry={'url':'https://example.invalid/pinned','bytes':5,'sha256':hashlib.sha256(b'abcde').hexdigest()}
            with patch.object(data.urllib.request,'build_opener') as factory:
                opener=factory.return_value.open;opener.return_value=response
                data.fetch_file(entry,target,resume=True)
                self.assertEqual(opener.call_args.args[0].headers['Range'],'bytes=2-4')
            self.assertEqual(target.read_bytes(),b'abcde')

    def test_ignored_range_is_rejected_without_appending(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as tmp:
            target=Path(tmp)/'file';part=target.with_name('file.partial');part.write_bytes(b'ab')
            response=io.BytesIO(b'abcde');response.status=200;response.headers={}
            with patch.object(data.urllib.request,'build_opener') as factory:
                factory.return_value.open.return_value=response
                with self.assertRaisesRegex(ValueError,'status/range'):
                    data.fetch_file({'url':'https://example.invalid/pinned','bytes':5,'sha256':'0'*64},target,resume=True)
            self.assertEqual(part.read_bytes(),b'ab');self.assertFalse(target.exists())

    def test_short_body_stops_without_retry_or_promoting_partial(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as tmp:
            target=Path(tmp)/'file';part=target.with_name('file.partial');part.write_bytes(b'ab')
            response=io.BytesIO(b'c');response.status=206;response.headers={'Content-Range':'bytes 2-4/5'}
            with patch.object(data.urllib.request,'build_opener') as factory:
                opener=factory.return_value.open;opener.return_value=response
                with self.assertRaisesRegex(ValueError,'Incomplete HTTP body'):
                    data.fetch_file({'url':'https://example.invalid/pinned','bytes':5,'sha256':'0'*64},target,resume=True)
                self.assertEqual(opener.call_count,1)
            self.assertEqual(part.read_bytes(),b'abc');self.assertFalse(target.exists())

    def test_only_verified_public_cdn_hosts_bypass_environment_proxy(self):
        handler=data.PublicCdnProxyHandler({})
        with patch.object(data.urllib.request.ProxyHandler,'proxy_open',return_value='proxy') as parent:
            for host in ['us.aws.cdn.hf.co','cas-bridge.xethub.hf.co']:
                self.assertIsNone(handler.proxy_open(data.urllib.request.Request('https://'+host+'/public'),'unused','https'))
            parent.assert_not_called()
            self.assertEqual(handler.proxy_open(data.urllib.request.Request('https://huggingface.co/public'),'unused','https'),'proxy')

    def test_bounded_connection_retry_cannot_retry_received_body(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as tmp:
            target=Path(tmp)/'file'
            response=io.BytesIO(b'abcde');response.status=206;response.headers={'Content-Range':'bytes 0-4/5'}
            entry={'url':'https://example.invalid/pinned','bytes':5,'sha256':hashlib.sha256(b'abcde').hexdigest()}
            with patch.object(data.urllib.request,'build_opener') as factory,patch.object(data.time,'sleep'):
                factory.return_value.open.side_effect=[data.urllib.error.URLError('fixture network'),response]
                data.fetch_file(entry,target,resume=True,connect_attempts=3)
                self.assertEqual(factory.return_value.open.call_count,2)
            self.assertEqual(target.read_bytes(),b'abcde')


if __name__=='__main__':unittest.main()
