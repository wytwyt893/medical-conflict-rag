"""只用内存假响应：不请求内网/公网、不加载模型、不读取真实凭据。"""
from dataclasses import asdict, replace
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch
from urllib.error import HTTPError, URLError

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.contracts import Candidate, IdentityError, SourceRef
from medical_conflict_rag.data import CorpusItem
from medical_conflict_rag.remote_embedding import (
    EmbeddingBackend, RemoteEmbeddingAdapter, RemoteEmbeddingConfig, RemoteEmbeddingError,
    select_embedding_backend,
)
from medical_conflict_rag.retrieval import DenseIndex, EncoderSpec


def response(body, dimension=2):
    return {'model': body['model'], 'data': [
        {'index': i, 'embedding': [3.0, 4.0] + [0.] * (dimension - 2)}
        for i in range(len(body['input']))], 'usage': {'prompt_tokens': 5, 'total_tokens': 5}}


class RemoteEmbeddingTests(unittest.TestCase):
    def config(self, **kwargs):
        return RemoteEmbeddingConfig(endpoint='http://embedding.invalid/v1/embeddings',
                                     dimension=2, **kwargs)

    def fixture(self, config=None, transport=None):
        return RemoteEmbeddingAdapter.for_cpu_check(config or self.config(), transport or response)

    def test_disabled_by_default_cannot_construct_transport_or_read_credentials(self):
        adapter = RemoteEmbeddingAdapter(self.config(api_key_env='CPU_FIXTURE_SECRET'))
        with patch('medical_conflict_rag.remote_embedding.build_opener') as opener, \
                patch('medical_conflict_rag.remote_embedding.os.environ.get') as env:
            with self.assertRaises(RemoteEmbeddingError): adapter.encode(['CPU fixture'])
            with self.assertRaises(RemoteEmbeddingError): adapter._post({}, 100)
            opener.assert_not_called(); env.assert_not_called()

    def test_openai_payload_1024_dimensions_and_usage_with_no_real_network(self):
        transport = Mock(side_effect=lambda body: response(body, 1024))
        adapter = self.fixture(RemoteEmbeddingConfig(), transport)
        with patch('medical_conflict_rag.remote_embedding.build_opener') as opener:
            result = adapter.encode(['CPU fixture'])
            opener.assert_not_called()
        self.assertEqual(result.shape, (1, 1024))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(result, axis=1), [1.])
        transport.assert_called_once_with({'model':'qwen3-embedding-0.6B', 'input':['CPU fixture'],
                                          'encoding_format':'float'})
        self.assertEqual(adapter.last_usage, [{'prompt_tokens':5, 'total_tokens':5}])
        self.assertTrue(adapter.spec.simulation)
        self.assertIsNone(adapter.spec.service_revision)
        self.assertNotIn('embedding.invalid', json.dumps(asdict(adapter.spec)))

    def test_reordered_response_preserves_input_mapping_and_batches(self):
        def reordered(body):
            value = response(body)
            value['data'][0]['embedding'] = [0., 2.]
            value['data'].reverse()
            return value
        transport = Mock(side_effect=reordered)
        adapter = self.fixture(self.config(batch_size=2), transport)
        result = adapter.encode(['one', 'two', 'three'])
        np.testing.assert_allclose(result, [[0.,1.],[.6,.8],[0.,1.]])
        self.assertEqual([c.args[0]['input'] for c in transport.call_args_list], [['one','two'],['three']])

    def test_query_and_document_prefixes_are_distinct_and_share_one_identity(self):
        transport = Mock(side_effect=response)
        adapter = self.fixture(self.config(query_prefix='query: ', document_prefix='doc: '), transport)
        backend = select_embedding_backend('remote_openai', remote=adapter)
        backend.document_encoder.encode(['same'])
        backend.query_encoder.encode(['same'])
        self.assertEqual([c.args[0]['input'] for c in transport.call_args_list], [['doc: same'], ['query: same']])
        self.assertEqual(backend.query_encoder.spec, backend.document_encoder.spec)
        with self.assertRaises(AttributeError): adapter.config = self.config()

    def test_bad_response_identity_count_index_dimension_and_values_stop(self):
        body = {'model':'qwen3-embedding-0.6B', 'input':['one','two']}
        correct = response(body)
        bad = [None, {**correct, 'model':'another-model'}, {**correct,'data':correct['data'][:1]}]
        for data in [
            [{'index':0,'embedding':[1.,0.]}, {'index':0,'embedding':[0.,1.]}],
            [{'index':0,'embedding':[1.,0.]}, {'index':True,'embedding':[0.,1.]}],
            [{'index':0,'embedding':[1.,0.]}, {'index':2,'embedding':[0.,1.]}],
            [{'index':0,'embedding':[1.,0.]}, {'index':1,'embedding':[0.]}],
            [{'index':0,'embedding':[1.,0.]}, {'index':1,'embedding':[True,False]}],
            [{'index':0,'embedding':[1.,0.]}, {'index':1,'embedding':[0.,0.]}],
            [{'index':0,'embedding':[1.,0.]}, {'index':1,'embedding':[float('nan'),1.]}],
            [{'index':0,'embedding':[1.,0.]}, {'index':1,'embedding':[float('inf'),1.]}],
        ]: bad.append({**correct, 'data':data})
        for result in bad:
            with self.subTest(result=result):
                transport = Mock(return_value=result)
                with self.assertRaises(IdentityError):
                    self.fixture(self.config(batch_size=2), transport).encode(['one','two'])
                transport.assert_called_once()

    def test_invalid_inputs_never_reach_transport(self):
        transport = Mock()
        for values in ['bare string', [], [''], [' '], [1]]:
            with self.assertRaises(ValueError): self.fixture(transport=transport).encode(values)
        transport.assert_not_called()

    def test_backend_failure_is_not_retried_or_replaced(self):
        transport = Mock(side_effect=RemoteEmbeddingError('CPU fixture failure'))
        with self.assertRaises(RemoteEmbeddingError): self.fixture(transport=transport).encode(['one'])
        transport.assert_called_once()

    def test_bad_url_and_parameters_are_rejected_without_network(self):
        for endpoint in ['http://name:secret@embedding.invalid/v1/embeddings',
                         'http://embedding.invalid/v1/embeddings?api_key=secret',
                         'http://embedding.invalid/v1/embeddings#secret', 'file:///tmp/embeddings']:
            with self.assertRaises(ValueError): RemoteEmbeddingConfig(endpoint=endpoint)
        for kwargs in [dict(dimension=True), dict(dimension=0), dict(batch_size=0),
                       dict(timeout_seconds=float('nan')), dict(timeout_seconds=True),
                       dict(network_access_confirmed=True), dict(api_key_env='literal token here'),
                       dict(service_revision='')]:
            with self.assertRaises(ValueError): RemoteEmbeddingConfig(**kwargs)

    def test_index_namespace_changes_with_identity_or_recipe(self):
        config = self.config()
        original = RemoteEmbeddingAdapter(config)
        for cfg in [replace(config, model='different'), replace(config, dimension=3),
                    replace(config, endpoint='http://other.invalid/v1/embeddings'),
                    replace(config, service_revision='provider-confirmed-v1'),
                    replace(config, query_prefix='changed'), replace(config, document_prefix='changed')]:
            self.assertNotEqual(original.index_namespace, RemoteEmbeddingAdapter(cfg).index_namespace)
        self.assertNotEqual(original.index_namespace, self.fixture(config).index_namespace)

    def test_index_roundtrip_and_reject_bge_same_dimension_or_remote_recipe_change(self):
        items = [CorpusItem(Candidate('chunk', 'CPU document.', SourceRef('source', 'v1')), 'CPU document.')]
        adapter = self.fixture()
        backend = select_embedding_backend('remote_openai', remote=adapter)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/adapter.index_namespace
            index = backend.build_index(items)
            manifest = index.save(path)
            self.assertEqual(manifest['mode'], 'fake_vectors_cpu_check')
            loaded = backend.load_index(path, items)
            self.assertEqual(backend.retriever(loaded).retrieve('CPU query', 1)[0].candidate.candidate_id, 'chunk')
            bge = EncoderSpec('bge_m3', 'cpu_fixture', '1'*64, 2, 8192, 'float32', True)
            for spec in [bge, RemoteEmbeddingAdapter(self.config()).spec,
                         self.fixture(self.config(query_prefix='changed')).spec]:
                with self.assertRaises(IdentityError): DenseIndex.load(path, items, spec)
            with self.assertRaises(IdentityError): index.search('CPU query', RemoteEmbeddingAdapter(self.config()))

    def test_explicit_local_selection_keeps_original_objects_and_requires_registered_qwen(self):
        for asset in ['bge_m3','qwen3_embedding_4b']:
            encoder = Mock(spec=['spec', 'encode'])
            encoder.spec = EncoderSpec(asset, 'CPU', '1'*64, 2, 8192, 'float32', True)
            backend = EmbeddingBackend(encoder, encoder)
            self.assertIs(select_embedding_backend(asset, local_backends={asset:backend}), backend)
            encoder.encode.assert_not_called()
        with self.assertRaises(ValueError): select_embedding_backend('qwen3_embedding_4b')
        with self.assertRaises(ValueError): select_embedding_backend('unknown')
        with self.assertRaises(ValueError): select_embedding_backend('remote_openai')

    def test_http_errors_are_sanitized_and_not_retried_or_sent_to_proxy(self):
        secret = 'CPU_SECRET_SHOULD_NOT_APPEAR'
        errors = [HTTPError('http://fixture.invalid', 401, secret, {}, io.BytesIO(secret.encode())),
                  URLError(secret), TimeoutError(secret)]
        config = self.config(network_access_confirmed=True, api_key_env='CPU_FIXTURE_SECRET')
        for error in errors:
            opener = Mock(); opener.open.side_effect = error
            with patch('medical_conflict_rag.remote_embedding.build_opener', return_value=opener) as build, \
                    patch.dict('os.environ', {'CPU_FIXTURE_SECRET':secret}):
                with self.assertRaises(RemoteEmbeddingError) as caught:
                    RemoteEmbeddingAdapter(config).encode(['CPU input not to echo'])
            self.assertNotIn(secret, str(caught.exception))
            self.assertNotIn('CPU input', str(caught.exception))
            self.assertEqual(opener.open.call_count, 1)
            proxy, redirect = build.call_args.args
            self.assertEqual(proxy.proxies, {})
            with self.assertRaises(RemoteEmbeddingError):
                redirect.redirect_request(None, None, 302, '', {}, 'http://other.invalid')

    def test_transport_enforces_json_size_and_no_credential_in_model_metadata(self):
        config = self.config(network_access_confirmed=True)
        for raw in [b'not json', b'x' * 132609]:
            fake = Mock(); fake.status=200; fake.read.return_value=raw
            opener = MagicMock(); opener.open.return_value.__enter__.return_value=fake
            with patch('medical_conflict_rag.remote_embedding.build_opener', return_value=opener):
                with self.assertRaises(RemoteEmbeddingError): RemoteEmbeddingAdapter(config).encode(['CPU'])
        self.assertNotIn(config.endpoint, repr(config))
        self.assertNotIn('api_key', json.dumps(asdict(RemoteEmbeddingAdapter(config).spec)))
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__': unittest.main()
