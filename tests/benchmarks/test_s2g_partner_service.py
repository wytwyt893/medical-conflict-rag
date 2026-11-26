"""No sockets: task receipts, interrupted uploads and exact retrieval mapping."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/03_benchmark/common'))
import s2g_partner_service as service
from benchmarks import test_s2g_partner as fixture_data


class FixtureTransport:
    cpu_fixture = True

    def __init__(self, bundle, collection):
        self.bundle, self.collection = bundle, collection
        self.calls, self.pending, self.fail_upload, self.skips = [], False, False, 0

    def request(self, method, path, **kwargs):
        self.calls.append((method, path, kwargs))
        if path == '/retrieve':
            if kwargs.get('expected_status') == 404:
                return {'detail': 'collection not found'}
            query = kwargs['payload']['queries'][0]
            catalog = service.DiskCatalog(self.bundle)
            try:
                return {'queries': [query], 'debug': [{'mode': 'dense', 'reranked': False,
                    'candidates': [{'chunk_id': 'p1'}, {'chunk_id': 'p3'}]}], 'result': [[
                    {'document': {'id': key, 'contents': catalog[key]['content']}, 'score': score}
                    for key, score in [('p3', .8), ('p1', .7)]]]}
            finally:
                catalog.close()
        if method == 'POST':
            if self.fail_upload:
                raise TimeoutError('Upload acknowledgement lost')
            index = int(kwargs['file'].stem.split('-')[-1])
            return {'task_id': f'task-{index}'}
        index = int(path.split('-')[-1])
        manifest = json.loads((self.bundle / 'manifest.json').read_text())
        count = manifest['shards'][index]['rows']
        return {'task_id': f'task-{index}', 'collection': self.collection,
                'status': 'running' if self.pending else 'succeeded',
                'total': count, 'inserted': count - self.skips, 'skipped': self.skips}


class PartnerServiceTests(unittest.TestCase):
    def setup_session(self, tmp):
        source, bundle = fixture_data.S2gPartnerTests().export(tmp)
        collection = 'smk_s2g_hotpotqa_full_cpu_test'
        transport = FixtureTransport(bundle, collection)
        session = service.Session(bundle, collection, 'http://fixture.invalid', 'model-v1',
            Path(tmp) / 'session', fixture_transport=transport)
        return session, transport

    def test_serial_shards_and_verified_completion_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, transport = self.setup_session(tmp)
            session.import_next()
            session.import_next()
            session.require_complete()
            self.assertEqual(list(session.completed()), [0, 1])
            self.assertEqual([(m, p) for m, p, _ in transport.calls], [
                ('POST', '/retrieve'), ('POST', '/v1/medical-retrieval/import-chunks'),
                ('GET', '/v1/medical-retrieval/import-chunks/task-0'),
                ('POST', '/v1/medical-retrieval/import-chunks'),
                ('GET', '/v1/medical-retrieval/import-chunks/task-1')])
            with self.assertRaises(ValueError): session.require_complete(live=True)

    def test_pending_resume_only_polls_existing_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, transport = self.setup_session(tmp)
            transport.pending = True
            with patch.object(service.time, 'monotonic', side_effect=[0, 2]):
                with self.assertRaises(TimeoutError): session.import_next(wait_seconds=1)
            transport.pending = False
            session.import_next()
            self.assertEqual(sum(m == 'POST' and 'import-chunks' in p for m, p, _ in transport.calls), 1)

    def test_missing_upload_acknowledgement_never_reposts(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, transport = self.setup_session(tmp)
            transport.fail_upload = True
            with self.assertRaises(TimeoutError): session.import_next()
            with self.assertRaisesRegex(RuntimeError, 'outcome is unknown'): session.import_next()
            self.assertEqual(len(transport.calls), 2)

    def test_unexpected_skips_reject_next_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, transport = self.setup_session(tmp)
            transport.skips = 1
            with self.assertRaises(service.IdentityError): session.import_next()
            self.assertFalse(session.completed())
            self.assertEqual(len(transport.calls), 3)

    def test_changed_file_and_forged_receipt_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, transport = self.setup_session(tmp)
            file = session.bundle / session.manifest['shards'][0]['path']
            file.write_text('changed')
            with self.assertRaises(service.IdentityError): session.import_next()
            self.assertFalse(transport.calls)
            service.append(session.events, {'event': 'shard_succeeded', 'shard_index': 0,
                'task_id': 'task-0', 'shard': session.manifest['shards'][0],
                'response': {'task_id': 'task-0', 'collection': session.bound['collection'],
                    'status': 'succeeded', 'total': 2, 'inserted': 2, 'skipped': 0}})
            with self.assertRaises(service.IdentityError): session.completed()

    def test_mapping_uses_id_order_and_runtime_gap_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, transport = self.setup_session(tmp)
            session.import_next(); session.import_next()
            retriever = service.S2gRetriever(session, Path(tmp) / 'retrieve', query_ids=['q0'], max_requests=2)
            try:
                retriever.begin_question('q0', 'Question 0?')
                hits = retriever.retrieve('Question 0?', 1)
                self.assertEqual([h.candidate.candidate_id for h in hits], ['p3', 'p1'])
                gap = 'Question 0?\nTarget: bridge; slot: identity; description: complete description'
                retriever.retrieve(gap, 2)
                self.assertEqual(transport.calls[-1][2]['payload']['queries'], [gap])
                with self.assertRaises(service.IdentityError): retriever.begin_question('q0', 'changed')
            finally:
                retriever.close()

    def test_live_approval_and_full_external_gates_checked_before_transport(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, _ = self.setup_session(tmp)
            approval = service.approval_template(session.bound, session.manifest)
            with patch.object(service, 'legacy_client', side_effect=AssertionError('must not construct transport')):
                with self.assertRaises(ValueError):
                    service.Session(session.bundle, session.bound['collection'], 'http://fixture.invalid',
                        'model-v1', Path(tmp) / 'live', execute=True, approval=approval)
            approval.update(approved=True, approved_by='test', decision_reference='unit test only',
                            operations=['import', 'status'], max_api_requests=10, data_transfer_approved=True)
            with self.assertRaisesRegex(ValueError, 'external confirmations'):
                service.authorize(approval, session.bound, session.manifest, 'import')

    def test_cpu_fixture_and_live_execution_cannot_be_confused(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, transport = self.setup_session(tmp)
            with self.assertRaises(ValueError):
                service.Session(session.bundle, session.bound['collection'], 'http://fixture.invalid',
                    'model-v1', Path(tmp) / 'bad', fixture_transport=transport, execute=True)
            with self.assertRaises(ValueError):
                service.Session(session.bundle, session.bound['collection'], 'http://fixture.invalid',
                    'model-v1', Path(tmp) / 'bad', fixture_transport=object())

    def deferred_approval(self, session):
        approval = service.approval_template(session.bound, session.manifest)
        approval.update(approved=True, approved_by='user', decision_reference='CPU test of explicit deferral',
            operations=['import', 'status', 'retrieve'], max_api_requests=10, data_transfer_approved=True,
            external_confirmation_policy='user_deferred_for_this_batch',
            user_deferred_external_confirmation=True, deferral_user_instruction='User explicitly says proceed without external replies',
            deferred_external_checks=sorted(['capacity_confirmed', 'english_index_settings_confirmed',
                'embedding_revision_and_truncation_confirmed', 'request_limits_confirmed',
                'retention_deletion_confirmed', 'title_only_policy_confirmed', 'embedding_service_revision']))
        return approval

    def test_explicit_user_deferral_keeps_unknown_facts_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, _ = self.setup_session(tmp)
            approval = self.deferred_approval(session)
            for operation in ['import', 'status', 'retrieve']:
                service.authorize(approval, session.bound, session.manifest, operation)
            self.assertFalse(approval['capacity_confirmed'])
            self.assertIsNone(approval['embedding_service_revision'])

    def test_deferral_still_requires_bound_user_decision_and_transfer_permission(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, _ = self.setup_session(tmp)
            for changes in [{'approved_by': 'agent'}, {'user_deferred_external_confirmation': False},
                    {'deferral_user_instruction': ''}, {'deferred_external_checks': []},
                    {'data_transfer_approved': False}, {'binding': {}}, {'approved': False}]:
                approval = self.deferred_approval(session); approval.update(changes)
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    service.authorize(approval, session.bound, session.manifest, 'import')

    def test_live_package_tamper_stops_before_transport(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, _ = self.setup_session(tmp)
            approval = service.approval_template(session.bound, session.manifest)
            approval.update(approved=True, approved_by='CPU test', decision_reference='test only',
                operations=['status'], max_api_requests=1, embedding_service_revision='fixture-v1')
            for key in ['capacity_confirmed', 'english_index_settings_confirmed',
                        'embedding_revision_and_truncation_confirmed', 'request_limits_confirmed',
                        'retention_deletion_confirmed', 'title_only_policy_confirmed']:
                approval[key] = True
            (session.bundle / 'queries.jsonl').write_text('changed')
            with patch.object(service, 'legacy_client', side_effect=AssertionError('no network')):
                with self.assertRaises(ValueError):
                    service.Session(session.bundle, session.bound['collection'], 'http://fixture.invalid',
                        'model-v1', Path(tmp) / 'live', execute=True, approval=approval)

    def test_failed_request_consumes_budget_and_wrong_task_cannot_be_polled(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, transport = self.setup_session(tmp)
            session.approval['max_api_requests'] = 2
            transport.fail_upload = True
            with self.assertRaises(TimeoutError): session.import_next()
            with self.assertRaisesRegex(RuntimeError, 'budget exhausted'):
                session.request('status', 'GET', '/any')
            with self.assertRaises(service.IdentityError): session.poll(0, 'unrelated-task')


if __name__ == '__main__': unittest.main()
