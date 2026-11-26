"""Small CPU import jobs: no sockets or real collections."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/03_benchmark/common'))
import run_s2g_full_import as worker
from benchmarks import test_s2g_partner_service as fixtures


class FullImportJobTests(unittest.TestCase):
    def setup_case(self, tmp):
        session, transport = fixtures.PartnerServiceTests().setup_session(tmp)
        run = Path(tmp) / 'job'; run.mkdir()
        config = {'total_timeout_seconds': 10, 'per_shard_timeout_seconds': 5,
                  'poll_interval_seconds': 1, 'query_ids': [f'q{i}' for i in range(5)], 'topk': 2}
        return session, transport, run, config

    def test_imports_every_shard_before_five_query_checks_and_stops_without_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, transport, run, config = self.setup_case(tmp)
            result = worker.import_and_check(session, config, run)
            self.assertEqual(result['chunk_count'], 3)
            self.assertEqual(result['shards_completed'], 2)
            self.assertEqual(len(result['queries']), 5)
            self.assertTrue(result['cpu_fixture'])
            self.assertFalse(result['gpu_used'])
            self.assertFalse(result['automatic_gpu_qa'])
            # Task status for the second shard completes before the first real query.
            self.assertEqual(transport.calls[4][1], '/v1/medical-retrieval/import-chunks/task-1')
            self.assertEqual(transport.calls[5][1], '/retrieve')
            rows = list(worker.svc.read_jsonl(run / 'setr_inputs.jsonl'))
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(row['model_invoked'] is False for row in rows))

    def test_partial_or_failed_import_never_runs_query_or_next_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, transport, run, config = self.setup_case(tmp)
            transport.skips = 1
            with self.assertRaises(worker.svc.IdentityError): worker.import_and_check(session, config, run)
            self.assertEqual(len(transport.calls), 3)
            self.assertFalse((run / 'completion.json').exists())
            self.assertFalse((run / 'retrieval_check').exists())

    def test_deadline_stops_before_starting_another_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            session, transport, run, config = self.setup_case(tmp)
            config['total_timeout_seconds'] = 0
            with self.assertRaises(TimeoutError): worker.import_and_check(session, config, run)
            self.assertFalse(transport.calls)


if __name__ == '__main__': unittest.main()
