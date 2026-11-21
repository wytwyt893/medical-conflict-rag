"""回归真实的CPU草稿/最终输出冲突；仅重用保存输出，不加载模型。"""
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

F=import_module('experiments.02_research.17_claim_v41_ledger_gate.finalize_cpu');T=F.T

class FinalizationTests(unittest.TestCase):
    def fixture(self,target):
        source=T.ROOT/T.cfg()['run']
        for name in ('legacy_v4_replay.json','frozen_result_ledger.jsonl','model_calls.jsonl'):(target/name).write_bytes((source/name).read_bytes())
        (target/'result_ledger.jsonl').write_text('CPU draft must remain unchanged\n')
        return T.read(source/'stage_b_results.jsonl')

    def test_original_collision_reproduced_and_child_recovery_preserves_draft(self):
        with TemporaryDirectory() as directory:
            run=Path(directory);rows=self.fixture(run);before=(run/'result_ledger.jsonl').read_bytes()
            with self.assertRaises(FileExistsError):T.publish(run,rows)
            final=F.publish_separately(run,rows)
            self.assertEqual((run/'result_ledger.jsonl').read_bytes(),before)
            self.assertEqual(len(T.read(final/'result_ledger.jsonl')),4)
            self.assertEqual(T.get(final/'acceptance.json')['calls'],2)
            self.assertEqual(T.get(final/'acceptance.json')['program_claims_accepted_unique'],0)

    def test_recovery_never_overwrites_existing_final(self):
        with TemporaryDirectory() as directory:
            run=Path(directory);rows=self.fixture(run);final=F.publish_separately(run,rows)
            before=(final/'acceptance.json').read_bytes()
            with self.assertRaises(FileExistsError):F.publish_separately(run,rows)
            self.assertEqual((final/'acceptance.json').read_bytes(),before)

    def test_actual_runtime_archive_and_unchanged_parsing(self):
        result=F.verify_execution(T.ROOT/T.cfg()['run'])
        self.assertTrue(result['runtime_archive_verified']);self.assertEqual(result['history_files'],247)

if __name__=='__main__':unittest.main()
