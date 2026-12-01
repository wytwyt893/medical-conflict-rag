"""CPU-only checks for frozen sampling, row identity and bounded execution."""
from importlib import import_module
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

M = import_module('experiments.03_benchmark.hotpotqa.bge_index_smoke')


class BgeBuildSmokeTests(unittest.TestCase):
    def test_stratified_windows_deterministic_contiguous_and_disjoint(self):
        ids = M.sample_ordinals(M.TOTAL)
        self.assertEqual(ids, M.sample_ordinals(M.TOTAL))
        self.assertEqual(len(ids), 2048)
        self.assertEqual(len(set(ids)), 2048)
        self.assertEqual(ids, sorted(ids))
        for start in range(0, len(ids), 128):
            self.assertEqual(ids[start:start + 128], list(range(ids[start], ids[start] + 128)))
        self.assertLess(max(ids), M.TOTAL)
        self.assertNotEqual(ids, M.sample_ordinals(M.TOTAL, seed=1))

    def test_tiny_corpus_not_silently_resampled(self):
        with self.assertRaises(ValueError):
            M.sample_ordinals(100)

    def test_real_and_padded_token_denominators(self):
        self.assertEqual(M.token_cost([5, 10, 3], 2), {'actual': 18, 'padded': 23, 'batches': 2})
        self.assertEqual(M.token_cost([5, 10, 3], 1), {'actual': 18, 'padded': 18, 'batches': 3})

    def test_parameter_grid_and_reverse_repeat_are_bounded(self):
        plan = M.arm_plan()
        self.assertEqual(len(plan), 20)
        self.assertEqual(len({a['id'] for a in plan}), 20)
        self.assertEqual([a['batch_size'] for a in plan[:10:2]], [8, 16, 32, 64, 128])
        self.assertEqual([a['batch_size'] for a in plan[10::2]], [128, 64, 32, 16, 8])
        self.assertEqual(sum(2048 if a['profile'] == 'representative' else 128 for a in plan) + 8, 21768)
        self.assertEqual(sum((2048 if a['profile'] == 'representative' else 128) // a['batch_size']
                             for a in plan) + 1, 1055)

    def test_missing_approval_precedes_any_gpu_or_file_access(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            M.write(run / 'manifest.json', {'physical_gpu': 1})
            M.write(run / 'gpu_approval.json', {'approved': False, 'closed': False,
                'manifest_sha256': M.fingerprint(run / 'manifest.json')['sha256']})
            with patch.object(M, 'strict_gpu', side_effect=AssertionError('GPU touched')):
                with self.assertRaises(PermissionError):
                    M.execute(run)
            self.assertFalse((run / 'execution').exists())

    def test_changed_manifest_cannot_inherit_approval(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            M.write(run / 'manifest.json', {'physical_gpu': 1})
            M.write(run / 'gpu_approval.json', {'approved': True, 'closed': False, 'manifest_sha256': 'old'})
            with self.assertRaises(PermissionError):
                M.check(run, require_approval=True)

    def test_frozen_files_cannot_change(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d); source = run / 'fixture.txt'
            source.write_text('old')
            M.write(run / 'manifest.json', {'physical_gpu': 1, 'gpu_uuid': M.GPU_UUID,
                'files': {str(source): M.fingerprint(source)}})
            M.write(run / 'gpu_approval.json', {'approved': True, 'closed': False,
                'manifest_sha256': M.fingerprint(run / 'manifest.json')['sha256']})
            source.write_text('new')
            with self.assertRaisesRegex(ValueError, 'Frozen file changed'):
                M.check(run, require_approval=True)

    def test_existing_outputs_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'record.json'
            M.write(path, {'a': 1})
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                M.write(path, {'a': 2})
            with self.assertRaises(FileExistsError):
                M.prepare(Path(d))
            self.assertEqual(before, path.read_bytes())
            (Path(d) / 'execution').mkdir()
            with patch.object(M, 'check', return_value=({}, [])):
                with self.assertRaises(FileExistsError):
                    M.execute(Path(d))

    def test_busy_or_wrong_gpu_never_falls_back(self):
        good = {'uuid': M.GPU_UUID, 'total': 81920, 'used': 0, 'util': 0, 'pids': []}
        for change in ({'used': 1}, {'util': 1}, {'pids': [123]}, {'uuid': 'other'}):
            with patch('watch_gpu.read_snapshot', return_value={1: {**good, **change}}):
                with self.assertRaises(RuntimeError):
                    M.strict_gpu()
        with patch('watch_gpu.read_snapshot', return_value={1: good}) as probe:
            self.assertEqual(M.strict_gpu(), good)
            probe.assert_called_once_with((1,))

    def test_item_mapping_and_vector_roundtrip_preserve_order(self):
        import numpy as np
        from medical_conflict_rag.retrieval import DenseIndex, EncoderSpec
        sample = [{'_id': key, 'title': key, 'content': f'{key}\noriginal body', 'ordinal': i,
                   'source_offset': 100 + i, 'source_length': 21, 'source_line': i + 1,
                   'body_start': len(key) + 1, 'body_length': 13}
                  for i, key in enumerate(['z', 'a'])]
        items = M.items_for(sample, 'f' * 64)
        self.assertEqual(items[0].candidate.source.document_id, 'z')
        self.assertEqual(items[1].candidate.structure_refs['source_offset'], 101)
        spec = EncoderSpec('cpu_fixture', 'test', 'f' * 64, 2, 8192, 'float32', True)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'index'
            DenseIndex(items, np.eye(2, dtype=np.float32), spec).save(path)
            loaded = DenseIndex.load(path, items, spec)
            self.assertEqual(loaded.candidate_ids, ('z', 'a'))
            with self.assertRaises(Exception):
                DenseIndex.load(path, items[::-1], spec)


if __name__ == '__main__':
    unittest.main()
