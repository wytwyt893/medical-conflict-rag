"""CPU fixtures only: index commit, interruption, resume and original ID checks."""
from importlib import import_module
import io
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

M = import_module('experiments.03_benchmark.hotpotqa.build_bge_full')


class ShardedBuildTests(unittest.TestCase):
    def fixture(self, root):
        index = root / 'index';attempt = root / 'attempt';attempt.mkdir()
        M.prepare_attempt_storage(index, attempt, 'plan', False)
        M.atomic(index / 'encoding.json', {'model': 'CPU_test_only'})
        sha = M.fingerprint(index / 'encoding.json')['sha256']
        plan = {'rows': 5, 'shard_rows': 2, 'dimension': 2}
        return index, attempt, plan, sha

    def commit(self, index, number, sha, size=2):
        start = number * 2
        mapping = [{'ordinal': i, 'chunk_id': f'd{i}'} for i in range(start, start + size)]
        matrix = np.tile(np.array([[1, 0]], dtype=np.float32), (size, 1))
        return M.commit_shard(index, number, start, mapping, matrix, 'plan', sha)

    def test_committed_prefix_resumes_after_success_without_rewriting(self):
        with tempfile.TemporaryDirectory() as d:
            index, _, plan, sha = self.fixture(Path(d))
            self.commit(index, 0, sha)
            before = M.fingerprint(index / 'shards/00000/vectors.npy')
            completed = M.committed_prefix(index, plan, 'plan')
            self.assertEqual(completed[-1]['stop'], 2)
            self.commit(index, 1, sha);self.commit(index, 2, sha, size=1)
            self.assertEqual(M.committed_prefix(index, plan, 'plan')[-1]['stop'], 5)
            self.assertEqual(before, M.fingerprint(index / 'shards/00000/vectors.npy'))
            with self.assertRaises(FileExistsError):
                self.commit(index, 0, sha)

    def test_interrupted_shard_not_accepted_and_preserved_on_review(self):
        with tempfile.TemporaryDirectory() as d:
            index, attempt, plan, sha = self.fixture(Path(d))
            self.commit(index, 0, sha)
            partial = index / 'partial/00001';partial.mkdir()
            (partial / 'vectors.npy').write_bytes(b'incomplete')
            self.assertEqual(M.committed_prefix(index, plan, 'plan')[-1]['stop'], 2)
            with self.assertRaises(RuntimeError):
                M.prepare_attempt_storage(index, attempt, 'plan', False)
            M.prepare_attempt_storage(index, attempt, 'plan', True)
            self.assertEqual((attempt / 'preserved_partial/00001/vectors.npy').read_bytes(), b'incomplete')
            self.commit(index, 1, sha)
            self.assertEqual(M.committed_prefix(index, plan, 'plan')[-1]['stop'], 4)

    def test_interruption_between_data_and_commit_leaves_partial(self):
        with tempfile.TemporaryDirectory() as d:
            index, attempt, plan, sha = self.fixture(Path(d))
            original = M.atomic
            def interrupt(path, value):
                if path.name == 'commit.json':raise OSError('simulated I/O failure')
                return original(path, value)
            with patch.object(M, 'atomic', side_effect=interrupt):
                with self.assertRaises(OSError):self.commit(index, 0, sha)
            self.assertEqual(M.committed_prefix(index, plan, 'plan'), [])
            self.assertTrue((index / 'partial/00000/vectors.npy').exists())
            with self.assertRaises(FileExistsError):self.commit(index, 0, sha)

    def test_corrupt_committed_vector_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            index, _, plan, sha = self.fixture(Path(d))
            self.commit(index, 0, sha)
            path=index / 'shards/00000/vectors.npy'
            with path.open('ab') as f:f.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'hash'):M.committed_prefix(index, plan, 'plan')

    def test_skipped_shard_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            index, _, plan, sha = self.fixture(Path(d))
            self.commit(index, 1, sha)
            with self.assertRaisesRegex(ValueError, 'shard'):M.committed_prefix(index, plan, 'plan')

    def test_wrong_plan_or_encoding_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            index, _, plan, sha = self.fixture(Path(d))
            self.commit(index, 0, sha)
            with self.assertRaises(ValueError):M.committed_prefix(index, plan, 'other')
            M.atomic(index / 'encoding.json', {'model': 'changed'})
            with self.assertRaisesRegex(ValueError, 'encoder'):M.committed_prefix(index, plan, 'plan')

    def test_duplicate_or_unordered_ids_rejected_before_commit(self):
        with tempfile.TemporaryDirectory() as d:
            index, _, _, sha = self.fixture(Path(d))
            for rows in ([{'ordinal': 0,'chunk_id': 'x'},{'ordinal':1,'chunk_id':'x'}],
                         [{'ordinal': 1,'chunk_id':'x'},{'ordinal':0,'chunk_id':'y'}]):
                with self.assertRaises(ValueError):
                    M.commit_shard(index,0,0,rows,np.eye(2,dtype=np.float32),'plan',sha)

    def test_nan_or_non_normalized_vectors_rejected(self):
        for v in (np.array([[float('nan'),0]],dtype=np.float32),np.array([[2,0]],dtype=np.float32)):
            with self.assertRaises(ValueError):M.validate_matrix(v,1,2)

    def test_source_offset_id_and_exact_original_content_checked(self):
        db=sqlite3.connect(':memory:');db.row_factory=sqlite3.Row
        db.execute('CREATE TABLE chunks (ordinal,chunk_id,source_offset,source_length,body_start,body_length,content_sha256,source_line)')
        original={'_id':'id','title':'Title','text':'Body'}
        raw=(json.dumps(original)+'\n').encode();content='Title\nBody'
        db.execute('INSERT INTO chunks VALUES(?,?,?,?,?,?,?,?)',(0,'id',0,len(raw),6,4,M.hashlib.sha256(content.encode()).hexdigest(),1))
        texts, mapping=M.source_block(SimpleNamespace(db=db),io.BytesIO(raw),0,1)
        self.assertEqual(texts,[content]);self.assertEqual(mapping[0]['chunk_id'],'id')
        bad=raw.replace(b'Body',b'Lies')
        with self.assertRaisesRegex(ValueError,'mapping'):M.source_block(SimpleNamespace(db=db),io.BytesIO(bad),0,1)
        with self.assertRaises(ValueError):M.source_block(SimpleNamespace(db=db),io.BytesIO(raw),0,2)
        db.close()

    def test_prepare_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileExistsError):M.prepare(Path(d),Path(d)/'index')

    def test_cpu_fake_worker_resumes_and_encodes_only_remaining_tail(self):
        from contextlib import ExitStack, redirect_stdout
        from dataclasses import asdict
        import os
        from medical_conflict_rag.retrieval import EncoderSpec, BgeM3Encoder
        with tempfile.TemporaryDirectory() as d, ExitStack() as stack:
            root=Path(d);index,attempt,plan,_=self.fixture(root)
            spec=EncoderSpec('cpu_fixture','test','f'*64,2,8192,'float32',True)
            M.atomic(index/'encoding.json',asdict(spec))
            sha=M.fingerprint(index/'encoding.json')['sha256']
            plan.update(index_path=str(index),per_batch_timeout_seconds=10,shards=3)
            M.atomic(root/'status.json',{'state':'cpu_test'})
            M.atomic(attempt/'authorization.json',{'approved':True,'plan_sha256':'plan','parent_pid':os.getppid()})
            db=sqlite3.connect(':memory:');db.row_factory=sqlite3.Row
            db.execute('CREATE TABLE chunks (ordinal,chunk_id,source_offset,source_length,body_start,body_length,content_sha256,source_line)')
            with (root/'corpus.jsonl').open('wb') as f:
                for i in range(5):
                    original={'_id':f'd{i}','title':f'T{i}','text':f'Body {i}'}
                    raw=(json.dumps(original)+'\n').encode();content=f'T{i}\nBody {i}'
                    db.execute('INSERT INTO chunks VALUES(?,?,?,?,?,?,?,?)',(i,f'd{i}',f.tell(),len(raw),3,6,M.hashlib.sha256(content.encode()).hexdigest(),i+1))
                    f.write(raw)
            with (root/'corpus.jsonl').open('rb') as source:
                _,mapping=M.source_block(SimpleNamespace(db=db),source,0,2)
            M.commit_shard(index,0,0,mapping,np.eye(2,dtype=np.float32),'plan',sha)
            before=M.fingerprint(index/'shards/00000/vectors.npy')
            encoded=[]
            def encode(texts):
                encoded.extend(texts)
                return np.tile(np.array([[1,0]],dtype=np.float32),(len(texts),1))
            cuda=SimpleNamespace(synchronize=lambda:None,reset_peak_memory_stats=lambda:None,
                max_memory_allocated=lambda:0,max_memory_reserved=lambda:0,
                device_count=lambda:1,get_device_properties=lambda _:SimpleNamespace(uuid=M.shared.GPU_UUID))
            fake=SimpleNamespace(spec=spec,_torch=SimpleNamespace(cuda=cuda),
                _model=SimpleNamespace(config=SimpleNamespace(_attn_implementation='CPU_TEST_ONLY')),
                _tokenizer=lambda texts,**kwargs:{'input_ids':[[1,2,3] for _ in texts]},encode=encode)
            for patcher in [patch.object(M,'check_plan',return_value=(plan,'plan')),
                patch.object(M.shared,'DATA',root),patch.object(M.shared,'strict_gpu',return_value={}),
                patch.object(M.shared,'DiskCatalog',return_value=SimpleNamespace(db=db,close=lambda:None)),
                patch.object(M,'BATCH',2),patch.object(M,'SHARD_ROWS',2),
                patch.object(BgeM3Encoder,'from_local',return_value=fake),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'1'}),
                patch.dict(M.sys.modules,{'torch':fake._torch})]:
                stack.enter_context(patcher)
            with redirect_stdout(io.StringIO()):M.worker(root,attempt)
            self.assertEqual(encoded,['T2\nBody 2','T3\nBody 3','T4\nBody 4'])
            self.assertEqual(M.read(attempt/'worker_complete.json')['forward_calls'],2)
            self.assertEqual(M.read(root/'status.json')['committed_rows'],5)
            self.assertEqual(before,M.fingerprint(index/'shards/00000/vectors.npy'))
            self.assertEqual(M.committed_prefix(index,plan,'plan',SimpleNamespace(db=db))[-1]['stop'],5)
            db.close()

    def test_visible_cuda_identity_requires_exact_physical_gpu1(self):
        for value in [M.shared.GPU_UUID, M.shared.GPU_UUID.removeprefix('GPU-')]:
            M.verify_visible_device(SimpleNamespace(cuda=SimpleNamespace(device_count=lambda:1,
                get_device_properties=lambda _:SimpleNamespace(uuid=value))))
        with self.assertRaises(RuntimeError):
            M.verify_visible_device(SimpleNamespace(cuda=SimpleNamespace(device_count=lambda:1,
                get_device_properties=lambda _:SimpleNamespace(uuid='GPU-other'))))
        with self.assertRaises(RuntimeError):
            M.verify_visible_device(SimpleNamespace(cuda=SimpleNamespace(device_count=lambda:2)))


if __name__ == '__main__':unittest.main()
