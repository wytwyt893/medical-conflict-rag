import copy
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

M=importlib.import_module('experiments.02_research.07_treerag_reproduction.tree_a_v2_safe_resume')


def job(i=1,n=2):
    request=dict(output_schema=M.TI.GROUP_SCHEMA,chunks=[dict(position=p) for p in range(1,n+1)])
    return dict(job_id=i,document_id=f'doc:{i}',request=request,request_sha256=M.OLD.digest(request),input_tokens=10)


def result(j,limit=1024):
    raw=json.dumps(dict(groups=[dict(title='test only',end_position=len(j['request']['chunks']))]))
    return dict(job_id=j['job_id'],document_id=j['document_id'],request_sha256=j['request_sha256'],
        input_tokens=j['input_tokens'],raw=raw,accepted=True,stop_reason='eos',output_tokens=1,max_new_tokens=limit,
        groups=M.TI.boundary_groups_to_positions(j['request'],json.loads(raw))['groups'],
        output_token_ids=[248046],eos_token_ids=M.eos_ids())


class SafeResume(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()

    def test_atomic_no_overwrite(self):
        p=self.root/'accepted.json';M.write_new(p,{'x':1});before=p.read_bytes()
        with self.assertRaises(FileExistsError):M.write_new(p,{'x':2})
        self.assertEqual(p.read_bytes(),before)

    def test_151_prefix_next_is_152(self):
        jobs=[job(i) for i in range(1,330)]
        for j in jobs[:151]:M.write_new(self.root/f'{j["job_id"]:04d}.json',result(j))
        self.assertEqual(M.validate_prefix(self.root,jobs),151)
        self.assertEqual(jobs[M.validate_prefix(self.root,jobs)]['job_id'],152)

    def test_hole_rejected(self):
        js=[job(i) for i in range(1,4)]
        for j in [js[0],js[2]]:M.write_new(self.root/f'{j["job_id"]:04d}.json',result(j))
        with self.assertRaisesRegex(ValueError,'continuous'):M.validate_prefix(self.root,js)

    def test_interrupted_tmp_not_success(self):
        (self.root/'.0001.json.crash.tmp').write_text('{broken')
        self.assertEqual(M.validate_prefix(self.root,[job()]),0)

    def test_malformed_success_rejected(self):
        (self.root/'0001.json').write_text('{broken')
        with self.assertRaises(json.JSONDecodeError):M.validate_prefix(self.root,[job()])

    def test_foreign_identity_rejected(self):
        for key in ['document_id','request_sha256','input_tokens','job_id']:
            j=job();r=result(j);r[key]='foreign'
            with self.subTest(key=key),self.assertRaises(ValueError):M.validate_result(j,r,limit=1024)

    def test_output_limit_requires_eos_even_valid_json(self):
        r=result(job());r['output_tokens']=1024;r['stop_reason']='length_or_other'
        with self.assertRaisesRegex(ValueError,'EOS'):M.validate_result(job(),r,limit=1024)

    def test_no_json_completion(self):
        r=result(job());r['raw']=r['raw'][:-1]
        with self.assertRaises(json.JSONDecodeError):M.validate_result(job(),r,limit=1024)

    def test_no_missing_tail_or_reordered_ends(self):
        for ends in [[1],[2,1],[1,1,2],[3]]:
            r=result(job());r['raw']=json.dumps({'groups':[{'title':'x','end_position':p} for p in ends]})
            with self.subTest(ends=ends),self.assertRaises(Exception):M.validate_result(job(),r,limit=1024)

    def test_schema_not_relaxed(self):
        r=result(job());p=json.loads(r['raw']);p['groups'][0]['invented']=1;r['raw']=json.dumps(p)
        with self.assertRaises(Exception):M.validate_result(job(),r,limit=1024)

    def test_terminal_proof_required(self):
        j=job();r=result(j,2048);r['output_token_ids']=[1]
        with self.assertRaisesRegex(ValueError,'EOS proof'):M.validate_result(j,r,limit=2048,terminal_proof=True)

    def test_valid_at_limit_with_true_eos_allowed(self):
        r=result(job(),2048);r['output_token_ids']=[1]*2047+[248046];r['output_tokens']=2048
        M.validate_result(job(),r,limit=2048,terminal_proof=True)

    def test_file_hash_changes_rejected(self):
        p=self.root/'input.json';p.write_text('a');r=M.record(p);p.write_text('b')
        with self.assertRaisesRegex(ValueError,'identity'):M.verify([r])

    def test_publish_preserves_raw_and_refuses_duplicate(self):
        j=job(152);p=self.root/'attempts/a/0152/result.json';M.write_new(p,result(j,2048))
        before=M.record(p);M.publish(self.root,j,p)
        with self.assertRaises(FileExistsError):M.publish(self.root,j,p)
        self.assertEqual(M.record(p),before)

    def test_publish_never_accepts_rejected(self):
        j=job(152);p=self.root/'raw.json';r=result(j,2048);r['accepted']=False;M.write_new(p,r)
        with self.assertRaises(ValueError):M.publish(self.root,j,p)
        self.assertFalse((self.root/'per_document').exists())

    def test_unapproved_execute_never_inspects_gpu_or_loads(self):
        p=self.root/'approval.json';M.write_new(p,dict(approved=False))
        with patch.object(M,'inspect') as inspect,patch.object(M.OLD,'build_model') as build:
            with self.assertRaisesRegex(ValueError,'GPU not approved'):M.execute(self.root,p)
            inspect.assert_not_called();build.assert_not_called()

    def approval_fixture(self,ids):
        for n in ['resume_manifest.json','failure.json','rejected.json']:M.write_new(self.root/n,dict(test=True))
        a=dict(approved=True,closed=False,user_confirmation='SIMULATED TEST ONLY',
            manifest=M.record(self.root/'resume_manifest.json'),reviewed_failure=M.record(self.root/'failure.json'),
            reviewed_rejected=M.record(self.root/'rejected.json'),job_ids=ids,max_calls=len(ids),physical_gpu=1,
            max_new_tokens=2048,hard_limit_seconds=900,per_call_seconds=300)
        p=self.root/'approval.json';M.write_new(p,a);return p

    def test_first_retry_cannot_expand_177(self):
        p=self.approval_fixture([152,153])
        with patch.object(M.OLD,'OUT',self.root),self.assertRaisesRegex(ValueError,'only retry'):
            M.check_approval(self.root,p,151,329)

    def test_cannot_skip_failed_152(self):
        p=self.approval_fixture([153])
        with patch.object(M.OLD,'OUT',self.root),self.assertRaisesRegex(ValueError,'next continuous'):
            M.check_approval(self.root,p,151,329)

    def test_no_reexecute_previous151(self):
        p=self.approval_fixture([151])
        with patch.object(M.OLD,'OUT',self.root),self.assertRaisesRegex(ValueError,'next continuous'):
            M.check_approval(self.root,p,151,329)

    def test_unresolved_attempt_blocks_new_batch(self):
        p=self.approval_fixture([152]);(self.root/'attempts/a').mkdir(parents=True)
        M.write_new(self.root/'attempts/a/started.json',dict(test=True))
        with patch.object(M.OLD,'OUT',self.root),self.assertRaisesRegex(ValueError,'Unresolved'):
            M.check_approval(self.root,p,151,329)

    def test_cpu_recover_saved_output_no_generation(self):
        js=[job(i) for i in range(1,153)];r=result(js[-1],2048)
        M.write_new(self.root/'resume_manifest.json',{'test':True})
        batch=self.root/'attempts/test'
        M.write_new(batch/'approval.json',dict(manifest=M.record(self.root/'resume_manifest.json'),job_ids=[152]))
        M.write_new(batch/'0152/result.json',r)
        with patch.object(M,'inspect',return_value=({},js,151)),patch.object(M,'tokenizer') as tok,patch.object(M,'generate') as gen:
            tok.return_value.decode.return_value=r['raw'];M.recover_cpu(self.root,'test');gen.assert_not_called()
        self.assertTrue((self.root/'per_document/0152.json').exists())
        self.assertTrue((batch/'cpu_recovered.json').exists())

    def test_cpu_recovery_no_raw_must_stop(self):
        js=[job(i) for i in range(1,153)];M.write_new(self.root/'resume_manifest.json',{'test':True})
        batch=self.root/'attempts/test';M.write_new(batch/'approval.json',dict(manifest=M.record(self.root/'resume_manifest.json'),job_ids=[152]))
        with patch.object(M,'inspect',return_value=({},js,151)),patch.object(M,'tokenizer'),patch.object(M,'generate') as gen:
            with self.assertRaisesRegex(ValueError,'No persisted'):M.recover_cpu(self.root,'test')
            gen.assert_not_called()


if __name__=='__main__':unittest.main()
