"""CPU-only read-only audit of historical A V2; creates a NEW sibling package."""
import csv
import importlib.metadata
import json
from pathlib import Path
import re
import statistics
import subprocess
import time

import tree_a_v2_safe_resume as S


def csv_new(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def summary(rows):
    chunks=sum(r['chunks'] for r in rows);groups=sum(r['groups'] for r in rows)
    single=sum(r['singleton_groups'] for r in rows)
    return dict(documents=len(rows),chunks=chunks,groups=groups,singleton_groups=single,
        singleton_group_fraction=single/groups,mean_chunks_per_group=chunks/groups,
        mean_groups_per_document=groups/len(rows),all_singleton_documents=sum(r['groups']==r['chunks'] for r in rows))


def main():
    run=S.DEFAULT
    S.require(not run.exists(),'Audit package already exists; never replace it')
    start=time.monotonic()
    with S.locked(S.OLD.OUT/'.run.lock',existing=True):
        frozen=[S.record(p) for p in sorted(S.OLD.OUT.rglob('*')) if p.is_file()]
        plan,jobs=S.OLD.load_plan_jobs()
        S.require(S.validate_prefix(S.OLD.RESULTS,jobs)==151,'Expected frozen prefix151')
        S.verify_canonical(jobs)
        run.mkdir(exist_ok=False)
        S.write_new(run/'original_files.json',frozen)
        tok=S.tokenizer()
        token_checks=[]
        for job in jobs:
            prompt,ids=S.render_job(tok,job)
            token_checks.append(dict(job_id=job['job_id'],document_id=job['document_id'],
                input_tokens=len(ids),prompt_sha256=S.OLD.digest(prompt),request_sha256=job['request_sha256']))
        S.require(tok.eos_token_id in S.eos_ids(),'Tokenizer EOS differs from original union')
        S.write_new(run/'input_token_audit.json',token_checks)
        results=[S.read(p) for p in sorted(S.OLD.RESULTS.glob('*.json'))]
        rows=[];groups=[]
        for r in results:
            job=jobs[r['job_id']-1];lengths=[len(g['positions']) for g in r['groups']]
            rows.append(dict(job_id=job['job_id'],document_id=job['document_id'],chunks=job['chunk_count'],
                groups=len(lengths),mean_chunks_per_group=statistics.mean(lengths),singleton_groups=lengths.count(1),
                singleton_group_fraction=lengths.count(1)/len(lengths),input_tokens=r['input_tokens'],
                output_tokens=r['output_tokens'],peak_allocated_mib=r['peak_allocated_mib'],peak_reserved_mib=r['peak_reserved_mib']))
            for g in r['groups']:
                groups.append(dict(job_id=job['job_id'],document_id=job['document_id'],title=g['title'],
                    start_position=g['positions'][0],end_position=g['positions'][-1],chunks=len(g['positions']),
                    source_ids=[job['request']['chunks'][p-1]['candidate_id'] for p in g['positions']]))
        stats={label:summary(rs) for label,rs in [('all',rows),('one_chunk',[r for r in rows if r['chunks']==1]),
            ('two_to_nine',[r for r in rows if 2<=r['chunks']<10]),('ten_plus',[r for r in rows if r['chunks']>=10])]}
        stats['output_tokens_max']=max(r['output_tokens'] for r in rows)
        stats['input_tokens_max_completed']=max(r['input_tokens'] for r in rows)
        stats['semantics_human_verified']=False
        stats['historical_terminal_token_ids_available']=False
        csv_new(run/'completed151_quality.csv',rows)
        S.write_new(run/'completed151_groups.json',groups)
        S.write_new(run/'grouping_statistics.json',stats)
        # Coarse engineering screening, never a classifier of semantic quality/failure.
        risk=[dict(job_id=j['job_id'],document_id=j['document_id'],chunks=j['chunk_count'],input_tokens=j['input_tokens'],
            output_watch=j['chunk_count']>=30,memory_watch=j['input_tokens']>=24778,
            reason='>=30 chunks: potentially many titles; >=24778 input: at least failed-call length; heuristic only') for j in jobs[151:]]
        csv_new(run/'remaining178_risk.csv',risk)
        rejected=S.read(S.OLD.OUT/'rejected.json')
        ends=[int(x) for x in re.findall(r'"end_position"\s*:\s*(\d+)',rejected['raw'])]
        try:json.loads(rejected['raw']);json_error=None
        except json.JSONDecodeError as exc:json_error=str(exc)
        S.write_new(run/'failure_diagnosis.json',dict(job_id=152,document_id=jobs[151]['document_id'],
            json_error=json_error,diagnostic_complete_end_positions=ends,raw_not_accepted=True,
            eos_set=S.eos_ids(),tokenizer_eos=tok.eos_token_id,output_hit_limit=True,
            original_token_ids_not_saved=True,remaining_risk_docs=sum(r['output_watch'] for r in risk)))
        receipt=S.ROOT/'artifacts/runs/02_research/07_treerag_reproduction/qwen38_preparation_20261124_01/asset_validation_02/asset_identity.json'
        asset=S.read(receipt);verified=[];tick=time.monotonic()
        print('CPU audit: 329 canonical requests/tokenizations and 151 strict results passed; hashing model files...',flush=True)
        for name,row in asset['files'].items():
            actual=S.record(S.OLD.MODEL/name)
            S.require(actual['bytes']==row['bytes'] and actual['sha256']==row['sha256'],'Model asset mismatch: '+name)
            verified.append(actual)
        S.write_new(run/'model_hash_verification.json',dict(files=verified,elapsed_seconds=time.monotonic()-tick,
                    model_loaded=False,gpu_used=False))
        code_paths=[Path(S.__file__),Path(__file__),Path(S.OLD.__file__),Path(S.TI.__file__),
            S.ROOT/'experiments/02_research/07_treerag_reproduction/qwen38_local/backend.py',
            S.ROOT/'experiments/03_benchmark/evidence_audit_v1/checks.py',S.ROOT/'scripts/watch_gpu.py',
            S.ROOT/'src/medical_conflict_rag/contracts.py',S.ROOT/'src/medical_conflict_rag/data.py',
            S.ROOT/'tests/research/test_tree_a_v2_safe_resume.py']
        manifest=dict(schema='tree_a_v2_resume_overlay_v1',frozen_completed=151,output_limit=2048,
            original_run=str(S.OLD.OUT),frozen_plan=S.record(S.OLD.OUT/'plan.json'),
            protected_files=frozen,code_files=[S.record(p) for p in code_paths],asset_receipt=S.record(receipt),
            environment={n:importlib.metadata.version(n) for n in ['torch','transformers','tokenizers']},
            git_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            changes={'max_new_tokens':{'old':1024,'proposed':2048},'prompt_changed':False,'model_changed':False,
                'validator_changed':False,'history_overwritten':False,'retry_scope':[152]},
            next177_requires_separate_explicit_scope=True,acceptance_semantics_human_verified=False)
        S.write_new(run/'resume_manifest.json',manifest)
        S.write_new(run/'gpu_approval_152.json',dict(approved=False,closed=False,user_confirmation=None,
            manifest=S.record(run/'resume_manifest.json'),reviewed_failure=S.record(S.OLD.OUT/'failure.json'),
            reviewed_rejected=S.record(S.OLD.OUT/'rejected.json'),job_ids=[152],max_calls=1,
            physical_gpu=1,max_new_tokens=2048,hard_limit_seconds=900,per_call_seconds=300,
            estimate='one call about 2-3 minutes plus load/hash; maximum activity 15 minutes',
            authorization='CPU only; GPU NOT authorized'))
        S.verify(frozen)
        S.write_new(run/'cpu_audit_receipt.json',dict(canonical_jobs=329,tokenized_inputs=329,
            strict_completed=151,source_files_unchanged=len(frozen),model_files_verified=len(verified),
            gpu_calls=0,elapsed_seconds=time.monotonic()-start,tests='separate cpu_tests.json'))
        print(json.dumps(dict(out=str(run),statistics=stats,risk_documents=sum(r['output_watch'] for r in risk)),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
