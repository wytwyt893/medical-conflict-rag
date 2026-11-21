"""CPU acceptance of already finished A/B batches. Never loads weights or calls GPU."""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from html import escape
from importlib import import_module
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
B='experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.'
C=import_module(B+'common');A=import_module(B+'route_a');L=import_module(B+'route_b')


def hint_coverage(target_ids,covered_ids,by_unit):
    """Source-derived candidates, NOT human medical Gold. Deduplicate XML aliases."""
    target={by_unit[u]['equivalence_id'] for u in target_ids}
    if not target:raise ValueError('Empty source hint denominator')
    found=target & {by_unit[u]['equivalence_id'] for u in covered_ids}
    return dict(found=len(found),total=len(target),fraction=len(found)/len(target),
                human_gold=False,medical_recall=None)


def source_assertions(payload,check):
    """Count distinct claimed labels, not multiple regex matches as extra successes."""
    assertions=[('topic',x['value'],x['value'],x['ref']) for x in payload['topics']]
    assertions += [('condition',x['field'],x['value'],x['ref']) for x in payload['observed_conditions']]
    supported={(x['field'],x['value'],x['ref']) for x in check['support']}
    return [dict(kind=k,field=f,value=v,ref=r,source_supported=(f,v,r) in supported,
                 human_verified=False,medical_correctness=None) for k,f,v,r in assertions]


def audit(run,output):
    import numpy as np
    from transformers import AutoTokenizer
    tick=__import__('time').monotonic()
    output.mkdir(exist_ok=False)
    candidates,units,_=C.inputs();by_chunk={c.candidate_id:c for c in candidates}
    by_unit={u['unit_id']:u for u in units};registry=C.U.SpanRegistry(candidates)
    for branch in ('route_a_t2_only','route_b_t3_lite'):
        C.validate_branch(run/branch)
        approval=json.loads((run/branch/'gpu_approval.json').read_text())
        assert approval['closed'] is True and approval['gpu_approved'] is False
        assert json.loads((run/branch/'gpu_run_01/status.json').read_text())['state']=='completed'
    a=run/'route_a_t2_only'; ao=a/'gpu_run_01'
    records=C.P.read_rows(ao/'retrieval_results.jsonl');queries=C.P.read_rows(a/'queries.jsonl')
    notes={x['query_id']:x for x in C.P.read_rows(a/'annotation_pending.jsonl')}
    groups=C.P.read_rows(a/'row_index_inputs.jsonl');by_group={g['group_id']:g for g in groups}
    assert len(records)==96 and len({(r['query_id'],r['method'],r['token_budget']) for r in records})==96
    assert len(by_group)==57 and {u for g in groups for u in g['alias_unit_ids']}==set(by_unit)
    assert {c for g in groups for c in g['parent_chunk_ids']}==set(by_chunk)
    for file,shape in [('row_vectors.npy',(57,1024)),('query_vectors.npy',(16,1024))]:
        v=np.load(ao/file,allow_pickle=False)
        assert v.shape==shape and np.isfinite(v).all() and np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-4)
    tok=AutoTokenizer.from_pretrained(C.P.model_path('qwen3_4b_instruct_2507'),local_files_only=True,trust_remote_code=False)
    hints=[]
    for r in records:
        ids=r['chunk_ids'];assert len(ids)==len(set(ids))<=20
        assert r['token_budget'] in (4096,16384)
        assert len(tok.encode('\n\n'.join(by_chunk[i].text for i in ids),add_special_tokens=False))==r['tokens']<=r['token_budget']
        assert len(r['hits'])==len(ids)
        for i,h in enumerate(r['hits']):
            c=by_chunk[ids[i]]
            assert h['rank']==i+1 and h['candidate_id']==c.candidate_id and h['text']==c.text
            assert json.dumps(h['source'],sort_keys=True)==json.dumps(asdict(c.source),sort_keys=True)
            assert np.isfinite(h['score'])
        assert all(r['hits'][i]['score']>=r['hits'][i+1]['score'] for i in range(len(ids)-1))
        complete=[u['unit_id'] for u in units if u['kind']=='table_recommendation' and C.U.is_unit_covered(u,set(ids))]
        assert complete==r['covered_clinical_unit_ids']
        for m in list(r['metrics'].values())+[r['final_context_metrics']]:
            assert all(m.get(k) is None for k in ('unit_recall','chunk_recall','evidence_recall','condition_match_rate','condition_mismatch_rate'))
        hint=dict(query_id=r['query_id'],kind=r['kind'],method=r['method'],token_budget=r['token_budget'],
            final_chunk_count=len(ids),tokens=r['tokens'],**hint_coverage(notes[r['query_id']]['candidate_target_unit_ids'],complete,by_unit))
        if r['method']=='t2_rows':
            gr=r['row_rank_groups'];assert len(gr)==57 and {x['id'] for x in gr}==set(by_group)
            projected=A.project_groups(gr,groups,list(by_chunk))
            assert [x['candidate_id'] for x in projected[:len(ids)]]==ids
            for k in (1,5,10,20):
                selected=[u for g in gr[:k] for u in by_group[g['id']]['alias_unit_ids']]
                hint[f'native_row_hint_at_{k}']=hint_coverage(notes[r['query_id']]['candidate_target_unit_ids'],selected,by_unit)
        hints.append(hint)
    C.P.write_rows(output/'source_hint_diagnostics.jsonl',hints)
    b=run/'route_b_t3_lite';bo=b/'gpu_run_01'
    jobs=C.P.read_rows(b/'model_jobs.jsonl');calls=C.P.read_rows(bo/'model_calls.jsonl')
    checks=C.P.read_rows(bo/'per_unit_validation.jsonl');old={x['unit_id']:x for x in C.P.read_rows(b/'historical_regression.jsonl')}
    sources={s['unit_id']:s for s in C.P.read_rows(b/'unit_sources.jsonl')}
    assert len(jobs)==len(calls)==len(checks)==4
    rows=[];cards=[];all_assertions=[]
    for job,call,record in zip(jobs,calls,checks):
        uid=job['unit_id'];s=sources[uid]
        assert record['unit_id']==uid and call['role']==job['job_id'] and call['messages']==job['messages']
        assert call['input_tokens']==job['input_tokens'] and 0<call['output_tokens']<=512 and call['raw']['finish_reason']=='stop'
        assert call['do_sample'] is False and call['config']==dict(input_limit=8192,context_limit=10240,max_new_tokens=512)
        # Rebuild current source map from protected originals, without fixing the model's refs.
        assert C.source_context(s['unit'],registry,by_chunk)==s['spans']
        payload=json.loads(call['raw']['text']);check=L.inspect(payload,s['unit'],s['spans'])
        assert payload==record['payload'] and check==record['validation']
        for x in check['support']:
            span=s['spans'][x['ref']]
            assert span['text'][x['literal_start']:x['literal_end']]==x['literal_quote']
        assertions=source_assertions(payload,check);all_assertions+=assertions
        row=dict(unit_id=uid,row_number=s['unit']['row_number'],population_cell=s['spans']['C1']['text'],
            old_status=old[uid]['status'],old_accepted=False,new_schema=check['schema_valid'],
            new_identity=check['identity_valid'],new_source_gate=check['accepted_by_source_gate'],
            assertions=assertions,errors=check['errors'],payload=payload,
            lexical_omission_candidates=check['lexical_omission_candidates'],human_verified=False,medical_accuracy=None,
            input_tokens=call['input_tokens'],output_tokens=call['output_tokens'],seconds=call['elapsed_seconds'])
        rows.append(row)
        cards.append('<section><h2>原表Row '+str(row['row_number'])+'</h2><p>'+escape(uid)+'</p><p>'+escape(row['population_cell'])+
            '</p><h3>原模型输出（未修改）</h3><pre>'+escape(call['raw']['text'])+'</pre><h3>逐字段验收/旧双行状态</h3><pre>'+
            escape(json.dumps(row,ensure_ascii=False,indent=2))+'</pre><details><summary>全部原文短引用、XML出处</summary><pre>'+
            escape(json.dumps(s['spans'],ensure_ascii=False,indent=2))+'</pre></details></section>')
    C.P.write_rows(output/'single_row_comparison.jsonl',rows)
    (output/'single_row_review.html').write_text('<!doctype html><meta charset="utf-8"><title>T3-Lite逐行对照</title><style>body{font:16px/1.6 sans-serif;margin:24px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f9;padding:12px}section{border-top:2px solid #567;margin-top:24px}</style><h1>4行：旧双行状态与新单行真实输出</h1><p>本页没有替模型改引用；通过/拒收属于程序原文门控，不是医学Gold。旧/新同时改变协议和上下文，不能证明仅单行输入造成改善。</p>'+''.join(cards))
    # Acceptance reads protected manifests again after all CPU processing.
    for branch in ('route_a_t2_only','route_b_t3_lite'):C.validate_branch(run/branch)
    shared=json.loads((run/'shared_freeze_manifest.json').read_text())
    summary=dict(a_records=96,a_queries=16,a_encoded_texts=129,a_all_identity_and_exact_budget_checks=True,
        b_calls=4,b_schema_pass=sum(r['new_schema'] for r in rows),b_identity_pass=sum(r['new_identity'] for r in rows),
        b_source_gate_pass=sum(r['new_source_gate'] for r in rows),b_label_assertions=len(all_assertions),
        b_label_source_supported=sum(x['source_supported'] for x in all_assertions),
        b_conditions=sum(x['kind']=='condition' for x in all_assertions),
        b_supported_conditions=sum(x['kind']=='condition' and x['source_supported'] for x in all_assertions),
        b_error_categories=dict(Counter(e['code'] for r in rows for e in r['errors'])),
        unchanged_historical_files=len(shared['protected_files']),medical_accuracy=None,medical_recall=None,
        gpu_calls_added_by_this_audit=0,API_calls=0,elapsed_CPU_seconds=__import__('time').monotonic()-tick,
        audited_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),audit_code=C.P.record(Path(__file__)))
    C.write_new_json(output/'acceptance.json',summary)
    costs={}
    for branch in ('route_a_t2_only','route_b_t3_lite'):
        d=run/branch/'gpu_run_01';status=json.loads((d/'status.json').read_text())
        idle=json.loads((d/'idle_checks.json').read_text())
        costs[branch]=dict(status=status,idle_checks=idle,disk_bytes=sum(p.stat().st_size for p in d.rglob('*') if p.is_file()))
    costs['A_encoding_phases']=C.P.read_rows(ao/'encoding_phases.jsonl')
    costs['B_call_costs']=[{k:v for k,v in c.items() if k not in ('messages','raw')} for c in calls]
    C.write_new_json(output/'runtime_costs.json',costs)
    artifacts=[C.P.record(f) for branch in ('route_a_t2_only','route_b_t3_lite') for f in (run/branch/'gpu_run_01').rglob('*') if f.is_file()]
    C.write_new_json(output/'runtime_artifact_manifest.json',dict(files=artifacts,run=C.P.record(run/'shared_freeze_manifest.json')))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,default=C.DEFAULT)
    ap.add_argument('--output',type=Path);args=ap.parse_args()
    audit(args.run.resolve(),(args.output or args.run/'final_audit_01').resolve())
