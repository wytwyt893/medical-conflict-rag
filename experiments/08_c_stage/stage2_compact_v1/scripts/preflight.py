"""CPU only: deterministic build checks and tokenizer-only workload sizing."""
from inputs import *
from collections import Counter
from statistics import median
from build import build
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HF_HUB_OFFLINE']='1'
from transformers import AutoTokenizer
def wire(r):
    return {k:r[k] if k!='differences' else [{f:d[f] for f in D['properties']} for d in r[k]] for k in REL['required']}
def brief(nums):return {'min':min(nums),'median':median(nums),'max':max(nums),'sum':sum(nums)}
def main():
    ap=ROOT/'configs/gpu_approval.json'
    if ap.exists() and read(ap).get('approved'):raise ValueError('plan is authorized; refusing to rebuild')
    historical_lock=read(S1/'configs/frozen_pipeline.json')
    for f in ['configs/run_config.json','configs/schema_v22.json','configs/field_matrix_v1.json','scripts/worker.py','scripts/util.py','scripts/pipeline.py','scripts/09_claim_repair.py','scripts/04_protocol_audit.py','scripts/03_evaluate.py']:
        assert digest(S1/f)==historical_lock[f],f
    assert digest(SOURCE)=='5fd5076c5117a6f113d26dc5dfdad9a31467a5da932262940e50b36392fd7b5e', 'changed original 24 Evidence'
    original={x['evidence_id']:x for x in lines(SOURCE)}
    later={x['evidence_id']:x for x in lines(S1/'data/dev_gold.jsonl')}
    assert original.keys()==later.keys()
    seed_diff=[k for k in original if original[k]['evidence']!=later[k]['evidence']]
    assert seed_diff==['G01']
    blind=lines(ROOT/'data/oracle_blind.jsonl');gold=lines(ROOT/'data/gold_relations.jsonl')
    assert (blind,gold)==build()
    assert len(blind)==len(gold)==24
    old=lines(SOURCE);total=Counter();states=Counter();labels=Counter();diffs=Counter();rolecounts=Counter()
    for orig,b,g in zip(old,blind,gold):
        original=b['evidence'][0]
        assert all(v==orig[k] for k,v in original.items())
        assert len(b['evidence'])==3
        cs={};ids=set()
        for e in b['evidence']:
            assert set(e)=={'evidence_id','document_id','chunk_id','evidence','claims'}
            assert e['evidence_id'] not in ids;ids.add(e['evidence_id'])
            for c in e['claims']:
                assert set(c)=={'claim_id','evidence_id','document_id','chunk_id','fields','source_span'}
                assert c['claim_id'] not in cs and all(c[k]==e[k] for k in ('document_id','chunk_id','evidence_id'))
                assert set(c['fields'])==set(FIELDS);cs[c['claim_id']]=c
                for f,rec in c['fields'].items():
                    if rec['state']=='observed':assert locate(c,f),(c['claim_id'],f)
                for f in c['source_span']:
                    for q in locate(c,f):
                        assert 0<=q['start']<q['end']<=len(e['evidence']) and e['evidence'][q['start']:q['end']]==q['quote']
        pairs=set(candidates(cs)); annotated={cmpkey(r['claim_a_id'],r['claim_b_id']) for r in g['relations']}
        assert annotated==pairs and len(pairs)==len(g['relations'])
        assert len(pairs)==sum(len(x['claims'])*len(y['claims']) for x,y in combinations(b['evidence'],2))
        assert set(g['positive_ids'])=={r['relation_id']for r in g['relations'] if conflict(r)}
        for r in g['relations']:
            assert not validate_rel(wire(r),cs,pairs)
            assert materialize(wire(r),cs)==r
            assert all(locate(cs[x['claim_id']],f) for x in r['relation_basis'] for f in x['fields'])
            states[r['comparability']]+=1;labels.update(r['conclusion_relations']);diffs.update(d['comparison_status'] for d in r['differences'])
        rc,_=roles(cs,g['relations']);rolecounts.update(x['relation_role'] for x in rc.values())
        total.update(evidence=3,claims=len(cs),pairs=len(pairs),positive=len(g['positive_ids']),negative=len(pairs)-len(g['positive_ids']),
                     same_doc=sum(cs[a]['document_id']==cs[b]['document_id'] for a,b in pairs))
    assert set(states)==set(COMP) and set(labels)==set(LABEL) and set(diffs)==set(STATUS)
    plans=list(tasks(blind));oracle={r['relation_id']:wire(r) for g in gold for r in g['relations']}
    keys=[k for _,k,_ in plans];assert len(keys)==len(set(keys))==total['pairs']
    for _,k,payload in plans:
        assert set(payload)=={'claims','evidence'} and len(payload['claims'])==2
        assert set(json.loads(messages(payload)[1]['content']))=={'claims','evidence'}
    cfg=read(S1/'configs/run_config.json')
    oldcost=read(S1/'reports/three_level_metrics.json')['new_test']
    ins={};cost={}
    for m,s in cfg['models'].items():
        tk=AutoTokenizer.from_pretrained(s['path'],local_files_only=True)
        ins[m]={k:len(tokenize(tk,p)) for _,k,p in plans}
        lens=[len(tk.encode(json.dumps({'relations':[oracle[k]]},separators=(',',':')),add_special_tokens=False))+1 for k in keys]
        pretty=[len(tk.encode(json.dumps({'relations':[oracle[k]]},indent=2),add_special_tokens=False))+1 for k in keys]
        lengths=list(ins[m].values())
        assert max(lengths)<=16384 and max(lengths)+2048<=min(20480,s['native_context'])
        assert max(lens)<=2048 and max(pretty)<=2048
        hist=oldcost[m+' P3'];speed=hist['Output Tokens']/hist['Total Generation Time']
        cost[m]=dict(input=brief(lengths),oracle_output_compact=brief(lens),oracle_output_pretty=brief(pretty),
           historical_tokens_per_sec=speed,estimated_generation_minutes=[sum(lens)/speed/60,sum(pretty)/speed/60],
           all_calls_at_cap_minutes=2048*len(keys)/speed/60,previous_peak_allocated=hist['Peak Allocated VRAM'],previous_peak_reserved=hist['Peak Reserved VRAM'],
           hard_output_tokens=2048*len(keys))
    dump(ROOT/'reports/cpu_preflight.json',dict(scope='CPU tokenizer only; cost is an extrapolation',total=total,comparability=states,conclusions=labels,difference_status=diffs,roles=rolecounts,cost=cost))
    dump(ROOT/'reports/seed_ambiguities.json',[
        dict(topic='G01',issue='The later heldout240 dev copy adds an explicit significance sentence and changes the anchors. Stage 2 preserves exactly standard_claims.jsonl: the original p = 0.01 is present; labelled significant is inherited.'),
        dict(topic='G04',issue='does not recommend is the historical negative stance. Lack of endorsement and a contraindication need separate adjudication in real text.'),
        dict(topic='G11/G12',issue='The frozen seeds assign a polarity to background; do not convert it into a treatment effect.'),
        dict(topic='G14/G17',issue='Shared/elliptical predicates and outcomes use original multi-span provenance, even where normalized field text differs from a literal quote.'),
        dict(topic='G21',issue='Historical quantitative_result combines magnitude and p-value. A different p-value creates a field difference without changing the substantive direction.'),
        dict(topic='G22',issue='Historical uncertainty leaves direction unresolved. A known increase compared to unspecified direction cannot establish opposite directions.'),
        dict(topic='G24',issue='Historical guideline strength and year are preserved. Results depend on the constructed scope across guideline versions.')])
    paths=[SOURCE,S1/'configs/run_config.json',S1/'configs/schema_v22.json',S1/'configs/field_matrix_v1.json',
           *(S1/'scripts'/f for f in ('worker.py','pipeline.py','util.py','09_claim_repair.py','04_protocol_audit.py','03_evaluate.py')),
           *(p for sub in ['scripts','data','prompts','configs'] for p in sorted((ROOT/sub).iterdir()) if p.is_file() and p.name not in ('gpu_approval.json','smoke_manifest.json'))]
    manifest=dict(protocol='Compact Relation V1.0',models={m:{k:s[k] for k in ('path','repo','revision','python')}for m,s in cfg['models'].items()},
       pair_ids=keys,input_lengths=ins,hashes={os.path.relpath(p,ROOT):digest(p) for p in paths},generation=cfg['generation'],budget=cfg['semantic'],
       per_call_seconds=600,worker_time_limit_s={'8B':7200,'27B':18000},max_calls_per_model=len(keys))
    dump(ROOT/'configs/smoke_manifest.json',manifest)
    ap=ROOT/'configs/gpu_approval.json'
    if ap.exists() and read(ap).get('approved'):raise ValueError('preparation requires closed approval')
    dump(ap,dict(approved=False,manifest_sha256=digest(ROOT/'configs/smoke_manifest.json'),gpu_by_model={}))
    print(json.dumps(dict(total=total,roles=rolecounts,cost=cost),ensure_ascii=False))
if __name__=='__main__':main()
