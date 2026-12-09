from evaluate import *
from run import verify,receipt, record_path
import subprocess
def main():
    verify(OLD)
    cfg=dict(original='C3a chosen before running: conclusion-oriented reference closest to the common comparator claim.',
      thresholds=['.60','.70','.75','.80','.85','.90'],key_fields=CORE,judge_prompt='original C1 + shared annotations note; failed/missing fields masked, visible evidence always retained',
      experiments={'E1':'30B/35B x historical C3a,b,c; preserve old strict standard including empty envelopes. Report empty/nonempty separately.',
       'E2':'8B: Compact/Full/C3a x relations off/on. Identical 80% masked claim cache in each pair.',
       'E3':'one global interface, Stage1 cache and CPU revalidation, 7 masks x 2 semantic models; Judge rerun only if messages differ.',
       'E4':'dev error inventory only for selected interface, conditional before/after same evidence.'},
      comparison='Component-grouped deterministic development diagnostics; original primary and all 206 unaffected. Winner by strict passes, annotated visible anchor coverage proxy, time; interfaces within 2pp of best 80% pass rate by proxy, dev Judge acc, rate. No validated medical field accuracy.',
      rate_definition='usable = >=1 accepted nonempty claim; field denominator union of fixed core, valid non-null fields, invalid fields. Null/unknown and omitted keys cannot add correct credit. Optional omitted fields without gold unknown.',
      costs='gross Evidence/s and usable Evidence/minute include failed generation time; net_correct_per_100 vs historical C1 uses identical 140 states. Cache reuse marked.',
      source_group_dev_states=sorted(DEV),models={k:{f:m.get(f) for f in ['path','repo','revision']} for k,m in MODELS.items()},
      large_model_specs={'30B':{'total_B':30.5,'active_B':3.3},'35B':{'total_B':35,'active_B':3}},
      settings=BASE['generation'],budgets={k:BASE[k] for k in ['judge','semantic']},sleep_seconds=300,
      cpu_committed_identifiers=['document_id','evidence_id','claim_id','source_span_ids'],no_training=True,approved=True)
    assert len(ROWS)==206 and len(EV)==205 and len(PRIMARY)==140 and len(C1)==206
    assert len(FULL)==21 and len(COMPACT)==9 and len(set(FULL))==21
    for e in EV:
        s=e['evidence']['text'];reg=spans(s);assert ''.join(z['text'] for z in reg.values())==s
    for v in ORIG:
        assert extraction(EV[0],v)==semantic_messages(EV[0]['question'],EV[0]['evidence'],v)
    for v in ORIG+['Compact','Full']:save(RUN/'schemas'/(v+'.json'),claim_schema(v))
    save(RUN/'schemas/pairs.json',pair_schema())
    example=EV[0];reg=spans(example['evidence']['text']);sid=next(iter(reg))
    payload=dict(claims=[dict(fields={'statement_role':dict(value='method',span=sid),'population':dict(value='fabrication',span=sid)})])
    val=assess(dict(text=json.dumps(payload),finish_reason='stop'),example,'Full')
    assert val['claims'][0]['errors']==['population'] and not accepted(val,'.60')
    assert 'population' not in val['claims'][0]['fields']
    assert not assess(dict(text='{"claims":[]}',finish_reason='length'),example,'Full')['json_valid']
    assert set(DEV) < set(REF) and set(DEV) & PRIMARY and PRIMARY-set(DEV)
    reused=0
    for r in readl(OLD/'semantic_outputs.jsonl'):
        if r['model']!='8B':continue
        e=next(e for e in EV if e['task_id']==r['key']);v=r['arm'].split('_')[0];msgs=extraction(e,v)
        assert receipt(record_path(OLD,r['arm'],'semantic',r['key']),sha(OLD/'manifest.json'),digest(msgs))==r
        h=digest(dict(model=MODELS['8B']['revision'],messages=msgs,budget=BASE['semantic'],gen=BASE['generation']))
        save(cp('8B',v,e['task_id']),dict(identity=h,raw=r['raw'],raw_sha256=digest(r['raw']),messages=msgs,validation=assess(r['raw'],e,v),input_tokens=r['input_tokens'],output_tokens=r['output_tokens'],seconds=r['elapsed_seconds'],peak_GiB=r['peak_allocated_bytes']/2**30,model='8B',revision=MODELS['8B']['revision'],budget=BASE['semantic'],reused=True,origin=str(OLD)))
        reused+=1
    save(RUN/'config.json',cfg)
    save(RUN/'manifest.json',dict(code={str(p):sha(p) for p in HERE.glob('*.py')},source_manifest_sha256=sha(OLD/'manifest.json'),config_sha256=sha(RUN/'config.json'),reused_history_evidence=reused,source_C1_states=206,
       cpu_checks='passed',seed='sha256 component order, every other component'))
    snapshot()
    print('CPU passed',reused,len(DEV),len(DEVE))
if __name__=='__main__':main()
