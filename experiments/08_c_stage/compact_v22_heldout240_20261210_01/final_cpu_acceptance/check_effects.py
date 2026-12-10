"""Check per-Evidence declines beyond the frozen matched-field-count measure."""
from pathlib import Path
import json,sys
from collections import Counter
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'scripts'))
from report import score,scalar
from util import ROOT,read,lines,sha
cut=read(ROOT/'configs/alignment.json')['threshold']
scope=read(ROOT/'configs/authorization.json')
for key,path in [('manifest','run_manifest.json'),('input_lock','configs/input_lock.json'),('frozen_pipeline','configs/frozen_pipeline.json')]:
    assert sha(ROOT/path)==scope[key+'_sha256']
results={}
for m in ('8B','27B'):
    for p in ('P2','P3'):
        arm=results[m+' '+p]={}
        for g in lines(ROOT/'data/new_gold.jsonl'):
            eid=g['evidence_id']
            r=read(ROOT/'outputs'/m/p/(eid+'.json'))
            if not any(e['deterministic_status']=='changed' for e in r['variants']['1']['events']):continue
            before,after=[score([g],{eid:r},(m,p,b),cut)[0] for b in (0,1)]
            for k in ('Semantic Field F1','Strict Claim Semantic F1','Source Semantic Support','Polarity Exact Accuracy'):
                a,b=scalar(before[k]),scalar(after[k])
                key='noncomparable' if None in (a,b) else 'gain' if b>a else 'loss' if b<a else 'unchanged'
                arm.setdefault(k,{}).setdefault(key,[]).append(eid)
(out/'repair_paired_sensitivity.json').write_text(json.dumps(results,indent=2)+'\n')
for a,s in results.items():print(a,{k:{i:len(j) for i,j in v.items()}for k,v in s.items()})
