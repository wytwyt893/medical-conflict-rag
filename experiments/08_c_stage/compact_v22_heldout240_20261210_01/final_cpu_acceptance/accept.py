"""CPU verification of frozen outputs and independent rescoring; no model loading."""
import collections
import copy
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / 'scripts'))
import relay27
from util import ROOT, CFG, read, lines, sha, HIST
from pipeline import process
from evaluation import align, semantic
from report import score, name, COLUMNS, DEFS, display
from diagnostics import repair_effects

def save(file, value):
    (OUT/file).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def table(file, rows):
    with (OUT/file).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def count_matching(row, variant):
    pred = [c for c in variant['audited'] if c['retained']]
    edges, _ = align(row['claims'], pred, CUT)
    return sum(sum(semantic(row['claims'][i], pred[j])[0].values()) for i,j in edges)

def effects(row, doc, bucket):
    eid = row['evidence_id']
    old, new = doc['variants']['0'], doc['variants']['1']
    events = new['events']
    changed = [e for e in events if e['deterministic_status']=='changed']
    for e in events:
        bucket[e['deterministic_status']+'_'+e['rule_id']] += 1
    bucket['changed_events'] += len(changed)
    if not changed:
        return
    bucket['affected_evidence'] += 1
    bucket['affected_claims'] += len({e['claim_index'] for e in changed})
    initial = last = count_matching(row,old)
    cur = copy.deepcopy(old['claims'])
    for e in changed:
        target = cur[e['claim_index']]
        slot = target['fields'] if e['rule_id'] in ('R1','R2') else target.setdefault('source_span',{})
        assert slot.get(e['field']) == e['before']
        slot[e['field']] = e['after']
        after = process(dict(claims=cur,parse_ok=True),row,False)
        current = count_matching(row,after)
        result = 'gain' if current>last else 'loss' if current<last else 'same'
        bucket['event_'+result] += 1
        event_rows.append(dict(split=split,model=m,prompt=p,evidence_id=eid,claim_index=e['claim_index'],rule=e['rule_id'],field=e['field'],before_tp=last,after_tp=current))
        last = current
    assert last == count_matching(row,new)
    bucket['evidence_'+('gain' if last>initial else 'loss' if last<initial else 'same')] += 1

def dev_group(row):
    # Descriptive comparison only. Quantitative cues can overlap the original dev categories.
    g = row['group']
    if g.startswith('single_'): return ['atomic']
    return [{'same_type_multiple':'multi','mixed_types':'multi','cross_sentence':'cross_sentence',
             'graded_polarity':'modality','negation_uncertainty':'modality',
             'population_binding':'conditions','dose_binding':'conditions'}[g]]

CUT = read(ROOT/'configs/alignment.json')['threshold']
lock = read(ROOT/'configs/frozen_pipeline.json')
relay27.verify_setup()
assert (ROOT/'relay27/merged_480.json').is_file()
assert read(ROOT/'relay27/status.json')['stage']=='verified_480'
owned = {m:{(r['prompt'],r['evidence_id']):r for r in relay27.verify(True,m)} for m in CFG['models']}
jobs = read(ROOT/'data/new_plan.json')
keys = {(j['prompt'],j['evidence_id']) for j in jobs}
assert len(keys)==len(jobs)==480
logged = re.findall(r'8B new \d+ / 480 (P[23]) (N\d+) seconds ',(ROOT/'logs/8B_new.log').read_text())
assert len(logged)==480 and set(logged)==keys
assert read(ROOT/'configs/input_lock.json')['dev_plan.json']==sha(ROOT/'data/dev_plan.json')
blind = lines(ROOT/'data/new_blind.jsonl')
ref = lines(ROOT/'data/new_gold.jsonl')
assert len(ref)==len(blind)==len({r['evidence_id'] for r in ref})==len({r['evidence_id'] for r in blind})==240
assert {r['evidence_id']:r['evidence'] for r in ref}=={r['evidence_id']:r['evidence'] for r in blind}
assert all(set(r)=={'evidence_id','evidence'} for r in blind)
jobmap = {(j['prompt'],j['evidence_id']): j for j in jobs}
models = read(ROOT/'run_manifest.json')['models']
for m,spec in CFG['models'].items():
    assert models[m]['revision']==spec['revision'] and all(models[m]['verified_files'].values())
for r in ref:
    for p in ('P2','P3'):
        j=jobmap[p,r['evidence_id']]
        assert set(j)=={'prompt','evidence','evidence_id','chunk_id','document_id'}
        assert all(j[k]==r[k] for k in j if k!='prompt')
assert all(len(v)==480 and set(v)==keys for v in owned.values())
for j in jobs:
    attempt=ROOT/'relay27/attempts'/j['prompt']/(j['evidence_id']+'.json')
    if attempt.exists():
        assert read(attempt)['fingerprint']==relay27.fingerprint(j,'27B',lock)
base_scores=read(ROOT/'reports/three_level_metrics.json')
base_strata=read(ROOT/'reports/stratified_metrics.json')
all_scores={}; strata_rows=[]; repairs=[]; event_rows=[]; manifest=[]; failed=[]; counts={}; group_scores={}
for split in ('new_test','dev24'):
    refs=ref if split=='new_test' else lines(ROOT/'data/dev_gold.jsonl')
    groups=collections.defaultdict(list)
    for r in refs:
        if split=='new_test': groups[r['group']].append(r)
        else:
            for g in dev_group(r): groups[g].append(r)
            if any(c['fields']['quantitative_result']['state']=='observed' for c in r['claims']):
                groups['quantitative'].append(r)
    if split=='new_test':assert len(groups)==6 and all(len(v)==40 for v in groups.values())
    counts[split]={g:[r['evidence_id'] for r in rows] for g,rows in groups.items()}
    all_scores[split]={}
    for m,p,_ in COLUMNS[::2]:
        commits={}; bkt=collections.Counter()
        for row in refs:
            eid=row['evidence_id']
            if split=='dev24' and p=='P2':
                raw=read(HIST/m/'raw'/(eid+'.json'))
                raw.update(read(ROOT/'outputs'/m/'history_P2'/(eid+'.json')))
            else:raw=read(ROOT/'outputs'/m/p/(eid+'.json'))
            if split=='new_test':
                task=jobmap[p,eid]; original=owned[m][p,eid]
                try:
                    parsed=json.loads(raw['raw_text'])
                    ok=isinstance(parsed,dict) and isinstance(parsed.get('claims'),list)
                except ValueError:ok=False
                assert raw['parse_ok']==ok and raw['claims']==(parsed['claims'] if ok else [])
                if not ok: failed.append(dict(model=m,prompt=p,evidence_id=eid,reason=raw.get('parse_error'),finish=raw['finish_reason'],tokens=raw['output_tokens']))
                manifest.append(dict(model=m,prompt=p,evidence_id=eid,gpu=original['gpu'],model_revision=CFG['models'][m]['revision'],
                    evidence_sha256=hashlib.sha256(row['evidence'].encode()).hexdigest(),prompt_sha256=sha(ROOT/f'prompts/extraction_{p.lower()}.txt'),
                    task_fingerprint=raw['fingerprint'],output_path=original['file'],output_sha256=original['sha256']))
            else: task={k:row[k] for k in ('evidence_id','evidence','chunk_id','document_id') if k in row}
            for b in (0,1):
                regen=process(raw,task,bool(b))
                historic=raw['variants'][str(b)]
                assert {k:v for k,v in regen.items() if k!='postprocess_seconds'}=={k:v for k,v in historic.items() if k!='postprocess_seconds'},(split,m,p,eid,b)
            effects(row,raw,bkt)
            commits[eid]=raw
        check=repair_effects(refs,commits,CUT)['evidence_counts']
        assert check.get('gain',0)==bkt['evidence_gain'] and check.get('loss',0)==bkt['evidence_loss']
        repairs.append(dict(split=split,model=m,prompt=p,seen=len(refs),**bkt))
        for b in (0,1):
            col=m,p,b; key=name(col)
            values=score(refs,commits,col,CUT)[0]
            assert values==base_scores[split][key],(split,key)
            all_scores[split][key]=values
            for g,subset in groups.items():
                data=score(subset,commits,col,CUT)[0]
                if split=='new_test': assert data==base_strata[f'{split}/{key}/difficulty/{g}']
                group_scores[split,key,g]=data
                strata_rows.append(dict(split=split,arm=key,category=g,n=len(subset),**{k:display(v) for k,v in data.items()}))
assert len(manifest)==len({r['task_fingerprint'] for r in manifest})==960
assert [(r['model'],r['prompt'],r['evidence_id']) for r in failed]==[('27B','P2','N101')]
table('call_identity.csv',manifest)
table('six_groups.csv',strata_rows)
table('repair_changes.csv',event_rows)
save('repair_counts.json',repairs)
save('group_ids.json',counts)
save('metrics.json',all_scores)
save('group_metrics.json',{'/'.join(k):v for k,v in group_scores.items()})
save('acceptance.json',dict(calls=960,unique_fingerprints=960,variants_replayed=1920,dev_variants_replayed=192,params=CFG['generation'],
    revisions={m:v['revision'] for m,v in CFG['models'].items()},data_lock=sha(ROOT/'configs/new_data_frozen.json'),
    pipeline_lock=sha(ROOT/'configs/frozen_pipeline.json'),new_plan_sha256=sha(ROOT/'data/new_plan.json'),
    relay_sha256=sha(ROOT/'relay27/merged_480.json'),gpu_ownership={m:dict(collections.Counter(r['gpu'] for r in rs.values())) for m,rs in owned.items()},
    failures=failed,score_comparisons=16,new_group_score_comparisons=48,exact_equality=True))
print('PASS',len(manifest),'distinct new tasks;',len(failed),'preserved failure')
