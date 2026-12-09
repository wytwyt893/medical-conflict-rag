"""Offline scoring and prespecified selection; no labels returned to the models."""
from engine import *
from summarize import score
import csv,statistics
def groups():
    led=readl(OLD/'supplied/question_ledger.jsonl')
    components=sorted({r['shared_document_component'] for r in led},key=digest)
    dev={r['dev_id'] for r in led if r['shared_document_component'] in components[::2]}
    devstates={s for r in led if r['dev_id'] in dev for s in r['state_ids']}
    return devstates,{k for s in devstates for k in LINK[s]}
DEV,DEVE=groups()
REF={r['state_id']:r for r in readl(OLD/'supplied/reference_labels.jsonl')}
PRIMARY={r['state_id'] for r in readl(OLD/'supplied/primary_provisional_labels.jsonl')}
C1={r['key']:r for r in readl(OLD/'results.jsonl') if r['arm']=='C1'}
def pct(xs,q):return sorted(xs)[math.ceil(q*len(xs))-1] if xs else None
def fraction(n,d):return n/d if d else None
def review_pool():
    # Source-backed prior annotations, not medical expert Gold. Restrict to visible quotes.
    out={}
    for x in readl(OLD/'supplied/original_cases.jsonl'):
        for side in ('a','b'):
            d=x['evidence_'+side]
            out.setdefault((x['original_question'],d['document_id']),set()).update(y['supporting_quote'] for y in d.get('explicit_medical_conditions',[]) if y.get('supporting_quote'))
    return out
ANCHORS=review_pool()
def extract_metrics(model,v,gate='strict',subset=None):
    rows=[];click=[];lengths=collections.defaultdict(list);fails=collections.Counter();fieldvalues=collections.defaultdict(list)
    hit=den=0
    for e in EV:
        k=e['task_id'];p=cp(model,v,k)
        if (subset is not None and k not in subset) or not p.exists():continue
        r=load(p);a=r['validation'];cs=accepted(a,gate);rows.append((r,bool(cs)))
        text=e['evidence']['text']
        for anchor in ANCHORS.get((e['question'],e['evidence']['document_id']),[]):
            if anchor in text:
                den+=1;hit+=any(anchor in f['quote'] or f['quote'] in anchor for c in cs for f in c['fields'].values())
        for c in a['claims']:
            for f in c['errors']:fails[f]+=1
            for f,z in c['fields'].items():lengths[f].append(len(z['value']))
        if a['json_valid']:
            try:
                for claim in json.loads(r['raw']['text']).get('claims',[]):
                    for f,z in claim.get('fields',{}).items():
                        if isinstance(z,dict) and isinstance(z.get('value'),str):fieldvalues[f].append(z['value'])
            except (AttributeError,TypeError):pass
    sec=sum(r['seconds'] for r,_ in rows);n=len(rows);ok=sum(o for _,o in rows)
    return dict(model=model,interface=v,gate=gate,n=n,usable=ok,usable_rate=fraction(ok,n),
        strict_schema_and_source=sum(r['validation']['strict'] for r,_ in rows),schema_valid=sum(r['validation']['strict_details'].get('schema_valid',False) for r,_ in rows) if v in ORIG else None,
        semantics_expert_verified=None,reference_anchor_proxy=fraction(hit,den),proxy_reference_anchors=den,
        generation_seconds=sec,evidence_per_second=fraction(n,sec),usable_evidence_per_minute=fraction(60*ok,sec),
        input_tokens=sum(r['input_tokens'] for r,_ in rows),output_tokens=sum(r['output_tokens'] for r,_ in rows),
        peak_gib=max((r['peak_GiB'] for r,_ in rows),default=None),length_stops=sum(r['raw']['finish_reason']=='length' for r,_ in rows),
        field_errors=dict(fails),field_value_chars={k:{'n':len(vs),'P75':pct([len(x) for x in vs],.75),'P80':pct([len(x) for x in vs],.8)} for k,vs in fieldvalues.items()})
def judge_metrics(p):
    pred={}
    for row in ROWS:
        sid=row['state_id'];f=p/(digest(sid)+'.json')
        if f.exists():pred[sid]=load(f)
    def sub(ids):return score(sorted(ids & pred.keys()),pred,REF)
    primary=sub(PRIMARY); qdev=sub(PRIMARY & DEV)
    gain=sum(int(pred[s]['validation']['valid'] and pred[s]['validation']['parsed']['sufficient']==REF[s]['reference']['sufficient'])-int(C1[s]['validation']['parsed']['sufficient']==REF[s]['reference']['sufficient']) for s in PRIMARY & pred.keys())
    return dict(arm=p.name,n=len(pred),primary=primary,dev=qdev,validation=sub(PRIMARY-DEV),all_known=sub(set(REF)),net_correct=gain,
      net_correct_per_100=fraction(100*gain,primary['n']),gap_semantic_quality=None,
      input_tokens=sum(r['input_tokens'] for r in pred.values()),seconds=sum(r['seconds'] for r in pred.values()))
def snapshot():
    xs=[extract_metrics(p.parent.name,p.name) for p in sorted((RUN/'claims').glob('*/*')) if p.is_dir()]
    js=[judge_metrics(p) for p in sorted((RUN/'judge').glob('*')) if p.is_dir()]
    data=dict(stage1=xs,judges=js,C1=score(PRIMARY,C1,REF),history=load(OLD/'summary.json')['comparison'],
        caveat='History stopped at first failure; compare IDs in historical_common.json. No expert semantic labels.')
    save(RUN/'comparison.json',data)
    tab=[{k:v for k,v in x.items() if not isinstance(v,dict)} for x in xs]
    tab += [dict(arm=x['arm'],n=x['n'],primary_accuracy=x['primary']['accuracy'],false_sufficient=x['primary']['false_sufficient'],net_correct_per_100=x['net_correct_per_100']) for x in js]
    keys=sorted({k for r in tab for k in r})
    with (RUN/'comparison.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(tab)
    (RUN/'comparison.tmp').replace(RUN/'comparison.csv')
    common=[]
    for h in readl(OLD/'semantic_outputs.jsonl'):
        v=h['arm'].split('_')[0]
        for m in ['30B','35B']:
            f=cp(m,v,h['key'])
            if f.exists():common.append(dict(task=h['key'],variant=v,old_arm=h['arm'],old_valid=h['validation']['valid'],model=m,new_valid=load(f)['validation']['strict']))
    save(RUN/'historical_common.json',common)
    return data
def big_winner(models):
    scores=[]
    for m in models:
        xs=[extract_metrics(m,v,subset=DEVE) for v in ORIG];assert all(x['n']==len(DEVE) for x in xs)
        scores.append((sum(x['strict_schema_and_source'] for x in xs),sum(x['reference_anchor_proxy'] or 0 for x in xs),-sum(x['generation_seconds'] for x in xs),m))
    scores.sort(reverse=True);save(RUN/'big_selection.json',dict(ranking=scores,winner=scores[0][-1],eligible=models,provisional=True));return scores[0][-1]
def interface_winner(big):
    candidates=[]
    for v in ORIG+['Full']:
        xs=[extract_metrics(m,v,'.80',DEVE) for m in ['8B',big]]
        acc=judge_metrics(RUN/'judge'/f'8B_{v}_.80_single')['dev']['accuracy']
        assert all(x['n']==len(DEVE) for x in xs)
        candidates.append(dict(v=v,rate=statistics.mean(x['usable_rate'] for x in xs),anchor_proxy=statistics.mean(x['reference_anchor_proxy'] or 0 for x in xs),judge_dev_acc=acc))
    best=max(x['rate'] for x in candidates);winner=max((x for x in candidates if x['rate']>=best-.02),key=lambda x:(x['anchor_proxy'],x['judge_dev_acc'],x['rate']))['v']
    save(RUN/'interface_selection.json',dict(winner=winner,candidates=candidates,common_threshold=.80,dev_states=sorted(DEV),expert_review=None));return winner
def enum_plan(big,v):
    options={'predicate':'increases decreases compares predicts detects recommends describes other unknown','canonical_relation':ENUM['relation'],'outcome_definition':'primary secondary composite unspecified other unknown','study_setting':'inpatient outpatient community laboratory mixed other unknown','negation_or_qualification':'negated conditional uncertain affirmed other unknown','scope':'population intervention comparator dosage time outcome setting multiple other unknown','applicability_constraints':'population intervention comparator dosage time outcome setting multiple other unknown','study_design':ENUM['study_design'],'time_scope':'baseline during_treatment follow_up multiple unspecified other unknown','measurement_type':ENUM['measurement_type']}
    xs=[extract_metrics(m,v,'.80',DEVE) for m in ['8B',big]]
    counts=collections.Counter()
    for x in xs:counts.update(x['field_errors'])
    selected={f:options[f].split() for f,n in counts.most_common() if n and f in options and f in fields(v) and f not in ENUM}
    # Keep medical values in anchored original text. Numeric lengths describe, never trim.
    save(RUN/'enum_plan.json',dict(enums=selected,dev_failure_counts=counts,dev_diagnostics=xs,
        length_policy='P75/P80 describe completed field values; incomplete JSON is censored. Never truncate a quote or medical condition.'))
    return selected
