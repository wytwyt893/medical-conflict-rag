"""Compact Relation V1.0. CPU owns identity, provenance and the role indexes."""
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
S1=ROOT.parent/'compact_v22_heldout240_20261210_01'
SOURCE=ROOT.parent/'compact_v22_synthetic/data/gold/standard_claims.jsonl'
def read(p):return json.loads(p.read_text())
def dump(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def lines(p):return [json.loads(x) for x in p.read_text().splitlines() if x]
def jsonl(p,rows):p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
FIELDS=list(read(S1/'configs/schema_v22.json')['semantic_fields'])
COMP='direct conditional uncertain incomparable'.split()
LABEL='agreement opposition null_difference degree_difference modality_difference proposition_incompatibility different_proposition uncertain'.split()
STATUS='different partial_overlap missing uncertain'.split()
TRIGGER=set(LABEL[1:6])
def obj(props):return dict(type='object',properties=props,required=list(props),additionalProperties=False)
def enum(seq):return dict(type='string',enum=list(seq))
def arr(item,n=0,unique=False):return dict(type='array',items=item,minItems=n,uniqueItems=unique)
STR=dict(type='string',minLength=1)
D=obj(dict(field=enum(FIELDS),comparison_status=enum(STATUS),difference_detail=STR))
B=obj(dict(claim_id=STR,fields=arr(enum(FIELDS),1,True)))
REL=obj(dict(claim_a_id=STR,claim_b_id=STR,comparability=enum(COMP),conclusion_relations=arr(enum(LABEL),1,True),differences=arr(D),relation_basis=arr(B)))
SCHEMA=obj({'relations':arr(REL)})
def cmpkey(a,b):return tuple(sorted((a,b)))
def rid(k):return 'R/'+ '/'.join(k)
def candidates(claims):
    return [cmpkey(a,b) for a,b in combinations(sorted(claims),2) if claims[a]['evidence_id']!=claims[b]['evidence_id']]
def conflict(r):
    labels=set(r['conclusion_relations'])
    return r['comparability']!='incomparable' and 'different_proposition' not in labels and bool(labels&TRIGGER)
def schema_errors(x,s,path=''):
    t=s['type']
    if t=='object':
        if not isinstance(x,dict):return [path+'.type']
        return [path+'.keys']*(set(x)!=set(s['required'])) + [e for k in s['required'] if k in x for e in schema_errors(x[k],s['properties'][k],path+'.'+k)]
    if t=='array':
        if not isinstance(x,list):return [path+'.type']
        return ([path+'.length'] if len(x)<s['minItems'] else [])+([path+'.duplicate'] if s['uniqueItems'] and len({json.dumps(v,sort_keys=True) for v in x})!=len(x) else [])+[e for i,v in enumerate(x) for e in schema_errors(v,s['items'],f'{path}[{i}]')]
    return [path+'.value'] if not isinstance(x,str) or not x.strip() or ('enum' in s and x not in s['enum']) else []
def locate(claim,f):
    return claim['source_span'].get(f,{}).get('candidates',[])
def validate_rel(r,claims,allowed):
    errors=schema_errors(r,REL)
    if errors:return errors
    a,b=r['claim_a_id'],r['claim_b_id']
    if a not in claims or b not in claims or a==b:return ['endpoint']
    if claims[a]['evidence_id']==claims[b]['evidence_id']:return ['same_evidence']
    if cmpkey(a,b) not in allowed:return ['foreign_candidate']
    if {'agreement','opposition'}<=set(r['conclusion_relations']):errors.append('contradictory_direction')
    for row in r['relation_basis']:
        c=row['claim_id']
        if c not in (a,b):errors.append('foreign_basis')
        elif any(f not in claims[c]['fields'] for f in row['fields']):errors.append('unknown_field')
    return errors
def materialize(r,claims):
    a,b=r['claim_a_id'],r['claim_b_id']
    return {**r,'relation_id':rid(cmpkey(a,b)),'differences':[
        {**d,'claim_a_value':claims[a]['fields'][d['field']],'claim_b_value':claims[b]['fields'][d['field']]} for d in r['differences']]}
def roles(claims,edges):
    incident=defaultdict(list);context=defaultdict(list);byrel={}
    for r in edges:
        if not conflict(r):continue
        a,b=r['claim_a_id'],r['claim_b_id'];idx=r['relation_id']
        byrel[idx]={}
        for c in (a,b):
            incident[c].append(idx)
            siblings=sorted(x for x,h in claims.items() if x!=c and h['evidence_id']==claims[c]['evidence_id'])
            byrel[idx][c]=siblings
            for x in siblings:context[x].append(idx)
    return {k:dict(relation_role='conflict' if incident[k] else 'same_evidence_context' if context[k] else 'other',
                   conflict_relation_ids=sorted(incident[k]),context_relation_ids=sorted(context[k])) for k in claims},byrel
def finalize(claims,raw,allowed,*,conflict_only=False):
    import time
    start=time.perf_counter();edges=[];errors=[];seen=set();support={}
    for i,r in enumerate(raw):
        err=validate_rel(r,claims,allowed)
        if not err:
            key=cmpkey(r['claim_a_id'],r['claim_b_id'])
            if key in seen:err=['duplicate_pair']
            else:
                seen.add(key);q=materialize(r,claims);edges.append(q)
                support[q['relation_id']]=[{**b,'source_span':{f:locate(claims[b['claim_id']],f) for f in b['fields']}} for b in r['relation_basis']]
        if err:errors.append(dict(index=i,errors=err))
    role,context=roles(claims,edges)
    deferred=sorted(k for k,v in role.items()
                    if v['relation_role']=='other')
    if conflict_only:
        edges=[r for r in edges if conflict(r)]
        support={r['relation_id']:support[r['relation_id']]
                 for r in edges}
    return dict(relations=edges,claims=claims,claim_roles=role,same_evidence_context=context,basis_lookup=support,deferred_candidate_ids=deferred,
                judge_interface=dict(used_claim_ids=None,unused_claim_ids=None),errors=errors,postprocess_seconds=time.perf_counter()-start)
