"""Build deterministic anchor-bound Oracle input, separate from complete relation annotations."""
from protocol import *
from fixtures import EXTRA,LABELS
import re
from collections import Counter
from itertools import product
MATRIX=read(S1/'configs/field_matrix_v1.json')['fields']
GROUPS=[{'reduced','lowered'},{'means','is defined as'},
        {'ELISA','enzyme-linked immunosorbent assay'},{'10 mg/day','0.010 g/day'}]
def equiv(a,b):return a==b or any(a in g and b in g for g in GROUPS)
def render(f):
    pieces=[f['subject'],f['predicate'],f['object']]
    if f['predicate']=='may be considered':pieces=[f['subject'],'states that',f['object'],f['predicate']]
    for k,tag in [('population','population'),('restriction','scope'),('comparator','comparator'),('quantitative_result','estimate')]:
        if f.get(k) and f[k] not in ' '.join(pieces):pieces+=['; '+tag+':',f[k]]
    if 'statistical_status' in f:pieces+=['; statistical finding:',f['statistical_status']]
    return ' '.join(pieces)+'.'
def make(eid,specs,doc):
    sentences=list(map(render,specs));text=' '.join(sentences);claims=[];offset=0
    for i,(f,s) in enumerate(zip(specs,sentences),1):
        fs={};spans={}
        for k in FIELDS:
            v=f.get(k)
            state='observed' if v is not None else ('not_applicable' if MATRIX[k][f['statement_type']]=='N' else 'not_reported')
            fs[k]=dict(state=state,value=v)
            if v is None:continue
            q=f['predicate'] if k in ('effect_direction','polarity','statement_type') else str(v)
            if k=='statistical_status':start=s.rindex(q)
            else:start=s.index(q)
            a=offset+start
            spans[k]={'status':'candidate_offsets','candidates':[dict(quote=q,start=a,end=a+len(q))]}
        claims.append(dict(claim_id=f'{eid}_C{i:02}',evidence_id=eid,document_id=doc,chunk_id=eid+'_chunk',fields=fs,source_span=spans))
        offset+=len(s)+1
    return dict(evidence_id=eid,chunk_id=eid+'_chunk',document_id=doc,evidence=text,claims=claims)
def diff(a,b,k):
    x,y=a['fields'][k],b['fields'][k];s,t=x['state'],y['state'];v,w=x['value'],y['value']
    if s==t and equiv(v,w):return None
    empty={'not_reported','not_applicable'}
    if s in empty and t in empty and v is None and w is None:
        return None
    if 'uncertain' in (s,t):status='uncertain'
    elif s!='observed' or t!='observed':status='missing'
    else:
        status='different'
        if k in ('population','restriction') and any('60 to 70 years' in str(z) for z in (v,w)):status='partial_overlap'
        if k=='quantitative_result' and '; p =' in str(v) and '; p =' in str(w) and v.split(';')[0]==w.split(';')[0]:status='partial_overlap'
        if k=='object' and all('randomized controlled design' in str(z) for z in (v,w)):status='partial_overlap'
        if k in ('object','quantitative_result') and all('at least ' in str(z) for z in (v,w)):status='partial_overlap'
    def show(r):return str(r['value']) if r['state']=='observed' else r['state']
    return dict(field=k,comparison_status=status,difference_detail=f"A: {show(x)}; B: {show(y)}")
def build():
    blind=[];gold=[];hist=lines(SOURCE)
    labels=dict(zip('aongmifu',['agreement','opposition','null_difference','degree_difference','modality_difference','proposition_incompatibility','different_proposition','uncertain']))
    # Historical and two additional Evidence keep their separate provenance; one shares a document.
    for j,h in enumerate(hist,1):
        group=h['evidence_id']; base={k:h[k] for k in ('evidence_id','document_id','chunk_id','evidence','claims')}
        ev=[base,make(group+'B',EXTRA[j][0],base['document_id']),make(group+'C',EXTRA[j][1],group+'_companion')]
        claims={c['claim_id']:c for e in ev for c in e['claims']}
        pairs=[]; positives=[]
        for (left,right),marks in zip(combinations(ev,2),LABELS[j]):
            cross=list(product(left['claims'],right['claims']));codes=marks.split()
            assert len(cross)==len(codes),(group,marks)
            for (a,b),code in zip(cross,codes):
                # Keep endpoints in blind-plan lexicographic order, including values and descriptions.
                a,b=sorted((a,b),key=lambda c:c['claim_id'])
                differences=[d for k in FIELDS if (d:=diff(a,b,k))]
                basis=[]
                for c in (a,b):
                    fields=[k for k in FIELDS if locate(c,k) and (k in ('subject','predicate','object') or any(d['field']==k for d in differences))]
                    basis.append(dict(claim_id=c['claim_id'],fields=fields))
                r=dict(claim_a_id=a['claim_id'],claim_b_id=b['claim_id'],comparability=dict(d='direct',c='conditional',u='uncertain',x='incomparable')[code[0]],
                       conclusion_relations=[labels[x] for x in code[1:]],differences=differences,relation_basis=basis)
                # Positive reference comes directly from the manually authored fixture codes.
                pos=code[0]!='x' and 'f' not in code[1:] and any(ch in code[1:] for ch in 'ongmi')
                if pos:positives.append(rid(cmpkey(a['claim_id'],b['claim_id'])))
                pairs.append(materialize(r,claims))
        blind.append(dict(topic=group,evidence=ev))
        gold.append(dict(topic=group,relations=pairs,positive_ids=positives))
    return blind,gold
if __name__=='__main__':
    b,g=build();jsonl(ROOT/'data/oracle_blind.jsonl',b);jsonl(ROOT/'data/gold_relations.jsonl',g)
    dump(ROOT/'configs/wire_schema_v1.0.json',SCHEMA)
    import copy
    final=copy.deepcopy(REL)
    final['properties']['relation_id']=STR;final['required'].append('relation_id')
    state=obj(dict(state=enum(['observed','uncertain','not_reported','not_applicable','extraction_failed','undeclared']),value={'type':['string','number','null']}))
    ds=final['properties']['differences']['items']
    for key in ('claim_a_value','claim_b_value'):ds['properties'][key]=state;ds['required'].append(key)
    dump(ROOT/'configs/relation_schema_v1.0.json',final)
    dump(ROOT/'configs/rules_v1.0.json',dict(version='1.0', comparability=COMP,conclusions=LABEL,difference_status=STATUS,fields=FIELDS,trigger_labels=sorted(TRIGGER),
         exclusions=['incomparable','different_proposition'],mutually_exclusive=[['agreement','opposition']],candidate_scope='all unordered cross-Evidence pairs within topic; including same document',roles=['conflict','same_evidence_context','other'],role_precedence='direct endpoint first; retain all context indexes even for direct endpoints',judge_placeholders=['used_claim_ids','unused_claim_ids'],management='relation_id claim_a_id claim_b_id relation_role conflict_relation_ids context_relation_ids same_evidence_context deferred_candidate_ids'.split()))
    # This storage schema describes the CPU envelope, not extra fields for the model.
    claims_index={'type':'object','additionalProperties':{'type':'object'}}
    strings={'type':'array','items':STR,'uniqueItems':True}
    role_schema=obj({'relation_role':enum(['conflict','same_evidence_context','other']),'conflict_relation_ids':strings,'context_relation_ids':strings})
    registry={'type':'object','additionalProperties':role_schema}
    ctx={'type':'object','additionalProperties':{'type':'object','additionalProperties':strings}}
    envelope=obj(dict(relations={'type':'array','items':final},claims=claims_index,claim_roles=registry,same_evidence_context=ctx,
         basis_lookup={'type':'object'},deferred_candidate_ids=strings,judge_interface=obj({k:{'type':['array','null'],'items':STR} for k in ('used_claim_ids','unused_claim_ids')}),
         errors={'type':'array'},postprocess_seconds={'type':'number','minimum':0}))
    dump(ROOT/'configs/cpu_envelope_v1.0.json',envelope)
