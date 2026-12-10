"""Offline only. Annotation decisions belong to an exact prediction/reference unit."""
from protocol import *
from collections import Counter
from itertools import chain
import argparse
def ratio(n,d):return dict(n=n,d=d,value=n/d if d else None)
def pr(tp,n,g):return dict(precision=ratio(tp,n),recall=ratio(tp,g),f1=ratio(2*tp,n+g))
def pair(r):return cmpkey(r['claim_a_id'],r['claim_b_id'])
def basis(r):return sorted({(b['claim_id'],f) for b in r['relation_basis'] for f in b['fields']})
def match(edges,n):
    assigned={}
    def add(i,visited):
        for j in edges.get(i,[]):
            if j in visited:continue
            visited.add(j)
            if j not in assigned or add(assigned[j],visited):
                assigned[j]=i;return True
        return False
    for i in range(n):add(i,set())
    return len(assigned)
def semantic_units(pred,gold,prefix,votes,eligible,same,pending):
    yes=defaultdict(list);maybe=defaultdict(list);proxy=defaultdict(list)
    for i,p in enumerate(pred):
        for j,g in enumerate(gold):
            if not eligible(p,g):continue
            key=f'{prefix}/{i}/{j}'
            v=votes.get(key)
            if v is not None and type(v) is not bool:raise ValueError('review must be true, false or absent')
            if pending is not None and v is None:pending.append(dict(key=key,predicted=p,reference=g))
            if v is True:yes[i].append(j)
            if v is not False:maybe[i].append(j)
            if same(p,g):proxy[i].append(j)
    return tuple(match(e,len(pred)) for e in (yes,maybe,proxy))
def canonical(d,rev):
    return (d['field'],d['comparison_status'],json.dumps(d['claim_b_value' if rev else 'claim_a_value'],sort_keys=True),json.dumps(d['claim_a_value' if rev else 'claim_b_value'],sort_keys=True))
def cmp_relation(r,g,topic,votes,pending):
    c=Counter();a,b=set(r['conclusion_relations']),set(g['conclusion_relations'])
    c.update(aligned=1,comp=r['comparability']==g['comparability'],labels=len(a&b),exact=a==b)
    rev=r['claim_a_id']!=g['claim_a_id']; ds=r['differences'];gs=g['differences']
    pf={x['field'] for x in ds};gf={x['field'] for x in gs};c['dimension_tp']=len(pf&gf)
    for field in pf&gf:
        xs=[x for x in ds if x['field']==field];ys=[y for y in gs if y['field']==field]
        c['diff_paired']+=max(len(xs),len(ys))
        for k in ('state','values'):
            def equals(x,y):
                u,v=canonical(x,rev),canonical(y,False)
                return u[1]==v[1] if k=='state' else u[2:]==v[2:]
            c[k]+=match({i:[j for j,y in enumerate(ys) if equals(x,y)] for i,x in enumerate(xs)},len(xs))
    idx=topic+'/'+rid(pair(r))
    lower,upper,proxy=semantic_units(ds,gs,idx+'/description',votes,lambda x,y:canonical(x,rev)==canonical(y,False),
        lambda x,y:not rev and x['difference_detail'].strip()==y['difference_detail'].strip(),None)
    dl,du,dp=semantic_units(ds,gs,idx+'/description',votes,lambda x,y:x['field']==y['field'],
        lambda x,y:not rev and x['difference_detail'].strip()==y['difference_detail'].strip(),pending)
    # Compare support units from the same endpoint. Reviewers may accept an equivalent cited field.
    bs,bg=basis(r),basis(g)
    sl,su,sp=semantic_units(bs,bg,idx+'/basis',votes,lambda x,y:x[0]==y[0],lambda x,y:x==y,pending)
    c.update(diff_lo=lower,diff_hi=upper,diff_proxy=proxy,desc_lo=dl,desc_hi=du,desc_proxy=dp,support_lo=sl,support_hi=su,support_proxy=sp)
    both=c['comp'] and a==b
    for key,d,s in [('lo',lower,sl),('hi',upper,su),('proxy',proxy,sp)]:
        c['whole_'+key]=int(bool(both and d==len(gs)==len(ds) and s==len(bg)==len(bs)))
    return c
def totals(rs,k):
    return {k+'rels':len(rs),k+'labels':sum(len(set(r['conclusion_relations']))for r in rs),
            k+'dim':sum(len({d['field'] for d in r['differences']})for r in rs),
            k+'diff':sum(len(r['differences'])for r in rs),k+'basis':sum(len(basis(r)) for r in rs)}
def bounds(lo,hi,p,g,proxy):
    return dict(confirmed=pr(lo,p,g) if lo==hi else None,lower=pr(lo,p,g),upper=pr(hi,p,g),reference_proxy=pr(proxy,p,g))
def ratio_bounds(lo,hi,d,proxy):
    return dict(confirmed=ratio(lo,d) if lo==hi else None,lower=ratio(lo,d),upper=ratio(hi,d),reference_proxy=ratio(proxy,d))
def build_l3(c,conf):
    def r(a,b):return ratio(c[a],c[b])
    macro=[2*conf[t,t]/n for t in COMP if (n:=sum(v*((i==t)+(j==t)) for (i,j),v in conf.items()))]
    l3={'Comparability Accuracy':r('comp','aligned'),'Comparability Macro-F1':sum(macro)/len(macro) if macro else None,
        'Conclusion Relations':pr(c['labels'],c['plabels'],c['glabels']),'Conclusion Exact Match':r('exact','aligned'),
        'Difference Dimension':pr(c['dimension_tp'],c['pdim'],c['gdim']),'Difference State Accuracy':r('state','diff_paired'),
        'Field Value Consistency':r('values','diff_paired'),'Description Semantic Accuracy':ratio_bounds(c['desc_lo'],c['desc_hi'],c['diff_paired'],c['desc_proxy']),
        'Strict Difference':bounds(c['diff_lo'],c['diff_hi'],c['pdiff'],c['gdiff'],c['diff_proxy']),
        'Basis Reference Validity':r('basis_ok','basis_refs'),'Basis Semantic Support':ratio_bounds(c['support_lo'],c['support_hi'],c['pbasis'],c['support_proxy']),
        'Strict Relation':bounds(c['whole_lo'],c['whole_hi'],c['prels'],c['grels'],c['whole_proxy'])}
    # Each comparable classification, label, difference record and field support unit carries weight 1.
    terms=[c['comp']+c['labels']+c['diff_'+tag]+c['support_'+tag] for tag in ('lo','hi','proxy')]
    denom=lambda s:sum(c[s+k] for k in ('rels','labels','diff','basis'))
    l3['Field Micro']=bounds(terms[0],terms[1],denom('p'),denom('g'),terms[2])
    return l3

def evaluate(blind,gold,receipts,votes=None):
    votes=votes or {};cnt=Counter();conf=Counter();pcnt=Counter();pconf=Counter();pending=[];timings=[];errors=[]
    if len({x['topic']for x in gold})!=len(gold) or set(x['topic']for x in blind)!=set(x['topic']for x in gold):raise ValueError('topic scope')
    wanted=set()
    for bx,gx in zip(blind,gold):
        t=bx['topic'];assert t==gx['topic']
        cs={c['claim_id']:c for e in bx['evidence'] for c in e['claims']}
        candidates_set=set(candidates(cs)); raw=[];all_answered=True
        seen_endpoints=set(); matched_ids=set(); positive_predictions=set(); positive_matched=set(); input_claims=set()
        G={pair(r):r for r in gx['relations']};assert set(G)==candidates_set
        pos={k for k,v in G.items() if v['relation_id'] in gx['positive_ids']}
        cnt.update(groups=1,evidence=len(bx['evidence']),claims=len(cs),pairs=len(G),cand=len(candidates_set),cand_pos=len(candidates_set&pos),gold_pos=len(pos))
        groupseconds=0
        for k in sorted(candidates_set):
            task=rid(k);wanted.add(task);rec=receipts.get(task)
            if rec is None:all_answered=False;continue
            cnt['calls']+=1;input_claims.update(k)
            cnt['tokens_in']+=rec.get('input_tokens',0);cnt['tokens_out']+=rec.get('output_tokens',0)
            groupseconds+=rec.get('seconds',0);cnt['trunc']+=rec.get('finish_reason')=='length'
            timings.append(rec)
            try:
                h=json.loads(rec['raw_text'])
                if type(h)!=dict or set(h)!={'relations'} or type(h['relations'])!=list:raise ValueError('envelope')
            except (ValueError,TypeError):errors.append([task,'parse/envelope']);continue
            cnt['json']+=1
            for z in h['relations']:
                cnt['emitted']+=1
                d=z if isinstance(z,dict) else {}
                cnt['decl']+=sum(f in d for f in REL['required'])
                cnt['coredecl']+=sum(f in d for f in ('comparability','conclusion_relations','differences','relation_basis'))
                cnt['complete']+=sum(f in d and not schema_errors(d[f],s) for f,s in REL['properties'].items())
                labels=d.get('conclusion_relations')
                dif=d.get('differences')
                enums=[(d.get('comparability'),COMP)]+[(u,LABEL)for u in (labels if isinstance(labels,list) and labels else [None])]
                if isinstance(dif,list):
                    for delta in dif:
                        delta=delta if isinstance(delta,dict) else {}
                        enums.extend([(delta.get('field'),FIELDS),(delta.get('comparison_status'),STATUS)])
                cnt['enums']+=len(enums);cnt['enum_ok']+=sum(v in options for v,options in enums)
                a,b=d.get('claim_a_id'),d.get('claim_b_id')
                known=isinstance(a,str) and isinstance(b,str) and a in cs and b in cs
                cnt['cross']+=bool(known and cs[a]['evidence_id']!=cs[b]['evidence_id'])
                cnt['ref_n']+=2;cnt['ref_ok']+=int(known and cmpkey(a,b)==k)*2
                if isinstance(a,str) and isinstance(b,str):
                    returned=cmpkey(a,b)
                    cnt['dup']+=returned in seen_endpoints
                    seen_endpoints.add(returned)
                    same_task=known and returned==k
                    if same_task:matched_ids.add(k)
                    if (d.get('comparability') in COMP and isinstance(labels,list) and labels and
                            all(isinstance(q,str) and q in LABEL for q in labels) and
                            not {'agreement','opposition'}<=set(labels) and conflict(d)):
                        positive_predictions.add(returned)
                        if same_task and k in pos:positive_matched.add(k)
                else:
                    # A record without usable endpoint IDs has no matching identity.
                    seen_endpoints.add(('invalid',task,str(cnt['emitted'])))
                for x in d.get('relation_basis',[]) if isinstance(d.get('relation_basis'),list) else []:
                    fields=x.get('fields') if isinstance(x,dict) else None
                    for f in fields if isinstance(fields,list) and fields else [None]:
                        c=x.get('claim_id') if isinstance(x,dict) else None
                        ok=isinstance(c,str) and c in k and isinstance(f,str) and f in cs[c]['fields']
                        cnt['basis_refs']+=1;cnt['basis_ok']+=ok
                bad=validate_rel(z,cs,{k})
                if bad:errors.append([task,bad])
                else:raw.append(z)
        cnt['seen_claims']+=len(input_claims);cnt['seen_evidence']+=len({cs[k]['evidence_id'] for k in input_claims})
        result=finalize(cs,raw,candidates_set);errors.extend(result['errors'])
        cnt['post']+=result['postprocess_seconds'];cnt['sec']+=groupseconds
        if all_answered:cnt['complete_groups']+=1;cnt['complete_group_sec']+=groupseconds
        P={pair(r):r for r in result['relations']};pred_pos={k for k,r in P.items() if conflict(r)}
        cnt.update(pos_pred=len(positive_predictions),pos_tp=len(positive_matched),id_pred=len(seen_endpoints),id_tp=len(matched_ids),count_pos=int(all_answered and len(pos)==len(positive_predictions)),count_all=int(all_answered and len(seen_endpoints)==len(G)))
        cnt.update(
            accepted_pos_pred=len(pred_pos),
            accepted_pos_tp=len(pred_pos & pos),
            accepted_count_pos=int(
                all_answered and len(pred_pos)==len(pos)))
        expected_context={};expected_incident=defaultdict(set);expected_siblings=defaultdict(set)
        for a,b in pos:
            edge=rid((a,b));expected_context[edge]={}
            for c in (a,b):
                expected_incident[c].add(edge)
                sib=sorted(k for k,v in cs.items() if k!=c and v['evidence_id']==cs[c]['evidence_id'])
                expected_context[edge][c]=sib
                for k in sib:expected_siblings[k].add(edge)
        for c in cs:
            expected='conflict' if expected_incident[c] else 'same_evidence_context' if expected_siblings[c] else 'other'
            cnt['role_ok']+=result['claim_roles'][c]['relation_role']==expected
        context_keys=set(expected_context)|set(result['same_evidence_context'])
        for edge in context_keys:
            for c in set(expected_context.get(edge,{}))|set(result['same_evidence_context'].get(edge,{})):
                cnt['context_n']+=1;cnt['context_ok']+=expected_context.get(edge,{}).get(c)==result['same_evidence_context'].get(edge,{}).get(c)
        actual_edges={rid(k):k for k in pred_pos}
        actual_context={}
        for edge,(a,b) in actual_edges.items():
            actual_context[edge]={
                endpoint:sorted(
                    x for x,v in cs.items()
                    if x!=endpoint and
                    v['evidence_id']==cs[endpoint]['evidence_id'])
                for endpoint in (a,b)}
        for cid in cs:
            inc=sorted(e for e,k in actual_edges.items() if cid in k)
            ctx=sorted(e for e,m in actual_context.items()
                       if any(cid in v for v in m.values()))
            expected=dict(
                relation_role='conflict' if inc else
                'same_evidence_context' if ctx else 'other',
                conflict_relation_ids=inc,
                context_relation_ids=ctx)
            cnt['role_valid']+=result['claim_roles'][cid]==expected
        for edge in set(actual_context)|set(result['same_evidence_context']):
            expected=actual_context.get(edge)
            actual=result['same_evidence_context'].get(edge)
            cnt['ctx_valid_n']+=1
            cnt['ctx_valid']+=expected==actual
        cnt.update(totals(list(P.values()),'p'));cnt.update(totals(list(G.values()),'g'))
        pcnt.update(totals([P[k] for k in pred_pos],'p'))
        pcnt.update(totals([G[k] for k in pos],'g'))
        for k in pred_pos & pos:
            pcnt.update(cmp_relation(P[k],G[k],t,votes,None))
            pconf[G[k]['comparability'],P[k]['comparability']]+=1
        for k in P.keys()&G.keys():
            cnt.update(cmp_relation(P[k],G[k],t,votes,pending))
            conf[G[k]['comparability'],P[k]['comparability']]+=1
    if set(receipts)-wanted:raise ValueError('unplanned task in receipt set')
    c=cnt
    def r(a,b):return ratio(c[a],c[b])
    l1={'JSON Parse Rate':r('json','calls'),'Input Coverage':r('calls','pairs'),'Evidence Input Coverage':r('seen_evidence','evidence'),'Claim Input Coverage':r('seen_claims','claims'),'Field Declaration':ratio(c['decl'],6*c['emitted']),
        'Required Declaration':ratio(c['coredecl'],4*c['emitted']),'Required Completeness':ratio(c['complete'],6*c['emitted']),
        'Enum Validity':r('enum_ok','enums'),'Reference Validity':ratio(c['ref_ok']+c['basis_ok'],c['ref_n']+c['basis_refs']),
        'Duplicate Relation Rate':r('dup','emitted'),'Cross-Evidence Validity':r('cross','emitted'),'Claim Role Accuracy':r('role_ok','claims'),'Context Association Accuracy':r('context_ok','context_n')}
    l1['Gold Role Accuracy']=l1['Claim Role Accuracy']
    l1['Gold Context Accuracy']=l1['Context Association Accuracy']
    l1['Role Assignment Validity']=r('role_valid','claims')
    l1['Context Index Validity']=ratio(
        c['ctx_valid'],c['ctx_valid_n']) if c['ctx_valid_n'] else ratio(1,1)
    l2={'Gold/Predicted (positive)': [c['gold_pos'],c['pos_pred']],'Count Accuracy':r('count_pos','groups'),'Identity':pr(c['pos_tp'],c['pos_pred'],c['gold_pos']),
        'Candidate Recall':r('cand_pos','gold_pos'),'All Pair Coverage':r('cand','pairs'),'All Annotated Pair Identity':pr(c['id_tp'],c['id_pred'],c['grels']),
        'All Pair Count Accuracy':r('count_all','groups'),'All Gold/Predicted':[c['grels'],c['id_pred']]}
    l2['Raw Positive Identity']=l2['Identity']
    l2['Accepted Positive Identity']=pr(
        c['accepted_pos_tp'],c['accepted_pos_pred'],c['gold_pos'])
    l2['Accepted Count Accuracy']=r(
        'accepted_count_pos','groups')
    l3=build_l3(c,conf)
    positive_l3=build_l3(pcnt,pconf)
    E={k:c[k] for k in ('groups','evidence','claims','pairs','cand','calls')}
    E.update(generation_seconds=c['sec'],mean_pair_seconds=r('sec','calls')['value'],mean_complete_group_seconds=r('complete_group_sec','complete_groups')['value'],
        input_tokens=c['tokens_in'],output_tokens=c['tokens_out'],peak_allocated_GiB=max((r['peak_GiB'] for r in timings if 'peak_GiB'in r),default=None),
        peak_reserved_GiB=max((r['peak_reserved_GiB'] for r in timings if 'peak_reserved_GiB'in r),default=None),
        truncation_rate=r('trunc','calls'),postprocess_seconds=c['post'])
    gates={'JSON':(l1['JSON Parse Rate'],.95),'coverage':(l1['Input Coverage'],.95),'required_declaration':(l1['Required Declaration'],.95),
           'enums':(l1['Enum Validity'],1),'cross':(l1['Cross-Evidence Validity'],1),'roles':(l1['Role Assignment Validity'],1),
           'context':(l1['Context Index Validity'],1),'candidate_recall':(l2['Candidate Recall'],1),'identity':(l2['Identity']['f1'],.8),
           'field_micro':((l3['Field Micro']['confirmed'] or {}).get('f1'),.8),'conclusion':(l3['Conclusion Relations']['f1'],.8),
           'differences':(l3['Difference Dimension']['f1'],.8),'comparability':(l3['Comparability Accuracy'],.85)}
    verdict={k:None if x is None or x['value'] is None else x['value']>=v for k,(x,v) in gates.items()}
    verdict['no_truncation']=None if not c['calls'] else c['trunc']==0
    return dict(L1=l1,L2=l2,L3=l3,L3_positive_only=positive_l3,E=E,gates=verdict,errors=errors),pending

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model',choices=['8B','27B']);ap.add_argument('--review',type=Path);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    manifest=ROOT/'configs/smoke_manifest.json'
    for f,h in read(manifest)['hashes'].items():
        if digest(ROOT/f)!=h:raise ValueError('frozen artifact changed: '+f)
    blind=lines(ROOT/'data/oracle_blind.jsonl');gold=lines(ROOT/'data/gold_relations.jsonl')
    files=sorted((ROOT/'outputs'/a.model).glob('R__*.json'))
    if not files:raise ValueError('no actual model outputs; no score')
    records={};hashes={}
    for f in files:
        r=read(f);k=r['pair_id']
        if k in records or r['model']!=a.model or r['manifest_sha256']!=digest(manifest):raise ValueError('duplicate/foreign output')
        records[k]=r;hashes[k]=digest(f)
    rev=read(a.review) if a.review else {}
    if a.review and (rev.get('raw_hashes')!=hashes or not rev.get('reviewer')):raise ValueError('review binding')
    metrics,pending=evaluate(blind,gold,records,rev.get('votes',{}))
    a.out.mkdir(parents=True,exist_ok=False)
    dump(a.out/'metrics.json',metrics);jsonl(a.out/'pending.jsonl',pending)
    dump(a.out/'review_template.json',dict(reviewer=None,raw_hashes=hashes,votes={}))
    # Publish the CPU-owned relations, source links, every claim and all role indexes.
    for group in blind:
        cs={c['claim_id']:c for e in group['evidence']for c in e['claims']};raw=[]
        for k in candidates(cs):
            if rid(k) not in records:continue
            try:h=json.loads(records[rid(k)]['raw_text'])
            except ValueError:continue
            if isinstance(h,dict) and set(h)=={'relations'} and isinstance(h['relations'],list):
                raw.extend(r for r in h['relations'] if not validate_rel(r,cs,{k}))
        dump(a.out/(group['topic']+'.json'),finalize(cs,raw,set(candidates(cs)),conflict_only=True))
if __name__=='__main__':main()
