"""Evidence-level attribution of proxy changes; never imported by model workers."""
from collections import Counter
from evaluation import align, semantic, sign, value, R
def classify(refs, records, threshold):
    events=[]
    def event(eid,j,kind,f=None,status="incorrect",detail=None):
        events.append(dict(evidence_id=eid,claim_index=j,kind=kind,field=f,status=status,detail=detail))
    for g in refs:
        eid=g["evidence_id"];r=records[eid]
        ps=[p for p in r['audited'] if p['retained']];gs=g['claims']
        edges,amb=align(gs,ps,threshold)
        if len(ps)!=len(gs):event(eid,None,"count_deficit_proxy" if len(ps)<len(gs) else "count_excess_proxy",status="uncertain",detail=[len(gs),len(ps)])
        for i,j in edges:
            gold=gs[i];p=ps[j]
            gp,pp=value(gold,"polarity"),value(p,"polarity")
            if gp is not None and pp is not None and gp!=pp:
                event(eid,j,"wrong_polarity_direction" if sign(gp)!=sign(pp) else "wrong_polarity_strength","polarity",detail=[gp,pp])
            for f in ("population","restriction","comparator","quantitative_result"):
                gv,pv=value(gold,f),value(p,f)
                if gv is not None and pv is None:event(eid,j,"missing_"+f,f)
                if gv is None and pv is not None:event(eid,j,"extra_"+f+"_review",f,"uncertain")
            for f in ("predicate","polarity","effect_direction"):
                if gold['fields'][f]['state']=="uncertain" and p['fields'][f]['state']!="uncertain":
                    event(eid,j,"uncertainty_state_change",f)
        # Review label pertains to a measurement comparison, not adjudicated clinical truth.
    return events
def repair_effects(refs,commits,cut):
    gains=Counter();examples=[]
    for g in refs:
        eid=g['evidence_id']
        if eid not in commits:continue
        r=commits[eid];indices=[]
        for b in ('0','1'):
            ps=[p for p in r['variants'][b]['audited'] if p['retained']]
            gs=g['claims'];edges,_=align(gs,ps,cut)
            count=sum(sum(semantic(gs[i],ps[j])[0].values()) for i,j in edges)
            indices.append(count)
        diff=indices[1]-indices[0]
        key='gain' if diff>0 else 'loss' if diff<0 else 'unchanged'
        gains[key]+=1
        if diff:examples.append(dict(evidence_id=eid,before=indices[0],after=indices[1],changes=r['variants']['1']['events']))
    return dict(measure="count of matched reference fields under the frozen proxy",evidence_counts=gains,changed_evidence=examples)

