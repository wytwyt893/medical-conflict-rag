"""Per-field audit companion. Medical correctness remains unverified."""
from diagnostics import *
from pipeline import FIELDS, A
def decisions(refs,records,threshold):
    for g in refs:
        record=records[g["evidence_id"]]
        ps=[(j,p) for j,p in enumerate(record["audited"]) if p["retained"]]
        gs=g["claims"];edges,_=align(gs,[p for j,p in ps],threshold)
        for i,k in edges:
            j,p=ps[k];c=gs[i];equal_fields,whole=semantic(c,p)
            for f in FIELDS:
                a,b=value(c,f),value(p,f)
                gs0=A.state(c,f); ps0=A.state(p,f)
                if gs0==ps0=="not_applicable":state="not_applicable"
                elif gs0==ps0 and a is None and b is None:state="uncertain"
                elif equal_fields[f]:state="correct"
                elif whole and f in ("predicate","object"):state="partial"
                elif f in ("statement_type","polarity","effect_direction","statistical_status") and a is not None and b is not None:state="incorrect"
                else:state="uncertain"
                gsp=c.get('source_span',{}).get(f,{})
                psp=p.get('source_span',{}).get(f,{})
                def positions(s):
                    items=s.get('candidates',[]) if isinstance(s,dict) else []
                    return {(x.get('start'),x.get('end')) for x in items if isinstance(x,dict) and isinstance(x.get('start'),int)}
                anchored=bool(positions(gsp)&positions(psp))
                yield dict(evidence_id=g["evidence_id"],gold_index=i,raw_claim_index=j,field=f,reference=a,prediction=b,
                           reference_state=gs0,predicted_state=ps0,proxy_decision=state,
                           shared_reference_offset=anchored,semantic_entailment="not_human_verified")

