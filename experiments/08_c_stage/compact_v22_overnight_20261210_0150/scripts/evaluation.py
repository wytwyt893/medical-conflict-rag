"""Frozen deterministic proxies; no unrestricted paraphrase or clinical entailment grader."""
import copy
import re
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from pipeline import A, OLD, FIELDS, value
from util import ROOT, lines, save, read

R=A.B.ratio
def tokens(v):
    if v is None: return ()
    words=re.findall(r"[a-z]+|\d+(?:\.\d+)?|[%≤≥<>/=+-]",str(v).casefold())
    aliases={"decreased":"reduced","lowered":"reduced","raised":"increased","recommends":"recommend"}
    return tuple(aliases.get(w,w) for w in words if w not in {"a","an","the","does","did"})
def sim(x,y):
    a,b=tokens(x),tokens(y)
    if not a or not b: return 0.
    def jac(s,t): return len(s&t)/len(s|t) if s|t else 0
    return .75*jac(set(a),set(b))+.25*(jac(set(zip(a,a[1:])),set(zip(b,b[1:]))) if len(a)+len(b)>2 else a==b)
def quotes(c,f):
    return OLD.get_quotes(c.get("source_span",{}).get(f))
def identity(g,p):
    # Roles remain ordered, so swapping the intervention and outcome is penalised.
    parts=[(.32,sim(value(g,"subject"),value(p,"subject"))),(.28,sim(value(g,"object"),value(p,"object")))]
    relation=[value(x,"predicate") for x in (g,p)]
    parts.append((.12,sim(*relation)))
    for f in ("population","restriction","comparator"):
        if value(g,f) is not None or value(p,f) is not None: parts.append((.14,sim(value(g,f),value(p,f))))
    gs=set(q for f in A.CORE for q in quotes(g,f)); ps=set(q for f in A.CORE for q in quotes(p,f))
    if gs or ps: parts.append((.08,len(gs&ps)/len(gs|ps)))
    return sum(w*x for w,x in parts)/sum(w for w,_ in parts)

def calibrate():
    gs=[c for r in lines(ROOT/"data/dev_gold.jsonl") for c in r["claims"]]
    pos=[];neg=[]
    for g in gs:
        for field in ("predicate","population","object"):
            p=copy.deepcopy(g)
            p["fields"][field]={"state":"undeclared","value":None}
            p["source_span"].pop(field,None)
            pos.append(identity(g,p))
        for h in gs:
            if h is not g: neg.append(identity(g,h))
    cuts=sorted(set(pos+neg))
    def objective(t): return sum(x>=t for x in pos)/len(pos)+sum(x<t for x in neg)/len(neg)
    best=max(cuts,key=lambda t:(objective(t),t))
    save(ROOT/"configs/alignment.json",dict(threshold=best,positive=pos,negative=neg,
        method="Balanced sensitivity/specificity on dev-only constructed field-drop positives and distinct reference records as negative proxies; not human-calibrated."))
def align(gs,ps,threshold):
    if not gs or not ps: return [],0
    a=np.array([[identity(g,p) for p in ps] for g in gs])
    a[a<threshold]=0
    # Dummy rows/columns permit abstention. Reject links whose removal leaves an equally good assignment.
    def solve(matrix):
        i,j=linear_sum_assignment(-matrix)
        return [(x,y) for x,y in zip(i.tolist(),j.tolist()) if matrix[x,y]>0]
    edges=solve(a); total=sum(a[i,j] for i,j in edges)
    kept=[];amb=0
    for i,j in edges:
        alt=a.copy();alt[i,j]=0
        if abs(total-sum(alt[x,y] for x,y in solve(alt)))<1e-9: amb+=1
        else: kept.append((i,j))
    return kept,amb
def sign(v): return (v>5)-(v<5)
def equal(f,a,b):
    return a is not None and b is not None and bool(tokens(a)) and tokens(a)==tokens(b)
def semantic(g,p):
    fields={f:equal(f,value(g,f),value(p,f)) for f in FIELDS}
    gv,pv=value(g,"polarity"),value(p,"polarity")
    # Boundary and intensity preservation are assessed across fields, without excusing a reversed direction.
    def relation(c):
        words=list(tokens(" ".join(str(value(c,f) or "") for f in ("predicate","object"))))
        if value(c,"polarity") in (4,6) and "slightly" in words: words.remove("slightly")
        return words
    whole=relation(g)==relation(p) and all(fields[f] for f in FIELDS if f not in ("predicate","object") and value(g,f) is not None)
    whole=whole and not any(value(p,f) is not None and value(g,f) is None for f in FIELDS)
    return fields,whole
def evaluate(refs,records,cut):
    # Legacy uses the frozen protocol exactly for well-formed data. Malformed records retain their original inputs on disk.
    raw=[{k:r[k] for k in ("evidence_id","parse_ok","claims")} for r in records]
    legacy,_,_,base=A.evaluate(refs,raw)
    d=legacy['counts']; fmt=legacy['E0_format']; ret=legacy['E1_retention']; qual=legacy['E2_field_quality']
    metrics={"JSON Parse Rate":fmt['json_parse_rate'],"Evidence Coverage":ret['evidence_coverage'],
        "Field Declaration Rate":fmt['field_declaration_rate'],"Required Declaration Rate":qual['required_declaration_rate'],
        "Required Completeness":qual['required_completeness'],"Source Locatability":base['source_locatability'],
        "Claim Retention Rate":ret['claim_retention'],"Masked Field Rate":R(d.get('masked_fields',0),d.get('field_slots',0)),
        "Legacy Claim F1":base['claim_match_proxy']['f1'],"Legacy Field F1":base['field_match_proxy']['f1'],
        "Relation-ready Rate":legacy['E4_downstream_readiness']['typed_core_ready'],
        "Conflict-ready Rate":legacy['E4_downstream_readiness']['conflict_feature_ready']}
    c=Counter();conf=Counter();errors=[]; records={r["evidence_id"]:r for r in records}
    for row in refs:
        eid=row["evidence_id"]; record=records[eid]
        gs=row["claims"]; ps=[p for p in record["audited"] if p["retained"]]
        pairs,amb=align(gs,ps,cut)
        def error(kind,i=None,field=None,status="incorrect"):
            errors.append(dict(evidence_id=eid,claim_index=i,field=field,kind=kind,status=status))
        if not record['parse_ok']: error("format")
        for i,p in enumerate(record["audited"]):
            for f,v in p["audit"].items():
                if v["reason"]: error(v["reason"],i,f)
        c.update(gold=len(gs),pred=len(ps),samecount=int(record['parse_ok'] and len(gs)==len(ps)),pairs=len(pairs),amb=amb)
        if amb: error("ambiguous_alignment",status="uncertain")
        if len(gs)>len(pairs): error("unmatched_reference",status="uncertain")
        if len(ps)>len(pairs): error("unmatched_prediction",status="uncertain")
        seen=set()
        for p in ps:
            key=tuple(str(value(p,f)) for f in FIELDS)
            if key in seen: c['dups']+=1;error("exact_duplicate")
            seen.add(key)
        for p in record["claims"]:
            for f,x in ((p.get("fields") or {}).items() if isinstance(p,dict) and isinstance(p.get("fields"),dict) else []):
                if f not in FIELDS: continue
                c['decl']+=1; s=x.get("state") if isinstance(x,dict) else None
                c['statevalid']+=s in tuple(A.STATES)
                if s=="observed" and "enum" in A.SCHEMA['semantic_fields'][f]:
                    c['enum']+=1;c['enumvalid']+=A.B.valid_value(f,x.get("value"))
        for target,arr in (("goldfields",gs),("predfields",ps)):
            c[target]+=sum(value(p,f) is not None for p in arr for f in FIELDS)
        for i,j in pairs:
            g,p=gs[i],ps[j]; ok,whole=semantic(g,p)
            c["whole"]+=whole
            for f in FIELDS:
                gv,pv=value(g,f),value(p,f)
                c["stateeq"]+=A.state(g,f)==A.state(p,f)
                c["fieldtp"]+=ok[f]
                if gv is None and pv is None:continue
                if not ok[f]:
                    error("field_"+f,j,f,"uncertain" if f not in ("polarity","effect_direction","statement_type","statistical_status") else "incorrect")
                if f in ("restriction","population","comparator") and gv is not None:
                    c["conditions"]+=1;c["condok"]+=ok[f]
                if f=="quantitative_result" and gv is not None:
                    c["quant"]+=1;c["quantok"]+=ok[f]
                if pv is not None:
                    c['supportden']+=1
                    # Conservative reference-anchor proxy; lexical agreement alone cannot establish entailment.
                    supported=ok[f] and bool(set(quotes(g,f))&set(quotes(p,f)))
                    c['support']+=supported
                    if not supported: error("source_semantics_needs_review",j,f,"uncertain")
            gt,pt=value(g,"statement_type"),value(p,"statement_type")
            conf[gt,pt]+=1
            flags=[f for f in ("population","restriction","comparator") if value(g,f) is not None]
            if flags:
                c['binding']+=1;c['bindok']+=all(ok[f] and bool(set(quotes(g,f))&set(quotes(p,f))) for f in flags)
            gp,pp=value(g,"polarity"),value(p,"polarity")
            if gp in A.B.LEVELS:
                c["pol"]+=1
                if pp in A.B.LEVELS:
                    same=sign(gp)==sign(pp)
                    c["sign"]+=same;c["exact"]+=gp==pp
                    c["adj"]+=same and abs(A.B.LEVELS.index(gp)-A.B.LEVELS.index(pp))<=1
    for k,n,den in [
        ("Enum Validity","enumvalid","enum"),("Field State Validity","statevalid","decl"),("Identity Precision","pairs","pred"),
        ("Identity Recall","pairs","gold"),("Duplicate Claim Rate","dups","pred"),("Ambiguous Alignment Rate","amb","gold"),
        ("Semantic Field Precision","fieldtp","predfields"),("Semantic Field Recall","fieldtp","goldfields"),
        ("Polarity Direction Accuracy","sign","pol"),("Polarity Adjacent Accuracy","adj","pol"),("Polarity Exact Accuracy","exact","pol"),
        ("Conditional Field Recall","condok","conditions"),("Quantitative Accuracy","quantok","quant"),
        ("Condition Binding Accuracy","bindok","binding"),("Source Semantic Support","support","supportden"),("Semantic Completeness","whole","pairs")]:
        metrics[k]=R(c[n],c[den])
    metrics.update({"Gold Claim Count":c["gold"],"Predicted Claim Count":c["pred"],"Claim Count Accuracy":R(c["samecount"],len(refs)),
        "Identity F1":R(2*c['pairs'],c['gold']+c['pred']), "Field State Accuracy":R(c['stateeq'],len(FIELDS)*c['pairs']),
        "Semantic Field F1":R(2*c['fieldtp'],c['goldfields']+c['predfields']), "Strict Claim Semantic F1":R(2*c['whole'],c['gold']+c['pred']),
        "Statement Type Accuracy":R(sum(conf[t,t] for t in A.TYPES),c['pairs']),
        "Over-splitting Rate":None,"Under-splitting Rate":None})
    types=[]
    for t in A.TYPES:
        den=sum(n*((g==t)+(p==t)) for (g,p),n in conf.items())
        if den: types.append(2*conf[t,t]/den)
    metrics["Statement Type Macro F1"]=sum(types)/len(types) if types else None
    return metrics,errors,base

