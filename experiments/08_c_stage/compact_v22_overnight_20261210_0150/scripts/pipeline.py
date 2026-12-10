"""Online path. This module never reads reference claims."""
import copy
import re
from util import load

A=load("04_protocol_audit")
OLD=load("09_claim_repair")
FIELDS=A.FIELDS
def value(c,f):
    rec=c.get("fields",{}).get(f)
    return rec.get("value") if isinstance(rec,dict) and rec.get("state")=="observed" else None

def local_triple(c,text):
    terms=[value(c,k) for k in A.CORE]
    if not all(isinstance(x,str) and x.strip() for x in terms):
        return None
    s,p,o=terms
    # Exact active triples only. A substring of a modal/degree/negated predicate cannot bridge the subject.
    pattern=r"(?<!\w)"+r"\s+".join(re.escape(x) for x in terms)+r"(?!\w)"
    matches=list(re.finditer(pattern,text))
    if len(matches)!=1:
        return None
    m=matches[0]
    start=max((i.end() for i in re.finditer(r"[;!?]|\.(?=\s|$)",text[:m.start()])),default=0)
    tail=re.search(r"[;!?]|\.(?=\s|$)",text[m.end():])
    end=m.end()+tail.start() if tail else len(text)
    clause=text[start:end].strip()
    if re.search(r"\b(?:if|unless|might|may|could|possibly|not|no|uncertain|unlikely|whether|perhaps|but|whereas|although|neither|nor|and|suggests?|suggested|failed|hypothesized)\b",clause.replace(p,"",1),re.I):
        return None
    for f in ("population","restriction","comparator"):
        v=value(c,f)
        if v is not None and (not isinstance(v,str) or v not in clause):
            return None
    return clause

def repair(raw,text,eid,i):
    c=copy.deepcopy(raw)
    events=[]
    def log(rule,f,b,a,span,reason,status):
        events.append(dict(rule_id=rule,evidence_id=eid,claim_index=i,field=f,before=b,after=a,
                           supporting_span=span,reason=reason,deterministic_status=status))
    if not isinstance(c,dict) or not isinstance(c.get("fields"),dict) or not isinstance(c.get("source_span",{}),dict):
        log("guard",None,None,None,None,"malformed claim","repair_skipped")
        return c,events
    c,changes=OLD.repair_claim(c,text,enabled=("R1",))
    for e in changes:
        log("R1",e["field"],e["before"],e["after"],None,"type duplicated in state","changed")
    clause=local_triple(c,text)
    if clause is None:
        log("scope",None,None,None,None,"cannot independently bind a single literal subject-predicate-object clause","repair_skipped")
        return c,events
    spans=c["source_span"]
    def cite(rule,f,v):
        before=spans.get(f)
        if before in (None,[]):
            spans[f]=[v]
            log(rule,f,before,[v],v,"exact quote in identified proposition","changed")
    for f in A.CORE:
        v=value(c,f)
        if clause.count(v)==1 and text.count(v)==1:
            cite("R4",f,v)
    p=value(c,"predicate")
    if OLD.get_quotes(spans.get("predicate"))!=[p] or text.count(p)!=1:
        return c,events
    mapping=OLD.DIRECTION_MAP.get(p.lower())
    if not mapping or value(c,"statement_type")!="result":
        return c,events
    direction,level=mapping
    if value(c,"effect_direction")!=direction:
        return c,events
    v=value(c,"polarity")
    if type(v) is int and v in A.B.LEVELS and v!=level:
        # Preserve inconsistent pre-existing citations for review; never displace them.
        if OLD.get_quotes(spans.get("polarity")) in ([],[p]):
            before=c["fields"]["polarity"]
            c["fields"]["polarity"]={"state":"observed","value":level}
            log("R2","polarity",before,c["fields"]["polarity"],p,"literal qualified relation and matching effect direction","changed")
    cite("R3","effect_direction",p)
    if value(c,"polarity")==level:
        cite("R3","polarity",p)
    return c,events

def audit(c,row,i):
    # Block malformed quotes, including offsets of the wrong type, before the immutable historical validator.
    c=copy.deepcopy(c) if isinstance(c,dict) else {}
    spans=c.get("source_span")
    if isinstance(spans,dict):
        for f,v in list(spans.items()):
            items=v.get("candidates",v.get("spans")) if isinstance(v,dict) else v
            if not isinstance(items,list) or any(not isinstance(a,str) and not (isinstance(a,dict) and isinstance(a.get("quote"),str)) for a in items):
                spans[f]=[]
    fs=c.get("fields")
    if isinstance(fs,dict):
        for f,item in fs.items():
            if isinstance(item,dict) and not isinstance(item.get("state"),str):
                item["state"]="extraction_failed"
    return A.audit_claim(c,row["evidence"],row["evidence_id"],row.get("chunk_id"),row.get("document_id"),i)

def process(record,row,enabled):
    import time
    start=time.monotonic()
    repaired=[]; events=[]; final=[]
    for i,c in enumerate(record["claims"] if record.get("parse_ok") else []):
        v,ev=repair(c,row["evidence"],row["evidence_id"],i) if enabled else (c,[])
        repaired.append(v);events.extend(ev)
        final.append(audit(v,row,i))
    return dict(evidence_id=row["evidence_id"],parse_ok=record["parse_ok"],claims=repaired,
                audited=final,events=events,postprocess_seconds=time.monotonic()-start)

