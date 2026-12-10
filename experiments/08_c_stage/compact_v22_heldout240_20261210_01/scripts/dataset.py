"""Gold-first controlled synthetic study records. All outcomes and protocols are fictitious."""
import collections
import itertools
import random
import re
import statistics
import time
from transformers import AutoTokenizer
from pipeline import A,FIELDS
from worker import messages
from util import *

GROUPS=["atomic","multi","conditions","modality","quantitative","cross_sentence"]
SUBJECTS=["Session "+s for s in "Amber Birch Coral Dune Elm Flint Grove Hazel Iris Juniper Lake Maple North Olive Pearl Reed Sage Willow".split()]
OUTCOMES=["fatigue score","walking time","sleep duration","balance score","comfort rating","recall score","movement time","activity score","task time","effort rating","steadiness score","mobility score"]
POPS=["older adults","younger adults","first-time attendees","returning participants","night-shift workers","day-shift workers","urban residents","rural residents"]
EFFECTS=[("slightly decreased","lower",4),("reduced","lower",2),("did not change","unchanged",5),("slightly increased","higher",6),("increased","higher",8)]
def fact(typ,subject,predicate,obj,**kw):
    return dict(statement_type=typ,subject=subject,predicate=predicate,object=obj,**kw)
def result(s,o,j,**kw):
    p,d,v=EFFECTS[j%len(EFFECTS)]
    return fact("result",s,p,o,effect_direction=d,polarity=v,**kw)
def design(k,j,rng):
    s,s2=rng.sample(SUBJECTS,2);o,o2=rng.sample(OUTCOMES,2);a,b=rng.sample(POPS,2)
    dur=f"after {j%13+2} weeks"; dose=f"at {j%11+2} sessions per week"
    if k==0:
        if j%4==0:return [fact("definition","Index "+s.split()[1],"was defined as",o)]
        if j%4==1:return [fact("method","Protocol "+s.split()[1],"recorded",o,restriction=dur)]
        if j%4==2:return [fact("background",s,"is routinely used to track",o)]
        return [result(s,o,j)]
    if k==1:return [result(s,o,j,population=a),result(s if j%2 else s2,o2,j+1,population=b)]
    if k==2:
        fs=[result(s,o,j,population=a,restriction=dose+", "+dur)]
        if j%2==0:fs.append(result(s,o,j+2,population=b,restriction=f"at {j%11+3} sessions per week, "+dur))
        return fs
    if k==3:
        pred,v=[("strongly recommends",10),("does not recommend",2),("prohibits",0),("may consider",6),("advises against",2)][j%5]
        if j%6==0:return [fact("result",s,"might reduce",o,population=a,polarity="uncertain",effect_direction="uncertain")]
        return [fact("recommendation","Study manual "+s.split()[1],pred,"repeat measurement of "+o,population=a,polarity=v)]
    if k==4:
        unit="points" if "score" in o or "rating" in o else "minutes"
        pv="0.24" if j%2 else "0.02"
        return [result(s,o,0 if j%2 else 4,population=a,comparator=s2,quantitative_result=f"{j%7+1} {unit}; p = {pv}",statistical_status="nonsignificant" if j%2 else "significant")]
    return [fact("condition","Protocol "+s.split()[1],"admitted only",a,restriction=dur),
            result(s,o,j,population=a,restriction=dur)]
def render(fs,k,j):
    chunks=[]; maps=[]
    for i,f in enumerate(fs):
        typ=f['statement_type'];s=f['subject'];p=f['predicate'];o=f['object'];pop=f.get('population')
        cites={n:[str(v)] for n,v in f.items() if v!="uncertain"}
        cites["statement_type"]=[p]
        for key in ("polarity","effect_direction"):
            if key in cites:cites[key]=[p]
        core=f"{s} {p} {o}"
        if k==5 and i==1:
            sent="In this cohort at that follow-up, "+core
            # The first sentence establishes both referents.
            cites['population']=[pop,"this cohort"];cites['restriction']=[f['restriction'],"that follow-up"]
        elif typ=="condition":
            sent=core+" "+f['restriction']
        else:
            context=([f"among {pop}"] if pop else [])+([f['restriction']] if 'restriction' in f else [])
            if context and j%2:sent=core+" "+", ".join(context)
            elif context:sent="In the study, "+", ".join(context)+", "+core
            else:sent=core
        if 'quantitative_result' in f:
            mag,prob=f["quantitative_result"].split("; ")
            stat="not statistically significant" if f["statistical_status"]=="nonsignificant" else "statistically significant"
            sent+=" by "+mag+" compared with "+f["comparator"]+" ("+stat+", "+prob+")"
            cites["quantitative_result"]=[mag,prob];cites['statistical_status']=[stat]
        chunks.append(sent+".");maps.append(cites)
    return " ".join(chunks),chunks,maps
def materialize(id,fs,k,j):
    eid=f"N{id:03d}";text,chunks,maps=render(fs,k,j)
    row=dict(evidence_id=eid,chunk_id="syn_chunk_"+eid,document_id="syn_doc_"+eid,
             group=GROUPS[k],evidence=text,synthetic=True,gold_status="deterministic_gold",claims=[])
    for i,(f,qs) in enumerate(zip(fs,maps)):
        typ=f["statement_type"]
        fields={name:{"state":"uncertain" if f.get(name)=="uncertain" else "observed" if name in f else
                    "not_applicable" if A.MATRIX['fields'][name][typ]=="N" else "not_reported",
                    "value":None if f.get(name)=="uncertain" else f.get(name)} for name in FIELDS}
        spans={}
        for name,quotes in qs.items():
            parts=[]
            for n,q in enumerate(quotes):
                scope=0 if k==5 and i==1 and name in ("population","restriction") and n==0 else i
                offset=sum(len(c)+1 for c in chunks[:scope])+chunks[scope].index(q)
                assert text[offset:offset+len(q)]==q
                parts.append(dict(quote=q,start=offset,end=offset+len(q)))
            spans[name]={"candidates":parts}
        c={key:row[key] for key in ("evidence_id","chunk_id","document_id")}
        c.update(claim_id=f"{eid}_{i+1}",fields=fields,source_span=spans)
        assert all(A.B.valid_value(n,v["value"]) and A.B.source_ok(c,n,text) for n,v in fields.items() if v["state"]=="observed")
        row["claims"].append(c)
    return row
def dist(vals):
    s=sorted(vals)
    return {"min":s[0],"p50":statistics.median(s),"p95":s[int(.95*(len(s)-1))],"max":s[-1],"sum":sum(s)}
def main():
    assert read(ROOT/"stage1_status.json")["1.5"]["status"]=="passed"
    out=ROOT/"configs/new_data_frozen.json"
    if out.exists():
        for n,h in read(out).items():assert sha(ROOT/n)==h
        return
    rng=random.Random(20261210)
    subjects=list(range(1,241));rng.shuffle(subjects)
    gold=[materialize(subjects.pop(),design(k,j,rng),k,j) for k in range(6) for j in range(40)]
    dev=lines(ROOT/"data/dev_gold.jsonl")
    seen={row["evidence"] for row in dev}
    replacement_rng=random.Random(2026121001)
    replacements=[]
    for idx,row in enumerate(gold):
        k,j=divmod(idx,40)
        original=row["evidence"]
        for attempt in range(64):
            if row["evidence"] not in seen:
                break
            row=materialize(int(row["evidence_id"][1:]),design(k,j,replacement_rng),k,j)
        else:
            raise RuntimeError("Unable to resolve duplicate within the original stratum")
        if row["evidence"]!=original:
            replacements.append({"evidence_id":row["evidence_id"],"group":row["group"],"before":original,"after":row["evidence"]})
        seen.add(row["evidence"])
        gold[idx]=row
    rng.shuffle(gold)
    from data_check import check
    check(gold)
    texts=[r['evidence'] for r in gold+dev]
    assert len(set(texts[:240]))==240 and not set(texts[:240])&set(texts[240:])
    def shingles(t):
        w=re.findall(r"\w+",t.lower());return set(zip(w,w[1:],w[2:]))
    sh=list(map(shingles,texts));near=[]
    for i in range(240):
        for j in range(i+1,len(sh)):
            score=len(sh[i]&sh[j])/len(sh[i]|sh[j])
            if score>=.8:near.append([i,j,score])
    pair=[]
    for group in GROUPS:pair+=rng.sample([r["evidence_id"] for r in gold if r["group"]==group],8)
    rng.shuffle(pair);lookup={r["evidence_id"]:r for r in gold}
    blind=[{k:r[k] for k in ("evidence_id","evidence")} for r in gold]
    assert all(set(r)=={"evidence","evidence_id"} for r in blind)
    ids=[r["evidence_id"] for r in gold if r["evidence_id"] not in pair]
    def job(eid,pr):
        return dict(**{k:lookup[eid][k] for k in ("evidence","evidence_id","chunk_id","document_id")},prompt=pr)
    plan=[job(e,pr) for e in pair for pr in ("P2","P3")]+[job(e,pr) for pr in ("P3","P2") for e in ids]
    jsonl(ROOT/"data/new_gold.jsonl",gold);jsonl(ROOT/"data/new_blind.jsonl",blind)
    save(ROOT/"data/pair48.json",pair);save(ROOT/"data/new_plan.json",plan)
    fields={f:dict(collections.Counter(c["fields"][f]["state"] for r in gold for c in r["claims"])) for f in FIELDS}
    stats=dict(evidence=240,replaced_exact_duplicates=replacements,claims=sum(len(r['claims']) for r in gold),reference={'deterministic_gold':240,'model_audited_reference':0,'uncertain_reference':0,'rejected':0},
               construction="Gold-first deterministic grammar; no model rewriting: two GPUs reserved for paired inference, no independent clinical validator. Template-family reuse limits generalization.",
               synthetic_model_acceptance={m:{"attempts":0,"rate":None} for m in ("8B","27B","30B","35B")},groups=dict(collections.Counter(r['group'] for r in gold)),
               claim_count_distribution=dict(collections.Counter(len(r['claims']) for r in gold)),field_states=fields,
               types=dict(collections.Counter(c['fields']['statement_type']['value'] for r in gold for c in r['claims'])),
               polarity=dict(collections.Counter(str(c['fields']['polarity']['value']) for r in gold for c in r['claims'])),
               characteristics={name:sum(fn(r) for r in gold) for name,fn in {
                 'conditions':lambda r:any(c['fields']['restriction']['state']=='observed' or c['fields']['population']['state']=='observed' for c in r['claims']),
                 'negation':lambda r:bool(re.search(r'\b(?:not|against|prohibits)\b',r['evidence'])),
                 'uncertainty':lambda r:any(any(x['state']=='uncertain' for x in c['fields'].values()) for c in r['claims']),
                 'quantitative':lambda r:any(c['fields']['quantitative_result']['state']=='observed' for c in r['claims']),
                 'cross_sentence_binding':lambda r:r['group']=='cross_sentence'}.items()},
               length_chars=dist([len(r['evidence']) for r in gold]),near_duplicates_at_trigram_jaccard_080=near,
               near_duplicate_id_order=[r["evidence_id"] for r in gold+dev],exact_new_duplicates=0,dev_overlap=0,token_audit={})
    for m,spec in CFG['models'].items():
        tok=AutoTokenizer.from_pretrained(spec['path'],local_files_only=True)
        tokenstats={}
        for pr in ("P2","P3"):
            prompt=(ROOT/f"prompts/extraction_{pr.lower()}.txt").read_text()
            ts=[len(tok.apply_chat_template(messages(prompt,r),tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)) for r in blind]
            assert max(ts)<=16384 and max(ts)+2048<=20480
            tokenstats[pr]=dist(ts)
        tokenstats["evidence"]=dist([len(tok.encode(r["evidence"],add_special_tokens=False)) for r in blind])
        old=[read(p) for p in (HIST/m/"raw").glob("*.json")]
        tokenstats["historical_output"]=dist([r["output_tokens"] for r in old])
        tokenstats["estimated_s_for_480"]=480*statistics.mean(r['seconds'] for r in old)
        stats['token_audit'][m]=tokenstats
    save(ROOT/"reports/dataset_statistics.json",stats)
    paths=["data/new_plan.json","data/new_gold.jsonl","data/new_blind.jsonl","data/pair48.json","reports/dataset_statistics.json","scripts/dataset.py","scripts/data_check.py"]
    hashes={p:sha(ROOT/p) for p in paths}
    locks=read(ROOT/"configs/input_lock.json");locks["new_plan.json"]=hashes["data/new_plan.json"];save(ROOT/"configs/input_lock.json",locks)
    save(out,hashes)
    checkpoint("2.2","passed",["dev comparison","deterministic grammar"],paths,["all observed gold spans rebound and verified","six strata x40; eight per stratum paired"],
               ["240 deterministic; preserve near duplicates as disclosed related templates"],["natural clinical generalization unmeasured"],"2.3")
    checkpoint("2.3","passed",paths,["reports/dataset_statistics.json","configs/input_lock.json"],["actual tokenizer lengths fit both models"],["retain 2048 for both; record exhausted calls"],[],"2.4")
    checkpoint("2.4","prepared",["data/new_plan.json"],["outputs/8B","outputs/27B"],["480 distinct prompt/evidence combinations per model"],["first 48 paired, then remaining P3 before P2"],[],"GPU worker launch within authorized window")
if __name__=="__main__":main()

