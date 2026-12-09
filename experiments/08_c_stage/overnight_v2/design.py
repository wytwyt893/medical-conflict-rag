"""Shared experiment contracts. No reference labels in inference messages."""
from pathlib import Path
import sys,json,re,math
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from protocol import (schema,strict_json,schema_errors,RawOutput,semantic_messages,check_semantic,
                      judge_messages,digest,C3_NOTE,SUFF_SYSTEM_PROMPT,FIELDS,NORMALIZED)
from prepare import RUN as OLD, ROOT, load,readl,save,sha
RUN=ROOT/'artifacts/runs/08_c_stage/c_dual_20261208_01'
ORIG=['C3a','C3b','C3c']
COMPACT='statement_role claim_type subject relation object effect_direction statistical_status assertion_polarity outcome'.split()
FULL=COMPACT+'population intervention comparator dosage time_scope study_design measurement_type intervention_value comparator_value measurement_unit p_value confidence_interval'.split()
ENUM={
 'statement_role':'purpose method observed_result recommendation interpretation background other unknown',
 'claim_type':'intervention_effect association diagnosis prognosis safety practice other unknown',
 'relation':'increases decreases compares predicts detects recommends describes other unknown',
 'effect_direction':'higher lower equal mixed unclear not_reported not_applicable',
 'statistical_status':'significant nonsignificant mixed not_reported not_applicable unknown',
 'assertion_polarity':'affirmed negated qualified uncertain unknown',
 'study_design':'randomized observational diagnostic guideline review other unknown',
 'measurement_type':'patient_report clinician_report objective administrative other unknown'}
PAIR={'topic_alignment':'same related different', 'outcome_alignment':'same related different',
'direction_relation':'same opposite mixed','magnitude_relation':'similar different',
'statistical_relation':'both_significant both_nonsignificant different mixed',
'conflict_type':'direct conditional complementary incomparable none',
'conflict_status':'supported possible absent'}
COND='population intervention comparator dosage time'.split()
SPECIAL=['unknown','missing','not_applicable']
CORE={'C3a':['subject','conclusion','assertion_polarity','effect_direction','outcome'],
'C3b':['population','intervention_or_exposure','outcome_definition','conclusion'],
'C3c':['canonical_subject','canonical_relation','canonical_object','normalized_polarity','scope'],
'Compact':COMPACT[:8],'Full':COMPACT[:8]+['population','outcome']}
def obj(props,required=None):
    return dict(type='object',properties=props,required=list(props) if required is None else required,additionalProperties=False)
def enum(xs):return dict(type='string',enum=xs)
def spans(text):
    # Consecutive spans, deterministic even for fragments and newline-only boundaries.
    return {f'S{i+1}':dict(start=m.start(),end=m.end(),text=m.group()) for i,m in enumerate(re.finditer(r'[^\n.!?]+(?:[.!?]+|(?=\n)|$)|[\n.!?]+',text))}
def fields(v):return FIELDS[v] if v in ORIG else (FULL if v=='Full' else COMPACT)
def claim_schema(v,extra=None):
    if v in ORIG:
        s=schema(v)
        for f,opts in (extra or {}).items():
            s['properties']['claims']['items']['properties']['fields']['properties'][f]['properties']['value']={'type':'string','enum':opts}
        return s
    props={}
    for f in fields(v):
        choices=(extra or {}).get(f,ENUM.get(f,'').split())
        props[f]=obj({'value':enum(choices) if choices else {'type':'string','minLength':1},
                      'span':{'type':'string'}})
    return obj({'claims':dict(type='array',maxItems=6,items=obj({'fields':obj(props,[])}))})
def pair_schema():
    props={k:enum(v.split()+SPECIAL) for k,v in PAIR.items()}
    props['condition_alignment']=obj({k:enum(['same','different']+SPECIAL) for k in COND})
    props['claim_pair']=dict(type='array',minItems=2,maxItems=2,items=dict(type='string'))
    return obj(props)
def msgs(system,payload):return [{'role':'system','content':system},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}]
def extraction(e,v,extra=None):
    if v in ORIG:
        messages=semantic_messages(e['question'],e['evidence'],v)
        if extra:
            messages[0]['content'] += '\nFor the following fields use the specified categorical values in place of the original value convention. Retain an exact supporting quote. '+json.dumps(extra)
        return messages
    ev=e['evidence']; reg=spans(ev['text']);s=claim_schema(v,extra)
    return msgs('Extract atomic propositions from this single visible evidence. Separate outcomes. Return only JSON matching '+json.dumps(s,separators=(',',':'))+
      '. For a field cite one supplied span ID. Use the exact source substring as value for non-enum fields. Omit unsupported fields. Do not infer missing values, medical facts, final answers, sufficiency or gaps. Use not_applicable only for structurally irrelevant dimensions; not_reported for unstated results. Distinguish methods from results and statistical significance from direction.',
      {'question':e['question'],'evidence_id':ev['evidence_id'],'document_id':ev['document_id'],'spans':{k:r['text'] for k,r in reg.items()}})
def assess(raw,e,v,extra=None):
    ev=e['evidence'];reg=spans(ev['text']);legacy=v in ORIG
    strict=check_semantic(raw,ev,v) if legacy and not extra else {}
    out=dict(strict=False,claims=[],errors=[],json_valid=False,strict_details=strict)
    try:p=strict_json(RawOutput(**raw))
    except ValueError as ex:out['errors']=[str(ex)];return out
    out['json_valid']=True
    if set(p)!={'claims'} or not isinstance(p['claims'],list) or len(p['claims'])>6:
        out['errors']=['invalid envelope'];return out
    seen=set();spec=claim_schema(v,extra)['properties']['claims']['items']['properties']['fields']['properties']
    for i,c in enumerate(p['claims']):
        if not isinstance(c,dict) or not isinstance(c.get('fields'),dict) or (legacy and (set(c)!={'claim_id','evidence_id','fields'} or c.get('evidence_id')!=ev['evidence_id'] or not isinstance(c.get('claim_id'),str) or not c['claim_id'] or c['claim_id'] in seen)) or (not legacy and set(c)!={'fields'}):
            out['errors'].append('invalid claim/evidence identity');continue
        seen.add(c.get('claim_id',i)); rawfields=c['fields']; valid={};diag={}; errors=set(); missing=set();unknown=set()
        for f,z in rawfields.items():
            if f not in spec:errors.add(f);diag[f]='unknown_key';continue
            if z is None:unknown.add(f);diag[f]='explicit_null';continue
            if schema_errors(z,spec[f]):errors.add(f);diag[f]='schema';continue
            val=z['value']
            if legacy:
                q=z['quote'];starts=[m.start() for m in re.finditer('(?='+re.escape(q)+')',ev['text'])]
                ok=len(starts)==1 and (f in NORMALIZED or f in (extra or {}) or val in q)
                start=starts[0] if starts else -1;end=start+len(q)
            else:
                a=reg.get(z['span'],{});q=a.get('text','');start=a.get('start',-1);end=a.get('end',-1)
                ok=bool(a) and (f in ENUM or f in (extra or {}) or val in q)
            if not ok:errors.add(f);diag[f]='unanchored_or_nonliteral';continue
            diag[f]='anchored'
            if val in ('unknown','missing','not_reported','not_applicable'):
                unknown.add(f);diag[f]='model_'+val;continue
            valid[f]=dict(value=val,start=start,end=end,quote=q)
        missing=set(CORE[v])-valid.keys()-errors
        # Predeclared core slots always contribute; optional nulls never earn credit.
        denom=len(set(CORE[v])|set(valid)|errors)
        out['claims'].append(dict(claim_id=ev['evidence_id']+'.'+str(i+1),document_id=ev['document_id'],evidence_id=ev['evidence_id'],
            source_span_ids=sorted({sid for z in valid.values() for sid,a in reg.items() if a['start']<z['end'] and z['start']<a['end']}),fields=valid,diagnostics=diag,missing_core=sorted(missing),undeclared=sorted(set(fields(v))-rawfields.keys()),
            errors=sorted(errors),fraction=len(valid)/denom if denom else 0,core_ok=set(CORE[v])<=valid.keys(),denominator=denom))
    out['strict']=strict.get('valid',False) if legacy and not extra else (bool(out['claims']) and not out['errors'] and all(not c['errors'] and c['fields'] for c in out['claims']))
    return out
def accepted(a,gate):
    if gate=='strict' and not a['strict']:return []
    out=[]
    for c in a['claims']:
        ok=gate=='strict' or (c['core_ok'] if gate=='core' else c['fraction']>=float(gate))
        if ok and c['fields']:out.append({k:c[k] for k in ('claim_id','document_id','evidence_id','source_span_ids','fields')})
    return out
def pair_messages(left,right,visible):
    return msgs('Compare ONLY these two claims using their visible evidence. Do not answer the question or decide sufficiency. Different statistical significance alone cannot establish contradiction. Separate clinically different populations, time, comparators and outcomes. Use unknown/missing/not_applicable explicitly. Return one JSON object matching '+json.dumps(pair_schema(),separators=(',',':')),
        dict(claims=[left,right],evidence=visible))
def judge(row,claims,relations):
    m=judge_messages(row,'C1');m[0]['content']+=C3_NOTE+' If supplied, pairwise relations are auxiliary interpretations subject to the same source checks.'
    payload=json.loads(m[1]['content']);payload['SEMANTIC_STRUCTURE']=claims
    if relations is not None:payload['CLAIM_RELATIONS']=relations
    m[1]['content']=json.dumps(payload,ensure_ascii=False);return m
