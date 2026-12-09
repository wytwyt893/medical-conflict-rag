"""Fixed Compact v1 — explicit extraction states, source-local spans and cross-evidence pairs."""
import json
import re
import itertools
import hashlib
from collections import Counter
from medical_conflict_rag.adapters import strict_json
from medical_conflict_rag.contracts import OutputFormatError

ENUMS={'statement_type':'result recommendation definition condition method background',
       'effect_direction':'higher lower unchanged mixed no_effect_reported',
       'statistical_status':'significant nonsignificant mixed descriptive'}
LITERAL=('population','condition','intervention','comparator','outcome','quantitative_result')
STATES=('observed','not_reported','not_applicable','uncertain')
ALIGN='same different partial incomparable unknown not_applicable'
REL={'topic_alignment':ALIGN,'population_alignment':ALIGN,'intervention_alignment':ALIGN,
     'comparator_alignment':ALIGN,'outcome_alignment':ALIGN,'condition_alignment':ALIGN,
     'direction_relation':'consistent opposing mixed incomparable unknown',
     'magnitude_relation':'similar different incomparable unknown',
     'statistical_relation':'similar different incomparable unknown',
     'conflict_type':'agreement direct_conflict scope_difference complementary incomparable insufficient_information',
     'relation_status':'supported uncertain'}
def obj(props,required=None):
    return dict(type='object',properties=props,required=list(props) if required is None else required,additionalProperties=False)
def enum(xs):return dict(type='string',enum=xs.split() if isinstance(xs,str) else list(xs))
def array(s):return dict(type='array',items=s)
STRING=dict(type='string',minLength=1)
def schema():
    props={}
    for f in (*ENUMS,*LITERAL):
        props[f]={'oneOf':[obj({'state':enum(['observed']),'value':enum(ENUMS[f]) if f in ENUMS else STRING,'span':STRING}),
                           obj({'state':enum(STATES[1:])})]}
    return obj({'claims':array(obj({'source_span':STRING,'fields':obj(props,[])}))})
def relation_schema():
    return obj({**{k:enum(v) for k,v in REL.items()},'evidence_refs':array(STRING)})
def spans(text):
    # Upstream already delivers verbatim evidence. Keep decimal values and abbreviations intact.
    return {'S1': dict(start=0, end=len(text), text=text)} if text else {}
def messages(system,user):
    return [dict(role='system',content=system),dict(role='user',content=json.dumps(user,ensure_ascii=False))]
def prompt(question,e):
    return messages('Extract atomic medical findings, recommendations, conditions and definitions from one evidence. Separate outcomes. Return {"claims":[]} if none. Each claim has source_span and fields. Each observed field is {"state":"observed","value":"...","span":"S1"}; for a missing value optionally specify only state not_reported, not_applicable or uncertain. Omit other fields. Use exact substrings for literal fields, named choices for enum fields. Cite only visible span IDs. Never infer ineffectiveness from nonsignificance. JSON only.',dict(question=question,spans={k:x['text'] for k,x in spans(e['text']).items()},enum_fields=ENUMS,literal_fields=LITERAL))
def assemble(e,raw):
    reg=spans(e['text']); rec=dict(evidence=dict(e),status='extraction_failed',claims=[],diagnostics=[],repair_attempts=0)
    try:p=strict_json(raw)
    except OutputFormatError as exc:rec['diagnostics'].append(str(exc));return rec
    if set(p)!={'claims'} or not isinstance(p['claims'],list):
        rec['diagnostics'].append('invalid_envelope');return rec
    for i,c in enumerate(p['claims']):
        if not isinstance(c,dict) or set(c)!={'source_span','fields'} or not isinstance(c['source_span'],str) or c['source_span'] not in reg or not isinstance(c['fields'],dict):
            rec['diagnostics'].append(f'claim_{i}:invalid_anchor_or_fields');continue
        valid={};states={};errors={}
        for f,z in c['fields'].items():
            if f not in ENUMS and f not in LITERAL:errors[f]='unknown_key';continue
            if not isinstance(z,dict) or z.get('state') not in STATES:errors[f]='invalid_state';continue
            if z['state']!='observed':
                if set(z)=={'state'}:states[f]=z['state']
                else:errors[f]='unexpected_value'
                continue
            if set(z)!={'state','value','span'} or not isinstance(z['value'],str) or not z['value'].strip() or not isinstance(z['span'],str) or z['span'] not in reg:
                errors[f]='invalid_value_or_span';continue
            span=reg[z['span']];val=z['value']
            if f in ENUMS and val not in ENUMS[f].split():errors[f]='invalid_enum';continue
            if f in LITERAL and span['text'].count(val)!=1:errors[f]='literal_missing_or_ambiguous_in_span';continue
            pos=span['start']+span['text'].index(val) if f in LITERAL else span['start']
            valid[f]=dict(value=val,span=z['span'],start=pos,end=pos+len(val) if f in LITERAL else span['end'])
        if errors:rec['diagnostics'].append(dict(claim=i,fields=errors))
        if not valid:rec['diagnostics'].append(f'claim_{i}:no_anchored_fields');continue
        rec['claims'].append(dict(claim_id=f"{e['evidence_id']}#C{i+1}",source_span=c['source_span'],
            anchor=reg[c['source_span']],fields=valid,states={f:('observed' if f in valid else 'extraction_failed' if f in errors else states.get(f,'undeclared')) for f in (*ENUMS,*LITERAL)}))
    rec['status']=('partial' if rec['diagnostics'] else 'structured') if rec['claims'] else ('no_claim_reported' if not p['claims'] else 'extraction_failed')
    return rec
def pair_prompt(question,a,b,ca,cb):
    refs=[ca['claim_id'],cb['claim_id']]
    return messages('Classify these two claims from distinct evidence. Use only the supplied sources. Return every named enum and evidence_refs in the given order. Direct conflict requires comparable topic, outcome, population, comparator, intervention and material conditions plus opposing conclusions. Different significance alone is insufficient. Use uncertainty when comparability or grounding is unclear. JSON only.',dict(question=question,choices=REL,evidence_refs=refs,claims=[ca,cb],evidence=[a['evidence'],b['evidence']]))
def check_pair(raw,ids):
    try:r=strict_json(raw)
    except OutputFormatError as e:return None,str(e)
    if set(r)!=set(REL)|{'evidence_refs'} or r['evidence_refs']!=ids or any(r[k] not in v.split() for k,v in REL.items()):return None,'invalid_enum_keys_or_refs'
    if r['conflict_type']=='direct_conflict' and (r['relation_status']!='supported' or r['direction_relation']!='opposing' or any(r[k]!='same' for k in ('topic_alignment','outcome_alignment')) or any(r[k] not in ('same','not_applicable') for k in REL if k.endswith('_alignment'))):return None,'direct_conflict_without_comparability'
    return r,None

class EvidenceDelivery:
    def __init__(self,generate,emit):
        self.generate,self.emit=generate,emit
        self.records,self.pairs={},{}
    def annotate(self,question,evidence):
        current=[]
        for e in evidence:
            eid=e['evidence_id']
            if eid not in self.records:
                try:raw=self.generate(prompt(question,e),'compact_claim')
                except OutputFormatError as err:rec=dict(evidence=dict(e),status='extraction_failed',claims=[],diagnostics=[str(err)],repair_attempts=0)
                else:rec=assemble(e,raw)
                self.records[eid]=rec;self.emit('evidence',rec)
            rec=self.records[eid]
            if rec['evidence']!=e:raise ValueError('Evidence ID reused for a different source')
            current.append(rec)
        visible=[]
        for a,b in itertools.combinations(current,2):
            if a['evidence']['evidence_id']==b['evidence']['evidence_id']:continue
            for ca,cb in itertools.product(a['claims'],b['claims']):
                ids=[ca['claim_id'],cb['claim_id']];key=tuple(ids)
                if key not in self.pairs:
                    try:raw=self.generate(pair_prompt(question,a,b,ca,cb),'compact_relation')
                    except OutputFormatError as e:val,err=None,str(e)
                    else:val,err=check_pair(raw,ids)
                    self.pairs[key]=val;self.emit('relation',dict(ids=ids,parsed=val,error=err))
                if self.pairs[key]:visible.append(self.pairs[key])
        return [dict(evidence_id=r['evidence']['evidence_id'],status=r['status'],claims=r['claims']) for r in current],visible
