"""V4短中间接口及CPU组装；最终Schema与真实性检查仅复用13目录。"""
from copy import deepcopy
from importlib import import_module
import json

V=import_module('experiments.02_research.15_claim_v3_smoke.run')
I,D,S,K,R=V.I,V.D,V.S,V.K,V.R
MEASUREMENTS=('patient_reported','clinician_reported','objective_test','other','unknown')
KINDS=('observed_outcome','summary_conclusion','unknown')
SCOPES=('same_study_proposed','uncertain','different_study')


def registry(data):
    documents=V.full_documents(data);records=[]
    for doc in documents:
        for local_id,source in zip(doc['sentence_ids'],doc['source_spans']):
            records.append(dict(sentence_id=f'S{local_id}',document_id=source['document_id'],chunk_id=source['chunk_id'],
                original_quote=source['quote'],character_start=source['span'][0],character_end=source['span'][1],span_id=source['span_id']))
    if len(records)!=26 or len({r['sentence_id'] for r in records})!=26:
        raise I.IdentityError('Sentence registry must uniquely cover 26/26')
    return records


def source(row):
    s=dict(span_id=row['span_id'],document_id=row['document_id'],chunk_id=row['chunk_id'],quote=row['original_quote'],span=[row['character_start'],row['character_end']])
    if D.span({k:v for k,v in s.items() if k!='span_id'})['span_id']!=s['span_id']:
        raise I.IdentityError('Sentence registry identity changed')
    return s


def verify_registry(records,corpus):
    lookup={r['sentence_id']:r for r in records}
    if len(lookup)!=len(records):raise I.IdentityError('Duplicate sentence alias')
    I.verify_registry([source(r) for r in records],corpus)
    return lookup


def obj(properties):
    return dict(type='object',properties=properties,required=list(properties),additionalProperties=False)


def array(items,**extra):return dict(type='array',items=items,**extra)
def string():return dict(type='string',minLength=1)


def stage_schema(stage):
    if stage=='a':
        return obj(dict(results=array(obj(dict(result_sentence_id=string(),
            measurement_type=dict(type='string',enum=list(MEASUREMENTS)),result_kind=dict(type='string',enum=list(KINDS)))))))
    if stage!='b':raise ValueError('Unknown stage')
    spec=I.schema();fields={}
    for name in spec['$defs']['fields']['required']:
        ref=spec['$defs']['fields']['properties'][name]['$ref'].split('/')[-1]
        fields[name]=obj(dict(value=deepcopy(spec['$defs'][ref]['properties']['value']),sentence_ids=array(string(),uniqueItems=True)))
    return obj(dict(links=array(obj(dict(result_ref=string(),fields=obj(fields),context_scope=dict(type='string',enum=list(SCOPES)))))))


def read_items(raw,stage):
    """只解析合法JSON及根；单条结构错误留给逐条接收，不修复原文。"""
    spec=stage_schema(stage);key='results' if stage=='a' else 'links'
    try:value=I.strict_json(raw)
    except ValueError as exc:return None,[dict(code='invalid_json_or_finish',detail=str(exc))]
    header=deepcopy(spec);header['properties'][key]['items']={}
    errors=I.schema_errors(value,header)
    if errors:return None,errors
    return value[key],[]


def receive_a(raw,records,document_id):
    lookup={r['sentence_id']:r for r in records};items,errors=read_items(raw,'a')
    out=dict(proposed_count=None if items is None else len(items),errors=errors,checks=[],accepted=[],medical_accuracy=None)
    seen=set()
    for index,item in enumerate(items or []):
        check=dict(index=index,raw=item,schema_pass=False,id_valid=False,accepted=False,errors=[])
        out['checks'].append(check)
        check['errors']=I.schema_errors(item,stage_schema('a')['properties']['results']['items'])
        if check['errors']:continue
        check['schema_pass']=True;row=lookup.get(item['result_sentence_id'])
        if row is None:check['errors'].append(dict(code='unknown_sentence_id'));continue
        if row['document_id']!=document_id:check['errors'].append(dict(code='cross_document_sentence'));continue
        check['id_valid']=True
        identity=(item['result_sentence_id'],item['measurement_type'])
        if identity in seen:check['errors'].append(dict(code='duplicate_result'));continue
        seen.add(identity)
        result=dict(result_ref='R'+K.E.digest([document_id,*identity])[:10],**item,source=deepcopy(row),
            measurement_status='model_proposed_unverified',human_verified=False)
        check['accepted']=True;out['accepted'].append(result)
    return out


def stage_a_messages(question,records,document_id):
    sentences=[dict(sentence_id=r['sentence_id'],text=r['original_quote']) for r in records if r['document_id']==document_id]
    system='''Locate question-relevant ACTUAL clinical outcome results in the current paper. List existing sentence IDs only. Include reported nonsignificant findings and result summaries when relevant. A title, aim, trial design, sample-size description or measurement definition alone is not a treatment result. Classify each result's measurement by what the paper reports, not by the question's requested outcome. Patient self-report, clinician assessment and objective tests are different. Use unknown for unspecified/combined measurement; do not force everything to patient_reported. Several different measurements may share a sentence and have separate entries. Do not generate PICO, quotes, offsets, a final answer or extra keys. Return only the short JSON defined below; an empty results array is legal. Classification is a proposal, not a verified fact.\nSTAGE_A_SCHEMA\n'''
    payload=dict(question=question,document_id=document_id,sentences=sentences);D.clean(payload)
    return [dict(role='system',content=system+json.dumps(stage_schema('a'),ensure_ascii=False)),dict(role='user',content=json.dumps(payload,ensure_ascii=False))]


def stage_b_messages(question,records,document_id,results):
    system='''Link each proposed outcome result to its clinical context using CURRENT sentence IDs. Each link represents ONE outcome and may use multiple sentences in the same justified study/comparison. A broad result can have separate links for distinct outcomes only when the supplied paper supports them. Stage A measurement labels are unverified proposals, not source evidence; do not replace an actual clinician result with a participant result to match the question.
For literal fields, return a short exact, case-sensitive, contiguous phrase found in a cited original sentence, plus sentence_ids. Do not paraphrase or concatenate words that are not contiguous. Use null and [] for unsupported context fields. For direction/statistical_status use the shared enum, or unknown and []; known judgments must cite the actual selected RESULT sentence. Nonsignificance is not proof of zero effect; preserve uncertainty. Context elsewhere in the paper can supply population, intervention, comparison, measurement or follow-up, but do not merge unrelated studies/subgroups. context_scope is uncertain when study/comparison alignment is unclear; different_study prevents assembly.
Do not generate Quote, character offsets, Span IDs, source_span_ids, a free-form proposition, study identifiers, an answer or extra keys. The CPU will retrieve exact evidence and assemble fields. Return the short Stage B JSON only. Omit unsupported result links instead of inventing values.\nSTAGE_B_SCHEMA\n'''
    proposed=[{k:r[k] for k in ('result_ref','result_sentence_id','measurement_type','result_kind')} for r in results]
    payload=dict(question=question,document_id=document_id,proposed_results=proposed,
        sentences=[dict(sentence_id=r['sentence_id'],text=r['original_quote']) for r in records if r['document_id']==document_id])
    D.clean(payload)
    return [dict(role='system',content=system+json.dumps(stage_schema('b'),ensure_ascii=False)),dict(role='user',content=json.dumps(payload,ensure_ascii=False))]


def stage_b_jobs(question,records,a_rows,review):
    """CPU来源初看之后才准备B；不把有合法ID当作医学正确。"""
    accepted={r['result_ref']:r for row in a_rows for r in row['validation']['accepted']}
    if set(review)!=set(accepted):raise I.IdentityError('Review must explicitly account for every accepted A proposal')
    selected=[]
    for ref,decision in review.items():
        if set(decision)!={'allow_stage_b','reason','reviewer_type','human_verified'} or type(decision['allow_stage_b']) is not bool:
            raise ValueError('Explicit source-inspection gate required')
        if not decision['reason'] or decision['human_verified'] is not False:raise ValueError('Provisional gate cannot grant Gold')
        if decision['allow_stage_b']:
            if accepted[ref]['result_kind']=='unknown':raise ValueError('Unknown result kind is not an eligible observed result')
            selected.append(accepted[ref])
    jobs=[]
    docs=list(dict.fromkeys(r['document_id'] for r in records))
    for doc in docs:
        current=[r for r in selected if r['source']['document_id']==doc]
        if current:jobs.append(dict(job=f'B_{len(jobs)+1}',document_id=doc,results=current,
            messages=stage_b_messages(question,records,doc,current)))
    return jobs


def assemble(raw,records,document_id,results,corpus):
    lookup=verify_registry(records,corpus);refs={r['result_ref']:r for r in results}
    items,errors=read_items(raw,'b');out=dict(proposed_count=None if items is None else len(items),errors=errors,checks=[],assembled=[],accepted=[])
    seen=set()
    for index,item in enumerate(items or []):
        check=dict(index=index,raw=item,stage_b_schema_pass=False,assembly_pass=False,accepted=False,errors=[],
            semantic_status='pending_review',human_verified=False)
        out['checks'].append(check)
        check['errors']=I.schema_errors(item,stage_schema('b')['properties']['links']['items'])
        if check['errors']:continue
        check['stage_b_schema_pass']=True;result=refs.get(item['result_ref'])
        if result is None:check['errors'].append(dict(code='unknown_result_ref'));continue
        check['stage_a_measurement_type']=result['measurement_type']
        if result['source']['document_id']!=document_id:check['errors'].append(dict(code='cross_document_result'));continue
        if item['context_scope']=='different_study':check['errors'].append(dict(code='different_study_context'));continue
        union={result['result_sentence_id']};fields={}
        for name,field in item['fields'].items():
            anchors=[]
            for sid in field['sentence_ids']:
                row=lookup.get(sid)
                if row is None:check['errors'].append(dict(code='unknown_sentence_id',field=name,sentence_id=sid));continue
                if row['document_id']!=document_id:check['errors'].append(dict(code='cross_document_context',field=name,sentence_id=sid));continue
                union.add(sid);anchors.append(dict(span_id=row['span_id'],quote=row['original_quote']))
            if name in ('direction','statistical_status') and field['value'] not in (None,'unknown','not_reported') and result['result_sentence_id'] not in field['sentence_ids']:
                check['errors'].append(dict(code='finding_missing_result_anchor',field=name))
            fields[name]=dict(value=field['value'],anchors=anchors)
        if check['errors']:continue
        # 仅按明确的A/B引用取并集，不猜ID；顺序沿原文，不代表证据排名。
        ids=[r['span_id'] for r in records if r['sentence_id'] in union]
        proposition='; '.join(f'{name}={fields[name]["value"] if fields[name]["value"] is not None else "unknown"}'
            for name in ('population','intervention','comparator','outcome','outcome_measurement','direction','statistical_status'))
        proposal=dict(atomic_proposition=proposition,source_span_ids=ids,fields=fields,
            study_scope={k:None for k in I.schema()['$defs']['study_scope']['required']})
        check['assembly_pass']=True;check['context_scope']=item['context_scope'];out['assembled'].append(proposal)
        sources=[source(r) for r in records if r['document_id']==document_id]
        validation=I.receive(json.dumps(dict(claims=[proposal]),ensure_ascii=False),sources,corpus)
        check['shared_validation']=validation
        if not validation['accepted_claims']:
            check['errors']=[e for rec in validation['claim_checks'] for e in rec['errors']] or validation['errors'];continue
        claim=validation['accepted_claims'][0]
        if claim['claim_id'] in seen:check['errors'].append(dict(code='duplicate_claim'));continue
        seen.add(claim['claim_id']);check.update(accepted=True,claim_id=claim['claim_id']);out['accepted'].append(claim)
    return out
