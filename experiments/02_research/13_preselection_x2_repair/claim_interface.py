"""共享原始输出Schema、逐Claim验收及当前证据Judge输入；导入不加载模型。"""
from __future__ import annotations
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
import re
import sys
import tomllib

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
D=import_module('experiments.02_research.12_multispan_review_pilot.domain')
S=import_module('experiments.02_research.12_multispan_review_pilot.smoke')
from medical_conflict_rag.adapters import strict_json
from medical_conflict_rag.contracts import RawOutput,IdentityError,OutputFormatError

SCHEMA_PATH=Path(__file__).with_name('claim_output.schema.json')

def schema():
    spec=json.loads(SCHEMA_PATH.read_text())
    supported={'$schema','$defs','$ref','title','description','type','enum','properties','required','additionalProperties','items','minLength','minItems','maxItems','uniqueItems'}
    def check(node):
        if set(node)-supported:raise ValueError('Unsupported Schema keyword: '+str(set(node)-supported))
        for group in ('properties','$defs'):
            for child in node.get(group,{}).values():check(child)
        if 'items' in node:check(node['items'])
    check(spec)
    if set(spec['$defs']['fields']['required'])!=set(D.FIELDS):raise ValueError('Raw/canonical medical fields have drifted')
    if set(spec['$defs']['direction_field']['properties']['value']['enum'])!={None,*D.K.DIRECTIONS}:raise ValueError('Raw/canonical direction enums have drifted')
    return spec

def schema_errors(value,rule=None,path='$',root=None):
    """验证本项目Schema使用的明确子集；非完整JSON Schema引擎，不请求外部资源。"""
    if rule is None:rule=schema()
    if root is None:root=rule
    if '$ref' in rule:
        target=root
        if not rule['$ref'].startswith('#/'):raise ValueError('External schema references are forbidden')
        for part in rule['$ref'][2:].split('/'):target=target[part]
        return schema_errors(value,target,path,root)
    errors=[]
    def add(code,detail):errors.append(dict(stage='schema',path=path,code=code,detail=detail))
    typ=rule.get('type')
    if typ:
        types=[typ] if isinstance(typ,str) else typ
        match={'object':isinstance(value,dict),'array':isinstance(value,list),'string':isinstance(value,str),
            'null':value is None,'integer':type(value) is int,'boolean':type(value) is bool}
        if not any(match.get(t,False) for t in types):
            add('type','expected '+str(types)+', got '+type(value).__name__);return errors
    if 'enum' in rule and not any(type(value) is type(v) and value==v for v in rule['enum']):add('enum','value outside allowed enum')
    if isinstance(value,str) and len(value)<rule.get('minLength',0):add('minLength','empty string is not allowed')
    if isinstance(value,list):
        if len(value)<rule.get('minItems',0):add('minItems','too few items')
        if len(value)>rule.get('maxItems',float('inf')):add('maxItems','too many items; not truncated')
        if rule.get('uniqueItems') and len({json.dumps(v,sort_keys=True,ensure_ascii=False) for v in value})!=len(value):add('uniqueItems','duplicate items')
        if 'items' in rule:
            for i,v in enumerate(value):errors.extend(schema_errors(v,rule['items'],f'{path}[{i}]',root))
    if isinstance(value,dict):
        for key in rule.get('required',[]):
            if key not in value:add('required','missing '+key)
        properties=rule.get('properties',{})
        if rule.get('additionalProperties') is False:
            for key in sorted(set(value)-set(properties)):add('additionalProperties','unexpected '+key)
        for key in sorted(value.keys()&properties.keys()):errors.extend(schema_errors(value[key],properties[key],path+'.'+key,root))
    return errors

def verify_registry(spans,corpus):
    registry={}
    for source in spans:
        if source['span_id'] in registry:raise IdentityError('Duplicate/conflicting supplied Span ID')
        D.K.verify_source(source,corpus)
        if D.span({k:v for k,v in source.items() if k!='span_id'})['span_id']!=source['span_id']:raise IdentityError('Supplied Span identity changed')
        registry[source['span_id']]=source
    return registry

def receive(text,spans,corpus,finish_reason='stop'):
    """不修JSON、不猜ID、不清除unsupported字段；失败只隔离到所属Claim。"""
    registry=verify_registry(spans,corpus);spec=schema()
    envelope=dict(status='received',json_valid=False,proposed_count=None,schema_pass=0,source_pass=0,
        fields_pass=0,accepted_claims=[],claim_checks=[],errors=[],human_verified=False,medical_accuracy=None)
    try:value=strict_json(RawOutput(text,finish_reason))
    except ValueError as exc:
        error=dict(stage='json',path='$',code='invalid_json_or_finish',detail=str(exc))
        try:json.loads(text)
        except json.JSONDecodeError as loc:error.update(detail=str(loc),raw_excerpt=text[max(0,loc.pos-60):loc.pos+60])
        envelope.update(status='invalid_json',errors=[error]);return envelope
    envelope['json_valid']=True
    # 根结构单独验证，逐条结构单独验证，避免一条错误带走整窗口。
    header=deepcopy(spec);header['properties']['claims']['items']={}
    errors=schema_errors(value,header)
    if errors:envelope.update(status='invalid_envelope',errors=errors);return envelope
    envelope['proposed_count']=len(value['claims']);seen=set()
    for index,raw in enumerate(value['claims']):
        rec=dict(index=index,atomic_proposition=raw.get('atomic_proposition') if isinstance(raw,dict) else None,
            schema_pass=False,source_pass=False,fields_pass=False,accepted=False,errors=[])
        envelope['claim_checks'].append(rec)
        errors=schema_errors(raw,spec['$defs']['claim'],f'$.claims[{index}]',spec)
        rec['errors'].extend(errors)
        if errors:continue
        rec['schema_pass']=True;envelope['schema_pass']+=1
        ids=raw['source_span_ids'];sources=[];fp={};values={}
        def err(stage,path,code,detail):rec['errors'].append(dict(stage=stage,path=path,code=code,detail=detail))
        unknown=set(ids)-set(registry)
        if unknown:err('source','source_span_ids','unknown_span_id',str(sorted(unknown)));continue
        sources=[registry[sid] for sid in ids]
        if len({s['document_id'] for s in sources})!=1:err('source','source_span_ids','cross_document_claim','Separate different papers into different Claims');continue
        for key,v in raw['fields'].items():
            values[key]=v['value'];fp[key]=[]
            for ai,anchor in enumerate(v['anchors']):
                path=f'fields.{key}.anchors[{ai}]';sid=anchor['span_id'];quote=anchor['quote']
                if sid not in ids:
                    err('source',path,'anchor_outside_claim_sources','ID exists in window: '+str(sid in registry)+'; not added automatically');continue
                source=registry[sid]
                if quote not in source['quote']:err('source',path,'quote_not_verbatim','Quote differs from supplied original');continue
                positions=[m.start() for m in re.finditer('(?='+re.escape(quote)+')',source['quote'])]
                if len(positions)!=1:err('source',path,'ambiguous_quote_position','Use a longer unique quote; no guessed occurrence');continue
                start=source['span'][0]+positions[0]
                fp[key].append(dict(span_id=sid,quote=quote,span=[start,start+len(quote)]))
        if rec['errors']:continue
        rec['source_pass']=True;envelope['source_pass']+=1
        for key,v in values.items():
            anchors=fp[key]
            if v not in (None,'unknown','not_reported') and not anchors:err('field_support','fields.'+key,'missing_field_support','Known value needs a cited original quote')
            if (key in D.K.SLOTS or key=='outcome_measurement') and v is not None and not any(v in a['quote'] for a in anchors):
                err('field_support','fields.'+key,'value_not_in_anchor','Literal value is not in its cited text; not rewritten to unknown')
        for key,v in raw['study_scope'].items():
            if v is not None and not any(v in s['quote'] for s in sources):err('field_support','study_scope.'+key,'unsupported_study_scope','Study/subgroup ID not found in source')
        if rec['errors']:continue
        c=dict(claim_id='claim:'+D.K.E.digest(raw)[:24],atomic_proposition=raw['atomic_proposition'],source_spans=deepcopy(sources),field_provenance=fp,
            document_scope=dict(document_id=sources[0]['document_id'],**raw['study_scope'],same_study_status='needs_review' if len(sources)>1 else 'single_span'),
            context={k:values[k] for k in D.K.SLOTS},finding={k:values[k] or 'unknown' for k in ('direction','statistical_status')},
            outcome_measurement=values['outcome_measurement'],context_support_status='needs_review',atomicity='candidate_atomic',human_verified=False,label_tier='silver_unverified')
        try:D.validate_claim(c,corpus,allowed_span_ids=set(registry))
        except ValueError as exc:err('field_support','atomic_proposition','canonical_validation',str(exc));continue
        rec['fields_pass']=True;envelope['fields_pass']+=1
        if c['claim_id'] in seen:err('duplicate','claim_id','duplicate_claim','Exact repeat; one accepted copy retained');continue
        seen.add(c['claim_id']);rec.update(accepted=True,claim_id=c['claim_id']);envelope['accepted_claims'].append(c)
    envelope['status']='accepted_with_rejections' if any(not c['accepted'] for c in envelope['claim_checks']) else 'accepted'
    if not envelope['accepted_claims']:envelope['status']='no_valid_claims'
    return envelope

def prompt(spans,*,structured_decoding=False):
    if structured_decoding:raise NotImplementedError('Current local backend has no validated JSON-Schema constrained decoder')
    spec=schema();ids=[s['span_id'] for s in spans]
    if not ids:raise ValueError('Claim Builder requires actual source spans')
    spec['$defs']['span_id']['enum']=ids
    fields={k:dict(value='unknown' if k in {'direction','statistical_status'} else None,anchors=[]) for k in spec['$defs']['fields']['required']}
    example=dict(claims=[dict(atomic_proposition=spans[0]['quote'],source_span_ids=[ids[0]],fields=fields,
        study_scope=dict(study_id=None,comparison_id=None,subgroup_id=None))])
    assert not schema_errors(example,spec)
    instruction='''Extract at most three candidate atomic medical Claims from supplied source_spans only. Return one JSON object conforming to OUTPUT_SCHEMA, no Markdown or extra keys. Every field, INCLUDING direction and statistical_status, is an object with value and anchors: NEVER a bare string. Literal PICO and outcome_measurement values must be exact substrings of cited quotes. Direction/statistics values are enum labels, not verbatim text, but known labels need exact clinical evidence anchors. Do not treat no statistical significance as zero effect. Unknown fields must explicitly use null (context) or unknown (direction/statistics), with anchors=[]. Do not guess missing fields. Every anchor must name a supplied Span ID also listed in this Claim's source_span_ids; copy IDs exactly. Choose quotes that occur once within their parent span; keep IDs for every supporting span, including context. Keep separate studies, subgroups and outcomes in separate Claims. Same paper alone does not prove the same study or subgroup. Do not answer a Question, invent numerals, copy unstated conditions, grant human verification or evidence completeness. FORMAT_EXAMPLE uses a real supplied quote but unknown fields solely to demonstrate nesting; it is not a recommended clinical selection.'''
    return instruction+'\nOUTPUT_SCHEMA\n'+json.dumps(spec,ensure_ascii=False)+'\nFORMAT_EXAMPLE\n'+json.dumps(example,ensure_ascii=False)

def builder_messages(spans,corpus):
    verify_registry(spans,corpus)
    payload=dict(source_spans=spans);D.clean(payload)
    return [dict(role='system',content=prompt(spans)),dict(role='user',content=json.dumps(payload,ensure_ascii=False))]

def judge_request(data,claims):
    """只从当前有效Claim重建来源；空集合不生成Judge请求。"""
    if not claims:return dict(status='no_valid_evidence',messages=None,payload=None,model_call_required=False)
    corpus={c['candidate_id']:c for c in data['selected_chunks']};documents={};candidates={}
    for claim in claims:
        D.validate_claim(claim,corpus,allowed_span_ids={s['span_id'] for s in data['span_registry'].values()})
        for span in claim['source_spans']:
            chunk=corpus[span['chunk_id']];source=chunk['source'];doc=source['document_id']
            # 与主项目TextCatalog口径一致：原生date/section_path，不从历史Judge拷元数据。
            date=source.get('publication_date_as_released',source.get('date'))
            year=date[:4] if isinstance(date,str) and re.match(r'^(19|20)\d{2}(?:\D|$)',date) else None
            native=dict(document_id=doc,title=source.get('title') or (source.get('section_path') or [None])[0],
                publication_date_as_released=date,publication_year_as_released=year,
                confirmed_guideline_version=source.get('confirmed_guideline_version',source.get('version')),
                effective_date=chunk.get('structure_refs',{}).get('effective_at'),version_relationship=chunk.get('structure_refs',{}).get('version_relations'))
            if doc in documents and documents[doc]!=native:raise IdentityError('Conflicting native document metadata; no silent overwrite')
            documents[doc]=native
            candidates[span['chunk_id']]=dict(candidate_id=span['chunk_id'],document_id=doc,section_path=source.get('section_path',[]))
    payload={'ORIGINAL QUESTION':data['question'],'CONTEXT':deepcopy(claims),'SOURCE_METADATA':dict(documents=list(documents.values()),candidate_sources=list(candidates.values())),
        'REQUIREMENTS':S.requirements(data['question']),'RELATIONS':[]}
    D.clean(payload)
    return dict(status='ready',messages=S.messages(S.JUDGE_PROMPT,payload),payload=payload,model_call_required=True)

def run_x2(data,backend,tokenizer,builder_config,selector_config,judge_config,*,run_judge=True,approved=False):
    """可注入后端的独立X2接口；自身不加载模型，4窗口最多6次生成，无自动重试。"""
    real=getattr(backend,'model_weights_loaded',False) or getattr(backend,'gpu_used',False)
    if real and (not approved or not tomllib.loads(Path(__file__).with_name('experiment.toml').read_text())['gpu_approved']):
        raise PermissionError('New GPU pilot requires its own explicit approval; CPU replay does not authorize it')
    if len(data['windows'])>4:raise ValueError('This pilot permits at most four fixed windows')
    corpus={c['candidate_id']:c for c in data['selected_chunks']};windows=[];accepted={}
    for i,window in enumerate(data['windows'],1):
        spans=S.selected_sources(data,window['sentence_ids'])
        try:raw=backend.generate(builder_messages(spans,corpus),role='repair_X2_window_'+str(i),config=builder_config)
        except OutputFormatError as exc:
            windows.append(dict(window_id=window['window_id'],status='generation_format_error',error=str(exc)));continue
        result=receive(raw.text,spans,corpus,raw.finish_reason);windows.append(dict(window_id=window['window_id'],result=result,raw_output=dict(text=raw.text,finish_reason=raw.finish_reason)))
        for claim in result['accepted_claims']:accepted.setdefault(claim['claim_id'],claim)
    result=dict(window_results=windows,accepted_claims=list(accepted.values()),selected_claims=[],selection_executed=False,judge_executed=False,human_verified=False)
    if not accepted:return dict(result,status='no_valid_evidence',judge_request=judge_request(data,[]))
    payload=dict(ORIGINAL_QUESTION=data['question'],evidence_token_budget=D.CFG['evidence_token_budget'],
        candidates=[dict(claim=c,quoted_tokens_per_claim=S.quote_tokens(c['source_spans'],tokenizer)) for c in accepted.values()])
    selection=strict_json(backend.generate(S.messages(S.SELECT_PROMPT,payload),role='repair_X2_select',config=selector_config));result['selection_executed']=True
    ids=selection.get('selected_claim_ids')
    if set(selection)!={'selected_claim_ids'} or not isinstance(ids,list) or not all(isinstance(i,str) for i in ids) or len(set(ids))!=len(ids) or not set(ids)<=set(accepted):raise ValueError('Selector ID mapping mismatch; not repaired')
    selected=[accepted[i] for i in ids];S.budget([s for c in selected for s in c['source_spans']],tokenizer)
    request=judge_request(data,selected);result.update(selected_claims=selected,judge_request=request,status=request['status'])
    if not request['model_call_required'] or not run_judge:return result
    decision=strict_json(backend.generate(request['messages'],role='repair_J2',config=judge_config))
    check=S.validate_decision(decision,selected,request['payload']['REQUIREMENTS'],[])
    result.update(judge_executed=True,decision=decision,judge_validation=check);return result
