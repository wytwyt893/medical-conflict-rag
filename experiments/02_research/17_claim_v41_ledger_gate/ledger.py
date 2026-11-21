"""冻结A候选的结果账本；共享13 Schema负责最终Claim，不改旧接口。"""
from copy import deepcopy
from importlib import import_module
import json
import re
import time

W=import_module('experiments.02_research.16_claim_v4_decoupled.run')
P,I,D,S,K,R=W.P,W.I,W.D,W.S,W.K,W.R
STATES=('pending','linked','needs_review','missing_linking_output','insufficient_local_evidence','rejected')
CORE={'population','intervention','comparator','outcome','outcome_measurement','direction','statistical_status'}
SEMANTIC={'direction','statistical_status'}

def fields():return I.schema()['$defs']['fields']['required']
def enum(name):
    ref=I.schema()['$defs']['fields']['properties'][name]['$ref'].split('/')[-1]
    return I.schema()['$defs'][ref]['properties']['value']['enum']

def gate1(a_rows,records):
    lookup={r['sentence_id']:r for r in records};ledger=[];seen=set()
    for doc in a_rows:
        for r in doc['validation']['accepted']:
            rid=r['result_ref']
            if not isinstance(rid,str) or not rid or rid in seen:raise I.IdentityError('Frozen Result ID missing or duplicate')
            seen.add(rid);sid=r['result_sentence_id'];source=lookup.get(sid);errors=[]
            if source is None:errors.append('unknown_sentence_id')
            elif source['document_id']!=doc['document_id'] or source!=r['source']:errors.append('source_identity_mismatch')
            if r['measurement_type'] not in P.MEASUREMENTS:errors.append('invalid_measurement_type')
            if r['result_kind'] not in P.KINDS:errors.append('invalid_result_kind')
            ledger.append(dict(result_id=rid,document_id=doc['document_id'],result_sentence_ids=[sid],
                source_chunk_ids=[source['chunk_id']] if source else [],source_span_ids=[source['span_id']] if source else [],
                result_kind=r['result_kind'],measurement_type=r['measurement_type'],gate_1_status='rejected' if errors else 'passed',
                stage_a_status='rejected' if errors else 'needs_review',stage_b_status='pending',assembly_status='pending',
                gap_type='invalid_frozen_result' if errors else None,unresolved_reasons=errors,
                stage_a_semantics_verified=False,human_verified=False,local_recheck_count=0))
    return ledger

def obj(properties,required=None):
    return dict(type='object',properties=properties,required=list(properties) if required is None else required,additionalProperties=False)
def arr(item):return dict(type='array',items=item)
def st():return dict(type='string',minLength=1)

def output_schema():
    field=dict(type='string',enum=fields());ids=dict(type='array',items=st(),uniqueItems=True)
    link=obj(dict(field=field,sentence_ids=ids,text=st(),value=dict(type='string'),normalized_value=st()),['field','sentence_ids'])
    unknown=obj(dict(field=field,reason=st()))
    unresolved=obj(dict(field=field,sentence_ids=dict(type='array',items=st(),uniqueItems=True),reason=st()))
    result=obj(dict(result_id=st(),status=dict(type='string',enum=['linked','needs_review','insufficient_local_evidence','rejected']),
        links=arr(link),unknown_fields=arr(unknown),not_applicable_fields=arr(unknown),unresolved_fields=arr(unresolved),reason=dict(type='string')))
    return obj(dict(results=arr(result)))

def messages(question,records,document_id,ledger):
    system='''Link the FROZEN Stage A candidates to evidence in this same paper. Stage A labels are unverified; do not invent additional Result IDs. Return one result record for EVERY provided result_id, even if it is a methods sentence or cannot be linked. In that case use needs_review/insufficient_local_evidence and explicit unresolved fields/reasons; never silently drop it.
One link is ONE field of ONE outcome result. Literal fields use text: a short EXACT case-sensitive contiguous phrase from a cited sentence, NOT an entire sentence or a paraphrase. A normalized_value may separately describe meaning; it is never a quote. Direction/statistical_status instead use value from the given enum and cite the actual result sentence. Include other same-paper sentences to supply necessary conditions, without merging outcomes, studies, subgroups or measurement types. Nonsignificance is not proof of no effect.
Account for EACH field exactly once in links, unknown_fields, not_applicable_fields, or unresolved_fields. Unknown means you did not find its evidence, NOT that it is proven unreported. Give a reason. Do not mark a field unknown/not_applicable if explicit supporting information is present. An unresolved field can cite existing sentences when interpretation is unclear. Never omit keys to mean unknown. Use empty arrays when appropriate.
Do not produce final Claim Schema, source_span_ids, quotes of whole sentences, offsets, an answer, or extra keys. No external search. Output JSON only. All source IDs must come from the current paper. Result status/semantic fields are proposals, not verified medical facts.
FIELDS: '''+json.dumps(fields())+'\nDIRECTION: '+json.dumps(enum('direction'))+'\nSTATISTICS: '+json.dumps(enum('statistical_status'))+'\nOUTPUT_SCHEMA: '+json.dumps(output_schema(),ensure_ascii=False)
    current=[r for r in ledger if r['document_id']==document_id and r['gate_1_status']=='passed']
    payload=dict(question=question,document_id=document_id,results=[{k:r[k] for k in ('result_id','result_sentence_ids','measurement_type','result_kind')} for r in current],
        sentences=[dict(sentence_id=r['sentence_id'],text=r['original_quote']) for r in records if r['document_id']==document_id])
    D.clean(payload)
    return [dict(role='system',content=system),dict(role='user',content=json.dumps(payload,ensure_ascii=False))]

def evidence_hints(records,doc,field):
    # 仅保守提示，不能将无匹配当成未报告；不自动生成字段值或链接。
    pattern={'dosage':r'\b\d+(?:\.\d+)?\s*(?:mg|mcg|µg|g)\b','follow_up':r'\b\d+[ -](?:week|month|year)s?\b'}.get(field)
    return [r['sentence_id'] for r in records if r['document_id']==doc and pattern and re.search(pattern,r['original_quote'],re.I)]

def check_field(name,entries,result,records):
    lookup={r['sentence_id']:r for r in records};doc=result['document_id']
    base=dict(result_id=result['result_id'],document_id=doc,field=name,origin=None,status='pending',gap_type=None,
        errors=[],literal_value=None,normalized_value=None,semantic_value=None,sentence_ids=[],source_anchors=[],literal_occurrences=[],
        serialize_unknown=False,blocking=True,medical_correct=None)
    if not entries:return dict(base,origin='missing',status='rejected',gap_type='missing_output_field',errors=['missing_output_field'])
    if len(entries)!=1:return dict(base,origin='duplicate',status='rejected',gap_type='missing_output_field',errors=['duplicate_field_accounting'])
    origin,item=entries[0];base.update(origin=origin,sentence_ids=item.get('sentence_ids',[]),reason=item.get('reason'),normalized_value=item.get('normalized_value'))
    if origin=='links':
        base['semantic_value']=item.get('value') if name in SEMANTIC else None
        base['literal_value']=item.get('text') if name not in SEMANTIC else None
        key='value' if name in SEMANTIC else 'text'
        if key not in item:return dict(base,status='rejected',gap_type='missing_output_field',errors=['missing_'+key+'_key'])
    for sid in base['sentence_ids']:
        if sid not in lookup:base['errors'].append('unknown_sentence_id')
        elif lookup[sid]['document_id']!=doc:base['errors'].append('cross_document_reference')
    if base['errors']:return dict(base,status='rejected',gap_type='missing_evidence_link')
    if origin=='unresolved_fields':
        return dict(base,status='needs_review',gap_type='semantic_uncertainty' if base['sentence_ids'] else 'missing_evidence_link')
    if origin in ('unknown_fields','not_applicable_fields'):
        hints=evidence_hints(records,doc,name);base['known_evidence_hint_ids']=hints
        # 明确未知可以序列化，但绝不把遗漏变未知；核心字段或已见线索仍阻止组装。
        blocking=name in CORE or bool(hints)
        return dict(base,status='needs_review',gap_type='missing_evidence_link' if origin=='unknown_fields' or blocking else 'semantic_uncertainty',
            errors=['evidence_hint_requires_link'] if hints else [],serialize_unknown=not blocking,blocking=blocking,
            absence_confirmed=False)
    if not base['sentence_ids']:return dict(base,status='rejected',gap_type='missing_evidence_link',errors=['empty_evidence_link'])
    if name in SEMANTIC:
        value=item.get('value');base['semantic_value']=value
        if 'text' in item or value not in enum(name):base['errors'].append('invalid_semantic_value')
        if value in (None,'unknown','not_reported'):
            return dict(base,status='needs_review',gap_type='semantic_uncertainty',errors=base['errors']+['known_link_requires_known_enum'])
        if not set(result['result_sentence_ids'])&set(base['sentence_ids']):base['errors'].append('missing_actual_result_anchor')
    else:
        text=item.get('text');base['literal_value']=text
        if 'value' in item or not isinstance(text,str) or not text:base['errors'].append('missing_exact_literal')
        if isinstance(text,str) and text:
            for sid in base['sentence_ids']:
                row=lookup[sid];quote=row['original_quote'];starts=[m.start() for m in re.finditer(re.escape(text),quote)]
                for start in starts:base['literal_occurrences'].append(dict(sentence_id=sid,character_start=row['character_start']+start,character_end=row['character_start']+start+len(text),quote=text))
                if name in ('population','outcome','outcome_measurement','intervention','comparator','disease_stage') and text.strip()==quote.strip():base['errors'].append('whole_sentence_field_value')
            if not base['literal_occurrences']:base['errors'].append('literal_not_in_cited_sentence')
            base['localization_status']='all_matching_offsets_recorded' if len(base['literal_occurrences'])>1 else 'unique_match'
    if base['errors']:
        return dict(base,status='needs_review' if 'ambiguous_literal_occurrence' in base['errors'] else 'rejected',
            gap_type='semantic_uncertainty' if 'ambiguous_literal_occurrence' in base['errors'] else 'missing_evidence_link')
    base['source_anchors']=[dict(span_id=lookup[s]['span_id'],quote=lookup[s]['original_quote']) for s in base['sentence_ids']]
    return dict(base,status='linked',blocking=False)

def assemble_one(result,field_checks,records,corpus):
    if any(f['blocking'] for f in field_checks):return dict(status='rejected',proposal=None,shared_validation=None,accepted=[])
    lookup={r['sentence_id']:r for r in records};ids=set(result['result_sentence_ids']);values={}
    for f in field_checks:
        ids.update(f['sentence_ids']);value=f['semantic_value'] if f['field'] in SEMANTIC else f['literal_value']
        values[f['field']]=dict(value=value,anchors=f['source_anchors'])
    source_ids=[r['span_id'] for r in records if r['sentence_id'] in ids]
    proposition='; '.join(f'{name}={values[name]["value"] if values[name]["value"] is not None else "unknown"}' for name in ('population','intervention','comparator','outcome','outcome_measurement','direction','statistical_status'))
    proposal=dict(atomic_proposition=proposition,source_span_ids=source_ids,fields=values,
        study_scope={k:None for k in I.schema()['$defs']['study_scope']['required']})
    raw=I.receive(json.dumps(dict(claims=[proposal]),ensure_ascii=False),[P.source(r) for r in records if r['document_id']==result['document_id']],corpus)
    return dict(status='needs_review' if raw['accepted_claims'] else 'rejected',proposal=proposal,shared_validation=raw,accepted=raw['accepted_claims'])

def receive(raw,ledger,records,doc,corpus):
    current=deepcopy([r for r in ledger if r['document_id']==doc]);items=None;errors=[]
    try:
        value=I.strict_json(raw);header=output_schema();header['properties']['results']['items']={}
        errors=I.schema_errors(value,header)
        if not errors:items=value['results']
    except ValueError as exc:errors=[dict(code='invalid_json_or_finish',detail=str(exc))]
    grouped={};orphans=[]
    for item in items or []:
        rid=item.get('result_id') if isinstance(item,dict) else None
        if rid not in {r['result_id'] for r in current}:orphans.append(dict(raw=item,error='unknown_result_id'));continue
        grouped.setdefault(rid,[]).append(item)
    field_checks=[];assemblies=[]
    for result in current:
        rid=result['result_id'];rows=grouped.get(rid,[])
        if result['gate_1_status']!='passed':continue
        if errors or len(rows)!=1:
            code='invalid_output_envelope' if errors else ('missing_linking_output' if not rows else 'duplicate_result_id')
            result.update(stage_b_status='missing_linking_output' if not rows else 'rejected',assembly_status='rejected',gap_type=code,
                unresolved_reasons=[code],b_returned=bool(rows),field_accounting_complete=False,first_failure=code)
            assemblies.append(dict(result_id=rid,status='rejected',first_failure=code,accepted=[]));continue
        item=rows[0];syntax=I.schema_errors(item,output_schema()['properties']['results']['items'])
        if syntax:
            code='missing_output_field' if any(e['code']=='required' for e in syntax) else 'invalid_output_field'
            result.update(stage_b_status='rejected',assembly_status='rejected',gap_type=code,unresolved_reasons=syntax,b_returned=True,field_accounting_complete=False,first_failure=code)
            assemblies.append(dict(result_id=rid,status='rejected',first_failure='result_schema_error',errors=syntax,accepted=[]));continue
        entries={name:[] for name in fields()}
        for group in ('links','unknown_fields','not_applicable_fields','unresolved_fields'):
            for entry in item[group]:entries[entry['field']].append((group,entry))
        checks=[check_field(name,entries[name],result,records) for name in fields()];field_checks+=checks
        complete=all(len(entries[n])==1 for n in fields());blocking=any(f['blocking'] for f in checks)
        if item['status'] in ('rejected','insufficient_local_evidence'):blocking=True
        assembly=assemble_one(result,checks,records,corpus) if not blocking else dict(status='rejected',proposal=None,shared_validation=None,accepted=[])
        assemblies.append(dict(result_id=rid,**assembly,semantic_verification='pending',human_verified=False))
        gaps=[f['gap_type'] for f in checks if f['gap_type']];reasons=[dict(field=f['field'],gap_type=f['gap_type'],errors=f['errors']) for f in checks if f['gap_type']]
        if item['status'] in ('rejected','insufficient_local_evidence'):reasons.insert(0,dict(result_status=item['status'],reason=item['reason']));gaps.insert(0,item['status'])
        first=item['status'] if item['status'] in ('rejected','insufficient_local_evidence') else next((g for g in ('missing_output_field','missing_evidence_link','semantic_uncertainty') if any(f['blocking'] and f['gap_type']==g for f in checks)),None)
        result.update(stage_b_status=item['status'] if not blocking else ('insufficient_local_evidence' if item['status']=='insufficient_local_evidence' else 'needs_review'),
            assembly_status=assembly['status'],gap_type=first or (gaps[0] if gaps else None),unresolved_reasons=reasons,b_returned=True,
            field_accounting_complete=complete,fields_with_grounded_links=sum(f['status']=='linked' for f in checks),
            fields_serialized_explicit_unknown=sum(f['serialize_unknown'] for f in checks),
            claim_ids=[c['claim_id'] for c in assembly['accepted']],
            normalized_values={f['field']:f['normalized_value'] for f in checks if f['normalized_value'] is not None},
            first_failure=first or (item['status'] if item['status'] in ('rejected','insufficient_local_evidence') else None),program_claim_accepted=bool(assembly['accepted']))
    return dict(proposed_count=None if items is None else len(items),ledger=current,field_diagnostics=field_checks,assembly_validation=assemblies,
        output_errors=errors,orphan_results=orphans,medical_accuracy=None)

def local_recheck(result,field_check,records):
    """可选的一次精确短语局部补查。仅返回候选位置，不换引用、不解除拒收。"""
    if result['local_recheck_count']>=1:raise PermissionError('One local recheck per result, no automatic retry')
    result['local_recheck_count']=1
    start=time.monotonic();text=field_check.get('literal_value');matches=[]
    if isinstance(text,str) and text:
        for row in records:
            if row['document_id']==result['document_id'] and text in row['original_quote']:matches.append(dict(sentence_id=row['sentence_id'],original_quote=row['original_quote']))
    return dict(result_id=result['result_id'],field=field_check['field'],local_recheck_count=1,
        scope='same_selected_chunk_registry_only',matches=matches,resolved_gaps=0,applied_changes=0,model_calls=0,
        cpu_seconds=time.monotonic()-start,requires_source_review=True)
