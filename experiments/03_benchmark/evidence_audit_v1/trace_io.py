"""解析真实Trace并验证身份、来源、跨轮Query与调用日志；只保存轻量引用。"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from math import isfinite

from .sources import digest
from .checks import check_model_input

FIELDS = {
    'question_id':'trace.question_id → inputs/questions.jsonl',
    'original_question':'inputs/questions.jsonl.question；多数Trace不重复存题干',
    'actual_query':'trace.retrieval_query',
    'gap_used_for_this_query':'trace.query_gap_items',
    'judge_verdict':'trace.sufficiency / gap_items；无效原输出见judge_raw.text',
    'candidate_ids_text_rank_score':'trace.retrieval_hits[].candidate / rank / score',
    'setr_selection_order':'trace.setr_selected_ids；原始序列见setr_raw / setr_parser_audit',
    'extracted_this_turn':'trace.extracted_evidence；精确位置为Chunk内start/end',
    'accumulated_evidence':'trace.judge_evidence_view；失败前本轮可能为null',
    'final_reasoner_view':'trace.reasoner_evidence_view，仅到回答阶段时有值',
    'final_answer':'predictions.answer；G2的8次回答重放取model_calls.output_check.value',
    'score_and_gold':'evaluation/labels.jsonl离线连接；不会写入模型输入',
    'invalid_reason':'trace.stop_reason / format_error；预测stop_reason/sample_error辅助',
    'actual_prompts_budgets_tokens_latency':'model_calls.jsonl.messages/config/input_tokens/output_tokens/elapsed_seconds',
}


def full_query(question, gaps):
    if not gaps:
        return question
    return question+'\n\nMISSING INFORMATION TO RETRIEVE:\n'+'\n\n'.join(
        f'Gap {i}:\nTarget: {g["target"]}\nSlot: {g["slot"]}\nRequirement: {g["description"]}'
        for i,g in enumerate(gaps,1))


def check_query(question, current, previous):
    gaps = current.get('query_gap_items')
    if gaps is None:
        raise ValueError('Missing query_gap_items')
    if gaps != (previous.get('gap_items') or [] if previous else []):
        raise ValueError('Next query does not use the latest accepted Gap')
    if current.get('query_mode') != 'full_gap_v1' or current['retrieval_query'] != full_query(question,gaps):
        raise ValueError('Actual query differs from original question plus all complete gap descriptions')
    return True


def evidence_record(value, corpus, *, selected=None, history=None):
    cid = value['candidate_id']
    if cid not in corpus:
        raise ValueError('Unmapped evidence chunk ID: '+cid)
    chunk=corpus[cid];start,end=value['start'],value['end']
    if (type(start) is not int or type(end) is not int or not 0<=start<end<=len(chunk['text'])
            or chunk['text'][start:end] != value['text'] or value['source'] != chunk['source']):
        raise ValueError('Evidence quote/offset/source mapping error')
    if selected is not None and cid not in selected:
        raise ValueError('Extractor evidence is not from a selected chunk')
    if history is not None and cid not in history:
        raise ValueError('Evidence source was never retrieved')
    return dict(evidence_id=value['evidence_id'], candidate_id=cid, document_id=chunk['source']['document_id'],
                start=start,end=end,text_sha256=digest(value['text']),corpus_ref=chunk['_ref'])


def normalize_trace(trace, ref, data, *, previous=None, history=None):
    qid=trace['question_id'];question=data['questions'][qid][0]['question'];corpus=data['corpus']
    check_query(question,trace,previous)
    hits=trace.get('retrieval_hits')
    if hits is None:
        raise ValueError('Finalized QA contains no retrieval result record')
    if [h['rank'] for h in hits]!=list(range(1,len(hits)+1)) or len(hits)>20:
        raise ValueError('Invalid retrieval rank or candidate budget')
    candidates=[]
    for hit in hits:
        candidate=hit['candidate'];cid=candidate['candidate_id'];original=corpus.get(cid)
        if original is None or candidate['text']!=original['text'] or candidate['source']!=original['source']:
            raise ValueError('Candidate ID/text/source mapping error')
        score=hit.get('score')
        if score is not None and (isinstance(score,bool) or not isinstance(score,(int,float)) or not isfinite(score)):
            raise ValueError('Invalid retrieval score')
        candidates.append(dict(candidate_id=cid,document_id=original['source']['document_id'],
                               rank=hit['rank'],score=score,corpus_ref=original['_ref']))
    ids=[c['candidate_id'] for c in candidates]
    if len(ids)!=len(set(ids)):
        raise ValueError('Duplicate retrieved chunk ID within one round')
    selected=trace.get('setr_selected_ids') or []
    if len(set(selected))!=len(selected) or not set(selected)<=set(ids):
        raise ValueError('Selected ID is duplicate or not retrieved')
    pool=trace.get('candidate_pool')
    if pool is not None:
        poolids=[p['candidate_id'] if isinstance(p,dict) else p for p in pool]
        if poolids!=ids:
            raise ValueError('A-strategy candidate pool differs from retrieval order')
    history=set(history or [])|set(ids)
    extracted=[evidence_record(e,corpus,selected=set(selected),history=history) for e in trace.get('extracted_evidence') or []]
    view=[evidence_record(e,corpus,history=history) for e in trace.get('judge_evidence_view') or []]
    reasoner=[evidence_record(e,corpus,history=history) for e in trace.get('reasoner_evidence_view') or []]
    if len({e['evidence_id'] for e in view})!=len(view):
        raise ValueError('Duplicate accumulated evidence identity')
    # A策略累计视图只在成功更新后可用，失败时null不能伪装成真实空证据。
    if trace.get('judge_evidence_view') is not None:
        past={e['evidence_id'] for e in (previous or {}).get('judge_evidence_view') or []}
        if not past<={e['evidence_id'] for e in view}:
            raise ValueError('A-strategy cumulative evidence unexpectedly shrank')
    flags={field: ('absent' if field not in trace else 'null' if trace[field] is None else 'present')
           for field in ['retrieval_query','query_gap_items','retrieval_hits','setr_selected_ids','setr_raw',
                         'extracted_evidence','sentence_map','judge_evidence_view','judge_raw','sufficiency',
                         'gap_items','reasoner_evidence_view','reasoner_raw','judge_messages']}
    return dict(question_id=qid,question_sha256=digest(question),round=trace['turn'],trace_ref=ref,query=trace['retrieval_query'],
                query_mode=trace['query_mode'],query_gap_items=trace['query_gap_items'],
                judge=dict(sufficient=trace.get('sufficiency'),gap_items=trace.get('gap_items')),
                retrieved=candidates,selected_ids=selected,setr_order_kind='emitted_preference_order_not_gold_ranking',
                extracted=extracted,accumulated=view,reasoner_view=reasoner,
                accumulated_view_available=trace.get('judge_evidence_view') is not None,
                invalid_reason=trace.get('format_error'),stop_reason=trace.get('stop_reason'),
                field_availability=flags)


def parse_baseline(store, baseline, data):
    """按已确认的owner过滤其他未完成/旧题；每轮精确连接。"""
    turns=defaultdict(list);histories=defaultdict(set);fields=defaultdict(Counter)
    folders=sorted({x['folder'] for x in baseline['owners'].values()})
    for folder in folders:
        previous={}
        for trace,ref in store.rows(store.path(folder)/'traces.jsonl',tolerate_unfinished_tail=True,kind='selected_trace_source'):
            qid=trace.get('question_id')
            if qid not in baseline['owners'] or baseline['owners'][qid]['folder']!=folder:
                continue
            expected=len(turns[qid])+1
            if trace['turn']!=expected:
                raise ValueError('Duplicate or missing query round: '+qid)
            normal=normalize_trace(trace,ref,data,previous=previous.get(qid),history=histories[qid])
            turns[qid].append(normal)
            histories[qid].update(x['candidate_id'] for x in normal['retrieved'])
            previous[qid]={'gap_items':trace.get('gap_items'),
                           'judge_evidence_view':[{'evidence_id':e['evidence_id']} for e in trace.get('judge_evidence_view') or []]}
            for key,availability in normal['field_availability'].items():fields[key][availability]+=1
    if set(turns)!=set(baseline['predictions']):
        raise ValueError('Prediction has no Trace')
    for qid,(prediction,_) in baseline['predictions'].items():
        if len(turns[qid])!=prediction['turns']:
            raise ValueError('Prediction round count differs from Trace')
        final=[evidence_record(e,data['corpus'],history=histories[qid]) for e in prediction.get('final_evidence') or []]
        lastview=next((t['accumulated'] for t in reversed(turns[qid]) if t['accumulated_view_available']),[])
        if [e['evidence_id'] for e in final]!=[e['evidence_id'] for e in lastview]:
            raise ValueError('Final evidence differs from final accepted cumulative view')
    return turns,fields


def parse_calls(store, baseline, data):
    calls=defaultdict(list);profiles={};folders=sorted({x['folder'] for x in baseline['owners'].values()})
    def add(call,ref,override=False):
        qid=call['question_id'];messages=call.get('messages',[])
        if not messages:raise ValueError('Selected call lacks actual model messages')
        input_checked=check_model_input(messages,data['questions'][qid][0]['question'])
        system='\n'.join(m['content'] for m in messages if m['role']=='system')
        user='\n'.join(m['content'] for m in messages if m['role']=='user')
        profile='official_question_context_text' if user.startswith('QUESTION:') or user.startswith('QUESTION\n') else 'pipeline_evidence_json' if user.lstrip().startswith('{') else 'other_or_unavailable'
        config=call.get('config')
        key=digest(dict(role=call['role'],asset=call.get('asset_id'),config=config,system=system,input_profile=profile,
                        generation_options=call.get('generation_options')))
        if key not in profiles:
            profiles[key]=dict(role=call['role'],asset=call.get('asset_id'),config=config,
                               system_prompt=system if call['role']=='judge' else None,
                               system_sha256=digest(system),input_profile=profile,
                               generation_options=call.get('generation_options'),count=0)
        profiles[key]['count']+=1
        calls[qid].append(dict(role=call['role'],input_tokens=call.get('input_tokens'),output_tokens=call.get('output_tokens'),
                               elapsed_seconds=call.get('elapsed_seconds'),generated=call.get('raw') is not None,
                               profile_id=key,call_ref=ref,pipeline_turn=call.get('pipeline_turn'),
                               input_fields_checked=input_checked,
                               answer_override=override))
    for folder in folders:
        path=store.path(folder)/'model_calls.jsonl'
        if not path.exists():
            store.issues.append(dict(kind='missing_model_calls',path=store.relative(path)));continue
        for call,ref in store.rows(path,tolerate_unfinished_tail=True,kind='selected_model_call_source'):
            qid=call.get('question_id')
            if qid in baseline['owners'] and baseline['owners'][qid]['folder']==folder:add(call,ref)
    for call,ref in baseline['overrides'].values():add(call,ref,True)
    return calls,profiles


def verify_partner_requests(store, baseline, turns):
    """验证日志中的真实POST请求query未被离线适配器改写；不发请求。"""
    checked=set();settings={}
    for folder in sorted({x['folder'] for x in baseline['owners'].values()}):
        path=store.path(folder)/'retrieval/retrieval_results.jsonl'
        if not path.exists():
            store.issues.append(dict(kind='partner_request_log_unavailable',path=store.relative(path)));continue
        raw=store.path(folder)/'retrieval/raw_responses.jsonl'
        if raw.exists():store.register(raw,'partner_original_responses')
        for row,ref in store.rows(path,tolerate_unfinished_tail=True,kind='partner_request_response_mapping'):
            qid=row.get('question_id')
            if qid not in baseline['owners'] or baseline['owners'][qid]['folder']!=folder:continue
            index=row['turn']-1
            if not 0<=index<len(turns[qid]):raise ValueError('Partner turn mapping error')
            t=turns[qid][index];request=row['request']
            if request.get('queries')!=[t['query']]:raise ValueError('Partner actual POST query differs from Trace')
            if row.get('original_question') is not None and digest(row['original_question'])!=t['question_sha256']:
                raise ValueError('Unexpected original question')
            if [h['candidate']['candidate_id'] for h in row['retrieval_hits']] != [h['candidate_id'] for h in t['retrieved']]:
                raise ValueError('Partner candidate order differs from Trace')
            key=(qid,index)
            if key in checked:raise ValueError('Duplicate selected partner request record')
            checked.add(key)
            config={k:v for k,v in request.items() if k!='queries'}
            settings[digest(config)]=config
    expected=sum(map(len,turns.values()))
    return dict(verified=len(checked),expected=expected,complete=len(checked)==expected,settings=list(settings.values()))
