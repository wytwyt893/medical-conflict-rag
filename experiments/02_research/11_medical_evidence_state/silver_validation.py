"""Silver局部拒收：原始输出保留；无原句依据的字段显式置未知，不修医学结论。"""
from __future__ import annotations
from . import core as K


def requirements(value,question):
    if set(value)!={'requirements','answer_type','other_constraints'} or not isinstance(value['requirements'],dict) or not isinstance(value['other_constraints'],list):
        raise ValueError('Requirements raw schema invalid')
    if set(value['requirements'])!=set(K.SLOTS)|{'target_time'} or value['answer_type'] not in {'mcq','binary','comparative','open','unknown'}:
        raise ValueError('Requirements fields/enum invalid')
    rejected=[];result=dict(requirements={},answer_type=value['answer_type'],other_constraints=[])
    for field,text in value['requirements'].items():
        if text is not None and (not isinstance(text,str) or not text.strip() or text not in question):
            rejected.append(dict(field=field,proposed=text,reason='not_verbatim_in_question'));text=None
        result['requirements'][field]=text
    for text in value['other_constraints']:
        if isinstance(text,str) and text.strip() and text in question:result['other_constraints'].append(text)
        else:rejected.append(dict(field='other_constraints',proposed=text,reason='not_verbatim_in_question'))
    return result,rejected


def claim(semantic,source,corpus,question_id):
    fields={'unit_id','claim_kind',*K.SLOTS,'direction','direction_evidence','statistical_status','statistical_evidence'}
    if set(semantic)!=fields:raise ValueError('Raw Claim schema fields invalid')
    value=dict(semantic);rejected=[];text=source['quote']
    for field in (*K.SLOTS,'direction_evidence','statistical_evidence'):
        proposed=value[field]
        if proposed is not None and (not isinstance(proposed,str) or not proposed or proposed not in text):
            rejected.append(dict(field=field,proposed=proposed,reason='not_verbatim_in_this_quote'));value[field]=None
    if value['direction'] not in K.DIRECTIONS or (value['direction'] not in {'unknown','not_reported'} and not value['direction_evidence']):
        rejected.append(dict(field='direction',proposed=value['direction'],reason='no_supported_direction_anchor'));value['direction']='unknown';value['direction_evidence']=None
    if value['statistical_status'] not in {'unknown','not_reported','significant','not_significant','uncertain'} or (value['statistical_status'] not in {'unknown','not_reported'} and not value['statistical_evidence']):
        rejected.append(dict(field='statistical_status',proposed=value['statistical_status'],reason='no_supported_statistical_anchor'));value['statistical_status']='unknown';value['statistical_evidence']=None
    if value['claim_kind'] not in K.KINDS:raise ValueError('Raw claim_kind invalid')
    result=K.make_claim(source,corpus,origin='offline_pool_annotation_not_replay',semantic=value,question_id=question_id)
    result['issues']=rejected;result['raw_semantic_proposal']=semantic
    return result
