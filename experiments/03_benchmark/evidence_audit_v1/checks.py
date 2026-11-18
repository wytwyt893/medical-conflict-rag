"""标准库实现本包Schema用到的约束，并检查真实结构化模型输入未夹评分字段。"""
from __future__ import annotations

import json


def validate_schema(value,schema,path='$'):
    types=schema.get('type',[])
    if isinstance(types,str):types=[types]
    matches={'object':lambda x:isinstance(x,dict),'array':lambda x:isinstance(x,list),
             'string':lambda x:type(x) is str,'integer':lambda x:type(x) is int,
             'boolean':lambda x:type(x) is bool,'null':lambda x:x is None}
    if types and not any(matches[t](value) for t in types):raise ValueError(path+': schema type mismatch')
    if 'const' in schema and value!=schema['const']:raise ValueError(path+': schema const mismatch')
    if 'enum' in schema and value not in schema['enum']:raise ValueError(path+': schema enum mismatch')
    if 'minimum' in schema and value<schema['minimum']:raise ValueError(path+': below minimum')
    if isinstance(value,str) and len(value)<schema.get('minLength',0):raise ValueError(path+': string too short')
    if isinstance(value,list):
        if len(value)<schema.get('minItems',0):raise ValueError(path+': array too short')
        if schema.get('uniqueItems') and len({json.dumps(x,sort_keys=True) for x in value})!=len(value):raise ValueError(path+': duplicate item')
        if 'items' in schema:
            for i,item in enumerate(value):validate_schema(item,schema['items'],path+f'[{i}]')
    if isinstance(value,dict):
        if not set(schema.get('required',[]))<=set(value):raise ValueError(path+': missing required fields')
        props=schema.get('properties',{})
        if schema.get('additionalProperties') is False and not set(value)<=set(props):raise ValueError(path+': unknown fields')
        for name,child in props.items():
            if name in value:validate_schema(value[name],child,path+'.'+name)
    for child in schema.get('allOf',[]):
        if 'if' in child:
            try:validate_schema(value,child['if'],path)
            except ValueError:continue
            validate_schema(value,child.get('then',{}),path)
        else:validate_schema(value,child,path)
    return True


FORBIDDEN={'answer_as_released','correct_display_option','correct_original_option','explanation_as_released',
           'gold_passage_spans','relevant_document_ids','oracle_document_ids_as_released',
           'document_stances_as_released','source_concordance_as_released','gold_label','gold_answer'}


def check_model_input(messages,question):
    """检查结构字段，不因合法医学文字里出现yes/no/answer等词就报泄漏。"""
    checked=0
    def walk(value):
        if isinstance(value,dict):
            if set(value)&FORBIDDEN:raise ValueError('Scoring annotation found in model input')
            for child in value.values():walk(child)
        elif isinstance(value,list):
            for child in value:walk(child)
    for message in messages:
        if message['role']!='user':continue
        text=message['content']
        if text.lstrip().startswith('{'):
            payload=json.loads(text);walk(payload);checked+=1
            if 'ORIGINAL QUESTION' in payload and payload['ORIGINAL QUESTION']!=question:
                raise ValueError('Model question differs from input registry')
        elif text.startswith('QUESTION:\n'):
            prefix='QUESTION:\n'+question+'\n\nCONTEXT:\n'
            if not text.startswith(prefix):raise ValueError('Official Judge question is changed')
            # SOURCE/SOURCE_METADATA是JSON元数据；EVIDENCE正文原样保留，不据词汇猜泄漏。
            for line in text[len(prefix):].splitlines():
                for marker in ('SOURCE: ','SOURCE_METADATA: '):
                    if line.startswith(marker):walk(json.loads(line[len(marker):]))
            checked+=1
        else:
            if question not in text:raise ValueError('SetR input does not contain original question')
            checked+=1
    return checked
