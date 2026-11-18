#!/usr/bin/env python3
"""已授权单卡、总预算4 GPU小时；先6题Smoke，成功后处理72题。仅离线Silver，无训练/API。"""
from __future__ import annotations
from collections import Counter
from importlib import import_module
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import tomllib

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
K=import_module('experiments.02_research.11_medical_evidence_state.core')
V=import_module('experiments.02_research.11_medical_evidence_state.silver_validation')
from medical_conflict_rag.generation import TransformersChatBackend,GenerationConfig
from medical_conflict_rag.adapters import strict_json

REQUIREMENTS='''Return only JSON: {"requirements":{"population":null,"intervention":null,"comparator":null,"outcome":null,"dosage":null,"disease_stage":null,"follow_up":null,"guideline_version":null,"target_time":null},"answer_type":"unknown","other_constraints":[]}.
Use only the QUESTION, not medical knowledge. A non-null value must be a verbatim contiguous substring of the QUESTION, not a paraphrase. Extract the actual patient, treatments, comparator, outcome and requested version/time. Unknown=null. answer_type is mcq/binary/comparative/open/unknown. Other_constraints is a list of verbatim question substrings. Do not answer the question.'''
CLAIMS='''Return only JSON {"claims":[...]}, exactly one item per supplied unit_id. Every item MUST contain exactly these fields: unit_id, claim_kind, population, intervention, comparator, outcome, dosage, disease_stage, follow_up, guideline_version, direction, direction_evidence, statistical_status, statistical_evidence.
Read each quote independently. Context fields MUST be null or verbatim contiguous substrings of that quote. Never copy patient conditions from the question into a document claim. Do not infer unreported medicine, PICO, dates or versions. claim_kind: trial_result/guideline_recommendation/systematic_review_conclusion/other/unknown.
direction: higher/lower/no_significant_difference/uncertain_effect/insufficient_evidence/not_reported/unknown. Do not reverse treatment and comparator. No statistical significance is not proof of zero effect. If one quote has different directions for different outcomes and you cannot select an explicit one, use unknown. direction_evidence must be a verbatim quote substring for a reported direction; otherwise null.
statistical_status: significant/not_significant/uncertain/not_reported/unknown; statistical_evidence is an exact quote substring, otherwise null. Keep numerical values/units unchanged in copied text. Do not answer the QUESTION, assign human_verified, or decide evidence completeness.'''
RELATION='''Return only JSON {"relations":[{"pair_id":"P1","relation_type":"unknown","comparability":"unknown","mismatched_slots":[],"reason":"中文简短解释"}]} for every provided pair.
Types: supports/contradicts/context_differs/updates_or_supersedes/insufficient_comparison/unrelated/unknown. First check population, intervention, comparator, outcome, dosage, disease stage, follow-up, version and design comparability. Opposite wording or significant versus non-significant findings alone is NOT contradiction. A newer date alone is NOT supersession. Do not invent clinical conditions. comparability: comparable/limited/unknown/not_comparable. mismatched_slots can only contain population,intervention,comparator,outcome,dosage,disease_stage,follow_up,guideline_version. If unsure use unknown. No clinical Gold is provided.'''


class Backend(TransformersChatBackend):
    def generation_options(self,role,input_tokens):return {'num_beams':1,'use_model_defaults':False},{'purpose':'offline_silver_not_pipeline','adapter':None}


def gpu_state():
    result=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    processes=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
    uuids=subprocess.run(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],capture_output=True,text=True,check=True)
    busy={l.split(',')[0].strip() for l in processes.stdout.splitlines() if l.strip()}
    ids={int(l.split(',')[0]):l.split(',')[1].strip() for l in uuids.stdout.splitlines()}
    return [int(parts[0]) for line in result.stdout.splitlines() if len(parts:=[p.strip() for p in line.split(',')])==3
            and parts[1:]==['0','0'] and ids[int(parts[0])] not in busy]


def validate_requirements(value,question):
    if set(value)!={'requirements','answer_type','other_constraints'} or set(value['requirements'])!=set(K.SLOTS)|{'target_time'}:raise ValueError('Question requirements schema')
    if value['answer_type'] not in {'mcq','binary','comparative','open','unknown'}:raise ValueError('Answer type schema')
    for text in [*value['requirements'].values(),*value['other_constraints']]:
        if text is not None and (not isinstance(text,str) or not text or text not in question):raise ValueError('Requirement has no question anchor')
    K.clean_input(value);return value


def validate_relations(value,pairs):
    if set(value)!={'relations'} or not isinstance(value['relations'],list):raise ValueError('Relation schema')
    output={};expected={f'P{i+1}':p for i,p in enumerate(pairs)}
    for r in value['relations']:
        if set(r)!={'pair_id','relation_type','comparability','mismatched_slots','reason'} or r['pair_id'] not in expected or r['pair_id'] in output:raise ValueError('Relation mapping')
        if r['relation_type'] not in K.RELATIONS or r['comparability'] not in {'comparable','limited','unknown','not_comparable'} or not set(r['mismatched_slots'])<=set(K.SLOTS):raise ValueError('Relation enums')
        if r['relation_type']=='contradicts' and r['comparability']!='comparable':raise ValueError('Contradiction lacks comparability')
        original=expected[r['pair_id']]
        output[r['pair_id']]={**original,'relation_type':r['relation_type'],'comparability':r['comparability'],
            'mismatched_slots':r['mismatched_slots'],'unresolved_reason':r['reason'],'method':'qwen_silver_offline_only'}
    if set(output)!=set(expected):raise ValueError('Relations omitted pairs')
    return list(output.values())


def run(execute,attempt='02'):
    if not execute:raise ValueError('需要--execute-approved；本次用户已授权72题单卡4GPU小时')
    if attempt!='02':raise ValueError('Only explicit revised attempt02 is prepared; no automatic retries')
    root=K.RUN;out=root/'annotation_02';out.mkdir(exist_ok=False);statusfile=out/'annotation_status.json'
    if statusfile.exists():raise FileExistsError('已存在GPU状态，不自动重试或覆盖')
    tasks=[r for r in K.read_rows(root/'candidate_pools.jsonl') if not r['case_only']]
    if len(tasks)!=72:raise ValueError('Expected fixed72')
    smoke=[r for ds in K.E.DATASETS for r in [x for x in tasks if x['dataset']==ds][:2]]
    tasks=smoke+[x for x in tasks if x not in smoke]
    corpus={r['candidate_id']:r for r in K.read_rows(root/'corpus_subset.jsonl')}
    previous=json.loads((root/'annotation_status.json').read_text())
    if previous['state']!='stopped_smoke_quality':raise ValueError('Previous Smoke did not stop normally at quality gate')
    remaining_seconds=4*3600-previous['elapsed_gpu_seconds']
    if remaining_seconds<=0:raise ValueError('Total GPU budget already spent')
    status=dict(state='waiting_gpu',completed=0,total=72,smoke=6,gpu_hours_limit=4,previous_gpu_seconds=previous['elapsed_gpu_seconds'],
        remaining_gpu_seconds=remaining_seconds,attempted_jobs=0,valid_jobs=0,started_unix=time.time(),smoke_question_ids=[x['question_id'] for x in smoke],
        validation_policy='原始JSON保留；无本句原文依据字段显式拒收为null/unknown并列出原建议，不当作已验证医学结果')
    K.write_json(statusfile,status)
    first=gpu_state();print('第一次严格空卡',first,flush=True)
    if not first:status.update(state='blocked_gpu_busy');K.write_json(statusfile,status);return
    time.sleep(30);second=gpu_state();available=sorted(set(first)&set(second));print('第二次严格空卡',available,flush=True)
    if not available:status.update(state='blocked_gpu_changed');K.write_json(statusfile,status);return
    device=available[0];os.environ['CUDA_VISIBLE_DEVICES']=str(device)
    model=tomllib.loads((K.ROOT/'configs/local.toml').read_text())['models']['qwen3_4b_instruct_2507']
    model=Path(model);model=model if model.is_absolute() else K.ROOT/model
    cfg=json.loads((model/'config.json').read_text())
    if cfg.get('model_type')!='qwen3' or cfg.get('num_hidden_layers')!=36:raise ValueError('Unexpected Qwen asset identity')
    status.update(state='loading',physical_gpu=device,model_path=str(model),model_config_sha256=K.E.digest(cfg),execution_start_unix=time.time())
    K.write_json(statusfile,status);started=time.monotonic()
    def deadline(signum,frame):raise TimeoutError('4 GPU hour cap reached')
    signal.signal(signal.SIGALRM,deadline);signal.alarm(int(remaining_seconds))
    with (out/'model_calls.jsonl').open('x') as calls,(out/'silver_annotations.jsonl').open('x') as answers:
        current={}
        def sink(record):
            record.update(current);calls.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');calls.flush()
        try:
            backend=Backend.from_local(model,asset_id='qwen3_4b_instruct_2507_silver_base',model_type='qwen3',device='cuda:0',compute_dtype='bfloat16',call_sink=sink)
            limits=GenerationConfig(K.CONFIG['input_limit'],K.CONFIG['context_limit'],K.CONFIG['output_limit'])
            status['state']='running';K.write_json(statusfile,status)
            def generate(system,payload,role):
                K.clean_input(payload);status['attempted_jobs']+=1;current['job']=role
                raw=backend.generate([dict(role='system',content=system),dict(role='user',content=json.dumps(payload,ensure_ascii=False))],role=role,config=limits)
                return strict_json(raw)
            for number,row in enumerate(tasks,1):
                current.update(question_id=row['question_id'],dataset=row['dataset'],ordinal=number)
                result=dict(dataset=row['dataset'],question_id=row['question_id'],annotation_status='semantic_review_needed',
                    label_tier='silver_unverified',complete=False,human_verified=False,requirements=None,claims=[],relations=[],errors=[])
                try:
                    result['requirements'],rejected=V.requirements(generate(REQUIREMENTS,dict(question=row['question']),'requirements'),row['question'])
                    result['rejected_requirement_fields']=rejected
                    status['valid_jobs']+=1
                except (ValueError,TypeError,KeyError) as e:result['errors'].append(dict(stage='requirements',error=str(e)))
                units={u['unit_id']:u for u in row['candidate_units']}
                wanted=[units[k] for k in row['model_unit_ids']]
                for start in range(0,len(wanted),K.CONFIG['model_sentence_batch']):
                    batch=wanted[start:start+K.CONFIG['model_sentence_batch']];aliases={f'S{i+1}':u for i,u in enumerate(batch)}
                    # 文献字段独立提取，题目年份/患者条件不能被复制成文献事实。
                    payload=dict(units=[dict(unit_id=k,document_id=u['source']['document_id'],quote=u['source']['quote']) for k,u in aliases.items()])
                    try:
                        value=generate(CLAIMS,payload,'claims')
                        if set(value)!={'claims'} or not isinstance(value['claims'],list) or len(value['claims'])!=len(batch):raise ValueError('Claim batch schema/length')
                        seen=set();new=[]
                        for semantic in value['claims']:
                            key=semantic['unit_id']
                            if key not in aliases or key in seen:raise ValueError('Claim ID mismatch/duplicate')
                            seen.add(key);u=aliases[key];claim=V.claim(semantic,u['source'],corpus,row['question_id'])
                            claim.update(unit_id=u['unit_id'],supports=u['supports']);K.validate_claim(claim,corpus);new.append(claim)
                        result['claims'].extend(new);status['valid_jobs']+=1
                    except (ValueError,TypeError,KeyError) as e:result['errors'].append(dict(stage='claims',unit_ids=[u['unit_id'] for u in batch],error=str(e)))
                pairs=K.candidate_relations(result['claims'],limit=1)
                if pairs:
                    lookup={c['claim_id']:c for c in result['claims']}
                    payload=dict(question=row['question'],pairs=[dict(pair_id=f'P{i+1}',claims=[lookup[k] for k in p['claim_ids']]) for i,p in enumerate(pairs)])
                    try:
                        result['relations']=validate_relations(generate(RELATION,payload,'relations'),pairs);status['valid_jobs']+=1
                    except (ValueError,TypeError,KeyError) as e:result['errors'].append(dict(stage='relations',error=str(e)))
                answers.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');answers.flush()
                status.update(completed=number,elapsed_gpu_seconds=time.monotonic()-started,last_question=row['question_id']);K.write_json(statusfile,status)
                print(f"[silver] {number}/72 {row['dataset']} {row['official_id']} claims={len(result['claims'])} relations={len(result['relations'])} errors={len(result['errors'])}",flush=True)
                if number==6:
                    rate=status['valid_jobs']/max(1,status['attempted_jobs']);status['smoke_valid_job_rate']=rate
                    if rate<.8:status['state']='stopped_smoke_quality';break
            else:status['state']='completed'
        except BaseException as e:
            status.update(state='stopped_critical',error_type=type(e).__name__,error=str(e));raise
        finally:
            signal.alarm(0);status.update(elapsed_gpu_seconds=time.monotonic()-started,finished_unix=time.time(),remaining_question_ids=[t['question_id'] for t in tasks[status['completed']:]])
            K.write_json(statusfile,status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute-approved',action='store_true');p.add_argument('--attempt',default='02');a=p.parse_args();run(a.execute_approved,a.attempt)
