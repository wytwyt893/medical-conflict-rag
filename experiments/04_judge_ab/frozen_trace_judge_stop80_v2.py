#!/usr/bin/env python3
"""Strict 80x4 frozen *historical* trace stopping replay; never synthesize future turns.
Run on the original MCR server. Preflight fails closed before allocating GPU.
"""
import ast
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path('/data/wyt/medical_conflict_rag')
PILOT=ROOT/'experiments/04_judge_ab/pilot_candidates_20261201_01'
INPUT=PILOT/'controlled_oracle_context_80_v2/replay_inputs.jsonl'
OUT=PILOT/'frozen_trace_stop80x4_20261201_01'
BASE=ROOT/'artifacts/models/qwen3_4b_instruct_2507/modelscope_20261030_01'
S2G=Path('/data/wyt/S2G-finetune')
ADAPTERS={
 'V1':S2G/'checkpoint/qwen_full_gpu1_20261116/adapter',
 'Stage1':S2G/'checkpoint/qwen_round2_stage1_drugcon_20261130_01/adapter',
 'V2-A':S2G/'checkpoint/qwen_round2_stage2_A_20261130_01/adapter',
 'V2-B':S2G/'checkpoint/qwen_round2_stage2_B_20261130_01/adapter',
}
MAX_TURNS=4
MAX_NEW_JUDGE=512
MAX_NEW_ANSWER=1024
MAX_INPUT_JUDGE=16384
MAX_INPUT_ANSWER=16384

def read_lines(path):
    with path.open(encoding='utf-8') as f:
        for i,line in enumerate(f,1):
            if line.strip():
                try: yield json.loads(line)
                except Exception as e: raise ValueError(f'{path}:{i}: {e}') from e

def hash_json(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def canonical(qid):
    qid=str(qid)
    qid=qid.split(':view:')[0]
    m=re.search(r'(?:^|:)idx:(\d+)$',qid)
    return 'tempomed:'+m.group(1) if m else qid

def compatible_id(target, raw):
    t=str(target)
    r=str(raw)
    if t==r or canonical(t)==canonical(r):return True
    if t.isdecimal() and canonical(r)=='tempomed:'+t:return True
    return False

def input_question(row):
    return str(row['question']).strip()

def normalized_stem(q):
    return str(q).split('\n\nOptions:',1)[0].strip()

def source_question_map(trace_path):
    candidates=[trace_path.parent/'predictions.jsonl',trace_path.parent/'questions.jsonl',trace_path.parent/'states.jsonl']
    for path in candidates:
        if path.is_file():
            lookup={}
            for r in read_lines(path):
                if isinstance(r,dict) and 'question_id' in r and isinstance(r.get('question'),str):
                    lookup[str(r['question_id'])]=r['question']
            if lookup:return lookup
    return {}

def strict_trace_view(t):
    if t.get('mode') != 'model_inference':return False
    if type(t.get('turn')) is not int or not 1<=t['turn']<=MAX_TURNS:return False
    view=t.get('judge_evidence_view')
    if not isinstance(view,list):return False
    for e in view:
        if not isinstance(e,dict) or not all(k in e for k in ('evidence_id','candidate_id','text','source')):return False
        if not isinstance(e['source'],dict) or not e['source'].get('document_id'):return False
    return True

def collect_traces(rows):
    index=defaultdict(list)
    trace_files=sorted((ROOT/'artifacts/runs').rglob('traces.jsonl'))
    print('Historical trace files:',len(trace_files),flush=True)
    for p in trace_files:
        by_qid=defaultdict(list)
        for t in read_lines(p):
            if not strict_trace_view(t):continue
            if 'question_id' not in t:continue
            qid=str(t['question_id'])
            for row in rows:
                if not compatible_id(row['question_id'],qid):continue
                if row['benchmark']=='TempoMed' and 'tempomed' not in str(p).lower():continue
                by_qid[(row['state_id'],qid)].append(t)
        if not by_qid:continue
        qtexts=source_question_map(p)
        for (sid,qid),ts in by_qid.items():
            target=next(x for x in rows if x['state_id']==sid)
            q=qtexts.get(qid)
            # When historical query text is available, require identical question.
            # In particular, different TempoMed option orders invalidate scoring.
            if q is not None and q.strip()!=input_question(target):
                # Do not silently associate a differently shuffled multiple-choice question.
                continue
            ts=sorted(ts,key=lambda x:x['turn'])
            turns=[t['turn'] for t in ts]
            if turns!=list(range(1,len(ts)+1)) or len(ts)>MAX_TURNS:continue
            if any(str(t.get('stop_reason') or '').startswith(('invalid_','critical_')) for t in ts):continue
            trace_data=[{'turn':t['turn'],
                         'judge_evidence_view':t['judge_evidence_view'],
                         'setr_selected_ids':t.get('setr_selected_ids',[]),
                         'original_stop_reason':t.get('decision_stop_reason'),
                         'original_gap_items':t.get('gap_items',[])} for t in ts]
            index[sid].append({'path':str(p.relative_to(ROOT)),'source_qid':qid,
                               'source_question_verified':q is not None,
                               'trace':trace_data,'fingerprint':hash_json(trace_data)})
    chosen={}; diagnostics={}
    for r in rows:
        sid=r['state_id']; candidates=index.get(sid,[])
        if not candidates:
            diagnostics[sid]='no_exact_question_historical_real_trace';continue
        longest=max(len(x['trace']) for x in candidates)
        best=[x for x in candidates if len(x['trace'])==longest]
        # Different original trajectories are never silently interchangeable.
        if len({x['fingerprint'] for x in best})!=1:
            diagnostics[sid]='ambiguous_different_historical_traces';continue
        # Prefer trace whose original question text was independently verified.
        chosen[sid]=sorted(best,key=lambda x:(not x['source_question_verified'],x['path']))[0]
    return trace_files,chosen,diagnostics

def audit(rows,chosen,diagnostics):
    count=Counter(len(x['trace']) for x in chosen.values())
    print('\n========== ORIGINAL MULTI-TURN COVERAGE ==========',flush=True)
    print('Candidate questions:',len(rows),'matched_real_traces:',len(chosen),'turn_counts:',dict(count),flush=True)
    for bench in ('HealthContradict','TempoMed','HotpotQA','2WikiMultiHopQA'):
        v=[(r,chosen.get(r['state_id'])) for r in rows if r['benchmark']==bench]
        print(bench,'matched=',sum(t is not None for _,t in v),'/20',
              'full_4_turns=',sum(t is not None and len(t['trace'])==4 for _,t in v),
              'question_text_verified=',sum(t is not None and t['source_question_verified'] for _,t in v),flush=True)
    missing=[(r['benchmark'],r['question_id'],diagnostics.get(r['state_id'],'historical_trace_has_fewer_than_4_turns'))
             for r in rows if r['state_id'] not in chosen or len(chosen[r['state_id']]['trace'])<4]
    print('Cannot complete 4-turn counterfactual:',len(missing),flush=True)
    for item in missing[:16]:print('  ',item,flush=True)
    return missing

def render_judge(row,view):
    sys.path.insert(0,str(S2G))
    from scripts.medical_data import render
    ev=[]
    for item in view:
        src=item['source']
        ev.append({'evidence_id':item['evidence_id'],'candidate_id':item['candidate_id'],
                   'document_id':src['document_id'],'text':item['text'],
                   'version':src.get('version'),'date':src.get('date'),
                   'section_path':list(src.get('section_path') or [])})
    return render(row['question'],ev,source_metadata=None)['messages']

def judge_valid(d):
    if not isinstance(d,dict) or set(d)!={'sufficient','gap_items'}:return False
    if not isinstance(d['sufficient'],bool) or not isinstance(d['gap_items'],list):return False
    if d['sufficient'] and d['gap_items']:return False
    for g in d['gap_items']:
        if not isinstance(g,dict) or set(g)!={'category','target','slot','description'}:return False
        if g['category'] not in {'bridge_entity','attribute','relation','evidence_span','other'}:return False
        if not all(isinstance(g[k],str) for k in ('target','slot','description')):return False
    return True

def evidence_payload(view):
    return [{'evidence_id':x['evidence_id'],'candidate_id':x['candidate_id'],
             'document_id':x['source']['document_id'],'text':x['text'],
             'version':x['source'].get('version'),'date':x['source'].get('date'),
             'section_path':list(x['source'].get('section_path') or [])} for x in view]

def reasoner_messages(row,view,history):
    sys.path.insert(0,str(ROOT/'src'))
    from medical_conflict_rag.model_ports import answer_system_prompt
    # Consistent across arms. Include only document history up to the stopping turn.
    payload={'ORIGINAL QUESTION':row['question'],'EVIDENCE':evidence_payload(view),
             'document_selection_history':[{'turn':t['turn'],
                                            'selected_candidate_ids':t['setr_selected_ids']}
                                           for t in history]}
    return [{'role':'system','content':answer_system_prompt('per_turn')},
            {'role':'user','content':json.dumps(payload,ensure_ascii=False)}]

def generate(model,tokenizer,messages,max_input,max_new):
    import torch
    ids=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors='pt')
    count=ids.shape[1]
    if count>max_input:raise ValueError(f'Input too long (not truncated): {count}>{max_input}')
    ids=ids.to('cuda:0')
    with torch.inference_mode():
        tokens=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                              do_sample=False,num_beams=1,max_new_tokens=max_new,
                              pad_token_id=tokenizer.pad_token_id,
                              eos_token_id=tokenizer.eos_token_id,
                              temperature=None,top_p=None,top_k=None)
    new=tokens[0,count:]
    return tokenizer.decode(new,skip_special_tokens=True).strip(),int(count),int(len(new))

def run(rows,chosen):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel
    assert torch.cuda.is_available() and torch.cuda.device_count()==1,'Set CUDA_VISIBLE_DEVICES=1'
    assert all((p/'adapter_config.json').is_file() for p in ADAPTERS.values())
    assert (BASE/'config.json').is_file()
    tok=AutoTokenizer.from_pretrained(str(BASE),local_files_only=True,trust_remote_code=False)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    # Full preflight on every saved Judge prompt before allocating GPU.
    lengths=[]; answer_lengths=[]
    for r in rows:
        sequence=chosen[r['state_id']]['trace']
        for i,t in enumerate(sequence,1):
            x=render_judge(r,t['judge_evidence_view'])
            ids=tok.apply_chat_template(x,tokenize=True,add_generation_prompt=True,return_tensors='pt')
            lengths.append(int(ids.shape[1]))
            y=reasoner_messages(r,t['judge_evidence_view'],sequence[:i])
            ans_ids=tok.apply_chat_template(y,tokenize=True,add_generation_prompt=True,return_tensors='pt')
            answer_lengths.append(int(ans_ids.shape[1]))
    print('Frozen Judge input tokens: min',min(lengths),'max',max(lengths),flush=True)
    print('All possible Reasoner input tokens: min',min(answer_lengths),'max',max(answer_lengths),flush=True)
    if max(lengths)>MAX_INPUT_JUDGE:raise ValueError('Judge token cap exceeded: never truncate')
    if max(answer_lengths)>MAX_INPUT_ANSWER:raise ValueError('Reasoner token cap exceeded: never truncate')
    if OUT.exists():raise FileExistsError(f'Output exists; no overwrite or silent resume: {OUT}')
    OUT.mkdir(parents=True)
    manifest={'name':'strict_historical_frozen_trace_stop_decision_only_80x4',
              'model_base':str(BASE),'adapters':{k:str(v) for k,v in ADAPTERS.items()},
              'questions':len(rows),'max_turns':MAX_TURNS,'judge_max_new':MAX_NEW_JUDGE,
              'reasoner_max_new':MAX_NEW_ANSWER,'judge_max_input':MAX_INPUT_JUDGE,
              'reasoner_max_input':MAX_INPUT_ANSWER,
              'reasoner':'original_unadapted_Qwen','reasoner_document_order_mode':'per_turn',
              'reasoner_citation_id_mode':'stable','gold_used_to_select_evidence':False,
              'fixed_query_per_question':True,'no_live_retrieval':True,
              'censor_if_historical_trace_shorter_than_new_judge_trajectory':True,
              'sources':{r['state_id']:{k:v for k,v in chosen[r['state_id']].items() if k!='trace'} for r in rows}}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    answer_model=AutoModelForCausalLM.from_pretrained(str(BASE),dtype=torch.bfloat16,local_files_only=True,
                        trust_remote_code=False,attn_implementation='sdpa',device_map={'':0}).eval()
    total=0
    try:
      for arm,adapter_path in ADAPTERS.items():
        base=AutoModelForCausalLM.from_pretrained(str(BASE),dtype=torch.bfloat16,local_files_only=True,
                            trust_remote_code=False,attn_implementation='sdpa',device_map={'':0})
        judge=PeftModel.from_pretrained(base,str(adapter_path),is_trainable=False).eval()
        print('\n========',arm,'========',flush=True)
        for i,r in enumerate(rows,1):
            seq=chosen[r['state_id']]['trace']
            steps=[];stop='trace_exhausted';stop_turn=None; final_view=None
            for t in seq:
                t0=time.perf_counter()
                raw,nt,ng=generate(judge,tok,render_judge(r,t['judge_evidence_view']),MAX_INPUT_JUDGE,MAX_NEW_JUDGE)
                try: verdict=json.loads(raw)
                except Exception: verdict=None
                valid=judge_valid(verdict)
                suff=verdict['sufficient'] if valid else None
                step={'turn':t['turn'],'evidence_sha256':hash_json(t['judge_evidence_view']),
                      'valid':valid,'sufficient':suff,'gap_items':verdict['gap_items'] if valid else None,
                      'raw':raw,'input_tokens':nt,'output_tokens':ng,
                      'seconds':round(time.perf_counter()-t0,2)}
                steps.append(step)
                if not valid:
                    stop='invalid_judge_output';stop_turn=t['turn'];break
                if suff and not t['judge_evidence_view']:
                    step['empty_evidence_override']=True;step['sufficient']=False;suff=False
                if suff or t['turn']==MAX_TURNS:
                    stop='sufficient' if suff else 'max_turns'
                    stop_turn=t['turn'];final_view=t['judge_evidence_view'];break
            answer=None
            if final_view is not None:
                start=time.perf_counter()
                raw,ni,no=generate(answer_model,tok,reasoner_messages(r,final_view,seq[:stop_turn]),
                                    MAX_INPUT_ANSWER,MAX_NEW_ANSWER)
                try: ans=json.loads(raw)
                except Exception: ans=None
                valid=isinstance(ans,dict) and set(ans)=={'answer','citation_ids'} and isinstance(ans['answer'],str) \
                      and isinstance(ans['citation_ids'],list) and all(isinstance(x,str) for x in ans['citation_ids']) \
                      and all(x in {v['evidence_id'] for v in final_view} for x in ans['citation_ids'])
                answer={'raw':raw,'valid':valid,'answer':ans['answer'] if valid else None,
                        'citation_ids':ans['citation_ids'] if valid else [],
                        'input_tokens':ni,'output_tokens':no,
                        'seconds':round(time.perf_counter()-start,2)}
            result={'model':arm,'state_id':r['state_id'],'benchmark':r['benchmark'],
                    'question_id':r['question_id'],'stop_reason':stop,'stop_turn':stop_turn,
                    'observed_trace_turns':len(seq),'steps':steps,'reasoner':answer,
                    'source_trace_path':chosen[r['state_id']]['path'],
                    'source_trace_question_verified':chosen[r['state_id']]['source_question_verified']}
            with (OUT/'results.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(result,ensure_ascii=False)+'\n');f.flush()
            total+=1
            if i%5==0 or i==1:
                print(f'[{arm}] {i}/80 stop={stop} t={stop_turn} answer_valid={answer is not None and answer["valid"]}',flush=True)
        del judge,base
        import gc
        gc.collect();torch.cuda.empty_cache()
    finally:
        print('Saved',total,'rows to',OUT,flush=True)
    saved=list(read_lines(OUT/'results.jsonl'))
    summary={}
    for arm in ADAPTERS:
        part=[x for x in saved if x['model']==arm]
        summary[arm]={'total':len(part),
                      'stop_reasons':dict(Counter(x['stop_reason'] for x in part)),
                      'stopped_turns':dict(Counter(str(x['stop_turn']) for x in part)),
                      'answer_valid':sum(x['reasoner'] is not None and x['reasoner']['valid'] for x in part)}
        print(arm,summary[arm],flush=True)
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print('All models complete. Final accuracy requires an independent Gold join.',flush=True)

def main():
    rows=list(read_lines(INPUT))
    assert len(rows)==80 and len({r['state_id'] for r in rows})==80
    files,chosen,diagnostics=collect_traces(rows)
    missing=audit(rows,chosen,diagnostics)
    report={'total_questions':80,'trace_files_scanned':len(files),
            'matched_questions':len(chosen),'full_4turn_questions':sum(len(t['trace'])==4 for t in chosen.values()),
            'not_full':missing,'selected_sources':{k:{key:v for key,v in val.items() if key!='trace'} for k,val in chosen.items()}}
    # Save *only inventory*, separate from any inference outputs.
    diag=PILOT/'historical_trace_inventory_80_20261201_01.json'
    if not diag.exists():diag.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    else:print('Existing inventory kept unchanged:',diag)
    if missing:
        print('\nSTOP BEFORE GPU: actual historical four-turn evidence is not available for all 80.',flush=True)
        print('Inventory:',diag,flush=True)
        print('Do not replace missing turns with the single-turn Oracle-context states.',flush=True)
        return 2
    if any(not x['source_question_verified'] for x in chosen.values()):
        print('STOP BEFORE GPU: source question text could not be verified for all selected traces.')
        return 2
    run(rows,chosen)
    return 0
if __name__=='__main__':sys.exit(main())
