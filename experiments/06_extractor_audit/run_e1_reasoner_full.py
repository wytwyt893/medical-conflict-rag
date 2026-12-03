#!/usr/bin/env python3
"""Full frozen-trajectory E1. Requires successful pilot script and artifacts.
prepare (CPU), run 0/1 (one GPU each), score (CPU). No gold during prepare/run.
"""
import copy, json, sys, time, os
from pathlib import Path
from collections import Counter, defaultdict, deque
from dataclasses import asdict
import run_e1_reasoner_pilot50 as b

P,G,M,L=b.P,b.G,b.M,b.L
O=P/'full_replay_v1'
PILOT=b.O
SHARDS=('gpu0','gpu1')

def keyed(rows): return b.index(rows,lambda x:x['question_id'])
def ck(x, *args):
    if not x: raise AssertionError(args)
def measure(tok,msg):
    prompt=tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
    import hashlib
    return len(tok(prompt,add_special_tokens=False,truncation=False)['input_ids']),hashlib.sha256(prompt.encode()).hexdigest()

def chunk_messages(call,cid,system,serializer):
    msg=copy.deepcopy(call['messages']); msg[0]['content']=system[msg[0]['content']]
    p=json.loads(msg[1]['content'])
    p['SENTENCES']=[r for r in p['SENTENCES'] if r['candidate_id']==cid]
    ck(p['SENTENCES'],cid)
    meta=p['SOURCE_METADATA']
    sources=[r for r in meta['candidate_sources'] if r['candidate_id']==cid]
    ck(len(sources)==1,cid,sources)
    docs={r['document_id'] for r in sources}
    meta['candidate_sources']=sources
    meta['documents']=[r for r in meta['documents'] if r['document_id'] in docs]
    ck(len(meta['documents'])==len(docs),cid)
    msg[1]['content']=serializer(p)
    return msg

def reconstruct(ns,gm,q,old,ts,calls,tok):
    """Validate E0 from the original source; return minimal replay state."""
    C,S,Sentence,E,Raw=[ns[k] for k in ('Candidate','SourceRef','Sentence','Evidence','RawOutput')]
    Memory,Working=[ns[k] for k in ('EvidenceMemory','WorkingSet')]
    budgets=ns['generation_configs'](gm['config']['generation']); budgets.pop('setr')
    cfg=budgets['reasoner']; ck(old['config']==asdict(cfg),q,'budget')
    ck(old['asset_id']=='qwen3_4b_instruct_2507' and old['do_sample'] is False,q)
    question=json.loads(old['messages'][1]['content'])['ORIGINAL QUESTION']
    hist={}; meta={}; sels=[]; mem=Memory(); turns=[]
    def add(msg):
        for d in json.loads(msg[1]['content'])['SOURCE_METADATA']['documents']:
            k=d['document_id']; ck(k not in meta or meta[k]==d,q,k); meta[k]=d
    add(old['messages'])
    ts=sorted(ts,key=lambda t:t['turn']); ck([t['turn'] for t in ts]==list(range(1,len(ts)+1)),q)
    for t in ts:
        turn=t['turn']; ck(t['working_set_update']['committed'] and t['evidence_view_policy']=='accumulate',q,turn)
        ck(t['config']['strategy']=='A' and t['config']['old_max']==0,q,turn)
        for hit in t['retrieval_hits']:
            c=b.candidate(hit['candidate'],C,S); k=c.candidate_id
            ck(k not in hist or hist[k]==c,q,k); hist[k]=c
        selected=tuple(t['setr_selected_ids']); ck(list(selected)==t['working_set_after']['candidate_ids'],q,turn)
        working=Working(turn,selected); sels.append({'turn':turn,'selected_candidate_ids':list(selected)})
        sm=tuple(Sentence(**s) for s in (t.get('sentence_map') or [])); key=None; call=None
        if sm:
            key,call=calls.popleft(); ck(call['messages']==t['extractor_messages'] and call['raw']==t['extractor_raw'],q,turn)
            ck(call['config']==asdict(budgets['extractor']),q,turn,'extractor config')
            supplied=json.loads(call['messages'][1]['content'])['SENTENCES']
            ck(supplied==[{'id':s.local_id,'candidate_id':s.candidate_id,'text':s.text} for s in sm],q,turn)
            ck({s.candidate_id for s in sm}==set(selected),q,turn,'selected chunk with no sentences')
            add(call['messages']); picked=ns['parse_extraction'](Raw(**call['raw']),sm)
        else:
            ck(not t.get('extractor_raw') and not selected,q,turn,'empty sentence map'); picked=()
        ext=tuple(E.from_sentence(s,hist[s.candidate_id]) for s in picked)
        ck(b.viewrows(ext)==t['extracted_evidence'],q,turn,'E0 extracted')
        ck(b.plain(mem.update(ext,working,'accumulate',turn))==t['evidence_changes'],q,turn,'E0 changes')
        ck(b.viewrows(mem.view())==t['judge_evidence_view'],q,turn,'E0 memory')
        turns.append({'turn':turn,'selected':list(selected),'sentence_map':b.plain([asdict(s) for s in sm]),'key':key,'call':call})
    ck(not calls,q,'unused calls')
    ck(ts[-1]['reasoner_evidence_view']==b.viewrows(mem.view()),q,'E0 final view')
    ck(ts[-1]['reasoner_document_selection_history']==sels,q,'selection history')
    roles=roles_for(ns,budgets,hist,meta)
    msg=roles.answer(question,mem.view(),document_selection_history=sels)
    ck(msg==old['messages'],q,'E0 messages')
    ck(roles.answer_citation_id_map(mem.view())==ts[-1]['reasoner_citation_id_map'],q,'E0 citation map')
    n,h=measure(tok,msg); ck(n==old['input_tokens'] and h==old['prompt_sha256'],q,'E0 tokenizer')
    return {'question_id':q,'question':question,'history':{k:b.plain(asdict(c)) for k,c in hist.items() if k in {z for s in sels for z in s['selected_candidate_ids']}},'metadata':meta,'selections':sels,'turns':turns,'e0_input_tokens':n,'e0_evidence_count':len(mem.view()),'e0_prompt_sha256':h}

def roles_for(ns,budgets,hist,meta):
    class Catalog:
        def metadata(self,doc): return copy.deepcopy(meta[doc])
    class Capture:
        def generate(self,messages,*,role,config):
            ck(role=='reasoner' and config==budgets['reasoner'],'capture config')
            return ns['add_source_context'](messages,role,hist,Catalog())
    return ns['McqRoles'](Capture(),budgets,citation_id_mode='call_local',document_order_mode='per_turn')

def prepare():
    ck(not O.exists(),'output exists; never overwrite',O)
    ns,gm=b.setup(); from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(M),local_files_only=True,trust_remote_code=False)
    ck(gm['config']['loop']['strategy']=='A' and gm['config']['loop']['old_max']==0,'strategy')
    ck(b.load(P/'stress_full_v1/estimate.json')['under_one_hour'] is True,'estimate gate')
    ps=b.load(PILOT/'prepare_summary.json'); pr=b.load(PILOT/'run_summary.json'); sc=b.load(PILOT/'score_summary.json')
    ck(ps['e0_exact_messages']==50 and sc['e0_correct']==40 and sc['e1_correct']==38,'pilot')
    ck(b.sha(PILOT/'e1_inputs.jsonl')==ps['input_sha256'] and b.sha(PILOT/'predictions.jsonl')==pr['predictions_sha256'],'pilot hashes')
    for path,h in ps['source_hashes'].items(): ck(b.sha(Path(path))==h,'pilot source changed',path)
    pilot_ids=set(b.load(P/'manifest.json')['question_ids']); ck(len(pilot_ids)==50,'pilot ids')
    pilot_inputs=b.index(b.readl(P/'docwise_inputs.jsonl'),lambda x:(x['key'],x['candidate_id'])); ck(len(pilot_inputs)==466,'pilot chunk inputs')
    pilot_outputs=b.index(b.readl(P/'final_extraction_v1/docwise_results.jsonl'),lambda x:(x['key'],x['candidate_id'])); ck(set(pilot_inputs)==set(pilot_outputs) and all(x['valid'] for x in pilot_outputs.values()),'pilot extraction')
    reasoners={}; ecalls=defaultdict(deque); old_by_key={}; traces=defaultdict(list)
    for shard in SHARDS:
        for i,x in enumerate(b.readl(G/shard/'model_calls.jsonl'),1):
            q=x.get('question_id'); role=x.get('role')
            if role=='reasoner': ck(q not in reasoners,q); reasoners[q]=x
            elif role=='extractor':
                key=f'{shard}:{i}'; ecalls[q].append((key,x))
                if q in pilot_ids: old_by_key[key]=x
    ck(len(reasoners)==705 and pilot_ids<=set(reasoners),'reasoner population')
    pending=set(reasoners)-pilot_ids; ck(len(pending)==655,'pending')
    # Learn only the exact system-string mapping and JSON serialization from the actual pilot;
    # verify every pilot message byte-for-byte, including source metadata and gap fields.
    systems={}
    for (key,cid),x in pilot_inputs.items():
        old=old_by_key[key]['messages'][0]['content']; new=x['messages'][0]['content']
        ck(old not in systems or systems[old]==new,'system variation'); systems[old]=new
    serializers=[lambda p:json.dumps(p,ensure_ascii=False),lambda p:json.dumps(p,ensure_ascii=True),lambda p:json.dumps(p,ensure_ascii=False,separators=(',',':')),lambda p:json.dumps(p,ensure_ascii=False,indent=2)]
    serializer=None
    for f in serializers:
        if all(chunk_messages(old_by_key[key],cid,systems,f)==x['messages'] for (key,cid),x in pilot_inputs.items()): serializer=f; break
    ck(serializer is not None,'cannot reproduce exact pilot chunk messages; do not run GPU')
    for (key,cid),x in pilot_inputs.items():
        allowed={r['id'] for r in json.loads(x['messages'][1]['content'])['SENTENCES']}
        y=pilot_outputs[key,cid]; ck(allowed==set(x['allowed_ids']) and bool(y['selected_ids']) and set(y['selected_ids'])<=allowed,'pilot IDs',key,cid)
    print('PILOT_PROMPT_EXACT=466/466',flush=True)
    for shard in SHARDS:
        for t in b.readl(G/shard/'traces.jsonl'):
            if t['question_id'] in pending: traces[t['question_id']].append(t)
    ck(set(traces)==pending,'trace population')
    O.mkdir(parents=True)
    plans=[]; counts=Counter(); lengths=[]
    ext_cfg=ns['generation_configs'](gm['config']['generation'])['extractor']
    for i,q in enumerate(sorted(pending),1):
        plan=reconstruct(ns,gm,q,reasoners[q],traces.pop(q),ecalls.pop(q,deque()),tok)
        for t in plan['turns']:
            call=t.pop('call'); t['chunks']=[]
            if call is None: continue
            ck(call['messages'][0]['content'] in systems,q,'unknown extractor system prompt')
            for cid in t['selected']:
                msg=chunk_messages(call,cid,systems,serializer)
                allowed=[r['local_id'] for r in t['sentence_map'] if r['candidate_id']==cid]
                n,_=measure(tok,msg)
                ck(n<=ext_cfg.input_limit and n+ext_cfg.max_new_tokens<=ext_cfg.context_limit,q,cid,'extractor over budget')
                t['chunks'].append({'candidate_id':cid,'messages':msg,'allowed_ids':allowed,'input_tokens':n})
                lengths.append(n); counts['chunks']+=1
        plan['work']=sum(len(t['chunks']) for t in plan['turns']); plans.append(plan)
        if i%50==0 or i==655: print(f'CPU E0 exact [{i}/655]; new chunks={counts["chunks"]}',flush=True)
    ck(counts['chunks']==6022,'chunk total',counts)
    bins=[[],[]]; costs=[0.,0.]
    for plan in sorted(plans,key=lambda x:(-x['work'],x['question_id'])):
        gpu=min(range(2),key=lambda i:costs[i]); bins[gpu].append(plan); costs[gpu]+=plan['work']*.7216348244207135+1.0496222763031255
    sources={str(path):b.sha(path) for path in [P/'docwise_inputs.jsonl',P/'final_extraction_v1/docwise_results.jsonl',PILOT/'e1_inputs.jsonl',PILOT/'predictions.jsonl',PILOT/'prepare_summary.json',PILOT/'run_summary.json',PILOT/'score_summary.json',G/'predictions.jsonl']}
    manifest={'questions':655,'pilot_reused':50,'e0_exact_messages':655,'pilot_prompt_exact':466,'chunks':6022,'strategy':'A','gold_read':False,'source_hashes':sources,'historical_source_hashes':ps['source_hashes'],'worker_plans':{},'max_extractor_input_tokens':max(lengths),'repair_policy':'one identical-input retry; legal-ID filter after retry; unresolved question invalid, no arbitrary fallback'}
    for i,rows in enumerate(bins):
        p=O/f'plan_gpu{i}.jsonl'; b.writel(p,rows)
        manifest['worker_plans'][str(i)]={'questions':len(rows),'chunks':sum(x['work'] for x in rows),'sha256':b.sha(p),'estimated_work_seconds':costs[i]}
    b.dump(O/'prepare_summary.json',manifest); print(json.dumps(manifest,indent=2)); print('PREPARE_FULL=PASS',flush=True)

def selected_ids(ns,raw,allowed):
    if raw is None or raw.finish_reason!='stop': return [],False,False
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError('duplicate key')
            d[k]=v
        return d
    try:
        obj=json.loads(raw.text,object_pairs_hook=unique); ids=obj['evidence_global_ids']
        if not isinstance(ids,list) or any(type(x) is not int for x in ids): return [],False,False
        legal=[x for x in ids if x in allowed]
        valid=bool(ids) and len(set(ids))==len(ids) and len(legal)==len(ids)
        # Only filter out-of-range IDs; duplicate outputs are not silently repaired.
        filterable=bool(legal) and len(set(ids))==len(ids) and len(legal)<len(ids)
        return ids if valid else legal,valid,filterable
    except (ValueError,KeyError,TypeError): return [],False,False

def run(gpu):
    import torch
    ns,gm=b.setup(); summary=b.load(O/'prepare_summary.json'); ck(summary['e0_exact_messages']==655,'prepare gate')
    p=O/f'plan_gpu{gpu}.jsonl'; w=summary['worker_plans'][str(gpu)]; ck(b.sha(p)==w['sha256'],'plan hash')
    ck(os.environ.get('CUDA_VISIBLE_DEVICES')==str(gpu) and torch.cuda.device_count()==1,'GPU')
    rows=list(b.readl(p)); ck(len(rows)==w['questions'],'worker rows')
    out=O/f'predictions_gpu{gpu}.jsonl'; inputs=O/f'e1_inputs_gpu{gpu}.jsonl'; extout=O/f'extraction_gpu{gpu}.jsonl'; calls=O/f'model_calls_gpu{gpu}.jsonl'
    ck(not any(x.exists() for x in (out,inputs,extout,calls)), 'output already exists')
    ctx={}; budgets=ns['generation_configs'](gm['config']['generation']); budgets.pop('setr')
    ck(asdict(budgets['reasoner'])=={'input_limit':16384,'context_limit':20480,'max_new_tokens':1024},'reasoner budget')
    start=time.perf_counter(); counts=Counter()
    backend=ns['TransformersChatBackend'].from_local(M,asset_id='qwen3_4b_instruct_2507',model_type='qwen3',device='cuda:0',compute_dtype='bfloat16',call_sink=lambda x:b.append(calls,{**x,**ctx}))
    C,S,Sentence,E,Raw=[ns[k] for k in ('Candidate','SourceRef','Sentence','Evidence','RawOutput')]
    for i,plan in enumerate(rows,1):
        q=plan['question_id']; hist={k:b.candidate(v,C,S) for k,v in plan['history'].items()}; mem=ns['EvidenceMemory'](); unresolved=0
        for t in plan['turns']:
            ids=[]
            for c in t['chunks']:
                allowed=set(c['allowed_ids']); ck(allowed,q,c['candidate_id'])
                ctx.clear(); ctx.update(question_id=q,turn=t['turn'],key=t['key'],candidate_id=c['candidate_id'])
                selected=[]; method='unresolved'; valid=False
                for attempt in (1,2):
                    ctx['attempt']=attempt; counts['extractor_gpu_calls']+=1; counts['retry_calls']+=int(attempt==2)
                    raw=None; err=None
                    try: raw=backend.generate(c['messages'],role='extractor',config=budgets['extractor'])
                    except ns['OutputFormatError'] as ex: err=str(ex)
                    selected,valid,filterable=selected_ids(ns,raw,allowed)
                    if valid: method='original' if attempt==1 else 'retry'; break
                    if attempt==2 and filterable: valid=True; method='filter_invalid_ids'; break
                counts['chunks']+=1; counts['covered_chunks']+=int(valid); counts['filter_repairs']+=int(method=='filter_invalid_ids')
                if not valid: unresolved+=1; selected=[]
                ids.extend(selected); counts['selected_sentences']+=len(selected)
                b.append(extout,{'question_id':q,'key':t['key'],'turn':t['turn'],'candidate_id':c['candidate_id'],'selected_ids':selected,'valid':valid,'repair_method':method,'attempts':attempt,'error':err})
            sm=tuple(Sentence(**s) for s in t['sentence_map']); picked=ns['parse_extraction'](Raw(json.dumps({'evidence_global_ids':sorted(set(ids))})),sm)
            ck(len(ids)==len(set(ids)),q,t['turn'],'duplicate across chunk')
            if not unresolved: ck({s.candidate_id for s in picked}==set(t['selected']),q,t['turn'],'coverage')
            working=ns['WorkingSet'](t['turn'],tuple(t['selected']))
            mem.update(tuple(E.from_sentence(s,hist[s.candidate_id]) for s in picked),working,'accumulate',t['turn'])
        raw=None; ans=None; err=None; over=False; n=None
        roles=roles_for(ns,budgets,hist,plan['metadata']); msg=roles.answer(plan['question'],mem.view(),document_selection_history=plan['selections']); cmap=roles.answer_citation_id_map(mem.view())
        n,h=measure(backend.tokenizer,msg); cfg=budgets['reasoner']; over=n>cfg.input_limit or n+cfg.max_new_tokens>cfg.context_limit
        b.append(inputs,{'question_id':q,'messages':msg,'messages_sha256':b.digest(msg),'prompt_sha256':h,'generation_config':asdict(cfg),'e0_input_tokens':plan['e0_input_tokens'],'e1_input_tokens':n,'over_budget':over,'evidence':b.viewrows(mem.view()),'citation_id_map':cmap,'e0_evidence_count':plan['e0_evidence_count'],'e1_evidence_count':len(mem.view()),'unresolved_chunks':unresolved})
        ctx.clear(); ctx.update(question_id=q)
        if unresolved: err='E1 unresolved chunk coverage'; counts['coverage_failed_questions']+=1
        else:
            counts['reasoner_backend_calls']+=1
            try:
                raw=backend.generate(msg,role='reasoner',config=cfg)
                counts['reasoner_gpu_completed']+=1
                ans=asdict(ns['parse_answer'](raw,mem.view(),citation_id_map=cmap))
            except ns['OutputFormatError'] as ex: err=str(ex)
        counts['over_budget']+=int(over); counts['questions']+=1
        b.append(out,{'question_id':q,'answer':ans,'raw':asdict(raw) if raw is not None else None,'error':err,'over_budget':over,'unresolved_chunks':unresolved,'mode':'model_inference'})
        if i%10==0 or i==len(rows): print(f'GPU{gpu} [{i}/{len(rows)}] chunks={counts["chunks"]}/{w["chunks"]} retries={counts["retry_calls"]} unresolved_q={counts["coverage_failed_questions"]} over_budget={counts["over_budget"]} elapsed_min={(time.perf_counter()-start)/60:.2f}',flush=True)
    ck(counts['chunks']==w['chunks'] and counts['questions']==w['questions'],'worker totals')
    b.dump(O/f'status_gpu{gpu}.json',{'status':'complete',**dict(counts),'wall_seconds':time.perf_counter()-start,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'files_sha256':{str(x):b.sha(x) for x in (out,inputs,extout,calls)},'gold_read':False})
    print(f'GPU{gpu}_FULL=PASS',flush=True)

def score():
    ns,gm=b.setup(); prep=b.load(O/'prepare_summary.json')
    ck(b.sha(L)==gm['data_outputs']['evaluation/labels.jsonl']['sha256'],'labels hash')
    for p,h in {**prep['source_hashes'],**prep['historical_source_hashes']}.items(): ck(b.sha(Path(p))==h,'source changed',p)
    old=keyed(b.readl(G/'predictions.jsonl')); labels=keyed(x for x in b.readl(L) if x['variant']=='shuffle_1')
    ck(len(old)==len(labels)==721 and set(old)==set(labels),'population')
    for x in labels.values(): ck(x['display_to_original'][x['correct_display_option']]==x['correct_original_option'],'label map')
    preds=keyed(b.readl(PILOT/'predictions.jsonl')); ins=keyed(b.readl(PILOT/'e1_inputs.jsonl')); ck(len(preds)==len(ins)==50 and set(preds)==set(ins),'pilot')
    pilot_ids=set(preds)
    total=Counter(); seconds=[]
    for i in (0,1):
        st=b.load(O/f'status_gpu{i}.json'); ck(st['status']=='complete','worker')
        for p,h in st['files_sha256'].items(): ck(b.sha(Path(p))==h,'worker hash')
        pred=keyed(b.readl(O/f'predictions_gpu{i}.jsonl')); inp=keyed(b.readl(O/f'e1_inputs_gpu{i}.jsonl')); ck(set(pred)==set(inp) and not set(pred)&set(preds),'duplicate or missing')
        plan=O/f'plan_gpu{i}.jsonl'; ck(b.sha(plan)==prep['worker_plans'][str(i)]['sha256'],'plan hash'); ck(set(pred)=={x['question_id'] for x in b.readl(plan)},'plan coverage')
        preds.update(pred); ins.update(inp); seconds.append(st['wall_seconds'])
        for k,v in st.items():
            if type(v) is int: total[k]+=v
    ck(len(preds)==705 and total['chunks']==6022 and total['questions']==655,'totals')
    missing=set(old)-set(preds); ck(len(missing)==16,'carry count')
    l705=[labels[q] for q in sorted(preds)]; s0=ns['score_rows'](l705,[old[q] for q in sorted(preds)]); s1=ns['score_rows'](l705,[preds[q] for q in sorted(preds)])
    full0=ns['score_rows'](list(labels.values()),list(old.values())); hybrid={**old,**preds}; full1=ns['score_rows'](list(labels.values()),list(hybrid.values()))
    ck(full0['counts']['correct']==546 and s0['counts']['correct']==546,'historical baseline'); ck(all(x['status']!='correct' for x in full0['details'] if x['question_id'] in missing),'carry forward not all failures')
    d0=keyed(full0['details']); d1=keyed(full1['details']); paired=[]; changes=Counter()
    for q in sorted(old):
        a=d0[q]['status']=='correct'; z=d1[q]['status']=='correct'
        if q in preds: changes[a,z]+=1
        paired.append({'question_id':q,'source':'pilot_reuse' if q in pilot_ids else 'new_replay' if q in preds else 'original_failure_carry_forward','e0':d0[q],'e1':d1[q],'e1_error':preds[q].get('error') if q in preds else None,'e1_over_budget':preds[q].get('over_budget') if q in preds else None,'unresolved_chunks':preds[q].get('unresolved_chunks',0) if q in preds else None,'e0_evidence_count':ins[q]['e0_evidence_count'] if q in ins else None,'e1_evidence_count':ins[q]['e1_evidence_count'] if q in ins else None})
    gain=changes[False,True]; loss=changes[True,False]; covered=466+total['covered_chunks']
    result={'paired_n':705,'full_hybrid_n':721,'pilot_reused':50,'new_replay':655,'carry_original_failures':16,'e0_paired_correct':s0['counts']['correct'],'e1_paired_correct':s1['counts'].get('correct',0),'e0_paired_acc_pct':100*s0['accuracy'],'e1_paired_acc_pct':100*s1['accuracy'],'paired_delta_pp':100*(gain-loss)/705,'e0_full_correct':546,'e1_hybrid_correct':full1['counts'].get('correct',0),'e0_full_acc_pct':100*full0['accuracy'],'e1_hybrid_acc_pct':100*full1['accuracy'],'full_delta_pp':100*(gain-loss)/721,'both_correct':changes[True,True],'wrong_to_correct':gain,'correct_to_wrong':loss,'both_wrong':changes[False,False],'eligible_chunks':6488,'covered_chunks':covered,'coverage_pct':100*covered/6488,'all_chunks_covered':covered==6488,'new_selected_sentences':total['selected_sentences'],'total_selected_sentences':1048+total['selected_sentences'],'e0_final_evidence_total':sum(x['e0_evidence_count'] for x in ins.values()),'e1_final_evidence_total':sum(x['e1_evidence_count'] for x in ins.values()),'e1_over_budget':sum(bool(x['over_budget']) for x in preds.values()),'e1_errors':dict(Counter(x['error'] for x in preds.values() if x.get('error'))),'new_worker_counts':dict(total),'worker_wall_seconds':seconds,'e0_status_counts':full0['counts'],'e1_hybrid_status_counts':full1['counts'],'retrieval_calls':0,'setr_calls':0,'judge_calls':0}
    b.writel(O/'paired_results.jsonl',paired); b.dump(O/'score_summary.json',result); print(json.dumps(result,indent=2)); print('SCORE_FULL=PASS')

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='prepare': prepare()
    elif mode=='run': run(int(sys.argv[2]))
    elif mode=='score': score()
    else: raise ValueError(mode)
