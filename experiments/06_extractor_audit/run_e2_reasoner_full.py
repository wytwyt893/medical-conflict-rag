#!/usr/bin/env python3
"""E2: preserve E0 extraction, add E1 only for missing chunks of same turn.
No new retrieval/selection/extraction/judging. Original 4B scoring.
"""
import json, os, sys, time
from collections import Counter, defaultdict, deque
from pathlib import Path
from dataclasses import asdict
import run_e1_reasoner_full as f
b=f.b
P,G,M,L=f.P,f.G,f.M,f.L
F=f.O; O=P/'e2_full_replay_v1'
ck=f.ck; keyed=f.keyed

def prepare():
    ck(not O.exists(),'new output only',O)
    ns,gm=b.setup()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(M),local_files_only=True,trust_remote_code=False)
    prep=b.load(F/'prepare_summary.json'); score=b.load(F/'score_summary.json')
    ck(prep['e0_exact_messages']==655 and score['paired_n']==705 and score['e1_paired_correct']==534,'E1 provenance')
    hashes={**prep['source_hashes'],**prep['historical_source_hashes']}
    for i in (0,1):
        st=b.load(F/f'status_gpu{i}.json'); ck(st['status']=='complete','E1 worker')
        hashes.update(st['files_sha256'])
        hashes[str(F/f'plan_gpu{i}.jsonl')]=prep['worker_plans'][str(i)]['sha256']
    for p,h in hashes.items(): ck(b.sha(Path(p))==h,'source hash',p)
    for p in (F/'prepare_summary.json',F/'score_summary.json',F/'paired_results.jsonl',F/'status_gpu0.json',F/'status_gpu1.json'):
        hashes[str(p)]=b.sha(p)
    rows=list(b.readl(P/'final_extraction_v1/docwise_results.jsonl'))
    ck(len(rows)==466 and all(x['valid'] for x in rows),'pilot extraction')
    for i in (0,1): rows.extend(b.readl(F/f'extraction_gpu{i}.jsonl'))
    ext=b.index(rows,lambda x:(x['key'],x['candidate_id']))
    ck(len(ext)==6488 and sum(bool(x['valid']) for x in rows)==6473,'E1 coverage')
    e1=keyed(b.readl(f.PILOT/'e1_inputs.jsonl'))
    for i in (0,1):
        a=keyed(b.readl(F/f'e1_inputs_gpu{i}.jsonl')); ck(not set(a)&set(e1),'E1 duplicate'); e1.update(a)
    ck(len(e1)==705,'E1 population')
    reasoners={}; calls=defaultdict(deque); traces=defaultdict(list)
    for shard in f.SHARDS:
        for i,x in enumerate(b.readl(G/shard/'model_calls.jsonl'),1):
            q=x.get('question_id')
            if q not in e1: continue
            if x['role']=='extractor': calls[q].append((f'{shard}:{i}',x))
            elif x['role']=='reasoner': ck(q not in reasoners,q); reasoners[q]=x
        for t in b.readl(G/shard/'traces.jsonl'):
            if t['question_id'] in e1: traces[t['question_id']].append(t)
    ck(set(reasoners)==set(traces)==set(e1),'historical population')
    C,S,Sentence,E,Raw=[ns[k] for k in ('Candidate','SourceRef','Sentence','Evidence','RawOutput')]
    budgets=ns['generation_configs'](gm['config']['generation']); budgets.pop('setr'); cfg=budgets['reasoner']
    ck(asdict(cfg)=={'input_limit':16384,'context_limit':20480,'max_new_tokens':1024},'G1 budget')
    stats=Counter(); used=set(); ready=[]; audit=[]
    for n,q in enumerate(sorted(reasoners),1):
        plan=f.reconstruct(ns,gm,q,reasoners[q],traces.pop(q),calls.pop(q,deque()),tok)
        hist={k:b.candidate(v,C,S) for k,v in plan['history'].items()}
        mem0=ns['EvidenceMemory'](); mem2=ns['EvidenceMemory'](); qmissing=0
        for t in plan['turns']:
            sm=tuple(Sentence(**x) for x in t['sentence_map']); lookup={s.local_id:s for s in sm}
            picked0=ns['parse_extraction'](Raw(**t['call']['raw']),sm) if t['call'] else ()
            c0={s.candidate_id for s in picked0}; extra=[]; missing=[]
            for cid in t['selected']:
                key=(t['key'],cid); x=ext[key]; ck(key not in used,q,key); used.add(key)
                ck(x['question_id']==q,q,key,'E1 question mismatch')
                if 'turn' in x: ck(x['turn']==t['turn'],q,key,'turn')
                ids=x['selected_ids']; allowed={s.local_id for s in sm if s.candidate_id==cid}
                ck(len(ids)==len(set(ids)) and all(type(i) is int and i in allowed for i in ids),q,key,'IDs')
                ck(bool(ids)==bool(x['valid']),q,key,'E1 validity')
                if cid not in c0:
                    if x['valid']: extra.extend(lookup[i] for i in ids)
                    else: missing.append(cid)
            # Preserve E0 within-turn order; append only missing-chunk evidence, in source order.
            picked2=tuple(picked0)+tuple(sorted(extra,key=lambda s:s.local_id))
            ck({s.candidate_id for s in picked2}==set(t['selected'])-set(missing),q,t['turn'],'coverage')
            working=ns['WorkingSet'](t['turn'],tuple(t['selected']))
            for mem,picked in ((mem0,picked0),(mem2,picked2)):
                mem.update(tuple(E.from_sentence(s,hist[s.candidate_id]) for s in picked),working,'accumulate',t['turn'])
            ck(set(mem0.visible_ids)<=set(mem2.visible_ids),q,t['turn'],'E0 evidence lost')
            qmissing+=len(missing); stats.update({'chunks':len(t['selected']),'e0_covered':len(c0),'e2_covered':len(t['selected'])-len(missing),'e0_sentences':len(picked0),'e2_sentences':len(picked2),'added_sentences':len(extra)})
            audit.append({'question_id':q,'turn':t['turn'],'key':t['key'],'e0_ids':[s.local_id for s in picked0],'added_ids':[s.local_id for s in extra],'missing_chunks':missing})
        roles=f.roles_for(ns,budgets,hist,plan['metadata'])
        msg0=roles.answer(plan['question'],mem0.view(),document_selection_history=plan['selections'])
        ck(msg0==reasoners[q]['messages'],q,'E0 exact')
        msg=roles.answer(plan['question'],mem2.view(),document_selection_history=plan['selections'])
        tokens,h=f.measure(tok,msg); over=tokens>cfg.input_limit or tokens+cfg.max_new_tokens>cfg.context_limit
        ck(plan['e0_evidence_count']==e1[q]['e0_evidence_count']==len(mem0.view()),q,'E0 count')
        for k in mem0.visible_ids: ck(mem0.records[k]==mem2.records[k],q,k,'E0 text/source changed')
        ready.append({'question_id':q,'messages':msg,'messages_sha256':b.digest(msg),'prompt_sha256':h,'generation_config':asdict(cfg),'input_tokens':tokens,'over_budget':over,'unresolved_chunks':qmissing,'evidence':b.viewrows(mem2.view()),'citation_id_map':roles.answer_citation_id_map(mem2.view()),'e0_evidence_count':len(mem0.view()),'e1_evidence_count':e1[q]['e1_evidence_count'],'e2_evidence_count':len(mem2.view()),'e0_input_tokens':plan['e0_input_tokens'],'e0_unchanged_messages':msg==msg0})
        stats.update({'questions':1,'over_budget':int(over),'coverage_failed_questions':int(qmissing>0),'e0_final_evidence_total':len(mem0.view()),'e2_final_evidence_total':len(mem2.view()),'unchanged_messages':int(msg==msg0)})
        if n%100==0 or n==705: print(f'CPU E2 [{n}/705] chunks={stats["chunks"]} missing={stats["chunks"]-stats["e2_covered"]}',flush=True)
    ck(used==set(ext) and stats['chunks']==6488 and stats['e0_final_evidence_total']==4328,'totals',stats)
    O.mkdir(parents=True)
    bins=[[],[]]; costs=[0,0]
    for row in sorted(ready,key=lambda x:-x['input_tokens']):
        i=min(range(2),key=lambda i:costs[i]); bins[i].append(row); costs[i]+=row['input_tokens']+1000
    manifest={'strategy':'A','e0_exact_messages':705,'e0_evidence_preserved_all':True,'gold_read':False,'source_hashes':hashes,**dict(stats),'coverage_pct':100*stats['e2_covered']/6488,'max_input_tokens':max(x['input_tokens'] for x in ready),'worker_plans':{}}
    for i,rs in enumerate(bins):
        p=O/f'inputs_gpu{i}.jsonl'; b.writel(p,rs); manifest['worker_plans'][str(i)]={'questions':len(rs),'sha256':b.sha(p)}
    b.writel(O/'turn_audit.jsonl',audit); b.dump(O/'prepare_summary.json',manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k!='source_hashes'},indent=2)); print('PREPARE_E2=PASS',flush=True)

def run(gpu):
    import torch
    ns,gm=b.setup(); p=b.load(O/'prepare_summary.json'); path=O/f'inputs_gpu{gpu}.jsonl'; w=p['worker_plans'][str(gpu)]
    ck(p['e0_exact_messages']==705 and b.sha(path)==w['sha256'],'prepare gate')
    ck(os.environ.get('CUDA_VISIBLE_DEVICES')==str(gpu) and torch.cuda.device_count()==1,'GPU binding')
    rows=list(b.readl(path)); ck(len(rows)==w['questions'],'plan size')
    out=O/f'predictions_gpu{gpu}.jsonl'; calls=O/f'model_calls_gpu{gpu}.jsonl'; ck(not out.exists() and not calls.exists(),'existing output')
    ctx={}; start=time.perf_counter(); count=Counter()
    backend=ns['TransformersChatBackend'].from_local(M,asset_id='qwen3_4b_instruct_2507',model_type='qwen3',device='cuda:0',compute_dtype='bfloat16',call_sink=lambda x:b.append(calls,{**x,**ctx}))
    for i,x in enumerate(rows,1):
        q=x['question_id']; ctx.clear(); ctx['question_id']=q
        ck(b.digest(x['messages'])==x['messages_sha256'] and f.measure(backend.tokenizer,x['messages'])==(x['input_tokens'],x['prompt_sha256']),q,'input drift')
        raw=ans=None; error=None
        if x['unresolved_chunks']: error='E2 unresolved chunk coverage'
        elif x['over_budget']: error='Input exceeds explicit token budget; no truncation'
        else:
            try:
                count['reasoner_calls']+=1
                raw=backend.generate(x['messages'],role='reasoner',config=ns['GenerationConfig'](**x['generation_config']))
                ev=tuple(b.evidence(r,ns['Evidence'],ns['SourceRef']) for r in x['evidence'])
                ans=asdict(ns['parse_answer'](raw,ev,citation_id_map=x['citation_id_map']))
            except ns['OutputFormatError'] as e: error=str(e)
        count['questions']+=1; count['errors']+=int(error is not None)
        b.append(out,{'question_id':q,'answer':ans,'raw':asdict(raw) if raw is not None else None,'error':error,'over_budget':x['over_budget'],'unresolved_chunks':x['unresolved_chunks'],'mode':'model_inference'})
        if i%20==0 or i==len(rows): print(f'GPU{gpu} [{i}/{len(rows)}] errors={count["errors"]} elapsed_min={(time.perf_counter()-start)/60:.2f}',flush=True)
    b.dump(O/f'status_gpu{gpu}.json',{'status':'complete',**dict(count),'wall_seconds':time.perf_counter()-start,'prediction_sha256':b.sha(out),'gold_read':False}); print(f'GPU{gpu}_E2=PASS',flush=True)

def score():
    ns,gm=b.setup(); p=b.load(O/'prepare_summary.json'); ck(p['e0_exact_messages']==705,'prepare')
    for path,h in p['source_hashes'].items(): ck(b.sha(Path(path))==h,'source changed',path)
    ck(b.sha(L)==gm['data_outputs']['evaluation/labels.jsonl']['sha256'],'labels')
    old=keyed(b.readl(G/'predictions.jsonl')); labels=keyed(x for x in b.readl(L) if x['variant']=='shuffle_1'); ck(len(old)==len(labels)==721 and set(old)==set(labels),'population')
    for x in labels.values(): ck(x['display_to_original'][x['correct_display_option']]==x['correct_original_option'],'label map')
    e1=keyed(b.readl(F/'paired_results.jsonl')); ck(set(e1)==set(old),'E1 pairs')
    pred={}; ins={}; times=[]; calls=0
    for i in (0,1):
        st=b.load(O/f'status_gpu{i}.json'); path=O/f'predictions_gpu{i}.jsonl'; ip=O/f'inputs_gpu{i}.jsonl'
        ck(st['status']=='complete' and b.sha(path)==st['prediction_sha256'] and b.sha(ip)==p['worker_plans'][str(i)]['sha256'],'worker provenance')
        a=keyed(b.readl(path)); z=keyed(b.readl(ip)); ck(set(a)==set(z) and not set(a)&set(pred),'worker population')
        pred.update(a); ins.update(z); times.append(st['wall_seconds']); calls+=st.get('reasoner_calls',0)
    ck(len(pred)==705 and set(pred)=={q for q,x in e1.items() if x['source']!='original_failure_carry_forward'},'replay population')
    s0=ns['score_rows'](list(labels.values()),list(old.values())); s2=ns['score_rows'](list(labels.values()),list({**old,**pred}.values()))
    d0=keyed(s0['details']); d2=keyed(s2['details']); ck(s0['counts']['correct']==546,'baseline')
    pairs=[]; a=Counter(); z=Counter()
    for q in sorted(old):
        c0=d0[q]['status']=='correct'; c1=e1[q]['e1']['status']=='correct'; c2=d2[q]['status']=='correct'
        ck(d0[q]==e1[q]['e0'],q,'E0 scoring drift')
        if q in pred: a[c0,c2]+=1; z[c1,c2]+=1
        else: ck(not c0 and not c1 and not c2,q,'carry')
        pairs.append({'question_id':q,'source':'e2_replay' if q in pred else 'original_failure_carry_forward','e0':d0[q],'e1':e1[q]['e1'],'e2':d2[q],'e2_error':pred[q]['error'] if q in pred else None,'e2_input_tokens':ins[q]['input_tokens'] if q in ins else None,'e2_evidence_count':ins[q]['e2_evidence_count'] if q in ins else None})
    n=s2['counts'].get('correct',0)
    summary={'paired_n':705,'full_hybrid_n':721,'carry_original_failures':16,'e0_correct':546,'e1_correct':534,'e2_correct':n,'paired_acc_pct':{'E0':100*546/705,'E1':100*534/705,'E2':100*n/705},'full_acc_pct':{'E0':100*546/721,'E1':100*534/721,'E2':100*n/721},'delta_vs_e0_pp':100*(n-546)/721,'delta_vs_e1_pp':100*(n-534)/721,'e0_to_e2':{'both_correct':a[True,True],'wrong_to_correct':a[False,True],'correct_to_wrong':a[True,False],'both_wrong':a[False,False]},'e1_to_e2':{'both_correct':z[True,True],'wrong_to_correct':z[False,True],'correct_to_wrong':z[True,False],'both_wrong':z[False,False]},'e0_covered_chunks':p['e0_covered'],'e2_covered_chunks':p['e2_covered'],'eligible_chunks':6488,'e2_coverage_pct':p['coverage_pct'],'e0_final_evidence_total':4328,'e1_final_evidence_total':9403,'e2_final_evidence_total':p['e2_final_evidence_total'],'e2_over_budget':p['over_budget'],'coverage_failed_questions':p['coverage_failed_questions'],'e2_errors':dict(Counter(x['error'] for x in pred.values() if x['error'])),'e2_status_counts':s2['counts'],'worker_wall_seconds':times,'reasoner_calls':calls,'extractor_calls':0,'retrieval_calls':0,'setr_calls':0,'judge_calls':0}
    b.writel(O/'paired_results.jsonl',pairs); b.dump(O/'score_summary.json',summary); print(json.dumps(summary,indent=2)); print('SCORE_E2=PASS',flush=True)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='prepare': prepare()
    elif mode=='run': run(int(sys.argv[2]))
    elif mode=='score': score()
    else: raise ValueError(mode)
