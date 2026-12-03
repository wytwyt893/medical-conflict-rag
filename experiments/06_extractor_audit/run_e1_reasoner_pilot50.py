#!/usr/bin/env python3
"""G1 frozen-trajectory E1 pilot. prepare=CPU only; run=4B; score=CPU only."""
import ast
import copy
import hashlib
import json
import sys
import tarfile
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from pathlib import Path

G = Path('artifacts/runs/03_benchmark/tempomed/frozen_shuffle_A_20261108_01')
P = Path('artifacts/ablation_audits/extractor_e1_docwise_pilot50_20261202_01')
M = Path('artifacts/models/qwen3_4b_instruct_2507/modelscope_20261030_01')
L = Path('artifacts/data/derived/tempomed/mcq_v1/evaluation/labels.jsonl')
O = P / 'reasoner4b_replay_v1'
S = O / 'snapshot'
A = 'experiments/03_benchmark/tempomed/'
PKG = 'src/medical_conflict_rag/'
FILES = [PKG + x + '.py' for x in ('__init__','contracts','adapters','pipeline','generation','model_ports')] + [A+'benchmark.py', A+'source_context.py']

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def load(p): return json.loads(p.read_text(encoding='utf-8'))
def readl(p):
    with p.open(encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def writel(p,rows):
    with p.open('x',encoding='utf-8') as f:
        for x in rows: f.write(json.dumps(x,ensure_ascii=False)+'\n')
def append(p,x):
    with p.open('a',encoding='utf-8') as f: f.write(json.dumps(x,ensure_ascii=False)+'\n')
def index(rows,key):
    d={}
    for x in rows:
        k=key(x)
        assert k not in d, ('duplicate', k)
        d[k]=x
    return d

def plain(x): return json.loads(json.dumps(x,ensure_ascii=False))
def digest(x): return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def viewrows(view): return plain([asdict(x) for x in view])

def setup(create=False):
    gm=load(G/'manifest.json')
    assert gm['config']['baseline_version']=='bge_frozen_v2'
    assert gm['config']['loop']['strategy']=='A'
    if create:
        with tarfile.open(G/'source_snapshot.tar.gz','r:gz') as tar:
            for name in FILES:
                member=tar.getmember(name)
                assert member.isfile()
                data=tar.extractfile(member).read()
                assert hashlib.sha256(data).hexdigest()==gm['source_sha256'][name], name
                dest=S/name
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(data)
    for name in FILES:
        assert sha(S/name)==gm['source_sha256'][name],name
    sys.path.insert(0,str((S/'src').resolve()))
    from medical_conflict_rag.contracts import Candidate, Evidence, SourceRef, Sentence, RawOutput, OutputFormatError, IdentityError, LoopConfig
    from medical_conflict_rag.pipeline import EvidenceMemory, WorkingSet
    from medical_conflict_rag.model_ports import QwenRoles
    from medical_conflict_rag.generation import GenerationConfig, TransformersChatBackend, generation_configs
    from medical_conflict_rag.adapters import parse_extraction, parse_answer
    ns=locals().copy()
    ns.update(json=json,copy=copy,Counter=Counter,LETTERS=tuple('ABCDE'),FIELDS={'extractor':'SENTENCES','judge':'CONTEXT','reasoner':'EVIDENCE'})
    # Reuse only the original definitions needed here. Avoid importing unrelated runners.
    for path,names in [(A+'benchmark.py',{'McqRoles','score_rows'}),(A+'source_context.py',{'add_source_context'})]:
        tree=ast.parse((S/path).read_text(encoding='utf-8'))
        nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
        assert {n.name for n in nodes}==names
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(S/path),'exec'),ns)
    return ns,gm

def candidate(row,Candidate,SourceRef):
    d=copy.deepcopy(row); d['source']['section_path']=tuple(d['source']['section_path']); d['source']=SourceRef(**d['source'])
    return Candidate(**d)

def evidence(row,Evidence,SourceRef):
    d=copy.deepcopy(row); d['source']['section_path']=tuple(d['source']['section_path']); d['source']=SourceRef(**d['source'])
    return Evidence(**d)

def prepare():
    assert not O.exists(), 'Output already exists; do not overwrite.'
    assert load(P/'final_extraction_v1/summary.json')['covered_chunks']==466
    ns,gm=setup(True)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(M),local_files_only=True,trust_remote_code=False)
    Candidate,SourceRef,Sentence,Evidence,RawOutput=[ns[k] for k in ('Candidate','SourceRef','Sentence','Evidence','RawOutput')]
    Memory,WorkingSet,LoopConfig=[ns[k] for k in ('EvidenceMemory','WorkingSet','LoopConfig')]
    budgets=ns['generation_configs'](gm['config']['generation']); budgets.pop('setr')
    cfg=budgets['reasoner']; assert asdict(cfg)=={'input_limit':16384,'context_limit':20480,'max_new_tokens':1024}
    policy=LoopConfig(**gm['config']['loop']).evidence_view_policy; assert policy=='accumulate'
    manifest=load(P/'manifest.json'); chosen=set(manifest['question_ids']); assert len(chosen)==50
    runtime=index(readl(P/'e0_reasoner_inputs.jsonl'),lambda x:x['question_id']); assert set(runtime)==chosen
    merged=index(readl(P/'final_extraction_v1/merged_results.jsonl'),lambda x:x['key']); assert len(merged)==116
    assert all(x['full_coverage'] and not x['missing_chunks'] for x in merged.values())
    docwise=list(readl(P/'final_extraction_v1/docwise_results.jsonl')); assert len(docwise)==466 and all(x['valid'] for x in docwise)
    # Freeze every source file used to construct the new inputs (no gold).
    paths=[G/'manifest.json',G/'source_snapshot.tar.gz',P/'manifest.json',P/'e0_reasoner_inputs.jsonl',P/'final_extraction_v1/merged_results.jsonl',P/'final_extraction_v1/docwise_results.jsonl']
    traces=defaultdict(list); ecalls=defaultdict(deque); reasoners={}
    for shard in ('gpu0','gpu1'):
        for name in ('traces.jsonl','model_calls.jsonl'): paths.append(G/shard/name)
        for t in readl(G/shard/'traces.jsonl'):
            if t['question_id'] in chosen: traces[t['question_id']].append(t)
        for i,x in enumerate(readl(G/shard/'model_calls.jsonl'),1):
            q=x.get('question_id')
            if q not in chosen: continue
            if x.get('role')=='extractor': ecalls[q].append((f'{shard}:{i}',x))
            if x.get('role')=='reasoner':
                assert q not in reasoners; reasoners[q]=x
    assert set(traces)==set(reasoners)==chosen
    assert sum(map(len,ecalls.values()))==116
    source_hashes={str(p):sha(p) for p in paths}
    used=set(); prepared=[]; turn_audit=[]
    for n,q in enumerate(sorted(chosen),1):
        old=reasoners[q]; rt=runtime[q]
        assert old['messages']==rt['messages'] and old['config']==rt['generation_config']==asdict(cfg)
        assert old['asset_id']=='qwen3_4b_instruct_2507' and old['do_sample'] is False
        question=json.loads(old['messages'][1]['content'])['ORIGINAL QUESTION']
        history={}; metadata={}; selections=[]; mem0=Memory(); mem1=Memory()
        ts=sorted(traces[q],key=lambda t:t['turn'])
        assert [t['turn'] for t in ts]==list(range(1,len(ts)+1))
        def add_metadata(msg):
            for d in json.loads(msg[1]['content'])['SOURCE_METADATA']['documents']:
                k=d['document_id']; assert k not in metadata or metadata[k]==d
                metadata[k]=d
        add_metadata(old['messages'])
        for t in ts:
            turn=t['turn']
            assert t['working_set_update']['committed'] is True, (q,turn,'uncommitted')
            assert t['evidence_view_policy']==policy
            for hit in t['retrieval_hits']:
                c=candidate(hit['candidate'],Candidate,SourceRef); k=c.candidate_id
                assert k not in history or history[k]==c
                history[k]=c
            selected=tuple(t['setr_selected_ids']); assert list(selected)==t['working_set_after']['candidate_ids']
            working=WorkingSet(turn,selected); selections.append({'turn':turn,'selected_candidate_ids':list(selected)})
            sm=tuple(Sentence(**s) for s in (t.get('sentence_map') or []))
            if sm:
                key,call=ecalls[q].popleft(); assert key not in used
                assert call['messages']==t['extractor_messages'] and call['raw']==t['extractor_raw'],(q,turn,'call mismatch')
                assert merged[key]['question_id']==q
                supplied=json.loads(call['messages'][1]['content'])['SENTENCES']
                assert supplied==[{'id':s.local_id,'candidate_id':s.candidate_id,'text':s.text} for s in sm]
                add_metadata(call['messages']); used.add(key)
                ids=merged[key]['selected_sentence_ids']
                picked0=ns['parse_extraction'](RawOutput(**call['raw']),sm)
                picked1=ns['parse_extraction'](RawOutput(json.dumps({'evidence_global_ids':ids})),sm)
                assert {x.candidate_id for x in picked1}==set(selected),(q,turn,'E1 coverage')
            else:
                assert not t.get('extractor_raw')
                picked0=picked1=()
            ext0=tuple(Evidence.from_sentence(s,history[s.candidate_id]) for s in picked0)
            ext1=tuple(Evidence.from_sentence(s,history[s.candidate_id]) for s in picked1)
            assert viewrows(ext0)==t['extracted_evidence'],(q,turn,'E0 extraction order')
            changes=mem0.update(ext0,working,policy,turn)
            assert plain(changes)==t['evidence_changes'],(q,turn,'E0 changes')
            mem1.update(ext1,working,policy,turn)
            assert viewrows(mem0.view())==t['judge_evidence_view'],(q,turn,'E0 memory')
            turn_audit.append({'question_id':q,'turn':turn,'e0_view_count':len(mem0.view()),'e1_view_count':len(mem1.view()),'historical_gap_items':t['gap_items'],'historical_sufficiency':t['sufficiency']})
        assert not ecalls[q],(q,'unused calls')
        assert ts[-1]['reasoner_evidence_view']==viewrows(mem0.view())
        assert ts[-1]['reasoner_document_selection_history']==selections
        class Catalog:
            def metadata(self,doc): return copy.deepcopy(metadata[doc])
        class Capture:
            def generate(self,messages,*,role,config):
                assert role=='reasoner' and config==cfg
                return ns['add_source_context'](messages,role,history,Catalog())
        roles=ns['McqRoles'](Capture(),budgets,citation_id_mode='call_local',document_order_mode='per_turn')
        msg0=roles.answer(question,mem0.view(),document_selection_history=selections)
        msg1=roles.answer(question,mem1.view(),document_selection_history=selections)
        assert msg0==old['messages'],(q,'E0 reasoner messages differ')
        assert roles.answer_citation_id_map(mem0.view())==ts[-1]['reasoner_citation_id_map']
        def measure(msg):
            prompt=tokenizer.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
            return len(tokenizer(prompt,add_special_tokens=False,truncation=False)['input_ids']),hashlib.sha256(prompt.encode()).hexdigest()
        n0,h0=measure(msg0); n1,h1=measure(msg1)
        assert n0==old['input_tokens'] and h0==old['prompt_sha256'],(q,'E0 tokenizer drift')
        over=n1>cfg.input_limit or n1+cfg.max_new_tokens>cfg.context_limit
        prepared.append({'question_id':q,'messages':msg1,'messages_sha256':digest(msg1),'prompt_sha256':h1,'generation_config':asdict(cfg),'e0_input_tokens':n0,'e1_input_tokens':n1,'over_budget':over,'evidence':viewrows(mem1.view()),'citation_id_map':roles.answer_citation_id_map(mem1.view()),'e0_evidence_count':len(mem0.view()),'e1_evidence_count':len(mem1.view())})
        print(f'CPU [{n}/50] E0 exact; evidence {len(mem0.view())}->{len(mem1.view())}; tokens {n0}->{n1}; over_budget={over}',flush=True)
    assert used==set(merged) and len(used)==116
    assert len(prepared)==50
    assert all(sha(Path(p))==h for p,h in source_hashes.items())
    writel(O/'e1_inputs.jsonl',prepared); writel(O/'turn_audit.jsonl',turn_audit)
    summary={'questions':50,'e0_exact_messages':50,'matched_extractor_calls':116,'evidence_policy':policy,'e0_final_evidence_total':sum(x['e0_evidence_count'] for x in prepared),'e1_final_evidence_total':sum(x['e1_evidence_count'] for x in prepared),'e0_max_input_tokens':max(x['e0_input_tokens'] for x in prepared),'e1_max_input_tokens':max(x['e1_input_tokens'] for x in prepared),'e1_over_budget':sum(x['over_budget'] for x in prepared),'input_sha256':sha(O/'e1_inputs.jsonl'),'source_hashes':source_hashes,'gold_read':False,'gpu_calls':0}
    dump(O/'prepare_summary.json',summary); print(json.dumps(summary,indent=2)); print('PREPARE=PASS')

def run():
    import torch
    ns,gm=setup()
    p=load(O/'prepare_summary.json'); assert p['e0_exact_messages']==50 and sha(O/'e1_inputs.jsonl')==p['input_sha256']
    rows=list(readl(O/'e1_inputs.jsonl')); assert len(rows)==50 and len({x['question_id'] for x in rows})==50
    assert not (O/'predictions.jsonl').exists() and torch.cuda.device_count()==1
    current={}
    def sink(x): append(O/'model_calls.jsonl',{**x,'question_id':current['question_id']})
    backend=ns['TransformersChatBackend'].from_local(M,asset_id='qwen3_4b_instruct_2507',model_type='qwen3',device='cuda:0',compute_dtype='bfloat16',call_sink=sink)
    torch.cuda.reset_peak_memory_stats()
    for n,x in enumerate(rows,1):
        current=x; assert digest(x['messages'])==x['messages_sha256']
        cfg=ns['GenerationConfig'](**x['generation_config'])
        prompt=backend.tokenizer.apply_chat_template(x['messages'],tokenize=False,add_generation_prompt=True)
        assert hashlib.sha256(prompt.encode()).hexdigest()==x['prompt_sha256']
        assert len(backend.tokenizer(prompt,add_special_tokens=False,truncation=False)['input_ids'])==x['e1_input_tokens']
        raw=None; ans=None; error=None
        try:
            raw=backend.generate(x['messages'],role='reasoner',config=cfg)
            ev=tuple(evidence(r,ns['Evidence'],ns['SourceRef']) for r in x['evidence'])
            ans=asdict(ns['parse_answer'](raw,ev,citation_id_map=x['citation_id_map']))
        except ns['OutputFormatError'] as exc: error=str(exc)
        append(O/'predictions.jsonl',{'question_id':x['question_id'],'answer':ans,'raw':asdict(raw) if raw is not None else None,'error':error,'over_budget':x['over_budget'],'mode':'model_inference'})
        print(f'4B [{n}/50] valid={ans is not None} error={error}',flush=True)
    dump(O/'run_summary.json',{'questions':50,'predictions_sha256':sha(O/'predictions.jsonl'),'input_sha256':p['input_sha256'],'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'retrieval_calls':0,'setr_calls':0,'extractor_calls':0,'judge_calls':0,'gold_read':False}); print('RUN=PASS')

def score():
    ns,gm=setup(); r=load(O/'run_summary.json'); assert sha(O/'predictions.jsonl')==r['predictions_sha256']
    assert sha(L)==gm['data_outputs']['evaluation/labels.jsonl']['sha256']
    rows=list(readl(O/'e1_inputs.jsonl')); chosen={x['question_id'] for x in rows}; assert len(chosen)==50
    labels=[x for x in readl(L) if x['variant']=='shuffle_1' and x['question_id'] in chosen]; assert len(labels)==50
    for x in labels: assert x['display_to_original'][x['correct_display_option']]==x['correct_original_option']
    old=[x for x in readl(G/'predictions.jsonl') if x['question_id'] in chosen]; assert len(old)==50
    new=list(readl(O/'predictions.jsonl')); assert len(new)==50
    assert {x['question_id'] for x in old}=={x['question_id'] for x in new}==chosen
    s0=ns['score_rows'](labels,old); s1=ns['score_rows'](labels,new)
    assert s0['counts'].get('correct',0)==40,'Historical E0 baseline mismatch'
    d0=index(s0['details'],lambda x:x['question_id']); d1=index(s1['details'],lambda x:x['question_id']); nm=index(new,lambda x:x['question_id'])
    counts=Counter(); pairs=[]
    for q in sorted(chosen):
        a=d0[q]['status']=='correct'; b=d1[q]['status']=='correct'
        counts[(a,b)]+=1; pairs.append({'question_id':q,'e0':d0[q],'e1':d1[q],'e1_error':nm[q]['error'],'e1_over_budget':nm[q]['over_budget']})
    gain=counts[False,True]; loss=counts[True,False]
    summary={'questions':50,'e0_correct':40,'e1_correct':s1['counts'].get('correct',0),'e0_acc_pct':80.0,'e1_acc_pct':100*s1['accuracy'],'delta_pp':2*(gain-loss),'both_correct':counts[True,True],'wrong_to_correct':gain,'correct_to_wrong':loss,'both_wrong':counts[False,False],'e0_status_counts':s0['counts'],'e1_status_counts':s1['counts'],'e1_over_budget':sum(x['over_budget'] for x in new),'e1_errors':dict(Counter(x['error'] for x in new if x['error']))}
    writel(O/'paired_results.jsonl',pairs); dump(O/'score_summary.json',summary); print(json.dumps(summary,indent=2)); print('SCORE=PASS')

if __name__=='__main__':
    {'prepare':prepare,'run':run,'score':score}[sys.argv[1]]()
