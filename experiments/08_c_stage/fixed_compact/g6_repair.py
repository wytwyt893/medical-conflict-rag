"""Invalid-only G6 repair: 45 frozen final calls, 24 live QA. Gold is used only in merge."""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import tempomed_joint_e1 as base
from run import gpu_snapshots, idle
from medical_conflict_rag.adapters import parse_answer
from medical_conflict_rag.contracts import OutputFormatError, RawOutput
from medical_conflict_rag.generation import GenerationConfig

ROOT = base.q.ROOT
SOURCE = base.ROOT_OUT
OUT = SOURCE.parent / 'g6_invalid69_repair_20261209_01'
sys.path.insert(0, str(ROOT / 'experiments/05_reasoner_ablation'))
sys.path.insert(0, str(ROOT / 'experiments/03_benchmark/common'))
from citation_constraint import TokenConstraint
from repair_generation import guarded_messages
import partner_probe as partner

load, save, sha = base.q.load, base.q.save, base.q.sha
BUDGET = {'setr': GenerationConfig(32768,40960,8192),
          'reasoner': GenerationConfig(32768,40960,1024)}


def rows(p):
    with p.open() as f:
        for line in f:
            yield json.loads(line)


def original():
    result = {}
    for gpu in ('gpu0','gpu1'):
        folder = SOURCE / gpu
        samples = [load(p) for p in sorted((folder/'samples').glob('*.json'))]
        assert [r['question_id'] for r in samples] == load(folder/'manifest.json')['questions']
        for r in samples:
            qid = r['question_id']
            assert qid not in result
            result[qid] = r
    assert len(result) == 721
    return result


def prepare():
    if (OUT/'plan.json').exists():
        raise FileExistsError(OUT)
    orig = original()
    bad = {k:v['stop_reason'] for k,v in orig.items() if v['answer'] is None}
    assert Counter(bad.values()) == {'invalid_reasoner_output':45,'invalid_setr_output':11,
                                        'invalid_judge_output':7,'invalid_extractor_output':6}
    frozen = {}
    live_ids = []
    for qid, reason in bad.items():
        if reason != 'invalid_reasoner_output':
            live_ids.append(qid)
    for shard in ('gpu0','gpu1'):
        fld = SOURCE/shard
        for item in rows(fld/'traces.jsonl'):
            qid,t=item['question_id'],item['record']
            if bad.get(qid) == t.get('stop_reason') == 'invalid_reasoner_output':
                assert qid not in frozen
                frozen[qid] = dict(mapping=t['reasoner_citation_id_map'],view=t['reasoner_evidence_view'])
        for item in rows(fld/'model_calls.jsonl'):
            qid,r=item['question_id'],item['record']
            if qid in frozen and r['role']=='reasoner':
                case = frozen[qid]
                assert 'messages' not in case
                case['messages']=r['messages']
                pool=json.loads(r['messages'][1]['content'])['EVIDENCE']
                assert list(case['mapping'])==[e['evidence_id'] for e in pool]
                assert list(case['mapping'].values())==[e['evidence_id'] for e in case['view']]
                assert all(a['text']==b['text'] and a['candidate_id']==b['candidate_id'] for a,b in zip(pool,case['view'],strict=True))
                assert r['input_tokens']<=BUDGET['reasoner'].input_limit
    assert len(frozen)==45 and all('messages' in r for r in frozen.values())
    save(OUT/'offline_inputs.json',frozen)
    approval=load(base.five.OUT/'partner_batch.json')
    approval.update(decision_reference='G6 invalid-only repair, 24 full QA on existing collection',call_limit=96)
    save(OUT/'partner_approval.json',approval)
    plan=dict(offline=list(frozen),live=live_ids,source=str(SOURCE),original_digest=base.q.digest(orig),
              input_sha=sha(OUT/'offline_inputs.json'),authority_sha=sha(OUT/'partner_approval.json'),
              code=sha(__file__),baseline_code=base.versions(),citation_grammar=sha(Path(sys.modules['citation_constraint'].__file__)),
              format_guard=sha(Path(sys.modules['repair_generation'].__file__)),
              device='physical GPU0',model_sources=load(SOURCE/'gpu0/manifest.json')['models'],
              max_retrieve=96,format='role-specific strict output and per-call citation whitelist',
              budgets={k:asdict(v) for k,v in BUDGET.items()},other_budgets='original G6',reasoner_prompt='original unchanged')
    save(OUT/'plan.json',plan)
    print('Prepared 45 source-verified final calls and 24 live QA',flush=True)


class RepairModel(base.Model):
    def generate(self,messages,*,role,config):
        config=BUDGET.get(role,config)
        if role!='reasoner':
            messages=guarded_messages(messages,role)
            if role=='extractor':
                # E1 already requires one actual selection per chunk.
                messages[0]['content']=messages[0]['content'].replace('If no supplied sentence is useful, use {"evidence_global_ids": []}.',
                    'Choose at least one of the provided sentence IDs for this chunk as required by E1.')
            return super().generate(messages,role=role,config=config)
        tok=self.tokenizer
        ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
        allowed=[e['evidence_id'] for e in json.loads(messages[1]['content'])['EVIDENCE']]
        eos=self.model.generation_config.eos_token_id
        eos=set(eos if isinstance(eos,list) else [eos]) | {tok.eos_token_id}
        eos.discard(None)
        if not hasattr(self,'trie'):
            self.trie=TokenConstraint.build_trie(tok)
        gate=TokenConstraint(tok,allowed,len(ids),eos,self.trie)
        started=time.monotonic()
        row=dict(role=role,model=self.name,messages=messages,input_tokens=len(ids),allowed=allowed,config=asdict(config))
        try:
            if len(ids)>config.input_limit or len(ids)+config.max_new_tokens>min(self.context,config.context_limit):
                raise OutputFormatError('Reasoner input exceeds repair budget; no truncation')
            t=self.torch
            tensor=t.tensor([ids],device=self.device)
            signal.alarm(600)
            try:
                with t.inference_mode():
                    seq=self.model.generate(input_ids=tensor,attention_mask=t.ones_like(tensor),do_sample=False,
                        num_beams=1,max_new_tokens=config.max_new_tokens,use_cache=True,eos_token_id=sorted(eos),
                        pad_token_id=tok.pad_token_id,prefix_allowed_tokens_fn=gate)
            finally:
                signal.alarm(0)
            new=seq[0,len(ids):].tolist()
            assert gate.calls==len(new)
            raw=RawOutput(tok.decode(new,skip_special_tokens=True),'stop' if new[-1] in eos else 'length')
            row.update(raw=asdict(raw),output_tokens=len(new),peak_gib=t.cuda.max_memory_allocated(self.device)/2**30)
            return raw
        except Exception as exc:
            row['error']=repr(exc)
            raise
        finally:
            self.sink(dict(row,seconds=time.monotonic()-started))


def offline(plan):
    current={}
    def log(row):
        base.q.lines(OUT/'offline_calls.jsonl',dict(question_id=current['qid'],record=row))
    spec=base.five.SPECS['8B']
    for name,expected in spec['file_stats'].items():
        p=Path(spec['path'])/name
        st=p.stat()
        if [st.st_size,st.st_mtime_ns,st.st_ino]!=expected:
            assert sha(p)==spec['files_sha256'][name]
    model=RepairModel(spec['path'],'cuda:0','Qwen3-8B',log)
    data=load(OUT/'offline_inputs.json')
    for i,qid in enumerate(plan['offline'],1):
        current['qid']=qid
        c=data[qid]
        status('离线重放 8B 回答',done=i-1,total=45,qid=qid)
        rec=dict(question_id=qid,repair_mode='frozen_final_call',answer=None)
        try:
            raw=model.generate(c['messages'],role='reasoner',config=BUDGET['reasoner'])
            answer=parse_answer(raw,[SimpleNamespace(evidence_id=e['evidence_id']) for e in c['view']],citation_id_map=c['mapping'])
            assert answer.answer in list('ABCDE')
            rec['answer']=asdict(answer)
        except OutputFormatError as exc:
            rec['error']=str(exc)
        save(OUT/'offline_samples'/f'{i:04}.json',rec)
        print('offline',i,'/45',qid,'valid',bool(rec['answer']),flush=True)


def live(plan,uuid):
    dest=OUT/'live24'
    original_manifest=load(SOURCE/'gpu0/manifest.json')
    # Bind the original worker to new, independent outputs, the exact failed cohort and the new approval.
    target=set(plan['live'])
    assert len(target)==24
    base.OUT=dest
    base.TOTAL=len(target)
    base.SHARD='gpu0'
    base.Model=RepairModel
    base.select_shard=lambda qs:[x for x in qs if x.question_id in target]
    ordered=[r['query_id'] for r in rows(partner.bundle/'windows/full/queries.jsonl') if r['query_id'] in target]
    assert len(ordered)==24
    def fetch(path,limit):
        assert limit==96
        r=partner.rcfg
        os.environ[r['base_url_env']]=r['expected_base_url']
        return partner.online.PartnerRetriever(partner.bundle,r['expected_collection'],path,topk=20,timeout_seconds=120,
            max_requests=limit,scope='full',approval_file=OUT/'partner_approval.json',import_log=ROOT/r['import_log'],
            embedding_model=r['embedding_model'])
    base.retriever=fetch
    # Original worker independently verifies baseline input/model/code receipts.
    save(dest/'manifest.json',dict(original_manifest,questions=ordered,max_calls_retrieve=96,
        repair_plan_sha256=sha(OUT/'plan.json'),actual_approval=sha(OUT/'partner_approval.json'),
        repair_budgets=plan['budgets']))
    base.worker([uuid])


def merge(plan):
    orig=original()
    assert base.q.digest(orig)==plan['original_digest']
    fixed={}
    for mode,dir_name in [('offline','offline_samples'),('live','live24/samples')]:
        part=[load(p) for p in sorted((OUT/dir_name).glob('*.json'))]
        assert len(part)==len(plan[mode]) and {v['question_id'] for v in part}==set(plan[mode])
        for r in part:
            qid=r['question_id']
            assert qid not in fixed and orig[qid]['answer'] is None
            fixed[qid]=r
    merged=[dict(question_id=k,answer=fixed.get(k,r)['answer']) for k,r in orig.items()]
    expected=set(orig)
    labels=[l for l in rows(ROOT/'artifacts/data/derived/tempomed/mcq_v1/evaluation/labels.jsonl') if l['question_id'] in expected]
    assert len(labels)==len(merged)==721 and len(fixed)==69
    result=base.live.BASE.task.score_rows(labels,merged)
    save(OUT/'merged_predictions.json',merged)
    save(OUT/'merged_score.json',result)
    return result['counts']


def status(stage,**kwargs):
    save(OUT/'status.json',dict(stage=stage,time=time.strftime('%F %T'),**kwargs))


def safe_gpu():
    card=next(s for s in gpu_snapshots() if s['index']==0)
    return card, idle(card,dict(base.q.BASE['gpu'],memory_threshold_mib=0,utilization_threshold=0))


def run_phase(phase):
    plan=load(OUT/'plan.json')
    assert plan['code']==sha(__file__) and plan['input_sha']==sha(OUT/'offline_inputs.json')
    assert plan['baseline_code']==base.versions() and plan['authority_sha']==sha(OUT/'partner_approval.json')
    assert plan['citation_grammar']==sha(Path(sys.modules['citation_constraint'].__file__))
    assert plan['format_guard']==sha(Path(sys.modules['repair_generation'].__file__))
    marker=OUT/(phase+'.started')
    if marker.exists(): raise RuntimeError(f'{phase} previously attempted; no automatic replay')
    if phase=='live':
        import http.client
        from urllib.parse import urlsplit
        url=urlsplit(partner.rcfg['expected_base_url'])
        conn=http.client.HTTPConnection(url.hostname,url.port,timeout=12)
        try:
            conn.request('GET','/healthz')
            response=conn.getresponse()
            assert response.status==200 and json.loads(response.read())['ready'] is True
        finally: conn.close()
    lockdir=ROOT/base.q.BASE['gpu']['lock_directory']
    with (lockdir/'gpu0.lock').open('a+') as lock:
        while True:
            card,ok=safe_gpu()
            if ok:
                time.sleep(30)
                next_card,ok=safe_gpu()
                if ok and next_card['uuid']==card['uuid']:
                    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError: pass
                    else:
                        if safe_gpu()[1]: break
                        fcntl.flock(lock,fcntl.LOCK_UN)
            status('等待 GPU0 空闲',phase=phase)
            time.sleep(30)
        with marker.open('x') as f: f.write(card['uuid'])
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=card['uuid'],TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2')
        subprocess.run([sys.executable,'-Bu',__file__,'worker',phase,card['uuid']],check=True,env=env,timeout=6*3600)


if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='prepare':
        prepare()
    elif cmd=='worker':
        import torch
        phase,uuid=sys.argv[2:]
        card,available=safe_gpu()
        assert available and card['uuid']==uuid
        if phase=='offline':
            assert torch.cuda.device_count()==1
            assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==uuid.lower().removeprefix('gpu-')
        # Live worker performs its own idle and in-process CUDA identity checks before loading.
        def timeout(*args): raise TimeoutError('generation exceeded 600 seconds')
        signal.signal(signal.SIGALRM,timeout)
        plan=load(OUT/'plan.json')
        if phase=='offline': offline(plan)
        elif phase=='live': live(plan,uuid)
    elif cmd in ('queue','continue-live'):
        try:
            if cmd=='queue':
                status('准备离线回答补跑',total=45)
                run_phase('offline')
            assert len(list((OUT/'offline_samples').glob('*.json')))==45
            status('检查合作方连接，准备 24 题完整问答')
            run_phase('live')
            counts=merge(load(OUT/'plan.json'))
            status('补跑及合并评分完成',counts=counts)
        except Exception as exc:
            status('已停止',error=repr(exc),offline_done=len(list((OUT/'offline_samples').glob('*.json'))),
                   live_done=len(list((OUT/'live24/samples').glob('*.json'))))
            raise
