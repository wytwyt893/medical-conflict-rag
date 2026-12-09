"""Import supplied controlled states, verify sources, freeze protocols; CPU only."""
import collections
import csv
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path
from functools import lru_cache

from protocol import ROOT, digest, schema, semantic_system, model_input, judge_messages
from protocol import SUFF_SYSTEM_PROMPT, C2, C3_NOTE

HERE = Path(__file__).resolve().parent
RUN = ROOT/'artifacts/runs/08_c_stage/c_judge_semantic_20261207_01'

def load(p):
    return json.loads(Path(p).read_text())

def readl(p):
    with Path(p).open() as f:
        return [json.loads(line) for line in f if line.strip()]

def sha(p):
    import hashlib
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def save(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f'.{os.getpid()}.tmp')
    with tmp.open('x') as f:
        json.dump(x, f, ensure_ascii=False, indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)

def writel(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False)+'\n')

@lru_cache(None)
def source_file(path, fmt):
    from medical_conflict_rag.paths import resolve_data_path
    p = Path(path)
    if not p.exists():
        p = resolve_data_path(p)
    if fmt == 'csv':
        csv.field_size_limit(sys.maxsize)
        with p.open() as f:
            rows = list(csv.DictReader(f))
    elif fmt == 'jsonl':
        rows = readl(p)
    else:
        rows = load(p)
    return rows, str(p), sha(p)

def verify_data():
    z = zipfile.ZipFile(ROOT/'c_prompt_dev56_v1.zip')
    expected = {'README.txt','judge_inputs.jsonl','original_cases.jsonl','primary_provisional_inputs.jsonl',
                'primary_provisional_labels.jsonl','provenance.jsonl','question_ledger.jsonl',
                'reference_labels.jsonl','state_review.csv','summary.json'}
    assert set(z.namelist()) == expected
    assert z.read('state_review.csv') == (ROOT/'state_review.csv').read_bytes(), 'CSV version mismatch'
    def rows(name):
        return [json.loads(line) for line in io.TextIOWrapper(io.BytesIO(z.read(name)),encoding='utf-8') if line.strip()]
    inputs, labels, prov = [rows(n+'.jsonl') for n in ['judge_inputs','reference_labels','provenance']]
    primary = rows('primary_provisional_labels.jsonl')
    cases = {r['dev_id']:r for r in rows('original_cases.jsonl')}
    ids = [r['state_id'] for r in inputs]
    assert len(ids) == 206 and len(set(ids)) == 206
    assert set(ids) == {x['state_id'] for x in labels} == {x['state_id'] for x in prov}
    assert len({r['dev_id'] for r in labels}) == len(cases) == 56
    labelmap = {r['state_id']:r for r in labels}
    assert len(primary) == 140 and len({x['state_id'] for x in primary}) == 140
    assert all(labelmap[x['state_id']] == x and x['benchmark'] == 'medevidence' for x in primary)
    primary_inputs = rows('primary_provisional_inputs.jsonl')
    imap = {r['state_id']:r for r in inputs}
    assert all(imap[x['state_id']] == x for x in primary_inputs)
    assert {x['state_id'] for x in primary_inputs} == {x['state_id'] for x in primary}
    assert collections.Counter(x['reference']['sufficient'] for x in labels) == {True:112,False:81,None:13}
    ledger = rows('question_ledger.jsonl')
    assert len(ledger) == 56
    csvrows = list(csv.DictReader(io.StringIO(z.read('state_review.csv').decode('utf-8-sig'))))
    assert len(csvrows) == 206
    for r in csvrows:
        ref = labelmap[r['state_id']]
        assert r['sufficient'] == {True:'True',False:'False',None:''}[ref['reference']['sufficient']]
        assert (r['primary_provisional']=='True') == (r['state_id'] in {x['state_id'] for x in primary})
    sources, exact, evidence_tasks, state_links = {}, 0, {}, {}
    pmap = {r['state_id']:r for r in prov}
    for r in inputs:
        question, _ = model_input(r)
        es = r['input']['CONTEXT']
        assert len({e['evidence_id'] for e in es}) == len(es)
        byid = {e['evidence_id']:e for e in pmap[r['state_id']]['evidence']}
        assert set(byid) == {e['evidence_id'] for e in es}
        state_links[r['state_id']] = []
        case = cases[labelmap[r['state_id']]['dev_id']]
        assert question == case['original_question']
        for e in es:
            p = byid[e['evidence_id']]; loc = p['source_location']
            source, path, h = source_file(loc['source_file'], loc['format'])
            if 'row_index' in loc:
                source = source[loc['row_index']]
            for field in loc['field_path']:
                source = source[field]
            quote = case['evidence_'+p['side']]['original_quotes'][p['quote_index']]
            assert source[loc['character_start']:loc['character_end']] == quote
            assert quote[p['quote_relative_start']:p['quote_relative_end']] == e['text']
            import hashlib
            assert hashlib.sha256(e['text'].encode()).hexdigest() == p['text_sha256']
            assert loc['document_id'] == e['document_id']
            sources[path] = h; exact += 1
            key = digest({'question':question,'evidence':e})
            evidence_tasks[key] = {'task_id':key, 'question':question, 'evidence':e}
            state_links[r['state_id']].append(key)
    # Connected components recomputed from source identities; no train/test split in this pilot.
    parents = {k:k for k in cases}
    def find(k):
        while parents[k] != k: k = parents[k]
        return k
    docqs = collections.defaultdict(list)
    for r in ledger:
        assert set(r['state_ids']) == {x['state_id'] for x in labels if x['dev_id']==r['dev_id']}
        for doc in r['source_ids']: docqs[doc].append(r['dev_id'])
    for qs in docqs.values():
        for q in qs[1:]: parents[find(q)] = find(qs[0])
    components = collections.defaultdict(list)
    for q in cases: components[find(q)].append(q)
    assert len(components) == 54
    for n in sorted(expected):
        dest = RUN/'supplied'/n; dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as f: f.write(z.read(n))
    writel(RUN/'runtime_inputs.jsonl', inputs)
    writel(RUN/'evidence_tasks.jsonl', evidence_tasks.values())
    save(RUN/'state_evidence_links.json', state_links)
    save(RUN/'data_acceptance.json',dict(passed=True, states=206, questions=56, primary=140,
       true=112,false=81,ambiguous=13, source_slices_exact=exact,
       unique_evidence_tasks=len(evidence_tasks), shared_document_components=list(components.values()),
       shared_documents={d:q for d,q in docqs.items() if len(q)>1}, source_hashes=sources,
       limitations=['GPT-assisted provisional labels, not expert Gold', 'All are controlled development states',
          'TempoMed missing MCQ options; diagnostic only', 'Health web credibility not verified',
          'No training or held-out test claim; related studies beyond shared IDs may remain'],
       input_zip_sha256=sha(ROOT/'c_prompt_dev56_v1.zip'),csv_sha256=sha(ROOT/'state_review.csv')))
    return inputs, list(evidence_tasks.values())

def model_assets():
    old = ROOT/'artifacts/runs/05_reasoner_ablation/g1_reasoner_overnight_20261202_01/qwen8_deployment.json'
    m27 = ROOT/'artifacts/runs/02_research/07_treerag_reproduction/qwen38_preparation_20261124_01/asset_validation_02/asset_identity.json'
    p4 = ROOT/'artifacts/models/qwen3_4b_instruct_2507/modelscope_20261030_01'
    d4, d8, d27 = load(p4/'DOWNLOAD.json'),load(old),load(m27)
    specs = {
      '4B':dict(path=str(p4),repo=d4['canonical_source'],revision=d4['canonical_revision'],
                expected={r['path']:r['sha256'] for r in d4['files']}, identity_source=str(p4/'DOWNLOAD.json'),
                python=str(ROOT/'artifacts/envs/inference/bin/python')),
      '8B':dict(path=d8['path'],repo=d8['repo'],revision=d8['revision'],expected=d8['sha256'],
                identity_source=str(old),python=str(ROOT/'artifacts/envs/treerag_qwen38/bin/python')),
      '27B':dict(path=d27['source_directory'],repo=d27['repo'],revision=d27['revision'],
                expected={n:v['sha256'] for n,v in d27['files'].items()},identity_source=str(m27),
                python=str(ROOT/'artifacts/envs/treerag_qwen38/bin/python')),
    }
    for key, s in specs.items():
        p = Path(s['path']); c = load(p/'config.json'); idx = load(p/'model.safetensors.index.json')
        weights = set(idx['weight_map'].values())
        names = weights | {'config.json','generation_config.json','model.safetensors.index.json',
                           'tokenizer.json','tokenizer_config.json'}
        names |= {x for x in ('chat_template.jinja','vocab.json','merges.txt','added_tokens.json') if (p/x).exists()}
        hashes, stats, params, dtypes = {}, {}, 0, collections.Counter()
        for n in sorted(names):
            assert n in s['expected'], (key, 'No recorded hash', n)
            hashes[n] = sha(p/n)
            assert hashes[n] == s['expected'][n], (key, 'Changed model', n)
            st = (p/n).stat(); stats[n] = [st.st_size,st.st_mtime_ns,st.st_ino]
            if n in weights:
                with (p/n).open('rb') as f:
                    h = json.loads(f.read(struct.unpack('<Q',f.read(8))[0]))
                for t in h.values():
                    if not isinstance(t,dict) or 'shape' not in t: continue
                    import math
                    num = math.prod(t['shape']); params += num; dtypes[t['dtype']]+=num
        print('MODEL_HASH_VERIFIED', key, params, flush=True)
        s.pop('expected')
        s.update(files_sha256=hashes,file_stats=stats,parameter_count=params,tensor_dtypes=dict(dtypes),
                 architecture=c['architectures'][0],model_type=c['model_type'],
                 native_context=c.get('text_config',c)['max_position_embeddings'],
                 revision_status='local bytes match prior locked receipt; no new remote verification',
                 quantization=None,compute_dtype='bfloat16')
    return specs

def prepare():
    if (RUN/'config.json').exists(): raise RuntimeError('Refuse to re-prepare finalized configuration')
    RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/'data_acceptance.json').exists():
        d=load(RUN/'data_acceptance.json')
        assert sha(ROOT/'c_prompt_dev56_v1.zip')==d['input_zip_sha256']
        assert sha(ROOT/'state_review.csv')==d['csv_sha256']
        for path,h in d['source_hashes'].items():assert sha(path)==h
        z=zipfile.ZipFile(ROOT/'c_prompt_dev56_v1.zip')
        assert (RUN/'runtime_inputs.jsonl').read_bytes()==z.read('judge_inputs.jsonl')
        inputs=readl(RUN/'runtime_inputs.jsonl');ev=readl(RUN/'evidence_tasks.jsonl')
    else:
        inputs, ev = verify_data()
    models = model_assets()
    for v in ('C3a','C3b','C3c'):
        save(RUN/'prompt_snapshots'/f'{v}.schema.json',schema(v))
        (RUN/'prompt_snapshots'/f'{v}.txt').write_text(semantic_system(v))
    for k,p in [('C1',SUFF_SYSTEM_PROMPT),('C2',C2),('C3_shared_note',C3_NOTE)]:
        (RUN/'prompt_snapshots'/f'{k}.txt').write_text(p)
    # Smoke sample is chosen by dataset/evidence length only, not reference correctness.
    smoke = []
    for b in ['medevidence','tempomed','healthcontradict']:
        candidates = [r for r in inputs if r['state_id'].startswith(b+':') and len(r['input']['CONTEXT'])==2]
        smoke.append(max(candidates,key=lambda r:sum(len(e['text']) for e in r['input']['CONTEXT']))['state_id'])
    groups = ['C1','C2']+[v+'_'+m for m in models for v in ('C3a','C3b','C3c')]
    config = dict(run_id=RUN.name, models=models,groups=groups,smoke_state_ids=smoke,states=206,
       semantic_unique_per_arm=len(ev),judge_model='4B',seed=20261207,
       generation=dict(dtype='bfloat16',attention='sdpa',batch_size=1,do_sample=False,num_beams=1,
                       enable_thinking=False,quantization=None,truncation=False,automatic_retries=0),
       judge=dict(input_limit=32768,context_limit=36864,max_new_tokens=1024),
       semantic=dict(input_limit=16384,context_limit=20480,max_new_tokens=2048),
       budgets=dict(max_judge_calls=206*11,max_semantic_calls=len(ev)*9,
                    max_total_calls=206*11+len(ev)*9,active_seconds=12*3600,call_timeout_seconds=300),
       gpu=dict(physical_candidates=[0,1],poll_seconds=30,idle_seconds=300,memory_threshold_mib=0,
                utilization_threshold=0,min_total_memory_mib=80000,single_worker=True,
                lock_directory='artifacts/tmux/tree04_parallel_gpu_locks'),
       smoke_gate='All IDs/JSON/schema/source references pass; no accuracy gate. Any failed arm stops; independent arms continue.',
       downstream_failure_policy='Any invalid semantic evidence => state invalid (no Judge call); original raw evidence never truncated.',
       schema_constrained_decoding=False,C3d_enabled=False,training=False,external_API=False,
       authorization='2026-12-07 user attachment and explicit overnight approval; no intermediate approvals needed',
       approved=True)
    save(RUN/'config.json',config)
    print('DATA_AND_CONFIG_READY',RUN,flush=True)
    # Tokenizers only; no GPU model or labels enter this child process.
    for key, m in models.items():
        subprocess.run([m['python'],str(HERE/'token_preflight.py'),'--run',str(RUN),'--model',key],check=True)
    save(RUN/'status.json',dict(stage='cpu_prepared',gpu_started=False,completed=0))

if __name__ == '__main__':
    prepare()
