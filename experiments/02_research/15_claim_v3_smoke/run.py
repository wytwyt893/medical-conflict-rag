#!/usr/bin/env python3
"""完整两篇输入的独立Claim实验；Schema/接收器只复用13目录，默认CPU。"""
from __future__ import annotations
from copy import deepcopy
from importlib import import_module
from pathlib import Path
import argparse
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
R = import_module('experiments.02_research.14_claim_v2_smoke.run')
I, D, S, K = R.I, R.D, R.S, R.K
CFG_PATH = Path(__file__).with_name('experiment.toml')
V2 = ROOT/'artifacts/runs/02_research/14_claim_v2_smoke/qid3_20261119_03'

PROTOCOL = '''Extract question-relevant, reported medical RESULTS from the CURRENT document only.
Evidence-first has two logical steps within this one response:
A. Identify reported outcomes, their actual results/statistics and the study/clinical context needed to interpret each result. A title, research aim, outcome definition or measurement schedule alone is not evidence of a treatment effect.
B. For each independent outcome result, FIRST enumerate its complete source_span_ids, THEN fill fields from those spans. Emit only the final shared-schema JSON, without Step A notes, analysis keys, Markdown or additional output structures.
Every field anchor's span_id MUST be in that Claim's source_span_ids and in CURRENT source_spans. Copy existing IDs; never invent IDs or character offsets. Cite other supplied sentences from the same study when they provide necessary population, intervention, comparator or follow-up. Do not assume same paper proves the same study or subgroup.
Literal fields use exact, case-sensitive source wording that appears CONTIGUOUSLY in their cited quote. Do not paraphrase a field value, silently normalize synonyms, or insert words from the question. Copy quotes that occur uniquely in their parent span. Unknown context uses null/anchors=[]; unknown findings use unknown/anchors=[]. Do not force all PICO fields to be known. Study/comparison/subgroup identifiers are null unless their exact value occurs in the supplied evidence; do not invent labels like 'drug vs placebo'.
Direction and statistical_status are enum labels, with anchors to the actual result/statistical sentence. A nonsignificant difference is not proof of no treatment effect. Preserve trends and uncertainty. Separate patient-reported, clinician-reported and objective-test outcomes; use independent atomic Claims rather than a combined general memory effect. Do not borrow a result direction from another outcome. Distinguish a report of what was measured from a report of what happened.
Several spans may jointly support one outcome result within a justified study/comparison; one sentence may support distinct Claims about distinct outcomes. Do not combine papers. Do not output background or methods as a standalone efficacy Claim. Select up to the existing Schema maximum of question-relevant outcome results; never exceed that maximum or claim completeness.
The FICTIONAL EXAMPLE below is unrelated to the current case and demonstrates format only. Its IDs, facts and numbers MUST NOT enter the current output. The only admissible source IDs are in CURRENT source_spans in the user message. Never answer the benchmark question or invent an unreported condition.'''


def config():
    return tomllib.loads(CFG_PATH.read_text())


def defaults(spec=None):
    """字段和unknown表示从共享Schema读取，不维护第二份字段列表。"""
    spec = spec or I.schema()
    fields = {}
    for name in spec['$defs']['fields']['required']:
        ref = spec['$defs']['fields']['properties'][name]['$ref'].split('/')[-1]
        value = spec['$defs'][ref]['properties']['value']
        fields[name] = dict(value='unknown' if 'unknown' in value.get('enum', []) else None, anchors=[])
    return fields


def format_guide(spec=None):
    spec = spec or I.schema()
    rows = []
    for name in spec['$defs']['fields']['required']:
        ref = spec['$defs']['fields']['properties'][name]['$ref'].split('/')[-1]
        rule = spec['$defs'][ref]['properties']['value']
        rows.append(dict(field=name, required=True, structure_required=spec['$defs'][ref]['required'],
            value_types=rule['type'], allowed_enum=rule.get('enum'),
            unknown='unknown' if 'unknown' in rule.get('enum', []) else None,
            value_mode='enum_with_evidence' if 'enum' in rule else 'verbatim_substring_with_evidence'))
    return dict(root_required=spec['required'], claim_required=spec['$defs']['claim']['required'],
        max_claims=spec['properties']['claims']['maxItems'], fields=rows,
        scope_required=spec['$defs']['study_scope']['required'],
        scope_types={k: v['type'] for k,v in spec['$defs']['study_scope']['properties'].items()},
        anchor_required=spec['$defs']['anchor']['required'],
        anchor_types={k: v.get('type', '$ref:'+v.get('$ref','')) for k,v in spec['$defs']['anchor']['properties'].items()},
        source_span_ids_rule=spec['$defs']['claim']['properties']['source_span_ids'],
        anchor_rule='Every anchor ID must name a CURRENT provided span AND belong to this Claim source_span_ids. Exact quotes and literal field values are checked; no automatic repairs.',
        schema_decoding_enabled=False)


def fictional_example():
    """完全虚构、与qid3无关；Schema与真实出处校验均通过的两Span示例。"""
    context = 'Adults with episodic migraine received Zeta-A or placebo for 8 weeks.\n'
    result = 'Zeta-A reduced monthly headache days compared with placebo (p = 0.02).'
    cid, doc = 'fictional:migraine:chunk:example', 'fictional:migraine:study'
    text = context + result
    corpus = {cid: dict(candidate_id=cid, text=text, source=dict(document_id=doc))}
    spans = [D.span(dict(document_id=doc,chunk_id=cid,quote=context,span=[0,len(context)])),
             D.span(dict(document_id=doc,chunk_id=cid,quote=result,span=[len(context),len(text)]))]
    fields = defaults()
    values = dict(population=('Adults with episodic migraine',0),intervention=('Zeta-A',0),
        comparator=('placebo',0),outcome=('monthly headache days',1),follow_up=('8 weeks',0),
        direction=('lower',1),statistical_status=('significant',1),outcome_measurement=('monthly headache days',1))
    for key,(value,n) in values.items():
        fields[key] = dict(value=value,anchors=[dict(span_id=spans[n]['span_id'],quote=spans[n]['quote'])])
    spec = I.schema()
    claim = dict(source_span_ids=[s['span_id'] for s in spans], fields=fields, atomic_proposition=result,
        study_scope={k:None for k in spec['$defs']['study_scope']['required']})
    example = dict(claims=[claim])
    if I.schema_errors(example):
        raise ValueError('Fictional example differs from shared Schema')
    checked = I.receive(json.dumps(example),spans,corpus)
    if len(checked['accepted_claims']) != 1:
        raise ValueError('Fictional example failed shared source/field checks')
    return dict(fictional=True,source_spans=spans,output=example), checked


def prompt():
    example, _ = fictional_example()
    return (PROTOCOL+'\nSHARED_OUTPUT_SCHEMA\n'+json.dumps(I.schema(),ensure_ascii=False)
        +'\nSCHEMA_DERIVED_FIELD_GUIDE\n'+json.dumps(format_guide(),ensure_ascii=False)
        +'\nFICTIONAL_EXAMPLE_INPUT (not the current document)\n'+json.dumps({'source_spans':example['source_spans']},ensure_ascii=False)
        +'\nFICTIONAL_EXAMPLE_OUTPUT (format only; do not copy these facts or IDs)\n'+json.dumps(example['output'],ensure_ascii=False))


def full_documents(data):
    corpus = {c['candidate_id']:c for c in data['selected_chunks']}
    documents = []
    seen = set()
    for chunk in data['selected_chunks']:
        rows = [r for r in data['sentence_map'] if r['candidate_id']==chunk['candidate_id']]
        spans = S.selected_sources(data,[r['local_id'] for r in rows])
        I.verify_registry(spans,corpus)
        cursor = 0
        for row,source in zip(rows,spans):
            if source['span'][0]!=cursor or source['quote']!=row['text']:
                raise I.IdentityError('Missing/reordered/gapped current sentence')
            cursor=source['span'][1]
            if source['span_id'] in seen:
                raise I.IdentityError('Repeated current source span')
            seen.add(source['span_id'])
        if cursor!=len(chunk['text']) or ''.join(s['quote'] for s in spans)!=chunk['text']:
            raise I.IdentityError('Selected Chunk not completely visible')
        documents.append(dict(document_id=chunk['source']['document_id'],chunk_id=chunk['candidate_id'],
            source_spans=spans,sentence_ids=[r['local_id'] for r in rows],
            original_sentences=len(rows),actual_sentences=len(spans),characters=cursor,complete=True))
    if len(documents)!=2 or len(seen)!=26 or seen!={s['span_id'] for s in data['span_registry'].values()}:
        raise I.IdentityError('Exactly the full two original documents / 26 spans are required')
    return documents


def prepare_jobs(data):
    system = prompt()
    jobs = []
    for n,doc in enumerate(full_documents(data),1):
        payload = {'ORIGINAL QUESTION':data['question'],'document_id':doc['document_id'],
            'chunk_id':doc['chunk_id'],'source_spans':doc['source_spans']}
        D.clean(payload)
        jobs.append(dict(job=f'V3_document_{n}',document_id=doc['document_id'],
            messages=[dict(role='system',content=system),dict(role='user',content=json.dumps(payload,ensure_ascii=False))]))
    return jobs


def history_records():
    records = R.old_receipts()
    manifest_path=V2/'completion_manifest.json'
    records += json.loads(manifest_path.read_text())['files'] + [R.record(manifest_path)]
    unique={r['path']:r for r in records}
    R.verify(unique.values())
    return list(unique.values())


def prepare():
    cfg=config();run=ROOT/cfg['run']
    if cfg['max_calls']!=2 or any(cfg[k] for k in ('lora','judge_gpu','selector_gpu','api','training')):
        raise PermissionError('Only two isolated document Builder requests are supported')
    protected=history_records();data=R.fixed_input();docs=full_documents(data);jobs=prepare_jobs(data)
    example,checked=fictional_example();tok=S.tokenizer();counts=[]
    for job in jobs:
        text=tok.apply_chat_template(job['messages'],tokenize=False,add_generation_prompt=True)
        count=len(tok.encode(text,add_special_tokens=False));counts.append(count)
        if count>cfg['input_limit'] or count+cfg['output_limit']>cfg['context_limit']:
            raise ValueError('Input budget exceeded; no GPU may start')
    run.mkdir(parents=True,exist_ok=False)
    K.write_json(run/'fixed_input.json',data);K.write_rows(run/'prepared_inputs.jsonl',jobs)
    K.write_json(run/'preflight.json',dict(documents=docs,total_original_sentences=26,total_actual_sentences=26,
        schema_sha256=S.file_hash(I.SCHEMA_PATH),schema_changed=False,max_claims_per_document=I.schema()['properties']['claims']['maxItems'],
        fictional_example=example,example_schema_pass=True,example_source_pass=len(checked['accepted_claims'])==1,
        input_tokens=counts,template=example['output'],template_schema_pass=True,
        structured_decoding=False,medical_accuracy=None,gold_recall=None,conflict_f1=None))
    K.write_json(run/'protected_inputs.json',protected)
    transcript=['CPU PREFLIGHT: 26/26 sentences; full selected chunks; schema unchanged.']
    for doc,job,count in zip(docs,jobs,counts):
        transcript.append(f'\n{doc["document_id"]}: {doc["actual_sentences"]}/{doc["original_sentences"]} sentences, input_tokens={count}')
        transcript.append('SOURCE SPANS\n'+json.dumps(doc['source_spans'],ensure_ascii=False,indent=2))
        transcript.append('FULL ACTUAL MESSAGES\n'+json.dumps(job['messages'],ensure_ascii=False,indent=2))
    text='\n'.join(transcript)+'\n';(run/'preflight.log').write_text(text);print(text,flush=True)
    code=sorted(set([CFG_PATH,*CFG_PATH.parent.glob('*.py'),ROOT/'tests/research/test_claim_v3_smoke.py',
        *Path(I.__file__).parent.glob('*.py'),I.SCHEMA_PATH,*Path(R.__file__).parent.glob('*.py'),
        *Path(S.__file__).parent.glob('*.py'),*Path(K.__file__).parent.glob('*.py'),*(ROOT/'src/medical_conflict_rag').glob('*.py')]))
    with tarfile.open(run/'source_snapshot.tar.gz','x:gz') as archive:
        for path in code:archive.add(path,arcname=str(path.relative_to(ROOT)))
    manifest=dict(date=R.now(),git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        uncommitted_changes=True,max_calls=2,code_files=[R.record(p) for p in code],
        files=[R.record(run/name) for name in ('fixed_input.json','prepared_inputs.jsonl','preflight.json','preflight.log','protected_inputs.json','source_snapshot.tar.gz')],
        input_tokens=counts,schema_changed=False,source_spans_changed=False,full_coverage=True,
        context_and_prompt_both_changed_vs_v2=True,method_only_comparison=False,judge_calls=0,api_calls=0)
    K.write_json(run/'run_manifest.json',manifest)
    K.write_json(run/'gpu_approval.json',dict(gpu_approved=False,max_calls=2,
        manifest_sha256=S.file_hash(run/'run_manifest.json'),approval_text=None))
    K.write_json(run/'status.json',dict(status='cpu_prepared',calls=0,gpu_loaded=False,date=R.now()))
    print('SUMMARY '+json.dumps(dict(full_coverage=26,input_tokens=counts,max_calls=2,gpu_approved=False),ensure_ascii=False),flush=True)


def generate_two(data,jobs,backend,limits,save):
    jobs=list(jobs)
    if len(jobs)!=2 or jobs!=prepare_jobs(data):
        raise I.IdentityError('Only the two complete prepared documents may be generated')
    corpus={c['candidate_id']:c for c in data['selected_chunks']};rows=[]
    for job in jobs:
        print(f'{R.now()} START {job["job"]} {job["document_id"]}',flush=True)
        try:
            raw=backend.generate(job['messages'],role=job['job'],config=limits)
            spans=json.loads(job['messages'][1]['content'])['source_spans']
            validation=I.receive(raw.text,spans,corpus,raw.finish_reason)
        except I.OutputFormatError as exc:
            validation=dict(status='generation_format_error',proposed_count=None,schema_pass=0,source_pass=0,fields_pass=0,
                accepted_claims=[],claim_checks=[],errors=[dict(stage='generation',code='output_format',detail=str(exc))])
        row=dict(job=job['job'],document_id=job['document_id'],validation=validation)
        save(row);rows.append(row)
        print(f'{R.now()} END {job["job"]} proposed={validation["proposed_count"]} schema={validation["schema_pass"]} source={validation["source_pass"]} accepted={len(validation["accepted_claims"])}',flush=True)
    return rows


def authorized(run):
    approval=json.loads((run/'gpu_approval.json').read_text())
    if (approval.get('gpu_approved') is not True or approval.get('max_calls')!=2
        or approval.get('manifest_sha256')!=S.file_hash(run/'run_manifest.json') or not approval.get('approval_text')):
        raise PermissionError('This prepared two-call batch requires explicit user GPU approval')
    return approval


def execute():
    cfg=config();run=ROOT/cfg['run'];approval=authorized(run)
    manifest=json.loads((run/'run_manifest.json').read_text())
    R.verify(manifest['code_files']+manifest['files']);R.verify(json.loads((run/'protected_inputs.json').read_text()))
    if json.loads((run/'status.json').read_text())['status']!='cpu_prepared':
        raise PermissionError('One-shot batch; no automatic restart')
    if cfg['max_calls']!=2 or any(cfg[k] for k in ('lora','judge_gpu','selector_gpu','api','training')):
        raise PermissionError('Unexpected GPU scope')
    with (run/'execution_started').open('x') as lock:lock.write(R.now()+'\n')
    K.write_json(run/'execution_approval.json',approval)
    calls=[];started=time.monotonic();backend=None
    def status(state,**values):K.write_json(run/'status.json',dict(status=state,date=R.now(),calls=len(calls),**values))
    def timeout(*_):raise TimeoutError('20-minute hard limit; no automatic restart')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(cfg['hard_limit_seconds'])
    try:
        status('checking_identity',gpu_loaded=False)
        receipt=json.loads((D.SOURCE/'asset_check.json').read_text())
        for rec in receipt['checked_files']:
            if S.file_hash(S.model_path()/rec['path'])!=rec['sha256']:raise I.IdentityError('Base model hash changed')
        GPU=import_module('experiments.02_research.11_medical_evidence_state.annotate')
        first=[i for i in GPU.gpu_state() if i in (0,1)];print(f'{R.now()} IDLE_CHECK_1 {first}',flush=True)
        if not first:raise RuntimeError('No strictly idle GPU; no resource preemption')
        time.sleep(30)
        second=[i for i in GPU.gpu_state() if i in first];print(f'{R.now()} IDLE_CHECK_2 {second}',flush=True)
        if not second:raise RuntimeError('GPU not strictly idle on second check')
        gpu=second[0];os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
        from medical_conflict_rag.generation import TransformersChatBackend,GenerationConfig
        class Backend(TransformersChatBackend):
            def generation_options(self,role,input_tokens):
                return {'num_beams':1,'use_model_defaults':False},{'pilot':'claim_v3_full_documents','adapter':None}
        with (run/'model_calls.jsonl').open('x') as rawfile,(run/'claim_validation.jsonl').open('x') as resultfile:
            def sink(row):
                calls.append(row);rawfile.write(json.dumps(row,ensure_ascii=False)+'\n');rawfile.flush();os.fsync(rawfile.fileno())
            def save(row):
                resultfile.write(json.dumps(row,ensure_ascii=False)+'\n');resultfile.flush();os.fsync(resultfile.fileno())
                status('generating',gpu_loaded=True,physical_gpu=gpu)
            status('loading_model',gpu_loaded=False,physical_gpu=gpu)
            backend=Backend.from_local(S.model_path(),asset_id='qwen3_4b_instruct_2507_claim_v3',model_type='qwen3',
                device='cuda:0',compute_dtype=cfg['compute_dtype'],call_sink=sink)
            backend.torch.cuda.reset_peak_memory_stats('cuda:0')
            data=json.loads((run/'fixed_input.json').read_text());jobs=list(K.read_rows(run/'prepared_inputs.jsonl'))
            generate_two(data,jobs,backend,GenerationConfig(cfg['input_limit'],cfg['context_limit'],cfg['output_limit']),save)
            allocated=backend.torch.cuda.max_memory_allocated('cuda:0');reserved=backend.torch.cuda.max_memory_reserved('cuda:0')
            del backend.model;backend.torch.cuda.empty_cache()
        R.verify(manifest['code_files']+manifest['files']);R.verify(json.loads((run/'protected_inputs.json').read_text()))
        for rec in receipt['checked_files']:
            if S.file_hash(S.model_path()/rec['path'])!=rec['sha256']:raise I.IdentityError('Base model changed after inference')
        status('completed',gpu_loaded=False,physical_gpu=gpu,elapsed_seconds=time.monotonic()-started,
            peak_allocated_bytes=allocated,peak_reserved_bytes=reserved,judge_calls=0,api_calls=0,model_files_checked=len(receipt['checked_files']))
        print(f'{R.now()} COMPLETED calls={len(calls)} judge=0 api=0',flush=True)
    except BaseException as exc:
        status('critical_stopped',error_type=type(exc).__name__,error=str(exc),elapsed_seconds=time.monotonic()-started)
        raise
    finally:
        signal.alarm(0)
        K.write_json(run/'gpu_approval.json',dict(approval,gpu_approved=False,closed_at=R.now()))


def finish():
    """只在生成后运行的CPU验收；不构造或调用Judge。"""
    run=ROOT/config()['run'];status=json.loads((run/'status.json').read_text())
    if status['status']!='completed' or status['calls']!=2:raise RuntimeError('No completed two-call GPU result')
    manifest=json.loads((run/'run_manifest.json').read_text());R.verify(manifest['code_files']+manifest['files'])
    R.verify(json.loads((run/'protected_inputs.json').read_text()))
    data=json.loads((run/'fixed_input.json').read_text());corpus={c['candidate_id']:c for c in data['selected_chunks']}
    calls=list(K.read_rows(run/'model_calls.jsonl'));rows=list(K.read_rows(run/'claim_validation.jsonl'));jobs=list(K.read_rows(run/'prepared_inputs.jsonl'))
    if len(calls)!=len(rows) or len(calls)!=2:raise I.IdentityError('Actual call count differs')
    accepted={};checks=[]
    for call,row,job in zip(calls,rows,jobs):
        if call['role']!=job['job'] or row['job']!=job['job'] or call['messages']!=job['messages']:
            raise I.IdentityError('Actual input mismatch')
        payload=json.loads(job['messages'][1]['content']);spans=payload['source_spans'];provided={s['span_id'] for s in spans}
        if call['raw'] is not None:
            v=I.receive(call['raw']['text'],spans,corpus,call['raw']['finish_reason'])
            if v!=row['validation']:raise I.IdentityError('CPU replay differs')
        v=row['validation'];raw_claims=json.loads(call['raw']['text'])['claims'] if v.get('proposed_count') is not None else []
        for check in v['claim_checks']:
            raw=raw_claims[check['index']]
            ids_valid=set(raw['source_span_ids'])<=provided if check['schema_pass'] else None
            checks.append(dict(job=job['job'],document_id=job['document_id'],raw_candidate=raw,source_ids_valid=ids_valid,
                field_anchors_valid=check['source_pass'] if ids_valid else None,
                medical_semantics='pending_review',human_verified=False,**check))
        for claim in v['accepted_claims']:
            cid=claim['claim_id']
            if cid in accepted and accepted[cid]!=claim:raise I.IdentityError('Conflicting accepted Claim ID')
            accepted[cid]=claim
    K.write_rows(run/'per_claim_checks.jsonl',checks);K.write_rows(run/'accepted_claims.jsonl',list(accepted.values()))
    # 生成完成后才读取历史诊断句；不作为Prompt选句或期望结果。
    diagnostic=[]
    for sid in (9,22,25):
        source=data['span_registry'][str(sid)]
        diagnostic.append(dict(sentence_id=sid,source=source,provided=True,
            accepted_claim_ids=[c['claim_id'] for c in accepted.values() if source['span_id'] in {s['span_id'] for s in c['source_spans']}],
            medical_result_preserved=None))
    v2=json.loads((V2/'acceptance.json').read_text())
    summary=dict(date=R.now(),calls=2,parseable_candidates=sum(r['validation']['proposed_count'] or 0 for r in rows),
        uncountable_documents=sum(r['validation']['proposed_count'] is None for r in rows),
        schema_pass=sum(r['validation']['schema_pass'] for r in rows),source_pass=sum(r['validation']['source_pass'] for r in rows),
        fields_pass=sum(r['validation']['fields_pass'] for r in rows),accepted_claims=len(accepted),
        documents=sorted({s['document_id'] for c in accepted.values() for s in c['source_spans']}),
        multi_span_claims=sum(len(c['source_spans'])>1 for c in accepted.values()),diagnostic=diagnostic,
        input_tokens=sum(c['input_tokens'] for c in calls),output_tokens=sum(c.get('output_tokens',0) for c in calls),
        generation_seconds=sum(c['elapsed_seconds'] for c in calls),gpu=status,
        v2_reference=v2['v2'],v2_cost=v2['cost_v2'],actual_input_sentences=26,original_sentences=26,
        input_and_protocol_changed=True,matched_26_sentence_extractor_control_run=False,
        independent_medical_outcome_count=None,medical_accuracy=None,gold_recall=None,conflict_f1=None,human_verified=False,
        judge_calls=0,conflict_analyzer_calls=0,api_calls=0)
    K.write_json(run/'acceptance.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-approved',action='store_true');parser.add_argument('--check-results',action='store_true')
    args=parser.parse_args()
    if args.execute_approved and args.check_results:parser.error('Choose one stage')
    if args.execute_approved:execute()
    elif args.check_results:finish()
    else:prepare()
