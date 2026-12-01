"""GPU0-only full-QA repair of the 30 invalid G5 TempoMed questions.

Reuse the frozen Document-wise worker and the established strict-output backend.
The backend/validation injection is process-local; no shared runner is edited.
Original predictions, traces, scoring and all other question IDs remain read-only.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
G = import_module('experiments.03_benchmark.tempomed.document_wise_g5')
R = import_module('experiments.03_benchmark.common.repair_generation')
SOURCE = ROOT / 'artifacts/runs/03_benchmark/tempomed/full_document_wise_g5_20261127_01'
DEFAULT_RUN = ROOT / 'artifacts/runs/03_benchmark/tempomed/document_wise_g5_repair_20261128_01'
SCHEMA = 'tempomed_g5_invalid30_full_qa_repair_v1'
EXPECTED_INDICES = [9,28,78,115,120,154,165,185,201,251,262,289,330,336,362,
                    376,382,397,410,433,503,526,553,576,597,629,634,650,663,691]
BUDGETS = {
    'setr': dict(input_limit=32768, context_limit=40960, max_new_tokens=8192),
    'extractor': dict(input_limit=65536, context_limit=69632, max_new_tokens=2048),
    'judge': dict(input_limit=65536, context_limit=69632, max_new_tokens=2048),
    'reasoner': dict(input_limit=49152, context_limit=53248, max_new_tokens=2048),
}


def read(path):
    return json.loads(path.read_text())


def stream_rows(path):
    with path.open() as f:
        for line in f:
            if not line.endswith('\n'):
                raise G.IdentityError('Incomplete persisted JSONL: ' + str(path))
            if line.strip():
                yield json.loads(line)


def select_ids(original):
    if len(original) != 721 or len({p['question_id'] for p in original}) != 721:
        raise G.IdentityError('Original unique 721-question cohort required')
    ids = [p['question_id'] for p in original if p['stop_reason'].startswith('invalid_')]
    if (len(ids) != 30 or any(p['answer'] is not None for p in original if p['question_id'] in ids)
            or [int(q.split(':idx:')[1].split(':')[0]) for q in ids] != EXPECTED_INDICES):
        raise G.IdentityError('Only the audited 30 invalid questions may be repaired')
    return ids


def merge(original, repaired, ids):
    if select_ids(original) != ids:
        raise G.IdentityError('Original repair cohort changed')
    replacements = {p['question_id']: p for p in repaired}
    if len(repaired) != 30 or len(replacements) != 30 or set(replacements) != set(ids):
        raise G.IdentityError('Missing, duplicate or foreign replacement prediction')
    return [replacements.get(p['question_id'], p) for p in original]


def verify_files(files):
    for name, expected in files.items():
        if G.QA.fingerprint(ROOT / name) != expected:
            raise G.IdentityError('Protected file changed: ' + name)


def original_failures(ids):
    owners = read(SOURCE / 'final_owners.json')
    paths = {ROOT / owners[q] / 'model_calls.jsonl' for q in ids}
    last = {}
    for path in sorted(paths):
        for line, call in enumerate(stream_rows(path), 1):
            q = call['question_id']
            if q in ids and owners[q] == str(path.parent.relative_to(ROOT)):
                last[q] = dict(question_id=q, role=call['role'], messages=call['messages'],
                               original_input_tokens=call.get('input_tokens'),
                               original_output_tokens=call.get('output_tokens'),
                               source_log=str(path.relative_to(ROOT)), source_line=line)
    if set(last) != set(ids):
        raise G.IdentityError('Missing original failed call')
    original = {p['question_id']: p for p in stream_rows(SOURCE / 'predictions.jsonl')}
    if any(original[q]['stop_reason'] != 'invalid_' + last[q]['role'] + '_output' for q in ids):
        raise G.IdentityError('Original failed role and prediction disagree')
    return [last[q] for q in ids], paths


def prepare(run):
    if run.exists():
        raise FileExistsError('New repair output only; never overwrite or re-prepare')
    old = read(SOURCE / 'manifest.json')
    if read(SOURCE / 'status.json')['state'] != 'completed':
        raise G.IdentityError('Original G5 has not completed')
    verify_files(old['files'])
    original = list(stream_rows(SOURCE / 'predictions.jsonl')); ids = select_ids(original)
    cases, logs = original_failures(ids)
    from transformers import AutoTokenizer
    tokenizers = {k: AutoTokenizer.from_pretrained(old['models'][k], local_files_only=True,
                  trust_remote_code=False) for k in ['qwen', 'setr']}
    checks = []
    for case in cases:
        role = case['role']; key = 'setr' if role == 'setr' else 'qwen'
        guarded = R.guarded_messages(case['messages'], role)
        if guarded[1] != case['messages'][1]:
            raise G.IdentityError('Question or actual evidence was altered')
        prompt = tokenizers[key].apply_chat_template(guarded, tokenize=False, add_generation_prompt=True)
        count = len(tokenizers[key](prompt, add_special_tokens=False, truncation=False)['input_ids'])
        budget = G.GenerationConfig(**BUDGETS[role])
        native = read(Path(old['models'][key]) / 'config.json')['max_position_embeddings']
        if count > budget.input_limit or count + budget.max_new_tokens > budget.context_limit or budget.context_limit > native:
            raise G.IdentityError('New guarded input does not fit native explicit budget')
        checks.append(dict(question_id=case['question_id'], role=role, guarded_input_tokens=count,
                           original_input_tokens=case['original_input_tokens'], budget=asdict(budget),
                           unchanged_user_message=True))
    cfg = deepcopy(old['config'])
    cfg.update(question_count=30, smoke_count=0, run=str(run.relative_to(ROOT)), gpu_preference=[0],
               hard_limit_seconds=21600, per_operation_seconds=600, reuse_smoke_as_full_prefix=False)
    protected = dict(old['files'])
    paths = list(SOURCE.rglob('*.json')) + list(SOURCE.rglob('*.jsonl'))
    paths += [Path(__file__), Path(R.__file__), ROOT/'tests/benchmarks/test_g5_repair.py']
    for path in paths:
        protected[str(path.relative_to(ROOT))] = G.QA.fingerprint(path)
    plan = dict(schema=SCHEMA, created_at=G.stamp(), source_run=str(SOURCE.relative_to(ROOT)),
                config=cfg, budgets=BUDGETS, original_budgets=old['budgets'],
                models=old['models'], setr_files=old['setr_files'], frozen=old['frozen'],
                qwen_identity_certificate=old['qwen_identity_certificate'],
                question_ids=ids, original_question_ids=old['question_ids'], files=protected,
                physical_gpus=[0], extractor_mode='document_wise', judge_lora=None,
                format_profile=R.PROFILE, setr_repetition_penalty=1.05,
                repetition_scope='generated_tokens_only', restart_from_turn=1,
                maximum_retrieval_calls=120, maximum_generation_attempts=2670,
                original_error_stages=dict(Counter(c['role'] for c in cases)),
                git_sha=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                input_checks=checks, api_calls=0, training=False, new_corpus_embeddings=0,
                automatic_retry=False, automatic_next_stage=False,
                estimate='1–2 hours plus idle wait/model integrity/loading; active hard limit 6 hours',
                comparison='Engineering repair mixture; not uniform new-budget 721-question rerun')
    run.mkdir(parents=True)
    G.write(run/'manifest.json', plan)
    G.write_rows(run/'original_failed_calls_cpu_only.jsonl', cases)
    G.write_rows(run/'input_budget_checks.jsonl', checks)
    G.write(run/'gpu_approval.json', dict(approved=False, closed=False, schema=SCHEMA))
    G.write(run/'cpu_preflight.json', dict(passed=True, questions=30, original_questions=721,
            unchanged_other_questions=691, guarded_inputs_fit=30, models_loaded=False, gpu_calls=0,
            source_files_verified=len(protected), max_input_by_role={
                role:max(c['guarded_input_tokens'] for c in checks if c['role']==role) for role in BUDGETS}))
    with tarfile.open(run/'source_snapshot.tar.gz', 'x:gz') as tar:
        for name in protected:
            if name.endswith(('.py','.toml')) and name != 'configs/local.toml':
                tar.add(ROOT/name, arcname=name, recursive=False)
    print('[CPU PASS]', json.dumps(read(run/'cpu_preflight.json'), ensure_ascii=False), flush=True)


def validate(run, approved=True):
    plan = read(run/'manifest.json'); approval = read(run/'gpu_approval.json')
    if (plan['schema'] != SCHEMA or plan['question_ids'] != select_ids(list(stream_rows(SOURCE/'predictions.jsonl')))
            or plan['budgets'] != BUDGETS or plan['physical_gpus'] != [0]
            or plan['maximum_generation_attempts'] != 2670 or plan['maximum_retrieval_calls'] != 120
            or plan['extractor_mode'] != 'document_wise' or plan['judge_lora'] is not None):
        raise G.IdentityError('Repair scope changed')
    if approved and (approval.get('approved') is not True or approval.get('closed') is not False
            or approval.get('manifest') != G.QA.fingerprint(run/'manifest.json')
            or approval.get('physical_gpus') != [0] or approval.get('question_ids') != plan['question_ids']):
        raise PermissionError('No active authorization for this GPU0 repair batch')
    verify_files(plan['files'])
    return plan, approval


def record_approval(run):
    plan, approval = validate(run, approved=False)
    if approval.get('approved') or approval.get('closed') or (run/'gpu_run_01').exists():
        raise PermissionError('Cannot reuse an executed/closed batch authorization')
    G.write(run/'gpu_approval_before_user_confirmation.json', approval)
    G.status(run/'gpu_approval.json', dict(approved=True, closed=False, schema=SCHEMA,
        manifest=G.QA.fingerprint(run/'manifest.json'), physical_gpus=[0], question_ids=plan['question_ids'],
        maximum_retrieval_calls=120, maximum_generation_attempts=2670,
        user_instruction='30道无效题进行一下工程修复 检查并约束一下输出格式然后适当调高输入输出上限 GPU0重跑一下',
        authorization_source='Current explicit user request, 2026-11-28', approved_at=G.stamp()))


def worker(run, job):
    # Scoped to this new child process. Original worker, parser and pipeline files remain unchanged.
    validate(run)
    if read(job)['physical_gpu'] != 0:
        raise PermissionError('This repair is GPU0 only')
    old_validate, old_backend = G.validate, G.TransformersChatBackend
    try:
        G.validate = validate
        G.TransformersChatBackend = R.RepairChatBackend
        G.worker(run, job)
    finally:
        G.validate, G.TransformersChatBackend = old_validate, old_backend


def validate_call(call):
    if call['config'] != BUDGETS[call['role']]:
        raise G.IdentityError('Repair generation budget mismatch')
    # Input overflow is recorded before generation_options is initialized. It is
    # an ordinary invalid outcome, not an excuse to drop a completed question.
    if call.get('raw') is not None:
        options = call.get('generation_options', {})
        if options.get('format_profile') != R.PROFILE:
            raise G.IdentityError('Repair generation profile mismatch')
        expected = 1.05 if call['role'] == 'setr' else 1.0
        if options.get('repetition_penalty') != expected:
            raise G.IdentityError('Repair repetition setting changed')


def finish(run, plan, folder):
    validate(run)
    repaired = list(stream_rows(folder/'predictions.jsonl'))
    original = list(stream_rows(SOURCE/'predictions.jsonl'))
    merged = merge(original, repaired, plan['question_ids'])
    traces = list(stream_rows(folder/'traces.jsonl'))
    turns = Counter(); doccalls = Counter()
    for trace in traces:
        G.B.transition_check(trace)
        qid = trace['question_id']; turns[qid] += 1
        if qid not in plan['question_ids'] or trace['turn'] != turns[qid] or trace.get('extractor_raw') is not None:
            raise G.IdentityError('B-mode trace identity/continuity failed')
        doccalls['T'+str(trace['turn'])] += len(trace.get('extractor_document_wise_calls', []))
    if any(turns[p['question_id']] != p['turns'] for p in repaired):
        raise G.IdentityError('Prediction and trace rounds differ')
    for call in stream_rows(folder/'model_calls.jsonl'):
        validate_call(call)
    # Gold is read only here, after the worker has exited and predictions are persisted.
    score30 = G.score(run, plan, repaired); score721 = G.score(run, plan, merged)
    G.write_rows(run/'repaired_predictions_30.jsonl', repaired)
    G.write_rows(run/'merged_predictions_721.jsonl', merged)
    G.write(run/'evaluation_30.json', score30); G.write(run/'evaluation_721.json', score721)
    G.write(run/'merge_acceptance.json', dict(passed=True, original_count=721, repaired_count=30,
        unchanged_other_questions=691, joint_fallback_rounds=0, document_calls=dict(doccalls),
        original_files_verified=True, remaining_invalid_ids=[p['question_id'] for p in repaired if p['answer'] is None],
        note='Only originally invalid questions replaced; mixed engineering settings, not a new uniform full run'))
    print('[score30]', json.dumps({k:v for k,v in score30.items() if k!='details'}, ensure_ascii=False), flush=True)
    print('[score721]', json.dumps({k:v for k,v in score721.items() if k!='details'}, ensure_ascii=False), flush=True)


def execute(run):
    plan, approval = validate(run)
    lock = (run/'run.lock').open('a+'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    out = run/'gpu_run_01'; out.mkdir(exist_ok=False)
    state = dict(state='running', stage='waiting_gpu0', total=30, completed=0,
                 parent_pid=os.getpid(), physical_gpus=[0], started_at=G.stamp())
    child = None; gpu_lock = None; deadline = None
    def interrupted(*_):
        raise InterruptedError('Repair interrupted; no automatic retry')
    old = {s:signal.signal(s,interrupted) for s in [signal.SIGTERM,signal.SIGINT]}
    def progress():
        st = out/'status.json'
        if st.exists():
            w = read(st); state.update(completed=w['completed'], worker=w, stage=w['stage'])
        G.status(run/'status.json', state)
    try:
        progress()
        gpu, gpu_lock, checks = G.reserve([0])
        if gpu != 0:
            raise G.IdentityError('Unexpected GPU allocation')
        G.write(out/'idle_checks.json', checks)
        deadline = time.monotonic() + plan['config']['hard_limit_seconds']
        G.write(out/'job.json', dict(question_ids=plan['question_ids'], physical_gpu=0,
                device=checks['second'][0], parent_pid=os.getpid(), deadline_monotonic=deadline))
        env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4',
            MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
        with (out/'worker.log').open('x') as log:
            child = subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),
                '--run',str(run),'--worker',str(out/'job.json')], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            state['worker_pid'] = child.pid
            print('[launch]',G.stamp(),'GPU0 full QA 30; worker_pid',child.pid,flush=True)
            G.D.wait_children([child], deadline=deadline, progress=progress)
        finish(run,plan,out)
        state.update(state='completed',stage='finished',completed=30,finished_at=G.stamp())
        G.status(run/'status.json',state)
    except BaseException as error:
        if child is not None:
            G.D.stop_children([child])
        state.update(state='failed',stage='stopped_no_retry',error_type=type(error).__name__,error=str(error))
        G.status(run/'status.json',state)
        raise
    finally:
        G.status(run/'gpu_approval.json',dict(approval,approved=False,closed=True,closed_at=G.stamp(),final_state=state['state']))
        if gpu_lock is not None:gpu_lock.close()
        lock.close()
        for s,h in old.items():signal.signal(s,h)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=DEFAULT_RUN)
    a=p.add_mutually_exclusive_group();a.add_argument('--prepare',action='store_true')
    a.add_argument('--record-approval',action='store_true');a.add_argument('--execute',action='store_true')
    a.add_argument('--worker',type=Path)
    args=p.parse_args();run=args.run.resolve()
    if args.prepare:prepare(run)
    elif args.record_approval:record_approval(run)
    elif args.worker:worker(run,args.worker.resolve())
    elif args.execute:execute(run)
    else:validate(run,approved=False);print('CPU identities/scope PASS; no GPU started')


if __name__=='__main__':main()
