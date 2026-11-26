"""MedEvidence-B: CPU prepare, strict single-GPU launch, first-three QA gate.

Reuses the completed HealthContradict-B runner, Extractor and prompts verbatim.
No partner API, training, downloads, data preparation or question retries.
"""
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'experiments/03_benchmark/common')]
import run_classification as QA
from medical_conflict_rag.contracts import IdentityError
from medical_conflict_rag.retrieval import DenseIndex, EncoderSpec
from scripts.watch_gpu import read_snapshot, is_idle
C = import_module('experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.common')

NAME = 'full_document_wise_parallel_20261126_01'
RUN = ROOT/'artifacts/runs/03_benchmark/medevidence'/NAME
CFG = ROOT/'experiments/03_benchmark/medevidence'/(NAME+'.toml')
CONFIGS = [CFG, CFG.with_name(CFG.stem+'.gpu1.toml')]
MAX_RETRIEVALS, MAX_GENERATIONS = 1136, 25276
HARD_SECONDS, OP_SECONDS = 86400, 600


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def transition_check(trace):
    """Mechanical source/ID partition checks; never a medical quality score."""
    calls = trace.get('extractor_document_wise_calls', [])
    if trace.get('extractor_raw') is not None:
        raise IdentityError('Joint Extractor response found in B-only run')
    if not calls:
        if trace.get('extractor_mode') not in (None, 'document_wise'):
            raise IdentityError('Non-B extractor mode')
        # A failed/empty SetR turn is not a Joint fallback or a B invocation.
        if trace.get('sentence_map') and trace.get('extracted_evidence') is not None:
            raise IdentityError('Nonempty sentences bypassed document-wise extraction')
        return dict(calls=0, validated=0, documents=0)
    if trace.get('extractor_mode') != 'document_wise':
        raise IdentityError('B calls missing explicit mode')
    sentences = {s['local_id']: s for s in trace['sentence_map']}
    documents, seen, candidate_docs = set(), set(), {}
    # Every candidate in retrieval has an explicit SourceRef.
    for hit in trace.get('retrieval_hits', []):
        candidate = hit['candidate']
        candidate_docs[candidate['candidate_id']] = candidate['source']['document_id']
    for row in calls:
        doc = row['document_id']
        if doc in documents:
            raise IdentityError('Document invoked twice within one turn')
        documents.add(doc)
        ids = row['allowed_global_ids']
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise IdentityError('Duplicate/cross-document sentence IDs')
        for sid in ids:
            if sid not in sentences:
                raise IdentityError('Unknown extractor sentence ID')
            cid = sentences[sid]['candidate_id']
            if cid not in row['candidate_ids'] or candidate_docs.get(cid) != doc:
                raise IdentityError('Document/source ID mismatch')
        if not set(row.get('selected_global_ids') or []) <= set(ids):
            raise IdentityError('Selected sentence outside current document')
        seen.update(ids)
    if trace.get('extracted_evidence') is not None:
        if seen != set(sentences) or any(r['status'] != 'validated' for r in calls):
            raise IdentityError('Successful turn lost document sentences')
    return dict(calls=len(calls), validated=sum(r['status']=='validated' for r in calls),
                documents=len(documents))


def prepare():
    if RUN.exists():
        raise FileExistsError('Run already exists; do not overwrite or restart')
    health = ROOT/'artifacts/runs/03_benchmark/healthcontradict/full_document_wise_parallel_20261126_02'
    ref = json.loads((health/'manifest.json').read_text())
    preserved = {}
    for rel in ['src/medical_conflict_rag/pipeline.py',
                'src/medical_conflict_rag/extractor_docwise.py',
                'experiments/03_benchmark/tempomed/run_gap_selection.py']:
        before = ref['source_files'].get(rel)
        if before is None:
            raise IdentityError('Health B source snapshot missing '+rel)
        if QA.fingerprint(ROOT/rel) != before:
            raise IdentityError('Health B extraction implementation changed: '+rel)
        preserved[rel] = before
    cfg, ev, frozen = QA.load_config(str(CFG.relative_to(ROOT)))
    corpus, questions = QA.task.runtime_inputs(QA.local(ev['runtime_data']))
    if (len(questions), len(corpus), len({x.candidate.source.document_id for x in corpus.values()})) != (284,2709,329):
        raise IdentityError('MedEvidence fixed inputs/counts changed')
    budgets = QA.role_budgets(cfg, frozen)
    reference = QA.check_reference(cfg, questions, budgets)
    index = QA.local(cfg['index_output'])
    spec = EncoderSpec(**json.loads((index/'manifest.json').read_text())['encoding'])
    DenseIndex.load(index, tuple(corpus.values()), spec)  # Existing vectors only, CPU.
    for path in CONFIGS:
        actual, _, profile = QA.load_config(str(path.relative_to(ROOT)))
        if QA.role_budgets(actual, profile) != budgets:
            raise IdentityError('Per-card budget drift')
        QA.baseline.shared.require_gpu_approval(actual['runtime'], str(RUN.relative_to(ROOT)), str(path.relative_to(ROOT)))
    QA.cpu_check(str(CFG.relative_to(ROOT)))
    QA.cpu_check_sentences(str(CFG.relative_to(ROOT)))
    local = QA.tomllib.loads((ROOT/'configs/local.toml').read_text())
    assets = QA.tomllib.loads((ROOT/'configs/assets.toml').read_text())['models']
    # Same read-only model file validation as the Health B runner; no GPU load.
    QA.baseline.verify_assets(local, assets)
    data = QA.local(ev['runtime_data'])
    paths = [Path(__file__), *CONFIGS,
        ROOT/'experiments/03_benchmark/common/run_classification.py',
        ROOT/'experiments/03_benchmark/common/classification_qa.py',
        ROOT/'experiments/03_benchmark/medevidence/evaluation.toml',
        ROOT/'configs/local.toml', ROOT/'configs/assets.toml',
        data/'manifest.json', data/'inputs/questions.jsonl', data/'inputs/corpus.jsonl',
        index/'manifest.json', index/'vectors.npy',
        *QA.baseline.source_paths(QA.local(cfg['pipeline_config'])),
        ROOT/'scripts/watch_gpu.py', Path(C.__file__)]
    paths = list(dict.fromkeys(paths))
    plan = dict(schema='medevidence_document_wise_full_v1', created_at=stamp(),
        run=str(RUN.relative_to(ROOT)), configs=[str(p.relative_to(ROOT)) for p in CONFIGS],
        question_ids=[q.question_id for q in questions], corpus_chunks=2709, documents=329,
        mode='document_wise', backend='bge', devices=[0,1], single_gpu=True,
        effective_generation={r:asdict(b) for r,b in budgets.items()}, reference=reference,
        source_files={str(p.relative_to(ROOT)):QA.fingerprint(p) for p in paths},
        preserved_health_b_implementation=preserved,
        git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        dirty_worktree=True, first_chain_gate_questions=3,
        maximum_retrieval_calls=MAX_RETRIEVALS, maximum_generation_calls=MAX_GENERATIONS,
        hard_limit_seconds=HARD_SECONDS, per_operation_seconds=OP_SECONDS,
        expected_hours='6-10; observed Health B 81 questions took 2h18m',
        labels_not_read_for_inference=True, api_calls=0, training=False, automatic_retry=False,
        comparison='Descriptive versus historical 142/284 only; BGE and 48K/32K budgets differ from partner G2.')
    RUN.mkdir(parents=True, exist_ok=False)
    write(RUN/'execution_plan.json', plan)
    write(RUN/'gpu_approval.json', dict(approved=True, closed=False, approved_at=stamp(),
        execution_plan=QA.fingerprint(RUN/'execution_plan.json'),
        user_instruction='当前用户已授权本次MedEvidence-B全量实验。单卡跑，卡空直接跑。',
        scope='284 fixed questions; first-three full-chain gate then remaining without retry; no next experiment'))
    write(RUN/'cpu_preflight.json', dict(passed=True, mode='document_wise', count=284,
        reused_corpus=True, reused_index=True, reference_budgets_identical=True,
        model_files_verified=True, models_loaded=False, gpu_calls=0, api_calls=0,
        source_files=plan['source_files']))
    print('[CPU] PASS: 284 queries / 329 documents / 2709 chunks; Health B implementation and budgets.',flush=True)


def validate():
    plan=json.loads((RUN/'execution_plan.json').read_text())
    approval=json.loads((RUN/'gpu_approval.json').read_text())
    if not approval.get('approved') or approval.get('closed') or approval['execution_plan'] != QA.fingerprint(RUN/'execution_plan.json'):
        raise PermissionError('No active run-specific approval')
    for rel, expected in plan['source_files'].items():
        if QA.fingerprint(ROOT/rel) != expected:
            raise IdentityError('Frozen code/data changed: '+rel)
    if (RUN/'status.json').exists():
        raise FileExistsError('Already started: never auto-retry completed or partial questions')
    return plan, approval


def postflight(plan):
    predictions=QA.read_rows(RUN/'predictions.jsonl')
    if [r['question_id'] for r in predictions] != plan['question_ids']:
        raise IdentityError('Expected exact unique 284-question final prefix')
    calls, statuses = Counter(), Counter()
    for trace in QA.read_rows(RUN/'traces.jsonl'):
        transition_check(trace)
        for call in trace.get('extractor_document_wise_calls',[]):
            calls['T'+str(trace['turn'])] += 1
            statuses[call['status']] += 1
    cfg,ev,_=QA.load_config(str(CONFIGS[0].relative_to(ROOT)))
    data=QA.local(ev['runtime_data'])
    dm=json.loads((data/'manifest.json').read_text())
    labels_path=data/'evaluation/labels.jsonl'
    if QA.fingerprint(labels_path) != dm['outputs']['evaluation/labels.jsonl']:
        raise IdentityError('Offline label identity changed')
    score=QA.task.score_answers('medevidence',QA.read_rows(labels_path),predictions)
    model_calls=QA.read_rows(RUN/'model_calls.jsonl')
    if sum(r['role']=='extractor' for r in model_calls) != sum(calls.values()):
        raise IdentityError('Document calls do not reconcile with model calls')
    write(RUN/'evaluation.json',dict(score=score,document_wise_calls_by_turn={f'T{i}':calls[f'T{i}'] for i in range(1,5)},
        document_call_statuses=dict(statuses), joint_fallback_turns=0,
        invalid_stop_reasons=dict(Counter(r['stop_reason'] for r in predictions if not r['classification_valid'])),
        historical_reference=dict(correct=142,total=284,description_only=True),
        protocol_caveat=plan['comparison'], checked_at=stamp()))


def execute():
    plan,approval=validate()
    started=time.monotonic(); deadline=None; lock=None; used=Counter(); checks=[]
    def alarm(*_):
        raise TimeoutError('MedEvidence B operation or full-run deadline; no retry')
    def stop(*_):
        raise InterruptedError('MedEvidence B interrupted; no retry')
    previous={s:signal.signal(s,h) for s,h in [(signal.SIGALRM,alarm),(signal.SIGTERM,stop),(signal.SIGINT,stop)]}
    def arm(operation=False):
        remaining=int(deadline-time.monotonic())
        if remaining<=0: raise TimeoutError('Full-run deadline')
        signal.alarm(min(OP_SECONDS,remaining) if operation else remaining)
    try:
        # Wait before resource acquisition; no failed model/API job is retried.
        wait_deadline=time.monotonic()+12*3600
        while True:
            devices=read_snapshot((0,1))
            print('[idle]',stamp(),json.dumps(devices),flush=True)
            if any(is_idle(d,max_memory_mib=0) for d in devices.values()):
                physical,lock,probes=C.reserve_idle()
                break
            if time.monotonic()>=wait_deadline: raise TimeoutError('12h idle wait limit')
            time.sleep(30)
        os.environ['CUDA_VISIBLE_DEVICES']=str(physical)
        # Recheck inputs after any idle wait, before loading GPU models.
        validate()
        device=read_snapshot((physical,))[physical]
        if device['uuid']!=probes['second'][physical]['uuid'] or not is_idle(device,max_memory_mib=0):
            raise RuntimeError('Chosen GPU occupied or identity changed before loading')
        write(RUN/'launch_receipt.json',dict(pid=os.getpid(),physical_gpu=physical,started_at=stamp(),
            command=f'artifacts/envs/inference/bin/python -B -u {Path(__file__).relative_to(ROOT)} --execute',
            idle_checks=probes,preload_gpu_check=device))
        config=CONFIGS[physical]
        deadline=time.monotonic()+HARD_SECONDS;arm()
        base_backend=QA.TransformersChatBackend
        class Backend(base_backend):
            def generate(self,messages,*,role,config):
                if used['generations']>=MAX_GENERATIONS:raise RuntimeError('Generation attempt budget exceeded')
                used['generations']+=1;arm(True)
                try:return super().generate(messages,role=role,config=config)
                finally:arm()
        QA.TransformersChatBackend=Backend
        base_retriever=QA.DenseRetriever
        class Retriever(base_retriever):
            def retrieve(self,query,turn):
                if used['retrievals']>=MAX_RETRIEVALS:raise RuntimeError('Retrieval budget exceeded')
                used['retrievals']+=1;arm(True)
                try:return super().retrieve(query,turn)
                finally:arm()
        QA.DenseRetriever=Retriever
        original_assemble=QA.baseline.assemble_pipeline
        def assemble(*args,**kwargs):
            ports,pipeline=original_assemble(*args,**kwargs)
            def guarded(*pargs,**pkwargs):
                state=pipeline(*pargs,**pkwargs)
                info=[transition_check(t) for t in state.traces]
                if len(checks)<3:
                    checks.append(dict(question_id=state.question_id,
                        complete_qa=state.final_answer is not None,
                        multi_document_turn=any(r['documents']>=2 and r['validated']==r['calls'] for r in info),
                        document_wise_calls=sum(r['calls'] for r in info),
                        stop_reason=state.stop_reason))
                    if len(checks)==3:
                        passed=any(r['complete_qa'] and r['multi_document_turn'] for r in checks)
                        write(RUN/'b_mode_chain_preflight.json',dict(passed=passed,questions=checks,
                            no_joint_fallback=True,reuse_predictions_in_full=True,checked_at=stamp()))
                        if not passed:raise RuntimeError('First-three B-mode full-chain gate failed; stop before question4')
                        print('[B-mode preflight] PASS; same three predictions retained, continuing question4/284.',flush=True)
                return state
            return ports,guarded
        QA.baseline.assemble_pipeline=assemble
        QA.run(str(config.relative_to(ROOT)),str(RUN.relative_to(ROOT)),extractor_mode='document_wise')
        signal.alarm(0)
        postflight(plan)
        approval['outcome']='completed'
    except BaseException as exc:
        approval['outcome']='failed'
        if not (RUN/'execution_failure.json').exists():
            write(RUN/'execution_failure.json',dict(type=type(exc).__name__,message=str(exc),at=stamp(),attempts=dict(used)))
        raise
    finally:
        signal.alarm(0)
        for s,h in previous.items():signal.signal(s,h)
        approval.update(approved=False,closed=True,closed_at=stamp(),attempts=dict(used),elapsed_seconds=time.monotonic()-started)
        (RUN/'gpu_approval.json').write_text(json.dumps(approval,ensure_ascii=False,indent=2)+'\n')
        if lock is not None:lock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare()
    elif args.execute:execute()
    else:parser.error('Use --prepare (CPU) or --execute (approved single GPU)')
