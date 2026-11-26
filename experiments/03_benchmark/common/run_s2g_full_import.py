"""Bounded, sequential Full corpus import. No GPU, no QA, no automatic retry."""
from __future__ import annotations
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import time
from zoneinfo import ZoneInfo

import s2g_partner_service as svc
from medical_conflict_rag.adapters import build_setr_messages


def save_status(run, value):
    path = run / 'status.json'
    temporary = run / 'status.tmp'
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def log(message):
    print(datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'), message, flush=True)


class ProgressSession(svc.Session):
    def request(self, operation, method, path, **kwargs):
        previous_timeout = self.transport.timeout
        self.transport.timeout = (self.batch_config['upload_timeout_seconds'] if kwargs.get('file')
            else self.batch_config['health_timeout_seconds'] if path == '/healthz'
            else self.batch_config['request_timeout_seconds'])
        try:
            result = super().request(operation, method, path, **kwargs)
            if path == '/v1/medical-retrieval/import-chunks':
                log(f'Upload accepted task_id={result.get("task_id")} file={kwargs["file"].name}')
            return result
        finally:
            self.transport.timeout = previous_timeout

    def poll(self, index, task_id):
        result = super().poll(index, task_id)
        done = self.completed()
        completed_rows = sum(r['shard']['rows'] for r in done.values())
        self.job_status.update(state='importing', current_shard=index + 1, task_id=task_id,
            shards_completed=len(done), completed_rows=completed_rows, task_status=result['status'],
            task_inserted=result.get('inserted'), api_calls=self.calls,
            updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
        save_status(self.job_run, self.job_status)
        log(f'Shard {index+1}/{len(self.manifest["shards"])} {result["status"]} '
            f'inserted={result.get("inserted")}/{result.get("total")} '
            f'completed_rows={completed_rows}/{self.manifest["chunk_count"]}')
        return result


def import_and_check(session, config, run):
    """Shared by real runner and explicit CPU fixtures. One task at a time."""
    start = time.monotonic()
    while len(session.completed()) < len(session.manifest['shards']):
        remaining = config['total_timeout_seconds'] - (time.monotonic() - start)
        if remaining <= 0: raise TimeoutError('Full import batch deadline reached')
        index = len(session.completed())
        log(f'BEGIN shard {index+1}/{len(session.manifest["shards"])}')
        session.import_next(wait_seconds=min(config['per_shard_timeout_seconds'], remaining),
                            poll_seconds=config['poll_interval_seconds'])
    session.require_complete(live=session.mode == 'live')
    log('All shards completed; checking the fixed five original queries on the full corpus')
    retriever = svc.S2gRetriever(session, run / 'retrieval_check', query_ids=config['query_ids'],
        topk=config['topk'], max_requests=len(config['query_ids']))
    checks = []
    try:
        for qid in config['query_ids']:
            question = retriever.allowed[qid]
            retriever.begin_question(qid, question)
            hits = retriever.retrieve(question, 1)
            if len(hits) != config['topk'] or any(h.score is None or not math.isfinite(h.score) for h in hits):
                raise svc.IdentityError('Full retrieval count or scores invalid')
            candidates = [h.candidate for h in hits]
            svc.append(run / 'setr_inputs.jsonl', {'question_id': qid,
                'candidate_ids': [c.candidate_id for c in candidates],
                'messages': build_setr_messages(question, candidates), 'model_invoked': False})
            checks.append({'question_id': qid, 'candidates': len(hits), 'id_text_source_order_valid': True})
            log(f'Full retrieval check {len(checks)}/{len(config["query_ids"])} passed')
    finally:
        retriever.close()
    result = {'status': 'full_import_and_retrieval_passed', 'chunk_count': session.manifest['chunk_count'],
        'shards_completed': len(session.completed()), 'queries': checks, 'api_calls': session.calls,
        'elapsed_seconds': time.monotonic() - start, 'gpu_used': False, 'model_calls': 0,
        'cpu_fixture': session.mode != 'live', 'automatic_gpu_qa': False,
        'embedding_model_requested': session.bound['embedding_model_requested'],
        'actual_embedding_revision': session.approval.get('embedding_service_revision')}
    svc.write_json(run / 'completion.json', result)
    return result


def validate(run):
    config = json.loads((run / 'config.json').read_text())
    approval = json.loads((run / 'approved_api.json').read_text())
    if (approval.get('execution_config') != svc.fingerprint(run / 'config.json')
            or config['worker'] != svc.fingerprint(Path(__file__))
            or config['service'] != svc.fingerprint(Path(svc.__file__))
            or config['gpu_used'] is not False or config['automatic_gpu_qa'] is not False
            or config['training'] is not False or config['automatic_retry'] is not False
            or config['query_ids'] != approval['approved_query_ids']):
        raise svc.IdentityError('Full import configuration, code or scope changed')
    bound = approval['binding']
    if os.environ.get('PARTNER_RAG_BASE_URL', '').rstrip('/') != bound['base_url']:
        raise svc.IdentityError('Explicit Base URL environment must match this batch')
    return config, approval


def execute(run):
    config, approval = validate(run)
    status = {'state': 'preflight', 'shards_completed': 0, 'completed_rows': 0,
              'total_shards': config['shards'], 'total_rows': config['chunk_count'],
              'gpu_used': False, 'model_calls': 0}
    session = None
    old_handler = None
    try:
        with svc.collection_lock(approval['binding']):
            b = approval['binding']
            session = ProgressSession(b['bundle'], b['collection'], b['base_url'],
                b['embedding_model_requested'], run / 'session', approval=approval, execute=True)
            session.batch_config, session.job_run, session.job_status = config, run, status
            if session.manifest['chunk_count'] != config['chunk_count'] or len(session.manifest['shards']) != config['shards']:
                raise svc.IdentityError('Corpus counts changed')
            save_status(run, status)
            def timeout(_signal, _frame): raise TimeoutError('Full import batch hard deadline reached')
            old_handler = signal.signal(signal.SIGALRM, timeout)
            signal.alarm(config['total_timeout_seconds'])
            health = session.request('status', 'GET', '/healthz')
            if health.get('ready') is not True: raise RuntimeError('Partner service not ready')
            status['observed_service_profile'] = health.get('execution_profile')
            log('Health ready=true; Full import begins. Actual model/index revision remains unconfirmed.')
            import_and_check(session, config, run)
            status.update(state='completed', shards_completed=config['shards'], completed_rows=config['chunk_count'])
            log('Completed and stopped; no GPU or full QA follows automatically.')
    except Exception as error:
        status.update(state='failed', error_type=type(error).__name__, error=str(error))
        log(f'STOP {type(error).__name__}: {error}')
        raise
    finally:
        if old_handler is not None:
            signal.alarm(0); signal.signal(signal.SIGALRM, old_handler)
        status['api_calls'] = session.calls if session else 0
        save_status(run, status)
        approval.update(approved=False, closed=True, closed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
        (run / 'approved_api.json').write_text(json.dumps(approval, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(svc.ROOT / 'artifacts/runs'): raise ValueError('Use independent artifacts/runs')
    if not args.execute:
        validate(run)
        print('CPU batch/code check passed; no API/GPU calls')
    else:
        execute(run)


if __name__ == '__main__': main()
