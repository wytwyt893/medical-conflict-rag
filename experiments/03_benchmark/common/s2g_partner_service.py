"""Opt-in sharded partner import/status/retrieval. Default CLI is CPU preparation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from collections.abc import Mapping
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import quote, urlsplit

from prepare_s2g_partner import (ROOT, SCHEMA, DiskCatalog, check_bundle, fingerprint,
    legacy_client, read_jsonl, retrieval_payload, write_json)

sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.contracts import IdentityError


@contextmanager
def collection_lock(bound):
    """Project-local advisory lock; no global network or server settings are changed."""
    key = hashlib.sha256((bound['base_url'] + '\n' + bound['collection']).encode()).hexdigest()
    directory = ROOT / 'artifacts/cache/s2g_partner_locks'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / (key + '.lock')).open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def append(path, value):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()


def binding(bundle, collection, base_url, embedding_model):
    bundle = Path(bundle).resolve()
    manifest = json.loads((bundle / 'manifest.json').read_text())
    dataset, scope = manifest['dataset'], manifest['scope']
    if (manifest['schema'] != SCHEMA or scope not in {'smoke', 'full'} or
            not re.fullmatch(r'smk_s2g_' + re.escape(dataset) + '_' + scope + r'_[A-Za-z0-9_-]+_test', collection)
            or len(collection) > 128):
        raise ValueError('Use an independent smk_s2g_DATASET_SCOPE_NAME_test collection')
    parsed = urlsplit(base_url)
    if (parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment or not embedding_model.strip()):
        raise ValueError('Explicit credential-free Base URL and embedding model required')
    return {'bundle': str(bundle), 'manifest': fingerprint(bundle / 'manifest.json'),
            'dataset': dataset, 'scope': scope, 'collection': collection,
            'base_url': base_url.rstrip('/'), 'embedding_model_requested': embedding_model}


def approval_template(bound, manifest):
    return {'schema': 's2g_partner_operation_approval_v1', 'binding': bound,
        'approved': False, 'approved_by': '', 'decision_reference': '', 'operations': [],
        'max_api_requests': 0, 'approved_query_ids': [], 'data_transfer_approved': False,
        'capacity_confirmed': False, 'english_index_settings_confirmed': False,
        'embedding_revision_and_truncation_confirmed': False, 'request_limits_confirmed': False,
        'retention_deletion_confirmed': False, 'title_only_policy_confirmed': manifest['empty_body_count'] == 0,
        'embedding_service_revision': None}


def authorize(approval, bound, manifest, operation):
    if (operation not in {'import', 'status', 'retrieve'} or
            approval.get('schema') != 's2g_partner_operation_approval_v1' or approval.get('approved') is not True
            or approval.get('binding') != bound or operation not in approval.get('operations', [])
            or any(not isinstance(approval.get(k), str) or not approval[k].strip()
                   for k in ['approved_by', 'decision_reference'])
            or type(approval.get('max_api_requests')) is not int or approval['max_api_requests'] < 1):
        raise ValueError('This exact package/collection/operation has not been approved')
    if operation == 'import' and approval.get('data_transfer_approved') is not True:
        raise ValueError('New corpus transfer is not approved')
    if bound['scope'] == 'full':
        required = ['capacity_confirmed', 'english_index_settings_confirmed',
                    'embedding_revision_and_truncation_confirmed', 'request_limits_confirmed',
                    'retention_deletion_confirmed', 'title_only_policy_confirmed']
        policy = approval.get('external_confirmation_policy', 'verified')
        if policy == 'user_deferred_for_this_batch':
            # An explicit user decision may defer external questions; it is not evidence
            # that capacity, versions or retention have actually been confirmed.
            missing = [key for key in required if approval.get(key) is not True]
            if not isinstance(approval.get('embedding_service_revision'), str) or not approval['embedding_service_revision'].strip():
                missing.append('embedding_service_revision')
            if (approval.get('approved_by') != 'user'
                    or approval.get('user_deferred_external_confirmation') is not True
                    or not isinstance(approval.get('deferral_user_instruction'), str)
                    or not approval['deferral_user_instruction'].strip()
                    or approval.get('deferred_external_checks') != sorted(missing)):
                raise ValueError('External questions may only be deferred by an explicit bound user decision')
            return
        if policy != 'verified':
            raise ValueError('Unknown Full confirmation policy')
        if any(approval.get(k) is not True for k in required):
            raise ValueError('Full corpus external confirmations are incomplete')
        if not isinstance(approval.get('embedding_service_revision'), str) or not approval['embedding_service_revision'].strip():
            raise ValueError('Record the confirmed embedding/index service version')


class Session:
    """One bounded ledger. A lost import response blocks reposting, never retries."""
    def __init__(self, bundle, collection, base_url, embedding_model, directory, *,
                 approval=None, execute=False, fixture_transport=None, timeout=120):
        self.bundle, self.directory = Path(bundle).resolve(), Path(directory).resolve()
        self.manifest = json.loads((self.bundle / 'manifest.json').read_text())
        self.bound = binding(bundle, collection, base_url, embedding_model)
        self.approval = approval or {}
        self.mode = 'cpu_fixture' if fixture_transport is not None else 'live'
        if fixture_transport is not None and getattr(fixture_transport, 'cpu_fixture', False) is not True:
            raise ValueError('Injected transport must be explicitly marked as a CPU fixture')
        if self.mode == 'live':
            if not execute:
                raise ValueError('No network session without explicit --execute')
            # Every request is checked again for its actual operation below.
            operations = self.approval.get('operations', [])
            if not operations:
                raise ValueError('No approved API operations')
            for operation in operations:
                authorize(self.approval, self.bound, self.manifest, operation)
            # Recheck shards, queries and ID catalog before even constructing a live transport.
            check_bundle(self.bundle, deep=False)
        elif execute:
            raise ValueError('A CPU fixture cannot be presented as a live session')
        self.directory.mkdir(parents=True, exist_ok=True)
        receipt = self.directory / 'session.json'
        identity = {'mode': self.mode, 'binding': self.bound}
        if receipt.exists():
            if json.loads(receipt.read_text()) != identity:
                raise IdentityError('Existing ledger belongs to another corpus, collection or execution mode')
        else:
            write_json(receipt, identity)
        self.events = self.directory / 'events.jsonl'
        self.transport = fixture_transport or legacy_client().Transport(
            base_url, self.directory / 'raw_responses.jsonl', timeout=timeout)
        self.calls = sum(row.get('event') == 'request_started' for row in self.records())

    def records(self):
        return list(read_jsonl(self.events)) if self.events.exists() else []

    def request(self, operation, method, path, **kwargs):
        if self.mode == 'live':
            authorize(self.approval, self.bound, self.manifest, operation)
        limit = self.approval.get('max_api_requests', 100)
        if self.calls >= limit:
            raise RuntimeError('API request budget exhausted; do not auto-extend')
        self.calls += 1
        # Log the attempt before sending: a failed request still consumes budget.
        append(self.events, {'event': 'request_started', 'number': self.calls,
                             'operation': operation, 'method': method, 'path': path,
                             'unix_time': time.time(),
                             'shard': kwargs['file'].name if kwargs.get('file') else None})
        try:
            result = self.transport.request(method, path, **kwargs)
        except Exception as error:
            append(self.events, {'event': 'request_failed', 'number': self.calls,
                                 'error_type': type(error).__name__, 'unix_time': time.time()})
            raise
        append(self.events, {'event': 'request_finished', 'number': self.calls,
                             'response': result, 'unix_time': time.time()})
        return result

    def completed(self):
        result = {}
        records = self.records()
        for row in records:
            if row.get('event') == 'shard_succeeded':
                index = row['shard_index']
                if type(index) is not int or not 0 <= index < len(self.manifest['shards']) or index in result:
                    raise IdentityError('Duplicated shard completion receipt')
                if row['shard'] != self.manifest['shards'][index]:
                    raise IdentityError('Shard completion belongs to another file')
                state = row['response']
                self.validate_success(index, row['task_id'], state)
                if (not any(r.get('event') == 'shard_submitted' and r['shard_index'] == index
                            and r['task_id'] == row['task_id'] for r in records)
                        or not any(r.get('event') == 'request_finished' and r['response'] == state
                            and any(s.get('event') == 'request_started' and s['number'] == r['number']
                                and s['method'] == 'GET' and s['path'] ==
                                '/v1/medical-retrieval/import-chunks/' + quote(row['task_id'], safe='')
                                for s in records) for r in records)):
                    raise IdentityError('Completion lacks matching submitted task and status response')
                result[index] = row
        if set(result) != set(range(len(result))):
            raise IdentityError('Shard receipts are not a contiguous prefix')
        return result

    def validate_success(self, index, task_id, state):
        shard = self.manifest['shards'][index]
        if (state.get('task_id') != task_id or state.get('collection') != self.bound['collection']
                or state.get('status') != 'succeeded'
                or any(type(state.get(k)) is not int for k in ['total', 'inserted', 'skipped'])
                or state['total'] != shard['rows'] or state['inserted'] != shard['rows'] or state['skipped'] != 0):
            raise IdentityError('Fresh collection identity/counts mismatch or unexpected PK skips')

    def poll(self, index, task_id):
        if type(index) is not int or index != len(self.completed()):
            raise IdentityError('Only poll the next unfinished shard; do not duplicate completed tasks')
        if not any(r.get('event') == 'shard_submitted' and r['shard_index'] == index
                   and r['task_id'] == task_id for r in self.records()):
            raise IdentityError('Only query a task recorded for this exact shard')
        state = self.request('status', 'GET', '/v1/medical-retrieval/import-chunks/' + quote(task_id, safe=''))
        shard = self.manifest['shards'][index]
        if state.get('task_id') != task_id or state.get('collection') != self.bound['collection']:
            raise IdentityError('Task or collection identity changed')
        if state.get('status') == 'succeeded':
            self.validate_success(index, task_id, state)
            if index not in self.completed():
                append(self.events, {'event': 'shard_succeeded', 'shard_index': index,
                    'task_id': task_id, 'shard': shard, 'response': state})
        elif state.get('status') not in {'pending', 'running'}:
            raise RuntimeError('Import failed/unknown; stop, do not repost')
        return state

    def import_next(self, *, wait_seconds=3600, poll_seconds=30):
        if wait_seconds <= 0 or poll_seconds <= 0:
            raise ValueError('Explicit positive polling budget required')
        if self.mode == 'live':
            for operation in ['import', 'status']:
                authorize(self.approval, self.bound, self.manifest, operation)
        done = self.completed()
        index = len(done)
        if index == len(self.manifest['shards']):
            return {'status': 'all_shards_completed', 'count': self.manifest['chunk_count']}
        records = self.records()
        pending = [r for r in records if r.get('event') == 'shard_submitted' and r['shard_index'] == index]
        if len(pending) > 1:
            raise IdentityError('Multiple task IDs for one shard; stop for review')
        if pending:
            task_id = pending[0]['task_id']  # Resume only GET of this task.
        else:
            # An upload without an acknowledged task_id must not be silently reposted.
            posted = sum(r.get('event') == 'request_started' and r.get('method') == 'POST'
                         and r.get('path') == '/v1/medical-retrieval/import-chunks' for r in records)
            if posted != index:
                raise RuntimeError('Upload outcome is unknown; reconcile with partner before any repost')
            shard = self.manifest['shards'][index]
            file = (self.bundle / shard['path']).resolve()
            if not file.is_relative_to(self.bundle / 'chunks') or fingerprint(file) != {
                    k: shard[k] for k in ['bytes', 'sha256']}:
                raise IdentityError('Upload shard changed')
            if index == 0:
                # Explicit 404 is required. A successful search means the collection exists.
                self.request('import', 'POST', '/retrieve', payload=retrieval_payload(
                    '__new_independent_collection_probe__', self.bound['collection'], 1), expected_status=404)
            result = self.request('import', 'POST', '/v1/medical-retrieval/import-chunks', file=file,
                fields={'collection': self.bound['collection'],
                        'embedding_model': self.bound['embedding_model_requested']})
            task_id = result.get('task_id')
            if not isinstance(task_id, str) or not task_id:
                raise IdentityError('Upload returned no task_id; do not retry')
            append(self.events, {'event': 'shard_submitted', 'shard_index': index, 'task_id': task_id})
        deadline = time.monotonic() + wait_seconds
        while True:
            state = self.poll(index, task_id)
            if state['status'] == 'succeeded':
                return state
            if time.monotonic() >= deadline:
                raise TimeoutError('Polling deadline reached; later query this task, do not reupload')
            time.sleep(min(poll_seconds, max(0, deadline - time.monotonic())))

    def require_complete(self, *, live=False):
        if live and self.mode != 'live':
            raise ValueError('CPU fixture receipts cannot authorize live QA')
        if len(self.completed()) != len(self.manifest['shards']):
            raise ValueError('Import is not complete; do not query a partial collection')


class CandidateCatalog(Mapping):
    def __init__(self, catalog): self.catalog = catalog
    def __getitem__(self, key): return self.catalog.candidate(key)
    def __iter__(self): return iter(self.catalog)
    def __len__(self): return len(self.catalog)
    def __contains__(self, key): return key in self.catalog


def online_module():
    path = ROOT / 'experiments/03_benchmark/tempomed/partner_rag'
    sys.path.insert(0, str(path))
    import online_retriever
    return online_retriever


class S2gRetriever(online_module().PartnerRetriever):
    """Reuse the tested query/Gap checks and ID/text normalization on a disk catalog."""
    def __init__(self, session, output, *, query_ids, topk=6, max_requests=20):
        session.require_complete(live=session.mode == 'live')
        if type(topk) is not int or not 1 <= topk <= 20 or type(max_requests) is not int or max_requests < 1:
            raise ValueError('Explicit TopK and retrieval call budget required')
        allowed = {q['query_id']: q['Question'] for q in read_jsonl(session.bundle / 'queries.jsonl')}
        if (not query_ids or len(set(query_ids)) != len(query_ids) or not set(query_ids) <= allowed.keys()
                or (session.mode == 'live' and not set(query_ids) <= set(session.approval.get('approved_query_ids', [])))):
            raise ValueError('Query scope is not approved or does not belong to this package')
        self.allowed = {key: allowed[key] for key in query_ids}
        self.session, self.manifest = session, session.manifest
        self.chunks = DiskCatalog(session.bundle)
        self.catalog = CandidateCatalog(self.chunks)
        self.collection, self.topk, self.max_requests = session.bound['collection'], topk, max_requests
        self.output, self.calls = Path(output), 0
        self.question_context, self.last_turn = None, 0
        self.output.mkdir(parents=True, exist_ok=False)
        self.transport = self

    def begin_question(self, question_id, question):
        if self.allowed.get(question_id) != question:
            raise IdentityError('Original runtime question does not match the fixed source')
        super().begin_question(question_id, question)

    def request(self, method, path, **kwargs):
        if self.question_context is None:
            raise IdentityError('begin_question is required before retrieval')
        return self.session.request('retrieve', method, path, **kwargs)

    def close(self): self.chunks.close()


def prepare(bundle, collection, base_url, embedding_model, output):
    bound = binding(bundle, collection, base_url, embedding_model)
    manifest = json.loads((Path(bundle) / 'manifest.json').read_text())
    checked = check_bundle(bundle, deep=False)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'plan.json', {'binding': bound, 'local_check': checked,
        'upload_sequence': manifest['shards'], 'concurrent_import_tasks': 1,
        'actual_api_calls': 0, 'gpu_used': False, 'model_calls': 0,
        'implementation': fingerprint(Path(__file__))})
    write_json(output / 'approval_template.json', approval_template(bound, manifest))
    return bound


def execute_command(args, session):
    if args.command == 'status':
        if (args.shard_index is None or not 0 <= args.shard_index < len(session.manifest['shards'])
                or not args.task_id):
            raise ValueError('Status needs the recorded shard index and task ID')
        print(json.dumps(session.poll(args.shard_index, args.task_id)))
    elif args.command in {'import-next', 'import-all'}:
        while len(session.completed()) < len(session.manifest['shards']):
            print(json.dumps(session.import_next(wait_seconds=args.wait_seconds)), flush=True)
            if args.command == 'import-next': break
    else:
        retriever = S2gRetriever(session, args.output / 'retrieval', query_ids=args.query_id,
                                topk=args.topk, max_requests=len(args.query_id))
        try:
            for qid in args.query_id:
                question = retriever.allowed[qid]
                retriever.begin_question(qid, question)
                retriever.retrieve(question, 1)
        finally:
            retriever.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'import-next', 'import-all', 'status', 'retrieve'])
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--collection', required=True)
    p.add_argument('--base-url-env', default='PARTNER_RAG_BASE_URL')
    p.add_argument('--embedding-model', default='qwen3-embedding-0.6B')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--approval', type=Path)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--task-id')
    p.add_argument('--shard-index', type=int)
    p.add_argument('--query-id', action='append', default=[])
    p.add_argument('--topk', type=int, default=6)
    p.add_argument('--wait-seconds', type=int, default=3600)
    args = p.parse_args()
    base_url = os.environ.get(args.base_url_env, '').strip()
    if not args.output.resolve().is_relative_to((ROOT / 'artifacts/runs').resolve()):
        raise ValueError('Use an independent artifacts/runs directory')
    if args.command == 'prepare' or not args.execute:
        # Placeholder is used only in an explicitly offline plan, never as a live fallback.
        result = prepare(args.bundle, args.collection, base_url or 'http://offline.invalid',
                         args.embedding_model, args.output)
        print('CPU plan prepared; API calls=0:', result['dataset'])
        return
    if not args.approval:
        raise ValueError('An explicitly approved exact batch is required before any request')
    approval = json.loads(args.approval.read_text())
    with collection_lock(binding(args.bundle, args.collection, base_url, args.embedding_model)):
        session = Session(args.bundle, args.collection, base_url, args.embedding_model, args.output,
                          approval=approval, execute=True)
        execute_command(args, session)


if __name__ == '__main__':
    main()
