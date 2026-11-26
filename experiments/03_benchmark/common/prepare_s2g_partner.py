"""CPU-only S2G corpus export and disk-backed partner response adapter.

No network client, model loading or embedding execution is invoked by this entrypoint.
The original corpus and offline labels remain untouched.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ('hotpotqa', '2wikimultihopqa', 'triviaqa')
VERSION = 's2g_v1_20261123'
SCHEMA = 's2g_partner_bundle_v1'
CHUNK_FIELDS = {'chunk_id', 'document_id', 'section_path', 'char_ranges', 'content'}
QUERY_FIELDS = {'question_id', 'question', 'dataset', 'split'}
RENDERING = 'title_newline_body_v1'


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return {'bytes': Path(path).stat().st_size, 'sha256': h.hexdigest()}


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def read_jsonl(path):
    # JSONL is separated by physical LF, not every Unicode line separator.
    # Trivia questions include U+2028/U+0085 inside valid JSON strings.
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def render_chunk(row):
    if (set(row) != {'_id', 'title', 'text'} or
            any(not isinstance(row[k], str) for k in row) or not row['_id'].strip()):
        raise ValueError('Corpus must contain only a stable ID, original title and original text')
    # A deterministic presentation wrapper, not new evidence or new chunking.
    prefix = row['title'] + '\n' if row['title'] else ''
    content = prefix + row['text']
    if not content.strip():
        raise ValueError('No title or body: preserve the failed export; do not invent import text')
    chunk = {'chunk_id': row['_id'], 'document_id': row['_id'],
             'section_path': row['title'], 'char_ranges': [], 'content': content}
    return chunk, len(prefix)


def partner_query(row, dataset):
    if (set(row) != QUERY_FIELDS or row['dataset'] != dataset or row['split'] != 'validation'
            or not isinstance(row['question_id'], str) or not row['question_id'].strip()
            or not isinstance(row['question'], str) or not row['question'].strip()):
        raise ValueError('Only isolated validation question records are allowed')
    return {'query_id': row['question_id'], 'Question': row['question'], 'time_constraint': None}


class BundleWriter:
    """One JSONL pass, bounded RAM, unique IDs enforced on disk; exact byte offsets."""
    def __init__(self, path, shard_rows):
        if type(shard_rows) is not int or shard_rows < 1:
            raise ValueError('shard_rows must be positive')
        self.path, self.shard_rows = Path(path), shard_rows
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / 'chunks').mkdir()
        self.db = sqlite3.connect(self.path / 'catalog.sqlite')
        self.db.execute('PRAGMA journal_mode=DELETE')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('''CREATE TABLE chunks (
            ordinal INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL UNIQUE,
            shard TEXT NOT NULL, byte_offset INTEGER NOT NULL, byte_length INTEGER NOT NULL,
            source_line INTEGER NOT NULL, source_offset INTEGER NOT NULL, source_length INTEGER NOT NULL,
            body_start INTEGER NOT NULL, body_length INTEGER NOT NULL, body_empty INTEGER NOT NULL,
            content_sha256 TEXT NOT NULL)''')
        self.count = self.empty = self.max_content_bytes = 0
        self.shards, self.current, self.current_name = [], None, None
        self.closed = False
        self.stats, self.buffer = None, []

    def add(self, chunk, body_start, original, source_line, source_offset, source_length):
        if self.count % self.shard_rows == 0:
            self._close_shard()
            self.current_name = f'chunks/part-{len(self.shards):05d}.jsonl'
            self.current = (self.path / self.current_name).open('xb')
            self.stats = {'path': self.current_name, 'rows': 0, 'bytes': 0}
        content = chunk['content']
        if content[body_start:] != original['text']:
            raise ValueError('Original body was changed')
        raw = (dumps(chunk) + '\n').encode('utf-8')
        self.buffer.append((self.count, chunk['chunk_id'], self.current_name, self.current.tell(),
                            len(raw), source_line, source_offset, source_length, body_start,
                            len(original['text']), int(not original['text'].strip()),
                            hashlib.sha256(content.encode()).hexdigest()))
        self.current.write(raw)
        self.count += 1
        self.empty += int(not original['text'].strip())
        self.max_content_bytes = max(self.max_content_bytes, len(content.encode()))
        self.stats['rows'] += 1
        self.stats['bytes'] += len(raw)
        if len(self.buffer) >= 5000:
            self._flush()

    def _flush(self):
        self.db.executemany('INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)', self.buffer)
        self.db.commit()
        self.buffer.clear()

    def _close_shard(self):
        if self.current:
            self.current.close()
            self.stats.update(fingerprint(self.path / self.current_name))
            self.shards.append(self.stats)
            self.current = None

    def close(self):
        # On failure retain partial files, without issuing a successful manifest.
        if self.current:
            self.current.close()
            self.current = None
        if not self.closed:
            self.db.close()
            self.closed = True

    def finish(self, queries, first1000, metadata):
        self._flush()
        self._close_shard()
        self.db.close()
        self.closed = True
        for name, rows in [('queries.jsonl', queries), ('eval_first1000_queries.jsonl', first1000)]:
            with (self.path / name).open('x', encoding='utf-8', newline='\n') as stream:
                for row in rows:
                    stream.write(dumps(row) + '\n')
        with (self.path / 'import_queue.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
            for i, shard in enumerate(self.shards):
                stream.write(dumps({'sequence': i, **shard, 'execute': False,
                    'collection_action': 'require_new_collection' if i == 0 else 'same_collection_after_prior_success',
                    'require_previous_shards_succeeded': i, 'automatic_retry': False}) + '\n')
        manifest = {
            'schema': SCHEMA, **metadata, 'chunk_count': self.count, 'query_count': len(queries),
            'shards': self.shards, 'empty_body_count': self.empty,
            'maximum_content_utf8_bytes': self.max_content_bytes,
            'content_rendering': RENDERING,
            'body_policy': 'exact_original_body; preserve title-only rows, never count title as body evidence',
            'document_id_granularity': 'corpus_passage_id; not a verified Wikipedia article identity',
            'embedding_text': 'omitted; documented importer fallback to exact content',
            'char_ranges': 'empty; local offsets describe the supplied corpus passage, not an article',
            'deduplication': 'no new dedup; exact original corpus IDs and order preserved',
            'smoke_selection': '20 evenly spaced corpus rows and first 5 validation questions; no labels read',
            'queries': 'original question only; no answers, aliases, context whitelist or supporting facts',
            'retrieval_settings': retrieval_payload('example question', 'EXPLICIT_NEW_TEST_COLLECTION', 6),
            'estimated_raw_dense_vector_bytes_at_1024_float32': self.count * 1024 * 4,
            'estimate_excludes': ['text', 'sparse vectors', 'indexes', 'replicas', 'backups', 'service overhead'],
            'milvus_index_built': False, 'local_vector_index_built': False,
            'gpu_used': False, 'model_calls': 0, 'partner_api_calls': 0,
            'execution_approved': False,
            'external_gates': {'capacity_confirmed': False, 'english_index_settings_confirmed': False,
                'embedding_revision_and_truncation_confirmed': False, 'upload_authorized': False,
                'retention_deletion_confirmed': False, 'request_limits_confirmed': False,
                'title_only_policy_confirmed': self.empty == 0},
            'files': {name: fingerprint(self.path / name) for name in
                ['catalog.sqlite', 'queries.jsonl', 'eval_first1000_queries.jsonl', 'import_queue.jsonl']}}
        write_json(self.path / 'manifest.json', manifest)
        return manifest


def retrieval_payload(question, collection, topk=6):
    # Reuse the proven payload and explicit toggles, without importing a network entrypoint.
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Question must be nonempty')
    return legacy_client().retrieve_payload({'Question': question}, collection, topk)


_CLIENT = None


def legacy_client():
    global _CLIENT
    if _CLIENT is None:
        path = ROOT / 'experiments/03_benchmark/tempomed/partner_rag/windows_client.py'
        spec = importlib.util.spec_from_file_location('s2g_partner_shared_client', path)
        _CLIENT = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_CLIENT)
    return _CLIENT


def export_dataset(dataset, output, *, derived=None, shard_rows=100000):
    if dataset not in DATASETS:
        raise ValueError('Unknown dataset')
    started = time.monotonic()
    derived = Path(derived or ROOT / 'artifacts/data/derived' / dataset / VERSION)
    original_manifest = json.loads((derived / 'manifest.json').read_text())
    if original_manifest['dataset'] != dataset:
        raise ValueError('Dataset identity mismatch')
    # Only inference queries and corpus are opened. Never open offline/* labels or CSV.
    checked = ['corpus.jsonl', 'queries/validation.jsonl', 'eval_first1000_ids.json']
    if 'corpus_sources.jsonl' in original_manifest['files']:
        checked.append('corpus_sources.jsonl')
    for name in checked:
        if fingerprint(derived / name) != original_manifest['files'][name]:
            raise ValueError('Source hash mismatch: ' + name)
    with (derived / 'queries/validation.jsonl').open() as stream:
        queries = [partner_query(json.loads(line), dataset) for line in stream]
    ids = [q['query_id'] for q in queries]
    if len(set(ids)) != len(ids) or len(ids) != original_manifest['qa']['splits']['validation']['unique_questions']:
        raise ValueError('Query IDs or count changed')
    first_ids = json.loads((derived / 'eval_first1000_ids.json').read_text())
    if first_ids != ids[:1000]:
        raise ValueError('Official source-order first unique question IDs changed')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    full = BundleWriter(output / 'full', shard_rows)
    try:
        smoke = BundleWriter(output / 'smoke', 20)
        try:
            return _export_corpus(dataset, output, derived, original_manifest, queries, checked,
                                  full, smoke, started)
        finally:
            smoke.close()
    finally:
        full.close()


def _export_corpus(dataset, output, derived, original_manifest, queries, checked, full, smoke, started):
    count = original_manifest['corpus']['documents']
    smoke_n = min(20, count)
    smoke_positions = {i * (count - 1) // max(1, smoke_n - 1) for i in range(smoke_n)}
    h, observed, observed_bytes = hashlib.sha256(), 0, 0
    with (derived / 'corpus.jsonl').open('rb') as source:
        for i, raw in enumerate(source):
            h.update(raw)
            original = json.loads(raw)
            chunk, start = render_chunk(original)
            full.add(chunk, start, original, i + 1, observed_bytes, len(raw))
            if i in smoke_positions:
                smoke.add(chunk, start, original, i + 1, observed_bytes, len(raw))
            observed_bytes += len(raw)
            observed += 1
            if observed % 500000 == 0:
                print(f'EXPORT {dataset} {observed}/{count}', flush=True)
    if (observed != count or {'bytes': observed_bytes, 'sha256': h.hexdigest()}
            != original_manifest['files']['corpus.jsonl']):
        raise ValueError('Corpus changed while exporting; partial output is not ready')
    metadata = {'dataset': dataset, 'source_directory': str(derived),
                'source_manifest': fingerprint(derived / 'manifest.json'),
                'source_files': {name: original_manifest['files'][name] for name in checked},
                'official_s2g_commit': original_manifest['official_s2g_commit'],
                'code_git_sha': git_sha(), 'exporter': fingerprint(Path(__file__)),
                'partner_openapi': fingerprint(ROOT / 'references/partner_rag/partner_rag_openapi.json')}
    a = full.finish(queries, queries[:1000], {**metadata, 'scope': 'full'})
    b = smoke.finish(queries[:5], queries[:5], {**metadata, 'scope': 'smoke'})
    result = {'dataset': dataset, 'full_chunks': a['chunk_count'], 'queries': len(queries),
              'smoke_chunks': b['chunk_count'], 'smoke_queries': b['query_count'],
              'shards': len(a['shards']), 'elapsed_seconds': time.monotonic() - started,
              'gpu_used': False, 'partner_api_calls': 0}
    write_json(output / 'preparation.json', result)
    return result


def git_sha():
    import subprocess
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


class DiskCatalog(Mapping):
    """Read only the returned IDs, not 6.8M full texts into RAM. No API calls."""
    def __init__(self, bundle):
        self.path = Path(bundle).resolve()
        self.manifest = json.loads((self.path / 'manifest.json').read_text())
        if self.manifest['schema'] != SCHEMA:
            raise ValueError('Unknown package')
        self.db = sqlite3.connect((self.path / 'catalog.sqlite').as_uri() + '?mode=ro', uri=True)
        self.db.row_factory = sqlite3.Row

    def close(self):
        self.db.close()

    def __len__(self):
        return self.db.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]

    def __iter__(self):
        return (row[0] for row in self.db.execute('SELECT chunk_id FROM chunks ORDER BY ordinal'))

    def __contains__(self, key):
        return self.db.execute('SELECT 1 FROM chunks WHERE chunk_id=?', (key,)).fetchone() is not None

    def record(self, key):
        row = self.db.execute('SELECT * FROM chunks WHERE chunk_id=?', (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        return row

    def __getitem__(self, key):
        row = self.record(key)
        path = (self.path / row['shard']).resolve()
        if not path.is_relative_to(self.path / 'chunks'):
            raise ValueError('Catalog path escapes chunks directory')
        with path.open('rb') as stream:
            stream.seek(row['byte_offset'])
            raw = stream.read(row['byte_length'])
        chunk = json.loads(raw)
        if (chunk['chunk_id'] != key or hashlib.sha256(chunk['content'].encode()).hexdigest()
                != row['content_sha256']):
            raise ValueError('Catalog ID or original text mismatch')
        return chunk

    def candidate(self, key):
        sys.path.insert(0, str(ROOT / 'src'))
        from medical_conflict_rag.contracts import Candidate, SourceRef
        chunk, row = self[key], self.record(key)
        source = SourceRef(document_id=chunk['document_id'], dataset=self.manifest['dataset'],
            version=self.manifest['source_files']['corpus.jsonl']['sha256'],
            section_path=(chunk['section_path'],) if chunk['section_path'] else ())
        return Candidate(key, chunk['content'], source, {
            'corpus_passage_id': key, 'title': chunk['section_path'],
            'source_manifest': self.manifest['source_manifest'],
            'source_line': row['source_line'], 'source_offset': row['source_offset'],
            'source_length': row['source_length'], 'content_rendering': RENDERING,
            'body_start': row['body_start'], 'body_length': row['body_length'],
            'body_empty': bool(row['body_empty']), 'article_identity_verified': False})


def normalize_response(response, query, bundle, topk=6):
    catalog = DiskCatalog(bundle)
    try:
        normalized = legacy_client().normalize(response, query, catalog, topk)
        # Real project Candidate/SourceRef objects, ready for build_setr_messages().
        candidates = tuple(catalog.candidate(row['chunk_id']) for row in normalized['candidates'])
        return normalized, candidates
    finally:
        catalog.close()


def check_bundle(bundle, *, deep=True):
    bundle = Path(bundle)
    catalog = DiskCatalog(bundle)
    try:
        m = catalog.manifest
        for name, expected in m['files'].items():
            if fingerprint(bundle / name) != expected:
                raise ValueError('Output hash mismatch: ' + name)
        rows, empty, size = 0, 0, 0
        # SQL sequential cursor checks every offset and ID without millions of point lookups.
        indexed = iter(catalog.db.execute('SELECT * FROM chunks ORDER BY ordinal'))
        for shard in m['shards']:
            path = (bundle / shard['path']).resolve()
            if not path.is_relative_to(bundle.resolve() / 'chunks'):
                raise ValueError('Shard path escapes bundle')
            expected = {k: shard[k] for k in ('bytes', 'sha256')}
            if fingerprint(path) != expected:
                raise ValueError('Shard hash mismatch')
            if not deep:
                continue
            count, offset = 0, 0
            with path.open('rb') as stream:
                for raw in stream:
                    row, c = next(indexed, None), json.loads(raw)
                    if (row is None or set(c) != CHUNK_FIELDS or c['char_ranges'] != []
                            or c['chunk_id'] != c['document_id'] or not c['content'].strip()
                            or row['chunk_id'] != c['chunk_id'] or row['ordinal'] != rows
                            or row['shard'] != shard['path'] or row['byte_offset'] != offset
                            or row['byte_length'] != len(raw)
                            or row['body_start'] != (len(c['section_path']) + 1 if c['section_path'] else 0)
                            or row['body_length'] != len(c['content']) - row['body_start']
                            or row['content_sha256'] != hashlib.sha256(c['content'].encode()).hexdigest()):
                        raise ValueError('Chunk/offset/source identity mismatch')
                    empty += int(not c['content'][row['body_start']:].strip())
                    rows += 1
                    count += 1
                    offset += len(raw)
            if count != shard['rows']:
                raise ValueError('Shard count mismatch')
            size += offset
        if deep and (next(indexed, None) is not None or rows != m['chunk_count'] or empty != m['empty_body_count']):
            raise ValueError('Catalog count or empty body count mismatch')
        queries = list(read_jsonl(bundle / 'queries.jsonl'))
        if (len(queries) != m['query_count'] or len({q['query_id'] for q in queries}) != len(queries)
                or any(set(q) != {'query_id', 'Question', 'time_constraint'} or
                       q['time_constraint'] is not None for q in queries)):
            raise ValueError('Export query isolation or count mismatch')
        return {'status': 'passed', 'deep': deep, 'chunk_count': m['chunk_count'],
                'query_count': len(queries), 'shards': len(m['shards']), 'empty_bodies': m['empty_body_count'],
                'chunk_jsonl_bytes': size if deep else sum(s['bytes'] for s in m['shards']),
                'gpu_used': False, 'partner_api_calls': 0, 'milvus_index_built': False}
    finally:
        catalog.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    export = sub.add_parser('export')
    export.add_argument('--dataset', choices=(*DATASETS, 'all'), required=True)
    export.add_argument('--output-root', type=Path,
        default=ROOT / 'artifacts/data/exports/partner_rag/s2g_v1_20261123')
    export.add_argument('--shard-rows', type=int, default=100000)
    check = sub.add_parser('check')
    check.add_argument('--bundle', type=Path, required=True)
    args = p.parse_args()
    if args.command == 'check':
        print(dumps(check_bundle(args.bundle)), flush=True)
    else:
        if not args.output_root.resolve().is_relative_to((ROOT / 'artifacts/data/exports').resolve()):
            raise ValueError('Export only into a new artifacts/data/exports directory')
        for dataset in DATASETS if args.dataset == 'all' else [args.dataset]:
            print(dumps(export_dataset(dataset, args.output_root / dataset, shard_rows=args.shard_rows)), flush=True)


if __name__ == '__main__':
    main()
