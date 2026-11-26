"""Prepare S2G public QA and corpora on CPU; labels never enter runtime queries."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
import urllib.request
import urllib.parse
import urllib.error
import zipfile

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / 'third_party/S2G-RAG-checkout'
CATALOG = Path(__file__).with_name('s2g_sources.json')
VERSION = 's2g_v1_20261123'


class PublicCdnProxyHandler(urllib.request.ProxyHandler):
    """Origin metadata uses existing proxy; verified HF CDN bodies connect directly."""
    def proxy_open(self, req, proxy, type):
        hostname = urllib.parse.urlsplit(req.full_url).hostname or ''
        if hostname.endswith('.cdn.hf.co') or hostname == 'cas-bridge.xethub.hf.co':
            return None
        return super().proxy_open(req, proxy, type)


def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
            h.update(block)
    return {'bytes': Path(path).stat().st_size, 'sha256': h.hexdigest()}


def upstream_functions(relative_path, names):
    """Use only declared pure functions, without importing upstream model/index code."""
    path = UPSTREAM / relative_path
    tree = ast.parse(path.read_text())
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in selected} != set(names):
        raise ValueError('Pinned upstream helper missing')
    module = ast.Module(body=selected, type_ignores=[])
    namespace = {'json': json, 're': re, 'hashlib': hashlib,
                 'DEFAULT_CHUNK_MAX_CHARS': 800, 'DEFAULT_CHUNK_OVERLAP_SENTENCES': 0}
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace


def split_queries(entry, dataset, split):
    """Allowlist the inference record; source hints, context and labels stay offline."""
    qid = entry.get('id') or entry.get('_id') or entry.get('question_id')
    question = entry.get('question')
    if not isinstance(qid, str) or not qid or not isinstance(question, str) or not question.strip():
        raise ValueError('Missing stable question identity or question text')
    if dataset == 'triviaqa':
        answer = entry.get('answer') or {}
        aliases = list(dict.fromkeys([str(v) for v in
            [answer.get('normalized_value'), answer.get('value'), *(answer.get('aliases') or []),
             *(answer.get('normalized_aliases') or [])] if v]))
    else:
        answer = entry.get('answer')
        aliases = [answer] if isinstance(answer, str) and answer else []
    query = {'question_id': qid, 'question': question, 'dataset': dataset, 'split': split}
    gold = {'question_id': qid, 'answers': aliases, 'supporting_facts': entry.get('supporting_facts', []),
            'question_type': entry.get('type'), 'label_available': bool(aliases), 'use': 'offline_scoring_only'}
    if 'evidences' in entry:
        gold['reasoning_evidences'] = entry['evidences']
    return query, gold


def fetch_file(entry, target, *, resume=False, connect_attempts=1):
    """No retry, no replacement of existing bytes. Keep a failed partial for inspection."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temporary = target.with_name(target.name + '.partial')
        if temporary.exists() and not resume:
            raise FileExistsError('Partial retained; explicit --resume-partials required')
        received = temporary.stat().st_size if temporary.exists() else 0
        if received > entry['bytes']:
            raise ValueError('Existing partial exceeds catalog size')
        while received < entry['bytes']:
            start = received
            end = min(entry['bytes']-1, start + 128*1024*1024-1) if resume else entry['bytes']-1
            headers = {'User-Agent':'mcr-public-s2g-data/1.0'}
            if resume:
                headers['Range'] = f'bytes={start}-{end}'
            request = urllib.request.Request(entry['url'],headers=headers)
            # This opener changes only these public-file requests, not global networking.
            opener=urllib.request.build_opener(PublicCdnProxyHandler())
            for attempt in range(1,connect_attempts+1):
                try:
                    response=opener.open(request,timeout=30)
                    break
                except (urllib.error.URLError,TimeoutError,ConnectionResetError) as error:
                    # Only connection establishment, before receiving/writing a body.
                    # Never retry HTTP rejection, corrupt bytes, short body or disk I/O.
                    if isinstance(error,urllib.error.HTTPError) or attempt==connect_attempts:
                        raise
                    print(f'CONNECT_RETRY {target.name} {attempt}/{connect_attempts} {type(error).__name__}',flush=True)
                    time.sleep(2*attempt)
            with response:
                if response.status != (206 if resume else 200) or (resume and
                    response.headers.get('Content-Range') != f'bytes {start}-{end}/{entry["bytes"]}'):
                    raise ValueError('Unexpected public data status/range')
                with temporary.open('ab' if temporary.exists() else 'xb') as output:
                    reported = time.monotonic()
                    while block := response.read(4*1024*1024):
                        received += len(block)
                        if received > end+1:
                            raise ValueError('Public data exceeds requested range')
                        output.write(block)
                        if time.monotonic()-reported>30:
                            print(f'DOWNLOAD {target.name} {received}/{entry["bytes"]}',flush=True)
                            reported = time.monotonic()
            if received != end+1:
                raise ValueError('Incomplete HTTP body; partial preserved, no retry')
        observed = fingerprint(temporary)
        if observed['bytes'] != entry['bytes'] or (entry['sha256'] and observed['sha256'] != entry['sha256']):
            raise ValueError('Public data file identity mismatch')
        temporary.rename(target)
    observed = fingerprint(target)
    if observed['bytes'] != entry['bytes'] or (entry['sha256'] and observed['sha256'] != entry['sha256']):
        raise ValueError('Existing public data file identity mismatch')
    return {'path': str(target.relative_to(ROOT)), **observed, 'expected_sha256': entry['sha256'],
            'identity_tier': 'published_lfs_sha256' if entry['sha256'] else 'observed_archive_hash_not_publisher_checksum'}


def raw_directory(spec):
    return ROOT / 'artifacts/data/raw' / spec['dataset'] / spec['revision']


def fetch_dataset(spec, *, resume=False, connect_attempts=1):
    raw = raw_directory(spec)
    receipt = raw / 'DOWNLOAD.json'
    if receipt.exists():
        old = json.loads(receipt.read_text())
        for row in old['files']:
            if fingerprint(ROOT / row['path']) != {k: row[k] for k in ('bytes', 'sha256')}:
                raise ValueError('Previously downloaded data changed')
        return old
    records = []
    for entry in spec['files']:
        records.append(fetch_file(entry, raw / entry['path'],resume=resume,connect_attempts=connect_attempts))
        print('VERIFIED ' + entry['path'], flush=True)
    corpus = spec.get('corpus_source')
    if corpus:
        for entry in corpus['files']:
            records.append(fetch_file(entry, raw / 'beir' / corpus['revision'] / entry['path'],resume=resume,connect_attempts=connect_attempts))
            print('VERIFIED BEIR ' + entry['path'], flush=True)
    result = {'dataset': spec['dataset'], 'spec': spec, 'files': records,
              'downloaded_unix': time.time(), 'gpu_used': False, 'partner_upload': False}
    with receipt.open('x') as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write('\n')
    return result


def unpack_2wiki(raw):
    directory = raw / 'json'
    directory.mkdir(exist_ok=True)
    with zipfile.ZipFile(raw / 'data_ids_april7.zip') as archive:
        for name in ('train.json', 'dev.json', 'test.json', 'id_aliases.json'):
            matches = [m for m in archive.infolist() if Path(m.filename).name == name and not m.is_dir()]
            if len(matches) != 1:
                raise ValueError('Official archive member missing or ambiguous: ' + name)
            target = directory / name
            if target.exists():
                if target.stat().st_size != matches[0].file_size:
                    raise ValueError('Existing archive member size changed')
                continue
            with archive.open(matches[0]) as source, target.open('xb') as output:
                for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
                    output.write(block)
    return directory


def iter_examples(spec, split):
    raw = raw_directory(spec)
    if spec['dataset'] == '2wikimultihopqa':
        # 2Wiki is about 1 GB of JSON; do not retain multiple splits in memory.
        data = json.loads((raw / 'json' / (('dev' if split == 'validation' else split) + '.json')).read_text())
        yield from data
    else:
        import pyarrow.parquet as pq
        files = sorted((raw / spec['subset']).glob(split + '-*.parquet'))
        if not files:
            raise FileNotFoundError('QA split not downloaded: ' + split)
        for path in files:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
                yield from batch.to_pylist()


def trivia_helpers():
    return upstream_functions('bm25_search/bm25_init_triviaqa.py',
        ['parse_page_collection', 'iter_triviaqa_documents', 'make_doc_id', '_normalize_whitespace',
         '_chunk_long_text', 'split_text_into_chunks'])


def build_qa(spec, output):
    dataset = spec['dataset']
    names = ['build_row']
    if dataset == '2wikimultihopqa':
        names += ['parse_context', 'parse_supporting_facts']
    elif dataset == 'triviaqa':
        names += ['parse_page_collection', 'extract_answer']
    builder = upstream_functions('data/prepare_' + dataset + '.py', names)['build_row']
    summaries, split_ids, split_questions = {}, {}, {}
    splits = ['train', 'validation'] + ([] if dataset == 'hotpotqa' else ['test'])
    for split in splits:
        runtime, offline = output / 'queries', output / 'offline'
        runtime.mkdir(exist_ok=True); offline.mkdir(exist_ok=True)
        seen, labels = {}, {}
        count, with_label = 0, 0
        with (runtime / (split + '.jsonl')).open('x') as queries, (offline / (split + '_official.csv')).open('x', newline='') as official:
            writer = csv.writer(official)
            writer.writerow(['ID', 'Question', 'Answer', 'Documents', 'SupportingFacts', 'SupportingTexts', 'DistractorDocs', 'DistractorDocTexts'])
            for index, entry in enumerate(iter_examples(spec, split)):
                count += 1
                q, gold = split_queries(entry, dataset, split)
                qid = q['question_id']
                if qid in seen:
                    if seen[qid] != q['question'] or labels[qid]['answers'] != gold['answers']:
                        raise ValueError('Duplicate ID with different question or answers')
                else:
                    seen[qid] = q['question']; labels[qid] = gold
                    queries.write(json.dumps(q, ensure_ascii=False) + '\n')
                    with_label += gold['label_available']
                if split != 'train' or dataset == '2wikimultihopqa' or index < 10000:
                    writer.writerow(builder(entry))
        with (offline / (split + '_labels.jsonl')).open('x') as handle:
            for gold in labels.values():
                handle.write(json.dumps(gold, ensure_ascii=False) + '\n')
        if split == 'validation':
            (output / 'eval_first1000_ids.json').write_text(json.dumps(list(seen)[:1000], indent=2) + '\n')
        expected = spec.get('expected_rows', {}).get(split)
        if expected is not None and count != expected:
            raise ValueError('QA row count differs from pinned dataset card')
        split_ids[split] = set(seen)
        split_questions[split] = {re.sub(r'\s+', ' ', q).strip().casefold() for q in seen.values()}
        summaries[split] = {'raw_rows': count, 'unique_questions': len(seen), 'duplicates': count-len(seen), 'with_answer': with_label}
    overlaps = {}
    for i, a in enumerate(splits):
        for b in splits[i+1:]:
            overlaps[a + ':' + b] = {'same_id': len(split_ids[a] & split_ids[b]),
                                     'same_normalized_question': len(split_questions[a] & split_questions[b])}
    return {'splits': summaries, 'overlap': overlaps,
            'official_train_csv_limit': None if dataset == '2wikimultihopqa' else 10000}


def build_corpus(spec, output):
    dataset = spec['dataset']
    raw = raw_directory(spec)
    if dataset == 'hotpotqa':
        import pyarrow.parquet as pq
        count, empty = 0, 0
        seen = set()
        with (output / 'corpus.jsonl').open('x') as dest:
            for file in sorted((raw / 'beir').rglob('*.parquet')):
                for batch in pq.ParquetFile(file).iter_batches(batch_size=512):
                    for row in batch.to_pylist():
                        if row['_id'] in seen:
                            raise ValueError('BEIR duplicate document ID')
                        seen.add(row['_id']); count += 1
                        empty += not bool(row['text'].strip())
                        dest.write(json.dumps({k: row[k] for k in ('_id', 'title', 'text')}, ensure_ascii=False)+'\n')
        if not count:
            raise ValueError('Fullwiki corpus is missing')
        return {'documents': count, 'empty_text': empty, 'source': 'BeIR publisher fullwiki parquet mirror',
                'per_query_document_whitelist': False}
    if dataset == '2wikimultihopqa':
        helpers = upstream_functions('bm25_search/bm25_init_2wikiqa.py', ['iter_context_documents', 'make_doc_id'])
        document_iterator = helpers['iter_context_documents']
    else:
        helpers = trivia_helpers()
        document_iterator = helpers['iter_triviaqa_documents']
    database = sqlite3.connect(str(output / 'corpus_dedup.sqlite'))
    database.execute('CREATE TABLE docs (id TEXT PRIMARY KEY, title TEXT, text TEXT)')
    pages, links = set(), 0
    with (output / 'corpus_sources.jsonl').open('x') as sources:
        for split in ('train', 'validation', 'test'):
            for index, entry in enumerate(iter_examples(spec, split)):
                for title, text in document_iterator(entry):
                    raw_identity = hashlib.sha256((title+'\n'+text).encode()).hexdigest()
                    if raw_identity in pages:
                        continue
                    pages.add(raw_identity)
                    chunks = [text] if dataset == '2wikimultihopqa' else helpers['split_text_into_chunks'](text, max_chars=800, overlap_sentences=0)
                    for chunk in chunks:
                        doc_id = helpers['make_doc_id'](title, chunk)
                        old = database.execute('SELECT title, text FROM docs WHERE id=?', (doc_id,)).fetchone()
                        if old is not None and old != (title, chunk):
                            raise ValueError('Hash ID collision')
                        database.execute('INSERT OR IGNORE INTO docs VALUES (?,?,?)', (doc_id,title,chunk))
                        links += 1
                        sources.write(json.dumps({'document_id':doc_id,'dataset_split':split,'raw_row':index,
                            'original_page_sha256':raw_identity,'normalization':'official_s2g_title_text_join' if dataset=='2wikimultihopqa' else 'official_s2g_whitespace_sentence_chunk_800chars'},ensure_ascii=False)+'\n')
                if index % 5000 == 0:
                    database.commit()
                    print(f'CORPUS {dataset} {split} row={index}', flush=True)
    database.commit()
    count = database.execute('SELECT COUNT(*) FROM docs').fetchone()[0]
    with (output / 'corpus.jsonl').open('x') as dest:
        for doc_id,title,text in database.execute('SELECT id,title,text FROM docs ORDER BY rowid'):
            dest.write(json.dumps({'_id':doc_id,'title':title,'text':text},ensure_ascii=False)+'\n')
    database.close()
    return {'documents':count,'unique_source_pages':len(pages),'page_chunk_links':links,
            'source':'all available train/validation/test source texts, same as pinned S2G code',
            'per_query_document_whitelist':False,'gold_or_supporting_facts_used_for_corpus':False}


def prepare_dataset(spec):
    raw = raw_directory(spec)
    receipt = json.loads((raw / 'DOWNLOAD.json').read_text())
    for row in receipt['files']:
        if fingerprint(ROOT / row['path']) != {k:row[k] for k in ('bytes','sha256')}:
            raise ValueError('Raw source changed before preparation')
    if spec['dataset'] == '2wikimultihopqa':
        unpack_2wiki(raw)
    output = ROOT / 'artifacts/data/derived' / spec['dataset'] / VERSION
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    qa = build_qa(spec, output)
    corpus = build_corpus(spec, output)
    result = {'schema_version':1,'dataset':spec['dataset'],'spec':spec,'qa':qa,'corpus':corpus,
        'elapsed_seconds':time.monotonic()-started,'official_s2g_commit':'a891e5652a8521e4ddbea1fa76771ff6819819e7',
        'files':{str(p.relative_to(output)):fingerprint(p) for p in sorted(output.rglob('*')) if p.is_file()},
        'model_calls':0,'gpu_used':False,'indexes_built':False,'partner_upload':False}
    with (output / 'manifest.json').open('x') as dest:
        json.dump(result,dest,ensure_ascii=False,indent=2);dest.write('\n')
    print(json.dumps({'dataset':spec['dataset'],'qa':qa,'corpus':corpus,'output':str(output)},ensure_ascii=False),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['fetch','prepare','all'])
    parser.add_argument('--dataset',choices=['hotpotqa','2wikimultihopqa','triviaqa'],action='append')
    parser.add_argument('--resume-partials',action='store_true',help='Explicit bounded Range continuation; never retries failed ranges')
    parser.add_argument('--connect-attempts',type=int,choices=[1,2,3],default=1,help='Bounded connection setup attempts only; no body/hash/I/O retries')
    args = parser.parse_args()
    catalog=json.loads(CATALOG.read_text())
    selected=[s for s in catalog['datasets'] if not args.dataset or s['dataset'] in args.dataset]
    failed=[]
    for spec in selected:
        try:
            print('START '+spec['dataset'],flush=True)
            if args.operation in ('fetch','all'):
                fetch_dataset(spec,resume=args.resume_partials,connect_attempts=args.connect_attempts)
            if args.operation in ('prepare','all'):
                prepare_dataset(spec)
        except Exception as exc:
            failed.append({'dataset':spec['dataset'],'error_type':type(exc).__name__})
            # Do not emit redirected/signed URLs or credentials.
            print('STOP '+spec['dataset']+' '+type(exc).__name__+'; no retry',flush=True)
    if failed:
        print(json.dumps({'failed':failed}),flush=True)
        raise SystemExit(1)


if __name__=='__main__':
    main()
