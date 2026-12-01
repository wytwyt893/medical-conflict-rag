#!/usr/bin/env python3
"""TreeRAG experiment B (paper-inspired structured-output adapter).

Safety: separate from A. --self-test and --audit never touch a CUDA device.
No run can start until explicit model/data decisions are entered with --prepare
AND that exact plan SHA is independently signed with --approve-plan.

Tree-Chunking paper: Tao et al., Findings of ACL 2025, Fig.10, Sec 3.1.
Adaptation: model emits title/index/paragraph intervals; program slices the
source text itself, instead of asking the LLM to reproduce source paragraphs.
Not the authors' released official implementation and NOT an exact prompt match.

From server project root:
 python tree_b_paper_chunking_v0_1.py --self-test
 python tree_b_paper_chunking_v0_1.py --audit         # CPU ONLY; compare source paragraph schemes
 python tree_b_paper_chunking_v0_1.py --status

After approval of paragraph mode, output budget, and B method:
 python tree_b_paper_chunking_v0_1.py --prepare --paragraph-mode newline --max-new-tokens 2048
 python tree_b_paper_chunking_v0_1.py --approve-plan <full_plan_sha256>
 CUDA_VISIBLE_DEVICES=1 python tree_b_paper_chunking_v0_1.py --run
 python tree_b_paper_chunking_v0_1.py --status
 python tree_b_paper_chunking_v0_1.py --finalize  # CPU only after all pass

CAUTION: The example --prepare arguments above are syntax examples, NOT
experimental recommendations or approved parameter values.
"""
from __future__ import annotations

import argparse
import collections
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.cwd().resolve()
HERE = ROOT / 'experiments/02_research/07_treerag_reproduction'
CORPUS = ROOT / 'artifacts/data/derived/medevidence/retrieved_v1/inputs/corpus.jsonl'
RAW = (ROOT / 'artifacts/data/raw/medevidence/'
       '8eb2af0d9c26f70c9cdf123bf071c2341c09f60c/'
       'run-med-evidence/datasets/med-evidence-fulltext.jsonl')
MODEL = ROOT / 'artifacts/models/qwen3_8_27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0'
BASE = ROOT / 'artifacts/runs/02_research/07_treerag_reproduction'
AUDIT_DIR = BASE / 'tree_b_paper_chunking_audit_v0_1_20261127_01'
OUT = BASE / 'tree_b_paper_chunking_v0_1_20261127_01'
RESULT_DIR = OUT / 'per_document'
GPU_PHYSICAL = 1
EXPECTED_DOCS = 329
EXPECTED_A_CHUNKS = 2709  # Dataset identity check ONLY; never reused as B leaves
EXPECTED_MODEL_CTX = 262144
SCRIPT_VERSION = 'tree_b_paper_chunking_v0_1_structured_adapter'
PAPER_URL = 'https://aclanthology.org/2025.findings-acl.20/'


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def stable_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def write_atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + str(os.getpid()) + '.' + str(time.time_ns()) + '.tmp')
    with tmp.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(str(path.parent), os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path: Path, obj):
    write_atomic(path, (json.dumps(obj, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))


def write_jsonl(path: Path, rows):
    write_atomic(path, ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows).encode('utf-8'))


def load_jsonl(path: Path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def local_identity():
    files = {
        'script': Path(__file__).resolve(),
        'corpus': CORPUS,
        'raw_fulltext': RAW,
        'model_config': MODEL / 'config.json',
        'tokenizer_config': MODEL / 'tokenizer_config.json',
        'backend': HERE / 'qwen38_local/backend.py',
    }
    for label, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing required {label}: {path}')
    return {name + '_sha256': sha(path) for name, path in files.items()}


def iter_raw_sources(row, row_index):
    """MedEvidence RAW sources is a PMID-keyed dict, NOT a list.

    Yield validated (pmid, source_record) pairs. Never silently stringify
    nested objects: a changed schema must fail instead of corrupting evidence.
    """
    sources = row.get('sources')
    if not isinstance(sources, dict):
        raise ValueError(f'RAW row {row_index}: expected sources dict keyed by PMID, '
                         f'got {type(sources).__name__}')
    for pmid, source in sources.items():
        if not isinstance(pmid, str) or not pmid.isdigit():
            raise ValueError(f'RAW row {row_index}: invalid PMID key {pmid!r}')
        if not isinstance(source, dict):
            raise ValueError(f'RAW row {row_index}: source {pmid} is not an object')
        article_id = source.get('article_id')
        if str(article_id) != pmid:
            raise ValueError(f'RAW row {row_index}: key {pmid} != article_id {article_id!r}')
        yield pmid, source


def canonical_data():
    """Recover documents from RAW fulltext; audit against canonical chunk source spans.

    A chunk's text/identity is *never* used for B's segmentation.
    """
    rows = load_jsonl(CORPUS)
    if len(rows) != EXPECTED_A_CHUNKS:
        raise ValueError(f'Canonical corpus unexpectedly has {len(rows)} chunks')
    canonical_ids = {c['source']['document_id'] for c in rows}
    if len(canonical_ids) != EXPECTED_DOCS:
        raise ValueError(f'Canonical corpus unexpectedly has {len(canonical_ids)} documents')

    documents = {}
    raw_instances = 0
    verified_duplicates = 0
    for row_index, row in enumerate(load_jsonl(RAW)):
        for pmid, src in iter_raw_sources(row, row_index):
            doc_id = 'pubmed:' + pmid
            if doc_id not in canonical_ids:
                continue
            raw_instances += 1
            title, content = src.get('title'), src.get('content')
            if not isinstance(title, str) or not isinstance(content, str):
                raise ValueError(f'Non-text title/content for {doc_id} at RAW row {row_index}')
            item = {'document_id': doc_id, 'title': title, 'content': content}
            if not content.strip():
                raise ValueError(f'Empty raw source: {doc_id}')
            if doc_id in documents:
                if item != documents[doc_id]:
                    raise ValueError(f'Contradictory raw source for same PMID: {doc_id}')
                verified_duplicates += 1
            else:
                documents[doc_id] = item
    if set(documents) != canonical_ids:
        missing = sorted(canonical_ids - set(documents))
        extra = sorted(set(documents) - canonical_ids)
        raise ValueError(f'Canonical/raw mismatch; missing={missing[:8]}, extra={extra[:8]}')

    # Verify every canonical source reference really points into original raw strings.
    # Also enforce that every non-whitespace original-content char is covered by A's
    # provenance maps, so B's input is not silently a different source collection.
    covered = {docid: bytearray(len(d['content'])) for docid, d in documents.items()}
    map_count = 0
    for c in rows:
        did = c['source']['document_id']
        doc = documents[did]
        for span in c.get('structure_refs', {}).get('source_map', []):
            origin = span.get('origin')
            if not isinstance(origin, dict):
                continue
            field = origin.get('field')
            if field not in ('title', 'content'):
                raise ValueError(f'Unknown provenance field: {did} / {field}')
            a = origin['char_start']
            z = origin['char_end']
            x = span['render_start']
            y = span['render_end']
            text = c['text']
            if not (0 <= a <= z <= len(doc[field]) and 0 <= x <= y <= len(text)):
                raise ValueError(f'Invalid source map offsets: {did}')
            if doc[field][a:z] != text[x:y]:
                raise ValueError(f'Source map text mismatch: {did}')
            if field == 'content':
                covered[did][a:z] = b'\x01' * (z - a)
            map_count += 1
    missing_by_doc = {}
    for did, doc in documents.items():
        holes = sum((not c.isspace()) and not covered[did][i]
                    for i, c in enumerate(doc['content']))
        if holes:
            missing_by_doc[did] = holes
    if missing_by_doc:
        raise ValueError(f'Canonical source maps do not cover original fulltext: {list(missing_by_doc.items())[:8]}')
    return [documents[did] for did in sorted(documents)], {
        'mapped_spans': map_count,
        'verified_original_characters': sum(len(d['content']) for d in documents.values()),
        'raw_source_occurrences_for_canonical_documents': raw_instances,
        'identical_duplicate_source_occurrences_verified': verified_duplicates,
    }


def paragraphs(content: str, mode: str):
    """Return exact non-overlapping spans, always reassembling the original string."""
    patterns = {
        'blankline': r'(?:\r?\n)[ \t]*(?:\r?\n)+',
        'newline': r'\r?\n',
    }
    if mode not in patterns:
        raise ValueError(f'Unapproved paragraph rule {mode}')
    out = []
    start = 0
    for m in re.finditer(patterns[mode], content):
        end = m.end()
        # Keep original delimiters with the paragraph; do not lose characters.
        if content[start:end].strip():
            out.append({'position': len(out) + 1, 'start': start,
                        'end': end, 'text': content[start:end]})
            start = end
    if start < len(content):
        if content[start:].strip() or not out:
            out.append({'position': len(out) + 1, 'start': start,
                        'end': len(content), 'text': content[start:]})
        else:
            prev = out[-1]
            prev['end'] = len(content)
            prev['text'] = content[prev['start']:]
    if not out:
        raise ValueError('Empty document content')
    if ''.join(p['text'] for p in out) != content:
        raise ValueError('Paragraph slicing was not lossless')
    if out[0]['start'] != 0 or out[-1]['end'] != len(content):
        raise ValueError('Paragraph source bounds incorrect')
    if any(out[i]['end'] != out[i + 1]['start'] for i in range(len(out) - 1)):
        raise ValueError('Paragraph offset gaps')
    return out


def make_messages(doc, units):
    # Paper Fig.10: paragraph as basic unit, may merge neighboring paragraphs,
    # 3-5-word titles, decimal hierarchical numbering, retain exact text/order.
    # Adaptation: JSON indices + programmatic exact original text extraction.
    header = (
        'You perform Tree-Chunking of ONE biomedical document. '
        'Read the source paragraphs in order and produce a genuine hierarchical outline.\n'
        'Rules:\n'
        '1. Each numbered source paragraph is the basic unit. You may merge ADJACENT '
        'paragraphs if they concern the same topic. Never reorder, omit or repeat paragraphs.\n'
        '2. Each resulting content block needs a concise 3-5 word title, reflecting '
        'medical content rather than generic labels when supported.\n'
        '3. Give every content block a decimal hierarchy number (1, 1.1, 1.1.1, 2, ...). '
        'Choose nesting based on meaning, not an imposed fixed number of levels. '
        'Every subheading number must refer to an earlier existing parent heading.\n'
        '4. Keep all source text byte-for-byte unmodified. To guarantee this, output '
        'only paragraph interval references, never rewrite or quote the full source.\n'
        '5. Output ONLY a JSON object of shape '
        '{"blocks":[{"number":"1","title":"...","start":1,"end":2},...]}. '
        'Every paragraph position 1..N must be covered exactly once, in order. '
        'Blocks must be in original order. No Markdown, prose, or JSON fences.'
    )
    listed = '\n'.join(f'[P{u["position"]}] {u["text"]}' for u in units)
    return [
        {'role': 'system', 'content': header},
        {'role': 'user', 'content':
         f'Document ID: {doc["document_id"]}\nTitle: {doc["title"]}\n'
         f'Original source paragraphs ({len(units)}):\n{listed}'},
    ]


def validate_blocks(blocks, units):
    if not isinstance(blocks, list) or not blocks:
        raise ValueError('Empty/invalid blocks list')
    expected_start = 1
    number_set = set()
    last_children = collections.defaultdict(int)
    clean = []
    for item in blocks:
        if not isinstance(item, dict) or set(item) != {'number', 'title', 'start', 'end'}:
            raise ValueError('Block key schema mismatch')
        number = item['number']
        title = item['title']
        start = item['start']
        end = item['end']
        if not isinstance(number, str) or not re.fullmatch(r'[1-9]\d*(?:\.[1-9]\d*)*', number):
            raise ValueError(f'Invalid decimal hierarchy number: {number}')
        if not isinstance(title, str) or not title.strip() or '\n' in title or len(title) > 160:
            raise ValueError(f'Invalid title at {number}')
        if type(start) is not int or type(end) is not int:
            raise ValueError('Paragraph positions must be integers')
        if start != expected_start or end < start or end > len(units):
            raise ValueError(f'Paragraph gap, overlap or order error at block {number}')
        if number in number_set:
            raise ValueError(f'Duplicate heading number: {number}')
        parent = number.rsplit('.', 1)[0] if '.' in number else None
        if parent is not None and parent not in number_set:
            raise ValueError(f'Heading {number} lacks earlier parent {parent}')
        sequence = int(number.rsplit('.', 1)[-1])
        if sequence != last_children[parent] + 1:
            raise ValueError(f'Heading sequence discontinuity: {number}')
        last_children[parent] = sequence
        number_set.add(number)
        clean.append({'number': number, 'title': title.strip(), 'start': start, 'end': end})
        expected_start = end + 1
    if expected_start != len(units) + 1:
        raise ValueError('Trailing source paragraphs not covered')
    return clean


def generate_nodes(doc, units, blocks):
    """Nodes may own text AND have children, reflecting Fig.10's nested blocks."""
    validated = validate_blocks(blocks, units)
    nodes = []
    chunks = []
    node_for_number = {}
    title_for_number = {}
    root_id = 'b:root:' + hashlib.sha256(doc['document_id'].encode()).hexdigest()[:20]
    nodes.append({'node_id': root_id, 'parent_id': None, 'kind': 'document',
                  'document_id': doc['document_id'], 'title': doc['title'],
                  'heading_number': None, 'chunk_id': None})
    for b in validated:
        number = b['number']
        parent_no = number.rsplit('.', 1)[0] if '.' in number else None
        parent = node_for_number[parent_no] if parent_no else root_id
        start_off = units[b['start'] - 1]['start']
        end_off = units[b['end'] - 1]['end']
        original = doc['content'][start_off:end_off]
        assert original == ''.join(u['text'] for u in units[b['start'] - 1:b['end']])
        chunk_id = 'b:chunk:' + stable_hash([doc['document_id'], start_off, end_off, original])[:24]
        node_id = 'b:node:' + stable_hash([doc['document_id'], number, chunk_id])[:24]
        node_for_number[number] = node_id
        title_for_number[number] = b['title']
        prefixes = [doc['title']] if doc['title'].strip() else []
        parts = number.split('.')
        for k in range(1, len(parts) + 1):
            prefixes.append(title_for_number['.'.join(parts[:k])])
        embedding_text = '\n'.join(prefixes + [original])
        chunks.append({'candidate_id': chunk_id, 'document_id': doc['document_id'],
                       'heading_number': number, 'title': b['title'],
                       'paragraph_start': b['start'], 'paragraph_end': b['end'],
                       'char_start': start_off, 'char_end': end_off,
                       'text': original, 'embedding_text': embedding_text,
                       'source_type': 'TreeRAG-B-LLM-original-paragraph-slices'})
        nodes.append({'node_id': node_id, 'parent_id': parent, 'kind': 'text_block',
                      'document_id': doc['document_id'], 'heading_number': number,
                      'title': b['title'], 'chunk_id': chunk_id,
                      'char_start': start_off, 'char_end': end_off})
    assert ''.join(c['text'] for c in chunks) == doc['content'], 'Document text mutated'
    assert len({c['candidate_id'] for c in chunks}) == len(chunks)
    return nodes, chunks


def q(vals, fraction):
    s = sorted(vals)
    return s[min(len(s)-1, int((len(s)-1)*fraction))]


def inspect_mode(documents, tokenizer, mode):
    from backend import render
    lengths, unit_counts, longest_unit, single_unit, large_unit_docs = [], [], [], 0, 0
    samples = []
    for doc in documents:
        units = paragraphs(doc['content'], mode)
        msg = make_messages(doc, units)
        prompt = render(tokenizer, msg, thinking=False)
        n = len(tokenizer(prompt, add_special_tokens=False, truncation=False)['input_ids'])
        unit_tokens = [len(tokenizer(u['text'], add_special_tokens=False)['input_ids']) for u in units]
        max_unit = max(unit_tokens)
        lengths.append(n)
        unit_counts.append(len(units))
        longest_unit.append(max_unit)
        single_unit += len(units) == 1
        large_unit_docs += max_unit > 1024  # Diagnostic only; NOT a threshold for a generation setting
        samples.append({'document_id': doc['document_id'], 'units': len(units),
                        'input_tokens': n, 'longest_unit_tokens': max_unit})
    return {
        'mode': mode, 'documents': len(documents),
        'paragraph_units_total': sum(unit_counts),
        'single_paragraph_documents': single_unit,
        'documents_with_paragraph_longer_than_1024_tokens_diagnostic_only': large_unit_docs,
        'paragraphs_per_doc': {'min': min(unit_counts), 'p50': q(unit_counts, 0.5),
                               'p90': q(unit_counts, 0.9), 'max': max(unit_counts)},
        'input_prompt_tokens': {'min': min(lengths), 'p50': q(lengths, 0.5),
                                'p90': q(lengths, 0.9), 'p95': q(lengths, 0.95),
                                'max': max(lengths)},
        'longest_single_paragraph_tokens': {'p50': q(longest_unit, 0.5),
                                            'p90': q(longest_unit, 0.9), 'max': max(longest_unit)},
        'longest_prompts': sorted(samples, key=lambda r: -r['input_tokens'])[:8],
        'most_paragraphs': sorted(samples, key=lambda r: -r['units'])[:8],
    }


def audit():
    identity = local_identity()
    docs, provenance = canonical_data()
    sys.path[:0] = [str(HERE), str(HERE / 'qwen38_local')]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True,
                                        trust_remote_code=False)
    config = json.loads((MODEL / 'config.json').read_text())
    ctx = config['text_config']['max_position_embeddings']
    if ctx != EXPECTED_MODEL_CTX:
        raise ValueError(f'Unexpected model max_position_embeddings: {ctx}')
    reports = {m: inspect_mode(docs, tok, m) for m in ('blankline', 'newline')}
    report = {
        'stage': 'preflight_CPU_only', 'script_version': SCRIPT_VERSION,
        'source': 'raw MedEvidence fulltext via source article_id; canonical maps verified',
        'documents': len(docs), 'old_A6500_results_reused': False,
        'A_V2_results_reused': False, 'A_V2_files_modified': False,
        'paper': PAPER_URL, 'paper_method': 'Fig 10 paragraph merge + nested headings',
        'adapter': 'paragraph indices, not LLM-reprinted evidence',
        'model_context_limit': ctx, 'provenance': provenance,
        'identity': identity, 'paragraph_modes': reports,
        'not_approved': ['paragraph_mode', 'max_new_tokens',
                         'model adaptation and quality checks', 'retrieval evaluation'],
        'gpu_used': False, 'model_weights_loaded': False,
    }
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = AUDIT_DIR / 'audit.json'
    if audit_path.exists():
        prior = json.loads(audit_path.read_text())
        if prior != report:
            raise ValueError('Existing audit disagrees with current data/code; refuse overwrite')
    else:
        write_json(audit_path, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'identity'},
                     ensure_ascii=False, indent=2))
    print('CPU audit saved:', audit_path)
    print('B NOT approved or launched. A script, data and outputs unchanged.')


def prepared():
    p = OUT / 'plan.json'
    if not p.is_file():
        raise RuntimeError('B not prepared. Run --audit first, obtain parameter approval, then --prepare')
    plan = json.loads(p.read_text())
    assert plan['experiment'] == SCRIPT_VERSION
    assert plan['model_path'] == str(MODEL.relative_to(ROOT))
    assert plan['physical_gpu'] == GPU_PHYSICAL
    assert plan['max_new_tokens'] > 0 and plan['paragraph_mode'] in ('blankline', 'newline')
    assert local_identity() == plan['identity'], 'Input/code/model identity changed. No modified continuation.'
    jobs = load_jsonl(OUT / 'jobs.jsonl')
    assert len(jobs) == EXPECTED_DOCS
    assert [j['job_id'] for j in jobs] == list(range(1, EXPECTED_DOCS+1))
    assert all(j['input_tokens'] + plan['max_new_tokens'] <= EXPECTED_MODEL_CTX for j in jobs)
    return plan, jobs


def prepare(mode, max_new):
    if OUT.exists():
        raise RuntimeError(f'B run directory already exists; refuse overwrite: {OUT}')
    report_file = AUDIT_DIR / 'audit.json'
    if not report_file.is_file():
        raise RuntimeError('Run --audit (CPU) first, before deciding B parameters')
    audit_report = json.loads(report_file.read_text())
    identity = local_identity()
    if audit_report['identity'] != identity:
        raise RuntimeError('CPU audit is stale; recheck before proceeding')
    docs, _ = canonical_data()
    sys.path[:0] = [str(HERE), str(HERE / 'qwen38_local')]
    from backend import render
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True, trust_remote_code=False)
    jobs = []
    for doc in docs:
        units = paragraphs(doc['content'], mode)
        prompt = render(tok, make_messages(doc, units), thinking=False)
        n = len(tok(prompt, add_special_tokens=False, truncation=False)['input_ids'])
        if n + max_new > EXPECTED_MODEL_CTX:
            raise RuntimeError(f'Context overflow: {doc["document_id"]} {n}+{max_new}')
        jobs.append({'job_id': len(jobs) + 1, 'document_id': doc['document_id'],
                     'title': doc['title'], 'source_sha256': hashlib.sha256(doc['content'].encode()).hexdigest(),
                     'unit_count': len(units), 'input_tokens': n})
    plan = {
        'experiment': SCRIPT_VERSION, 'paper': PAPER_URL,
        'paper_method': 'Hierarchical Tree-Chunking; paragraph merge; headings; title prefixes',
        'adaptation': 'JSON paragraph indices; deterministic exact source slicing',
        'model_path': str(MODEL.relative_to(ROOT)),
        'documents': EXPECTED_DOCS, 'base_original_chunk_count_for_identity_only': EXPECTED_A_CHUNKS,
        'B_fresh_chunks_to_be_determined_by_LLM': True,
        'paragraph_mode': mode, 'max_new_tokens': max_new,
        'thinking': False, 'decoding': 'greedy', 'dtype': 'bfloat16',
        'attention': 'sdpa', 'batch_size': 1, 'physical_gpu': GPU_PHYSICAL,
        'model_max_position_embeddings': EXPECTED_MODEL_CTX,
        'max_full_prompt_tokens': max(j['input_tokens'] for j in jobs),
        'planned_calls': len(jobs), 'old_A6500_results_reused': False,
        'A_V2_results_reused': False,
        'failure_policy': 'stop; no auto retry/fix; raw model response saved',
        'retrieval_not_implemented_or_approved': True,
        'identity': identity,
        'audit_sha256': sha(report_file),
    }
    OUT.mkdir(parents=True, exist_ok=False)
    RESULT_DIR.mkdir(parents=True, exist_ok=False)
    write_jsonl(OUT / 'jobs.jsonl', jobs)
    write_json(OUT / 'plan.json', plan)
    print(json.dumps({k:v for k,v in plan.items() if k != 'identity'}, ensure_ascii=False, indent=2))
    print('PREPARED only. B not launched. Sign this exact plan hash to authorize later GPU work:')
    print('PLAN_SHA256=' + sha(OUT / 'plan.json'))


def approve_plan(expected_sha):
    plan, _ = prepared()
    real = sha(OUT / 'plan.json')
    if expected_sha != real:
        raise ValueError('Provided approval hash does not match the locked exact plan')
    path = OUT / 'approval.json'
    if path.exists():
        raise RuntimeError('Approval already exists; do not overwrite')
    write_json(path, {'approved_plan_sha256': real, 'document_count': plan['documents'],
                      'paragraph_mode': plan['paragraph_mode'],
                      'max_new_tokens': plan['max_new_tokens'],
                      'acknowledged_non_official_structured_output_adapter': True})
    print('B plan approved, but NOT launched. A continues independently.')


def verify_approval():
    path = OUT / 'approval.json'
    if not path.is_file():
        raise RuntimeError('B has no approved plan; cannot access GPU')
    approval = json.loads(path.read_text())
    if approval['approved_plan_sha256'] != sha(OUT / 'plan.json'):
        raise RuntimeError('B plan changed after approval')


def result_file(i):
    return RESULT_DIR / f'{i:04d}.json'


def verify_committed(jobs, mode):
    existing = sorted(RESULT_DIR.glob('[0-9][0-9][0-9][0-9].json'))
    assert len(existing) <= len(jobs)
    assert [p.name for p in existing] == [result_file(i).name for i in range(1, len(existing) + 1)], \
        'Missing or non-contiguous B output: refuse silent repair'
    # Recheck complete tree chunks, not only Boolean accept flags.
    docs, _ = canonical_data()
    by_id = {d['document_id']: d for d in docs}
    for i, p in enumerate(existing):
        job = jobs[i]
        r = json.loads(p.read_text())
        assert r['job_id'] == job['job_id'] and r['document_id'] == job['document_id']
        assert r['accepted'] is True and r['stop_reason'] == 'eos'
        source = by_id[job['document_id']]
        assert r['source_sha256'] == job['source_sha256']
        units = paragraphs(source['content'], mode)
        blocks = validate_blocks(json.loads(r['raw'])['blocks'], units)
        assert blocks == r['blocks']
        generate_nodes(source, units, blocks)  # asserts lossless original body
    return len(existing)


def gpu_preflight():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPU_PHYSICAL):
        raise RuntimeError('CUDA_VISIBLE_DEVICES must be 1 for B')
    for j in (1, 2):
        mem_util = subprocess.check_output([
            'nvidia-smi', '-i', str(GPU_PHYSICAL),
            '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'],
            text=True).strip()
        used, util = [int(v.strip()) for v in mem_util.split(',')]
        print(f'B GPU{GPU_PHYSICAL} preflight {j}: {used} MiB, {util}%', flush=True)
        if used > 16 or util != 0:
            raise RuntimeError('GPU1 is occupied: A may be running. B MUST NOT overlap.')
        if j == 1:
            time.sleep(3)


def load_model():
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True, trust_remote_code=False)
    print('Loading local 27B exclusively on physical GPU1 for B...', flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(MODEL), local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda:0').eval()
    assert model.config.text_config.max_position_embeddings == EXPECTED_MODEL_CTX
    stops = set()
    for obj in (model.generation_config, model.config.text_config, tok):
        eos = getattr(obj, 'eos_token_id', None)
        if isinstance(eos, (list, tuple)):
            stops.update(v for v in eos if v is not None)
        elif eos is not None:
            stops.add(eos)
    assert stops
    return torch, model, tok, sorted(stops)


def perform_job(job, doc, mode, max_new, torch, model, tok, stops):
    sys.path[:0] = [str(HERE / 'qwen38_local')]
    from backend import render
    units = paragraphs(doc['content'], mode)
    if len(units) != job['unit_count']:
        raise ValueError('Paragraph count drift')
    prompt = render(tok, make_messages(doc, units), thinking=False)
    inputs = tok(prompt, add_special_tokens=False, return_tensors='pt', truncation=False)
    n = inputs['input_ids'].shape[1]
    if n != job['input_tokens'] or n + max_new > EXPECTED_MODEL_CTX:
        raise ValueError('Prompt token identity drift or model capacity exceeded')
    inputs = {k:v.to('cuda:0') for k,v in inputs.items()}
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=max_new, do_sample=False,
            eos_token_id=stops,
            pad_token_id=(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id))
    torch.cuda.synchronize()
    ids = output[0, n:].tolist()
    raw = tok.decode(ids, skip_special_tokens=True)
    reason = 'eos' if ids and ids[-1] in stops else 'length_or_other'
    result = {'job_id': job['job_id'], 'document_id': job['document_id'],
              'source_sha256': job['source_sha256'], 'input_tokens': n,
              'output_tokens': len(ids), 'max_new_tokens': max_new,
              'stop_reason': reason, 'raw': raw, 'accepted': False,
              'elapsed_seconds': round(time.monotonic()-start, 2),
              'peak_reserved_mib': round(torch.cuda.max_memory_reserved()/2**20, 1),
              'peak_allocated_mib': round(torch.cuda.max_memory_allocated()/2**20, 1)}
    if reason != 'eos':
        result['error'] = 'Missing EOS / possible truncation'
        return result
    try:
        payload = json.loads(raw.strip())
        if not isinstance(payload, dict) or set(payload) != {'blocks'}:
            raise ValueError('Top-level JSON must contain only blocks')
        blocks = validate_blocks(payload['blocks'], units)
        generate_nodes(doc, units, blocks)
        result['blocks'] = blocks
        result['accepted'] = True
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    return result


def locked_run():
    plan, jobs = prepared()
    verify_approval()
    with (OUT / '.run.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another B runner/finalizer already owns the lock')
        if (OUT / 'failure.json').is_file():
            raise RuntimeError('Previous B failure present; no automatic retry')
        done = verify_committed(jobs, plan['paragraph_mode'])
        print(f'B committed jobs: {done}/{len(jobs)}', flush=True)
        if done == len(jobs):
            finalize_jobs(plan, jobs)
            return
        gpu_preflight()  # does not load the model if A occupies GPU1
        torch, model, tok, stops = load_model()
        docs, _ = canonical_data()
        by_id = {d['document_id']: d for d in docs}
        try:
            for job in jobs[done:]:
                i = job['job_id']
                print(f'[B {i}/{len(jobs)}] {job["document_id"]}: '
                      f'{job["unit_count"]} paragraphs, {job["input_tokens"]} prompt tokens', flush=True)
                try:
                    r = perform_job(job, by_id[job['document_id']], plan['paragraph_mode'],
                                    plan['max_new_tokens'], torch, model, tok, stops)
                except Exception as exc:
                    write_json(OUT / 'failure.json', {'job_id': i, 'document_id': job['document_id'],
                                                      'error': f'{type(exc).__name__}: {exc}',
                                                      'retry': False})
                    raise
                if not r['accepted']:
                    write_json(OUT / 'rejected.json', r)
                    write_json(OUT / 'failure.json', {'job_id': i, 'document_id': job['document_id'],
                                                      'error': r.get('error'), 'retry': False})
                    raise RuntimeError(f'B job {i} rejected. Saved raw; stop without retry.')
                write_json(result_file(i), r)
                print(f'[B {i}/{len(jobs)}] accepted: {len(r["blocks"])} blocks, '
                      f'{r["output_tokens"]} output tokens, '
                      f'{r["peak_reserved_mib"]} MiB peak reserved', flush=True)
        finally:
            del model
            torch.cuda.empty_cache()
        finalize_jobs(plan, jobs)


def finalize_jobs(plan, jobs):
    assert verify_committed(jobs, plan['paragraph_mode']) == len(jobs)
    if (OUT / 'summary.json').exists():
        print('B already finalized; will not overwrite')
        return
    docs, _ = canonical_data()
    by_id = {d['document_id']:d for d in docs}
    all_nodes, all_chunks = [], []
    for job in jobs:
        doc = by_id[job['document_id']]
        r = json.loads(result_file(job['job_id']).read_text())
        nodes, chunks = generate_nodes(doc, paragraphs(doc['content'], plan['paragraph_mode']), r['blocks'])
        all_nodes.extend(nodes)
        all_chunks.extend(chunks)
    assert len({x['candidate_id'] for x in all_chunks}) == len(all_chunks)
    assert len({x['node_id'] for x in all_nodes}) == len(all_nodes)
    write_jsonl(OUT / 'tree_nodes.jsonl', all_nodes)
    write_jsonl(OUT / 'fresh_chunk_corpus.jsonl', all_chunks)
    write_json(OUT / 'summary.json', {
        'status': 'complete', 'experiment': SCRIPT_VERSION,
        'documents': len(jobs), 'new_chunks': len(all_chunks),
        'node_count': len(all_nodes), 'original_source_text_preserved': True,
        'model_inference_per_document': True, 'raw_original_fulltext_used': True,
        'B_chunks_identical_to_A_not_assumed': True,
        'A6500_results_reused': False, 'AV2_results_reused': False,
        'B_embedding_computed': False, 'B_bidirectional_retrieval_evaluated': False,
        'citation': PAPER_URL, 'paper_adapter': plan['adaptation'],
        'tree_nodes_sha256': sha(OUT / 'tree_nodes.jsonl'),
        'fresh_chunk_corpus_sha256': sha(OUT / 'fresh_chunk_corpus.jsonl'),
    })
    print('B Tree-Chunking completed. Retrieval and embeddings are NOT started.', flush=True)


def status():
    if not AUDIT_DIR.exists():
        print('B audit missing. Run --audit (CPU).')
    else:
        print('CPU audit:', AUDIT_DIR / 'audit.json')
    if not OUT.exists():
        print('B not prepared / not approved / not running.')
        return
    print('B plan:', OUT / 'plan.json')
    print('Approved:', (OUT / 'approval.json').is_file())
    print('Completed:', len(list(RESULT_DIR.glob('[0-9][0-9][0-9][0-9].json'))), '/', EXPECTED_DOCS)
    print('Failure:', (OUT / 'failure.json').is_file())
    print('Finalized:', (OUT / 'summary.json').is_file())
    if (OUT / 'failure.json').is_file():
        print((OUT / 'failure.json').read_text()[:2000])


def self_test():
    # No project imports or GPU calls. Tests source exactness + hierarchical validation.
    example_src = {'article_id': '12345', 'title': 'Test paper', 'content': 'Test body.'}
    assert list(iter_raw_sources({'sources': {'12345': example_src}}, 0)) == [
        ('12345', example_src)]
    for bad in ({'sources': ['12345']},
                {'sources': {'12345': {'article_id': '67890'}}},
                {'sources': {'12345': 'not a dict'}}):
        try:
            list(iter_raw_sources(bad, 0))
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid RAW sources schema must be rejected')
    example = {'document_id': 'pubmed:example', 'title':'Example medical article',
               'content':'A hypothesis.\nA second sentence.\n\nMethods.\nResults.\n'}
    for mode in ('newline', 'blankline'):
        units = paragraphs(example['content'], mode)
        assert ''.join(p['text'] for p in units) == example['content']
        blocks = [{'number':'1', 'title':'Clinical Research Context', 'start':1, 'end':1}]
        if len(units) > 1:
            blocks.append({'number':'1.1', 'title':'Study Design Methods', 'start':2, 'end':len(units)})
        nodes, chunks = generate_nodes(example, units, blocks)
        assert ''.join(x['text'] for x in chunks) == example['content']
        assert len(nodes) == len(blocks) + 1
        try:
            validate_blocks([{'number':'1','title':'Intro', 'start':1, 'end':len(units)+1}], units)
        except ValueError:
            pass
        else:
            raise AssertionError('Out-of-range paragraph must be rejected')
    print('SELF-TEST PASS: RAW PMID-keyed sources, lossless source, hierarchy, exact coverage, invalid range rejection')
    print('No model, no GPU, no A inputs or outputs accessed.')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    for arg in ('self-test', 'audit', 'prepare', 'approve-plan', 'run', 'status', 'finalize'):
        if arg == 'approve-plan':
            group.add_argument('--approve-plan', metavar='EXACT_PLAN_SHA256')
        else:
            group.add_argument('--'+arg, action='store_true')
    ap.add_argument('--paragraph-mode', choices=('newline', 'blankline'))
    ap.add_argument('--max-new-tokens', type=int)
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.audit:
        audit()
    elif args.prepare:
        if args.paragraph_mode is None or args.max_new_tokens is None or args.max_new_tokens <= 0:
            ap.error('--prepare requires the explicitly approved --paragraph-mode and --max-new-tokens')
        prepare(args.paragraph_mode, args.max_new_tokens)
    elif args.approve_plan:
        approve_plan(args.approve_plan)
    elif args.run:
        locked_run()
    elif args.status:
        status()
    elif args.finalize:
        plan, jobs = prepared()
        verify_approval()
        with (OUT / '.run.lock').open('a+') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('B runner owns the lock')
            if (OUT / 'failure.json').is_file():
                raise RuntimeError('B failure exists; refuse automatic finalize')
            finalize_jobs(plan, jobs)


if __name__ == '__main__':
    main()
