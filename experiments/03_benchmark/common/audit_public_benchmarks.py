#!/usr/bin/env python3
"""Deterministic CPU-only benchmark audit; no models, clinical relabeling or splits.

Uses stdlib + pyarrow (in a separate audit environment). Inputs are read-only;
output is a new run directory. Counts are observations, not clinical validation.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.paths import resolve_data_path
REVISIONS = {
    'conflictmedqa': '5dcfe380f49c6f17f3c6ba5e25e0e958f9642f0e',
    'healthcontradict': '97925bfb8680721be9d36e43397f988a6d499634',
    'medkit': '97ddf59c689f47ca7c4055b875bd4a9f3a8c774e',
    'medkit_anonymous': '876de36853d1c6a6260c19c1186f7a61d40ade93',
    'ascobench': '8ab44c33902181ca0f5a4a4b636cf4168eba4554',
}
KEYS = ('condition', 'context', 'endpoint', 'regimen', 'comparator')


def raw(name):
    return resolve_data_path(ROOT / 'artifacts/data/raw' / name / REVISIONS[name], ROOT)


def sha(path):
    path = resolve_data_path(path, ROOT)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path):
    path = resolve_data_path(path, ROOT)
    # str.splitlines also splits literal U+2028/U+0085 inside valid JSON strings.
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def csv_rows(path):
    path = resolve_data_path(path, ROOT)
    csv.field_size_limit(sys.maxsize)
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def project_document(doc_id, text, source_url=None, captured_at=None):
    """Explicit whitelist: stance/gold/question membership never enters a document.

    Capture time is NOT publication/effective time. Unknowns remain null.
    """
    return {'candidate_id': doc_id, 'text': text, 'source_url': source_url,
            'captured_at': captured_at, 'published_at': None, 'effective_at': None,
            'applicable_population': None, 'knowledge_change_types': None,
            'source_version': None, 'version_relations': None}


def conflictmedqa():
    advice = jsonl(raw('conflictmedqa') / 'advice_pairs.jsonl')
    result = {'advice_rows': len(advice), 'advice_fields': sorted(advice[0]),
              'advice_ids': {'min': min(r['id'] for r in advice), 'max': max(r['id'] for r in advice)},
              'advice_diseases': dict(Counter(r['disease'].lower() for r in advice)),
              'profiles': {}}
    profiles = []
    for fn in ('ConflictMed.jsonl', 'ConflictMed_v2.jsonl'):
        rows = jsonl(raw('conflictmedqa') / fn)
        by_id = {r['id']: r for r in rows}
        pairs = [(by_id[i], by_id[i + 2145]) for i in range(2145)]
        result['profiles'][fn] = {
            'rows': len(rows), 'fields': sorted(rows[0]),
            'labels': dict(Counter(r['label'] for r in rows)),
            'change_categories': dict(Counter(r['change_category'] for r in rows)),
            'diseases': dict(Counter(r['disease'] for r in rows)),
            'offset_pairs': len(pairs),
            'offset_pair_metadata_mismatches': sum(any(a[k] != b[k] for k in ('bias_type', 'change_category', 'disease')) for a, b in pairs),
            'question_exact_contains_advice_current': sum(any(a['correct'] in r['text'] for a in advice) for r in rows),
            'question_exact_equals_advice_current': sum(r['text'] in {a['correct'] for a in advice} for r in rows),
            'clinical_pairing_verified': False,
            'metadata_diabetes_but_literal_hiv_without_diabetes_review_flags': [r['id'] for r in rows if r['disease'].lower() == 'diabetes' and 'hiv' in r['text'].lower() and 'diabet' not in r['text'].lower()],
        }
        profiles.append(rows)
    result['same_id_text_equal'] = sum(a['text'] == b['text'] for a, b in zip(*profiles))
    result['same_id_nontext_metadata_equal'] = sum({k:v for k,v in a.items() if k != 'text'} == {k:v for k,v in b.items() if k != 'text'} for a,b in zip(*profiles))
    result['v2_row_194_review_flag'] = {'id': 194, 'metadata_disease': profiles[1][194]['disease'],
        'text_contains_type_2_diabetes': 'type 2 diabetes' in profiles[1][194]['text'].lower(),
        'action': 'manual_review_no_relabeling'}
    return result


def healthcontradict():
    rows = jsonl(raw('healthcontradict') / 'dataset/dataset_ready.jsonl')
    questions = jsonl(raw('healthcontradict') / 'query/query-all.jsonl')
    docs = csv_rows(raw('healthcontradict') / 'doc/doc-all-stance.csv')
    pairs = csv_rows(raw('healthcontradict') / 'doc/doc-contradict.csv')
    lookup = {(int(d['topic_id']), d['doc_id']): d for d in docs}
    assert len(lookup) == len(docs), 'Ambiguous source document identity'
    used, mismatches = [], []
    assert len(rows) == len(pairs)
    for row, pair in zip(rows, pairs):
        a = lookup[int(pair['topic_id']), pair['doc1_id']]
        b = lookup[int(pair['topic_id']), pair['doc2_id']]
        if not (int(pair['topic_id']) == row['topic_id'] and a['stance'] == 'yes' and b['stance'] == 'no' and a['text'] == row['doc_a'] and b['text'] == row['doc_b']):
            mismatches.append(row['instance_id'])
        used.extend((a, b))
    topics = Counter(r['topic_id'] for r in rows)
    projections = [project_document(d['doc_id'], d['text'], d['url'] or None, d['timestamp'] or None) for d in used]
    assert all(not ({'stance', 'query_stance', 'gold', 'topic_id', 'query'} & set(d)) for d in projections)
    q_by_id = {r['topic_id']: r for r in rows}
    return {
        'instances': len(rows), 'instance_fields': sorted(rows[0]),
        'unique_final_questions': len(topics), 'raw_query_rows': len(questions),
        'raw_document_rows': len(docs), 'raw_document_fields': sorted(docs[0]),
        'raw_doc_stance': dict(Counter(d['stance'] for d in docs)),
        'unique_raw_doc_ids': len({d['doc_id'] for d in docs}),
        'paired_doc_occurrences': len(used), 'unique_paired_doc_ids': len({d['doc_id'] for d in used}),
        'unique_paired_texts': len({d['text'] for d in used}),
        'pair_to_final_identity_mismatch_ids': mismatches,
        'instance_labels': dict(Counter(r['query_stance'] for r in rows)),
        'question_labels': dict(Counter(r['query_stance'] for r in q_by_id.values())),
        'pairs_per_question': {'min': min(topics.values()), 'max': max(topics.values()), 'counts': dict(sorted(topics.items()))},
        'paired_doc_word_lengths': {'min': min(len(d['text'].split()) for d in used), 'max': max(len(d['text'].split()) for d in used)},
        'paired_docs_containing_exact_question': sum(q_by_id[int(d['topic_id'])]['query'].lower() in d['text'].lower() for d in used),
        'label_free_corpus_projection': {'rows': len(projections), 'fields': sorted(projections[0]), 'passed': True, 'written_as_formal_corpus': False},
        'example': {'instance_id': rows[0]['instance_id'], 'topic_id': rows[0]['topic_id'],
                    'query': rows[0]['query'], 'query_stance_evaluation_only': rows[0]['query_stance'],
                    'doc_ids': [used[0]['doc_id'], used[1]['doc_id']]},
    }


def medkit():
    import pyarrow.parquet as pq
    p = raw('medkit') / 'data/medkit.parquet'
    table = pq.read_table(p)
    rows = table.to_pylist()
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[tuple(r[k] for k in KEYS)].append((i, r))
    conflicting = {k: vs for k, vs in groups.items() if len({r['answer'] for _,r in vs}) > 1}
    assert all(r['conflicting_edit'] == (tuple(r[k] for k in KEYS) in conflicting) for r in rows)
    refs = csv_rows(ROOT / 'artifacts/data/raw/暂时不用/medkit/sources/b520969b368974fb0496a7c592058b5c3386160d/data_construction/raw_hemonc/ref.table.csv')
    pmid_dates = defaultdict(set)
    for r in refs:
        if re.fullmatch(r'\d+', r['pmid']) and re.fullmatch(r'\d{4}-\d{2}-\d{2}', r['pub.date']):
            pmid_dates[r['pmid']].add(r['pub.date'])
    future, missing = [], []
    for i, r in enumerate(rows):
        pmids = r['pmids'].split(';')
        if any(pmid not in pmid_dates for pmid in pmids):
            missing.append(i)
        # Use the earliest date per PMID conservatively if the reference table
        # repeats it with differing dates. Do not inflate temporal-risk counts.
        dates = sorted(min(pmid_dates[pmid]) for pmid in pmids if pmid in pmid_dates)
        if dates and dates[-1] > r['date']:
            future.append({'row_index': i, 'anchor': r['date'], 'latest_linked_publication': dates[-1], 'pmids': pmids})
    cg_examples = []
    for _, vs in list(conflicting.items())[:2]:
        cg_examples.append([{'row_index': i, **{k:r[k] for k in (*KEYS, 'date', 'pmids', 'answer')}} for i,r in vs])
    return {
        'rows': len(rows), 'fields': table.column_names, 'schema': str(table.schema),
        'null_counts': {k: sum(r[k] is None for r in rows) for k in table.column_names},
        'answers': dict(Counter(r['answer'] for r in rows)),
        'date_min': min(r['date'] for r in rows), 'date_max': max(r['date'] for r in rows),
        'date_year_mismatches': sum(r['date'][:4] != str(r['year']) for r in rows),
        'conflict_flag_rows': sum(r['conflicting_edit'] for r in rows),
        'conflict_groups': len(conflicting), 'flag_recomputed_matches': True,
        'conflict_groups_same_date_with_different_answers': sum(any(len({r['answer'] for _,r in vs if r['date'] == d}) > 1 for d in {r['date'] for _,r in vs}) for vs in conflicting.values()),
        'post_2025_rows': sum(r['date'] >= '2025' for r in rows),
        'post_2025_clean_rows': sum(r['date'] >= '2025' and not r['conflicting_edit'] for r in rows),
        'mirror_label_errors': sum(r['closed question m answer'] != {'superior':'inferior', 'inferior':'superior','no difference':'no difference'}[r['answer']] for r in rows),
        'unique_evidence_payloads': len({r['evidence'] for r in rows}),
        'multi_pmid_rows': sum(';' in r['pmids'] for r in rows),
        'rows_with_linked_publication_after_anchor': len(future),
        'pre_2025_rows_linking_post_2025_publications': sum(r['anchor'] < '2025' <= r['latest_linked_publication'] for r in future),
        'post_2025_rows_with_publication_after_anchor': sum(r['anchor'] >= '2025' for r in future),
        'pmids_with_multiple_reference_dates': sum(len(ds) > 1 for ds in pmid_dates.values()),
        'rows_with_missing_pmid_date_mapping': len(missing),
        'publication_after_anchor_examples': future[:5],
        'formal_vs_anonymous_parquet_identical': sha(p) == sha(raw('medkit_anonymous') / 'data/medkit.parquet'),
        'conflicting_examples': cg_examples,
        'automatic_latest_is_clinically_correct': False,
    }


def xlsx_rows(path):
    ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(path) as z:
        strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            strings = [''.join(e.itertext()) for e in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('s:si', ns)]
        result = {}
        for name in sorted(z.namelist()):
            if not re.fullmatch(r'xl/worksheets/sheet\d+\.xml', name):
                continue
            rows = []
            for row in ET.fromstring(z.read(name)).findall('.//s:sheetData/s:row', ns):
                cells = {}
                for c in row.findall('s:c', ns):
                    v, inline = c.find('s:v', ns), c.find('s:is', ns)
                    text = v.text if v is not None else ''.join(inline.itertext()) if inline is not None else ''
                    if c.get('t') == 's':
                        text = strings[int(text)]
                    cells[re.sub(r'\d+', '', c.get('r'))] = text
                if any(cells.values()):
                    rows.append(cells)
            header = rows[0]
            result[name] = [{v: row.get(k, '') for k,v in header.items()} for row in rows[1:]]
        return result


def ascobench():
    sheets = xlsx_rows(raw('ascobench') / 'ASCOBench/annotations_for_eval_WITH_gold_by_experts.xlsx')
    rows = [r for rs in sheets.values() for r in rs]
    conversations = defaultdict(list)
    for r in rows:
        conversations[r['conversation_id']].append(r)
    by_turn = defaultdict(list)
    for i, r in enumerate(rows, 2):
        by_turn[r['conversation_id'], r['turn_num']].append((i,r))
    duplicate_keys = {k:vs for k,vs in by_turn.items() if len(vs) > 1}
    upstream = ROOT / 'third_party/benchmark_audit/SentryLine' / REVISIONS['ascobench']
    tree = json.loads((upstream / 'UPSTREAM_TREE.json').read_text())['tree']
    docs = [f for f in tree if f['path'].startswith('data/guidelines/') and f['path'].lower().endswith('.pdf')]
    ids = json.loads((upstream / 'data/guidelines/doc_ids.json').read_text())['guidelines']
    bases = Counter(re.sub(r'_alt[^_]+$', '', c) for c in conversations)
    dups = defaultdict(list)
    for d in docs:
        dups[d['sha']].append(d['path'])
    return {
        'sheets': {k: len(v) for k,v in sheets.items()}, 'rows': len(rows),
        'fields': list(rows[0]), 'conversations': len(conversations),
        'missing_gold_answers': sum(not r['gold_answer'].strip() for r in rows),
        'missing_gold_excel_rows': [i for i,r in enumerate(rows,2) if not r['gold_answer'].strip()],
        'unique_conversation_turn_keys': len(by_turn),
        'duplicate_conversation_turn_keys': len(duplicate_keys),
        'duplicate_key_extra_rows': sum(len(vs)-1 for vs in duplicate_keys.values()),
        'duplicate_keys_with_different_record_contents': sum(len({json.dumps(r, sort_keys=True) for _,r in vs}) > 1 for vs in duplicate_keys.values()),
        'duplicate_key_excel_rows': [{'conversation_id':k[0], 'turn_num':k[1], 'excel_rows':[i for i,_ in vs]} for k,vs in duplicate_keys.items()],
        'invalid_role_excel_rows': [i for i,r in enumerate(rows,2) if r['target_role'] not in ('Clinician','Patient')],
        'conversation_turns_not_123': [k for k,vs in conversations.items() if sorted(r['turn_num'] for r in vs) != ['1','2','3']],
        'row_categories': dict(Counter(r['category'] for r in rows)),
        'conversation_categories': dict(Counter(vs[0]['category'] for vs in conversations.values())),
        'conversation_diseases': dict(Counter(vs[0]['disease'] for vs in conversations.values())),
        'target_roles': dict(Counter(r['target_role'] for r in rows)),
        'annotation_decisions': dict(Counter(r['annotation_decision'] for r in rows)),
        'missing_or_na_by_field': {k: sum(str(r[k]).strip().lower() in ('', 'na', 'n/a') for r in rows) for k in rows[0]},
        'base_question_id_candidate_groups': len(bases),
        'base_ids_with_multiple_alt_conversations': {k:v for k,v in bases.items() if v > 1},
        'guideline_pdf_paths': len(docs), 'unique_pdf_git_blobs': len(dups),
        'byte_identical_pdf_path_groups': [v for v in dups.values() if len(v) > 1],
        'index_metadata_records': len(ids),
        'index_years': dict(Counter(str(v.get('year')) for v in ids.values())),
        'test_split_column_present': 'split' in rows[0],
        'evaluation_script_paths': [f['path'] for f in tree if f['type'] == 'blob' and f['path'].endswith('.py') and (Path(f['path']).stem.lower().startswith(('eval','score','judge','benchmark')) or '/evaluation/' in f['path'])],
        'example': {k: rows[0][k] for k in ('conversation_id','disease','category','source','target_role','turn_num')},
        'all_405_conversations_present': len(conversations) == 405,
    }


def context_lengths():
    """Only local tokenizers, no torch/Transformers or weights; inference env."""
    import importlib.metadata
    import tomllib
    from tokenizers import Tokenizer
    local = tomllib.loads((ROOT / 'configs/local.toml').read_text())['models']
    rows = jsonl(raw('healthcontradict') / 'dataset/dataset_ready.jsonl')
    texts = [r[k] for r in rows for k in ('doc_a', 'doc_b')]
    result = {'gpu_used': False, 'model_weights_loaded': False,
              'tokenizers_version': importlib.metadata.version('tokenizers'),
              'document_occurrences': len(texts), 'counts': {}}
    for name in ('bge_m3', 'qwen3_4b_instruct_2507', 'setr_round3_epoch1'):
        path = (ROOT / local[name]) / 'tokenizer.json'
        tokenizer = Tokenizer.from_file(str(path))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        encoded = tokenizer.encode_batch(texts)
        counts = [len(x.ids) for x in encoded]
        result['counts'][name] = dict(tokenizer_sha256=sha(path), min=min(counts), max=max(counts),
            over_8192=sum(x > 8192 for x in counts), over_16384=sum(x > 16384 for x in counts),
            special_tokens_included=True, full_prompt_counted=False)
        del encoded
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--receipt', type=Path, help='Receipt from the self-contained pinned downloader; defaults to original discovery receipts')
    ap.add_argument('--lengths-only', action='store_true', help='CPU tokenizer check only; use the existing inference env, no pyarrow needed')
    args = ap.parse_args()
    output = (ROOT / args.output).resolve()
    output.relative_to(ROOT / 'artifacts/runs/03_benchmark/common')
    if output.exists():
        raise FileExistsError(output)
    if args.lengths_only:
        result = context_lengths()
        output.mkdir(parents=True)
        (output / 'context_lengths.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({'status': 'tokenizer_lengths_only', 'gpu_used': False}))
        return
    receipt = ROOT / (args.receipt or Path('artifacts/research/benchmark_audit_20261105_01/download_receipt.json'))
    extra = ROOT / 'artifacts/research/benchmark_audit_20261105_01/extra_receipt.json'
    entries = json.loads(receipt.read_text())['sources'] + ([] if args.receipt else json.loads(extra.read_text()))
    before = {r['destination']: sha(ROOT / r['destination']) for r in entries}
    assert all(before[r['destination']] == r['observed_sha256'] for r in entries)
    result = {'status': 'cpu_audit_complete_protocol_review_required',
              'revisions': REVISIONS, 'conflictmedqa': conflictmedqa(),
              'healthcontradict': healthcontradict(), 'medkit': medkit(),
              'ascobench': ascobench(), 'gpu_used': False, 'model_weights_loaded': False,
              'baseline_modified': False, 'labels_modified': False, 'split_created': False}
    assert before == {p: sha(ROOT / p) for p in before}, 'Raw input changed'
    output.mkdir(parents=True)
    (output / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    (output / 'manifest.json').write_text(json.dumps({'script_sha256': sha(Path(__file__)),
        'python': sys.version, 'input_sha256': before, 'raw_inputs_unchanged': True,
        'source_receipts': [str(receipt.relative_to(ROOT))] + ([] if args.receipt else [str(extra.relative_to(ROOT))])}, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'output': str(output.relative_to(ROOT)), 'gpu_used': False}))


if __name__ == '__main__':
    main()
