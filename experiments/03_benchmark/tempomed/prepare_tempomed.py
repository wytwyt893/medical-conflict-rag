#!/usr/bin/env python3
"""Prepare auditable TempoMed candidate inputs and inspect quality on CPU only.

Only tokenizer.json is read: no model weights, embeddings, GPU or upstream code.
All QA and source records survive. Candidate views and lexical review suggestions
are explicitly provisional; lexical matches never become clinical/gold evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import html
import json
import math
from pathlib import Path
import re
import sys
import tomllib
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / 'experiments/03_benchmark/common'))
from medical_conflict_rag.paths import resolve_data_path
from medical_conflict_rag.contracts import Candidate, SourceRef, IdentityError
from medical_conflict_rag.data import Question, fingerprint, read_rows, _write_rows, _write_json
from audit_evidence_benchmarks import sequence_json, lengths

LABELS = tuple('ABCDE')
STOP = set('a an the and or of to in on for with without from by as at is are was were be been '
           'this that these those which what most according following should would can may '
           'patient patients guideline guidelines issued appropriate treatment therapy next '
           'step management year old man woman his her he she has have had do does not no '
           'than then their it its only use using used consider given'.split())


def digest_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def words(text):
    return [w.lower() for w in re.findall(r'[A-Za-z][A-Za-z0-9]*|\d+(?:\.\d+)?', text)
            if w.lower() not in STOP]


def input_question(row, revision):
    """Construct a strict model-input whitelist; never serialize hidden row fields."""
    if (type(row['idx']) is not int or not row['Question'].strip()
            or any(not row['Answer']['Choice_' + k].strip() for k in LABELS)):
        raise IdentityError('Missing question identity, question or choice')
    text = row['Question'] + '\n\nOptions:\n' + '\n'.join(
        k + '. ' + row['Answer']['Choice_' + k] for k in LABELS)
    return asdict(Question(f'tempomed:{revision}:idx:{row["idx"]}', text, 'en'))


def split_spans(text, tokenizer, max_tokens, overlap):
    """Cover every original character with overlapping, bounded exact substrings."""
    if not text.strip():
        return []
    special = tokenizer.num_special_tokens_to_add(False)
    budget = max_tokens - special
    if budget < 2 or not 0 <= overlap < budget:
        raise ValueError('Invalid chunk token budget/overlap')
    encoded = tokenizer.encode(text, add_special_tokens=False)
    offsets = encoded.offsets
    if not offsets or len(offsets) != len(encoded.ids):
        raise IdentityError('Nonempty source passage produced no usable token offsets')
    start_token, start_char, result = 0, 0, []
    while start_token < len(offsets):
        end_token = min(start_token + budget, len(offsets))
        while True:
            end_char = len(text) if end_token == len(offsets) else offsets[end_token][0]
            if end_char <= start_char:
                # Several byte-level tokens can share a Unicode character offset.
                end_token += 1
                if end_token > len(offsets):
                    raise IdentityError('Tokenizer offsets cannot form an advancing chunk')
                continue
            n = len(tokenizer.encode(text[start_char:end_char], add_special_tokens=True).ids)
            if n <= max_tokens:
                break
            end_token -= 1
            if end_token <= start_token:
                raise IdentityError('Source character exceeds the requested token budget')
        result.append((start_char, end_char, n))
        if end_char == len(text):
            break
        next_token = max(start_token + 1, end_token - overlap)
        while next_token < len(offsets) and offsets[next_token][0] <= start_char:
            next_token += 1
        if next_token >= len(offsets):
            raise IdentityError('Tokenizer offsets exhausted before source text ended')
        start_token, start_char = next_token, offsets[next_token][0]
    if (result[0][0] != 0 or result[-1][1] != len(text)
            or any(b[0] > a[1] for a, b in zip(result, result[1:]))):
        raise IdentityError('Chunking omitted source characters')
    return result


def candidate_record(block, span, document):
    start, end, n = span
    text = block['text'][start:end]
    # Source identity includes the input revision, passage and exact source span.
    cid = f'{block["passage_id"]}:chars:{start}-{end}'
    source = SourceRef(document['document_id'], version=None, date=None,
                       dataset='tempomed_guideline_bioc', section_path=tuple(block['section_path']))
    refs = {'passage_id': block['passage_id'], 'passage_char_start': start,
            'passage_char_end': end, 'offset_scope': 'bioc_passage_text_unicode_codepoints',
            'source_path': document['source_path'], 'source_sha256': document['source_sha256'],
            'document_index': 0, 'passage_index': block['passage_index'],
            'bioc_offset_as_released': block['bioc_offset_as_released'],
            'passage_type': block['type'], 'section_type': block['section_type'],
            'bge_token_count_with_special': n, 'quality_flags': block['quality_flags'],
            'publication_year_as_released': document['publication_year_as_released'],
            'guideline_year_title_candidates': document['guideline_year_title_candidates'],
            'date_semantics_not_approved_for_model_prompt': True}
    return {**asdict(Candidate(cid, text, source, refs)), 'embedding_text': text}


def resolve_span(candidate, start, end, block):
    """Translate an eventual Extractor citation to its unchanged BioC passage."""
    refs = candidate['structure_refs']
    if (type(start) is not int or type(end) is not int
            or not 0 <= start < end <= len(candidate['text'])
            or refs['passage_id'] != block['passage_id']):
        raise IdentityError('Invalid evidence identity or candidate span')
    left = refs['passage_char_start'] + start
    right = refs['passage_char_start'] + end
    if candidate['text'][start:end] != block['text'][left:right]:
        raise IdentityError('Evidence changed when mapped back to its source')
    return {'passage_id': block['passage_id'], 'passage_char_start': left,
            'passage_char_end': right, 'text': block['text'][left:right],
            'source_path': refs['source_path'], 'source_sha256': refs['source_sha256'],
            'document_index': refs['document_index'], 'passage_index': refs['passage_index'],
            'offset_scope': refs['offset_scope']}


def source_components(rows):
    """Register shared-source groups for review; do not assign any split."""
    parent = {str(r[k]): str(r[k]) for r in rows for k in ('PMID_current', 'PMID_prior')}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for r in rows:
        a, b = find(str(r['PMID_current'])), find(str(r['PMID_prior']))
        parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for pmid in sorted(parent):
        groups[find(pmid)].append(pmid)
    roots = {pmid: 'shared-source:' + digest_text('|'.join(ids))[:20]
             for ids in groups.values() for pmid in ids}
    return roots, list(groups.values())


def paragraph_flags(text, kind, infons):
    flags = []
    if not text.strip(): flags.append('empty_text')
    if '\ufffd' in text: flags.append('unicode_replacement_character')
    if re.search(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', text): flags.append('control_character')
    if len(text) > 7000: flags.append('long_passage_needs_chunking')
    if kind == 'table':
        flags.append('table_layout_requires_review')
        if not infons.get('xml'): flags.append('table_xml_missing')
        else:
            try:
                root = ET.fromstring(infons['xml'])
                if any(v.get('rowspan') or v.get('colspan') for v in root.iter()):
                    flags.append('table_has_rowspan_or_colspan')
            except ET.ParseError: flags.append('table_xml_parse_error')
    return flags


def question_year_audit(row):
    """Check only the literal 'issued in YEAR' wording; never infer or repair dates."""
    years = sorted(set(re.findall(r'issued\s+in\s+((?:19|20)\d{2})', row['Question'], re.I)))
    flags = []
    if len(years) == 1 and int(years[0]) != row['Year_current']:
        flags.append('explicit_question_year_differs_from_current_year_field')
    elif len(years) > 1:
        flags.append('multiple_explicit_issued_in_years_need_review')
    return {'literal_issued_in_years': years,
            'pattern_matched': bool(years), 'quality_flags': flags,
            'missing_pattern_is_not_a_missing_target_year_label': True}


def table_cells(block):
    """Preserve XML cell boundaries for review, without replacing canonical text."""
    raw_xml = block['infons_as_released'].get('xml')
    result = {'passage_id': block['passage_id'], 'document_id': block['document_id'],
              'original_text_preserved_in_passages': True, 'used_to_replace_corpus_text': False,
              'coordinate_scope': 'derived_xml_row_cell_indices_not_original_text_character_offsets',
              'xml_sha256': digest_text(raw_xml) if raw_xml else None, 'rows': []}
    if not raw_xml:
        result['status'] = 'xml_missing'; return result
    try: root = ET.fromstring(raw_xml)
    except ET.ParseError:
        result['status'] = 'xml_parse_error'; return result
    for node in root.iter():
        if node.tag.rsplit('}', 1)[-1] != 'tr': continue
        cells = []
        for cell in node:
            kind = cell.tag.rsplit('}', 1)[-1]
            if kind not in {'td', 'th'}: continue
            cells.append({'cell_index': len(cells), 'type': kind,
                          'rowspan_as_released': cell.get('rowspan'),
                          'colspan_as_released': cell.get('colspan'),
                          'text_from_xml_itertext': ''.join(cell.itertext()),
                          'contains_image': any(e.tag.rsplit('}', 1)[-1] in {'graphic', 'inline-graphic'}
                                                for e in cell.iter())})
        result['rows'].append({'row_index': len(result['rows']), 'cells': cells})
    result['status'] = 'xml_cells_parsed_for_review_only'
    return result


def write_review_html(path, rows):
    """Self-contained evaluation-only reading aid, never a model/pipeline trace."""
    esc = lambda value: html.escape(str(value), quote=True)
    head = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>TempoMed CPU数据审阅</title>
<style>body{font:16px/1.6 sans-serif;max-width:1100px;margin:30px auto;padding:0 18px;background:#f6f8fa;color:#20252b}
article{background:white;padding:18px;margin:12px 0;border:1px solid #ddd;border-radius:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.6 sans-serif}
input{padding:10px;width:75%}small{overflow-wrap:anywhere;color:#555}.flag{color:#a34000}details{margin:10px 0}summary{cursor:pointer;font-weight:bold}</style>
<h1>TempoMed：CPU数据质量与原文定位审阅</h1>
<p>本页含评测答案，仅供数据审核。没有调用BGE、SetR、Qwen或GPU。下列文段由词面匹配定位，不是模型检索结果、正确证据或医疗冲突标注。</p>
<p>年份差异、非临床标题、相同文字等只作复查提示；所有721题与原标签保留。原文定位以PMID、passage_index及原始文件为准。</p>
<input id="filter" placeholder="输入题号（如 idx=275）、PMID或异常名称筛选"><span id="count"></span>
'''
    with path.open('x') as f:
        f.write(head)
        for row in rows:
            search = f'idx={row["official_idx"]} ' + ' '.join(row['quality_flags']) + ' ' + ' '.join(p['pmid'] for p in row['source_pair'])
            f.write(f'<article data-search="{esc(search)}"><details><summary>idx={row["official_idx"]} · {esc(", ".join(row["quality_flags"]) or "无已检测异常，仍未经临床核验")}</summary>')
            f.write('<pre>' + esc(row['question_as_released']) + '</pre><pre>' + esc('\n'.join(k + '. ' + v for k, v in row['choices_as_released'].items())) + '</pre>')
            f.write('<p class="flag">年份字面检查：' + esc(row['question_year_check']) + '</p>')
            f.write('<details><summary>查看评测参考答案（不进入模型输入）</summary><p>' + esc(row['reference_answer_evaluation_only']) + '</p></details>')
            for pair in row['source_pair']:
                f.write('<h3>' + esc(pair['role_evaluation_only']) + ' · PMID ' + esc(pair['pmid']) + '</h3><p>' + esc(pair['title']) + '</p>')
                for b in pair['lexical_review_hints_not_gold']:
                    f.write('<details><summary>原始passage_index=' + esc(b['passage_index']) + ' · ' + esc(b['passage_type']) + '（词面线索）</summary><small>' + esc(b['passage_id']) + '</small><pre>' + esc(b['text']) + '</pre></details>')
            f.write('</details></article>')
        f.write('''<script>const box=document.getElementById('filter'),cards=[...document.querySelectorAll('article')];
function filter(){let n=0;for(const c of cards){const show=c.dataset.search.toLowerCase().includes(box.value.toLowerCase().trim());c.hidden=!show;if(show)n++;}document.getElementById('count').textContent=' '+n+' / '+cards.length;}
box.addEventListener('input',filter);filter();</script></html>''')


def local_matches(query, blocks, idf, limit=3):
    """Unstemmed lexical hints in the supplied sources, NOT evidence labels/RAG."""
    terms = set(words(query))
    scored = []
    for block in blocks:
        tf = Counter(words(block['text']))
        if not tf: continue
        score = sum(idf.get(w, 1.) * (tf[w] * 2.2) /
                    (tf[w] + 1.2 * (0.25 + 0.75 * sum(tf.values()) / 100))
                    for w in terms if tf[w])
        if score:
            scored.append((score, block['passage_index'], block))
    scored.sort(key=lambda v: (-v[0], v[1]))
    return [{'passage_id': b['passage_id'], 'passage_index': b['passage_index'],
             'section_path': b['section_path'], 'passage_type': b['type'],
             'score': round(score, 5), 'text': b['text'],
             'quality_flags': b['quality_flags'], 'clinical_support_verified': False}
            for score, _, b in scored[:limit]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default='experiments/03_benchmark/tempomed/tempomed_preparation.toml')
    ap.add_argument('--output', required=True, help='New directory under artifacts/data/derived')
    ap.add_argument('--run-dir', required=True, help='New directory under this experiment results')
    args = ap.parse_args()
    config_path, output, run = [resolve_data_path(v, ROOT) for v in (args.config, args.output, args.run_dir)]
    if (not output.is_relative_to(ROOT / 'artifacts/data/derived') or output.exists()
            or not run.is_relative_to(ROOT / 'artifacts/runs/03_benchmark/tempomed') or run.exists()):
        raise ValueError('Use new project-local derived and experiment result directories')
    cfg = tomllib.loads(config_path.read_text())
    if cfg['evaluation_draft']['protocol_approved'] or cfg['evaluation_draft']['gpu_approved']:
        raise ValueError('This preparation entry does not authorize an evaluation protocol/GPU')
    question_file, sources_file = [resolve_data_path(cfg[k], ROOT) for k in ('question_file', 'source_manifest')]
    receipts = read_rows(sources_file)
    rows = sequence_json(question_file)
    if len(rows) != 721 or len({r['idx'] for r in rows}) != 721:
        raise IdentityError('Unexpected pinned QA identity/count')
    if len(receipts) != 557 or len({r['pmid'] for r in receipts}) != 557:
        raise IdentityError('Unexpected source manifest identity/count')
    inputs = {str(p.relative_to(ROOT)): fingerprint(p)
              for p in (config_path, question_file, sources_file, Path(__file__).resolve())}
    expected = {str(r[k]) for r in rows for k in ('PMID_current', 'PMID_prior')}
    if expected != {r['pmid'] for r in receipts}:
        raise IdentityError('QA source IDs differ from available raw sources')
    for rec in receipts:
        path = resolve_data_path(rec['path'], ROOT)
        if not path.is_relative_to(ROOT / 'artifacts/data/raw'):
            raise IdentityError('Raw source path escaped the project data directory')
        fp = fingerprint(path)
        if fp['sha256'] != rec['sha256']:
            raise IdentityError('Previously frozen raw source changed: ' + rec['pmid'])
        inputs[str(path.relative_to(ROOT))] = fp
    from tokenizers import Tokenizer
    local = tomllib.loads((ROOT / 'configs/local.toml').read_text())['models']
    tokenfile = ROOT / local[cfg['chunking']['tokenizer_model_key']] / 'tokenizer.json'
    tokenizer = Tokenizer.from_file(str(tokenfile)); tokenizer.no_padding(); tokenizer.no_truncation()
    tokenizer_fp = fingerprint(tokenfile)
    output.mkdir(parents=True); run.mkdir(parents=True)
    for folder in ('inputs', 'evaluation', 'sources', 'audit'): (output / folder).mkdir()
    print('Verified 721 questions and 557 raw source hashes. Preparing exact-span candidate chunks.', flush=True)
    documents, blocks_by_pmid = {}, {}
    kinds, sections, block_flags, excluded, question_flags = Counter(), Counter(), Counter(), Counter(), Counter()
    original_length, chunk_lengths, table_documents = [], [], set()
    chunk_kinds = Counter(); short_chunk_kinds = Counter()
    duplicate_passages = defaultdict(list)
    doc_term_frequency = Counter()
    input_texts = []
    total_blocks = 0
    with (output / 'sources/passages.jsonl').open('x') as pf, (output / 'inputs/corpus.jsonl').open('x') as cf, (output / 'sources/table_cells.jsonl').open('x') as tf:
        for number, rec in enumerate(sorted(receipts, key=lambda r: int(r['pmid'])), 1):
            pmid, rawpath = rec['pmid'], resolve_data_path(rec['path'], ROOT)
            payload = json.loads(rawpath.read_text())
            if len(payload) != 1 or len(payload[0]['documents']) != 1:
                raise IdentityError('Ambiguous BioC collection/document identity')
            source = payload[0]['documents'][0]
            title = rec.get('title', '')
            year_candidates = sorted(set(re.findall(r'\b(?:19|20)\d{2}\b', title)))
            document = {'document_id': 'pubmed:' + pmid, 'pmid': pmid,
                        'source_path': rec['path'], 'source_sha256': rec['sha256'],
                        'title': title, 'bioc_document_id_as_released': source.get('id'),
                        'publication_year_as_released': rec.get('publication_year'),
                        'guideline_year': None, 'guideline_year_title_candidates': year_candidates,
                        'effective_date': None, 'applicable_population': None,
                        'change_type': None, 'version_relationship': None,
                        'license_as_released': rec.get('license'),
                        'nonclinical_title_keyword_flag': bool(re.search(
                            r'guidelines for authors|author guidelines|reporting guidelines|canine|veterinar', title, re.I))}
            documents[pmid] = document
            heading = {}
            candidate_blocks, chunks = [], []
            all_document_terms = set()
            doc_body = []
            for index, passage in enumerate(source['passages']):
                text, inf = passage.get('text', ''), passage.get('infons', {})
                if type(text) is not str: raise IdentityError('Non-string original BioC text')
                kind, section = inf.get('type', 'MISSING'), inf.get('section_type', 'MISSING')
                kinds[kind] += 1; sections[section] += 1; total_blocks += 1
                level = re.fullmatch(r'title_([1-6])', kind)
                if level:
                    depth = int(level[1]); heading = {k: v for k, v in heading.items() if k < depth}
                    heading[depth] = text
                block = {'passage_id': f'pubmed:{pmid}:sha:{rec["sha256"]}:p:{index}',
                         'document_id': document['document_id'], 'passage_index': index,
                         'bioc_offset_as_released': passage.get('offset'),
                         'type': kind, 'section_type': section, 'text': text,
                         'text_sha256': digest_text(text), 'infons_as_released': inf,
                         'section_path': [title, section, *[heading[k] for k in sorted(heading)]],
                         'quality_flags': paragraph_flags(text, kind, inf)}
                block_flags.update(block['quality_flags'])
                reason = ('excluded_section' if section in cfg['chunking']['exclude_sections_from_candidate_view']
                          else 'non_content_passage_type' if kind not in cfg['chunking']['include_types']
                          else 'empty_text' if not text.strip() else None)
                block['candidate_view_exclusion_reason'] = reason
                pf.write(json.dumps(block, ensure_ascii=False) + '\n')
                if kind == 'table': tf.write(json.dumps(table_cells(block), ensure_ascii=False) + '\n')
                if reason:
                    excluded[reason] += 1
                    continue
                candidate_blocks.append(block); doc_body.append(text)
                all_document_terms.update(words(text))
                spans = split_spans(text, tokenizer, cfg['chunking']['max_tokens_with_special'],
                                    cfg['chunking']['overlap_content_tokens'])
                original_length.append(len(tokenizer.encode(text, add_special_tokens=True).ids))
                for span in spans:
                    c = candidate_record(block, span, document)
                    # Verify one whole-chunk citation per chunk before publishing it.
                    resolve_span(c, 0, len(c['text']), block)
                    cf.write(json.dumps(c, ensure_ascii=False) + '\n')
                    chunks.append(c); chunk_lengths.append(span[2])
                    chunk_kinds[kind] += 1
                    if span[2] < 16: short_chunk_kinds[kind] += 1
                normalized = re.sub(r'\s+', ' ', text).strip()
                if len(normalized) >= 120:
                    duplicate_passages[digest_text(normalized)].append(
                        {'document_id': document['document_id'], 'passage_id': block['passage_id']})
                if kind == 'table': table_documents.add(pmid)
            blocks_by_pmid[pmid] = candidate_blocks
            document['candidate_passage_count'] = len(candidate_blocks)
            document['candidate_chunk_count'] = len(chunks)
            document['candidate_text_characters'] = sum(len(b['text']) for b in candidate_blocks)
            document['passage_count_as_released'] = len(source['passages'])
            if not chunks: raise IdentityError('No candidate-view content for PMID ' + pmid)
            doc_term_frequency.update(all_document_terms)
            input_texts.append('\n'.join(doc_body))
            if number % 100 == 0: print(f'Prepared {number}/557 source documents.', flush=True)
    _write_rows(output / 'sources/documents.jsonl', documents.values())
    roots, groups = source_components(rows)
    idf = {w: math.log(1 + (557 - n + .5)/(n + .5)) for w, n in doc_term_frequency.items()}
    corpus_text = '\n\n'.join(input_texts)
    year_roles, questions_by_group = defaultdict(set), Counter()
    qa_audit, labels, questions, review = [], [], [], []
    for row in rows:
        q = input_question(row, cfg['question_revision']); questions.append(q)
        if row['Answer']['Correct'] not in LABELS: raise IdentityError('Unknown released answer label')
        expected_choice_fields = {'Choice_' + k for k in LABELS} | {'Correct', 'Explanation'}
        if set(row['Answer']) != expected_choice_fields:
            raise IdentityError('Released answer fields changed')
        pmids = [str(row['PMID_current']), str(row['PMID_prior'])]
        group = roots[pmids[0]]; questions_by_group[group] += 1
        labels.append({'question_id': q['question_id'], 'official_idx': row['idx'],
                       'correct_original_option': row['Answer']['Correct'],
                       'explanation_as_released': row['Answer']['Explanation'],
                       'current_source_pmid': pmids[0], 'prior_source_pmid': pmids[1],
                       'year_current_as_released': row['Year_current'],
                       'year_prior_as_released': row['Year_prior'],
                       'source_component_candidate': group, 'gold_passage_spans': None,
                       'clinical_source_support_verified': False})
        year_check = question_year_audit(row)
        flags, years = list(year_check['quality_flags']), []
        if row['Year_current'] == row['Year_prior']: flags.append('same_annotated_year')
        if row['Year_current'] < row['Year_prior']: flags.append('annotated_time_order_reversed')
        if row['Question'] in corpus_text: flags.append('exact_question_string_in_candidate_corpus')
        options = [row['Answer']['Choice_' + k] for k in LABELS]
        if len({re.sub(r'\s+', ' ', s).strip().casefold() for s in options}) != 5:
            flags.append('duplicate_choice_text')
        role_matches = []
        for pmid, role, opt in zip(pmids, ('current', 'prior'), ('A', 'B')):
            d = documents[pmid]; annotated = str(row['Year_' + role])
            year_roles[pmid].add(annotated)
            if d['nonclinical_title_keyword_flag']: flags.append('nonclinical_source_title_keyword')
            if annotated != d['publication_year_as_released']:
                flags.append(role + '_guideline_year_differs_from_publication_year')
            if d['guideline_year_title_candidates'] and annotated not in d['guideline_year_title_candidates']:
                flags.append(role + '_annotated_year_not_in_literal_title_years')
            years.append({'role': role, 'pmid': pmid, 'annotated_guideline_year': annotated,
                          'publication_year_as_released': d['publication_year_as_released'],
                          'literal_title_year_candidates': d['guideline_year_title_candidates']})
            # A/B role bindings are construction provenance; only audit output uses them.
            matched = local_matches(row['Question'] + ' ' + row['Answer']['Choice_' + opt],
                                    blocks_by_pmid[pmid], idf)
            if not matched: flags.append(role + '_no_lexical_review_hint')
            role_matches.append({'role_evaluation_only': role, 'pmid': pmid, 'title': d['title'],
                                 'choice_compared_for_review_only': opt,
                                 'lexical_review_hints_not_gold': matched})
        flags = sorted(set(flags)); question_flags.update(flags)
        qa_audit.append({'question_id': q['question_id'], 'official_idx': row['idx'],
                         'quality_flags': flags, 'source_year_comparison': years,
                         'question_year_check': year_check,
                         'clinical_review_status': 'not_reviewed',
                         'do_not_automatically_exclude': True})
        review.append({'question_id': q['question_id'], 'official_idx': row['idx'],
                       'question_as_released': row['Question'],
                       'choices_as_released': {k: row['Answer']['Choice_' + k] for k in LABELS},
                       'reference_answer_evaluation_only': row['Answer']['Correct'],
                       'question_year_check': year_check,
                       'quality_flags': flags, 'source_pair': role_matches,
                       'clinical_review_status': 'not_reviewed',
                       'warning': 'CPU lexical location hints, not model retrieval or verified support/conflict labels'})
    _write_rows(output / 'inputs/questions.jsonl', questions)
    _write_rows(output / 'evaluation/labels.jsonl', labels)
    _write_rows(output / 'audit/question_quality.jsonl', qa_audit)
    _write_rows(output / 'audit/source_pair_review.jsonl', review)
    write_review_html(output / 'audit/review.html', review)
    _write_rows(output / 'evaluation/source_component_candidates.jsonl', (
        {'group_id': roots[g[0]], 'pmids': g, 'split': None,
         'question_count': questions_by_group[roots[g[0]]],
         'basis': 'connected_by_released_source_pair_not_a_verified_guideline_lineage'} for g in groups))
    duplicates = [rs for rs in duplicate_passages.values() if len({r['document_id'] for r in rs}) > 1]
    _write_rows(output / 'audit/cross_source_duplicate_passages.jsonl',
                ({'occurrences': r, 'merged': False} for r in duplicates))
    _write_json(output / 'audit/review_examples.json', [r for r in review if r['official_idx'] in (0, 2, 30, 342)])
    audit = {'schema': 'tempomed_cpu_preparation_quality_v1', 'question_count': len(rows),
             'documents': len(documents), 'source_passages_preserved': total_blocks,
             'candidate_chunks': len(chunk_lengths), 'candidate_passage_count': len(original_length),
             'candidate_chunk_bge_tokens_with_special': lengths(chunk_lengths),
             'original_candidate_passage_bge_tokens_with_special': lengths(original_length),
             'original_passages_over_draft_budget': sum(n > cfg['chunking']['max_tokens_with_special'] for n in original_length),
             'passage_types': dict(kinds), 'section_types': dict(sections),
             'passage_quality_flag_counts': dict(block_flags), 'question_quality_flag_counts': dict(question_flags),
             'questions_with_any_review_flag': sum(bool(r['quality_flags']) for r in qa_audit),
             'candidate_view_excluded_blocks_preserved_in_passages': dict(excluded),
             'documents_with_tables': len(table_documents),
             'candidate_chunk_types': dict(chunk_kinds),
             'candidate_chunks_under_16_tokens_by_type': dict(short_chunk_kinds),
             'cross_source_duplicate_passage_groups_not_merged': len(duplicates),
             'source_connected_components_candidate': len(groups),
             'questions_per_component': lengths(list(questions_by_group.values())),
             'same_pmid_multiple_annotated_years': {k: sorted(v) for k, v in year_roles.items() if len(v) > 1},
             'nonclinical_source_title_keyword_pmids': [k for k, v in documents.items() if v['nonclinical_title_keyword_flag']],
             'correct_original_option_counts': dict(Counter(r['Answer']['Correct'] for r in rows)),
             'questions_removed': 0, 'labels_changed': 0, 'source_text_normalized': False,
             'explicit_question_year_mismatch_official_ids': [r['official_idx'] for r in qa_audit
                 if 'explicit_question_year_differs_from_current_year_field' in r['quality_flags']],
             'question_issued_in_year_pattern_not_matched_ids': [r['official_idx'] for r in qa_audit
                 if not r['question_year_check']['pattern_matched']],
             'gold_evidence_spans_created': False, 'clinical_conflict_labels_created': False,
             'lexical_hints_are_not_a_medical_quality_score': True,
             'corpus_contains_question_ids_or_gold_fields': False,
             'question_input_whitelist': ['question_id', 'question', 'language'],
             'model_invocations': [], 'gpu_used': False, 'model_weights_loaded': False}
    _write_json(output / 'audit/quality_summary.json', audit)
    for name, fp in inputs.items():
        if fingerprint(ROOT / name) != fp: raise IdentityError('Input changed during preparation: ' + name)
    if fingerprint(tokenfile) != tokenizer_fp: raise IdentityError('Tokenizer changed during preparation')
    outputs = {str(p.relative_to(output)): fingerprint(p) for p in output.rglob('*') if p.is_file()}
    manifest = {'schema': 'tempomed_preparation_candidate_v1', 'status': 'cpu_prepared_protocol_pending',
                'inputs': inputs, 'outputs': outputs, 'config': cfg,
                'tokenizer_identity': tokenizer_fp, 'input_sources_unchanged': True,
                'all_source_span_roundtrips_verified': True,
                'formal_corpus_activated': False, 'index_created': False,
                'ready_for_model_inference': False, 'split_created': False,
                'protocol_approved': False, 'gpu_used': False, 'model_weights_loaded': False,
                'pending_review': ['corpus scope and clinical/nonclinical subset',
                    'chunk size, heading/table/figure handling and metadata visibility',
                    'option perturbation and primary metric denominator',
                    'target year and publication/guideline/effective date distinction',
                    'source grouping, smoke selection and annotation quality', 'GPU batch authorization']}
    _write_json(output / 'manifest.json', manifest)
    _write_json(run / 'result.json', {**audit, 'prepared_directory': str(output.relative_to(ROOT)),
                                     'manifest_sha256': fingerprint(output / 'manifest.json')['sha256']})
    _write_json(run / 'status.json', {'state': 'completed', 'gpu_used': False, 'model_weights_loaded': False})
    print(json.dumps({k: audit[k] for k in ('question_count', 'documents', 'source_passages_preserved',
                       'candidate_chunks', 'question_quality_flag_counts', 'passage_quality_flag_counts')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
