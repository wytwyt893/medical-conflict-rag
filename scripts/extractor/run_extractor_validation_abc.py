#!/usr/bin/env python3
"""Frozen Extractor A/B/C evaluation, with provenance checks and resumable calls.

A: historical joint Extractor call (NO GPU; baseline not regenerated)
B: original prompt, one call per document
C: same per-document input + valid-ID instruction on system prompt

Phases:
  prepare   CPU only: verify preflight and freeze exact inference messages
  run       GPU: evaluate B or C; use --limit 3 for smoke
  summary   CPU only: descriptive counts without gold-evidence claims
"""
import argparse
import collections
import copy
import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path('/data/wyt/medical_conflict_rag')
SEL = ROOT / 'artifacts/runs/02_research/extractor_validation_20261125_01'
PRE = SEL / 'preflight_v3'
OUT = SEL / 'evaluation_abc_v1'
MODEL_PATH = ROOT / 'artifacts/models/qwen3_4b_instruct_2507/modelscope_20261030_01'


def dump(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True)


def hash_text(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def message_hash(msg):
    return hash_text(dump(msg))


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def freeze(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + '\n'
    if path.exists():
        if path.read_text(encoding='utf-8') != body:
            raise RuntimeError(f'Frozen file exists with different content: {path}')
    else:
        with path.open('x', encoding='utf-8') as f:
            f.write(body)


def locate_line(path_ref):
    path = Path(path_ref['path'])
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError(f'Path outside project: {path}')
    n = int(path_ref['line'])
    assert n > 0
    with path.open('rb') as f:
        for i, line in enumerate(f, 1):
            if i == n:
                return json.loads(line)
    raise ValueError(f'Missing log line: {path}:{n}')


def validate(raw, allowed):
    """Strict output contract; invalid groups contribute NO accepted IDs."""
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return {'accepted_ids': None, 'error': 'invalid_json',
                'diagnostic_in_range_ids': [], 'invalid_ids': []}
    if not isinstance(data, dict) or set(data) != {'evidence_global_ids'}:
        return {'accepted_ids': None, 'error': 'invalid_schema',
                'diagnostic_in_range_ids': [], 'invalid_ids': []}
    ids = data['evidence_global_ids']
    if not isinstance(ids, list) or any(type(i) is not int for i in ids):
        return {'accepted_ids': None, 'error': 'non_integer_ids',
                'diagnostic_in_range_ids': [], 'invalid_ids': []}
    allow = set(allowed)
    diagnostic = sorted(set(ids) & allow)
    invalid = sorted(set(ids) - allow)
    if len(ids) != len(set(ids)):
        return {'accepted_ids': None, 'error': 'duplicate_ids',
                'diagnostic_in_range_ids': diagnostic, 'invalid_ids': invalid}
    if invalid:
        return {'accepted_ids': None, 'error': 'out_of_group_ids',
                'diagnostic_in_range_ids': diagnostic, 'invalid_ids': invalid}
    return {'accepted_ids': sorted(ids), 'error': None,
            'diagnostic_in_range_ids': diagnostic, 'invalid_ids': []}


def group_messages(base_messages, payload, document_id, sentences, guarded):
    p = copy.deepcopy(payload)
    p['SENTENCES'] = copy.deepcopy(sentences)
    for key in ('documents', 'candidate_sources'):
        p['SOURCE_METADATA'][key] = [x for x in p['SOURCE_METADATA'][key]
                                      if x.get('document_id') == document_id]
        if not p['SOURCE_METADATA'][key]:
            raise ValueError(f'Missing document metadata: {document_id} {key}')
    messages = copy.deepcopy(base_messages)
    messages[-1]['content'] = json.dumps(p, ensure_ascii=False)
    if guarded:
        allowed = sorted(s['id'] for s in sentences)
        messages[0]['content'] += (\
            '\nFor this call, the ONLY valid sentence IDs are: '
            + json.dumps(allowed)
            + '. Never return an ID outside this list.')
    return messages


def frozen_inputs():
    p = load_json(PRE / 'preflight_report.json')
    if p['samples'] != 40 or p['replayable'] != 40 or p['failures']:
        raise RuntimeError('Preflight must be 40/40 with no failures')
    replay = load_jsonl(PRE / 'replay_manifest.jsonl')
    selected = load_jsonl(SEL / 'validation_manifest.jsonl')
    if len(replay) != 40 or len(selected) != 40:
        raise RuntimeError('Frozen manifest count changed')
    sr = {r['sample_index']: r for r in selected}
    if len(sr) != 40:
        raise RuntimeError('Duplicate sample IDs')
    for r in replay:
        i = r['sample_index']
        if i not in sr or sr[i]['question_id'] != r['question_id']:
            raise RuntimeError(f'Replay/selection mismatch: {i}')
    return replay, sr


def prepare():
    replay, selected = frozen_inputs()
    conf = load_json(SEL / 'selection_config.json')
    audit_path = Path(conf['source_path'])
    if not audit_path.is_absolute():
        audit_path = ROOT / audit_path
    if hashlib.sha256(audit_path.read_bytes()).hexdigest() != conf['source_sha256']:
        raise RuntimeError('Audit source SHA256 changed')
    with audit_path.open(encoding='utf-8') as f:
        audit = [line.rstrip('\r\n') for line in f]
    a_total = b_total = c_total = 0
    for item in replay:
        idx = item['sample_index']
        pick = selected[idx]
        raw_audit = audit[int(pick['audit_line']) - 1]
        if hash_text(raw_audit) != pick['audit_row_sha256']:
            raise RuntimeError(f'Audit row SHA256 changed: sample={idx}')
        row = json.loads(raw_audit)
        if row['question_id'] != pick['question_id']:
            raise RuntimeError(f'Wrong question in audit: {idx}')
        rd = row['rounds'][pick['round_index_zero_based']]
        if str(rd['round']) != str(pick['round_number']):
            raise RuntimeError(f'Round reference mismatch: {idx}')
        call = locate_line(item['extractor_call_ref'])
        if call.get('role') != 'extractor' or call.get('question_id') != pick['question_id']:
            raise RuntimeError(f'Wrong extractor call: {idx}')
        if call.get('asset_id') != item['asset_id'] or call.get('do_sample') is not False:
            raise RuntimeError(f'Wrong model / decoding: {idx}')
        if call['config'] != item['config']:
            raise RuntimeError(f'Model config changed: {idx}')
        base_messages = call['messages']
        if message_hash(base_messages) != item['A_messages_sha256']:
            raise RuntimeError(f'A historical messages changed: {idx}')
        payload = json.loads(base_messages[-1]['content'])
        original_sentences = payload['SENTENCES']
        allowed_all = [s['id'] for s in original_sentences]
        if len(allowed_all) != len(set(allowed_all)):
            raise RuntimeError(f'Duplicate sentence IDs: {idx}')
        registry = rd['sentence_registry']
        reg_set = {(s['extractor_local_id'], s['candidate_id'], s['quote']) for s in registry}
        pay_set = {(s['id'], s['candidate_id'], s['text']) for s in original_sentences}
        if reg_set != pay_set or len(reg_set) != len(registry):
            raise RuntimeError(f'Sentence registry mismatch: {idx}')
        doc_by_candidate = {}
        for s in registry:
            cid, did = s['candidate_id'], s['document_id']
            if cid in doc_by_candidate and doc_by_candidate[cid] != did:
                raise RuntimeError(f'Conflicting candidate->doc mapping: {idx}')
            doc_by_candidate[cid] = did
        groups = collections.OrderedDict()
        for s in original_sentences:
            groups.setdefault(doc_by_candidate[s['candidate_id']], []).append(s)
        pre_docs = item['document_groups']
        if list(groups) != [x['document_id'] for x in pre_docs]:
            raise RuntimeError(f'Document order mismatch with preflight: {idx}')
        baseline_ids = sorted(s['extractor_local_id'] for s in registry
                              if s['retained_this_round'])
        if baseline_ids != pick['historical_retained_ids']:
            raise RuntimeError(f'Historical baseline mismatch: {idx}')
        raw_obj = call.get('raw')
        raw = (raw_obj.get('text') if isinstance(raw_obj, dict) else raw_obj)
        parsed_a = validate(raw, allowed_all) if isinstance(raw, str) else {
            'accepted_ids': None, 'error': 'missing_raw_string',
            'diagnostic_in_range_ids': [], 'invalid_ids': []}
        parts = []
        for j, (doc, sentences) in enumerate(groups.items(), 1):
            corresponding = pre_docs[j - 1]
            ids = [s['id'] for s in sentences]
            if ids != corresponding['sentence_ids']:
                raise RuntimeError(f'Sentence IDs mismatch preflight: {idx}, {doc}')
            obj = {'doc_index': j, 'document_id': doc, 'sentence_ids': ids}
            for variant, guard in (('B', False), ('C', True)):
                msgs = group_messages(base_messages, payload, doc, sentences, guard)
                h = message_hash(msgs)
                if h != corresponding[f'{variant}_messages_sha256']:
                    raise RuntimeError(f'{variant} message SHA mismatch: {idx}, {doc}')
                obj[variant] = {'messages': msgs, 'messages_sha256': h,
                                'expected_input_tokens': corresponding[f'{variant}_input_tokens']}
            parts.append(obj)
        a_total += item['baseline_A_input_tokens']
        b_total += item['B_input_tokens_total']
        c_total += item['C_input_tokens_total']
        prepared = {
            'sample_index': idx, 'dataset': pick['dataset'],
            'question_id': pick['question_id'],
            'round_number': pick['round_number'],
            'historical_call_ref': item['extractor_call_ref'],
            'asset_id': call['asset_id'],
            'do_sample': call['do_sample'],
            'config': call['config'],
            'baseline_A': {
                'historical_effective_ids': baseline_ids,
                'historical_raw': raw,
                'historical_raw_container_type': type(raw_obj).__name__,
                'raw_format_validation': parsed_a,
                'historical_input_tokens_preflight': item['baseline_A_input_tokens'],
                'historical_logged_input_tokens': call.get('input_tokens'),
                'historical_logged_output_tokens': call.get('output_tokens'),
                'historical_elapsed_seconds': call.get('elapsed_seconds'),
            },
            'proxy_omitted_document_ids': pick['proxy_omitted_document_ids'],
            'parts': parts,
        }
        freeze(OUT / 'prepared' / f'sample_{idx:02d}.json', prepared)
        print(f'PREPARED {idx:02d} {pick["dataset"]:17s} docs={len(parts)} '
              f'A={len(baseline_ids)} ids; A_format={parsed_a["error"]}')
    print('\nAll 40 prepared (CPU only); input tokens A/B/C:', a_total, b_total, c_total)
    if (a_total, b_total, c_total) != (417736, 446287, 460947):
        raise RuntimeError('Unexpected preflight token totals')
    print('Output:', OUT / 'prepared')


def run(variant, limit, samples, max_calls):
    if variant not in ('B', 'C'):
        raise ValueError('GPU run supports B or C only; A is historical')
    replay, _ = frozen_inputs()
    prepared_dir = OUT / 'prepared'
    all_prepared = [prepared_dir / f'sample_{x["sample_index"]:02d}.json'
                    for x in replay]
    if any(not x.is_file() for x in all_prepared):
        raise RuntimeError('Missing prepared data; run --phase prepare first')
    chosen = [load_json(p) for p in all_prepared]
    if samples:
        subset = set(int(x) for x in samples.split(','))
        if not subset <= {s['sample_index'] for s in chosen}:
            raise ValueError('Unknown sample index')
        chosen = [s for s in chosen if s['sample_index'] in subset]
    if limit is not None:
        chosen = chosen[:limit]
    todo = []
    for sample in chosen:
        for part in sample['parts']:
            outfile = OUT / 'results' / variant / (
                f'sample_{sample["sample_index"]:02d}_doc_{part["doc_index"]:02d}.json')
            if outfile.is_file():
                previous = load_json(outfile)
                if previous['messages_sha256'] != part[variant]['messages_sha256']:
                    raise RuntimeError(f'Cache hash collision/changed input: {outfile}')
                continue
            todo.append((sample, part, outfile))
    if max_calls is not None:
        todo = todo[:max_calls]
    print(f'RUN {variant}: samples selected={len(chosen)}, NEW calls={len(todo)}, '
          'historical results are not overwritten')
    if not todo:
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype='auto', device_map='auto', local_files_only=True).eval()
    for count, (sample, part, outfile) in enumerate(todo, 1):
        prompt = part[variant]['messages']
        assert message_hash(prompt) == part[variant]['messages_sha256']
        batch = tok.apply_chat_template(prompt, tokenize=True,
                                        add_generation_prompt=True,
                                        return_dict=True, return_tensors='pt')
        input_tokens = int(batch['input_ids'].shape[1])
        if input_tokens != part[variant]['expected_input_tokens']:
            raise RuntimeError(f'Tokenizer mismatch with preflight: {outfile}')
        cfg = sample['config']
        limit_tokens = cfg.get('input_limit')
        if isinstance(limit_tokens, int) and input_tokens > limit_tokens:
            raise RuntimeError(f'Input over limit: {outfile}')
        max_new_tokens = cfg['max_new_tokens']
        # The model is loaded once. No generation if any provenance check fails.
        batch = {k: v.to(model.device) for k, v in batch.items()}
        start = time.perf_counter()
        with torch.inference_mode():
            outputs = model.generate(**batch, do_sample=False,
                                     max_new_tokens=max_new_tokens,
                                     pad_token_id=tok.eos_token_id)
        elapsed = time.perf_counter() - start
        generated = outputs[0][input_tokens:]
        raw = tok.decode(generated, skip_special_tokens=True).strip()
        checked = validate(raw, part['sentence_ids'])
        result = {
            'variant': variant, 'sample_index': sample['sample_index'],
            'dataset': sample['dataset'], 'question_id': sample['question_id'],
            'round_number': sample['round_number'],
            'doc_index': part['doc_index'], 'document_id': part['document_id'],
            'allowed_sentence_ids': part['sentence_ids'],
            'messages_sha256': part[variant]['messages_sha256'],
            'input_tokens': input_tokens, 'output_tokens': int(generated.shape[0]),
            'elapsed_seconds': round(elapsed, 3), 'raw_output': raw,
            'validation': checked, 'asset_id': sample['asset_id'],
            'config': cfg,
        }
        freeze(outfile, result)
        print(f'[{count}/{len(todo)}] {variant} sample={sample["sample_index"]:02d} '
              f'doc={part["doc_index"]:02d}/{len(sample["parts"]):02d} '
              f'valid={checked["error"] is None} n={len(checked["accepted_ids"] or [])} '
              f'tok={input_tokens}+{result["output_tokens"]} t={elapsed:.1f}s', flush=True)
    print('Done. Results:', OUT / 'results' / variant)


def summary():
    replay, _ = frozen_inputs()
    table = []
    for p in replay:
        idx = p['sample_index']
        file = OUT / 'prepared' / f'sample_{idx:02d}.json'
        if not file.is_file():
            raise RuntimeError(f'Missing prepared case {idx}')
        case = load_json(file)
        a_ids = set(case['baseline_A']['historical_effective_ids'])
        row = {
            'sample_index': idx, 'dataset': case['dataset'],
            'document_count': len(case['parts']),
            'historical_A_ids': sorted(a_ids),
            'A_raw_validation_error': case['baseline_A']['raw_format_validation']['error'],
            'proxy_omitted_document_ids': case['proxy_omitted_document_ids'],
        }
        for variant in ('B', 'C'):
            pieces = []
            for part in case['parts']:
                path = OUT / 'results' / variant / (
                    f'sample_{idx:02d}_doc_{part["doc_index"]:02d}.json')
                if path.exists():
                    r = load_json(path)
                    if r['messages_sha256'] != part[variant]['messages_sha256']:
                        raise RuntimeError(f'Hash changed in result: {path}')
                    if r['allowed_sentence_ids'] != part['sentence_ids']:
                        raise RuntimeError(f'Sentence group changed: {path}')
                    fresh = validate(r['raw_output'], part['sentence_ids'])
                    if fresh != r['validation']:
                        raise RuntimeError(f'Validation changed: {path}')
                    pieces.append(r)
            complete = len(pieces) == len(case['parts'])
            valid = complete and all(x['validation']['error'] is None for x in pieces)
            merged = (sorted({sid for x in pieces
                              for sid in x['validation']['accepted_ids']})
                      if valid else None)
            row[variant] = {
                'completed_groups': len(pieces),
                'total_groups': len(case['parts']),
                'all_groups_strict_valid': valid,
                'invalid_group_count': sum(x['validation']['error'] is not None for x in pieces),
                'invalid_group_reasons': [x['validation']['error'] for x in pieces
                                          if x['validation']['error'] is not None],
                'merged_ids_if_all_valid': merged,
                'added_vs_historical_if_all_valid': (sorted(set(merged)-a_ids) if valid else None),
                'lost_vs_historical_if_all_valid': (sorted(a_ids-set(merged)) if valid else None),
                'input_tokens_observed': sum(x['input_tokens'] for x in pieces),
                'output_tokens_observed': sum(x['output_tokens'] for x in pieces),
                'elapsed_seconds_observed': round(sum(x['elapsed_seconds'] for x in pieces), 3),
            }
        table.append(row)
    complete_b = sum(x['B']['completed_groups'] == x['B']['total_groups'] for x in table)
    complete_c = sum(x['C']['completed_groups'] == x['C']['total_groups'] for x in table)
    valid_b = sum(x['B']['all_groups_strict_valid'] for x in table)
    valid_c = sum(x['C']['all_groups_strict_valid'] for x in table)
    overview = {
        'samples': len(table),
        'completed_cases_B_C': [complete_b, complete_c],
        'strict_valid_cases_B_C': [valid_b, valid_c],
        'total_groups_B_C': [sum(x[v]['completed_groups'] for x in table) for v in ('B','C')],
        'total_added_ids_on_strict_valid_cases_B_C': [
            sum(len(x[v]['added_vs_historical_if_all_valid']) for x in table
                if x[v]['all_groups_strict_valid']) for v in ('B','C')],
        'total_lost_ids_on_strict_valid_cases_B_C': [
            sum(len(x[v]['lost_vs_historical_if_all_valid']) for x in table
                if x[v]['all_groups_strict_valid']) for v in ('B','C')],
        'gold_evidence_recall_available': False,
        'note': 'This is a biased source-proxy wrong-answer subset, not gold key-evidence recall or final answer accuracy.'
    }
    OUT.mkdir(parents=True, exist_ok=True)
    # Summaries are derived snapshots; immutable per-group raw results are not changed.
    outpath = OUT / 'summary_latest.json'
    temp = OUT / 'summary_latest.json.tmp'
    temp.write_text(json.dumps({'overview': overview, 'cases': table},
                               ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    os.replace(temp, outpath)
    print(json.dumps(overview, ensure_ascii=False, indent=2))
    print('Detailed summary:', outpath)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('prepare','run','summary'), required=True)
    ap.add_argument('--variant', choices=('B','C'))
    ap.add_argument('--limit', type=int)
    ap.add_argument('--samples', help='Comma-separated sample indices, e.g. 1,8,22')
    ap.add_argument('--max-calls', type=int)
    a = ap.parse_args()
    if a.phase == 'prepare':
        prepare()
    elif a.phase == 'run':
        if a.variant is None:
            ap.error('--phase run requires --variant B or C')
        run(a.variant, a.limit, a.samples, a.max_calls)
    else:
        summary()

if __name__ == '__main__':
    main()
