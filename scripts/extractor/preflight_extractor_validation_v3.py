#!/usr/bin/env python3
"""CPU-only, read-only provenance and token-budget preflight for frozen Extractor validation set.

No generation, no changes to the original audit or frozen selection files.
Creates immutable derived preflight outputs in a separate directory.
"""
import collections
import copy
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path('/data/wyt/medical_conflict_rag')
SEL = ROOT / 'artifacts/runs/02_research/extractor_validation_20261125_01'
OUT = SEL / 'preflight_v3'
MODEL = ROOT / 'artifacts/models/qwen3_4b_instruct_2507/modelscope_20261030_01'


def sha(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def hash_candidates(raw_bytes):
    """Compute possible *historical* JSONL hashing conventions. Never bypass verification."""
    row_bytes = raw_bytes.rstrip(b'\r\n')
    result = [
        ('line_including_newline', hashlib.sha256(raw_bytes).hexdigest()),
        ('line_without_newline', hashlib.sha256(row_bytes).hexdigest()),
        ('line_stripped_whitespace', hashlib.sha256(raw_bytes.strip()).hexdigest()),
    ]
    obj = json.loads(row_bytes.decode('utf-8-sig'))
    for ensure in (False, True):
        for sorted_keys in (False, True):
            for compact in (False, True):
                kwargs = dict(ensure_ascii=ensure, sort_keys=sorted_keys)
                if compact:
                    kwargs['separators'] = (',', ':')
                representation = json.dumps(obj, **kwargs)
                desc = ('json_ensure_ascii_' + str(ensure).lower()
                        + '_sorted_' + str(sorted_keys).lower()
                        + '_compact_' + str(compact).lower())
                result.append((desc, sha(representation)))
    return result, obj


def load_ref_line(ref):
    if not isinstance(ref, dict) or not isinstance(ref.get('path'), str):
        raise ValueError(f'无效调用引用: {ref!r}')
    path = Path(ref['path'])
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError(f'调用路径不在项目下: {path}')
    idx = int(ref['line'])
    if idx <= 0:
        raise ValueError(f'无效行号: {idx}')
    with path.open('rb') as f:
        for i, raw_bytes in enumerate(f, 1):
            if i != idx:
                continue
            variants, row = hash_candidates(raw_bytes)
            expected = ref.get('row_sha256')
            if not isinstance(expected, str) or len(expected) != 64:
                raise ValueError(f'缺失有效历史 SHA256: {path}:{idx}')
            matches = [mode for mode, value in variants if value == expected]
            if not matches:
                samples = ', '.join(f'{mode}={h[:12]}'
                                    for mode, h in variants[:5])
                raise ValueError(
                    f'来源行所有已知哈希方式均不匹配: {path}:{idx}; '
                    f'历史={expected[:12]}; 当前候选={samples}. '
                    '不允许忽略校验，请先确认日志是否被重写或引用格式。'
                )
            return row, matches[0]
    raise ValueError(f'行号超过文件末尾: {path}:{idx}')


def source_ref(rd, audit):
    # Existing full-case diagnostics use this exact field.
    v = rd.get('judge_actual_call') or {}
    if isinstance(v, dict) and isinstance(v.get('call_ref'), dict):
        return v['call_ref']
    # Fail-safe fallback: only if we can identify the judge for this exact round.
    rnd = rd.get('round')
    possibles = [x.get('call_ref') for x in audit.get('actual_calls', [])
                 if isinstance(x, dict)
                 and str(x.get('role', '')).lower() == 'judge'
                 and str(x.get('round')) == str(rnd)
                 and isinstance(x.get('call_ref'), dict)]
    if len(possibles) == 1:
        return possibles[0]
    raise ValueError(f'找不到唯一 Judge 调用引用: round={rnd}, count={len(possibles)}')


def get_historical_extractor(judge_ref, qid, rd):
    path = Path(judge_ref['path'])
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError('模型调用文件不在项目路径下')
    upper = int(judge_ref['line'])
    register = rd.get('sentence_registry') or []
    expected = {(s['extractor_local_id'], s['candidate_id'], s['quote'])
                for s in register}
    if len(expected) != len(register):
        raise ValueError('sentence_registry 有重复条目')
    candidates = []
    seen_question_calls = 0
    with path.open(encoding='utf-8') as f:
        for lineno, line in enumerate(f, 1):
            if lineno >= upper:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('question_id') != qid or row.get('role') != 'extractor':
                continue
            seen_question_calls += 1
            try:
                msgs = row['messages']
                payload = json.loads(msgs[-1]['content'])
                actual = {(s['id'], s['candidate_id'], s['text'])
                          for s in payload['SENTENCES']}
                if len(actual) == len(payload['SENTENCES']) and actual == expected:
                    candidates.append((lineno, row, payload))
            except (KeyError, TypeError, ValueError):
                continue
    if not candidates:
        raise ValueError(f'未找到与该轮注册句子完全一致的 Extractor 调用；'
                         f'同题早期调用={seen_question_calls}')
    # If repeated identical calls exist, choose closest prior to Judge, but flag this.
    return candidates[-1], len(candidates)


def get_case(item, audit_src):
    line_no = int(item['audit_line'])
    with audit_src.open(encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            if i == line_no:
                s = line.rstrip('\r\n')
                if sha(s) != item['audit_row_sha256']:
                    raise ValueError('Manifest 与 audit 原始行 SHA256 不匹配')
                return json.loads(s)
    raise ValueError('audit 行号失效')


def group_messages(base_messages, payload, doc, sentences, guarded=False):
    p = copy.deepcopy(payload)
    p['SENTENCES'] = copy.deepcopy(sentences)
    meta = p['SOURCE_METADATA']
    for key in ('documents', 'candidate_sources'):
        meta[key] = [x for x in meta[key] if x.get('document_id') == doc]
        if not meta[key]:
            raise ValueError(f'{doc} 的 SOURCE_METADATA.{key} 被过滤为空')
    m = copy.deepcopy(base_messages)
    m[-1]['content'] = json.dumps(p, ensure_ascii=False)
    if guarded:
        allowed = sorted(s['id'] for s in sentences)
        m[0]['content'] += ('\nFor this call, the ONLY valid sentence IDs are: '
                            + json.dumps(allowed)
                            + '. Never return an ID outside this list.')
    return m


def freeze(path, data):
    if path.exists():
        if path.read_text(encoding='utf-8') != data:
            raise ValueError(f'预检产物已存在且不一致，拒绝覆盖: {path}')
    else:
        with path.open('x', encoding='utf-8') as f:
            f.write(data)


def main():
    manifest_path = SEL / 'validation_manifest.jsonl'
    config = json.loads((SEL / 'selection_config.json').read_text(encoding='utf-8'))
    audit_src = Path(config['source_path'])
    if not audit_src.is_absolute():
        audit_src = ROOT / audit_src
    if hashlib.sha256(audit_src.read_bytes()).hexdigest() != config['source_sha256']:
        raise SystemExit('原始 audit 文件与冻结配置 SHA256 不符，停止')
    manifest = [json.loads(line) for line in manifest_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    print('样本数:', len(manifest), '固定 seed:', config['seed'])
    print('加载本地 tokenizer（仅 CPU，不加载模型）...')
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

    def token_count(messages):
        ids = tok.apply_chat_template(messages, tokenize=True,
                                      add_generation_prompt=True)
        return len(ids['input_ids'] if isinstance(ids, dict) else ids)

    successes, failures = [], []
    for item in manifest:
        key = f"{item['sample_index']:02d} {item['dataset']} {item['question_id']}"
        try:
            audit = get_case(item, audit_src)
            if audit.get('question_id') != item['question_id'] or audit.get('dataset') != item['dataset']:
                raise ValueError('审计题目身份与 Manifest 不匹配')
            round_idx = int(item['round_index_zero_based'])
            rd = audit['rounds'][round_idx]
            if str(rd.get('round')) != str(item['round_number']):
                raise ValueError('轮次不匹配')
            judge_ref = source_ref(rd, audit)
            # Verify that the judge reference itself is present and immutable.
            judge_call, judge_hash_mode = load_ref_line(judge_ref)
            if judge_call.get('role') != 'judge':
                raise ValueError('Judge 引用行 role 不是 judge')
            # 历史 model_calls.jsonl 不一定记录 round。
            # 字段存在时严格核对；缺失时由后续同题、
            # 调用顺序和完整 Sentence Registry 匹配验证。
            call_round = judge_call.get('round')
            if call_round is not None:
                if str(call_round) != str(rd.get('round')):
                    raise ValueError(
                        'Judge 引用行 round 与审计轮次不一致'
                    )
            if judge_call.get('question_id') != item['question_id']:
                raise ValueError('Judge 引用定位到了别的题目')
            (lineno, call, payload), duplicate_matches = get_historical_extractor(
                judge_ref, item['question_id'], rd)
            messages = call['messages']
            if messages[0]['role'] != 'system' or messages[-1]['role'] != 'user':
                raise ValueError('历史消息不是预期的 system/user 结构')
            if call.get('do_sample') is not False:
                raise ValueError(f'历史调用非 do_sample=False: {call.get("do_sample")}')
            if call.get('asset_id') != 'qwen3_4b_instruct_2507':
                raise ValueError(f'Extractor 模型与当前基线不一致: {call.get("asset_id")}')
            cfg = call['config']
            registry = rd['sentence_registry']
            mp = {}
            for s in registry:
                cid, doc = s['candidate_id'], s['document_id']
                if cid in mp and mp[cid] != doc:
                    raise ValueError('candidate_id 指向不同 document_id')
                mp[cid] = doc
            for x in payload['SOURCE_METADATA']['candidate_sources']:
                cid, doc = x['candidate_id'], x['document_id']
                if cid in mp and mp[cid] != doc:
                    raise ValueError('metadata 的 document_id 与 registry 不符')
                mp[cid] = doc
            groups = collections.OrderedDict()
            for s in payload['SENTENCES']:
                if s['candidate_id'] not in mp:
                    raise ValueError('无法确定句子归属 document_id')
                groups.setdefault(mp[s['candidate_id']], []).append(s)
            if list(groups) != list(item['selected_document_ids']):
                # Group order can differ, but set and counts must match.
                if set(groups) != set(item['selected_document_ids']):
                    raise ValueError('实际输入文献列表与 Manifest 不一致')
            baseline_hist = sorted(s['extractor_local_id'] for s in registry
                                   if s['retained_this_round'])
            if baseline_hist != sorted(item['historical_retained_ids']):
                raise ValueError('历史已提取证据与 Manifest 不一致')
            t_a = token_count(messages)
            parts = []
            t_b = t_c = 0
            for doc, sentences in groups.items():
                bm = group_messages(messages, payload, doc, sentences)
                cm = group_messages(messages, payload, doc, sentences, guarded=True)
                nb, nc = token_count(bm), token_count(cm)
                t_b += nb
                t_c += nc
                parts.append({'document_id': doc,
                              'sentence_ids': [s['id'] for s in sentences],
                              'B_input_tokens': nb,
                              'C_input_tokens': nc,
                              'B_messages_sha256': sha(json.dumps(bm, ensure_ascii=False, sort_keys=True)),
                              'C_messages_sha256': sha(json.dumps(cm, ensure_ascii=False, sort_keys=True))})
            limit = call['config'].get('input_limit', cfg.get('input_limit'))
            if isinstance(limit, int) and max([t_a] + [d['B_input_tokens'] for d in parts]
                                                 + [d['C_input_tokens'] for d in parts]) > limit:
                raise ValueError(f'模型输入超限: input_limit={limit}, A={t_a}, B/C 最大={max(d["C_input_tokens"] for d in parts)}')
            successes.append({'sample_index': item['sample_index'],
                              'dataset': item['dataset'], 'question_id': item['question_id'],
                              'round_index_zero_based': round_idx,
                              'extractor_call_ref': {'path': str(Path(judge_ref['path'])), 'line': lineno},
                              'judge_call_ref': judge_ref,
                              'judge_ref_sha256_verification_method': judge_hash_mode,
                              'matched_extractor_calls_before_judge': duplicate_matches,
                              'asset_id': call['asset_id'], 'config': cfg,
                              'baseline_A_input_tokens': t_a,
                              'historical_logged_input_tokens': call.get('input_tokens'),
                              'B_input_tokens_total': t_b,
                              'C_input_tokens_total': t_c,
                              'document_groups': parts,
                              'A_messages_sha256': sha(json.dumps(messages, ensure_ascii=False, sort_keys=True))})
            print(f"OK {item['sample_index']:02d} {item['dataset']:17s} docs={len(parts):2d} "
                  f"tokens A/B/C={t_a}/{t_b}/{t_c}")
        except Exception as e:
            failures.append({'sample_index': item['sample_index'], 'dataset': item['dataset'],
                             'question_id': item['question_id'], 'error': f'{type(e).__name__}: {e}'})
            print(f"FAIL {key}: {type(e).__name__}: {e}")

    result = {'samples': len(manifest), 'replayable': len(successes),
              'failures': failures,
              'calls_A_B_C_if_rerun_all': [len(successes), sum(len(x['document_groups']) for x in successes),
                                          sum(len(x['document_groups']) for x in successes)],
              'total_input_tokens_A_B_C': [sum(x['baseline_A_input_tokens'] for x in successes),
                                            sum(x['B_input_tokens_total'] for x in successes),
                                            sum(x['C_input_tokens_total'] for x in successes)]}
    print('\n===== 预检结果 =====')
    print('可重放:', result['replayable'], '/', result['samples'])
    print('A/B/C 需要调用次数:', result['calls_A_B_C_if_rerun_all'])
    print('A/B/C 累计输入 token:', result['total_input_tokens_A_B_C'])
    print('错误数:', len(failures))
    if failures:
        print('先修复失败项，不要启动批量模型评测。')
    else:
        print('全部预检通过：可继续 A/B/C 评测。')
    OUT.mkdir(parents=True, exist_ok=True)
    freeze(OUT / 'preflight_report.json', json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    freeze(OUT / 'replay_manifest.jsonl', ''.join(json.dumps(x, ensure_ascii=False, sort_keys=True) + '\n' for x in successes))
    print('输出:', OUT)


if __name__ == '__main__':
    main()
