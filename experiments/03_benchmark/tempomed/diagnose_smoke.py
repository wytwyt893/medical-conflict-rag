#!/usr/bin/env python3
"""用已完成记录检查错题、重复循环与成本；不调用模型，不修改原结果。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.data import fingerprint, read_rows
from medical_conflict_rag.paths import resolve_data_path
from medical_conflict_rag.adapters import build_query
from medical_conflict_rag.contracts import GapItem, IdentityError


def local(value):
    path = resolve_data_path(value, ROOT)
    path.relative_to(ROOT)
    return path


def check_gap_transport(run, indices=()):
    """只读实际相邻轮次，比较两种查询文本；不检索、不读标签、不模拟新答案。"""
    manifest_path = run / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if (json.loads((run / 'status.json').read_text())['state'] != 'completed'
            or manifest['config']['loop'].get('query_mode', 'legacy_keywords') != 'legacy_keywords'):
        raise ValueError('需要已完成的旧查询模式结果作为对照')
    ids = set(manifest['question_ids']); reused = set(manifest['reused_question_ids'])
    questions_path = local(manifest['config']['prepared_data']) / 'inputs/questions.jsonl'
    questions = {r['question_id']: r['question'] for r in read_rows(questions_path) if r['question_id'] in ids}
    if set(questions) != ids or not reused <= ids:
        raise IdentityError('历史题目与只读输入不一致')
    files = {manifest_path: fingerprint(manifest_path), questions_path: fingerprint(questions_path)}
    # 只读BGE分词文件计算长度，不加载编码器权重或调用GPU。
    from tokenizers import Tokenizer
    settings = tomllib.loads((ROOT / 'configs/local.toml').read_text())
    tokenizer_dir = Path(settings['models']['bge_m3'])
    if not tokenizer_dir.is_absolute(): tokenizer_dir = ROOT / tokenizer_dir
    tokenizer_path = tokenizer_dir / 'tokenizer.json'
    files[tokenizer_path] = fingerprint(tokenizer_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation(); tokenizer.no_padding()
    token_limit = manifest['config']['retrieval']['max_length']
    previous, counts, examples = {}, Counter(), []
    paths = [(local(manifest['resume']['source_run']), reused), (run, ids - reused)]
    for folder, allowed in paths:
        for gpu in manifest['config']['physical_gpus']:
            path = folder / f'gpu{gpu}/traces.jsonl'
            files[path] = fingerprint(path)
            if folder != run and files[path] != manifest['resume']['files'][str(path.relative_to(ROOT))]:
                raise IdentityError('复用的历史Trace已变化')
            with path.open() as stream:
                for line in stream:
                    trace = json.loads(line); qid = trace['question_id']
                    if qid not in allowed: continue
                    old_turn, gaps = previous.get(qid, (0, ()))
                    if trace['turn'] != old_turn + 1:
                        raise IdentityError('历史轮次不连续或重复')
                    question = questions[qid]
                    legacy = build_query(question, gaps)
                    if legacy != trace['retrieval_query']:
                        raise IdentityError('旧查询无法逐字复现')
                    detailed = build_query(question, gaps, mode='full_gap_v1')
                    if not detailed.startswith(question):
                        raise IdentityError('原问题发生变化')
                    length = len(tokenizer.encode(detailed).ids)
                    counts['max_new_query_bge_tokens'] = max(counts['max_new_query_bge_tokens'], length)
                    counts['queries_over_bge_limit'] += length > token_limit
                    for gap in gaps:
                        if any(value not in detailed for value in (gap.target, gap.slot, gap.description)):
                            raise IdentityError('新查询丢失Gap语义字段')
                        counts['gap_items'] += 1
                        counts['legacy_descriptions_missing'] += bool(gap.description.strip()
                            and gap.description not in legacy)
                    counts['recorded_turns'] += 1
                    counts['additional_turns'] += old_turn > 0
                    counts['changed_queries'] += detailed != legacy
                    idx = int(qid.rsplit(':idx:', 1)[-1].split(':')[0])
                    if idx in indices and old_turn == 1:
                        examples.append({'idx': idx, 'turn': trace['turn'],
                            'legacy_appendix': legacy[len(question):],
                            'detailed_appendix': detailed[len(question):]})
                    previous[qid] = trace['turn'], tuple(GapItem(**g) for g in trace['gap_items'] or [])
    if set(previous) != ids or any(fingerprint(path) != before for path, before in files.items()):
        raise IdentityError('题目未覆盖或检查期间输入发生变化')
    assert 'torch' not in sys.modules and 'transformers' not in sys.modules
    return {'questions': len(ids), **counts, 'examples': examples}


def source_path_category(retrieved, selected, final):
    """只定位构题文献经过了哪一环节；没有gold段落，不能直接判定该模型出错。"""
    if not retrieved: return 'paired_current_not_retrieved'
    if not selected: return 'paired_current_retrieved_not_selected'
    if not final: return 'paired_current_selected_not_in_final_memory'
    return 'paired_current_in_final_memory'


def inspect_sharded(run):
    """复用逐题查看器检查完整分卡结果；只在模型运行后读取标签。默认不写新文件。"""
    entry = ROOT / 'experiments/01_baseline/07_acceptance_and_replay/view_pipeline_run.py'
    spec = importlib.util.spec_from_file_location('diagnosis_saved_view', entry)
    viewer = importlib.util.module_from_spec(spec); spec.loader.exec_module(viewer)
    view = viewer.build_view(run)
    manifest = json.loads((run / 'manifest.json').read_text())
    labels_path = local(manifest['config']['prepared_data']) / 'evaluation/labels.jsonl'
    before = fingerprint(labels_path)
    ids = {c['prediction']['question_id'] for c in view['cases']}
    labels = {r['question_id']: r for r in read_rows(labels_path) if r['question_id'] in ids}
    if set(labels) != ids: raise ValueError('独立标签与结果题单不一致')
    counts, by_status, by_stop, choices, costs = Counter(), defaultdict(Counter), defaultdict(Counter), Counter(), defaultdict(Counter)
    repeated, repeats_by_status, no_new, repeats_seconds = 0, Counter(), Counter(), 0.0
    cases = []
    for case in view['cases']:
        p = case['prediction']; qid = p['question_id']; label = labels[qid]
        value = (p['answer'] or {}).get('answer')
        if value not in ('A', 'B', 'C', 'D', 'E'): status = 'invalid'
        elif value == 'E': status = 'unknown'
        else: status = 'correct' if value == label['correct_display_option'] else 'incorrect'
        counts[status] += 1; by_stop[p['stop_reason']][status] += 1
        if status == 'incorrect': choices[label['display_to_original'][value]] += 1
        current, prior = 'pubmed:' + label['current_source_pmid'], 'pubmed:' + label['prior_source_pmid']
        retrieved, selected, known = set(), set(), {}
        previous, seen_evidence, summaries, repeat_turns = None, set(), [], []
        for turn in case['turns']:
            t, calls = turn['trace'], turn['calls']
            hits = {h['candidate']['candidate_id']: h for h in t['retrieval_hits']}
            known.update(hits)
            retrieved.update(h['candidate']['source']['document_id'] for h in hits.values())
            selected_ids = t['setr_selected_ids'] or []
            selected.update(known[k]['candidate']['source']['document_id'] for k in selected_ids)
            evidence = t['judge_evidence_view'] or []
            visible = {e['evidence_id'] for e in evidence}
            signature = (t['retrieval_query'], list(hits), selected_ids, evidence, t['gap_items'])
            same = previous is not None and signature == previous
            absent = previous is not None and not (visible - seen_evidence)
            if absent: no_new[status] += 1
            seconds = sum(c['elapsed_seconds'] for c in calls.values())
            for role, c in calls.items():
                costs[role]['calls'] += 1; costs[role]['seconds'] += c['elapsed_seconds']
                costs[role]['input_tokens'] += c.get('input_tokens', 0)
                costs[role]['output_tokens'] += c.get('output_tokens', 0)
            if same:
                repeated += 1; repeats_by_status[status] += 1; repeats_seconds += seconds; repeat_turns.append(t['turn'])
            summaries.append({'turn':t['turn'], 'retrieved_current_ranks':[
                h['rank'] for h in hits.values() if h['candidate']['source']['document_id'] == current],
                'selected_current_count':sum(known[k]['candidate']['source']['document_id'] == current for k in selected_ids),
                'extracted_evidence':len(t['extracted_evidence'] or []), 'visible_evidence':len(evidence),
                'visible_current_evidence':sum(e['source']['document_id'] == current for e in evidence),
                'sufficient':t['sufficiency'], 'gap_items':t['gap_items'],
                'no_new_evidence':absent, 'repeated_state':same})
            seen_evidence.update(visible); previous = signature
        final = {e['source']['document_id'] for e in p['final_evidence'] or []}
        path = source_path_category(current in retrieved, current in selected, current in final)
        by_status[status][path] += 1
        source_mix = ('both' if current in final and prior in final else 'current_only' if current in final
                      else 'prior_only' if prior in final else 'neither')
        by_status[status]['final_' + source_mix] += 1
        cases.append({'idx':label['official_idx'], 'question_id':qid, 'status':status,
            'answer':value, 'stop_reason':p['stop_reason'], 'source_path':path, 'source_mix':source_mix,
            'repeat_turns':repeat_turns, 'turns':summaries})
    if fingerprint(labels_path) != before: raise ValueError('检查期间标签发生变化')
    assert 'torch' not in sys.modules and 'transformers' not in sys.modules
    return {'status':'completed_offline_diagnostics', 'source_run':str(run.relative_to(ROOT)),
        'accuracy_unchanged':counts['correct']/len(cases), 'counts':dict(counts),
        'paired_source_paths_by_status':{k:dict(v) for k,v in by_status.items()},
        'stops_by_status':{k:dict(v) for k,v in by_stop.items()}, 'incorrect_original_choices':dict(choices),
        'repeated_state_turns':repeated, 'repeated_turns_by_status':dict(repeats_by_status),
        'repeated_state_generation_seconds':repeats_seconds,
        'additional_turns_without_new_evidence_by_status':dict(no_new),
        'role_costs':{k:dict(v) for k,v in costs.items()}, 'verification':view['verification'],
        'evaluation_labels_read_for_posthoc_analysis_only':True, 'gold_passage_mapping_available':False,
        'clinical_judgments_generated':False, 'causal_improvement_verified':False, 'cases':cases}


def print_summary(report, indices=()):
    """常规结果直接打印；不再为聊天汇报创建JSON总结。"""
    print(f"CPU错题检查：ACC={report['accuracy_unchanged']:.2%}，原始结果不变。")
    if 'counts' not in report:
        print('错题idx：', report['incorrect_ids']); return
    print('题目结果：', report['counts'])
    labels = [('paired_current_not_retrieved','构题新版文献未召回'),
              ('paired_current_retrieved_not_selected','文献召回但未被SetR选中'),
              ('paired_current_selected_not_in_final_memory','文献被选中但最终无其摘录'),
              ('paired_current_in_final_memory','最终已有该文献摘录，仍需检查内容与推理')]
    print('错题中的来源路径（文章级线索，不是模型错误定论）：')
    for key, name in labels: print(f"  {name}: {report['paired_source_paths_by_status'].get('incorrect',{}).get(key,0)}")
    print('停止原因与答题结果：',report['stops_by_status'])
    print('重复状态轮数：', report['repeated_state_turns'], '；逐状态：', report['repeated_turns_by_status'])
    for c in report['cases']:
        if c['idx'] in indices:
            print(f"idx={c['idx']} answer={c['answer']} status={c['status']} stop={c['stop_reason']} source_path={c['source_path']}")
            for t in c['turns']:
                print(f"  轮{t['turn']}：新版召回rank={t['retrieved_current_ranks']}，选中{t['selected_current_count']}块，新证据{t['extracted_evidence']}句，可见{t['visible_evidence']}句/新版{t['visible_current_evidence']}句，充分={t['sufficient']}，重复={t['repeated_state']}")


def inspect(run):
    if 'shards' in json.loads((run / 'manifest.json').read_text()):
        return inspect_sharded(run)
    names = ['manifest.json', 'status.json', 'result.json', 'metrics.json',
             'predictions.jsonl', 'traces.jsonl', 'model_calls.jsonl']
    before = {n: fingerprint(run / n) for n in names}
    manifest, status, result, metrics = [json.loads((run / n).read_text()) for n in names[:4]]
    if status['state'] != 'completed':
        raise ValueError('只检查已完成的运行，不读取正在写入的结果')
    predictions, traces, calls = [read_rows(run / n) for n in names[4:]]
    labels_path = local(manifest['config']['prepared_data']) / 'evaluation/labels.jsonl'
    label_hash = fingerprint(labels_path)
    labels = {r['question_id']: r for r in read_rows(labels_path)}
    scored = {r['question_id']: r for r in metrics['details']}
    if [p['question_id'] for p in predictions] != manifest['question_ids']:
        raise ValueError('题目遗漏或顺序改变')
    grouped, role_calls = defaultdict(list), defaultdict(list)
    for trace in traces: grouped[trace['question_id']].append(trace)
    for call in calls: role_calls[call['role']].append(call)
    cases, repeated_seconds = [], 0.0
    for prediction in predictions:
        qid = prediction['question_id']; label = labels[qid]; turns = grouped[qid]
        current, prior = 'pubmed:' + label['current_source_pmid'], 'pubmed:' + label['prior_source_pmid']
        previous, seen_hits, seen_evidence = None, set(), set()
        summaries = []
        for trace in turns:
            ids = [h['candidate']['candidate_id'] for h in trace['retrieval_hits']]
            candidates = {h['candidate']['candidate_id']: h['candidate'] for h in trace['retrieval_hits']}
            evidence = trace['judge_evidence_view']
            visible = [e['evidence_id'] for e in evidence]
            selected = trace['setr_selected_ids']
            source_counts = lambda docs: dict(Counter('current' if d == current else 'prior' if d == prior else 'other' for d in docs))
            same_query = previous is not None and trace['retrieval_query'] == previous['retrieval_query']
            same_hits = previous is not None and ids == [h['candidate']['candidate_id'] for h in previous['retrieval_hits']]
            same_working = previous is not None and selected == previous['setr_selected_ids']
            same_evidence = previous is not None and evidence == previous['judge_evidence_view']
            same_gap = previous is not None and trace['gap_items'] == previous['gap_items']
            no_new = not (set(visible) - seen_evidence)
            repeated = bool(same_query and same_hits and same_working and same_evidence and same_gap)
            summaries.append({'turn': trace['turn'], 'retrieval_query': trace['retrieval_query'],
                'new_retrieved_ids': len(set(ids) - seen_hits), 'new_evidence_ids': len(set(visible) - seen_evidence),
                'same_query_as_previous': same_query, 'same_ordered_hits_as_previous': same_hits,
                'same_selected_order_as_previous': same_working, 'same_evidence_view_as_previous': same_evidence,
                'same_gap_as_previous': same_gap, 'repeated_state': repeated,
                'no_new_evidence_after_first_turn': bool(previous is not None and no_new),
                'retrieval_source_roles_evaluation_only': source_counts(candidates[i]['source']['document_id'] for i in ids),
                'selection_source_roles_evaluation_only': source_counts(candidates[i]['source']['document_id'] for i in selected),
                'visible_source_roles_evaluation_only': source_counts(e['source']['document_id'] for e in evidence),
                'selected_candidate_ids': selected, 'gap_items': trace['gap_items'],
                'visible_evidence_count': len(evidence), 'sufficient': trace['sufficiency']})
            seen_hits.update(ids); seen_evidence.update(visible); previous = trace
        qcalls = [c for c in calls if c['question_id'] == qid]
        cursor = 0
        for trace, summary in zip(turns, summaries):
            turn_calls = []
            for role in ('setr', 'extractor', 'judge', 'reasoner'):
                if trace.get(role + '_raw') is None: continue
                call = qcalls[cursor]; cursor += 1
                if call['role'] != role or call['raw'] != trace[role + '_raw']:
                    raise ValueError('调用与轮次不对应')
                turn_calls.append(call)
            summary['generation_seconds'] = sum(c['elapsed_seconds'] for c in turn_calls)
            if summary['repeated_state']: repeated_seconds += summary['generation_seconds']
        if cursor != len(qcalls): raise ValueError('存在未对应调用')
        final = {e['evidence_id']: e for e in prediction['final_evidence']}
        citations = [final[i] for i in prediction['answer']['citation_ids']]
        cases.append({'question_id': qid, 'idx': label['official_idx'], 'question': prediction['question'],
            'score': scored[qid], 'stop_reason': prediction['stop_reason'], 'turns': summaries,
            'final_evidence': prediction['final_evidence'],
            'cited_source_roles_evaluation_only': source_counts(e['source']['document_id'] for e in citations),
            'official_explanation_as_released': label['explanation_as_released'],
            'source_pair_evaluation_only': {'current': current, 'prior': prior},
            'independent_source_pair_is_not_gold_passage_mapping': True})
    repeated = [t for c in cases for t in c['turns'] if t['repeated_state']]
    role_costs = {r: {'calls': len(v), 'seconds': sum(c['elapsed_seconds'] for c in v),
        'input_tokens': sum(c['input_tokens'] for c in v), 'output_tokens': sum(c['output_tokens'] for c in v),
        'max_output_tokens': max(c['output_tokens'] for c in v),
        'finish_reasons': dict(Counter(c['raw']['finish_reason'] for c in v))} for r, v in role_calls.items()}
    if before != {n: fingerprint(run / n) for n in names} or fingerprint(labels_path) != label_hash:
        raise ValueError('检查期间原始记录或标签发生变化')
    assert 'torch' not in sys.modules and 'transformers' not in sys.modules
    return {'status': 'completed_offline_diagnostics', 'source_run': str(run.relative_to(ROOT)),
        'accuracy_unchanged': metrics['accuracy'], 'incorrect_ids': [c['idx'] for c in cases if c['score']['status'] == 'incorrect'],
        'max_turn_ids': [c['idx'] for c in cases if c['stop_reason'] == 'max_turns'],
        'repeated_state_turns': len(repeated),
        'repeated_state_question_ids': [c['idx'] for c in cases if any(t['repeated_state'] for t in c['turns'])],
        'repeated_state_generation_seconds': repeated_seconds,
        'additional_turns_without_new_evidence': sum(t['no_new_evidence_after_first_turn'] for c in cases for t in c['turns']),
        'additional_turns': len(traces) - len(cases), 'role_costs': role_costs,
        'run_elapsed_seconds': result['elapsed_seconds'], 'source_fingerprints': before,
        'evaluation_labels_read_for_posthoc_analysis_only': True,
        'original_outputs_unchanged': True, 'new_model_predictions_generated': False,
        'gpu_used': False, 'model_weights_loaded': False, 'clinical_judgments_generated': False,
        'causal_improvement_verified': False, 'cases': cases}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True)
    parser.add_argument('--output', help='仅显式要求保存旧格式时使用；默认只打印')
    parser.add_argument('--indices', nargs='*', type=int, default=[], help='额外打印这些官方idx的逐轮摘要')
    parser.add_argument('--check-gap-transport', action='store_true', help='仅检查实际相邻轮次的Gap传递，不加载模型或写文件')
    args = parser.parse_args()
    run = local(args.source_run); run.relative_to(ROOT / 'artifacts/runs')
    if args.check_gap_transport:
        if args.output: parser.error('Gap传递检查只打印，不写结果文件')
        report = check_gap_transport(run, args.indices)
        print('CPU Gap传递检查：', {k: v for k, v in report.items() if k != 'examples'})
        for example in report['examples']:
            print(f"idx={example['idx']} 第{example['turn']}轮；原问题保持不变")
            print('旧补充查询：' + example['legacy_appendix'])
            print('新补充查询：' + example['detailed_appendix'])
        print('仅验证文本完整传递；未读标签、检索或生成新答案，不表示召回率/ACC提升。')
        raise SystemExit(0)
    report = inspect(run)
    if args.output:
        output = local(args.output); output.relative_to(ROOT / 'artifacts/runs/03_benchmark/tempomed')
        if output.exists(): raise FileExistsError('不覆盖已有检查结果')
        output.mkdir(parents=True)
        (output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print_summary(report, args.indices)
