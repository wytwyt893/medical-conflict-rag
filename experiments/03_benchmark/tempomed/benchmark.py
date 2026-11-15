#!/usr/bin/env python3
"""TempoMed：prepare准备选项，check检查数据，simulate跑CPU模拟，score独立计分。"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / 'experiments/03_benchmark/common'))
from medical_conflict_rag.paths import resolve_data_path
from medical_conflict_rag.contracts import Candidate, IdentityError, LoopConfig, RawOutput, RetrievalHit, SourceRef
from medical_conflict_rag.data import Question, fingerprint, read_rows, _write_json, _write_rows
from medical_conflict_rag.generation import GenerationConfig
from medical_conflict_rag.model_ports import QwenRoles, SetRSelector
from medical_conflict_rag.pipeline import run_simulation
from audit_evidence_benchmarks import sequence_json
from prepare_tempomed_context import resolve_evidence

CONFIG = ROOT / 'experiments/03_benchmark/tempomed/tempomed_evaluation.toml'
LETTERS = tuple('ABCDE')
VARIANTS = ('original', 'shuffle_1', 'shuffle_2')


def local(value, parent=None):
    p = resolve_data_path(value, ROOT)
    if not p.is_relative_to(parent or ROOT):
        raise ValueError('路径必须位于规定的工程目录内')
    return p


def row_stream(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def permutations_for(question_id, seeds=(17, 29)):
    """由问题ID和固定种子选排列，不读取正确答案，不受文件行序影响。"""
    used = [tuple('ABCD')]
    for seed in seeds:
        choices = [p for p in itertools.permutations('ABCD') if p not in used]
        digest = hashlib.sha256(f'{question_id}:{seed}:permutation-v1'.encode()).digest()
        used.append(choices[int.from_bytes(digest, 'big') % len(choices)])
    return [dict(zip(LETTERS, (*p, 'E'))) for p in used]


def question_view(row, original_id, variant, mapping):
    text = row['Question'] + '\n\nOptions:\n' + '\n'.join(
        f'{display}. {row["Answer"]["Choice_" + mapping[display]]}' for display in LETTERS)
    return asdict(Question(original_id + ':view:' + variant, text, 'en'))


def verify_files(directory):
    """只对照当前数据文件；原始生成代码的旧路径保存在迁移记录中。"""
    manifest = json.loads((directory / 'manifest.json').read_text())
    for rel, expected in manifest['outputs'].items():
        p = local(directory / rel)
        if fingerprint(p) != expected:
            raise IdentityError('数据文件改变：' + rel)
    return manifest


def load_candidate(row):
    if set(row) != {'candidate_id', 'text', 'source', 'structure_refs', 'embedding_text'}:
        raise IdentityError('候选包含未约定的字段')
    source = dict(row['source']); source['section_path'] = tuple(source['section_path'])
    if row['embedding_text'] != row['text']:
        raise IdentityError('编码文本与候选正文不一致')
    return Candidate(row['candidate_id'], row['text'], SourceRef(**source), row['structure_refs'])


def prepare(output, config=CONFIG):
    cfg = tomllib.loads(config.read_text())
    if cfg['gpu_approved'] or cfg['training_approved']:
        raise ValueError('数据准备不能携带用卡或训练授权')
    base = local(cfg['inputs']['prepared_candidate'])
    upstream = local(cfg['inputs']['source_preparation'])
    verify_files(base); verify_files(upstream)
    raw = ROOT / 'artifacts/data/raw/tempomed/github' / cfg['inputs']['official_revision'] / 'questions_2026_relaxed_4_option_augmented_verified.jsonl'
    inputs = {str(p.relative_to(ROOT)): fingerprint(p) for p in
              [config, Path(__file__).resolve(), raw, base / 'manifest.json', upstream / 'manifest.json']}
    original_questions = read_rows(base / 'inputs/questions.jsonl')
    original_labels = {r['question_id']: r for r in read_rows(base / 'evaluation/labels.jsonl')}
    original_rows = sequence_json(raw)
    if len(original_rows) != len(original_questions) or len(original_labels) != 721:
        raise IdentityError('原题数量或身份不一致')
    questions, labels, smoke_ids = [], [], []
    for row, original in zip(original_rows, original_questions):
        qid = original['question_id']
        if qid != f'tempomed:{cfg["inputs"]["official_revision"]}:idx:{row["idx"]}':
            raise IdentityError('原题顺序或ID改变')
        mappings = permutations_for(qid, cfg['options']['shuffle_seeds'])
        for variant, mapping in zip(VARIANTS, mappings):
            question = question_view(row, qid, variant, mapping)
            if variant == 'original' and question['question'] != original['question']:
                raise IdentityError('原题正文被改写')
            questions.append(question)
            labels.append({**original_labels[qid], 'question_id': question['question_id'],
                'original_question_id': qid, 'variant': variant,
                'display_to_original': mapping,
                'correct_display_option': next(k for k, v in mapping.items()
                                               if v == original_labels[qid]['correct_original_option'])})
            if variant == 'shuffle_1': smoke_ids.append(question['question_id'])
    if output.exists(): raise FileExistsError('使用新的数据版本，不能覆盖旧目录')
    for name in ['inputs', 'evaluation', 'review']:(output / name).mkdir(parents=True)
    # 共享同一份固定语料，不复制大文件，也不为每题限定两篇文献。
    import os
    (output / 'inputs/corpus.jsonl').symlink_to(os.path.relpath(base / 'inputs/corpus.jsonl', output / 'inputs'))
    _write_rows(output / 'inputs/questions.jsonl', questions)
    _write_rows(output / 'evaluation/labels.jsonl', labels)
    shutil.copyfile(base / 'evaluation/source_component_candidates.jsonl', output / 'evaluation/source_component_candidates.jsonl')
    _write_json(output / 'evaluation/smoke.json', {'selection': 'original_file_order_no_gold_or_source_pair_selection',
        'variant': 'shuffle_1', 'pilot_ids': smoke_ids[:1], 'smoke_ids': smoke_ids[:10],
        'official_split': False, 'used_for_training': False})
    shutil.copyfile(upstream / 'audit/question_quality.jsonl', output / 'review/question_quality.jsonl')
    for rel, expected in inputs.items():
        if fingerprint(ROOT / rel) != expected: raise IdentityError('准备期间输入改变：' + rel)
    manifest = {'schema': 'tempomed_mcq_v1', 'status': 'cpu_inputs_ready_real_models_not_run',
        'inputs': inputs, 'config': cfg, 'source_context': str(base.relative_to(ROOT)),
        'source_preparation': str(upstream.relative_to(ROOT)), 'questions': 721, 'answer_instances': 2163,
        'corpus_chunks': 35906, 'documents': 557, 'global_corpus': True,
        'shuffle_algorithm': cfg['options']['shuffle_algorithm'], 'shuffle_seeds': cfg['options']['shuffle_seeds'],
        'gpu_approved': False, 'gpu_used': False, 'models_loaded': False, 'index_created': False,
        'clinical_labels_modified': False, 'outputs': {str(p.relative_to(output)): fingerprint(p)
          for p in output.rglob('*') if p.is_file()}, 'real_model_runner_ready': False}
    _write_json(output / 'manifest.json', manifest)
    return check(output)


def check(directory):
    m = verify_files(directory)
    if m['schema'] != 'tempomed_mcq_v1': raise IdentityError('不是本次MCQ数据版本')
    base = local(m['source_context']); original_manifest = verify_files(base)
    if m['outputs']['inputs/corpus.jsonl'] != original_manifest['outputs']['inputs/corpus.jsonl']:
        raise IdentityError('MCQ版本没有使用同一份固定语料')
    base_labels = {r['question_id']: r for r in read_rows(base / 'evaluation/labels.jsonl')}
    questions = read_rows(directory / 'inputs/questions.jsonl')
    labels = read_rows(directory / 'evaluation/labels.jsonl')
    if len(questions) != 2163 or len(labels) != 2163: raise IdentityError('必须保留2163个答题实例')
    if len({r['question_id'] for r in questions}) != len(questions): raise IdentityError('问题ID重复')
    cfg = m['config']; raw = ROOT / 'artifacts/data/raw/tempomed' / cfg['inputs']['official_revision'] / 'questions_2026_relaxed_4_option_augmented_verified.jsonl'
    raw_rows = {r['idx']: r for r in sequence_json(raw)}
    by_original = {}; distribution = {v: Counter() for v in VARIANTS}
    for q, label in zip(questions, labels):
        if set(q) != {'question_id', 'question', 'language'} or q['question_id'] != label['question_id']:
            raise IdentityError('问题中混入评测字段，或问题/标签没有对应')
        mapping = label['display_to_original']; row = raw_rows[label['official_idx']]
        source_label = base_labels[label['original_question_id']]
        if any(label.get(key) != value for key, value in source_label.items() if key != 'question_id'):
            raise IdentityError('原始评测标签、解释或来源字段被改写')
        if (set(mapping) != set(LETTERS) or set(mapping.values()) != set(LETTERS) or mapping['E'] != 'E'
                or label['correct_original_option'] != row['Answer']['Correct']):
            raise IdentityError('选项内容或原答案改变')
        expected = question_view(row, label['original_question_id'], label['variant'], mapping)
        if q != expected or mapping[label['correct_display_option']] != label['correct_original_option']:
            raise IdentityError('显示选项与原始正确内容没有对齐')
        by_original.setdefault(label['original_question_id'], []).append(mapping)
        distribution[label['variant']][label['correct_display_option']] += 1
    for qid, mappings in by_original.items():
        if mappings != permutations_for(qid, cfg['options']['shuffle_seeds']):
            raise IdentityError('固定排列改变')
    if len(by_original) != 721: raise IdentityError('原题丢失')
    ids, docs = set(), set()
    for row in row_stream(directory / 'inputs/corpus.jsonl'):
        candidate = load_candidate(row)
        if candidate.candidate_id in ids: raise IdentityError('候选ID重复')
        ids.add(candidate.candidate_id); docs.add(candidate.source.document_id)
    if len(ids) != 35906 or len(docs) != 557: raise IdentityError('语料数量改变')
    smoke = json.loads((directory / 'evaluation/smoke.json').read_text())
    allowed = {q['question_id'] for q in questions}
    if (len(smoke['smoke_ids']) != 10 or smoke['pilot_ids'] != smoke['smoke_ids'][:1]
            or not set(smoke['smoke_ids']) <= allowed): raise IdentityError('Smoke名单不一致')
    return {'status': 'passed', 'original_questions': 721, 'answer_instances': 2163,
        'variant_counts': {v: sum(distribution[v].values()) for v in VARIANTS},
        'gold_display_distribution_evaluation_only': {v: dict(c) for v, c in distribution.items()},
        'documents': len(docs), 'chunks': len(ids), 'smoke_instances': 10,
        'question_fields': ['question_id', 'question', 'language'], 'clinical_labels_modified': False,
        'model_weights_loaded': False, 'gpu_used': False, 'index_created': False}


def score_rows(labels, predictions, simulation=False):
    expected = {r['question_id']: r for r in labels}
    if len(expected) != len(labels) or not labels: raise IdentityError('评分题目ID重复或为空')
    got = {}
    for row in predictions:
        qid = row['question_id']
        if qid not in expected or qid in got: raise IdentityError('预测包含额外题目或重复ID')
        if row.get('mode') == 'cpu_simulation' and not simulation:
            raise ValueError('CPU模拟不能作为真实模型成绩')
        got[qid] = row
    counts, variants, details = Counter(), {}, []
    for qid, label in expected.items():
        row = got.get(qid); answer = row.get('answer') if row else None
        value = answer.get('answer') if isinstance(answer, dict) else answer
        if row is None: status = 'missing'
        elif type(value) is not str or value.strip() not in LETTERS: status = 'invalid'
        elif value.strip() == 'E': status = 'unknown'
        else: status = 'correct' if value.strip() == label['correct_display_option'] else 'incorrect'
        counts[status] += 1
        variants.setdefault(label['variant'], Counter())[status] += 1
        details.append({'question_id': qid, 'variant': label['variant'], 'status': status,
                        'predicted_display_option': value, 'correct_display_option': label['correct_display_option']})
    accuracy = counts['correct'] / len(expected)
    return {'scope': 'cpu_simulation_not_model_accuracy' if simulation else 'fixed_corpus_mcq_adaptation',
        'denominator': len(expected), 'counts': dict(counts),
        'accuracy': None if simulation else accuracy,
        'simulation_check_accuracy': accuracy if simulation else None,
        'per_variant': {v: {'denominator': sum(c.values()), 'counts': dict(c),
                         'accuracy': None if simulation else c['correct'] / sum(c.values())}
                        for v, c in variants.items()},
        'medical_support_evaluated': False, 'details': details}


class McqRoles(QwenRoles):
    """只补MCQ回答格式，SetR/提取/充分性提示和循环维持原实现。"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.answer_system_prompt += ('\nThis task is a multiple-choice question. The answer field must be '
            'exactly one displayed uppercase letter A, B, C, D or E. Keep citation_ids. '
            'E is the displayed I-do-not-know option. Do not output an original option identity.')


class FixtureBackend:
    """仅为接口返回写死的输出；不读gold，不产生医学判断。"""
    def __init__(self): self.turn = 0; self.calls = []

    def generate(self, messages, *, role, config):
        payload = json.loads(messages[-1]['content']) if role != 'setr' else None
        if role == 'setr':
            self.turn += 1
            value = '### Final Selection: ' + ('[3][1]' if self.turn == 1 else '[1][4]')
        elif role == 'extractor':
            seen, ids = set(), []
            for row in payload['SENTENCES']:
                if row['candidate_id'] not in seen:
                    seen.add(row['candidate_id']); ids.append(row['id'])
            value = json.dumps({'evidence_global_ids': ids})
        elif role == 'judge':
            value = json.dumps({'sufficient': self.turn > 1, 'gap_items': [] if self.turn > 1 else
                [{'category': 'other', 'target': 'CPU fixture', 'slot': 'second_retrieval',
                  'description': 'Scripted branch check; no clinical interpretation.'}]})
        else:
            value = json.dumps({'answer': 'E', 'citation_ids': [r['evidence_id'] for r in payload['EVIDENCE'][:1]]})
        raw = RawOutput(value)
        self.calls.append({'role': role, 'messages': messages, 'raw': asdict(raw),
                           'mode': 'cpu_simulation', 'model_weights_loaded': False})
        return raw


def evidence_sources(candidate, evidence, cache):
    refs = candidate.structure_refs; key = refs['source_path']
    if key not in cache:
        path = local(key)
        if fingerprint(path)['sha256'] != refs['source_sha256']: raise IdentityError('原文改变')
        raw = json.loads(path.read_text())[0]['documents'][0]['passages']
        prefix = candidate.source.document_id + ':sha:' + refs['source_sha256'] + ':p:'
        cache[key] = ({prefix + str(i): {'passage_id': prefix + str(i),
                       'text': p.get('text', ''), 'infons_as_released': p['infons']}
                       for i, p in enumerate(raw)}, {})
    lookup, xml = cache[key]
    return resolve_evidence(asdict(candidate), evidence['start'], evidence['end'], lookup, xml)


def check_sources(directory):
    """按真实运行的BioC接口检查整库来源，不只检查CPU示例中的正文。"""
    verify_files(directory)
    cache, counts, kinds = {}, Counter(), Counter()
    for row in row_stream(directory / 'inputs/corpus.jsonl'):
        candidate = load_candidate(row)
        mapped = evidence_sources(candidate, {'start': 0, 'end': len(candidate.text)}, cache)
        counts['chunks'] += 1
        counts['source_fragments'] += len(mapped['source_fragments'])
        counts['multi_span_chunks'] += int(mapped['multi_span'])
        kinds.update(f['origin']['kind'] for f in mapped['source_fragments'])
    assert 'torch' not in sys.modules and 'transformers' not in sys.modules
    return {'status': 'passed_runtime_source_mapping', **dict(counts), 'documents': len(cache),
            'source_kinds': dict(kinds), 'model_weights_loaded': False, 'gpu_used': False,
            'clinical_support_verified': False}


def simulate(directory, output, count):
    verify_files(directory)
    if output.exists(): raise FileExistsError('使用新的CPU运行目录')
    output.mkdir(parents=True)
    question_map = {q['question_id']: q for q in read_rows(directory / 'inputs/questions.jsonl')}
    smoke = json.loads((directory / 'evaluation/smoke.json').read_text())
    ids = smoke['smoke_ids'][:count]
    candidates = [load_candidate(r) for r in itertools.islice(row_stream(directory / 'inputs/corpus.jsonl'), 40)]
    by_id = {c.candidate_id: c for c in candidates}
    budgets = {r: GenerationConfig(16384, 20480, 1024) for r in ['extractor', 'judge', 'reasoner']}
    records, source_cache = [], {}
    with (output / 'traces.jsonl').open('x') as traces, (output / 'model_calls.jsonl').open('x') as calls:
        for qid in ids:
            backend = FixtureBackend()
            roles = McqRoles(backend, budgets, citation_id_mode='call_local', document_order_mode='per_turn')
            selector = SetRSelector(backend, GenerationConfig(16384, 20480, 4096))
            class Ports:
                simulation = True
                document_order_mode = 'per_turn'
                def retrieve(self, query, turn):
                    return tuple(RetrievalHit(c, i, 1 / i) for i, c in enumerate(candidates[(turn-1)*20:turn*20], 1))
                def select(self, q, c): return selector.select(q, c)
                def split(self, c): return roles.split(c)
                def extract(self, q, s): return roles.extract(q, s)
                def judge(self, q, e): return roles.judge(q, e)
                def answer(self, q, e, **kwargs): return roles.answer(q, e, **kwargs)
                def answer_citation_id_map(self, e): return roles.answer_citation_id_map(e)
            state = run_simulation(qid, question_map[qid]['question'],
                LoopConfig('A', 20, 0, 4, 'old_first', 'retrieval_batch', 4), Ports())
            if state.stop_reason != 'sufficient' or len(state.traces) != 2: raise IdentityError('模拟分支没有走通')
            for trace in state.traces:
                trace['retrieval_method'] = 'ordered_cpu_fixture_not_bge'
                trace['evidence_source_fragments'] = [
                    {'evidence_id': e['evidence_id'], **evidence_sources(by_id[e['candidate_id']], e, source_cache)}
                    for e in trace['extracted_evidence']]
                traces.write(json.dumps(trace, ensure_ascii=False) + '\n')
            for call in backend.calls:
                calls.write(json.dumps({'question_id': qid, **call}, ensure_ascii=False) + '\n')
            _write_json(output / (qid.replace(':', '_') + '_state.json'), state.snapshot())
            records.append({'question_id': qid, 'answer': state.final_answer, 'stop_reason': state.stop_reason,
                'turns': len(state.traces), 'mode': 'cpu_simulation', 'gpu_used': False})
    _write_rows(output / 'predictions.jsonl', records)
    _write_rows(output / 'medical_review.jsonl', ({'question_id': r['question_id'], 'reviewer': None,
        'clinical_support': None, 'conflict_handling': None, 'notes': None} for r in records))
    result = {'status': 'passed_cpu_interface_simulation', 'questions': len(records), 'turns': 2 * len(records),
        'generation_calls': 7 * len(records), 'mode': 'cpu_simulation', 'fake_answer': 'E',
        'retrieval': 'ordered_fixture_not_bge', 'real_model_accuracy': None, 'gpu_used': False,
        'models_loaded': False, 'labels_used_by_simulated_ports': False,
        'prepared_manifest_sha256': fingerprint(directory / 'manifest.json')['sha256']}
    assert 'torch' not in sys.modules and 'transformers' not in sys.modules
    _write_json(output / 'result.json', result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__); sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--output', required=True)
    p = sub.add_parser('check'); p.add_argument('--prepared', required=True)
    p = sub.add_parser('check-sources'); p.add_argument('--prepared', required=True); p.add_argument('--output', required=True)
    p = sub.add_parser('simulate'); p.add_argument('--prepared', required=True); p.add_argument('--output', required=True)
    p.add_argument('--count', type=int, choices=(1, 10), default=10)
    p = sub.add_parser('score'); p.add_argument('--prepared', required=True); p.add_argument('--predictions', required=True)
    p.add_argument('--output', required=True); p.add_argument('--scope', choices=('formal', 'smoke', 'pilot'), default='formal')
    p.add_argument('--allow-simulation', action='store_true')
    a = ap.parse_args()
    if a.command == 'prepare': result = prepare(local(a.output, ROOT / 'artifacts/data/derived'))
    elif a.command == 'check': result = check(local(a.prepared))
    elif a.command == 'check-sources':
        output = local(a.output, ROOT / 'artifacts/runs/03_benchmark/tempomed')
        if output.exists(): raise FileExistsError('不能覆盖旧来源检查结果')
        result = check_sources(local(a.prepared))
        output.parent.mkdir(parents=True, exist_ok=True); _write_json(output, result)
    elif a.command == 'simulate': result = simulate(local(a.prepared), local(a.output, ROOT / 'artifacts/runs/03_benchmark/tempomed'), a.count)
    else:
        directory = local(a.prepared); verify_files(directory)
        pred = local(a.predictions); before = fingerprint(pred); predictions = read_rows(pred)
        labels = read_rows(directory / 'evaluation/labels.jsonl')
        if a.scope != 'formal':
            smoke = json.loads((directory / 'evaluation/smoke.json').read_text())
            ids = set(smoke['smoke_ids' if a.scope == 'smoke' else 'pilot_ids'])
            labels = [r for r in labels if r['question_id'] in ids]
        result = score_rows(labels, predictions, a.allow_simulation)
        if fingerprint(pred) != before: raise IdentityError('评分期间预测文件改变')
        result['predictions_fingerprint'] = before
        output = local(a.output, ROOT / 'artifacts/runs/03_benchmark/tempomed')
        if output.exists(): raise FileExistsError('不能覆盖旧分数')
        output.parent.mkdir(parents=True, exist_ok=True); _write_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
