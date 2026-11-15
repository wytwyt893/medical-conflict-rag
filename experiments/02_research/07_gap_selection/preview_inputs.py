#!/usr/bin/env python3
"""SetR完整Gap适配器；CLI仅预览，真实调用由Benchmark入口逐批授权。"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.adapters import build_setr_messages, parse_verdict
from medical_conflict_rag.contracts import Candidate, IdentityError, RawOutput, SourceRef
from medical_conflict_rag.data import Question, fingerprint, read_rows
from medical_conflict_rag.paths import resolve_data_path
from medical_conflict_rag.pipeline import run_pipeline

GOAL_NOTE = """
CURRENT INFORMATION NEEDS FOR THIS RETRIEVAL TURN:
The original question above remains the final task. The following Judge feedback lists
unresolved information needs, not verified medical facts or the correct answer. A need
may be mistaken; do not assume that a numerical definition or supporting source exists.
Select passages that help answer the original question or resolve these needs, including
passages explaining a definition, applicability condition, or relation in other evidence.
Keep each source and version distinct. Only the numbered candidate passages below may
be selected. Do not introduce passages from memory. Use the existing output format.
"""


def goals_from_previous_trace(previous, question_id, next_turn):
    """保持题目和相邻轮次身份，不从问题标签或最终答案反推需求。"""
    if (previous['question_id'] != question_id or type(next_turn) is not int
            or next_turn < 2 or previous['turn'] != next_turn - 1
            or previous['sufficiency'] is not False):
        raise IdentityError('只能使用同题上一轮尚未充分的Judge反馈')
    verdict = parse_verdict(RawOutput(**previous['judge_raw']))
    overridden = previous.get('empty_evidence_sufficiency_overridden', False)
    if overridden and (not verdict.sufficient or previous['judge_evidence_view']):
        raise IdentityError('空证据的充分性修正记录不一致')
    if verdict.sufficient and not overridden:
        raise IdentityError('已充分的判断不能产生下一轮目标')
    gaps = [] if overridden else [asdict(gap) for gap in verdict.gap_items]
    if previous['gap_items'] != gaps:
        raise IdentityError('Trace缺口与Judge原始输出不一致')
    return {'question_id': question_id, 'source_turn': previous['turn'],
            'target_turn': next_turn, 'gap_items': gaps}


def build_selection_preview(question: Question, candidates, goals=None):
    """原问题＋完整Gap；候选集合/顺序、原system模板和输出格式均复用现有实现。"""
    if goals is None:
        return build_setr_messages(question.question, candidates)
    if (set(goals) != {'question_id', 'source_turn', 'target_turn', 'gap_items'}
            or goals['question_id'] != question.question_id
            or type(goals['source_turn']) is not int or goals['source_turn'] < 1
            or type(goals['target_turn']) is not int
            or goals['target_turn'] != goals['source_turn'] + 1):
        raise IdentityError('SetR目标的题目或轮次身份不一致')
    gaps = goals['gap_items']
    if (not isinstance(gaps, list) or any(type(gap) is not dict or set(gap) !=
            {'category', 'target', 'slot', 'description'} for gap in gaps)):
        raise IdentityError('目标只接受四个原始Gap字段，不附加标签或推断的答案')
    parse_verdict(RawOutput(json.dumps({'sufficient': False, 'gap_items': gaps}, ensure_ascii=False)))
    if not gaps:
        return build_setr_messages(question.question, candidates)
    augmented = question.question + '\n\n' + GOAL_NOTE.strip() + '\n' + json.dumps(goals, ensure_ascii=False)
    return build_setr_messages(augmented, candidates)


class GapAwarePorts:
    """复用原模型接口，只改SetR消息；每题重置，Gap来自同题相邻轮的原始Judge。"""
    def __init__(self, base):
        self.base = base

    def __getattr__(self, name):
        return getattr(self.base, name)

    def reset(self, question_id, question):
        self.question = Question(question_id, question, 'en')
        self.previous = None
        self.turn = 0
        self.context = None
        self.messages = None
        self.candidate_ids = None
        self.traces = []

    def retrieve(self, query, turn):
        if turn != self.turn + 1 or (turn > 1 and self.previous is None):
            raise IdentityError('SetR完整Gap只接连续的同题轮次')
        self.turn = turn
        self.context = (goals_from_previous_trace(self.previous, self.question.question_id, turn)
                        if self.previous is not None else None)
        self.messages = self.candidate_ids = None
        return self.base.retrieve(query, turn)

    def select(self, question, candidates):
        if question != self.question.question or self.turn < 1 or self.messages is not None:
            raise IdentityError('SetR原问题或调用轮次不一致')
        self.candidate_ids = [c.candidate_id for c in candidates]
        self.messages = build_selection_preview(self.question, candidates, self.context)
        selector = self.base.selector
        return selector.backend.generate(self.messages, role='setr', config=selector.config)

    def accept_trace(self, trace):
        if trace['question_id'] != self.question.question_id or trace['turn'] != self.turn:
            raise IdentityError('SetR实际消息与Trace的题目/轮次不一致')
        expected = self.context['gap_items'] if self.context else []
        if trace['query_gap_items'] != expected:
            raise IdentityError('SetR目标与本轮检索使用的上轮Gap不一致')
        if self.messages is not None:
            if [c['candidate_id'] for c in trace['candidate_pool']] != self.candidate_ids:
                raise IdentityError('SetR实际候选与Trace顺序不一致')
            # 原循环提前记录的是旧消息，这里必须改为真实调用的消息，包含失败调用。
            trace['setr_messages'] = copy.deepcopy(self.messages)
        trace['setr_gap_mode'] = 'full_gap_v1'
        trace['setr_gap_context'] = copy.deepcopy(self.context)
        self.previous = copy.deepcopy(trace)
        self.traces.append(copy.deepcopy(trace))


def run_gap_pipeline(question_id, question, config, ports, *, trace_sink=None):
    """沿用原状态机、查询、提取/判断/回答；只在SetR读取本轮完整Gap。"""
    if not isinstance(ports, GapAwarePorts) or config.query_mode != 'full_gap_v1':
        raise IdentityError('本对照只允许完整Gap检索＋完整Gap文档选择')
    ports.reset(question_id, question)
    def sink(trace):
        ports.accept_trace(trace)
        if trace_sink is not None: trace_sink(trace)
    state = run_pipeline(question_id, question, config, ports, trace_sink=sink)
    state.traces = copy.deepcopy(ports.traces)
    return state


def project_path(value):
    path = resolve_data_path(value, ROOT)
    path.relative_to(ROOT)
    return path


def load_saved_round(source_run, question_id, turn):
    """只读已完成结果中的真实候选和Judge输出；支持旧批次明确复用的题。"""
    run = project_path(source_run); run.relative_to(ROOT / 'artifacts/runs')
    manifest_path = run / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if (json.loads((run / 'status.json').read_text())['state'] != 'completed'
            or question_id not in manifest['question_ids'] or type(turn) is not int or turn < 2):
        raise IdentityError('使用已完成结果中的同题第二轮或以后记录')
    questions_path = project_path(manifest['config']['prepared_data']) / 'inputs/questions.jsonl'
    files = {manifest_path: fingerprint(manifest_path), questions_path: fingerprint(questions_path)}
    inputs = read_rows(questions_path)
    if any(set(row) != {'question_id', 'question', 'language'} for row in inputs):
        raise IdentityError('问题输入包含未约定字段')
    found = [row for row in inputs if row['question_id'] == question_id]
    if len(found) != 1: raise IdentityError('原问题身份不唯一')
    question = Question(**found[0])
    reused = question_id in manifest.get('reused_question_ids', [])
    folder = project_path(manifest['resume']['source_run']) if reused else run
    paths = ([folder / f'gpu{gpu}/traces.jsonl' for gpu in manifest['config']['physical_gpus']]
             if 'shards' in manifest else [folder / 'traces.jsonl'])
    traces = []
    for path in paths:
        files[path] = fingerprint(path)
        if reused and files[path] != manifest['resume']['files'][str(path.relative_to(ROOT))]:
            raise IdentityError('复用的原始Trace已变化')
        with path.open() as stream:
            for line in stream:
                trace = json.loads(line)
                if trace['question_id'] == question_id and trace['turn'] <= turn: traces.append(trace)
    traces.sort(key=lambda row: row['turn'])
    if [row['turn'] for row in traces] != list(range(1, turn + 1)):
        raise IdentityError('没有完整连续的历史轮次')
    history = {}
    for trace in traces:
        for hit in trace['retrieval_hits']:
            row = dict(hit['candidate']); source = dict(row['source'])
            source['section_path'] = tuple(source['section_path'])
            row['source'] = SourceRef(**source)
            candidate = Candidate(**row)
            if candidate.candidate_id in history and history[candidate.candidate_id] != candidate:
                raise IdentityError('历史候选的稳定ID发生变化')
            history[candidate.candidate_id] = candidate
    current = traces[-1]
    pool = current['candidate_pool']
    if (not pool or [row['position'] for row in pool] != list(range(1, len(pool) + 1))
            or len({row['candidate_id'] for row in pool}) != len(pool)):
        raise IdentityError('候选编号或顺序无效')
    candidates = tuple(history[row['candidate_id']] for row in pool)
    original = build_selection_preview(question, candidates)
    if original != current['setr_messages']:
        raise IdentityError('无法逐字复现原SetR输入')
    goals = goals_from_previous_trace(traces[-2], question_id, turn)
    preview = build_selection_preview(question, candidates, goals)
    if any(fingerprint(path) != before for path, before in files.items()):
        raise IdentityError('准备期间只读来源发生变化')
    return {'question': question, 'turn': turn, 'candidates': candidates, 'goals': goals,
            'original': original, 'preview': preview}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True)
    parser.add_argument('--question-id', action='append', required=True)
    parser.add_argument('--turn', type=int, default=2)
    parser.add_argument('--show-messages', action='store_true')
    args = parser.parse_args()
    for qid in args.question_id:
        item = load_saved_round(args.source_run, qid, args.turn)
        print(f"CPU输入草案：{qid}，第{item['turn']}轮，候选{len(item['candidates'])}段，Gap{len(item['goals']['gap_items'])}条")
        print('原SetR消息逐字复现；候选内容与编号保持不变；只在问题部分补充未解决需求。')
        for gap in item['goals']['gap_items']: print('  完整需求：' + gap['description'])
        if args.show_messages:
            for message in item['preview']: print(message['role'] + ':\n' + message['content'])
    assert 'torch' not in sys.modules and 'transformers' not in sys.modules
    print('仅CPU拼接与来源检查；未读标签、加载模型、生成新选择或修改运行中的程序。')
