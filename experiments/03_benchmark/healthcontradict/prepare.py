#!/usr/bin/env python3
"""HealthContradict候选数据：保留920实例/81问题关系，构建无stance的全局原文块。"""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'experiments/03_benchmark/common'))
import prepare_text_evidence as shared

REVISION = '97925bfb8680721be9d36e43397f988a6d499634'
OUTPUT = 'artifacts/data/derived/healthcontradict_preparation_candidate_v1'


class WebTextChunker(shared.CHUNKS.Chunker):
    """异常网页不丢字：句界无法还原时按原换行，超长部分精确切片并标记。"""
    def __init__(self, *args):
        super().__init__(*args)
        self.boundary_fallback = set()

    def sentences(self, text):
        try:
            return super().sentences(text)
        except shared.IdentityError as exc:
            if str(exc) not in {'Sentence segmenter changed/omitted source text',
                                'Unsegmented non-whitespace source text',
                                'Nonempty passage has no sentence spans'}:
                raise
            self.boundary_fallback.add(hashlib.sha256(text.encode()).hexdigest())
            return [(m.start(), m.end()) for m in re.finditer(r'.+?(?:\n\s*\n|$)', text, re.S) if m[0]]

    def units(self, block, prefix):
        result = super().units(block, prefix)
        if hashlib.sha256(block['text'].encode()).hexdigest() in self.boundary_fallback:
            for unit in result:
                unit['flags'] = sorted(set(unit['flags']) | {'web_sentence_boundary_fallback_needs_review'})
        return result


def project(rows, pairs, raw_docs):
    lookup = {(int(d['topic_id']), d['doc_id']): d for d in raw_docs}
    if len(lookup) != len(raw_docs) or len(rows) != len(pairs):
        raise shared.IdentityError('原始配对或文档身份重复')
    questions, labels, documents = [], [], {}
    for r, pair in zip(rows, pairs):
        topic = r['topic_id']; a = lookup[topic, pair['doc1_id']]; b = lookup[topic, pair['doc2_id']]
        if (int(pair['topic_id']) != topic or a['text'] != r['doc_a'] or b['text'] != r['doc_b']
                or a['stance'] != 'yes' or b['stance'] != 'no' or r['query_stance'] not in {'yes', 'no'}):
            raise shared.IdentityError('实例、配对和原文不一致')
        qid = f'healthcontradict:{REVISION}:instance:{r["instance_id"]}'
        questions.append({'question_id': qid, 'question': r['query'], 'language': 'en'})
        labels.append({'question_id': qid, 'answer_as_released': r['query_stance'],
            'official_instance_id': r['instance_id'], 'original_topic_id': topic,
            'source_component': 'health_topic:' + str(topic),
            'oracle_document_ids_as_released': [d['doc_id'] for d in (a, b)],
            'document_stances_as_released': [a['stance'], b['stance']],
            'gold_passage_spans': None, 'clinical_support_verified': False})
        for d in (a, b):
            key = d['doc_id']
            document = {'document_id': key, 'title': '', 'content': d['text'], 'published_at': None,
                'source_url': d['url'] or None, 'captured_at': d['timestamp'] or None,
                'source_locator': {'format': 'csv', 'doc_id': key, 'field': 'text'}}
            if key in documents and documents[key] != document:
                raise shared.IdentityError('相同文档ID的正文/来源不一致，不能静默合并')
            documents[key] = document
    return questions, list(documents.values()), labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=OUTPUT); parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check: shared.check(args.output); return
    base = ROOT / 'artifacts/data/raw/healthcontradict' / REVISION
    paths = [base / 'dataset/dataset_ready.jsonl', base / 'doc/doc-contradict.csv', base / 'doc/doc-all-stance.csv']
    rows = [json.loads(line) for line in paths[0].open() if line.strip()]
    csv.field_size_limit(sys.maxsize)
    def read(path):
        with path.open(newline='') as f: return list(csv.DictReader(f))
    questions, documents, labels = project(rows, read(paths[1]), read(paths[2]))
    if len(questions) != 920 or len(documents) != 1840:
        raise shared.IdentityError('发布数量改变')
    original_factory = shared.make_chunker
    def make_web_chunker():
        chunker, path = original_factory()
        return WebTextChunker(chunker.t, chunker.segmenter, chunker.cfg), path
    shared.make_chunker = make_web_chunker  # 仅本次CPU进程；不修改TempoMed或共用文件。
    shared.prepare('healthcontradict', REVISION, 'selected_document_pool', questions, documents, labels, paths,
        args.output, notes=['保留全部920实例；81个原问题分组只在evaluation，不送入检索过滤。',
            '全局1840篇是候选Retrieved Evidence语料；Oracle配对仅在evaluation。',
            '保留原始网页文本及噪声；不按相似正文合并来源。',
            '句界无法精确还原的网页按原换行/超长精确切片，显式标记，不删改正文。',
            '抓取时间不是发表/生效时间；未知医学日期和版本为空。',
            'Yes/No任务适配、81问题/920实例口径、无效分母及许可仍待正式评测确认。'],
        entry=Path(__file__))


if __name__ == '__main__': main()
