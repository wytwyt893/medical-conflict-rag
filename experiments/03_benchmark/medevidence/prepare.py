#!/usr/bin/env python3
"""MedEvidence候选数据：原题和标签隔离；全文/摘要分别保存，不自动选正式协议。"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'experiments/03_benchmark/common'))
import prepare_text_evidence as shared

REVISION = '8eb2af0d9c26f70c9cdf123bf071c2341c09f60c'
OUTPUT = 'artifacts/data/derived/medevidence_preparation_candidate_v1'
ANSWERS = {'higher', 'lower', 'no difference', 'uncertain effect', 'insufficient data'}


def project(rows, view):
    questions, labels, documents, associations = [], [], {}, {}
    for index, r in enumerate(rows):
        qid = f'medevidence:{REVISION}:qid:{r["question_id"]}'
        if r['answer'] not in ANSWERS or set(r['relevant_sources']) != set(r['sources']):
            raise shared.IdentityError('原标签或相关研究映射不符合发布格式')
        questions.append({'question_id': qid, 'question': r['question'], 'language': 'en'})
        labels.append({'question_id': qid, 'answer_as_released': r['answer'],
            'official_question_id': r['question_id'], 'original_review': r['original_review'],
            'review_year_as_released': r['review_year'], 'evidence_certainty_as_released': r['evidence_certainty'],
            'source_concordance_as_released': r['source_concordance'],
            'fulltext_required_as_released': r['fulltext_required'],
            'medical_specialty_as_released': r['medical_specialty'],
            'relevant_document_ids': ['pubmed:' + str(s) for s in r['relevant_sources']],
            'gold_passage_spans': None, 'clinical_support_verified': False})
        associations[qid] = ['review:' + str(r['original_review']), *labels[-1]['relevant_document_ids']]
        for key, doc in r['sources'].items():
            if str(doc['article_id']) != key: raise shared.IdentityError('PMID不一致')
            if key in documents:
                if documents[key]['original'] != doc: raise shared.IdentityError('同PMID的原文或元数据不一致')
                continue
            documents[key] = {'original': doc, 'document_id': 'pubmed:' + key,
                'title': doc['title'], 'content': doc['content'], 'published_at': doc['date'] or None,
                'source_locator': {'format': 'jsonl', 'view': view, 'row_index': index,
                    'field_path': ['sources', key]}}
    groups = shared.components(associations)
    for label in labels: label['source_component'] = groups[label['question_id']]
    return questions, [{k: v for k, v in d.items() if k != 'original'} for d in documents.values()], labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--view', choices=['fulltext', 'abstract', 'both'], default='both')
    parser.add_argument('--output', default=OUTPUT); parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    for view in ['fulltext', 'abstract'] if args.view == 'both' else [args.view]:
        output = str(Path(args.output) / view)
        if args.check: shared.check(output); continue
        source = ROOT / 'artifacts/data/raw/medevidence' / REVISION / f'run-med-evidence/datasets/med-evidence-{view}.jsonl'
        rows = [json.loads(line) for line in source.open() if line.strip()]
        questions, documents, labels = project(rows, view)
        if len(questions) != 284 or len(documents) != 329: raise shared.IdentityError('发布数量改变')
        shared.prepare('medevidence', REVISION, view, questions, documents, labels, [source], output,
            notes=['五分类答案；需独立任务适配器，不能沿用TempoMed的E=弃答。',
                '官方主要为给定相关研究；329篇全局检索是待审核的Retrieved Evidence适配。',
                '全文/摘要各自独立，未挑选主视图；无gold句子，concordance不是专家冲突标签。'],
            entry=Path(__file__))


if __name__ == '__main__': main()
