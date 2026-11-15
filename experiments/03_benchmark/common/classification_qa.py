"""固定类别QA的CPU接口：问题/标签分离，Oracle与全库检索分开，不调用模型。"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.data import fingerprint, load_inputs, _write_json, _write_rows
from medical_conflict_rag.paths import resolve_data_path, verify_recorded_input

CLASSES = {
    'medevidence': ('higher', 'lower', 'no difference', 'uncertain effect', 'insufficient data'),
    'healthcontradict': ('yes', 'no'),
}


def canonical_label(dataset, value):
    """只忽略大小写和首尾空格，不从长解释猜标签，不翻译或合并类别。"""
    allowed = CLASSES[dataset]
    value = value.strip().casefold() if isinstance(value, str) else None
    return value if value in allowed else None


def keyed(rows):
    result = {}
    for row in rows:
        qid = row['question_id']
        if not isinstance(qid, str) or not qid or qid in result:
            raise ValueError('问题ID为空或重复')
        result[qid] = row
    return result


def task_view(dataset, questions, labels, protocol='retrieved'):
    """返回两份列表：模型问题输入、单独评分材料；不创建训练/验证划分。

    Health全库检索按原topic读取81题；Oracle保留920个配对实例。
    Oracle输入只给原配对的文档ID，不给正确/错误角色或文档stance。
    MedEvidence保留284个原题ID，即使问题正文重复也不删题。
    """
    if dataset not in CLASSES or protocol not in {'retrieved', 'oracle'}:
        raise ValueError('未知Benchmark或检索方式')
    qs, ls = keyed(questions), keyed(labels)
    if set(qs) != set(ls):
        raise ValueError('问题和标签ID不一致')
    inputs, evaluation, seen_topics = [], [], {}
    for qid, q in qs.items():
        if set(q) != {'question_id', 'question', 'language'}:
            raise ValueError('模型输入混入标签或额外字段')
        label = ls[qid]
        gold = canonical_label(dataset, label['answer_as_released'])
        if gold is None:
            raise ValueError('原始标签不属于发布类别')
        model_q, eval_row = dict(q), dict(label)
        if dataset == 'healthcontradict' and protocol == 'retrieved':
            topic = label['original_topic_id']
            identity = (q['question'], q['language'], gold)
            if topic in seen_topics:
                previous, previous_eval = seen_topics[topic]
                if previous != identity:
                    raise ValueError('同一原问题的正文或标签不一致')
                previous_eval['source_instance_ids'].append(label['official_instance_id'])
                continue
            # 原始topic仅作稳定ID；不附原题对应文档名单或立场。
            new_id = qid.rsplit(':instance:', 1)[0] + ':topic:' + str(topic)
            model_q['question_id'] = new_id
            eval_row = {'question_id': new_id, 'answer_as_released': gold,
                'original_topic_id': topic,
                'source_instance_ids': [label['official_instance_id']]}
            seen_topics[topic] = (identity, eval_row)
        if protocol == 'oracle':
            field = ('relevant_document_ids' if dataset == 'medevidence'
                     else 'oracle_document_ids_as_released')
            docids = label[field]
            if (not isinstance(docids, list) or not docids or
                    any(not isinstance(d, str) or not d for d in docids)):
                raise ValueError('Oracle原文ID为空')
            repeated = {d: n for d, n in Counter(docids).items() if n > 1}
            if repeated and dataset != 'medevidence':
                raise ValueError('Oracle配对的原文ID重复')
            if repeated:
                # Med原始sources为唯一PMID字典；qid77的关联列表重复一个PMID。
                # 标签列表原样保留，输入只读取同身份原文一次，并显式登记重复。
                eval_row['oracle_repeated_source_ids_as_released'] = repeated
            model_q['provided_document_ids'] = list(dict.fromkeys(docids))
        inputs.append(model_q)
        evaluation.append(eval_row)
    keyed(inputs); keyed(evaluation)
    return inputs, evaluation


def answer_contract(dataset):
    """解释和引用另存；主成绩只比较answer字段，类别没有A/B位置含义。"""
    return {'allowed_answers': list(CLASSES[dataset]),
        'output_fields': ['answer', 'explanation', 'citation_ids'],
        'automatic_explanation_scoring': False,
        'clinical_support_verified_by_citation_id': False}


def unique_json(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('JSON字段重复')
        result[key] = value
    return result


def parse_answer(dataset, raw_output):
    """只读显式answer；格式不对留下异常，不替模型补答案或猜关键词。"""
    if not isinstance(raw_output, str):
        return None
    try:
        obj = json.loads(raw_output, object_pairs_hook=unique_json)
    except (ValueError, TypeError):
        return None
    return canonical_label(dataset, obj.get('answer')) if isinstance(obj, dict) else None


def macro_f1(gold, predicted, classes):
    scores = []
    for cls in classes:
        tp = sum(g == cls and p == cls for g, p in zip(gold, predicted))
        fp = sum(g != cls and p == cls for g, p in zip(gold, predicted))
        fn = sum(g == cls and p != cls for g, p in zip(gold, predicted))
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.0)
    return sum(scores) / len(scores) if scores else None


def score_answers(dataset, evaluation, predictions):
    """本工程全题分母；缺失、无效和不属于任务类别的弃答均计未答对。

    predictions须保留question_id和raw_output；本函数不验证模型执行身份，
    不单凭解析或引用ID证明临床结论成立。Health另列官方有效子集口径。
    """
    gold_rows, predicted_rows = keyed(evaluation), keyed(predictions)
    if set(predicted_rows) - set(gold_rows):
        raise ValueError('预测含额外题目ID')
    gold, predicted = [], []
    for qid, row in gold_rows.items():
        label = canonical_label(dataset, row['answer_as_released'])
        if label is None:
            raise ValueError('评分标签不属于发布类别')
        gold.append(label)
        predicted.append(parse_answer(dataset, predicted_rows.get(qid, {}).get('raw_output')))
    n = len(gold)
    valid = [(g, p) for g, p in zip(gold, predicted) if p is not None]
    correct = sum(g == p for g, p in zip(gold, predicted))
    result = {'total': n, 'correct': correct, 'valid': len(valid),
        'invalid_or_missing': n - len(valid), 'missing': n - len(predicted_rows),
        'accuracy_all': correct / n if n else None,
        'valid_coverage': len(valid) / n if n else None,
        'macro_f1_all': macro_f1(gold, predicted, CLASSES[dataset]) if n else None}
    if dataset == 'healthcontradict':
        vg, vp = zip(*valid) if valid else ([], [])
        # sklearn官方average=macro默认用有效子集中实际出现的类别。
        observed = sorted(set(vg) | set(vp))
        result['official_valid_subset'] = {
            'total': len(valid), 'accuracy': correct / len(valid) if valid else None,
            'macro_f1': macro_f1(vg, vp, observed) if valid else None,
            'scope': '官方有效类别子集的数学口径；非官方提示词/解析器完整复现'}
    return result


def load_view(config_path, protocol=None):
    config = tomllib.loads(config_path.read_text())
    base = resolve_data_path(config['prepared_root'], ROOT)
    base.relative_to(ROOT / 'artifacts/data/derived')
    def read(rel):
        with (base / rel).open() as stream:
            return [json.loads(line) for line in stream if line.strip()]
    dataset = config['dataset']
    mode = protocol or config['protocol']
    inputs, evaluation = task_view(dataset, read('inputs/questions.jsonl'),
                                  read('evaluation/labels.jsonl'), mode)
    documents = set()
    with (base / 'inputs/corpus.jsonl').open() as stream:
        for line in stream:
            documents.add(json.loads(line)['source']['document_id'])
    for row in inputs:
        if set(row.get('provided_document_ids', [])) - documents:
            raise ValueError('Oracle给定的原文不在语料中')
    return config, inputs, evaluation


def reject_annotations(value):
    """检查字段名，不删正文里的支持/反对说法。"""
    forbidden = {'answer', 'answer_as_released', 'query_stance', 'stance', 'correct', 'wrong',
        'correct_document', 'incorrect_document', 'provided_document_ids', 'relevant_sources',
        'relevant_document_ids', 'oracle_document_ids_as_released', 'document_stances_as_released',
        'original_topic_id', 'source_instance_ids', 'source_concordance_as_released'}
    if isinstance(value, dict):
        if forbidden & value.keys():
            raise ValueError('模型输入含发布标签或原题对应资料名单')
        for item in value.values(): reject_annotations(item)
    elif isinstance(value, list):
        for item in value: reject_annotations(item)


def runtime_inputs(directory):
    """推理侧只读取manifest与inputs；不会打开evaluation或原配对标签。"""
    directory = resolve_data_path(directory, ROOT)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['schema'] != 'text_evidence_retrieved_v1' or manifest['protocol'] != 'retrieved':
        raise ValueError('模型输入必须是固定的全库盲检索版本')
    for rel in ['inputs/questions.jsonl', 'inputs/corpus.jsonl']:
        if fingerprint(directory / rel) != manifest['outputs'][rel]:
            raise ValueError('模型输入文件变化：' + rel)
    corpus, questions = load_inputs(directory / 'inputs')
    reject_annotations([vars(q) for q in questions])
    for row in corpus.values():
        reject_annotations(row.candidate.structure_refs)
    actual = (len(questions), len({c.candidate.source.document_id for c in corpus.values()}), len(corpus))
    expected = tuple(manifest['counts'][k] for k in ['questions', 'documents', 'chunks'])
    if actual != expected:
        raise ValueError('全库数量或题目数量变化')
    return corpus, questions


def prepare_runtime(config_path):
    """在新版本保存中性问题与独立标签；语料只用相对链接复用，不复制长文。"""
    config_path = config_path.resolve()
    cfg, questions, labels = load_view(config_path)
    if cfg['protocol'] != 'retrieved' or not cfg.get('hide_publisher_annotations'):
        raise ValueError('本次只准备隐藏发布标记的全库检索')
    base = resolve_data_path(cfg['prepared_root'], ROOT)
    target = resolve_data_path(cfg['runtime_data'], ROOT)
    target.relative_to(ROOT / 'artifacts/data/derived')
    if target.exists():
        raise FileExistsError('已有版本不覆盖，请使用--check-runtime')
    original = json.loads((base / 'manifest.json').read_text())
    if original['dataset'] != cfg['dataset']:
        raise ValueError('原始Benchmark身份不一致')
    for rel, expected in original['inputs'].items():
        verify_recorded_input(rel, expected, ROOT)
    for rel, expected in original['outputs'].items():
        if fingerprint(base / rel) != expected:
            raise ValueError('原始候选数据改变：' + rel)
    reject_annotations(questions)
    expected_counts = {'medevidence': (284, 329), 'healthcontradict': (81, 1840)}[cfg['dataset']]
    counts = {'questions': len(questions), 'documents': original['counts']['documents'],
              'chunks': original['counts']['chunks']}
    if (counts['questions'], counts['documents']) != expected_counts:
        raise ValueError('固定题目或全库文档数量改变')
    tracked = [config_path, Path(__file__).resolve(), base / 'manifest.json',
        *[base / rel for rel in original['outputs']]]
    before = {str(p.relative_to(ROOT)): fingerprint(p) for p in tracked}
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.' + target.name + '-', dir=target.parent) as temp:
        work = Path(temp)
        (work / 'inputs').mkdir(); (work / 'evaluation').mkdir()
        _write_rows(work / 'inputs/questions.jsonl', questions)
        _write_rows(work / 'evaluation/labels.jsonl', labels)
        # temp与最终版本处于同一层级，移动后相对链接仍指向同一份语料。
        (work / 'inputs/corpus.jsonl').symlink_to(os.path.relpath(base / 'inputs/corpus.jsonl', work / 'inputs'))
        outputs = {rel: fingerprint(work / rel) for rel in
                   ['inputs/questions.jsonl', 'inputs/corpus.jsonl', 'evaluation/labels.jsonl']}
        manifest = {'schema': 'text_evidence_retrieved_v1', 'dataset': cfg['dataset'],
            'protocol': 'retrieved', 'view': original['view'], 'revision': original['revision'],
            'status': 'cpu_data_checks_passed', 'counts': counts, 'inputs': before, 'outputs': outputs,
            'publisher_annotations_visible_to_models': False, 'per_question_corpus_filter': False,
            'source_order_preserved': True, 'corpus_reused_without_text_changes': True,
            'labels_created_or_relabelled': False, 'split_created': False,
            'clinical_content_fully_reviewed': False, 'gold_passage_spans_available': False,
            'gpu_used': False, 'model_weights_loaded': False, 'embeddings_computed': False,
            'ready_for_model_input_loading': True, 'ready_for_gpu_execution': False}
        _write_json(work / 'manifest.json', manifest)
        runtime_inputs(work)
        if any(fingerprint(ROOT / rel) != expected for rel, expected in before.items()):
            raise ValueError('准备期间来源或配置改变')
        if target.exists(): raise FileExistsError('输出目录在准备期间已被占用')
        work.rename(target)
    print('全库盲检索数据已准备：', cfg['dataset'], counts)
    return target


def check_runtime(config_path):
    cfg = tomllib.loads(config_path.read_text())
    directory = resolve_data_path(cfg['runtime_data'], ROOT)
    directory.relative_to(ROOT / 'artifacts/data/derived')
    corpus, questions = runtime_inputs(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    updates = sum(verify_recorded_input(rel, expected, ROOT) == 'recorded_path_update'
                  for rel, expected in manifest['inputs'].items())
    if fingerprint(directory / 'evaluation/labels.jsonl') != manifest['outputs']['evaluation/labels.jsonl']:
        raise ValueError('独立评分标签变化')
    print('全库盲检索输入检查通过：', cfg['dataset'], len(questions), '题；', len(corpus), '块')
    if updates: print('历史清单保留；准备代码/配置中', updates, '项仅有已登记的路径更新。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--protocol', choices=['retrieved', 'oracle'])
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--prepare-runtime', action='store_true')
    action.add_argument('--check-runtime', action='store_true')
    args = parser.parse_args()
    if args.protocol and (args.prepare_runtime or args.check_runtime):
        parser.error('保存/检查固定版本时使用配置中已确定的protocol')
    if args.prepare_runtime:
        prepare_runtime(args.config); return
    if args.check_runtime:
        check_runtime(args.config); return
    cfg, inputs, evaluation = load_view(args.config, args.protocol)
    # 无预测时只输出CPU准备信息；不生成假成绩/结果JSON，也不启动推理。
    print('CPU任务接口检查通过：', cfg['dataset'], args.protocol or cfg['protocol'])
    print('问题数：', len(inputs), '；标签分布：', dict(Counter(r['answer_as_released'] for r in evaluation)))
    print('答案类别：', ', '.join(CLASSES[cfg['dataset']]))
    repeated = [(r['question_id'], r['oracle_repeated_source_ids_as_released'])
                for r in evaluation if r.get('oracle_repeated_source_ids_as_released')]
    if repeated:
        print('原发布关联重复（原标签保留，Oracle每篇只读一次）：', repeated)
    print('模型/GPU/新索引：均未运行；解释与引用保留，主指标按类别比较。')


if __name__ == '__main__':
    main()
