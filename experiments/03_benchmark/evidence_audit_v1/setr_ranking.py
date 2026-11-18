"""SetR实际输出顺序的离线评估；人工医学等级与文档来源代理严格分开。"""
from __future__ import annotations

from .metrics import metric, ranking_metrics, ratio, unique
from .sources import digest


def ranking_template(turn):
    """新标注版本使用；不改冻结的72题模板，不自动赋等级。"""
    ids = [x['candidate_id'] for x in turn['retrieved']]
    return dict(schema_version='mcr_setr_ranking_v1', dataset=turn['dataset'],
                question_id=turn['question_id'], round=turn['round'],
                question_sha256=turn['question_sha256'], query_sha256=digest(turn['query']),
                candidate_ids=ids, annotation_status='pending', label_tier='unlabelled', reviewers=[],
                relevance_grades={cid: None for cid in ids}, complete_for_pool=False,
                equivalence_groups={}, strict_preferences=[], notes=None)


def ranking_schema():
    """按本轮原题＋完整Gap标相关性；0无用/不适用，1辅助，2有用，3关键。并非通用优先级。"""
    string = {'type': 'string'}
    properties = dict(
        schema_version={'const': 'mcr_setr_ranking_v1'}, dataset=string, question_id=string,
        round={'type': 'integer', 'minimum': 1, 'maximum': 4}, question_sha256=string,
        query_sha256=string, candidate_ids={'type': 'array', 'items': string, 'uniqueItems': True},
        annotation_status={'enum': ['pending', 'reviewed', 'adjudicated']},
        label_tier={'enum': ['unlabelled', 'silver', 'gold']},
        reviewers={'type': 'array', 'items': string, 'uniqueItems': True},
        relevance_grades={'type': 'object', 'additionalProperties': {'type': ['integer', 'null'], 'minimum': 0, 'maximum': 3}},
        complete_for_pool={'type': 'boolean'},
        equivalence_groups={'type': 'object', 'additionalProperties': string},
        strict_preferences={'type': 'array', 'items': {'type': 'object',
            'properties': dict(better=string, worse=string, reason=string),
            'required': ['better', 'worse', 'reason'], 'additionalProperties': False}},
        notes={'type': ['string', 'null']})
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema', 'type': 'object',
            'properties': properties, 'required': list(properties), 'additionalProperties': False}


def _orders(turn):
    retrieved = [x['candidate_id'] for x in turn['retrieved']]
    selected = turn['selected_ids']
    if len(set(retrieved)) != len(retrieved) or len(set(selected)) != len(selected) or not set(selected) <= set(retrieved):
        raise ValueError('Ranking candidate/selection mapping error')
    return retrieved, selected, [x for x in retrieved if x in set(selected)]


def _annotation(turn, annotation):
    expected = ranking_template(turn)
    if set(annotation) != set(expected):
        raise ValueError('Ranking annotation schema fields differ')
    for key in ('schema_version', 'dataset', 'question_id', 'round', 'question_sha256', 'query_sha256', 'candidate_ids'):
        if annotation[key] != expected[key]:
            raise ValueError('Ranking annotation identity mismatch: ' + key)
    ids = set(expected['candidate_ids']); grades = annotation['relevance_grades']
    if set(grades) != ids or any(v is not None and (type(v) is not int or not 0 <= v <= 3) for v in grades.values()):
        raise ValueError('Ranking grades must explicitly cover the pool; unknown=null')
    if type(annotation['complete_for_pool']) is not bool:
        raise ValueError('complete_for_pool must be boolean')
    if annotation['complete_for_pool'] and any(v is None for v in grades.values()):
        raise ValueError('Complete ranking grades contain unknown values')
    status, tier = annotation['annotation_status'], annotation['label_tier']
    if status not in {'pending', 'reviewed', 'adjudicated'} or tier not in {'unlabelled', 'silver', 'gold'}:
        raise ValueError('Invalid ranking annotation status/tier')
    reviewers = annotation['reviewers']
    if not isinstance(reviewers, list) or any(not isinstance(r, str) or not r for r in reviewers) or len(set(reviewers)) != len(reviewers):
        raise ValueError('Invalid ranking reviewers')
    if tier == 'gold' and (status != 'adjudicated' or len(reviewers) < 2):
        raise ValueError('Gold ranking needs adjudication and two reviewers')
    if tier == 'silver' and (status == 'pending' or not reviewers):
        raise ValueError('Silver ranking needs a reviewer')
    if (status == 'pending' or tier == 'unlabelled') and (any(v is not None for v in grades.values()) or annotation['strict_preferences'] or annotation['complete_for_pool']):
        raise ValueError('Pending/unlabelled ranking cannot supply scored labels')
    aliases = annotation['equivalence_groups']
    if not set(aliases) <= ids or any(not isinstance(v, str) or not v for v in aliases.values()):
        raise ValueError('Ranking equivalence refers to an unknown candidate')
    pairs = set()
    for preference in annotation['strict_preferences']:
        if set(preference) != {'better', 'worse', 'reason'} or not isinstance(preference['reason'], str) or not preference['reason'].strip():
            raise ValueError('Strict ranking preference needs a reason')
        a, b = preference['better'], preference['worse']
        if a not in ids or b not in ids or aliases.get(a, a) == aliases.get(b, b):
            raise ValueError('Ranking preference has missing or equivalent endpoints')
        edge = frozenset((aliases.get(a, a), aliases.get(b, b)))
        if edge in pairs:
            raise ValueError('Duplicate or conflicting ranking preference')
        pairs.add(edge)
    return grades, aliases


def evaluate_setr_ranking(turn, annotation=None, *, k=5):
    """两种口径：固定已选集合只测顺序；全候选为分母测选择＋顺序。未选项不补到末尾。"""
    if type(k) is not int or k < 1:
        raise ValueError('k must be a positive integer')
    retrieved, selected, baseline = _orders(turn)
    annotation = ranking_template(turn) if annotation is None else annotation
    grades, aliases = _annotation(turn, annotation)
    ordered = turn.get('setr_order_kind') == 'emitted_preference_order_not_gold_ranking'
    labelled = annotation['label_tier'] in {'silver', 'gold'} and annotation['annotation_status'] != 'pending'
    within_complete = labelled and all(grades[x] is not None for x in selected)
    pool_complete = labelled and annotation['complete_for_pool']
    reason = 'unordered_setr_output' if not ordered else 'reliable_complete_labels_unavailable'

    def values(order, scope, complete):
        if not ordered:
            return {m: metric(reason=reason) for m in ('recall', 'ndcg', 'mrr')}
        return ranking_metrics(order, {x: grades[x] for x in scope} if complete else None, k,
                               complete=complete, equivalence=aliases, tier=annotation['label_tier'])

    setr = values(selected, selected, within_complete)
    before = values(baseline, selected, within_complete)
    pool = values(selected, retrieved, pool_complete)
    delta = {m: (setr[m]['value'] - before[m]['value'] if setr[m]['value'] is not None and before[m]['value'] is not None else None)
             for m in setr}
    preferences = annotation['strict_preferences']; position = {aliases.get(x, x): i for i, x in reversed(list(enumerate(selected)))}
    covered = [p for p in preferences if aliases.get(p['better'], p['better']) in position and aliases.get(p['worse'], p['worse']) in position]
    correct = sum(position[aliases.get(p['better'], p['better'])] < position[aliases.get(p['worse'], p['worse'])] for p in covered)
    return dict(k=k, label_tier=annotation['label_tier'],
                order_only=dict(setr=setr, retriever_restricted=before, delta=delta),
                selection_and_order=pool,
                pairwise_accuracy=ratio(correct, len(covered), tier=annotation['label_tier']) if ordered and labelled else metric(reason=reason),
                preference_pair_retention=ratio(len(covered), len(preferences), tier=annotation['label_tier']) if labelled else metric(reason=reason),
                selected_count=len(selected), no_padding_of_unselected=True)


def source_proxy_order(turn, target_documents, *, k=5):
    """仅诊断同一批已选文档中，关联来源被放在何处；不能称Gold Chunk排序。"""
    _, selected, baseline = _orders(turn)
    doc = {x['candidate_id']: x['document_id'] for x in turn['retrieved']}
    a = unique(doc[x] for x in selected); b = unique(doc[x] for x in baseline)
    positive = set(a) & set(target_documents)
    informative = bool(positive and set(a) - positive)
    ordered = turn.get('setr_order_kind') == 'emitted_preference_order_not_gold_ranking'
    if not informative or not ordered:
        return dict(eligible=False, reason='unordered_setr_output' if not ordered else 'no_mixed_selected_source_documents')
    labels = {x: int(x in positive) for x in a}
    after = ranking_metrics(a, labels, k, complete=True, tier='source_proxy', unit='document')
    before = ranking_metrics(b, labels, k, complete=True, tier='source_proxy', unit='document')
    return dict(eligible=True, k=k, unit='document', tier='source_proxy', selected_document_count=len(a),
                setr=after, retriever_restricted=before,
                ndcg_delta=after['ndcg']['value'] - before['ndcg']['value'])
