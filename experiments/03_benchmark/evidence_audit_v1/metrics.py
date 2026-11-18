"""分层离线指标。没有完整相关性标注时返回NA；不导入模型、网络或Pipeline。"""
from __future__ import annotations

from math import log2
from statistics import mean


def metric(value=None, *, reason=None, numerator=None, denominator=None, **metadata):
    return dict(value=value, reason=reason, numerator=numerator, denominator=denominator, **metadata)


def ratio(numerator, denominator, **metadata):
    if not denominator:
        return metric(reason='empty_denominator', numerator=numerator, denominator=denominator, **metadata)
    return metric(numerator / denominator, numerator=numerator, denominator=denominator, **metadata)


def unique(values):
    """同身份/显式等价组只算一次；不按文本相似合并不同来源。"""
    return list(dict.fromkeys(values))


def relevance(ranked, labels, *, complete, equivalence=None):
    if not complete or labels is None:
        return None, None
    equivalence = equivalence or {}
    if any(not isinstance(v, (float, int)) or isinstance(v, bool) or v < 0 for v in labels.values()):
        raise ValueError('Relevance grades must be nonnegative numbers')
    grades = {}
    for key, grade in labels.items():
        group = equivalence.get(key, key)
        grades[group] = max(grades.get(group, 0), grade)
    order = unique(equivalence.get(key, key) for key in ranked)
    return order, grades


def ranking_metrics(ranked, labels, k, *, complete=False, equivalence=None, tier='gold', unit='chunk'):
    """k为去重后检索单元数；等价组首次出现决定位置，gain=2^grade-1。"""
    if type(k) is not int or k < 1:
        raise ValueError('k must be a positive integer')
    metadata = dict(k=k, tier=tier, unit=unit)
    order, grades = relevance(ranked, labels, complete=complete, equivalence=equivalence)
    if order is None:
        return {name: metric(reason='reliable_complete_labels_unavailable', **metadata)
                for name in ('recall', 'ndcg', 'mrr')}
    positive = {key for key, grade in grades.items() if grade > 0}
    if not positive:
        return {name: metric(reason='no_positive_reference_units', **metadata)
                for name in ('recall', 'ndcg', 'mrr')}
    top = order[:k]
    recall = ratio(len(set(top) & positive), len(positive), **metadata)
    dcg = sum((2 ** grades.get(key, 0) - 1) / log2(i + 2) for i, key in enumerate(top))
    ideal = sum((2 ** grade - 1) / log2(i + 2)
                for i, grade in enumerate(sorted(grades.values(), reverse=True)[:k]))
    rr = next((1 / (i + 1) for i, key in enumerate(top) if key in positive), 0.0)
    return dict(recall=recall, ndcg=ratio(dcg, ideal, **metadata), mrr=metric(rr, **metadata))


def retention(retrieved, selected, gold, *, complete=False, tier='gold', unit='evidence_unit'):
    meta = dict(tier=tier, unit=unit)
    if gold is None or not complete:
        return {name: metric(reason='reliable_complete_labels_unavailable', **meta)
                for name in ('conditional', 'end_to_end')}
    relevant = set(gold)
    available = relevant & set(retrieved)
    kept = relevant & set(selected)
    if not set(selected) <= set(retrieved):
        raise ValueError('Selected unit was not retrieved')
    return dict(conditional=ratio(len(kept), len(available), **meta),
                end_to_end=ratio(len(kept), len(relevant), **meta))


def coverage(found, units, *, complete=False, tier='gold'):
    if units is None or not complete:
        return metric(reason='reliable_complete_labels_unavailable', tier=tier, unit='evidence_unit')
    return ratio(len(set(found) & set(units)), len(set(units)), tier=tier, unit='evidence_unit')


def requirement_coverage(found, sufficient_sets, *, complete=False):
    """每组为AND，不同组为OR；取覆盖最完整的一组，不把替代组合加在分母上。"""
    if not complete or not sufficient_sets or any(not s for s in sufficient_sets):
        return metric(reason='complete_sufficiency_sets_unavailable', unit='requirement')
    found = set(found)
    values = [(len(found & set(s)) / len(set(s)), len(found & set(s)), len(set(s))) for s in sufficient_sets]
    value, count, size = max(values, key=lambda x: (x[0], -x[2]))
    return metric(value, numerator=count, denominator=size, unit='requirement')


def missing_units(found, sufficient_sets, *, complete=False):
    if not complete or not sufficient_sets or any(not s for s in sufficient_sets):
        return metric(reason='complete_sufficiency_sets_unavailable', unit='evidence_unit')
    return metric(min(len(set(s) - set(found)) for s in sufficient_sets), unit='evidence_unit')


def evidence_requirement_coverage(found, requirements, *, complete=False, alias=None):
    if not complete or requirements is None:
        return metric(reason='complete_requirements_unavailable', unit='requirement')
    alias = alias or {}
    found = set(found)
    covered = sum(any({alias.get(u,u) for u in alternative} <= found
                      for alternative in requirement['alternative_unit_sets']) for requirement in requirements)
    return ratio(covered, len(requirements), unit='requirement')


def conflict_pair_coverage(found, pairs, *, complete=False):
    if not complete or pairs is None:
        return metric(reason='reviewed_conflict_pairs_unavailable', unit='conflict_pair')
    found = set(found)
    pairs = {tuple(sorted(set(p))) for p in pairs}
    if any(len(p) != 2 for p in pairs):
        raise ValueError('A conflict pair needs two distinct evidence groups')
    return ratio(sum(set(p) <= found for p in pairs), len(pairs), unit='conflict_pair')


def repeated_retrieval(current, previous):
    current = set(current)
    return ratio(len(current & set(previous)), len(current), unit='chunk', tier='structural')


def cumulative(rounds, gold=None, *, complete=False, max_rounds=4):
    """停止后carry-forward，不补造调用；所有题采用固定轮数/固定分母。"""
    if len(rounds) > max_rounds:
        raise ValueError('Too many rounds')
    seen = set()
    out = []
    for i in range(max_rounds):
        current = set(rounds[i]) if i < len(rounds) else set()
        new = current - seen
        previous = set(seen)
        seen.update(current)
        recalled = coverage(seen, gold, complete=complete)
        out.append(dict(round=i + 1, called=i < len(rounds), union=sorted(seen),
                        novel_unique_count=len(new), repeated=repeated_retrieval(current, previous),
                        recall=recalled,
                        novel_gold_gain=ratio(len(new & set(gold or [])), len(set(gold or [])))
                        if complete and gold is not None else metric(reason='reliable_complete_labels_unavailable')))
    return out


def hit_units(annotation, *, chunks=(), extracted=(), corpus=None):
    """只有人工审核的精确quote/span才能命中；Chunk命中不自动推断整篇文章的其他句子。"""
    found = set()
    chunks = set(chunks)
    extracted = list(extracted)
    for unit in annotation.get('evidence_units', []):
        group = unit.get('equivalence_group') or unit['unit_id']
        for support in unit['supports']:
            cid, start, end = support['chunk_id'], support['start'], support['end']
            if corpus is not None:
                text = corpus[cid]['text']
                if text[start:end] != support['quote']:
                    raise ValueError('Annotation quote does not match original chunk')
            if cid in chunks or any(e['candidate_id'] == cid and e['start'] <= start and e['end'] >= end
                                   for e in extracted):
                found.add(group)
    return found


def annotation_metrics(annotation, stages, *, corpus=None):
    """未来人工标签入口；模板未完成时整句级/冲突级指标为NA。"""
    ready = (annotation.get('label_tier') == 'gold' and annotation.get('annotation_status') == 'adjudicated')
    complete = ready and annotation.get('evidence_set_complete') is True
    units = {u.get('equivalence_group') or u['unit_id'] for u in annotation.get('evidence_units', [])}
    alias = {u['unit_id']: u.get('equivalence_group') or u['unit_id'] for u in annotation.get('evidence_units', [])}
    sets = [{alias[u] for u in s} for s in annotation.get('sufficient_evidence_sets', [])]
    pairs = [(alias[p['left_unit']], alias[p['right_unit']]) for p in annotation.get('relations', [])
             if p['relation'] == 'contradiction' and p['status'] == 'confirmed']
    found = {name: hit_units(annotation, corpus=corpus, **value) for name, value in stages.items()} if ready else {name:set() for name in stages}
    result = {}
    for name, got in found.items():
        result[name] = dict(coverage=coverage(got, units, complete=complete),
                            best_sufficient_set_coverage=requirement_coverage(got, sets, complete=ready and annotation.get('sufficiency_sets_complete') is True),
                            requirement_coverage=evidence_requirement_coverage(got, annotation.get('requirements'), complete=ready and annotation.get('sufficiency_sets_complete') is True, alias=alias),
                            missing_units=missing_units(got, sets, complete=ready and annotation.get('sufficiency_sets_complete') is True),
                            conflict_pair_coverage=conflict_pair_coverage(got, pairs, complete=ready and annotation.get('conflict_pairs_complete') is True))
    result['setr_retention'] = retention(found.get('retrieved', []), found.get('selected', []), units, complete=complete)
    return result


def average(items):
    values = [x['value'] for x in items if x.get('value') is not None]
    return dict(value=mean(values) if values else None, eligible=len(values), total=len(items),
                reason=None if values else 'no_eligible_annotations_or_logs')
