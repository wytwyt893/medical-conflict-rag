"""Evidence-level metrics gated by complete human labels; no article-ID proxy recall."""
from importlib import import_module
U=import_module('experiments.02_research.07_treerag_reproduction.tree04_semantic_audit_v1.units')


def recall_at_k(chunk_ids,units,annotation,k):
    if annotation.get('human_verified') is not True or annotation.get('gold_complete') is not True:
        return dict(value=None,status='NA',reason='complete_human_evidence_labels_required')
    groups=annotation.get('required_evidence_groups',[])
    if not groups:return dict(value=None,status='NA',reason='no_required_evidence_groups')
    # Each group is a requirement with alternative acceptable unit IDs; repeated XML occurrences get no extra credit.
    by_id={u['unit_id']:u for u in units};seen=set();found=0
    for group in groups:
        aliases=tuple(sorted(set(group['alternative_unit_ids'])))
        if not aliases or not set(aliases)<=set(by_id):raise ValueError('Invalid human Evidence Unit IDs')
        key=tuple(sorted({by_id[uid]['equivalence_id'] for uid in aliases}))
        if key in seen:continue
        seen.add(key)
        statuses=[U.is_unit_covered(by_id[uid],set(chunk_ids[:k])) for uid in aliases]
        if any(s is None for s in statuses):return dict(value=None,status='NA',reason='unresolved_gold_unit')
        found+=any(statuses)
    return dict(value=found/len(seen),matched_requirements=found,total_requirements=len(seen),
        status='human_evidence',grain='question_required_evidence_groups',k=k)


def condition_status(facet,query_conditions):
    if not query_conditions:return 'unknown'
    given=facet['conditions'];unknown=False
    for dim,value in query_conditions.items():
        if dim not in given:unknown=True
        elif given[dim]['value']!=value:return 'incompatible'
    return 'unknown' if unknown else 'matched'


def budgeted_prefix(chunk_ids,token_counts,budget):
    kept=[];used=0
    for cid in chunk_ids:
        if cid in kept:raise ValueError('Expected ranked unique canonical Chunk IDs')
        if used+token_counts[cid]>budget:break
        used+=token_counts[cid];kept.append(cid)
    return dict(chunk_ids=kept,tokens=used,token_budget=budget,
        policy='ranked_prefix_stop_before_first_over_budget; no_text_truncation')
