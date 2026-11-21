"""CPU-only original-Evidence-Unit output adapter. No models or SetR changes."""
from __future__ import annotations
from importlib import import_module
import re

C=import_module('experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.common')


def verify_segment(segment,registry):
    for s in segment['source_spans']:
        if registry.resolve(s['origin'])!=s['quote'] or segment['text'][s['unit_start']:s['unit_end']]!=s['quote']:
            raise ValueError('Direct segment/XML identity mismatch')
        o=s['origin']
        if not C.U.covers([(x['origin_start'],x['origin_end']) for x in s['chunk_links']],o['char_start'],o['char_end']):
            raise ValueError('Direct context lies outside frozen 56 Chunks')


def build_units(candidates,units,registry):
    by_chunk={c.candidate_id:c for c in candidates};out=[]
    for u in units:
        parent=by_chunk[u['parent_chunk_ids'][0]];contexts=[];reasons=[];warnings=[]
        if u['kind']=='table_recommendation':
            spans=C.source_context(u,registry,by_chunk)
            for s in parent.structure_refs['source_map']:
                if s['role']=='heading' and s['origin'] is not None:
                    text=parent.text[s['render_start']:s['render_end']]
                    contexts.append(dict(kind='article_or_section_heading',text=text,source_spans=[dict(
                        unit_start=0,unit_end=len(text),origin=s['origin'],quote=text,
                        chunk_links=registry.source_links(s['origin']))]))
            for k in ('K1','H1','T1'):
                if k in spans:contexts.append(dict(kind=spans[k]['kind'],text=spans[k]['text'],source_spans=spans[k]['source_spans']))
            # Include every real table footnote. Do not use query relevance to drop warnings.
            _,passages=registry.reader.passages(parent)
            table=passages[int(u['passage_id'].rsplit(':',1)[1])]
            for i,p in enumerate(passages):
                if p.get('infons',{}).get('id')!=table['infons'].get('id') or p.get('infons',{}).get('type')!='table_footnote':continue
                text=p.get('text','')
                if not text:continue
                origin=dict(kind='passage',passage_id=u['passage_id'].rsplit(':',1)[0]+':'+str(i),char_start=0,char_end=len(text))
                links=registry.source_links(origin)
                if not C.U.covers([(x['origin_start'],x['origin_end']) for x in links],0,len(text)):
                    reasons.append('table_footnote_not_fully_in_frozen_scope');continue
                contexts.append(dict(kind='table_footnote',text=text,source_spans=[dict(unit_start=0,unit_end=len(text),
                    origin=origin,quote=text,chunk_links=links)]))
            if 'H1' not in spans:reasons.append('missing_native_column_header')
            if 'K1' not in spans:reasons.append('missing_native_table_caption')
            if u['extraction_status']!='supported' or any(not x['complete'] for x in u['columns']):reasons.append('incomplete_row_or_inherited_cell')
            if re.search(r'\b(?:see before|see above|as above|see text|see table|see below)\b',u['evidence_quote'] or '',re.I):
                reasons.append('unresolved_explicit_local_reference')
            # Do not translate A/D into a clinical recommendation direction from general knowledge.
            if u['table_layout']=='treatment':
                warnings.append('SoR/QoE_codes_preserved_verbatim_but_full_code_meanings_need_human_review')
            row=dict(kind='recommendation_row',text=u['evidence_quote'] or '',source_spans=u['source_spans'])
        else:
            row=dict(kind='navigation_caption',text=u['evidence_quote'],source_spans=u['source_spans'])
        for s in contexts+[row]:verify_segment(s,registry)
        # Exact textual sharing is local to the immutable document/version/source hash.
        for s in contexts:
            s['context_id']='ctx:'+C.P.T.digest([u['source_key'],s['kind'],s['text']])[:20]
        out.append(dict(unit_id=u['unit_id'],equivalence_id=u['equivalence_id'],document_id=u['document_id'],
            kind=u['kind'],source_key=u['source_key'],source_path_as_recorded=u.get('source_path'),
            raw_source_files=[r for r in registry.reader.files.values() if r['sha256']==u['source_key'][3]],
            parent_chunk_ids=u['parent_chunk_ids'],source_row_ids=u['source_row_ids'],row_number=u.get('row_number'),
            columns=u.get('columns',[]),row=row,contexts=contexts,context_incomplete=bool(reasons),
            unresolved_reasons=reasons,warnings=warnings,medical_self_contained=None,human_verified=False,
            source_spans=u['source_spans'],condition_observations=conditions(u)))
    return out


def conditions(unit):
    """Finite explicit wording, not Qwen labels or human-confirmed medical conditions."""
    if unit['kind']!='table_recommendation':return []
    n=1 if unit['table_layout']=='treatment' else 2
    cell=next(x for x in unit['columns'] if x['column']==n);t=cell['text'] or '';result=[]
    patterns=[('setting','ambulatory',r'\bAmbulatory\b'),('setting','hospitalized',r'\bHospitali[sz]ed\b'),
        ('oxygen_status','no_oxygen_therapy',r'\bno oxygen therapy\b'),
        ('who_scale',None,r'\bWHO \d+(?:[–−-]\d+)?')]
    for field,value,pattern in patterns:
        for m in re.finditer(pattern,t,re.I):
            result.append(dict(field=field,value=value or m.group(),quote=m.group(),cell_column=n,
                cell_start=m.start(),cell_end=m.end(),source_spans=cell['source_spans'],human_verified=False))
    for m in re.finditer(r'\boxygen therapy\b',t,re.I):
        if re.search(r'\bno\s*$',t[:m.start()],re.I):continue
        result.append(dict(field='oxygen_status',value='oxygen_therapy',quote=m.group(),cell_column=n,
            cell_start=m.start(),cell_end=m.end(),source_spans=cell['source_spans'],human_verified=False))
    return result


def build_groups(cached_groups,direct_units):
    by_id={u['unit_id']:u for u in direct_units};out=[]
    for g in cached_groups:
        aliases=[by_id[uid] for uid in g['alias_unit_ids']];rep=aliases[0]
        signature=lambda u:(u['row']['text'],[(s['kind'],s['text']) for s in u['contexts']],u['context_incomplete'],u['unresolved_reasons'])
        if any(signature(x)!=signature(rep) for x in aliases):raise ValueError('Cached aliases have different direct context; do not silently merge')
        out.append(dict(group_id=g['group_id'],alias_unit_ids=g['alias_unit_ids'],parent_chunk_ids=g['parent_chunk_ids'],
            representative=rep,kind=rep['kind']))
    if {u for g in out for u in g['alias_unit_ids']}!=set(by_id):raise ValueError('Direct alias identity lost')
    return out


def render(groups,*,share_context=True):
    """Full row text, all original context, and compact visible citations count toward budget."""
    parts=[];seen=set();references=[]
    for g in groups:
        u=g['representative'];refs=[]
        for s in u['contexts']:
            cid=s['context_id'];refs.append(cid)
            if not share_context or cid not in seen:
                parts.append('['+cid+']\n'+s['text']);seen.add(cid)
        citation=f"[{u['document_id']} | {u['unit_id']} | Row {u['row_number']} | {' '.join(refs)}]"
        if u['kind']=='navigation_caption':citation=f"[NAVIGATION ONLY | {u['document_id']} | {u['unit_id']}]"
        parts.append(citation+'\n'+u['row']['text'])
        references.append(dict(group_id=g['group_id'],alias_unit_ids=g['alias_unit_ids'],
            parent_chunk_ids=g['parent_chunk_ids'],context_ids=refs,kind=u['kind'],context_incomplete=u['context_incomplete']))
    return '\n\n'.join(parts),references


def pack(ranked,groups,token_counter,*,budget=4096,share_context=True):
    by_id={g['group_id']:g for g in groups}
    if len(ranked)!=len(by_id) or {r['id'] for r in ranked}!=set(by_id):raise ValueError('Missing or unknown direct ranks')
    selected=[];text='';tokens=0;blocked=None
    for hit in ranked:
        group=by_id[hit['id']];trial,_=render(selected+[group],share_context=share_context)
        size=token_counter(trial)
        if size>budget:blocked=hit['id'];break
        selected.append(group);text=trial;tokens=size
    _,refs=render(selected,share_context=share_context)
    return dict(text=text,tokens=tokens,token_budget=budget,selected_group_ids=[g['group_id'] for g in selected],
        references=refs,blocked_group=blocked,share_context=share_context,
        ranking_policy='cached BGE row cosine; stable original group order; prefix stop, no row clipping or query filtering',
        final_unit_count=len(selected),medical_rows=sum(g['kind']=='table_recommendation' for g in selected),
        navigation_count=sum(g['kind']=='navigation_caption' for g in selected))


def segment_present(segment,chunk_ids):
    for s in segment['source_spans']:
        o=s['origin'];ranges=[(x['origin_start'],x['origin_end']) for x in s['chunk_links'] if x['chunk_id'] in chunk_ids]
        if not C.U.covers(ranges,o['char_start'],o['char_end']):return False
    return bool(segment['source_spans'])


def delivery(direct_units,*,chunk_ids=None,group_ids=None,groups=None):
    """Report mechanical coverage separately from medical interpretability."""
    selected_aliases=set()
    if group_ids is not None:
        selected_aliases={u for g in groups if g['group_id'] in group_ids for u in g['alias_unit_ids']}
    records=[]
    for u in direct_units:
        if u['kind']!='table_recommendation':continue
        if chunk_ids is None:
            row=all_context=u['unit_id'] in selected_aliases
            observed=len(u['condition_observations']) if row else 0
        else:
            row=segment_present(u['row'],chunk_ids)
            all_context=row and all(segment_present(s,chunk_ids) for s in u['contexts'])
            observed=sum(segment_present(dict(source_spans=o['source_spans']),chunk_ids) for o in u['condition_observations'])
        records.append(dict(unit_id=u['unit_id'],equivalence_id=u['equivalence_id'],row_present=row,
            required_source_context_present=all_context,context_incomplete=u['context_incomplete'],
            missing_context_kinds=[] if chunk_ids is None and row else sorted({s['kind'] for s in u['contexts']
                if chunk_ids is None or not segment_present(s,chunk_ids)}),
            unresolved_reasons=u['unresolved_reasons'],explicit_condition_observations_retained=observed,
            medical_self_contained=None))
    return records


def recall(covered_ids,annotation,by_unit):
    if annotation.get('human_verified') is not True or annotation.get('gold_complete') is not True or not annotation.get('reviewer'):
        return None
    req=annotation.get('required_evidence_groups',[])
    if not req:return None
    eq={by_unit[u]['equivalence_id'] for u in covered_ids};found=[];seen=set()
    for r in req:
        wanted={by_unit[u]['equivalence_id'] for u in r['alternative_unit_ids']}
        if not wanted:raise ValueError('Empty Gold alternative group')
        key=tuple(sorted(wanted))
        if key in seen:continue
        seen.add(key);found.append(bool(eq & wanted))
    return sum(found)/len(found)


def lexical_relation(observations,requirements):
    """Condition differences are review flags, never automatically clinical errors."""
    if not requirements:return 'unknown'
    given={o['field']:o['value'] for o in observations};unknown=False
    for field,wanted in requirements.items():
        if field not in given:unknown=True;continue
        if given[field]==wanted:continue
        if field=='who_scale':
            def interval(v):
                m=re.fullmatch(r'WHO (\d+)(?:[–−-](\d+))?',v)
                return (int(m[1]),int(m[2] or m[1])) if m else None
            a,b=interval(given[field]),interval(wanted)
            if a and b and (a[1]<b[0] or b[1]<a[0]):return 'different_explicit_condition'
            unknown=True;continue
        return 'different_explicit_condition'
    return 'unknown' if unknown else 'wording_matches'
