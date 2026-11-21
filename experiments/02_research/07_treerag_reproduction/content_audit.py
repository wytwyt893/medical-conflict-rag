#!/usr/bin/env python3
"""Read-only source comparison of Tree04; assistant notes are not human medical Gold."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from html import escape
from importlib import import_module
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
P = import_module('experiments.02_research.07_treerag_reproduction.pilot')
E = import_module('scripts.experiments')

# Fixed-case, assistant-authored navigation review; never supplied to a model or used as training labels.
# Each evidence phrase must occur verbatim in the specified actual input chunk.
NOTES = {
    ('group_2', 1): ('overly_broad_title', '标题为导论/PICO框架，实际块是具体重症及鼻咽样本问题。',
        [(1, 'severe or critical COVID-19'), (2, 'nasopharyngeal samples')]),
    ('group_2', 2): ('title_scope_not_grounded', '标题写重症，实际块的具体比较是唾液样本。', [(3, 'in saliva samples')]),
    ('group_2', 3): ('title_scope_not_grounded', '标题写鼻咽样本，实际原句明确排除鼻咽和唾液样本。',
        [(4, 'respiratory samples other than nasopharyngeal sample and saliva')]),
    ('group_2', 4): ('title_scope_not_grounded', '标题写唾液，实际块按症状起始不超过7天限定。', [(5, 'equal or less than 7-day onset')]),
    ('group_2', 5): ('title_scope_not_grounded', '标题写其他呼吸道样本，实际块涉及超过7天及儿童两个条件。',
        [(6, 'more than 7-day onset'), (6, 'children <12')]),
    ('group_2', 6): ('title_scope_not_grounded', '标题写不超过7天，实际块是年龄至少12岁。', [(7, 'patients ≥12')]),
    ('group_2', 7): ('title_scope_not_grounded', '标题写超过7天，实际块是重症风险人群。', [(8, 'at risk for severe illness')]),
    ('group_2', 8): ('title_scope_not_grounded', '标题写12岁以下，实际块是重症/危重症问题。', [(9, 'severe or critical COVID-19')]),
    ('group_2', 9): ('title_scope_not_grounded', '标题写至少12岁，实际块的具体比较是鼻咽样本。', [(10, 'nasopharyngeal samples')]),
    ('group_2', 10): ('title_scope_not_grounded', '标题写高风险，实际块的具体比较是唾液样本。', [(11, 'in saliva samples')]),
    ('group_2', 11): ('title_scope_not_grounded', '无症状儿童标题被贴到有症状、其他呼吸道样本的块。',
        [(12, 'with signs and symptoms compatible with COVID-19'), (12, 'respiratory samples other than nasopharyngeal sample and saliva')]),
    ('group_2', 12): ('title_scope_not_grounded', '无症状成人标题被贴到有症状且不超过7天的块。',
        [(13, 'with signs and symptoms compatible with COVID-19'), (13, 'equal or less than 7-day onset')]),
    ('group_2', 13): ('title_scope_not_grounded', '无症状高风险标题被贴到有症状、超过7天或儿童的块。',
        [(14, 'more than 7-day onset'), (14, 'children <12')]),
    ('group_2', 14): ('title_scope_not_grounded', '无症状鼻咽标题被贴到有症状且至少12岁的块。',
        [(15, 'patients ≥12'), (15, 'with signs and symptoms compatible with COVID-19')]),
    ('group_2', 15): ('title_scope_not_grounded', '无症状其他样本标题被贴到有症状高风险块。',
        [(16, 'with signs and symptoms compatible with COVID-19 at risk for severe illness')]),
    ('group_2', 16): ('title_too_narrow_for_group', '唾液标题覆盖10块，实际含儿童、成人、风险及多种样本条件。',
        [(17, 'asymptomatic children <12'), (20, 'nasopharyngeal samples'), (21, 'non-nasopharyngeal/non-saliva respiratory samples'), (21, 'in saliva samples')]),
    ('group_3', 2): ('mixed_population_under_specific_title', '门诊标题同时覆盖无需吸氧和需要吸氧的住院块。',
        [(3, 'Ambulatory cancer patients'), (4, 'no oxygen therapy (WHO 3)'), (7, 'oxygen therapy (WHO 4–7)')]),
    ('group_3', 3): ('mixed_population_under_specific_title', '无需吸氧住院标题混入需吸氧、抗凝、ECMO、未感染及门诊内容。',
        [(10, 'oxygen therapy (WHO 4–7)'), (13, 'on ECMO (WHO 7)'), (14, 'Uninfected cancer patients (WHO 0)'), (15, 'Ambulatory cancer patients')]),
    ('group_3', 4): ('mixed_population_under_specific_title', '需吸氧住院标题混入无需吸氧及门诊抗凝内容。',
        [(19, 'no oxygen therapy (WHO 3)'), (23, 'Ambulatory cancer patients'), (23, 'To prevent thromboembolic complications')]),
}


class OriginalSources:
    def __init__(self):
        self.documents = {}; self.xml = {}; self.files = {}; self.used_tables = set()

    def passages(self, candidate):
        refs = candidate.structure_refs
        key = (candidate.source.document_id, refs['source_sha256'])
        if key not in self.documents:
            file = P.ROOT / E.resolve_legacy(refs['source_path'])
            fp = P.fingerprint(file)
            if fp['sha256'] != refs['source_sha256']:
                raise P.IdentityError('Original BioC identity changed')
            raw = json.loads(file.read_text())
            collections = raw if isinstance(raw, list) else [raw]
            matches = [d for collection in collections for d in collection['documents']
                if str(d['passages'][0]['infons'].get('article-id_pmid')) == candidate.source.document_id.split(':')[1]]
            if len(matches) != 1:
                raise P.IdentityError('Ambiguous original PMID/document mapping')
            self.documents[key] = matches[0]['passages']; self.files[str(file)] = P.record(file)
        return key, self.documents[key]

    def verify(self, candidate):
        key, passages = self.passages(candidate); checked = 0
        for span in candidate.structure_refs['source_map']:
            origin = span['origin']
            if origin is None:
                continue
            expected_prefix = f'{candidate.source.document_id}:sha:{key[1]}:p:'
            if not origin['passage_id'].startswith(expected_prefix):
                raise P.IdentityError('Cross-source origin')
            number = int(origin['passage_id'][len(expected_prefix):]); passage = passages[number]
            if origin['kind'] == 'passage':
                text = passage['text']
            elif origin['kind'] == 'xml_text':
                xml_key = (key, number)
                self.used_tables.add(xml_key)
                if xml_key not in self.xml:
                    self.xml[xml_key] = ET.fromstring(passage['infons']['xml'])
                node = self.xml[xml_key]
                for child in origin['node_path']:
                    node = node[child]
                if origin['slot'] not in {'text', 'tail'}:
                    raise P.IdentityError('Unsupported XML text slot')
                text = getattr(node, origin['slot']) or ''
            else:
                raise P.IdentityError('Unsupported original coordinate kind')
            actual = candidate.text[span['render_start']:span['render_end']]
            if text[origin['char_start']:origin['char_end']] != actual:
                raise P.IdentityError('Original XML/passage quote mismatch')
            checked += 1
        return checked

    def duplicate_table_records(self):
        buckets=defaultdict(list)
        for key, number in sorted(self.used_tables):
            passage=self.documents[key][number];metadata=passage['infons']
            buckets[(key, metadata.get('file'), metadata.get('id'), P.T.digest(metadata['xml']))].append(
                dict(passage_number=number,offset_as_released=passage['offset']))
        return [dict(record_type='original_bioc_duplicate_table',document_id=key[0],source_sha256=key[1],
            table_file=file,table_id=table_id,xml_content_digest=xml_digest,occurrences=occurrences,
            conclusion='same_document_same_table_id_exact_same_xml_different_passages',data_deleted=False)
            for (key,file,table_id,xml_digest),occurrences in buckets.items() if len(occurrences)>1]


def evidence_quote(candidate, phrase):
    start = candidate.text.index(phrase); end = start + len(phrase)
    maps = [s for s in candidate.structure_refs['source_map'] if s['origin'] is not None
        and s['render_start'] < end and s['render_end'] > start]
    if not maps:
        raise P.IdentityError('Review phrase has no original source map')
    return dict(chunk_id=candidate.candidate_id, document_id=candidate.source.document_id,
        start=start, end=end, quote=candidate.text[start:end], source_map=maps)


def inspect(run, output):
    if (run.name != 'small_library_20261120_04' or not run.is_relative_to(P.ROOT/'artifacts/runs')
            or not output.is_relative_to(P.ROOT/'artifacts/runs') or output.is_relative_to(run)):
        raise ValueError('This fixed-case review is only for completed Tree04 and a new independent output')
    manifest = json.loads((run/'manifest.json').read_text())
    P.verify(manifest['source']+manifest['files']+manifest['code'])
    original_files = [P.record(f) for f in sorted(run.rglob('*')) if f.is_file()]
    candidates = P.T.load_corpus(run/'corpus.jsonl'); corpus = {c.candidate_id:c for c in candidates}
    sources = OriginalSources(); fragments = sum(sources.verify(c) for c in candidates)
    jobs = {j['job']:j for j in P.read_rows(run/'prepared_jobs.jsonl') if j['kind']=='grouping'}
    events = [e for e in P.read_rows(run/'events.jsonl') if e.get('grouping_protocol')=='boundaries_v1']
    if len(events) != 3 or not all(e['accepted'] for e in events):
        raise P.IdentityError('Expected three structurally accepted real grouping outputs')
    records = []; scopes = Counter(); different_titles = 0; duplicate_sets = 0
    for event in events:
        job = jobs[event['job']]; chunks = job['request']['chunks']; group_by_position = {}
        for number, group in enumerate(event['cpu_grouping_positions']['groups'], 1):
            positions = group['positions']
            fallback = ('no_obvious_local_mismatch', '标题与可见原文主题没有发现明显不符；不是完整医学质量验收。', [])
            finding, note, anchors = NOTES.get((event['job'],number), fallback)
            if (event['job'],number) not in NOTES:
                if event['job']=='group_1':
                    anchors=[(positions[0],chunks[positions[0]-1]['text'].splitlines()[-1])]
                elif number==1:
                    anchors=[(1,'Treatment Recommendations for cancer patients with COVID-19 by WHO Ordinal Scale Patient State.')]
                elif number==5:
                    anchors=[(26,'Therapeutic dose of UFH')]
            quotes = [evidence_quote(corpus[chunks[p-1]['candidate_id']], phrase) for p,phrase in anchors]
            for p in positions: group_by_position[p] = group['title']
            row = dict(record_type='group_review', job=event['job'], group_number=number,
                document_id=job['request']['source_key'][0], title=group['title'], positions=positions,
                finding=finding, note=note, evidence_quotes=quotes,
                chunk_sources=[dict(position=p,chunk_id=chunks[p-1]['candidate_id'],
                    primary_passage_ids=corpus[chunks[p-1]['candidate_id']].structure_refs['primary_passage_ids'],
                    body_rows=[dict(start=m.start(),end=m.end(),quote=m.group())
                        for m in re.finditer(r'^Row \d+:.*$',chunks[p-1]['text'],re.M)]) for p in positions],
                reviewer='assistant_read_only_source_comparison',human_verified=False,clinical_accuracy=None)
            records.append(row); scopes[finding]+=1
        buckets = defaultdict(list)
        for chunk in chunks: buckets[chunk['text']].append(chunk['position'])
        for positions in buckets.values():
            if len(positions)<2: continue
            titles = [group_by_position[p] for p in positions];different = len(set(titles))>1
            records.append(dict(record_type='same_document_exact_text_duplicates',job=event['job'],
                positions=positions,chunk_ids=[chunks[p-1]['candidate_id'] for p in positions],
                generated_titles=titles,generated_titles_differ=different,
                primary_passage_ids=[corpus[chunks[p-1]['candidate_id']].structure_refs['primary_passage_ids'] for p in positions],
                canonical_chunks_deleted=False,versions_merged=False))
            duplicate_sets+=1;different_titles+=different
    retrieval = []
    for row in P.read_rows(run/'retrieval_results.jsonl'):
        hits=row['hits']; unique={(h['candidate']['source']['document_id'],h['candidate']['source']['version'],h['candidate']['text']) for h in hits}
        item=dict(record_type='retrieval_content_diversity',question_id=row['question_id'],candidate_count=len(hits),
            distinct_source_texts=len(unique),duplicate_text_slots=len(hits)-len(unique),qa_accuracy=None)
        records.append(item);retrieval.append(item)
    duplicate_tables=sources.duplicate_table_records();records.extend(duplicate_tables)
    P.verify(original_files+list(sources.files.values()))
    if sum(scopes.values()) != 25:
        raise P.IdentityError('Fixed-case grouping output changed; notes must be reviewed again')
    output.mkdir(parents=True,exist_ok=False);P.write_rows(output/'content_review.jsonl',records)
    summary=dict(source_run=str(run.relative_to(P.ROOT)),source_files=original_files,
        original_bioc_files=list(sources.files.values()),audit_code=P.record(Path(__file__)),
        review_file=P.record(output/'content_review.jsonl'),groups=25,findings=dict(scopes),
        source_map_fragments_verified=fragments,same_document_exact_text_duplicate_sets=duplicate_sets,
        duplicate_table_records_in_original_bioc=len(duplicate_tables),
        duplicate_sets_with_different_generated_titles=different_titles,unique_texts=len({(c.source.document_id,c.text) for c in candidates}),
        human_verified=False,clinical_accuracy=None,semantic_cause_of_model_error='unknown',
        model_calls=0,gpu_used=False,api_calls=0,original_data_changed=False)
    P.write_json(output/'manifest.json',summary)
    P.verify(original_files+list(sources.files.values()))
    print(json.dumps({k:v for k,v in summary.items() if k not in {'source_files','original_bioc_files'}},ensure_ascii=False,indent=2))


def sample_review(run, audit, output):
    """Organize existing originals for viewing only; never change inputs or grant human approval."""
    if (run.name != 'small_library_20261120_04'
            or not run.is_relative_to(P.ROOT/'artifacts/runs')
            or not audit.is_relative_to(P.ROOT/'artifacts/runs')
            or not output.is_relative_to(P.ROOT/'artifacts/runs')
            or output.is_relative_to(run) or output.is_relative_to(audit)):
        raise ValueError('Review must be independent of the original run and audit')
    summary = json.loads((audit/'manifest.json').read_text())
    if summary['source_run'] != str(run.relative_to(P.ROOT)):
        raise P.IdentityError('Review/audit run mismatch')
    protected = summary['source_files'] + summary['original_bioc_files'] + [summary['review_file'], P.record(audit/'manifest.json')]
    P.verify(protected)
    candidates = P.T.load_corpus(run/'corpus.jsonl'); corpus = {c.candidate_id:c for c in candidates}
    records = P.read_rows(audit/'content_review.jsonl')
    groups = [r for r in records if r['record_type']=='group_review']
    jobs = [j for j in P.read_rows(run/'prepared_jobs.jsonl') if j['kind']=='grouping']
    if len(corpus)!=56 or len(groups)!=25 or len(jobs)!=3:
        raise P.IdentityError('Fixed Smoke sample size changed')
    sources=OriginalSources(); fragments=sum(sources.verify(c) for c in candidates)
    labels={'no_obvious_local_mismatch':'未见明显就地错配（仍待人工审）',
        'title_scope_not_grounded':'标题条件与本组原文不符', 'overly_broad_title':'标题过宽',
        'title_too_narrow_for_group':'标题过窄', 'mixed_population_under_specific_title':'不同人群/治疗条件混在组内'}
    h=lambda value:escape(str(value),quote=True)
    link=lambda job,p:f'<a href="#{h(job)}-p{p}">{p}</a>'
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Tree04 Smoke 原文与分组核对</title>',
        '<style>body{font:16px/1.6 system-ui;margin:24px auto;max-width:1200px;padding:0 20px;color:#203042}'
        'table{border-collapse:collapse;width:100%;margin:16px 0}td,th{border:1px solid #ccd3db;padding:8px;text-align:left;vertical-align:top}'
        'pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f8;padding:12px;max-height:550px;overflow:auto}'
        'code{overflow-wrap:anywhere}details{margin:12px 0}article{border:1px solid #ccd3db;border-radius:8px;padding:14px;margin:18px 0}'
        'a{color:#075da8}.warning{background:#fff0cf;padding:12px}.muted{color:#566573}blockquote{border-left:3px solid #d39a25;padding-left:12px}'
        '</style><body><h1>Tree04 Smoke：原文、标题与分组核对</h1>',
        '<p class="warning">这是既有56块/25组的只读整理。保留原始ID、正文、顺序和全部重复块；没有重新分组、去重或生成新标题。'
        '以下问题说明是助手对照原文的检查记录，不是人工医学Gold。人工审核状态全部待审。</p>',
        '<p>56块来自3篇文献的局部章节/图表，只有30种不同正文。26对同来源重复正文全部保留；不能据此推断全库重复比例。</p>',
        '<nav><a href="#sources">按来源查看56块</a> · <a href="#groups">核对25个生成组</a> · <a href="#duplicates">原始重复表</a></nav>',
        '<h2>本次检查分开看什么</h2><table><tr><th>检查</th><th>当前状态</th></tr>'
        '<tr><td>编号、连续边界、归属完整性</td><td>3个章节组结构通过；56块恰好各归属一次。</td></tr>'
        '<tr><td>标题是否能描述实际组员</td><td>14组具体条件不符，另1组过宽、1组过窄。</td></tr>'
        '<tr><td>组员是否混了不同条件</td><td>3组明显混入门诊/住院/吸氧等不同条件。</td></tr>'
        '<tr><td>没有明显就地错配</td><td>6组，包含4个简单图注；不是医学准确率。</td></tr></table><h2 id="sources">按原始来源查看</h2>']
    assigned=set(); unique=set(); counts=[]
    for job in jobs:
        jid=job['job']; chunks=job['request']['chunks']; doc=job['request']['source_key'][0]
        members={}; aliases=defaultdict(list)
        for group in [g for g in groups if g['job']==jid]:
            for p in group['positions']:
                if p in members: raise P.IdentityError('Duplicate generated membership')
                members[p]=group
        if sorted(members)!=list(range(1,len(chunks)+1)):
            raise P.IdentityError('Incomplete generated membership')
        for chunk in chunks:
            c=corpus[chunk['candidate_id']]
            if c.text!=chunk['text'] or c.source.document_id!=doc:
                raise P.IdentityError('Prepared Chunk/source mismatch')
            aliases[(doc,c.source.version,c.text)].append(chunk['position'])
        counts.append(dict(job=jid,document_id=doc,chunk_count=len(chunks),distinct_texts=len(aliases)))
        html.append(f'<h3>{h(jid)} · {h(doc)} · {len(chunks)}块 / {len(aliases)}种正文</h3>')
        for chunk in chunks:
            p=chunk['position'];c=corpus[chunk['candidate_id']];group=members[p]
            if c.candidate_id in assigned: raise P.IdentityError('Original Chunk appears in multiple jobs')
            assigned.add(c.candidate_id); unique.add((doc,c.source.version,c.text))
            refs=c.structure_refs; dup=aliases[(doc,c.source.version,c.text)]
            same='、'.join(link(jid,n) for n in dup if n!=p) or '无'
            row_text='\n'.join(m.group() for m in re.finditer(r'^Row \d+:.*$',c.text,re.M))
            html.extend([f'<article id="{h(jid)}-p{p}"><b>位置{p}</b> · <code>{h(c.candidate_id)}</code>',
                f'<p>当前生成标题：<a href="#{h(jid)}-g{group["group_number"]}">{h(group["title"])}</a><br>'
                f'同篇同版本相同正文的位置：{same}<br>来源文件：<code>{h(refs["source_path"])}</code><br>'
                f'原始段落ID：<code>{h(refs["primary_passage_ids"])}</code></p>'])
            if row_text: html.append(f'<details open><summary>本块实际表格行</summary><pre>{h(row_text)}</pre></details>')
            html.extend([f'<details><summary>完整原始Chunk（含重复表头/注释）</summary><pre>{h(c.text)}</pre></details>',
                f'<details><summary>原始来源映射与XML位置</summary><pre>{h(json.dumps(refs,ensure_ascii=False,indent=2))}</pre></details></article>'])
    if assigned!=set(corpus): raise P.IdentityError('Review did not preserve every original Chunk')
    html.append('<h2 id="groups">25个原始生成组</h2><p>标题、边界和成员均沿用04原输出；尚未人工修改或批准。</p>')
    for group in groups:
        jid=group['job'];gid=group['group_number']
        html.extend([f'<article id="{h(jid)}-g{gid}"><b>{h(jid)} / 第{gid}组：{h(group["title"])}</b>',
            f'<p>原始位置：{"、".join(link(jid,p) for p in group["positions"])}<br>'
            f'检查类别：{h(labels[group["finding"]])}<br>{h(group["note"])}</p>'])
        for q in group['evidence_quotes']:
            c=corpus[q['chunk_id']]
            if c.text[q['start']:q['end']]!=q['quote']:raise P.IdentityError('Review quote mismatch')
            html.append(f'<blockquote>{h(q["quote"])}<br><small>{h(q["chunk_id"])} · Chunk内位置[{q["start"]}, {q["end"]})</small></blockquote>')
        html.append('<p class="muted">人工审核：待审。当前没有已确认的人工作为Gold标签。</p></article>')
    html.append('<h2 id="duplicates">原始BioC重复表登记（未删除或合并）</h2>')
    for r in records:
        if r['record_type']=='original_bioc_duplicate_table':
            html.append(f'<pre>{h(json.dumps(r,ensure_ascii=False,indent=2))}</pre>')
    provenance=dict(source_run=summary['source_run'],source_audit=str(audit.relative_to(P.ROOT)),
        inputs=protected,code=P.record(Path(__file__)),jobs=counts,chunks=len(assigned),distinct_texts=len(unique),
        groups=len(groups),source_map_fragments_verified=fragments,human_verified=False,
        model_calls=0,api_calls=0,gpu_used=False,original_data_changed=False)
    html.extend(['<h2>复核依据</h2><details><summary>文件Hash与只读检查</summary>',
        f'<pre>{h(json.dumps(provenance,ensure_ascii=False,indent=2))}</pre></details></body></html>'])
    P.verify(protected+list(sources.files.values()))
    output.mkdir(parents=True,exist_ok=False)
    (output/'review.html').write_text('\n'.join(html),encoding='utf-8')
    P.verify(protected+list(sources.files.values()))
    print(f'Review: {output.relative_to(P.ROOT)}/review.html; 56 originals / 30 distinct texts / 25 groups; original hashes unchanged; no GPU/API')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--review-audit',type=Path,help='Organize an existing read-only audit into one standalone HTML page')
    args=parser.parse_args()
    if args.review_audit:
        sample_review(args.run.resolve(),args.review_audit.resolve(),args.output.resolve())
    else:
        inspect(args.run.resolve(),args.output.resolve())
