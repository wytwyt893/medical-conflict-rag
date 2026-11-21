"""Recover row Evidence Units from frozen XML/source_map, never from model guesses."""
from __future__ import annotations

from collections import defaultdict
from importlib import import_module
import re

P=import_module('experiments.02_research.07_treerag_reproduction.pilot')
A=import_module('experiments.02_research.07_treerag_reproduction.content_audit')
CH=import_module('experiments.03_benchmark.tempomed.prepare_tempomed_context')
from medical_conflict_rag.contracts import IdentityError


def origin_key(origin):
    return (origin['kind'],origin['passage_id'],tuple(origin.get('node_path',[])),origin.get('slot'))


def covers(intervals,start,end):
    cursor=start
    for a,b in sorted(intervals):
        if b<=cursor:continue
        if a>cursor:return False
        cursor=max(cursor,b)
        if cursor>=end:return True
    return cursor>=end


class SpanRegistry:
    def __init__(self,candidates,reader=None):
        self.candidates={c.candidate_id:c for c in candidates}
        if len(self.candidates)!=len(candidates):raise IdentityError('Duplicate canonical Chunk ID')
        self.spans=defaultdict(list);self.reader=reader or A.OriginalSources()
        self.checked_fragments=sum(self.reader.verify(c) for c in candidates)
        for c in candidates:
            for m in c.structure_refs['source_map']:
                if m['origin'] is None:continue
                self.spans[origin_key(m['origin'])].append(dict(chunk_id=c.candidate_id,
                    chunk_start=m['render_start'],chunk_end=m['render_end'],origin=m['origin'],role=m['role']))

    def resolve(self,origin):
        doc=origin['passage_id'].split(':sha:',1)[0]
        candidates=[c for c in self.candidates.values() if c.source.document_id==doc
            and c.structure_refs['source_sha256'] in origin['passage_id']]
        if not candidates:raise IdentityError('Source outside the frozen input')
        key,ps=self.reader.passages(candidates[0]);number=int(origin['passage_id'].rsplit(':',1)[1]);p=ps[number]
        if origin['kind']=='passage':text=p['text']
        elif origin['kind']=='xml_text':
            xml_key=(key,number)
            if xml_key not in self.reader.xml:
                self.reader.xml[xml_key]=CH.ET.fromstring(p['infons']['xml'])
            node=CH.node_at(self.reader.xml[xml_key],origin['node_path'])
            text=getattr(node,origin['slot']) or ''
        else:raise IdentityError('Unknown origin kind')
        a,b=origin['char_start'],origin['char_end']
        if not 0<=a<b<=len(text):raise IdentityError('Invalid original node coordinates')
        return text[a:b]

    def source_links(self,origin):
        links=[];a,b=origin['char_start'],origin['char_end']
        for m in self.spans.get(origin_key(origin),[]):
            o=m['origin'];left=max(a,o['char_start']);right=min(b,o['char_end'])
            if left>=right:continue
            start=m['chunk_start']+left-o['char_start'];end=start+right-left
            quote=self.candidates[m['chunk_id']].text[start:end]
            trimmed=dict(origin,char_start=left,char_end=right)
            if quote!=self.resolve(trimmed):raise IdentityError('Chunk/XML span does not roundtrip')
            links.append(dict(chunk_id=m['chunk_id'],start=start,end=end,quote=quote,
                origin_start=left,origin_end=right))
        return links

    def exact(self,pieces):
        text,maps=CH.render_maps(pieces);spans=[];complete=True
        for m in maps:
            o=m['origin']
            if o is None:continue
            if self.resolve(o)!=text[m['render_start']:m['render_end']]:
                raise IdentityError('Restored XML text differs from exact source')
            links=self.source_links(o)
            covered=covers([(x['origin_start'],x['origin_end']) for x in links],o['char_start'],o['char_end'])
            complete=complete and covered
            spans.append(dict(unit_start=m['render_start'],unit_end=m['render_end'],origin=o,
                quote=text[m['render_start']:m['render_end']],chunk_links=links,covered_by_frozen_chunks=covered))
        return dict(text=text,source_spans=spans,complete=complete and bool(spans))


def is_unit_covered(unit,chunk_ids,*,include_context=True):
    """A partly retrieved multi-Chunk row is not a recalled full Evidence Unit."""
    if unit['extraction_status']!='supported':return None
    spans=list(unit['source_spans'])
    if include_context:
        spans += [s for c in unit['context'] for s in c['source_spans']]
    if not spans:return None
    for s in spans:
        o=s['origin'];ranges=[(x['origin_start'],x['origin_end']) for x in s['chunk_links'] if x['chunk_id'] in chunk_ids]
        if not covers(ranges,o['char_start'],o['char_end']):return False
    return True


def recover(candidates,*,reader=None):
    registry=SpanRegistry(candidates,reader=reader);occurrences=defaultdict(list);tables={};row_refs=defaultdict(list)
    navigation=[];unresolved=[]
    for c in candidates:
        if c.structure_refs.get('kind')!='table':
            body=[m for m in c.structure_refs['source_map'] if m['origin'] is not None and m['role']=='body']
            exact=registry.exact(CH.join_pieces([[dict(text=c.text[m['render_start']:m['render_end']],origin=m['origin'],role=m['role'])] for m in body],'\n'))
            quote=exact['text'];spans=exact['source_spans']
            navigation.append(dict(unit_id='nav:'+P.T.digest([c.candidate_id])[:24],kind='navigation_caption',
                parent_chunk_ids=[c.candidate_id],document_id=c.source.document_id,version=c.source.version,
                source_key=list(P.T.source_key(c)),source_row_ids=[],source_spans=spans,
                evidence_quote=quote or c.text,context=[],columns=[],topic=None,population=None,
                intervention=None,comparator=None,recommendation=None,
                extraction_status='navigation_only_not_medical_evidence',unresolved_reasons=[],
                human_verified=False,equivalence_id='nav:'+P.T.digest([P.T.source_key(c),c.text])[:24]))
            continue
        primary=c.structure_refs['primary_passage_ids']
        if len(primary)!=1:
            unresolved.append(dict(chunk_id=c.candidate_id,reason='multiple_primary_tables_require_review'));continue
        pid=primary[0];key,passages=registry.reader.passages(c);n=int(pid.rsplit(':',1)[1]);passage=passages[n]
        if pid not in tables:
            grid=CH.table_grid(dict(passage_id=pid,infons_as_released=passage['infons']))
            tables[pid]=dict(grid=grid,source_key=list(P.T.source_key(c)),document_id=c.source.document_id,
                version=c.source.version,xml_digest=P.T.digest(passage['infons']['xml']),
                table_id=passage['infons'].get('id'),source_path=c.structure_refs['source_path'])
        for match in re.finditer(r'^Row (\d+): ',c.text,re.M):
            number=int(match.group(1));r=number-1;grid=tables[pid]['grid']
            if not 0<=r<len(grid['rows']):raise IdentityError('Rendered row number outside original XML')
            expected=f'Row {number}: '+CH.rendered(grid['rows'][r])
            exact=c.text.startswith(expected,match.start())
            row_refs[pid,r].append(dict(chunk_id=c.candidate_id,chunk_start=match.start(),
                chunk_end=match.start()+len(expected) if exact else None,whole_rendered_row_present=exact))
            occurrences[pid].append(r)
    units=[];excluded=[]
    for pid,table in tables.items():
        grid=table['grid'];available=set(occurrences[pid]);categories={}
        for r in sorted(available):
            cells=[cell for cell in grid['source_cells'] if cell['row']==r]
            if r in grid['header_rows'] or (len(cells)==1 and cells[0]['colspan']>=grid['width']):
                exact=registry.exact(grid['rows'][r]);kind='table_header' if r in grid['header_rows'] else 'topic_heading'
                excluded.append(dict(document_id=table['document_id'],passage_id=pid,row_number=r+1,
                    kind=kind,text=exact['text'],is_independent_medical_evidence=False))
                if kind=='topic_heading':categories[r]=exact
        for r in sorted(available):
            if r in grid['header_rows'] or r in categories:continue
            row=registry.exact(grid['rows'][r]);context=[]
            for hr in grid['header_rows']:
                head=registry.exact(grid['rows'][hr])
                if head['complete']:context.append(dict(kind='column_header',passage_id=pid,row_number=hr+1,**head))
            earlier=[n for n in categories if n<r]
            if earlier:
                n=max(earlier);heading=categories[n]
                if heading['complete']:context.append(dict(kind='topic_heading',passage_id=pid,row_number=n+1,**heading))
            # Keep actual cell text, including rowspan inheritance. No medical inference.
            cell_specs=[]
            for col in range(grid['width']):
                cells=[cell for cell in grid['source_cells'] if cell['row']<=r<cell['row']+cell['rowspan']
                    and cell['col']<=col<cell['col']+cell['colspan']]
                if len(cells)!=1:
                    cell_specs.append(dict(column=col+1,text=None,source_spans=[],complete=False));continue
                cell=cells[0];exact=registry.exact(cell['pieces'])
                cell_specs.append(dict(column=col+1,source_row_number=cell['row']+1,
                    inherited_via_rowspan=(cell['row']!=r),**exact))
            headers=[CH.rendered(grid['rows'][hr]) for hr in grid['header_rows']]
            treatment=any('Population' in h and 'Intervention' in h for h in headers)
            pico=any('PICO question' in h and 'Recommendation' in h for h in headers)
            known_layout=treatment or pico
            complete=row['complete'] and known_layout and not grid['flags']
            # Sharing an inherited Population cell is not the same as containing this recommendation row.
            parents=[c.candidate_id for c in candidates if c.candidate_id in {x['chunk_id'] for x in row_refs[pid,r]}]
            backlinks=[c.candidate_id for c in candidates if c.candidate_id in {
                x['chunk_id'] for s in row['source_spans'] for x in s['chunk_links']}]
            if not parents:raise IdentityError('Row has no original Chunk mapping')
            value=lambda n:dict(value=cell_specs[n-1]['text'],source_column=n) if cell_specs[n-1]['complete'] else None
            reasons=[]
            if not row['complete']:reasons.append('row_not_fully_available_in_frozen_chunks')
            if not known_layout:reasons.append('unknown_table_column_semantics')
            reasons+=grid['flags']
            units.append(dict(unit_id='eu:'+P.T.digest([table['source_key'],pid,r+1])[:24],
                kind='table_recommendation',document_id=table['document_id'],version=table['version'],
                source_key=table['source_key'],source_path=table['source_path'],parent_chunk_ids=parents,
                source_span_backlink_chunk_ids=backlinks,
                source_row_ids=[pid+':row:'+str(r+1)],passage_id=pid,row_number=r+1,
                source_spans=row['source_spans'],row_occurrences_in_chunks=row_refs[pid,r],
                evidence_quote=row['text'] if row['complete'] else None,
                visible_chunk_fallbacks=[dict(chunk_id=x['chunk_id'],start=x['chunk_start'],end=x['chunk_end']) for x in row_refs[pid,r]],
                columns=cell_specs,context=context,table_layout='treatment' if treatment else 'pico_recommendation' if pico else 'unknown',
                topic=None,population=value(1) if treatment else None,
                intervention=value(3) if treatment else None,comparator=None,
                recommendation=value(3) if pico else None,
                recommendation_code_as_reported=value(4) if treatment else value(4) if pico else None,
                evidence_grade_as_reported=value(5) if known_layout else None,
                extraction_status='supported' if complete else 'unresolved',unresolved_reasons=reasons,
                human_verified=False,semantic_normalization_verified=False,
                equivalence_id='roweq:'+P.T.digest([table['source_key'],table['xml_digest'],r+1])[:24]))
    for u in units:
        if u['extraction_status']=='supported' and not is_unit_covered(u,set(registry.candidates)):
            raise IdentityError('A supported row is not fully covered by frozen Chunks')
    covered={cid for u in units+navigation for cid in u['parent_chunk_ids']}
    for c in candidates:
        if c.candidate_id not in covered and c.candidate_id not in {r['chunk_id'] for r in unresolved}:
            unresolved.append(dict(chunk_id=c.candidate_id,reason='no_clinical_row_or_navigation_unit'))
    # Additional unresolved tables are retained as canonical fallback, never discarded.
    summary=dict(canonical_chunks=len(candidates),clinical_units=len(units),navigation_units=len(navigation),
        supported_units=sum(u['extraction_status']=='supported' for u in units),
        unresolved_units=sum(u['extraction_status']=='unresolved' for u in units),
        distinct_clinical_row_equivalence_groups=len({u['equivalence_id'] for u in units}),
        chunks_with_unit_or_navigation=len(covered),fallback_chunks=unresolved,
        excluded_heading_rows=len(excluded),verified_original_fragments=registry.checked_fragments,
        rowspan_inherited_columns=sum(c.get('inherited_via_rowspan',False) for u in units for c in u['columns']),
        human_verified_units=0,medical_recall=None)
    return units+navigation,excluded,summary,registry
