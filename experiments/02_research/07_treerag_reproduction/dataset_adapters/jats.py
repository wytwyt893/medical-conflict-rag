"""Read-only JATS registry. Offsets address parsed XML text/tail, never file bytes."""
from __future__ import annotations
from collections import Counter
from importlib import import_module
import hashlib,json,xml.etree.ElementTree as ET

def tag(n):return n.tag.rsplit('}',1)[-1]
def txt(n):return ''.join(n.itertext())
def key(*v):return hashlib.sha256(json.dumps(v,ensure_ascii=False).encode()).hexdigest()[:24]

class Registry:
    def __init__(self,path):
        self.root=ET.parse(path).getroot()
        self.article=next(n for n in self.root.iter() if tag(n)=='article')
        self.paths={};self.parents={};self.ranges={};self.segments=[];parts=[];pos=0
        def visit(n,path):
            nonlocal pos
            self.paths[n]=path;start=pos
            if n.text:
                self.segments.append(dict(node_path=path,slot='text',start=pos,end=pos+len(n.text),quote=n.text))
                parts.append(n.text);pos+=len(n.text)
            for i,c in enumerate(n):
                self.parents[c]=n;visit(c,path+[i])
                if c.tail:
                    self.segments.append(dict(node_path=path+[i],slot='tail',start=pos,end=pos+len(c.tail),quote=c.tail))
                    parts.append(c.tail);pos+=len(c.tail)
            self.ranges[n]=(start,pos)
        visit(self.root,[]);self.text=''.join(parts)
        self.by_path={tuple(p):n for n,p in self.paths.items()}
        self.by_node={}
        for s in self.segments:self.by_node[(tuple(s['node_path']),s['slot'])]=s
    def ancestors(self,n):
        while n in self.parents:n=self.parents[n];yield n
    def spans(self,start,end):
        # Called per block, linear scan is bounded to one article.
        out=[]
        for s in self.segments:
            if s['end']<=start:continue
            if s['start']>=end:break
            a=max(start,s['start']);z=min(end,s['end'])
            if a<z:out.append(dict(source_node_path=s['node_path'],slot=s['slot'],char_start=a-s['start'],char_end=z-s['start'],
                canonical_start=a,canonical_end=z,quote=s['quote'][a-s['start']:z-s['start']],coordinate_system='parsed_xml_text_tail_v1'))
        return out
    def resolve(self,s):
        n=self.by_path[tuple(s['source_node_path'])];v=getattr(n,s['slot']) or ''
        return v[s['char_start']:s['char_end']]

def parse(path,document_id):
    reg=Registry(path);article=reg.article
    ids={n.get('pub-id-type'):txt(n).strip() for n in article.iter() if tag(n)=='article-id'}
    title=next((txt(n) for n in article.iter() if tag(n)=='article-title'),None)
    licenses=[dict(text=txt(n),attributes=n.attrib) for n in article.iter() if tag(n)=='license']
    regions=[n for n in article.iter() if tag(n) in {'body','abstract'}]
    in_region=lambda n:any(a is n or a in set(reg.ancestors(n)) for a in regions)
    sections=[];section_nodes={}
    for n in article.iter():
        if tag(n) not in {'sec','abstract'} or not in_region(n):continue
        parent=next((a for a in reg.ancestors(n) if a in section_nodes),None)
        p=section_nodes.get(parent);t=next((c for c in n if tag(c)=='title'),None)
        sid=document_id+':section:'+key(reg.paths[n]);section_nodes[n]=sid
        previous=next((s for s in sections if s['section_id']==p),None)
        a,z=reg.ranges[n]
        sections.append(dict(section_id=sid,document_id=document_id,parent_section_id=p,section_title=txt(t) if t is not None else None,
            section_level=previous['section_level']+1 if previous else 1,section_order=len(sections),
            section_path=(previous['section_path'] if previous else [])+[txt(t) if t is not None else None],source_node_path=reg.paths[n],
            text_span=dict(start=a,end=z,coordinate_system='xml_itertext_v1'),
            source_provenance=dict(source_path=str(path),original_tag=tag(n),native=True)))
    units=[];covered=set();table_errors=[];merged_cells=0;inherited_cells=0
    def section(n):return next((section_nodes[a] for a in [n,*reg.ancestors(n)] if a in section_nodes),None)
    def add(n,kind,raw=None,context=None,spans=None,flags=None,suffix=''):
        a,z=reg.ranges[n];ss=reg.spans(a,z) if spans is None else spans
        for s in ss:
            if reg.resolve(s)!=s['quote']:raise ValueError('XML source round-trip failed')
            covered.add((tuple(s['source_node_path']),s['slot']))
        units.append(dict(unit_id=document_id+':unit:'+key(reg.paths[n],kind,suffix),document_id=document_id,section_id=section(n),
            unit_type=kind,raw_text=reg.text[a:z] if raw is None else raw,necessary_context=context or [],source_spans=ss,
            source_node_path=reg.paths[n],parent_chunk_id=None,context_complete=not flags,
            context_flags=flags or [],provenance_status='exact_source_verified_semantics_unreviewed',human_verified=False))
    CH=import_module('experiments.03_benchmark.tempomed.prepare_tempomed_context')
    for n in article.iter():
        if not in_region(n):continue
        kind=tag(n);anc=[tag(a) for a in reg.ancestors(n)]
        if kind=='table-wrap' and 'table-wrap' not in anc:
            caption=[c for c in n if tag(c) in {'caption','label','table-wrap-foot'}]
            ctx=[dict(role=tag(c),raw_text=txt(c),source_spans=reg.spans(*reg.ranges[c])) for c in caption]
            try:
                grid=CH.table_grid(dict(passage_id='xml',infons_as_released=dict(xml=ET.tostring(n,encoding='unicode'))))
                def convert(pieces):
                    ss=[]
                    for p in pieces:
                        if p['origin'] is None:continue
                        o=p['origin'];global_path=reg.paths[n]+o['node_path']
                        seg=reg.by_node[(tuple(global_path),o['slot'])]
                        a=seg['start']+o['char_start'];z=seg['start']+o['char_end'];ss.extend(reg.spans(a,z))
                    return ss
                headers=[dict(role='table_header',raw_text=CH.rendered(grid['rows'][r]),source_spans=convert(grid['rows'][r])) for r in grid['header_rows']]
                merged_cells+=sum(c['rowspan']>1 or c['colspan']>1 for c in grid['source_cells'])
                inherited_cells+=sum(c['rowspan']-1 for c in grid['source_cells'])
                for r,pieces in enumerate(grid['rows']):
                    if r in grid['header_rows']:continue
                    flags=list(grid['flags'])
                    if not headers:flags.append('missing_explicit_column_headers')
                    # Explicit xrefs to an absent local table footnote require review.
                    local_ids={c.get('id') for c in n.iter() if c.get('id')}
                    if any(c.get('ref-type')=='table-fn' and c.get('rid') not in local_ids for c in n.iter()):flags.append('unresolved_table_footnote')
                    add(n,'table_row',CH.rendered(pieces),ctx+headers,convert(pieces),flags,str(r))
            except Exception as e:
                table_errors.append(dict(node_path=reg.paths[n],error=type(e).__name__+': '+str(e)))
                add(n,'table',context=ctx,flags=['table_layout_unresolved'])
        elif kind=='p' and not set(anc)&{'p','table-wrap','fig','caption','fn'}:
            flags=['explicit_cross_reference_requires_context'] if any(tag(c)=='xref' and c.get('ref-type') in {'fig','table','sec'} for c in n.iter()) else []
            add(n,'paragraph',flags=flags)
        elif kind=='fig' and 'fig' not in anc:add(n,'figure_caption',flags=['image_not_transcribed'] if any(tag(c)=='graphic' for c in n.iter()) else [])
        elif kind=='fn' and not set(anc)&{'table-wrap','fig'}:add(n,'footnote')
    # Quantify remaining non-heading text instead of silently losing unusual layouts.
    target_segments=[];heading_keys=set()
    for s in reg.segments:
        node=reg.by_path[tuple(s['node_path'])]
        owner=reg.parents.get(node) if s['slot']=='tail' else node
        if owner is None or not in_region(owner) or not s['quote'].strip():continue
        target_segments.append(s)
        if any(tag(a) in {'title','label'} for a in [owner,*reg.ancestors(owner)]):heading_keys.add((tuple(s['node_path']),s['slot']))
    total=sum(len(s['quote']) for s in target_segments)
    before=sum(len(s['quote']) for s in target_segments if (tuple(s['node_path']),s['slot']) in covered|heading_keys)
    residual=[s for s in target_segments if (tuple(s['node_path']),s['slot']) not in covered|heading_keys]
    for s in residual:
        n=reg.by_path[tuple(s['node_path'])];ss=reg.spans(s['start'],s['end'])
        add(n,'unclassified_fragment',raw=s['quote'],spans=ss,flags=['nonstandard_layout_requires_review'],suffix=s['slot'])
    counts=Counter(u['unit_type'] for u in units)
    stats=dict(native_sections=len(sections),titled_sections=sum(s['section_title'] is not None for s in sections),
        max_section_depth=max((s['section_level'] for s in sections),default=0),units=dict(counts),
        tables=sum(tag(n)=='table-wrap' for n in article.iter()),footnotes=sum(tag(n)=='fn' for n in article.iter()),
        merged_cells=merged_cells,rowspan_inheritance_count=inherited_cells,table_errors=table_errors,
        body_abstract_text_chars=total,pre_fallback_mapped_chars=before,residual_chars=total-before,
        source_roundtrip_spans=sum(len(u['source_spans'])+sum(len(c['source_spans']) for c in u['necessary_context']) for u in units),
        retained_text_coverage_after_fallback=1.0 if total else None)
    return reg,dict(title=title,pmid=ids.get('pmid'),pmcid=ids.get('pmc',ids.get('pmcid')),doi=ids.get('doi'),licenses=licenses),sections,units,stats
