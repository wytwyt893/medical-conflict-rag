#!/usr/bin/env python3
"""CPU sentence/section/table-aware candidate chunking with reversible source maps.

Reuse frozen TempoMed preparation; no QA labels affect corpus construction. This
uses deterministic language/structure cues, not semantic embeddings or a medical
model. Original text nodes are retained; separators are identified as formatting.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import lru_cache
import hashlib
import html
import itertools
import json
from pathlib import Path
import re
import shutil
import sys
import tomllib
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / 'experiments/03_benchmark/common'))
from medical_conflict_rag.contracts import Candidate, IdentityError, SourceRef
from medical_conflict_rag.data import fingerprint, _write_json
from medical_conflict_rag.paths import resolve_data_path
from audit_evidence_benchmarks import lengths
from prepare_tempomed import split_spans


def fmt(text): return {'text': text, 'origin': None, 'role': 'formatting'}


class FormattingOnlyEvidence(IdentityError):
    """来源映射完整，但这一段只有展示格式；不能当作原文引用。"""
    def __init__(self, formatting_fragments):
        super().__init__('Formatting alone is not source evidence')
        self.formatting_fragments = formatting_fragments


def passage_piece(block, start=0, end=None, role='body'):
    end = len(block['text']) if end is None else end
    return {'text': block['text'][start:end], 'role': role,
            'origin': {'kind': 'passage', 'passage_id': block['passage_id'],
                       'char_start': start, 'char_end': end}}


def slice_piece(piece, start, end):
    result = dict(piece, text=piece['text'][start:end])
    if piece['origin'] is not None:
        result['origin'] = dict(piece['origin'], char_start=piece['origin']['char_start'] + start,
                                char_end=piece['origin']['char_start'] + end)
    return result


def join_pieces(groups, separator='\n\n'):
    out = []
    for group in groups:
        if not group: continue
        if out: out.append(fmt(separator))
        out.extend(group)
    return out


def rendered(pieces): return ''.join(p['text'] for p in pieces)


def render_maps(pieces):
    text, maps, offset = [], [], 0
    for p in pieces:
        if not p['text']: continue
        text.append(p['text'])
        maps.append({'render_start': offset, 'render_end': offset + len(p['text']),
                     'origin': p['origin'], 'role': p['role']})
        offset += len(p['text'])
    return ''.join(text), maps


def node_at(root, path):
    for i in path: root = root[i]
    return root


def resolve_origin(origin, lookup, xml_cache):
    b = lookup[origin['passage_id']]
    if origin['kind'] == 'passage': text = b['text']
    elif origin['kind'] == 'xml_text':
        if b['passage_id'] not in xml_cache:
            xml_cache[b['passage_id']] = ET.fromstring(b['infons_as_released']['xml'])
        node = node_at(xml_cache[b['passage_id']], origin['node_path'])
        text = getattr(node, origin['slot']) or ''
    else: raise IdentityError('Unknown source coordinate kind')
    a, z = origin['char_start'], origin['char_end']
    if not 0 <= a < z <= len(text): raise IdentityError('Source span outside original text node')
    return text[a:z]


def resolve_evidence(candidate, start, end, lookup, xml_cache=None):
    """An eventual citation can cover several exact nodes; no fictitious single span."""
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(candidate['text']):
        raise IdentityError('Invalid evidence slice')
    xml_cache = {} if xml_cache is None else xml_cache
    origins, formatting, cursor = [], [], start
    for m in candidate['structure_refs']['source_map']:
        a, z = max(start, m['render_start']), min(end, m['render_end'])
        if a >= z: continue
        if a != cursor: raise IdentityError('Source map has an uncovered or overlapping rendered interval')
        cursor = z
        if m['origin'] is None:
            formatting.append({'start': a, 'end': z, 'text': candidate['text'][a:z]})
            continue
        origin = dict(m['origin'], char_start=m['origin']['char_start'] + a - m['render_start'],
                      char_end=m['origin']['char_start'] + z - m['render_start'])
        original = resolve_origin(origin, lookup, xml_cache)
        if original != candidate['text'][a:z]: raise IdentityError('Rendered evidence differs from its source')
        origins.append({'origin': origin, 'text': original, 'role': m['role']})
    if cursor != end: raise IdentityError('Source map does not cover the evidence slice')
    if not origins: raise FormattingOnlyEvidence(formatting)
    return {'source_fragments': origins, 'formatting_fragments': formatting,
            'multi_span': len(origins) > 1, 'clinical_support_verified': False}


class Chunker:
    def __init__(self, tokenizer, segmenter, config):
        self.t, self.segmenter, self.cfg = tokenizer, segmenter, config
        self.limit = config['max_tokens_with_special']
        self.flags = Counter()

    @lru_cache(maxsize=4096)
    def tokens(self, text): return len(self.t.encode(text, add_special_tokens=True).ids)

    def fits(self, pieces): return self.tokens(rendered(pieces)) <= self.limit

    def sentences(self, text):
        spans = self.segmenter.segment(text)
        out, previous = [], 0
        for s in spans:
            if (text[s.start:s.end] != s.sent or s.start < previous
                    or text[previous:s.start].strip()):
                raise IdentityError('Sentence segmenter changed/omitted source text')
            out.append((previous, s.end)); previous = s.end
        if text[previous:].strip(): raise IdentityError('Unsegmented non-whitespace source text')
        if out: out[-1] = (out[-1][0], len(text))
        elif text.strip(): raise IdentityError('Nonempty passage has no sentence spans')
        return out

    def headings(self, blocks):
        """Show whole native headings; retain omitted ancestors as explicit metadata."""
        if not blocks: return [], []
        order = list(reversed(blocks))
        kept = []
        for b in order:
            if not b['text'].strip(): continue
            trial = join_pieces([[passage_piece(v, role='heading')] for v in [*kept, b]], '\n')
            if self.tokens(rendered(trial)) <= self.cfg['heading_budget_tokens']: kept.append(b)
        ids = {b['passage_id'] for b in kept}
        kept = [b for b in blocks if b['passage_id'] in ids]
        omitted = [b['passage_id'] for b in blocks if b['passage_id'] not in ids and b['text'].strip()]
        return join_pieces([[passage_piece(b, role='heading')] for b in kept], '\n'), omitted

    def units(self, block, prefix):
        whole = passage_piece(block)
        if self.fits(join_pieces([prefix, [whole]])):
            return [{'pieces': [whole], 'flags': [], 'block': block}]
        result = []
        for a, z in self.sentences(block['text']):
            p = passage_piece(block, a, z)
            if self.fits(join_pieces([prefix, [p]])):
                result.append({'pieces': [p], 'flags': [], 'block': block})
            else:
                # A single oversize sentence is the only prose token-slice fallback.
                budget = max(32, self.limit - self.tokens(rendered(prefix)) - 8)
                for x, y, _ in split_spans(p['text'], self.t, budget, min(32, budget // 4)):
                    q = slice_piece(p, x, y)
                    if not self.fits(join_pieces([prefix, [q]])):
                        raise IdentityError('Long-sentence fallback exceeded the full visible budget')
                    result.append({'pieces': [q], 'flags': ['oversize_sentence_exact_slice_needs_review'], 'block': block})
        return result

    def overlap(self, unit):
        if unit['flags']: return []
        if len(unit['pieces']) != 1 or unit['pieces'][0]['origin'] is None: return []
        p = unit['pieces'][0]
        if p['origin']['kind'] != 'passage': return []
        spans = self.sentences(p['text'])
        if not spans: return []
        a, z = spans[-1]
        q = slice_piece(p, a, z); q['role'] = 'previous_sentence_context'
        if self.tokens(q['text']) <= self.cfg['overlap_sentence_budget_tokens']:
            return [q]
        return []

    def pack(self, units, prefix):
        """Pack complete paragraph/sentence atoms; carry a short colon lead-in."""
        pending, prior_context, out = [], [], []
        def compose(us, context): return join_pieces([prefix, context, join_pieces([u['pieces'] for u in us])])
        def is_lead(unit):
            return (unit['block']['type'] in {'paragraph', 'abstract'}
                    and rendered(unit['pieces']).rstrip().endswith((':', '：')))
        for unit in units:
            if pending and not self.fits(compose([*pending, unit], prior_context)):
                carry = []
                # Keep an explicit lead-in with the following recommendation.
                if len(pending) > 1 and is_lead(pending[-1]):
                    if self.fits(compose([pending[-1], unit], [])): carry = [pending.pop()]
                flags = {f for u in pending for f in u['flags']}
                if is_lead(pending[-1]):
                    flags.add('terminal_lead_in_needs_following_context_review')
                out.append({'pieces': compose(pending, prior_context), 'flags': sorted(flags)})
                previous = pending[-1]
                pending = carry
                prior_context = [] if carry else self.overlap(previous)
            if prior_context and not self.fits(compose([*pending, unit], prior_context)):
                self.flags['optional_previous_sentence_overlap_dropped_to_fit'] += 1
                prior_context = []
            pending.append(unit)
            if not self.fits(compose(pending, prior_context)):
                raise IdentityError('An indivisible content atom exceeded the chunk budget')
        if pending:
            flags = {f for u in pending for f in u['flags']}
            if is_lead(pending[-1]):
                flags.add('terminal_lead_in_needs_following_context_review')
            out.append({'pieces': compose(pending, prior_context), 'flags': sorted(flags)})
        return out


def xml_pieces(node, path, passage_id):
    """Separate block children while retaining exact XML text/tail node coordinates."""
    pieces = []
    def emit_text(value, p, slot):
        if value:
            pieces.append({'text': value, 'role': 'table_cell', 'origin': {
                'kind': 'xml_text', 'passage_id': passage_id, 'node_path': p,
                'slot': slot, 'char_start': 0, 'char_end': len(value)}})
    emit_text(node.text, path, 'text')
    for i, child in enumerate(node):
        tag = child.tag.rsplit('}', 1)[-1]
        if tag in {'p', 'div', 'break', 'br', 'list-item'} and pieces:
            pieces.append(fmt('\n'))
        if tag in {'sup', 'sub'}: pieces.append(fmt('^{' if tag == 'sup' else '_{'))
        pieces.extend(xml_pieces(child, [*path, i], passage_id))
        if tag in {'sup', 'sub'}: pieces.append(fmt('}'))
        if tag in {'p', 'div', 'break', 'br', 'list-item'}: pieces.append(fmt('\n'))
        emit_text(child.tail, [*path, i], 'tail')
    return pieces


def table_grid(block):
    raw = block['infons_as_released'].get('xml')
    if not raw: raise IdentityError('Missing table XML')
    root = ET.fromstring(raw)
    rows, flags = [], []
    if sum(n.tag.rsplit('}', 1)[-1] == 'table' for n in root.iter()) > 1:
        flags.append('nested_table_requires_layout_review')
    tags = {n.tag.rsplit('}', 1)[-1] for n in root.iter()}
    if tags & {'graphic', 'inline-graphic'}: flags.append('table_image_content_requires_review')
    if tags & {'math', 'inline-formula', 'disp-formula'}: flags.append('table_math_layout_requires_review')
    def visit(node, path, in_head=False, depth=0):
        tag = node.tag.rsplit('}', 1)[-1]
        if tag == 'table' and depth: flags.append('nested_table_requires_layout_review')
        if tag == 'tr':
            cells = []
            for i, c in enumerate(node):
                kind = c.tag.rsplit('}', 1)[-1]
                if kind in {'td', 'th'}:
                    cells.append({'pieces': xml_pieces(c, [*path, i], block['passage_id']),
                                  'rowspan': int(c.get('rowspan') or 1),
                                  'colspan': int(c.get('colspan') or 1), 'kind': kind})
            rows.append({'cells': cells, 'header': in_head}); return
        for i, c in enumerate(node): visit(c, [*path, i], in_head or tag == 'thead', depth + 1)
    visit(root, [])
    if not rows: raise IdentityError('Table XML contains no usable rows')
    grid, origins, width = {}, [], 0
    for r, row in enumerate(rows):
        col = 0
        for cell in row['cells']:
            while (r, col) in grid: col += 1
            if not 1 <= cell['rowspan'] <= 2000 or not 1 <= cell['colspan'] <= 200:
                raise IdentityError('Unsupported table span geometry')
            cell.update(row=r, col=col)
            origins.append(cell)
            for dr in range(cell['rowspan']):
                for dc in range(cell['colspan']):
                    key = (r + dr, col + dc)
                    if key in grid: raise IdentityError('Overlapping XML table cells')
                    grid[key] = cell
            width = max(width, col + cell['colspan']); col += cell['colspan']
    header_rows = [i for i, row in enumerate(rows) if row['header']]
    if not header_rows:
        for i, row in enumerate(rows):
            if row['cells'] and all(c['kind'] == 'th' for c in row['cells']): header_rows.append(i)
            else: break
    def render_row(r):
        cells = []
        for col in range(width):
            cell = grid.get((r, col))
            cells.append([fmt(f'C{col + 1}: '), *(cell['pieces'] if cell else [fmt('[empty]')])])
        return join_pieces(cells, ' | ')
    render_rows = [render_row(r) for r in range(len(rows))]
    # Do not split a row-spanning group unless its full representation is too long.
    groups, r = [], 0
    header_set = set(header_rows)
    while r < len(rows):
        if r in header_set: r += 1; continue
        end, k = r + 1, r
        while k < end:
            end = min(len(rows), max([end, *[c['row'] + c['rowspan'] for c in origins if c['row'] == k]]))
            k += 1
        groups.append(list(range(r, end))); r = end
    return {'rows': render_rows, 'header_rows': header_rows, 'body_groups': groups,
            'flags': sorted(set(flags)), 'source_cells': origins, 'width': width}


def slice_render(pieces, start, end):
    result, offset = [], 0
    for p in pieces:
        a, z = max(start, offset), min(end, offset + len(p['text']))
        if a < z: result.append(slice_piece(p, a - offset, z - offset))
        offset += len(p['text'])
    return result


def bounded_render_units(pieces, prefix, chunker, block, flag):
    """Last-resort bounded table fragments; gaps in semantic context stay flagged."""
    if chunker.fits(join_pieces([prefix, pieces])):
        return [{'pieces': pieces, 'flags': [], 'block': block}]
    text = rendered(pieces)
    budget = max(32, chunker.limit - chunker.tokens(rendered(prefix)) - 12)
    result = []
    for a, z, _ in split_spans(text, chunker.t, budget, min(32, budget // 4)):
        fragment = slice_render(pieces, a, z)
        if not chunker.fits(join_pieces([prefix, fragment])):
            raise IdentityError('Table fallback exceeded the full visible token budget')
        # A separator-only fragment is not medical evidence.
        if not any(p['origin'] is not None and p['text'].strip() for p in fragment): continue
        result.append({'pieces': fragment, 'flags': [flag], 'block': block})
    return result


def table_identity(block):
    inf = block['infons_as_released']
    return inf.get('file') or inf.get('id')


def preceding_table_leads(block, blocks, linked):
    """Attach immediately adjacent explicit colon lead-ins, never infer clinical scope."""
    pos = blocks.index(block)
    linked_ids = {b['passage_id'] for b in linked}
    result = []
    region = [b['passage_id'] for b in block['_headings']]
    for b in reversed(blocks[:pos]):
        if b['passage_id'] in linked_ids: continue
        if (b['type'] == 'paragraph' and not b['candidate_view_exclusion_reason']
                and b['text'].rstrip().endswith((':', '：'))
                and [v['passage_id'] for v in b['_headings']] == region):
            result.insert(0, b)
        else: break
    return result


def table_context_chunks(block, linked, headings, chunker):
    """Repeat explicitly linked captions/headers/notes, preserving XML coordinates."""
    prefix, omitted_headings = chunker.headings(headings)
    grid = table_grid(block)
    if not any(p['origin'] and p['text'].strip() for cell in grid['source_cells'] for p in cell['pieces']):
        raise IdentityError('Table XML has no nonempty textual cell content')
    if 'nested_table_requires_layout_review' in grid['flags']:
        raise IdentityError('Nested table cannot be bound safely to a single column grid')
    caps = [b for b in linked if 'caption' in b['type']]
    notes = [b for b in linked if 'foot' in b['type']]
    leads = [b for b in linked if b.get('_table_context_role') == 'lead_in']
    context_groups = [(f'lead_in:{b["passage_id"]}', [passage_piece(b, role='table_lead_in')]) for b in leads]
    context_groups += [(f'header:{i}', [fmt(f'Header row {i + 1}: '), *grid['rows'][i]]) for i in grid['header_rows']]
    context_groups += [(f'caption:{b["passage_id"]}', [passage_piece(b, role='table_caption')]) for b in caps]
    context_groups += [(f'note:{b["passage_id"]}', [passage_piece(b, role='table_note')]) for b in notes]
    chosen, omitted = [], []
    for name, pieces in context_groups:
        trial = join_pieces([prefix, *chosen, pieces])
        if chunker.tokens(rendered(trial)) <= chunker.cfg['table_context_budget_tokens']:
            chosen.append(pieces)
        else: omitted.append(name)
    table_prefix = join_pieces([prefix, *chosen])
    units, standalone = [], []
    for group in grid['body_groups']:
        body = join_pieces([[fmt(f'Row {i + 1}: '), *grid['rows'][i]] for i in group], '\n')
        if chunker.fits(join_pieces([table_prefix, body])):
            units.append({'pieces': body, 'flags': [], 'block': block})
        else:
            for i in group:
                row = [fmt(f'Row {i + 1}: '), *grid['rows'][i]]
                fragments = bounded_render_units(row, table_prefix, chunker, block,
                                                  'oversize_table_row_exact_fragment_needs_review')
                for fragment in fragments:
                    if len(group) > 1:
                        fragment['flags'].append('rowspan_group_split_expanded_cells_retained')
                units.extend(fragments)
    # Every header cell must still be available even when it cannot be repeated.
    for name, pieces in context_groups:
        if name in omitted and name.startswith('header:'):
            standalone.extend(bounded_render_units(pieces, prefix, chunker, block,
                                'oversize_table_header_exact_fragment_needs_review'))
    if not units:
        # Header-only tables still contain original evidence; do not drop them.
        for i in grid['header_rows']:
            units.extend(bounded_render_units(grid['rows'][i], prefix, chunker, block,
                          'oversize_table_header_exact_fragment_needs_review'))
        table_prefix = prefix
    result = chunker.pack(units, table_prefix)
    if standalone: result.extend(chunker.pack(standalone, prefix))
    for item in result:
        item.update(kind='table', primary_passage_ids=[block['passage_id']],
                    omitted_heading_ids=omitted_headings,
                    linked_caption_and_note_ids=[b['passage_id'] for b in [*caps, *notes]],
                    linked_lead_in_ids=[b['passage_id'] for b in leads],
                    omitted_table_context=omitted,
                    flags=sorted(set(item['flags'] + grid['flags'] +
                        (['table_context_not_fully_repeated_needs_review'] if omitted else []) +
                        (['heading_ancestors_not_fully_rendered'] if omitted_headings else []))))
    return result, grid


def native_heading(block):
    match = re.fullmatch(r'(?:abstract_)?title_([1-6])', block['type'])
    if match: return int(match[1])
    if block['type'] == 'title' and block['section_type'] not in {'TABLE', 'FIG', 'REF'}: return 1
    return None


def prose_chunks(blocks, chunker):
    """Never join different heading occurrences, source articles, or table regions."""
    if len({b['document_id'] for b in blocks}) != 1:
        raise IdentityError('Context grouping requires exactly one source document')
    output, heads, pending, current_key, current_heads = [], {}, [], None, []
    front = next((b for b in blocks if b['type'] == 'front'), None)
    def flush():
        nonlocal pending
        if not pending: return
        prefix, omitted = chunker.headings(current_heads)
        units = [u for b in pending for u in chunker.units(b, prefix)]
        for item in chunker.pack(units, prefix):
            primary = list(dict.fromkeys(p['origin']['passage_id'] for p in item['pieces']
                           if p['origin'] and p['role'] == 'body'))
            item.update(kind='prose', primary_passage_ids=primary, omitted_heading_ids=omitted,
                        flags=sorted(set(item['flags'] + (['heading_ancestors_not_fully_rendered'] if omitted else []))))
            output.append(item)
        pending = []
    for b in blocks:
        depth = native_heading(b)
        if depth is not None:
            flush(); heads = {k: v for k, v in heads.items() if k < depth}; heads[depth] = b
        b['_headings'] = ([front] if front else []) + [heads[k] for k in sorted(heads)]
        if b['candidate_view_exclusion_reason'] or b['type'] == 'table':
            flush(); current_key = None; continue
        if b['section_type'] in {'TABLE', 'FIG'}:
            flush(); current_key = None
            prefix, omitted = chunker.headings(b['_headings'])
            for item in chunker.pack(chunker.units(b, prefix), prefix):
                item.update(kind='caption_or_note', primary_passage_ids=[b['passage_id']],
                            omitted_heading_ids=omitted,
                            flags=sorted(set(item['flags'] + (['heading_ancestors_not_fully_rendered'] if omitted else []))))
                output.append(item)
            continue
        key = (b['section_type'], tuple(v['passage_id'] for v in b['_headings']))
        if key != current_key: flush(); current_key = key; current_heads = b['_headings']
        pending.append(b)
    flush()
    return output


def make_candidate(item, document, chunker):
    text, maps = render_maps(item['pieces'])
    if not text.strip() or not chunker.fits(item['pieces']): raise IdentityError('Invalid rendered chunk')
    identity = json.dumps([document['source_sha256'], maps, text], ensure_ascii=False, sort_keys=True)
    cid = document['document_id'] + ':context:' + hashlib.sha256(identity.encode()).hexdigest()
    primary = item['primary_passage_ids']
    source_ids = list(dict.fromkeys(m['origin']['passage_id'] for m in maps if m['origin']))
    source = SourceRef(document['document_id'], version=None, date=None,
                       dataset='tempomed_guideline_bioc', section_path=tuple(item.get('section_path', [document['title']])))
    refs = {'chunking_policy': 'sentence_section_table_context_v1',
            'source_path': document['source_path'], 'source_sha256': document['source_sha256'],
            'source_map': maps, 'primary_passage_ids': primary,
            'context_passage_ids': [v for v in source_ids if v not in primary],
            'kind': item['kind'], 'quality_flags': item['flags'],
            'omitted_heading_ids': item.get('omitted_heading_ids', []),
            'linked_caption_and_note_ids': item.get('linked_caption_and_note_ids', []),
            'linked_lead_in_ids': item.get('linked_lead_in_ids', []),
            'following_context_passage_ids': item.get('following_context_passage_ids', []),
            'omitted_table_context': item.get('omitted_table_context', []),
            'bge_token_count_with_special': chunker.tokens(text),
            'publication_year_as_released': document['publication_year_as_released'],
            'guideline_year_title_candidates': document['guideline_year_title_candidates'],
            'coordinate_scope': 'multiple_exact_bioc_passage_or_xml_text_nodes_not_one_global_span'}
    return {**asdict(Candidate(cid, text, source, refs)), 'embedding_text': text}


def intervals_cover(text, intervals):
    end = 0
    for a, z in sorted(intervals):
        if a > end and text[end:a].strip(): return False
        end = max(end, z)
    return not text[end:].strip()


def comparison_html(path, examples):
    esc = lambda v: html.escape(str(v))
    with path.open('x') as f:
        f.write('''<!doctype html><html lang="zh"><meta charset="utf-8"><title>TempoMed切块前后对照</title>
<style>body{font:16px/1.6 sans-serif;max-width:1300px;margin:25px auto;padding:0 15px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.5 sans-serif;background:#f6f8fa;padding:14px}small{overflow-wrap:anywhere}article{border-top:1px solid #bbb;padding:18px 0}</style>
<h1>句子、章节与表格上下文切块：真实原文对照</h1><p>仅CPU数据组织。没有模型调用或正确证据标注。新块保持原文文字或XML文本节点，增加的分隔符/行列编号单独记录；不保证医学支持性或正确率提高。</p>''')
        for ex in examples:
            f.write('<article><h2>' + esc(ex['label_zh']) + '</h2><small>' + esc(ex['pmid']) + '</small><div class="pair"><section><h3>旧版：单个原文块＋长度切分</h3>')
            for text in ex['old_texts']: f.write('<pre>' + esc(text) + '</pre>')
            f.write('</section><section><h3>新版：原文上下文组织</h3>')
            for record in ex['new_chunks']:
                f.write('<pre>' + esc(record['text']) + '</pre><small>' + esc(record['structure_refs']['quality_flags']) + '</small>')
            f.write('</section></div></article>')
        f.write('</html>')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default='experiments/03_benchmark/tempomed/tempomed_context_chunking.toml')
    ap.add_argument('--output', required=True)
    ap.add_argument('--run-dir', required=True)
    args = ap.parse_args()
    cfgpath, output, run = [resolve_data_path(s, ROOT) for s in (args.config, args.output, args.run_dir)]
    cfg = tomllib.loads(cfgpath.read_text()); base = resolve_data_path(cfg['base_prepared'], ROOT)
    if (not output.is_relative_to(ROOT / 'artifacts/data/derived') or output.exists()
            or not run.is_relative_to(ROOT / 'artifacts/runs/03_benchmark/tempomed') or run.exists()):
        raise ValueError('Use new local derived and run directories')
    if cfg['gpu_approved'] or cfg['evaluation_protocol_approved']:
        raise ValueError('Context preparation cannot authorize GPU or benchmark scoring')
    original_manifest = json.loads((base / 'manifest.json').read_text())
    source_paths = [base / 'sources/passages.jsonl', base / 'sources/documents.jsonl',
                    base / 'inputs/questions.jsonl', base / 'evaluation/labels.jsonl',
                    base / 'evaluation/source_component_candidates.jsonl']
    for p in source_paths:
        if fingerprint(p) != original_manifest['outputs'][str(p.relative_to(base))]:
            raise IdentityError('Frozen upstream prepared input changed: ' + str(p))
    inputs = {str(p.relative_to(ROOT)): fingerprint(p) for p in [*source_paths, base / 'manifest.json', base / 'audit/quality_summary.json',
                 cfgpath, Path(__file__).resolve(), Path(__file__).with_name('prepare_tempomed.py')]}
    docs = {r['document_id']: r for r in (json.loads(s) for s in (base / 'sources/documents.jsonl').open())}
    from tokenizers import Tokenizer
    import pysbd
    local = tomllib.loads((ROOT / 'configs/local.toml').read_text())['models']
    tokenfile = ROOT / local[cfg['tokenizer_model_key']] / 'tokenizer.json'
    t = Tokenizer.from_file(str(tokenfile)); t.no_padding(); t.no_truncation()
    chunker = Chunker(t, pysbd.Segmenter(language='en', clean=False, char_span=True), cfg)
    tokenfp = fingerprint(tokenfile)
    output.mkdir(parents=True); run.mkdir(parents=True)
    (output / 'inputs').mkdir(); (output / 'evaluation').mkdir(); (output / 'audit').mkdir()
    snapshots = run / 'source_snapshots'; snapshots.mkdir()
    for p in [Path(__file__).resolve(), Path(__file__).with_name('prepare_tempomed.py'), cfgpath]:
        shutil.copyfile(p, snapshots / p.name)
    baseline = json.loads((base / 'audit/quality_summary.json').read_text())
    counts, flags, sizes, coverage_counts = Counter(), Counter(), [], Counter()
    seen, examples, table_audit, prose_cut_examples = set(), [], [], []
    table_total = 0
    total = 0
    with (base / 'sources/passages.jsonl').open() as inp, (output / 'inputs/corpus.jsonl').open('x') as dst:
        stream = (json.loads(s) for s in inp)
        for number, (docid, block_stream) in enumerate(itertools.groupby(stream, key=lambda b: b['document_id']), 1):
            blocks = list(block_stream); lookup = {b['passage_id']: b for b in blocks}; doc = docs[docid]
            items = prose_chunks(blocks, chunker)
            all_tables = [b for b in blocks if b['type'] == 'table']
            lead_targets = defaultdict(list)
            for b in all_tables:
                table_total += 1
                if b['candidate_view_exclusion_reason']:
                    table_audit.append({'passage_id': b['passage_id'], 'mode': 'no_plaintext_table_retained_upstream',
                        'reason': b['candidate_view_exclusion_reason'], 'xml_graphics_present': '<graphic' in b['infons_as_released'].get('xml', ''),
                        'all_raw_xml_retained_in_base': True, 'image_text_recognition_performed': False})
                    continue
                ident = table_identity(b)
                linked = [v for v in blocks if v is not b and table_identity(v) == ident and ident
                          and v['section_type'] == 'TABLE' and ('caption' in v['type'] or 'foot' in v['type'])]
                leads = preceding_table_leads(b, blocks, linked)
                for lead in leads:
                    lead_targets[lead['passage_id']].append(b['passage_id'])
                linked = [*linked, *[dict(v, _table_context_role='lead_in') for v in leads]]
                try:
                    new, grid = table_context_chunks(b, linked, b['_headings'], chunker)
                    items.extend(new)
                    table_audit.append({'passage_id': b['passage_id'], 'mode': 'xml_row_column_context',
                        'linked_context_passage_ids': [v['passage_id'] for v in linked],
                        'explicit_preceding_lead_ids': [v['passage_id'] for v in leads],
                        'header_rows': grid['header_rows'], 'body_groups': len(grid['body_groups']),
                        'quality_flags': sorted({v for i in new for v in i['flags']})})
                except (ET.ParseError, ValueError, IdentityError) as exc:
                    # An explicit local layout fallback; never guess header/column bindings.
                    prefix, omitted = chunker.headings(b['_headings'])
                    fallback = chunker.pack(chunker.units(b, prefix), prefix)
                    for item in fallback:
                        item.update(kind='table_layout_fallback', primary_passage_ids=[b['passage_id']],
                                    omitted_heading_ids=omitted,
                                    flags=sorted(set(item['flags'] + ['table_layout_unresolved_original_text_fallback'])))
                    items.extend(fallback)
                    table_audit.append({'passage_id': b['passage_id'], 'mode': 'unresolved_original_text',
                                        'reason': str(exc), 'clinical_layout_verified': False})
            interval_map = defaultdict(list); xml_cache = {}; new_records = []
            for item in items:
                if 'terminal_lead_in_needs_following_context_review' in item['flags']:
                    primary_origins = [p['origin'] for p in item['pieces'] if p['origin'] and p['role'] == 'body']
                    last_id = primary_origins[-1]['passage_id'] if primary_origins else None
                    if last_id in lead_targets:
                        item['flags'] = [f for f in item['flags'] if f != 'terminal_lead_in_needs_following_context_review']
                        item['flags'].append('lead_in_continues_in_linked_table')
                        item['following_context_passage_ids'] = lead_targets[last_id]
                primary = item['primary_passage_ids']
                item['section_path'] = lookup[primary[0]]['section_path'] if primary else [doc['title']]
                c = make_candidate(item, doc, chunker)
                if c['candidate_id'] in seen:
                    # Exact same source-map representation can be emitted twice by overlapping contexts.
                    counts['same_source_identical_renderings_skipped'] += 1; continue
                seen.add(c['candidate_id'])
                resolve_evidence(c, 0, len(c['text']), lookup, xml_cache)
                for m in c['structure_refs']['source_map']:
                    o = m['origin']
                    if o:
                        key = (o['kind'], o['passage_id'], tuple(o.get('node_path', [])), o.get('slot'))
                        interval_map[key].append((o['char_start'], o['char_end']))
                dst.write(json.dumps(c, ensure_ascii=False) + '\n')
                counts[item['kind']] += 1; flags.update(c['structure_refs']['quality_flags'])
                sizes.append(chunker.tokens(c['text'])); total += 1; new_records.append(c)
                if 'oversize_sentence_exact_slice_needs_review' in item['flags'] and len(prose_cut_examples) < 10:
                    prose_cut_examples.append({'candidate_id': c['candidate_id'], 'source': docid, 'text': c['text']})
            for b in blocks:
                if b['candidate_view_exclusion_reason']: continue
                if b['type'] != 'table':
                    key = ('passage', b['passage_id'], (), None)
                    if not intervals_cover(b['text'], interval_map.get(key, [])):
                        raise IdentityError('Candidate prose/caption/footnote source text omitted: ' + b['passage_id'])
                    coverage_counts['original_content_passages_covered'] += 1
                else:
                    audit = next(a for a in reversed(table_audit) if a['passage_id'] == b['passage_id'])
                    if audit['mode'] == 'unresolved_original_text':
                        if not intervals_cover(b['text'], interval_map.get(('passage', b['passage_id'], (), None), [])):
                            raise IdentityError('Original fallback table text omitted')
                        coverage_counts['table_original_text_fallback_covered'] += 1
                    else:
                        grid = table_grid(b)
                        for cell in grid['source_cells']:
                            for p in cell['pieces']:
                                o = p['origin']
                                if o is None or not p['text'].strip(): continue
                                key = ('xml_text', b['passage_id'], tuple(o['node_path']), o['slot'])
                                if not intervals_cover(resolve_origin(o, lookup, xml_cache), interval_map.get(key, [])):
                                    raise IdentityError('XML cell source text omitted: ' + b['passage_id'])
                        coverage_counts['xml_table_cell_content_covered'] += 1
            focus = {'36933136': [(217, '推荐与章节上下文'), (96, '表头、行列与脚注')],
                     '30171414': [(69, '同一章节的相邻原文')],
                     '30637993': [(90, '临床条件与推荐')],
                     '37525390': [(92, '临床条件与推荐')],
                     '13680165': [(123, '表格与紧邻条件引导语')]}
            if doc['pmid'] in focus:
                for pi, label in focus[doc['pmid']]:
                    b = next((v for v in blocks if v['passage_index'] == pi), None)
                    selected = [c for c in new_records if b and b['passage_id'] in c['structure_refs']['primary_passage_ids']]
                    if selected:
                        examples.append({'label_zh': label, 'pmid': doc['pmid'], 'passage_index': pi,
                                         'old_texts': [b['text']], 'new_chunks': selected[:2]})
            if number % 100 == 0: print(f'Completed {number}/557 source documents; {total} context chunks.', flush=True)
    # Only copy the opaque QA/evaluation payloads after all corpus construction.
    for rel in ['inputs/questions.jsonl', 'evaluation/labels.jsonl', 'evaluation/source_component_candidates.jsonl']:
        shutil.copyfile(base / rel, output / rel)
    _write_json(output / 'audit/table_layout.json', table_audit)
    _write_json(output / 'audit/long_sentence_fallback_examples.json', prose_cut_examples)
    _write_json(output / 'audit/comparison_examples.json', examples)
    comparison_html(output / 'audit/comparison.html', examples)
    from importlib.metadata import version
    summary = {'schema': 'tempomed_context_chunking_candidate_v1', 'documents': len(docs),
        'library_versions': {'pysbd': version('pysbd'), 'tokenizers': version('tokenizers'), 'python': sys.version.split()[0]},
        'questions_and_labels_unchanged': True, 'question_labels_used_for_corpus_construction': False,
        'old_chunks': baseline['candidate_chunks'], 'new_chunks': total,
        'old_chunks_under_16_tokens': sum(baseline['candidate_chunks_under_16_tokens_by_type'].values()),
        'new_chunks_under_16_tokens': sum(n < 16 for n in sizes), 'bge_chunk_tokens_with_special': lengths(sizes),
        'chunk_kinds': dict(counts), 'quality_flag_counts': dict(flags), 'source_coverage': dict(coverage_counts),
        'context_budget_events': dict(chunker.flags),
        'table_blocks': table_total,
        'table_layout_modes': dict(Counter(v['mode'] for v in table_audit)),
        'all_rendered_source_spans_verified': True, 'source_text_or_xml_nodes_rewritten': False,
        'clinical_semantics_guaranteed': False, 'rule_based_not_a_semantic_embedding_model': True,
        'medical_accuracy_or_retrieval_gain_measured': False, 'gpu_used': False, 'models_loaded': False,
        'active_index_created': False, 'evaluation_protocol_approved': False}
    _write_json(output / 'audit/quality_summary.json', summary)
    for name, fp in inputs.items():
        if fingerprint(ROOT / name) != fp: raise IdentityError('Input changed during context preparation: ' + name)
    if fingerprint(tokenfile) != tokenfp: raise IdentityError('Tokenizer changed')
    manifest = {'schema': summary['schema'], 'status': 'cpu_context_candidate_protocol_pending',
                'inputs': inputs, 'outputs': {str(p.relative_to(output)): fingerprint(p) for p in output.rglob('*') if p.is_file()},
                'base_prepared': str(base.relative_to(ROOT)), 'config': cfg, 'tokenizer_identity': tokenfp,
                'original_sources_available_via_base_manifest': True,
                'ready_for_model_inference': False, 'gpu_used': False, 'models_loaded': False,
                'source_coordinates': 'per_segment_passage_or_xml_node_unicode_char_offsets',
                'pending_review': ['long sentence and table layout/footnote exceptions',
                                   'context rendering and temporal metadata for model ports',
                                   'dataset filtering and evaluation protocol', 'GPU batch approval']}
    _write_json(output / 'manifest.json', manifest)
    _write_json(run / 'result.json', {**summary, 'prepared_directory': str(output.relative_to(ROOT)),
                                     'manifest_sha256': fingerprint(output / 'manifest.json')['sha256']})
    _write_json(run / 'status.json', {'state': 'completed', 'gpu_used': False, 'models_loaded': False})
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__': main()
