"""Protect clinical source context, sentence boundaries and XML evidence provenance."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

ENTRY = Path(__file__).resolve().parents[2] / 'experiments/03_benchmark/tempomed/prepare_tempomed_context.py'
SPEC = importlib.util.spec_from_file_location('tempomed_context', ENTRY)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


class Tokenizer:
    def num_special_tokens_to_add(self, pair): return 2
    def encode(self, text, add_special_tokens=True):
        return SimpleNamespace(ids=list(range(len(text) + (2 if add_special_tokens else 0))),
                               offsets=[(i, i+1) for i in range(len(text))])


class Segmenter:
    def segment(self, text):
        import re
        return [SimpleNamespace(start=m.start(), end=m.end(), sent=m[0])
                for m in re.finditer(r'.+?(?:[.!?](?:\s+|$)|$)', text, re.S) if m[0]]


class ContextChunkingTests(unittest.TestCase):
    def chunker(self, limit=160):
        return M.Chunker(Tokenizer(), Segmenter(), {'max_tokens_with_special': limit,
                'heading_budget_tokens': 40, 'overlap_sentence_budget_tokens': 35,
                'table_context_budget_tokens': 80})

    def block(self, i, text, kind='paragraph', section='METHODS', pmid='1', inf=None):
        return {'passage_id': f'pubmed:{pmid}:p:{i}', 'document_id': 'pubmed:'+pmid,
                'passage_index': i, 'text': text, 'type': kind, 'section_type': section,
                'infons_as_released': inf or {}, 'section_path': ['Title', 'Section'],
                'candidate_view_exclusion_reason': 'heading' if kind in ['front', 'title_1'] else None}

    def document(self):
        return {'document_id': 'pubmed:1', 'title': 'Title', 'source_sha256': 'abc',
                'source_path': 'source.json', 'publication_year_as_released': '2023',
                'guideline_year_title_candidates': ['2022']}

    def candidate(self, item, c): return M.make_candidate(item, self.document(), c)

    def test_adjacent_conditions_and_recommendations_share_context(self):
        blocks = [self.block(0, 'Title', 'front'), self.block(1, 'Eligible patients', 'title_1'),
                  self.block(2, 'For condition X only:'), self.block(3, 'Consider A. Avoid B if Y.')]
        chunks = M.prose_chunks(blocks, self.chunker())
        self.assertEqual(len(chunks), 1)
        self.assertIn('For condition X only:', M.rendered(chunks[0]['pieces']))
        self.assertIn('Consider A.', M.rendered(chunks[0]['pieces']))
        self.assertIn('Eligible patients', M.rendered(chunks[0]['pieces']))

    def test_repeated_heading_text_does_not_merge_distinct_heading_regions(self):
        blocks = [self.block(0, 'Title', 'front'), self.block(1, 'Recommendations', 'title_1'),
                  self.block(2, 'Condition X. Recommendation A.'),
                  self.block(3, 'Recommendations', 'title_1'), self.block(4, 'Condition Y. Recommendation B.')]
        chunks = M.prose_chunks(blocks, self.chunker())
        self.assertEqual(len(chunks), 2)
        self.assertFalse(any('Condition X.' in M.rendered(c['pieces']) and 'Condition Y.' in M.rendered(c['pieces']) for c in chunks))

    def test_context_never_crosses_source_identity(self):
        with self.assertRaises(M.IdentityError):
            M.prose_chunks([self.block(1, 'A.'), self.block(2, 'B.', pmid='2')], self.chunker())

    def test_long_paragraph_is_split_only_between_complete_sentences_when_possible(self):
        block = self.block(1, ('First sentence is complete. Second sentence is complete. Third is complete. ')*3)
        c = self.chunker(100)
        chunks = c.pack(c.units(block, []), [])
        for item in chunks:
            self.assertTrue(M.rendered(item['pieces']).rstrip().endswith('.'))
            self.assertNotIn('oversize_sentence_exact_slice_needs_review', item['flags'])
            self.assertLessEqual(c.tokens(M.rendered(item['pieces'])),100)

    def test_single_oversize_sentence_retains_all_source_characters_with_explicit_flag(self):
        block = self.block(1, 'a'*300 + '.')
        c = self.chunker(100); items = c.pack(c.units(block, []), [])
        spans = []
        for item in items:
            self.assertIn('oversize_sentence_exact_slice_needs_review', item['flags'])
            for p in item['pieces']:
                if p['origin']: spans.append((p['origin']['char_start'],p['origin']['char_end']))
        self.assertTrue(M.intervals_cover(block['text'],spans))

    def test_multispan_source_mapping_includes_headings_and_both_paragraphs(self):
        blocks=[self.block(0,'Title','front'),self.block(1,'For X only.'),self.block(2,'Use A.')]
        c=self.chunker();item=M.prose_chunks(blocks,c)[0];row=self.candidate(item,c)
        mapped=M.resolve_evidence(row,0,len(row['text']),{b['passage_id']:b for b in blocks})
        self.assertTrue(mapped['multi_span'])
        self.assertEqual({p['origin']['passage_id'] for p in mapped['source_fragments']},set(b['passage_id'] for b in blocks))
        bad=dict(row,text=row['text'].replace('Use A.','Use B.'))
        with self.assertRaises(M.IdentityError):M.resolve_evidence(bad,0,len(bad['text']),{b['passage_id']:b for b in blocks})

    def test_formatting_only_and_incomplete_source_maps_are_rejected(self):
        c=self.chunker();b=self.block(0,'Fact.')
        item={'pieces':[M.fmt('Label: '),M.passage_piece(b)],'kind':'prose','primary_passage_ids':[b['passage_id']],'flags':[]}
        row=self.candidate(item,c)
        with self.assertRaises(M.FormattingOnlyEvidence) as raised:
            M.resolve_evidence(row,0,6,{b['passage_id']:b})
        self.assertEqual(''.join(f['text'] for f in raised.exception.formatting_fragments), 'Label:')
        row['structure_refs']['source_map']=row['structure_refs']['source_map'][1:]
        with self.assertRaises(M.IdentityError):M.resolve_evidence(row,0,len(row['text']),{b['passage_id']:b})

    def test_table_rowspan_empty_columns_and_header_binding(self):
        xml='<table><thead><tr><th>Drug</th><th>Condition</th></tr></thead><tbody><tr><td rowspan="2">A</td><td>X</td></tr><tr><td>Y</td></tr><tr><td>B</td></tr></tbody></table>'
        b=self.block(1,'A X Y B','table','TABLE',inf={'xml':xml,'id':'t1'})
        grid=M.table_grid(b)
        self.assertEqual(grid['header_rows'],[0])
        self.assertEqual(grid['body_groups'][0],[1,2])
        self.assertIn('C1: A',M.rendered(grid['rows'][2]))
        self.assertIn('C2: [empty]',M.rendered(grid['rows'][3]))

    def test_table_xml_text_tail_nodes_roundtrip_with_caption_and_footnote(self):
        xml='<table><thead><tr><th>Drug</th><th>Dose</th></tr></thead><tbody><tr><td>A</td><td>5 <i>mg</i> daily</td></tr></tbody></table>'
        b=self.block(1,'A 5mg daily','table','TABLE',inf={'xml':xml,'id':'t1'})
        b['_headings']=[]
        note=self.block(2,'Only for X.','table_foot','TABLE',inf={'id':'t1'})
        c=self.chunker(180);items,grid=M.table_context_chunks(b,[note],[],c)
        row=self.candidate(items[0],c)
        self.assertIn('Drug',row['text']);self.assertIn('Only for X.',row['text'])
        mapping=M.resolve_evidence(row,0,len(row['text']),{b['passage_id']:b,note['passage_id']:note})
        self.assertIn('xml_text',{v['origin']['kind'] for v in mapping['source_fragments']})
        self.assertTrue(any(v['text']==' daily' for v in mapping['source_fragments']))

    def test_tables_are_barriers_between_prose_regions(self):
        blocks=[self.block(1,'Condition X.'),self.block(2,'Table A','table','TABLE'),self.block(3,'Condition Y.')]
        rows=M.prose_chunks(blocks,self.chunker())
        self.assertEqual(len(rows),2)

    def test_explicit_colon_lead_in_is_linked_to_immediately_following_table(self):
        intro=self.block(1,'For condition X only:')
        table=self.block(2,'A X','table','TABLE',inf={'id':'t1','xml':'<table><tr><td>A</td><td>X</td></tr></table>'})
        blocks=[intro,table];M.prose_chunks(blocks,self.chunker())
        leads=M.preceding_table_leads(table,blocks,[])
        self.assertEqual([b['passage_id'] for b in leads],[intro['passage_id']])
        c=self.chunker(160)
        items,_=M.table_context_chunks(table,[dict(intro,_table_context_role='lead_in')],[],c)
        self.assertIn('For condition X only:',M.rendered(items[0]['pieces']))
        self.assertEqual(items[0]['linked_lead_in_ids'],[intro['passage_id']])

    def test_generated_empty_table_column_label_is_not_a_clinical_lead_in(self):
        block=self.block(1,'A','table','TABLE')
        pieces=[M.passage_piece(block),M.fmt(' | C2: ')]
        items=self.chunker().pack([{'pieces':pieces,'block':block,'flags':[]}],[])
        self.assertNotIn('terminal_lead_in_needs_following_context_review',items[0]['flags'])


if __name__=='__main__':unittest.main()
