"""Synthetic boundaries for label isolation and reversible medical source slicing."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

ENTRY = Path(__file__).resolve().parents[2] / 'experiments/03_benchmark/tempomed/prepare_tempomed.py'
SPEC = importlib.util.spec_from_file_location('tempomed_preparation', ENTRY)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CharacterTokenizer:
    """Exercise Unicode offsets without loading a tokenizer or model."""
    def num_special_tokens_to_add(self, pair): return 2
    def encode(self, text, add_special_tokens=True):
        return SimpleNamespace(ids=list(range(len(text) + (2 if add_special_tokens else 0))),
                               offsets=[(i, i + 1) for i in range(len(text))])


class TempoMedPreparationTests(unittest.TestCase):
    def block(self, pmid='123'):
        return {'passage_id': 'pubmed:' + pmid + ':sha:fixture:p:7', 'passage_index': 7,
                'text': '旧版α；新版β🙂', 'bioc_offset_as_released': 44,
                'type': 'paragraph', 'section_type': 'METHODS',
                'section_path': ['Title', 'Section'], 'quality_flags': []}

    def document(self, pmid='123'):
        return {'document_id': 'pubmed:' + pmid, 'source_path': 'fixture.json',
                'source_sha256': 'fixture', 'publication_year_as_released': '2023',
                'guideline_year_title_candidates': ['2022']}

    def test_model_question_never_serializes_gold_explanation_or_source_pair(self):
        row = {'idx': 730, 'Question': 'Clinical question?', 'PMID_current': 'SECRET_NEW_PMID',
               'PMID_prior': 'SECRET_OLD_PMID', 'Answer': {'Correct': 'A',
                   'Explanation': 'SECRET_EXPLANATION', **{'Choice_' + k: k + ' visible choice' for k in 'ABCDE'}}}
        before = json.dumps(row)
        q = MODULE.input_question(row, 'revision')
        self.assertEqual(set(q), {'question_id', 'question', 'language'})
        self.assertTrue(q['question_id'].endswith(':730'))
        self.assertNotIn('SECRET', json.dumps(q))
        self.assertEqual(json.dumps(row), before)
        self.assertIn('E. E visible choice', q['question'])

    def test_unicode_chunks_cover_entire_original_with_bounded_tokens(self):
        text = '  中文α🙂 text\n尾端  '
        spans = MODULE.split_spans(text, CharacterTokenizer(), 8, 2)
        seen = set()
        for a, b, n in spans:
            seen.update(range(a, b)); self.assertLessEqual(n, 8)
        self.assertEqual(seen, set(range(len(text))))
        self.assertGreater(len(spans), 1)

    def test_no_implicit_truncation_when_overlap_is_invalid(self):
        with self.assertRaises(ValueError):
            MODULE.split_spans('long enough', CharacterTokenizer(), 8, 6)

    def test_evidence_maps_back_to_original_unicode_passage(self):
        block = self.block()
        c = MODULE.candidate_record(block, (3, len(block['text']), 7), self.document())
        e = MODULE.resolve_span(c, 1, 4, block)
        self.assertEqual(e['text'], block['text'][4:7])
        self.assertEqual(e['passage_char_start'], 4)
        changed = dict(block, text='DIFFERENT')
        with self.assertRaises(MODULE.IdentityError): MODULE.resolve_span(c, 1, 4, changed)
        with self.assertRaises(MODULE.IdentityError): MODULE.resolve_span(c, 0, 999, block)

    def test_identical_text_from_different_sources_keeps_distinct_identity(self):
        left = MODULE.candidate_record(self.block('123'), (0, 4, 6), self.document('123'))
        right = MODULE.candidate_record(self.block('456'), (0, 4, 6), self.document('456'))
        self.assertEqual(left['text'], right['text'])
        self.assertNotEqual(left['candidate_id'], right['candidate_id'])
        self.assertNotEqual(left['source']['document_id'], right['source']['document_id'])

    def test_shared_source_groups_are_transitive_and_have_no_split_assignment(self):
        rows = [{'PMID_current': '2', 'PMID_prior': '1'},
                {'PMID_current': '3', 'PMID_prior': '2'},
                {'PMID_current': '5', 'PMID_prior': '4'}]
        roots, groups = MODULE.source_components(rows)
        self.assertEqual(len(groups), 2)
        self.assertEqual(roots['1'], roots['3'])
        self.assertNotEqual(roots['1'], roots['4'])
        self.assertEqual(MODULE.source_components(list(reversed(rows))), (roots, groups))

    def test_table_layout_problems_are_flagged_without_rewriting_text(self):
        text = 'Dose1Drug2'
        flags = MODULE.paragraph_flags(text, 'table', {'xml': '<table><tr><td rowspan="2">1</td></tr></table>'})
        self.assertIn('table_has_rowspan_or_colspan', flags)
        self.assertIn('table_xml_missing', MODULE.paragraph_flags(text, 'table', {}))
        self.assertEqual(text, 'Dose1Drug2')

    def test_explicit_question_year_mismatch_flags_without_relabeling(self):
        row = {'Question': 'According to the guideline issued in 2026, choose one.', 'Year_current': 2025}
        result = MODULE.question_year_audit(row)
        self.assertIn('explicit_question_year_differs_from_current_year_field', result['quality_flags'])
        self.assertEqual(row['Year_current'], 2025)
        other = MODULE.question_year_audit({'Question': 'Use the 2026 guideline.', 'Year_current': 2026})
        self.assertFalse(other['pattern_matched'])
        self.assertEqual(other['quality_flags'], [])

    def test_table_cell_boundaries_survive_as_separate_review_coordinates(self):
        block = self.block()
        block['document_id'] = 'pubmed:123'
        block['infons_as_released'] = {'xml': '<table><tr><th>Drug</th><th>Dose</th></tr><tr><td>X</td><td colspan="2">5 mg</td></tr></table>'}
        result = MODULE.table_cells(block)
        self.assertEqual(result['rows'][1]['cells'][1]['text_from_xml_itertext'], '5 mg')
        self.assertEqual(result['rows'][1]['cells'][1]['colspan_as_released'], '2')
        self.assertFalse(result['used_to_replace_corpus_text'])
        self.assertEqual(block['text'], '旧版α；新版β🙂')


if __name__ == '__main__': unittest.main()
