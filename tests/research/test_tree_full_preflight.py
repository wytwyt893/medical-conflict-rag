"""Do not apply the tested row semantics to arbitrary tables in the full corpus."""
from importlib import import_module
import unittest

M = import_module('experiments.02_research.07_treerag_reproduction.tree04_full_v1.preflight')
Reader = import_module('experiments.02_research.07_treerag_reproduction.tree04_full_v1.source_reader')


class FullPreflightTests(unittest.TestCase):
    def test_exact_tested_header_layout_is_recognized(self):
        header = 'C1: Population | C2: Intention | C3: Intervention | C4: SoR | C5: QoE | C6: References'
        self.assertEqual(M.tested_layout([header], []), 'treatment')

    def test_population_intervention_words_do_not_override_column_order(self):
        wrong = 'C1: Study | C2: Intervention | C3: Population | C4: Results'
        self.assertIsNone(M.tested_layout([wrong], []))
        header = 'C1: Population | C2: Intention | C3: Intervention | C4: SoR | C5: QoE | C6: References'
        self.assertIsNone(M.tested_layout([header], ['nested_table_requires_layout_review']))

    def test_pico_layout_requires_actual_tested_columns(self):
        tail = ' | C2: PICO question | C3: Recommendation | C4: Strength of recommendationa | C5: Overall certainty of the evidenceb | C6: References'
        for first in ['A', 'C']:
            self.assertEqual(M.tested_layout(['C1: ' + first + tail], []), 'pico_recommendation')
        self.assertIsNone(M.tested_layout(['C1: PICO question | C2: Recommendation'], []))

    def test_canonical_text_cannot_be_rewritten_for_the_original_index(self):
        with self.assertRaises(ValueError):
            M.candidate(dict(embedding_text='synthetic rewrite', text='synthetic original',
                candidate_id='synthetic', source=dict(document_id='synthetic', section_path=[]), structure_refs={}))

    def test_missing_pmid_uses_only_explicit_unique_bioc_id(self):
        doc = dict(id='PMC_SYNTHETIC', passages=[dict(infons={})])
        selected, mode = Reader.select_document([doc], pmid='synthetic_pmid', released_id='PMC_SYNTHETIC')
        self.assertIs(selected, doc)
        self.assertIn('not_new_external_verification', mode)
        with self.assertRaises(ValueError):
            Reader.select_document([doc], pmid='synthetic_pmid', released_id='OTHER_ID')

    def test_ambiguous_or_conflicting_source_identity_is_never_guessed(self):
        doc = dict(id='PMC_SYNTHETIC', passages=[dict(infons={})])
        with self.assertRaises(ValueError):
            Reader.select_document([doc, doc], pmid='synthetic_pmid', released_id='PMC_SYNTHETIC')
        conflict = dict(id='PMC_SYNTHETIC', passages=[dict(infons={'article-id_pmid': 'different_pmid'})])
        with self.assertRaises(ValueError):
            Reader.select_document([conflict], pmid='synthetic_pmid', released_id='PMC_SYNTHETIC')


if __name__ == '__main__':
    unittest.main()
