"""CPU review: explain lexical failures without changing labels, refs, or Gold."""
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
M = importlib.import_module('experiments.02_research.07_treerag_reproduction.qwen38_local.review_rows')


class SyntheticRegistry:
    def __init__(self, text):
        self.text = 'HEAD ' + text

    def resolve(self, origin):
        return self.text[origin['char_start']:origin['char_end']]

    def source_links(self, origin):
        return [dict(chunk_id='synthetic_chunk', origin_start=origin['char_start'],
            origin_end=origin['char_end'], quote=self.resolve(origin))]


def span(text):
    return dict(span_id='synthetic_span', text=text, source_spans=[dict(unit_start=0,
        unit_end=len(text), origin=dict(char_start=5, char_end=5 + len(text)))])


class ReviewTests(unittest.TestCase):
    def test_topic_variants_are_literal_matches_not_medical_effects(self):
        for text in ['rapid antigen testing', 'rapid antigen test', 'rapid antigen tests',
                     'rapid antigen detection testing', 'RAPID ANTIGEN DETECTION TEST']:
            self.assertEqual(M.RAPID_VARIANT.search(text).group(), text)
        # Topic is still antigen testing; no claim about whether it is recommended.
        self.assertIsNotNone(M.RAPID_VARIANT.search('No rapid antigen test is recommended.'))
        for text in ['rapid antibody test', 'PCR test', 'rapid antigen treatment', 'antigen tests']:
            self.assertIsNone(M.RAPID_VARIANT.search(text))

    def test_variant_diagnostic_cannot_switch_model_ref_or_other_condition(self):
        error = dict(code='unsupported_label', field='rapid_antigen_testing', ref='C2')
        payload = dict(topics=[dict(value='rapid_antigen_testing', ref='C2')])
        spans = dict(C2=dict(text='rapid antigen tests'))
        self.assertIsNotNone(M.variant_match(error, payload, spans))
        self.assertIsNone(M.variant_match(dict(error, ref='T1'), payload, spans))
        self.assertIsNone(M.variant_match(dict(error, field='infection_status'), payload, spans))
        self.assertIsNone(M.variant_match(error, dict(topics=[dict(value='rapid_antigen_testing', ref='T1')]), spans))

    def test_literal_offsets_restore_original_source_not_an_invented_quote(self):
        text = 'Use rapid antigen tests in this synthetic sentence.'
        match = M.RAPID_VARIANT.search(text)
        proof = M.anchored_quote(span(text), match.start(), match.end(), SyntheticRegistry(text))
        self.assertEqual(proof['quote'], 'rapid antigen tests')
        self.assertEqual(proof['original_sources'][0]['origin']['char_start'], 5 + match.start())

    def test_changed_original_or_unmapped_separator_is_not_accepted(self):
        text = 'rapid antigen tests'
        with self.assertRaises(ValueError):
            M.anchored_quote(span(text), 0, len(text), SyntheticRegistry('rapid antibody test'))
        broken = span(text); broken['source_spans'][0]['unit_start'] = 1
        with self.assertRaises(ValueError):
            M.anchored_quote(broken, 0, len(text), SyntheticRegistry(text))

    def test_literal_omission_is_reported_without_filling_model_field(self):
        source = dict(unit=dict(table_layout='pico_recommendation'), spans=dict(C2=dict(text='with any risk factor(s)')))
        payload = dict(observed_conditions=[])
        facts = dict(conditions=dict(risk_status=dict(value='with_risk', literal_start=0, literal_end=20,
                                                     literal_quote='with any risk factor')))
        with patch.object(M.C.V.V1, 'grounded_literal_facets', return_value=facts):
            missing = M.missing_literals(payload, source)
        self.assertEqual(missing[0]['field'], 'risk_status')
        self.assertEqual(payload['observed_conditions'], [])
        self.assertIn('not_human_gold', missing[0]['status'])

    def test_diagnostic_questions_do_not_prove_positive_infection(self):
        source = dict(unit=dict(table_layout='pico_recommendation'),
                      spans=dict(C2=dict(text='Should a rapid antigen test diagnose patients with COVID-19?')))
        self.assertEqual(M.schema_limits(source), [])
        source = dict(unit=dict(table_layout='treatment'),
                      spans=dict(C1=dict(text='Cancer patients with COVID-19, intubated (WHO 6)')))
        gaps = M.schema_limits(source)
        self.assertEqual({r['concept'] for r in gaps}, {'cancer_population', 'intubation', 'positive_infection_as_reported'})
        self.assertTrue(all('not_a_model_omission' in r['status'] for r in gaps))

    def test_content_and_citation_consistency_are_separate(self):
        first = dict(topics=[dict(value='rapid_antigen_testing', ref='T1')], observed_conditions=[])
        second = dict(topics=[dict(value='rapid_antigen_testing', ref='C2')], observed_conditions=[])
        self.assertEqual(M.signature(first), M.signature(second))
        self.assertNotEqual(M.signature(first, citations=True), M.signature(second, citations=True))


if __name__ == '__main__':
    unittest.main()
