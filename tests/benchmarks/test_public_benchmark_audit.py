"""Audit boundaries, using artificial records only; no benchmark labels changed."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

ENTRY = Path(__file__).resolve().parents[2] / 'experiments/03_benchmark/common/audit_public_benchmarks.py'
SPEC = importlib.util.spec_from_file_location('public_benchmark_audit', ENTRY)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PublicBenchmarkAuditTests(unittest.TestCase):
    def test_unicode_line_separator_inside_json_text_is_not_a_new_record(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'fixture.jsonl'
            p.write_text(json.dumps({'text': 'before\u2028after'}, ensure_ascii=False) + '\n')
            self.assertEqual(MODULE.jsonl(p), [{'text': 'before\u2028after'}])

    def test_corpus_whitelist_excludes_question_membership_and_truth(self):
        original = {'id': 'doc-a', 'text': 'source', 'stance': 'no', 'gold': 'yes', 'topic_id': 1}
        result = MODULE.project_document(original['id'], original['text'])
        self.assertEqual(result['text'], 'source')
        self.assertFalse({'stance', 'gold', 'topic_id', 'query_stance'} & result.keys())

    def test_capture_timestamp_does_not_invent_publication_or_effective_date(self):
        result = MODULE.project_document('doc-a', 'source', captured_at='2020-01-01')
        self.assertEqual(result['captured_at'], '2020-01-01')
        for field in ('published_at', 'effective_at', 'knowledge_change_types', 'applicable_population', 'version_relations'):
            self.assertIsNone(result[field])

    def test_equal_text_keeps_distinct_source_identity(self):
        docs = [MODULE.project_document('v1', 'equal'), MODULE.project_document('v2', 'equal')]
        self.assertEqual(len({d['candidate_id'] for d in docs}), 2)

    def test_excel_duplicate_turns_and_empty_gold_are_preserved(self):
        xml = '''<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
        <row r="1"><c r="A1" t="inlineStr"><is><t>turn_num</t></is></c><c r="B1" t="inlineStr"><is><t>gold</t></is></c></row>
        <row r="2"><c r="A2"><v>1</v></c><c r="B2" t="inlineStr"><is><t>first</t></is></c></row>
        <row r="3"><c r="A3"><v>1</v></c><c r="B3"/></row>
        </sheetData></worksheet>'''
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'fixture.xlsx'
            with zipfile.ZipFile(p, 'w') as z:
                z.writestr('xl/worksheets/sheet1.xml', xml)
            rows = MODULE.xlsx_rows(p)['xl/worksheets/sheet1.xml']
            self.assertEqual(rows, [{'turn_num': '1', 'gold': 'first'}, {'turn_num': '1', 'gold': ''}])


if __name__ == '__main__':
    unittest.main()
