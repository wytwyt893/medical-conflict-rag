"""Nonstandard source-format boundaries; synthetic data, no network or models."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ENTRY=Path(__file__).resolve().parents[2]/'experiments/03_benchmark/common/audit_evidence_benchmarks.py'
SPEC=importlib.util.spec_from_file_location('evidence_benchmark_eda',ENTRY)
MODULE=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class EvidenceBenchmarkFormatTests(unittest.TestCase):
    def decode(self,text):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'fixture.jsonl'
            path.write_text(text)
            before=path.read_bytes()
            result=MODULE.sequence_json(path)
            self.assertEqual(path.read_bytes(),before)
            return result

    def test_pretty_records_keep_original_noncontinuous_ids(self):
        records=[{'idx':98,'Question':'first'},{'idx':100,'Question':'second'}]
        text='\n\n'.join(json.dumps(r,indent=2) for r in records)
        self.assertEqual(self.decode(text),records)

    def test_unicode_and_blank_lines_inside_string_are_not_record_boundaries(self):
        record={'text':'before\u2028after\n\ninside'}
        self.assertEqual(self.decode(json.dumps(record,ensure_ascii=False)),[record])

    def test_invalid_trailing_content_is_not_silently_dropped(self):
        with self.assertRaises(json.JSONDecodeError):
            self.decode('{"idx":1}\nnot-json')

    def test_array_container_cannot_be_mistaken_for_object_sequence(self):
        with self.assertRaises(ValueError):
            self.decode('[{"idx":1}]')


if __name__=='__main__':
    unittest.main()
