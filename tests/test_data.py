"""Meaningful C.1 boundaries: label isolation, exact provenance and immutable versions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medical_conflict_rag.contracts import IdentityError
from medical_conflict_rag.data import audit_evaluation, load_inputs, prepare_cpgqa, verify_prepared


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.output = self.root / "prepared" / "v1"
        # Fixture only, not medical data or invented QA gold for an actual dataset.
        text = "Original  sentence.\nSecond line.  "
        self.raw = {"chunk_id": "chunk:one", "document_id": "document:one",
                    "content": text, "embedding_text": text, "source_dataset": "fixture",
                    "section_path": ["section"], "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "char_ranges": [{"char_start": 0, "char_end": len(text), "offset_scope": "context"}]}
        write_rows(self.source / "corpus.jsonl", [self.raw])
        write_rows(self.source / "queries.jsonl", [{"qid": "q:one", "query": "Original question?",
                                                    "language": "en", "original_qid": 1}])
        evidence = {"chunk_id": "chunk:one", "document_id": "document:one",
                    "char_start": 0, "char_end": 19, "offset_scope": "context",
                    "evidence_text": text[:19], "canonical_answer_text": text[:19],
                    "original_answer_text": "historical spelling retained",
                    "resolution_status": "historical_fixture"}
        self.label = {"qid": "q:one", "source_chunk": "chunk:one", "evidence": [evidence],
                      "acceptable_evidence": [evidence], "acceptable_source_chunks": ["chunk:one"]}
        write_rows(self.source / "eval_labels.jsonl", [self.label])
        write_rows(self.source / "duplicate_question_groups.jsonl", [])
        (self.source / "manifest.json").write_text('{}\n')

    def test_original_text_ids_and_labels_are_preserved(self):
        originals = {path.name: path.read_bytes() for path in self.source.iterdir()}
        prepare_cpgqa(self.source, self.output)
        corpus, questions = load_inputs(self.output / "inputs")
        self.assertEqual(corpus["chunk:one"].candidate.text, self.raw["content"])
        self.assertIsNone(corpus["chunk:one"].candidate.source.version)
        self.assertEqual(questions[0].question, "Original question?")
        self.assertEqual((self.output / "evaluation/labels.jsonl").read_bytes(), originals["eval_labels.jsonl"])
        self.assertEqual({path.name: path.read_bytes() for path in self.source.iterdir()}, originals)

    def test_runtime_reader_works_without_access_to_any_labels(self):
        prepare_cpgqa(self.source, self.output)
        # Missing or malformed evaluation files cannot become implicit model inputs.
        (self.output / "evaluation/labels.jsonl").write_text("not valid JSON")
        corpus, questions = load_inputs(self.output / "inputs")
        self.assertEqual(len(corpus), 1)
        self.assertEqual(len(questions), 1)

    def test_injected_label_field_in_input_is_rejected(self):
        prepare_cpgqa(self.source, self.output)
        path = self.output / "inputs/questions.jsonl"
        row = json.loads(path.read_text())
        row["correct_answer"] = "must not enter a model"
        write_rows(path, [row])
        with self.assertRaises(IdentityError):
            load_inputs(self.output / "inputs")

    def test_forged_evidence_span_aborts_without_publishing_a_version(self):
        self.label["evidence"][0]["evidence_text"] = "not the original slice"
        write_rows(self.source / "eval_labels.jsonl", [self.label])
        with self.assertRaises(IdentityError):
            prepare_cpgqa(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_duplicate_question_or_candidate_identity_is_rejected(self):
        write_rows(self.source / "corpus.jsonl", [self.raw, self.raw])
        with self.assertRaises(IdentityError):
            prepare_cpgqa(self.source, self.output)

    def test_changed_content_with_stale_hash_is_rejected(self):
        self.raw["content"] += "changed"
        self.raw["embedding_text"] = self.raw["content"]
        write_rows(self.source / "corpus.jsonl", [self.raw])
        with self.assertRaises(IdentityError):
            prepare_cpgqa(self.source, self.output)

    def test_versions_are_deterministic_and_never_overwritten(self):
        first = prepare_cpgqa(self.source, self.output)
        second_path = self.root / "prepared/v2"
        second = prepare_cpgqa(self.source, second_path)
        self.assertEqual(first, second)
        for path in self.output.rglob("*"):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (second_path / path.relative_to(self.output)).read_bytes())
        with self.assertRaises(FileExistsError):
            prepare_cpgqa(self.source, self.output)

    def test_evaluator_requires_same_question_identity(self):
        prepare_cpgqa(self.source, self.output)
        corpus, questions = load_inputs(self.output / "inputs")
        self.label["qid"] = "different_question"
        write_rows(self.output / "evaluation/labels.jsonl", [self.label])
        with self.assertRaises(IdentityError):
            audit_evaluation(self.output / "evaluation", corpus, questions)

    def test_published_version_detects_modified_file_content(self):
        prepare_cpgqa(self.source, self.output)
        self.assertEqual(verify_prepared(self.output)["status"], "cpu_data_checks_passed")
        path = self.output / "inputs/corpus.jsonl"
        path.write_text(path.read_text() + "\n")
        with self.assertRaises(IdentityError):
            verify_prepared(self.output)

    def test_published_version_rejects_unexpected_inventory(self):
        prepare_cpgqa(self.source, self.output)
        path = self.output / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["outputs"]["../../outside"] = {"bytes": 1, "sha256": "invalid"}
        path.write_text(json.dumps(manifest))
        with self.assertRaises(IdentityError):
            verify_prepared(self.output)


if __name__ == "__main__":
    unittest.main()
