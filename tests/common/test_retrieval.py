"""Dense retrieval boundaries; fake vectors only, no torch/Transformers or weights."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from medical_conflict_rag.contracts import Candidate, IdentityError, SourceRef
from medical_conflict_rag.data import CorpusItem
from medical_conflict_rag.retrieval import BgeM3Encoder, DenseIndex, DenseRetriever, EncoderSpec


SPEC = EncoderSpec("cpu_fixture", "fixture_v1", "1" * 64, 2, 8192, "float32", True)


class FakeEncoder:
    def __init__(self, mapping, spec=SPEC):
        self.spec, self.mapping, self.calls = spec, mapping, []

    def encode(self, texts):
        self.calls.append(list(texts))
        return np.asarray([self.mapping[text] for text in texts], dtype=np.float32)


def item(key, text=None, version="v1"):
    return CorpusItem(Candidate(key, text or key, SourceRef("document", version, dataset="fixture"),
                                {"tree_path": ["root", key]}), text or key)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.items = [item("a"), item("b"), item("c")]
        self.encoder = FakeEncoder({"a": [0, 1], "b": [1, 0], "c": [1, 0], "query": [1, 0]})

    def test_cosine_order_ties_and_source_mapping(self):
        index = DenseIndex.build(self.items, self.encoder)
        hits = DenseRetriever(index, self.encoder).retrieve("query", 1)
        self.assertEqual([hit.candidate.candidate_id for hit in hits], ["b", "c", "a"])
        self.assertEqual([hit.rank for hit in hits], [1, 2, 3])
        self.assertEqual([hit.score for hit in hits], [1.0, 1.0, 0.0])
        self.assertEqual(hits[0].candidate.source, self.items[1].candidate.source)
        self.assertEqual(self.encoder.calls, [["a", "b", "c"], ["query"]])

    def test_top_twenty_budget_and_corpus_shortfall(self):
        items = [item(str(i)) for i in range(25)]
        encoder = FakeEncoder({**{str(i): [1, 0] for i in range(25)}, "query": [1, 0]})
        index = DenseIndex.build(items, encoder)
        self.assertEqual(len(index.search("query", encoder)), 20)
        for budget in (0, 21, True):
            with self.assertRaises(ValueError):
                index.search("query", encoder, top_k=budget)
        self.assertEqual(len(DenseIndex.build(self.items, self.encoder).search("query", self.encoder)), 3)

    def test_query_encoder_identity_changes_stop_before_encoding(self):
        index = DenseIndex.build(self.items, self.encoder)
        for changed in (replace(SPEC, revision="other"), replace(SPEC, simulation=False),
                        replace(SPEC, max_length=512), replace(SPEC, asset_content_sha256="2" * 64),
                        replace(SPEC, compute_dtype="float16")):
            other = FakeEncoder(self.encoder.mapping, changed)
            with self.assertRaises(IdentityError):
                index.search("query", other)
            self.assertEqual(other.calls, [])

    def test_invalid_vectors_are_not_silently_repaired(self):
        for bad in ([[0, 0]], [[2, 0]], [[float("nan"), 0]], [[float("inf"), 0]], [[1, 0, 0]]):
            with self.subTest(bad=bad), self.assertRaises(IdentityError):
                DenseIndex([item("a")], np.asarray(bad, dtype=np.float32), SPEC)
        with self.assertRaises(IdentityError):
            DenseIndex([item("a")], np.asarray([[1, 0]], dtype=np.int32), SPEC)

    def test_empty_inputs_and_duplicate_ids_stop(self):
        for values in ([], [item("a"), item("a", version="v2")]):
            with self.assertRaises(IdentityError):
                DenseIndex.build(values, self.encoder)
        index = DenseIndex.build(self.items, self.encoder)
        with self.assertRaises(ValueError):
            index.search(" ", self.encoder)

    def test_same_text_different_versions_are_not_merged(self):
        values = [item("a:v1", "same text", "v1"), item("a:v2", "same text", "v2")]
        encoder = FakeEncoder({"same text": [1, 0], "query": [1, 0]})
        hits = DenseIndex.build(values, encoder).search("query", encoder)
        self.assertEqual([hit.candidate.source.version for hit in hits], ["v1", "v2"])

    def test_snapshot_and_returned_metadata_do_not_alias_input(self):
        index = DenseIndex.build(self.items, self.encoder)
        self.items[1].candidate.structure_refs["tree_path"].append("changed")
        hit = index.search("query", self.encoder)[0]
        self.assertEqual(hit.candidate.structure_refs["tree_path"], ["root", "b"])
        hit.candidate.structure_refs["tree_path"].append("another change")
        self.assertEqual(index.search("query", self.encoder)[0].candidate.structure_refs["tree_path"], ["root", "b"])

    def test_saved_index_roundtrip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fake_index"
            index = DenseIndex.build(self.items, self.encoder)
            manifest = index.save(path)
            self.assertEqual(manifest["mode"], "fake_vectors_cpu_check")
            loaded = DenseIndex.load(path, self.items, SPEC)
            self.assertEqual(loaded.search("query", self.encoder), index.search("query", self.encoder))
            with self.assertRaises(FileExistsError):
                index.save(path)

    def test_changed_text_source_order_or_encoder_cannot_reuse_index(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fake_index"
            DenseIndex.build(self.items, self.encoder).save(path)
            for changed in ([item("a", "new text"), *self.items[1:]],
                            [item("a", version="v2"), *self.items[1:]], list(reversed(self.items))):
                with self.assertRaises(IdentityError):
                    DenseIndex.load(path, changed, SPEC)
            with self.assertRaises(IdentityError):
                DenseIndex.load(path, self.items, replace(SPEC, simulation=False))

    def test_corrupted_vector_file_and_row_mapping_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            for case in ("vectors", "mapping"):
                path = Path(temporary) / case
                DenseIndex.build(self.items, self.encoder).save(path)
                if case == "vectors":
                    with (path / "vectors.npy").open("ab") as stream:
                        stream.write(b"changed")
                else:
                    manifest = json.loads((path / "manifest.json").read_text())
                    manifest["candidate_ids"] = ["a", "c", "b"]
                    (path / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaises(IdentityError):
                    DenseIndex.load(path, self.items, SPEC)

    def test_backend_errors_are_not_retried_or_replaced(self):
        class FailingEncoder(FakeEncoder):
            def encode(self, texts):
                self.calls.append(list(texts))
                raise RuntimeError("backend failed")
        encoder = FailingEncoder({})
        with self.assertRaisesRegex(RuntimeError, "backend failed"):
            DenseIndex.build(self.items, encoder)
        self.assertEqual(len(encoder.calls), 1)

    def test_backend_cannot_change_encoder_identity_during_encoding(self):
        class ChangingEncoder(FakeEncoder):
            def encode(self, texts):
                values = super().encode(texts)
                self.spec = replace(self.spec, revision="changed_during_call")
                return values
        with self.assertRaises(IdentityError):
            DenseIndex.build(self.items, ChangingEncoder(self.encoder.mapping))
        index = DenseIndex.build(self.items, self.encoder)
        with self.assertRaises(IdentityError):
            index.search("query", ChangingEncoder(self.encoder.mapping))

    def test_live_encode_rejects_bare_string_instead_of_treating_it_as_characters(self):
        with self.assertRaises(ValueError):
            BgeM3Encoder().encode("query")

    def test_live_loader_rejects_cpu_or_invalid_parameters_before_model_import(self):
        for device, dtype, batch in [("cpu", "float32", 1), ("cuda:0", "unknown", 1),
                                      ("cuda:0", "float32", 0)]:
            with self.assertRaises(ValueError):
                BgeM3Encoder.from_local(Path("/does/not/exist"), expected_revision="fixed",
                                         device=device, compute_dtype=dtype, batch_size=batch)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)

    def test_overlength_text_stops_before_model_inference(self):
        class Tokenizer:
            def __call__(self, texts, **kwargs):
                self.kwargs = kwargs
                return {"input_ids": [[1] * 11]}
            def pad(self, *args, **kwargs):
                raise AssertionError("Length check must precede tensor/model work")
        encoder = BgeM3Encoder()
        encoder.spec, encoder.batch_size, encoder._tokenizer = replace(SPEC, max_length=10), 1, Tokenizer()
        with self.assertRaisesRegex(ValueError, "no silent truncation"):
            encoder.encode(["too long"])
        self.assertFalse(encoder._tokenizer.kwargs["truncation"])

    def test_changed_model_metadata_stops_before_torch_import(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            receipt = {"asset_id": "bge_m3", "canonical_source": "BAAI/bge-m3", "canonical_revision": "wrong",
                       "canonical_identity": "hf_lfs_sha256_and_git_blob", "files": []}
            (path / "DOWNLOAD.json").write_text(json.dumps(receipt))
            with self.assertRaises(IdentityError):
                BgeM3Encoder.from_local(path, expected_revision="fixed", device="cuda:0",
                                         compute_dtype="float32", batch_size=1)
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
