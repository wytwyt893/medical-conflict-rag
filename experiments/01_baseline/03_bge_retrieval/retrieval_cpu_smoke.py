#!/usr/bin/env python3
"""Exercise real corpus/queries with deterministic fake vectors, never BGE predictions."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import tomllib

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from medical_conflict_rag.data import fingerprint, load_inputs, verify_prepared
from medical_conflict_rag.retrieval import DenseIndex, DenseRetriever, EncoderSpec


class HashFixtureEncoder:
    """Pseudorandom normalized vectors for wiring checks, not a semantic retriever."""
    def __init__(self):
        self.spec = EncoderSpec("cpu_hash_fixture_not_bge", "shake256_fixture_v1",
                                fingerprint(Path(__file__))["sha256"], 1024, 8192, "float32", True)

    def encode(self, texts):
        rows = []
        for text in texts:
            raw = hashlib.shake_256(text.encode()).digest(self.spec.dimension * 4)
            vector = np.frombuffer(raw, dtype="<u4").astype(np.float64) / (2 ** 32) - 0.5
            vector = (vector / np.linalg.norm(vector)).astype(np.float32)
            rows.append(vector)
        return np.stack(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New project artifacts/runs directory")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output == ROOT / "artifacts/runs" or not output.is_relative_to(ROOT / "artifacts/runs"):
        raise ValueError("CPU outputs must stay below artifacts/runs; fake index is not a production index")
    config_path = ROOT / "configs/data.toml"
    data_config = tomllib.loads(config_path.read_text())["prepared"]["cpgqa_engineering_v1"]
    version = ROOT / data_config["root"]
    if fingerprint(version / "manifest.json")["sha256"] != data_config["manifest_sha256"]:
        raise ValueError("Prepared data manifest identity changed")
    verify_prepared(version)  # Byte-level integrity only; label contents never enter retrieval.
    corpus, questions = load_inputs(version / "inputs")
    items = tuple(corpus.values())
    output.mkdir(parents=True, exist_ok=False)
    encoder = HashFixtureEncoder()
    manifest = {"mode": "fake_vectors_cpu_check", "semantic_retrieval_quality_evaluated": False,
                "model_weights_loaded": False, "gpu_used": False, "training": False,
                "real_bge_embeddings_computed": False, "encoder": asdict(encoder.spec),
                "inputs_manifest_sha256": fingerprint(version / "manifest.json")["sha256"],
                "entry_sha256": fingerprint(Path(__file__))["sha256"],
                "code_sha256": {str(p.relative_to(ROOT)): fingerprint(p)["sha256"]
                                for p in sorted((ROOT / "src/medical_conflict_rag").glob("*.py"))}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    index = DenseIndex.build(items, encoder)
    index.save(output / "fake_index")
    loaded = DenseIndex.load(output / "fake_index", items, encoder.spec)
    retriever = DenseRetriever(loaded, encoder, top_k=20)
    total_hits = 0
    with (output / "traces.jsonl").open("x") as stream:
        for question in questions:
            hits = retriever.retrieve(question.question, 1)
            assert len(hits) == min(20, len(corpus))
            assert len({hit.candidate.candidate_id for hit in hits}) == len(hits)
            assert [hit.rank for hit in hits] == list(range(1, len(hits) + 1))
            assert all(hits[i].score >= hits[i + 1].score for i in range(len(hits) - 1))
            assert all(hit.candidate == corpus[hit.candidate.candidate_id].candidate for hit in hits)
            # Save/reload must preserve the same query scores and source identities.
            assert hits == index.search(question.question, encoder)
            stream.write(json.dumps({"question_id": question.question_id, "query": question.question,
                "turn": 1, "mode": "fake_vectors_cpu_check", "hits": [
                    {"candidate_id": hit.candidate.candidate_id, "rank": hit.rank, "score": hit.score,
                     "source": asdict(hit.candidate.source),
                     "text_sha256": hashlib.sha256(hit.candidate.text.encode()).hexdigest()}
                    for hit in hits]}, ensure_ascii=False) + "\n")
            total_hits += len(hits)
    assert "torch" not in sys.modules and "transformers" not in sys.modules
    result = {"status": "passed_cpu_dense_interface_checks", "corpus_rows": len(items),
              "questions_checked": len(questions), "candidate_records_checked": total_hits,
              "candidate_limit": 20, "index_roundtrip_verified": True,
              "stable_ids_text_sources_preserved": True, "labels_used_for_retrieval": False,
              "fake_vectors_generated": True, "real_bge_embeddings_computed": False,
              "model_weights_loaded": False, "gpu_used": False, "pipeline_ready": False,
              "semantic_retrieval_quality_evaluated": False}
    report = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    (output / "result.json").write_text(report)
    (output / "run.log").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
