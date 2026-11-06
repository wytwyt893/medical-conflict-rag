#!/usr/bin/env python3
"""CPU检查：loop模拟A/B循环；retrieval用假向量检查检索接口。均不加载模型。"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from medical_conflict_rag.contracts import LoopConfig
from medical_conflict_rag.adapters import LEGACY_SOURCES
from medical_conflict_rag.pipeline import run_simulation
from medical_conflict_rag.simulation import demo_fixture


def check_retrieval(output):
    """保留原假向量检查：真实cpgQA输入，190段/1097题，不测语义效果。"""
    import numpy as np
    from medical_conflict_rag.data import fingerprint, load_inputs, verify_prepared
    from medical_conflict_rag.retrieval import DenseIndex, DenseRetriever, EncoderSpec

    class HashFixtureEncoder:
        def __init__(self):
            self.spec = EncoderSpec("cpu_hash_fixture_not_bge", "shake256_fixture_v1",
                                    fingerprint(Path(__file__))["sha256"], 1024, 8192, "float32", True)

        def encode(self, texts):
            rows = []
            for text in texts:
                raw = hashlib.shake_256(text.encode()).digest(self.spec.dimension * 4)
                vector = np.frombuffer(raw, dtype="<u4").astype(np.float64) / (2 ** 32) - 0.5
                rows.append((vector / np.linalg.norm(vector)).astype(np.float32))
            return np.stack(rows)

    data_config = tomllib.loads((ROOT / "configs/data.toml").read_text())["prepared"]["cpgqa_engineering_v1"]
    version = ROOT / data_config["root"]
    if fingerprint(version / "manifest.json")["sha256"] != data_config["manifest_sha256"]:
        raise ValueError("Prepared data manifest identity changed")
    verify_prepared(version)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="A new directory below artifacts/runs")
    parser.add_argument("--mode", choices=["loop", "retrieval"], default="loop",
                        help="loop保持原A/B模拟用法；retrieval仅用假向量检查接口")
    parser.add_argument("--strategy", choices=["A", "B", "both"], default="both")
    parser.add_argument("--old-max", type=int,
                        help="Explicit CPU fixture parameter; not a research default")
    parser.add_argument("--new-min", type=int)
    parser.add_argument("--pool-order", choices=["old_first", "new_first"])
    parser.add_argument("--novelty", choices=["retrieval_batch", "first_seen"])
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if output == ROOT / "artifacts/runs" or not output.is_relative_to(ROOT / "artifacts/runs"):
        raise ValueError("Output must stay in project artifacts/runs")
    parameters = (args.old_max, args.new_min, args.pool_order, args.novelty)
    if args.mode == "retrieval":
        if any(value is not None for value in parameters) or args.strategy != "both":
            parser.error("retrieval模式不接受A/B循环参数")
        check_retrieval(output)
        return
    if any(value is None for value in parameters):
        parser.error("loop模式须明确提供--old-max、--new-min、--pool-order和--novelty")
    strategies = ["A", "B"] if args.strategy == "both" else [args.strategy]
    base_path = ROOT / "configs/pipeline.toml"
    base = tomllib.loads(base_path.read_text())
    configs = [LoopConfig(strategy, base["selection"]["candidate_limit"], args.old_max if strategy == "B" else 0,
                          args.new_min, args.pool_order, args.novelty, base["controller"]["max_turns"])
               for strategy in strategies]
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"mode": "scripted_cpu_simulation", "model_weights_loaded": False,
                "gpu_used": False, "training": False, "real_qa_dataset_used": False,
                "parameters_are_fixture_examples_not_research_defaults": True,
                "configs": [asdict(config) for config in configs],
                "pipeline_config_sha256": hashlib.sha256(base_path.read_bytes()).hexdigest(),
                "entry_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "legacy_setr_sources": LEGACY_SOURCES,
                "code_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in (ROOT / "src/medical_conflict_rag").glob("*.py")}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summaries = []
    with (output / "traces.jsonl").open("x") as stream:
        def sink(trace):
            stream.write(json.dumps(trace, ensure_ascii=False) + "\n")
            stream.flush()
        for config in configs:
            ports, updates = demo_fixture(config.strategy, config.old_max)
            state = run_simulation("cpu:demo", "What are the purpose and current conditions for tool X?",
                                   config, ports, conflict_updates=updates, trace_sink=sink)
            snapshot = state.snapshot()
            snapshot["strategy"] = config.strategy
            (output / (config.strategy + "_state.json")).write_text(
                json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n")
            summary = {"strategy": config.strategy, "turns": len(state.traces),
                       "history_ids": list(state.history.ids),
                       "working_set": list(state.working.candidate_ids),
                       "visible_evidence_sources": [item.candidate_id for item in state.memory.view()],
                       "archived_evidence_sources": [item.candidate_id for item in state.memory.records.values()],
                       "stop_reason": state.stop_reason,
                       "conflict_statuses": [row["status"] for row in state.conflicts.records.values()]}
            assert state.stop_reason == "sufficient"
            assert len(state.history.ids) == 4
            assert all(len(trace["candidate_pool"]) <= 20 for trace in state.traces)
            assert list(state.memory.view()) == list(ports.answer_views[-1])
            if config.strategy == "B":
                assert "fixture:B:v1" not in summary["visible_evidence_sources"]
                assert "fixture:B:v1" in summary["archived_evidence_sources"]
            summaries.append(summary)
    result = {"status": "passed", "scope": "CPU scripted contracts/state/trace only",
              "gpu_used": False, "model_weights_loaded": False, "summaries": summaries}
    assert "torch" not in sys.modules and "transformers" not in sys.modules
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    report = json.dumps(result, ensure_ascii=False, indent=2)
    (output / "run.log").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
