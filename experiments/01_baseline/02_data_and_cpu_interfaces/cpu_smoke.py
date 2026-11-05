#!/usr/bin/env python3
"""Write A/B scripted CPU traces. No models, real QA data, GPU, or training."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="A new directory below artifacts/runs")
    parser.add_argument("--strategy", choices=["A", "B", "both"], default="both")
    parser.add_argument("--old-max", type=int, required=True,
                        help="Explicit CPU fixture parameter; not a research default")
    parser.add_argument("--new-min", type=int, required=True)
    parser.add_argument("--pool-order", choices=["old_first", "new_first"], required=True)
    parser.add_argument("--novelty", choices=["retrieval_batch", "first_seen"], required=True)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "artifacts/runs"):
        raise ValueError("Output must stay in project artifacts/runs")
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
