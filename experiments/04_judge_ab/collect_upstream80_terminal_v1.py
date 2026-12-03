#!/usr/bin/env python3
"""80 questions x 4 turns: real BGE-M3 -> SetR -> Extractor.
No Judge, no Reasoner, no Gold or Oracle evidence.
Four disjoint rank pages from one original-question BGE search.
This is NOT the historical Judge-Gap adaptive query policy.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import subprocess
import sys
import tomllib
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
BASE = ROOT / "experiments/04_judge_ab/pilot_candidates_20261201_01"
QUESTIONS = BASE / "real_upstream80_inputs_v1/questions.jsonl"
OUT = BASE / "upstream80_force4_rankpages_v1"
CONFIG = ROOT / "experiments/03_benchmark/tempomed/frozen_shuffle.toml"

BENCHMARKS = (
    "HealthContradict",
    "TempoMed",
    "HotpotQA",
    "2WikiMultiHopQA",
)
POLICY = "original_question_bge_stable_global_rank_pages_20x4_v1"

INDEXES = {
    "HealthContradict": ROOT / "artifacts/indexes/healthcontradict/retrieved_v1_bge_m3_bf16",
    "TempoMed": ROOT / "artifacts/indexes/tempomed_mcq_v1/bge_m3_bf16_20261106_01",
    "HotpotQA": ROOT / "artifacts/indexes/hotpotqa/fullwiki_bge_m3_bf16_20261130_01",
}

sys.path.insert(0, str(ROOT / "src"))

from medical_conflict_rag.contracts import (
    Candidate, SourceRef, Evidence, RetrievalHit,
    LoopConfig, OutputFormatError,
)
from medical_conflict_rag.data import CorpusItem
from medical_conflict_rag.pipeline import (
    LoopState, WorkingSet, make_pool, make_sentences,
)
from medical_conflict_rag.adapters import (
    build_setr_messages, parse_selection, parse_extraction,
)
from medical_conflict_rag.generation import (
    TransformersChatBackend, generation_configs,
)
from medical_conflict_rag.model_ports import (
    QwenRoles, SetRSelector, ModelPorts,
)
from medical_conflict_rag.retrieval import (
    BgeM3Encoder, DenseIndex, DenseRetriever, _vectors,
)


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(
                        f"{path}:{number}: {exc}"
                    ) from exc


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    temporary.replace(path)


def load_config():
    cfg = tomllib.loads(CONFIG.read_text())
    local = tomllib.loads(
        (ROOT / "configs/local.toml").read_text()
    )
    assets = tomllib.loads(
        (ROOT / "configs/assets.toml").read_text()
    )["models"]

    loop = cfg["loop"]
    require(
        loop["strategy"] == "A"
        and loop["max_turns"] == 4
        and loop["candidate_limit"] == 20
        and loop["old_max"] == 0
        and loop["novelty"] == "retrieval_batch",
        "Loop configuration differs from baseline"
    )
    require(
        cfg["retrieval"]["top_k"] == 20
        and cfg["compute_dtype"] == "bfloat16",
        "Retrieval / dtype configuration mismatch"
    )

    model_names = (
        "bge_m3",
        "setr_round3_epoch1",
        "qwen3_4b_instruct_2507",
    )
    models = {}
    for name in model_names:
        value = Path(local["models"][name])
        models[name] = (
            value if value.is_absolute() else ROOT / value
        ).resolve()

    return cfg, assets, models


def load_questions():
    rows = list(read_jsonl(QUESTIONS))
    require(len(rows) == 80, "Question count != 80")
    require(
        Counter(r["benchmark"] for r in rows)
        == Counter({b: 20 for b in BENCHMARKS}),
        "Benchmark distribution incorrect"
    )
    require(
        len({(r["benchmark"], r["question_id"]) for r in rows}) == 80,
        "Duplicate question IDs"
    )
    for r in rows:
        require(
            isinstance(r["question"], str)
            and r["question"].strip()
            and r["max_turns"] == 4,
            f"Invalid question: {r['question_id']}"
        )
    return rows


def find_corpus(benchmark, args, index_path):
    if benchmark == "2WikiMultiHopQA":
        return find_corpus(
            "HotpotQA", args, INDEXES["HotpotQA"]
        )

    overrides = {
        "HealthContradict": args.corpus_health,
        "TempoMed": args.corpus_tempo,
        "HotpotQA": args.corpus_hotpot,
    }

    if overrides[benchmark]:
        return Path(overrides[benchmark]).resolve()

    preferred = {
        "HealthContradict":
            ROOT / "artifacts/data/derived/healthcontradict/preparation_v1/inputs/corpus.jsonl",
        "TempoMed":
            ROOT / "artifacts/data/derived/tempomed/mcq_v1/inputs/corpus.jsonl",
    }

    if benchmark in preferred and preferred[benchmark].is_file():
        return preferred[benchmark].resolve()

    tokens = {
        "HealthContradict": ("healthcontradict",),
        "TempoMed": ("tempomed",),
        "HotpotQA": ("hotpot", "fullwiki"),
    }[benchmark]

    candidates = {
        p.resolve()
        for p in (ROOT / "artifacts/data").rglob("corpus.jsonl")
        if "/inputs/" in str(p)
        and any(token in str(p).lower() for token in tokens)
    }

    if len(candidates) > 1:
        manifest = json.loads(
            (index_path / "manifest.json").read_text()
        )
        expected = manifest["candidate_ids"][:3]
        matched = []

        for path in sorted(candidates):
            try:
                first = []
                with path.open(encoding="utf-8") as f:
                    while len(first) < 3:
                        line = f.readline()
                        if not line:
                            break
                        if line.strip():
                            first.append(json.loads(line)["candidate_id"])
                if first == expected:
                    matched.append(path)
            except Exception:
                continue

        candidates = set(matched)

    require(
        len(candidates) == 1,
        f"{benchmark}: corpus ambiguous/missing: "
        f"{sorted(map(str, candidates))[:15]}. "
        "Specify --corpus-hotpot/--corpus-health/--corpus-tempo."
    )
    return next(iter(candidates))


def preflight(args):
    questions = load_questions()
    cfg, assets, models = load_config()

    paths = {}
    for benchmark in BENCHMARKS:
        if benchmark == "2WikiMultiHopQA":
            require(
                args.allow_wiki_share,
                "2Wiki requires explicit --allow-wiki-share"
            )

        index = INDEXES[
            "HotpotQA"
            if benchmark == "2WikiMultiHopQA"
            else benchmark
        ]
        require(
            (index / "manifest.json").is_file(),
            f"Missing index: {index}"
        )

        corpus = find_corpus(benchmark, args, index)
        require(corpus.is_file(), f"Missing corpus: {corpus}")

        manifest = json.loads(
            (index / "manifest.json").read_text()
        )
        enc = manifest["encoding"]

        require(
            manifest["schema"] == "dense_index_v1"
            and manifest["mode"] == "model_embeddings",
            f"{benchmark}: unsupported index schema"
        )
        require(
            enc["asset_id"] == "bge_m3"
            and enc["revision"] == assets["bge_m3"]["revision"]
            and enc["max_length"] == cfg["retrieval"]["max_length"]
            and enc["compute_dtype"] == "bfloat16",
            f"{benchmark}: BGE index identity mismatch"
        )

        paths[benchmark] = (corpus, index)
        print(
            "[INPUT]", benchmark,
            "corpus=", corpus,
            "index=", index,
            "rows=", manifest["rows"],
            flush=True
        )

    for name, model in models.items():
        require(
            (model / "config.json").is_file(),
            f"Missing model {name}: {model}"
        )

    print(
        "Preflight: PASS",
        "80 questions / 4 turns / No GPU used",
        flush=True
    )
    return questions, cfg, assets, models, paths


def load_index(corpus_path, index_path, spec):
    corpus = []

    for row in read_jsonl(corpus_path):
        src = dict(row["source"])
        src["section_path"] = tuple(src["section_path"])

        candidate = Candidate(
            row["candidate_id"],
            row["text"],
            SourceRef(**src),
            row["structure_refs"],
        )

        require(
            candidate.text == row["embedding_text"],
            "Corpus text / embedding mismatch"
        )
        corpus.append(
            CorpusItem(candidate, row["embedding_text"])
        )

    # DenseIndex.load checks the complete corpus/index identity.
    return DenseIndex.load(
        index_path, tuple(corpus), spec
    )


def retrieval_pages(index, encoder, question):
    import numpy as np

    require(len(index._items) >= 80, "Index has fewer than 80 rows")

    vector = _vectors(
        encoder.encode([question]), 1, encoder.spec.dimension
    )[0]

    scores = index._vectors @ vector
    indices = np.argsort(-scores, kind="stable")[:80]

    pages = []
    for page in range(4):
        hits = []
        for j, idx in enumerate(
            indices[page * 20:(page + 1) * 20]
        ):
            idx = int(idx)
            hit = RetrievalHit(
                copy.deepcopy(index._items[idx].candidate),
                j + 1,
                float(scores[idx])
            )
            hits.append((hit, page * 20 + j + 1))
        pages.append(hits)

    return pages


def collect_one(question, ports, index, encoder, loop, stream):
    state = LoopState(
        question["question_id"], question["question"]
    )
    traces = []

    for turn, page in enumerate(
        retrieval_pages(index, encoder, question["question"]), 1
    ):
        hits = tuple(item for item, _ in page)
        before = state.working

        trace = {
            "schema_version": 1,
            "mode": "upstream_no_judge_real_model",
            "benchmark": question["benchmark"],
            "question_id": question["question_id"],
            "question_sha256": hashlib.sha256(
                question["question"].encode()
            ).hexdigest(),
            "turn": turn,
            "retrieval_policy": POLICY,
            "retrieval_query": question["question"],
            "query_gap_items": [],
            "global_bge_ranks": [rank for _, rank in page],
            "retrieval_hits": [asdict(x) for x in hits],
            "judge_called": False,
            "reasoner_called": False,
            "judge_evidence_view": None,
            "status": "running",
            "stop_reason": None,
            "evidence_view_policy": loop.evidence_view_policy,
        }

        stage = "retrieval"

        try:
            seen_before = set(state.history.ids)
            state.history.ingest(
                hits, turn, question["question"]
            )

            pool = make_pool(
                state, hits, loop, turn, seen_before
            )
            trace["candidate_pool"] = pool

            candidates = tuple(
                state.history.get(r["candidate_id"])
                for r in pool
            )
            selected_ids = ()
            extracted = ()

            if candidates:
                stage = "setr"
                trace["setr_messages"] = build_setr_messages(
                    question["question"], candidates
                )

                raw = ports.select(
                    question["question"], candidates
                )
                trace["setr_raw"] = asdict(raw)

                positions, audit = parse_selection(
                    raw, len(candidates)
                )
                trace["setr_parser_audit"] = audit

                selected_ids = tuple(
                    candidates[i - 1].candidate_id
                    for i in positions
                )
                selected = tuple(
                    state.history.get(i)
                    for i in selected_ids
                )

                stage = "extractor"
                sentences = make_sentences(
                    selected, ports
                )
                trace["sentence_map"] = [
                    asdict(s) for s in sentences
                ]

                if sentences:
                    raw = ports.extract(
                        question["question"], sentences
                    )
                    trace["extractor_raw"] = asdict(raw)

                    picked = parse_extraction(
                        raw, sentences
                    )
                    extracted = tuple(
                        Evidence.from_sentence(
                            s, state.history.get(s.candidate_id)
                        )
                        for s in picked
                    )

            trace["setr_selected_ids"] = list(selected_ids)

            working = WorkingSet(turn, selected_ids)
            changes = state.memory.update(
                extracted,
                working,
                loop.evidence_view_policy,
                turn
            )
            state.working = working

            state.document_selection_history.append({
                "turn": turn,
                "selected_candidate_ids": list(selected_ids),
            })

            trace.update({
                "status": "complete",
                "extracted_evidence": [
                    asdict(x) for x in extracted
                ],
                "judge_evidence_view": [
                    asdict(x) for x in state.memory.view()
                ],
                "evidence_changes": changes,
                "working_set_before": asdict(before),
                "working_set_after": asdict(working),
                "document_selection_history": copy.deepcopy(
                    state.document_selection_history
                ),
            })

        except OutputFormatError as exc:
            trace.update({
                "status": "incomplete",
                "stop_reason": "invalid_" + stage + "_output",
                "format_error": str(exc),
            })

        except Exception as exc:
            trace.update({
                "status": "critical_error",
                "stop_reason": "critical_" + stage + "_error",
                "critical_error_type": type(exc).__name__,
                "error_message": str(exc),
            })
            stream.write(
                json.dumps(trace, ensure_ascii=False) + "\n"
            )
            stream.flush()
            raise

        stream.write(
            json.dumps(trace, ensure_ascii=False) + "\n"
        )
        stream.flush()
        traces.append(trace)

        if trace["status"] != "complete":
            break

    return traces


def gpu_guard():
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "1",
        "Set CUDA_VISIBLE_DEVICES=1"
    )
    probe = subprocess.run(
        [
            "nvidia-smi", "--id=1",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    require(
        not probe.stdout.strip(),
        f"GPU1 occupied: {probe.stdout}"
    )


def run(args):
    rows, cfg, assets, models, sources = preflight(args)

    require(
        not OUT.exists(),
        f"Output already exists, refusing overwrite: {OUT}"
    )
    gpu_guard()

    loop = LoopConfig(**cfg["loop"])
    budgets = generation_configs(cfg["generation"])

    OUT.mkdir(parents=True, exist_ok=False)

    manifest = {
        "status": "running",
        "started_at": now(),
        "input_sha256": sha(QUESTIONS),
        "query_policy": POLICY,
        "loop_config": asdict(loop),
        "config_sha256": sha(CONFIG),
        "preflight": {
            "models": {k: str(v) for k, v in models.items()},
        },
        "model_calls": {"judge": 0, "reasoner": 0},
        "no_gold_visible": True,
        "no_oracle_visible": True,
        "not_original_gap_driven_online_RAG": True,
        "gpu_physical_index": 1,
        "source_code_sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in sorted(
                (ROOT / "src/medical_conflict_rag").glob("*.py")
            )
        },
    }
    save_json(OUT / "manifest.json", manifest)

    counts = Counter()
    current = {"benchmark": "", "question_id": ""}

    with (
        (OUT / "model_calls.jsonl").open("x") as calls,
        (OUT / "traces.jsonl").open("x") as traces,
        (OUT / "question_results.jsonl").open("x") as results,
    ):
        def call_sink(record):
            require(
                record["role"] in ("setr", "extractor"),
                f"Forbidden role: {record['role']}"
            )
            counts[record["role"]] += 1
            calls.write(
                json.dumps(
                    {**current, **record},
                    ensure_ascii=False
                ) + "\n"
            )
            calls.flush()

        encoder = BgeM3Encoder.from_local(
            models["bge_m3"],
            expected_revision=assets["bge_m3"]["revision"],
            device="cuda:0",
            compute_dtype="bfloat16",
            batch_size=cfg["retrieval"]["batch_size"],
            max_length=cfg["retrieval"]["max_length"],
        )

        setr = TransformersChatBackend.from_local(
            models["setr_round3_epoch1"],
            asset_id="setr_round3_epoch1",
            model_type="llama",
            device="cuda:0",
            compute_dtype="bfloat16",
            call_sink=call_sink,
        )

        qwen = TransformersChatBackend.from_local(
            models["qwen3_4b_instruct_2507"],
            asset_id="qwen3_4b_instruct_2507",
            model_type="qwen3",
            device="cuda:0",
            compute_dtype="bfloat16",
            call_sink=call_sink,
        )

        roles = QwenRoles(
            qwen,
            {
                k: budgets[k]
                for k in ("extractor", "judge", "reasoner")
            },
            citation_id_mode=cfg["generation"]["citation_id_mode"],
            document_order_mode=cfg["generation"]["document_order_mode"],
        )

        selector = SetRSelector(setr, budgets["setr"])
        cached_key = None
        index = None

        for benchmark in BENCHMARKS:
            corpus_path, index_path = sources[benchmark]
            key = (
                corpus_path.resolve(),
                index_path.resolve()
            )

            if key != cached_key:
                if index is not None:
                    del index
                    gc.collect()

                print(
                    "[INDEX]", benchmark,
                    index_path,
                    flush=True
                )

                index = load_index(
                    corpus_path,
                    index_path,
                    encoder.spec,
                )
                cached_key = key

            ports = ModelPorts(
                DenseRetriever(
                    index, encoder, top_k=20
                ),
                selector,
                roles,
            )

            questions = [
                r for r in rows
                if r["benchmark"] == benchmark
            ]

            for number, question in enumerate(questions, 1):
                current.update(
                    benchmark=benchmark,
                    question_id=question["question_id"],
                )

                print(
                    "[QUESTION]", benchmark,
                    f"{number}/20",
                    question["question_id"],
                    flush=True
                )

                seq = collect_one(
                    question, ports, index,
                    encoder, loop, traces
                )

                complete = (
                    len(seq) == 4
                    and all(
                        x["status"] == "complete"
                        for x in seq
                    )
                )

                record = {
                    "benchmark": benchmark,
                    "question_id": question["question_id"],
                    "complete_four_turns": complete,
                    "turn_count": len(seq),
                    "evidence_counts": [
                        len(x.get("judge_evidence_view") or [])
                        for x in seq
                    ],
                    "failure_reason": (
                        None if complete
                        else seq[-1]["stop_reason"]
                    ),
                }

                results.write(
                    json.dumps(
                        record, ensure_ascii=False
                    ) + "\n"
                )
                results.flush()

                counts[
                    "completed" if complete else "incomplete"
                ] += 1

                save_json(
                    OUT / "status.json",
                    {
                        "completed": counts["completed"],
                        "incomplete": counts["incomplete"],
                        "timestamp": now(),
                    }
                )

    success = (
        counts["completed"] == 80
        and counts["incomplete"] == 0
    )

    manifest.update({
        "status": "complete" if success else "partial",
        "collected_four_turns": counts["completed"],
        "incomplete_questions": counts["incomplete"],
        "model_calls": {
            "setr": counts["setr"],
            "extractor": counts["extractor"],
            "judge": 0,
            "reasoner": 0,
        },
        "files": {
            name: {
                "sha256": sha(OUT / name),
                "bytes": (OUT / name).stat().st_size,
            }
            for name in (
                "traces.jsonl",
                "question_results.jsonl",
                "model_calls.jsonl",
            )
        },
        "finished_at": now(),
    })

    save_json(
        OUT / "final_manifest.json",
        manifest
    )

    save_json(
        OUT / "final_status.json",
        {
            "status": manifest["status"],
            "questions_completed": counts["completed"],
            "questions_incomplete": counts["incomplete"],
            "setr_calls": counts["setr"],
            "extractor_calls": counts["extractor"],
            "judge_calls": 0,
            "reasoner_calls": 0,
        }
    )

    print(
        "[DONE]",
        counts["completed"], "/80 complete",
        "incomplete=", counts["incomplete"],
        flush=True
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("preflight", "run")
    )
    parser.add_argument(
        "--allow-wiki-share",
        action="store_true",
    )
    for name in ("health", "tempo", "hotpot"):
        parser.add_argument("--corpus-" + name)

    args = parser.parse_args()

    if args.action == "preflight":
        preflight(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
