#!/usr/bin/env python3
"""Two separate phases: label-free GPU query encoding; frozen-output CPU evaluation.

Retrieval coverage on historical cpgQA is an engineering measurement, not a blind
conflict benchmark or a clinical QA accuracy result. No weights are loaded in eval.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tomllib

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.contracts import IdentityError
from medical_conflict_rag.data import fingerprint, load_inputs
from medical_conflict_rag.retrieval import BgeM3Encoder, DenseIndex, EncoderSpec

PREPARED = ROOT / "artifacts/data/prepared/cpgqa_engineering_v1"
INDEX = ROOT / "artifacts/indexes/cpgqa_engineering_v1/bge_m3_bf16_20261105_01"


def write(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def project_run(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT / "artifacts/runs"):
        raise ValueError("Use a project run directory")
    return path


def encode(output, physical_gpu):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(physical_gpu):
        raise ValueError("An explicit single GPU mapping is required")
    status = {"state": "running", "pid": os.getpid(), "gpu_used": False, "training": False,
              "started_at": datetime.now(timezone.utc).isoformat(), "automatic_retry": False}
    write(output / "status.json", status)
    (output / "pid").write_text(str(os.getpid()) + "\n")
    started = time.monotonic()
    try:
        probe = subprocess.run(["nvidia-smi", "--id=" + str(physical_gpu), "--query-gpu=memory.used",
                                "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
        if int(probe.stdout.strip()) != 0:
            raise RuntimeError("Selected GPU is occupied; stop without retry or displacement")
        frozen_questions = fingerprint(PREPARED / "inputs/questions.jsonl")
        frozen_corpus = fingerprint(PREPARED / "inputs/corpus.jsonl")
        corpus, questions = load_inputs(PREPARED / "inputs")
        local = tomllib.loads((ROOT / "configs/local.toml").read_text())
        assets = tomllib.loads((ROOT / "configs/assets.toml").read_text())["models"]
        model = Path(local["models"]["bge_m3"])
        if not model.is_absolute():
            model = ROOT / model
        encoder = BgeM3Encoder.from_local(model, expected_revision=assets["bge_m3"]["revision"],
                    device="cuda:0", compute_dtype="bfloat16", batch_size=8, max_length=8192)
        DenseIndex.load(INDEX, tuple(corpus.values()), encoder.spec)
        status["gpu_used"] = True; write(output / "status.json", status)
        vectors = encoder.encode([row.question for row in questions])
        if (fingerprint(PREPARED / "inputs/questions.jsonl") != frozen_questions
                or fingerprint(PREPARED / "inputs/corpus.jsonl") != frozen_corpus):
            raise IdentityError("Inputs changed during real query encoding")
        if vectors.shape != (len(questions), 1024) or vectors.dtype != np.float32:
            raise IdentityError("Unexpected real BGE query-vector shape/dtype")
        np.save(output / "query_vectors.npy", vectors, allow_pickle=False)
        with (output / "questions.jsonl").open("x") as stream:
            for row in questions:
                stream.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
        manifest = {"mode": "real_bge_query_embeddings", "purpose": "historical_cpgqa_engineering_coverage",
            "encoding": asdict(encoder.spec), "queries": len(questions), "corpus_rows": len(corpus),
            "question_input_file": frozen_questions,
            "corpus_input_file": frozen_corpus,
            "index_manifest": fingerprint(INDEX / "manifest.json"),
            "question_ids": [row.question_id for row in questions],
            "vectors": fingerprint(output / "query_vectors.npy"), "reference_labels_read": False,
            "physical_gpu": physical_gpu, "gpu_used": True, "training": False,
            "entry_sha256": fingerprint(Path(__file__))["sha256"]}
        write(output / "manifest.json", manifest)
        write(output / "result.json", {"status": "real_query_encoding_completed", "queries": len(questions),
            "dimension": 1024, "elapsed_seconds": time.monotonic() - started,
            "labels_used_for_encoding": False, "qa_accuracy_evaluated": False})
        status["state"] = "completed"
        print("Real label-free query encoding complete:", len(questions), flush=True)
    except Exception as exc:
        status.update(state="failed_stopped_no_retry", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        status["finished_at"] = datetime.now(timezone.utc).isoformat()
        write(output / "status.json", status)


def evaluate(queries, output):
    manifest = json.loads((queries / "manifest.json").read_text())
    if json.loads((queries / "status.json").read_text())["state"] != "completed":
        raise ValueError("Evaluate only frozen completed embeddings")
    if manifest["mode"] != "real_bge_query_embeddings" or manifest["encoding"]["simulation"]:
        raise IdentityError("Cannot evaluate fake vectors as real BGE retrieval")
    for name, expected in [(PREPARED / "inputs/questions.jsonl", manifest["question_input_file"]),
            (PREPARED / "inputs/corpus.jsonl", manifest["corpus_input_file"]),
            (INDEX / "manifest.json", manifest["index_manifest"]),
            (queries / "query_vectors.npy", manifest["vectors"])]:
        if fingerprint(name) != expected:
            raise IdentityError("Frozen query/index/input file changed")
    corpus, questions = load_inputs(PREPARED / "inputs")
    if [row.question_id for row in questions] != manifest["question_ids"]:
        raise IdentityError("Question ID/order drift")
    index = DenseIndex.load(INDEX, tuple(corpus.values()), EncoderSpec(**manifest["encoding"]))
    qvectors = np.load(queries / "query_vectors.npy", allow_pickle=False)
    cvectors = np.load(INDEX / "vectors.npy", allow_pickle=False)
    if qvectors.shape != (len(questions), manifest["encoding"]["dimension"]) or qvectors.dtype != np.float32:
        raise IdentityError("Unexpected query vectors")
    if not np.isfinite(qvectors).all() or not np.allclose(np.linalg.norm(qvectors, axis=1), 1, atol=1e-5):
        raise IdentityError("Query vectors must be finite and L2-normalized")
    # Labels are opened only here, after model-free ranking of frozen real vectors.
    scores = qvectors @ cvectors.T
    ranking = np.argsort(-scores, axis=1, kind="stable")[:, :20]
    label_rows = [json.loads(line) for line in (PREPARED / "evaluation/labels.jsonl").read_text().splitlines()]
    labels = {row["qid"]: row for row in label_rows}
    if len(labels) != len(label_rows) or set(labels) != set(manifest["question_ids"]):
        raise IdentityError("Reference label identities do not match full question batch")
    counts = {str(k): {"primary_chunk_hits": 0, "acceptable_chunk_hits": 0} for k in (1, 5, 20)}
    with (output / "per_question.jsonl").open("x") as stream:
        for row, order, row_scores in zip(questions, ranking, scores):
            ids = [index.candidate_ids[int(position)] for position in order]
            label = labels[row.question_id]
            primary, acceptable = label["source_chunk"], set(label["acceptable_source_chunks"])
            if primary not in corpus or not acceptable or not acceptable <= set(corpus):
                raise IdentityError("Reference evidence points outside the fixed corpus")
            hits = {}
            for k in (1, 5, 20):
                primary_hit, acceptable_hit = primary in ids[:k], bool(set(ids[:k]) & acceptable)
                counts[str(k)]["primary_chunk_hits"] += int(primary_hit)
                counts[str(k)]["acceptable_chunk_hits"] += int(acceptable_hit)
                hits[str(k)] = {"primary_chunk_hit": primary_hit, "acceptable_chunk_hit": acceptable_hit}
            stream.write(json.dumps({"question_id": row.question_id, "candidate_ids": ids,
                "scores": [float(row_scores[int(position)]) for position in order],
                "reference_primary_chunk": primary, "reference_acceptable_chunks": sorted(acceptable),
                "coverage": hits}) + "\n")
    for values in counts.values():
        values["denominator_all_questions"] = len(questions)
        values["primary_chunk_hit_rate"] = values["primary_chunk_hits"] / len(questions)
        values["acceptable_chunk_hit_rate"] = values["acceptable_chunk_hits"] / len(questions)
    result = {"status": "completed_historical_retrieval_coverage", "questions": len(questions),
        "corpus_rows": len(corpus), "at_k": counts, "ties": "fixed_corpus_order", "gpu_used_in_evaluation": False,
        "embedding_run": str(queries.relative_to(ROOT)), "labels_used_for_encoding": False,
        "labels_used_for_ranking": False, "qa_accuracy_evaluated": False,
        "independent_generalization_or_conflict_result": False,
        "limitations": ["Historical single-guideline cpgQA; training independence not established.",
                        "Chunk coverage is not semantic support, answer accuracy, or conflict handling."]}
    write(output / "result.json", result)
    write(output / "manifest.json", {"phase": "model_free_posthoc_evaluation", "entry_sha256": fingerprint(Path(__file__))["sha256"],
        "embedding_manifest": fingerprint(queries / "manifest.json"), "labels": fingerprint(PREPARED / "evaluation/labels.jsonl")})
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("encode", "evaluate"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--queries")
    parser.add_argument("--physical-gpu", type=int, default=1)
    args = parser.parse_args()
    output = project_run(args.output)
    if output.exists():
        raise FileExistsError("Never overwrite a query/evaluation run")
    output.mkdir(parents=True)
    if args.phase == "encode":
        encode(output, args.physical_gpu)
    elif args.queries:
        evaluate(project_run(args.queries), output)
    else:
        raise ValueError("Evaluation requires frozen --queries")


if __name__ == "__main__":
    main()
