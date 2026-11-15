#!/usr/bin/env python3
"""Exploratory source-page search for manual provenance review, never clinical QA.

Two unreviewed extraction formats are indexed separately inside this audit run.
Only question-input files are read; no evaluation label/advice field is accessed.
Top pages/similarities are review candidates, not clinical support or gold evidence.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.contracts import Candidate, IdentityError, SourceRef
from medical_conflict_rag.data import CorpusItem, Question, fingerprint
from medical_conflict_rag.retrieval import BgeM3Encoder, DenseIndex

INVENTORY = ROOT / "artifacts/data/derived/暂时不用/guidelines/hhs_inventory_v1"
QUESTIONS = ROOT / "artifacts/data/derived/暂时不用/conflictmedqa/interfaces_v1"


def load_material():
    receipt = json.loads((INVENTORY / "manifest.json").read_text())
    for name, row in receipt["output_files"].items():
        if fingerprint(INVENTORY / name) != {"bytes": row["bytes"], "sha256": row["sha256"]}:
            raise IdentityError("Unreviewed source inventory changed")
    pages = [json.loads(line) for line in (INVENTORY / "pages.jsonl").read_text().splitlines()]
    questions, inputs = [], {}
    for profile in ("llama70b", "gpt4o"):
        path = QUESTIONS / profile / "inputs/questions.jsonl"
        inputs[str(path.relative_to(ROOT))] = fingerprint(path)
        candidates = [Question(**json.loads(line)) for line in path.read_text().splitlines()]
        candidates = [row for row in candidates if re.search(r"\bHIV\b", row.question, flags=re.I)]
        if len(candidates) < 20:
            raise ValueError("Insufficient literal HIV-query candidates")
        positions = [index * (len(candidates) - 1) // 19 for index in range(20)]
        questions.extend(candidates[index] for index in positions)
    formats = {}
    for mode in ("plain", "layout"):
        items = []
        for row in pages:
            source = row["source"]
            candidate = Candidate("source-audit:" + mode + ":" + row["page_id"], row[mode + "_text"],
                SourceRef(source["document_id"], source["version"], source["snapshot_date"],
                          "unreviewed_HHS_candidate_source_audit"),
                {"source_page_id": row["page_id"], "pdf_sha256": source["pdf_sha256"], "pdf_page_index": row["pdf_page_index"],
                 "pdf_page_label": row["pdf_page_label"], "extraction_format": mode,
                 "clinical_text_verified": False, "active_inference_corpus": False})
            items.append(CorpusItem(candidate, candidate.text))
        formats[mode] = tuple(items)
    return pages, formats, tuple(questions), inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--physical-gpu", type=int, default=1)
    parser.add_argument("--cpu-prepare-only", action="store_true")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "artifacts/runs") or (output / "manifest.json").exists():
        raise ValueError("Use a new project audit run directory")
    output.mkdir(parents=True, exist_ok=True)
    pages, formats, questions, inputs = load_material()
    local = tomllib.loads((ROOT / "configs/local.toml").read_text())
    model = Path(local["models"]["bge_m3"])
    if not model.is_absolute():
        model = ROOT / model
    manifest = {"purpose": "source_provenance_search_candidates_only_not_qa_or_benchmark",
        "question_selection": "20_evenly_spaced_original_order_literal_HIV_queries_per_profile_no_labels",
        "question_ids": [row.question_id for row in questions], "input_files": inputs,
        "source_inventory_manifest": fingerprint(INVENTORY / "manifest.json"),
        "pages_per_format": len(pages), "formats": list(formats), "physical_gpu": args.physical_gpu,
        "source_extraction_clinically_reviewed": False, "reference_labels_read": False,
        "formal_corpus_activated": False, "conflicts_detected": False, "medical_answers_generated": False,
        "entry_sha256": fingerprint(Path(__file__))["sha256"]}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    if args.cpu_prepare_only:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
        stats = {}
        for mode, items in formats.items():
            lengths = [len(tokenizer(item.embedding_text, add_special_tokens=True, truncation=False)["input_ids"]) for item in items]
            stats[mode] = {"pages": len(items), "max_tokens": max(lengths), "over_8192": sum(n > 8192 for n in lengths)}
        qlengths = [len(tokenizer(row.question, truncation=False)["input_ids"]) for row in questions]
        result = {"status": "cpu_tokenizer_preflight_only", "pages": stats, "queries": len(questions),
                  "max_query_tokens": max(qlengths), "model_weights_loaded": False, "gpu_used": False}
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        if any(row["over_8192"] for row in stats.values()) or max(qlengths) > 8192:
            raise ValueError("Oversized source/query; stop instead of truncating or choosing a new chunk policy")
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu):
        raise ValueError("Explicit physical GPU mapping required")
    status = {"state": "running", "pid": os.getpid(), "gpu_used": False, "automatic_retry": False}
    def save():
        temp = output / "status.tmp";temp.write_text(json.dumps(status, indent=2) + "\n");temp.replace(output / "status.json")
    save(); (output / "pid").write_text(str(os.getpid()) + "\n")
    try:
        gpu = subprocess.run(["nvidia-smi", "--id=" + str(args.physical_gpu), "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
        if int(gpu.stdout.strip()) != 0:
            raise RuntimeError("Selected GPU is occupied; stop without retry")
        assets = tomllib.loads((ROOT / "configs/assets.toml").read_text())["models"]
        encoder = BgeM3Encoder.from_local(model, expected_revision=assets["bge_m3"]["revision"], device="cuda:0",
                                        compute_dtype="bfloat16", batch_size=8, max_length=8192)
        status["gpu_used"] = True; save()
        by_query = {q.question_id: {} for q in questions}
        with (output / "source_page_candidates.jsonl").open("x") as stream:
            for mode, items in formats.items():
                status["stage"] = "encode_" + mode; save(); print("[encode]", mode, len(items), flush=True)
                index = DenseIndex.build(items, encoder)
                index.save(output / (mode + "_audit_index"))
                for question in questions:
                    hits = index.search(question.question, encoder, top_k=20)
                    by_query[question.question_id][mode] = [hit.candidate.structure_refs["source_page_id"] for hit in hits]
                    stream.write(json.dumps({"question_id": question.question_id, "format": mode,
                        "query": question.question, "source_page_candidates": [asdict(hit) for hit in hits],
                        "clinical_support_verified": False}, ensure_ascii=False) + "\n"); stream.flush()
        differences = []
        for qid, modes in by_query.items():
            left, right = set(modes["plain"]), set(modes["layout"])
            differences.append({"question_id": qid, "physical_page_set_jaccard": len(left & right) / len(left | right),
                                "same_top_page": modes["plain"][0] == modes["layout"][0]})
        for name, expected in inputs.items():
            if fingerprint(ROOT / name) != expected:
                raise IdentityError("Question input changed during source audit")
        result = {"status": "source_page_candidates_prepared_for_human_review", "queries": len(questions),
            "pages_per_format": len(pages), "mean_page_set_jaccard": sum(row["physical_page_set_jaccard"] for row in differences) / len(differences),
            "same_top_page_queries": sum(row["same_top_page"] for row in differences),
            "query_diagnostics": differences, "formal_corpus_activated": False,
            "clinical_recall_or_qa_accuracy_measured": False, "conflicts_identified": False,
            "limitations": ["Native page text is unreviewed; neither format is selected as correct.",
                            "A nearest page/similarity is not proof of support or a clinical confidence score."]}
        (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        status["state"] = "completed"
        print("Source search complete; no labels or medical answers generated", flush=True)
    except Exception as exc:
        status.update(state="failed_stopped_no_retry", error_type=type(exc).__name__, error=str(exc)); raise
    finally:
        save()


if __name__ == "__main__":
    main()
