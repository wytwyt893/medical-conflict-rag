#!/usr/bin/env python3
"""Extract unreviewed PDF pages and native bookmarks with versioned provenance.

No clinical rewriting, chunk selection, semantic conflicts, inference indexing,
label editing, OCR, embedding, model loading, or GPU work occurs here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import tomllib

import pypdf
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[3]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def native_outline(reader):
    rows = []
    def visit(items, parent=()):
        previous = parent
        for item in items:
            if isinstance(item, list):
                visit(item, previous)
                continue
            title = str(item.title)
            path = (*parent, title)
            page = reader.get_destination_page_number(item)
            if page is not None and not 0 <= page < len(reader.pages):
                raise ValueError("Native bookmark points outside the PDF")
            rows.append({"ordinal": len(rows), "title": title, "title_path": list(path),
                         "pdf_page_index": page, "origin": "native_pdf_bookmark_not_llm_tree_chunking"})
            previous = path
    visit(reader.outline)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/02_research/02_guideline_sources/corpus_candidates.toml")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run, output = (ROOT / args.run_dir).resolve(), (ROOT / args.output).resolve()
    if not run.is_relative_to(ROOT / "artifacts/runs") or not output.is_relative_to(ROOT / "artifacts/data/derived"):
        raise ValueError("Use project run and unreviewed derived-data directories")
    if output.exists() or (run / "status.json").exists():
        raise FileExistsError("Do not overwrite an inventory version")
    cfg_path = (ROOT / args.config).resolve()
    cfg = tomllib.loads(cfg_path.read_text())
    if cfg["active_inference_inputs_created"] is not False or cfg["clinical_content_reviewed"] is not False:
        raise ValueError("This entry only prepares unreviewed candidate sources")
    run.mkdir(parents=True, exist_ok=True); output.mkdir(parents=True)
    status = {"state": "running", "pid": os.getpid(), "pages_completed": 0,
        "gpu_used": False, "model_weights_loaded": False, "automatic_retry": False,
        "started_at": datetime.now(timezone.utc).isoformat()}
    (run / "pid").write_text(str(os.getpid()) + "\n")
    write(run / "status.json", status)
    started, results = time.monotonic(), []
    try:
        with (output / "pages.jsonl").open("x") as pages, (output / "outlines.jsonl").open("x") as outlines:
            for document in cfg["documents"]:
                pdf = (ROOT / document["path"]).resolve()
                if not pdf.is_relative_to(ROOT / "artifacts/data/raw") or sha(pdf) != document["sha256"]:
                    raise ValueError("Raw source PDF changed or path is outside raw data")
                reader = PdfReader(pdf, strict=True)
                if reader.is_encrypted or len(reader.pages) != document["expected_pages"]:
                    raise ValueError("Unexpected encrypted PDF or page identity")
                outline = native_outline(reader)
                source = {"document_id": document["document_id"], "version": document["version"],
                          "snapshot_date": document["snapshot_date"], "url": document["url"],
                          "pdf_sha256": document["sha256"], "statement_date": None}
                for bookmark in outline:
                    outlines.write(json.dumps({"source": source, **bookmark}, ensure_ascii=False) + "\n")
                labels, flags, chars = reader.page_labels, [], {"plain": 0, "layout": 0}
                for number, page in enumerate(reader.pages):
                    plain = page.extract_text(extraction_mode="plain")
                    layout = page.extract_text(extraction_mode="layout", layout_mode_strip_rotated=False)
                    if type(plain) is not str or type(layout) is not str:
                        raise ValueError("Extractor returned a non-string page")
                    issue = []
                    if len(plain.strip()) < 30:
                        issue.append("low_text_requires_visual_review")
                    if "\ufffd" in plain or "\ufffd" in layout:
                        issue.append("replacement_character_requires_review")
                    if "\x00" in plain or "\x00" in layout:
                        issue.append("nul_character_requires_review")
                    stable_id = f"hhs-arv:{document['version']}:pdf-page:{number:04d}"
                    row = {"page_id": stable_id, "source": source, "pdf_page_index": number,
                        "pdf_page_label": labels[number], "plain_text": plain, "layout_text": layout,
                        "plain_sha256": hashlib.sha256(plain.encode()).hexdigest(),
                        "layout_sha256": hashlib.sha256(layout.encode()).hexdigest(),
                        "offset_scope": "chosen_extracted_page_text_not_pdf_binary_or_document_offset",
                        "clinical_text_verified": False, "review_flags": issue,
                        "native_bookmarks_on_page": [r["title_path"] for r in outline if r["pdf_page_index"] == number]}
                    pages.write(json.dumps(row, ensure_ascii=False) + "\n")
                    chars["plain"] += len(plain); chars["layout"] += len(layout)
                    if issue:
                        flags.append({"page_id": stable_id, "flags": issue})
                    status["pages_completed"] += 1
                    if status["pages_completed"] % 50 == 0:
                        pages.flush(); write(run / "status.json", status)
                        print("[pages]", status["pages_completed"], flush=True)
                if sha(pdf) != document["sha256"]:
                    raise ValueError("Source PDF changed during extraction")
                results.append({"document_id": document["document_id"], "version": document["version"],
                    "pages": len(reader.pages), "native_bookmarks": len(outline), "characters": chars,
                    "pages_requiring_review": flags})
        manifest = {"schema": "unreviewed_guideline_pdf_inventory_v1", "documents": cfg["documents"],
            "tool": {"python": platform.python_version(), "pypdf": pypdf.__version__},
            "entry_sha256": sha(Path(__file__)), "config_sha256": sha(cfg_path),
            "output_files": {name: {"sha256": sha(output / name), "bytes": (output / name).stat().st_size}
                             for name in ("pages.jsonl", "outlines.jsonl")},
            "active_inference_inputs_created": False, "clinical_review_complete": False,
            "conflicts_identified": False, "embedding_computed": False,
            "source_versions_deduplicated": False, "labels_used": False}
        write(output / "manifest.json", manifest)
        result = {"status": "cpu_inventory_completed_clinical_text_review_pending", "documents": results,
            "pages_total": status["pages_completed"], "output": str(output.relative_to(ROOT)),
            "official_tree_rag_reproduced": False, "graph_constructed": False,
            "gpu_used": False, "model_weights_loaded": False, "elapsed_seconds": time.monotonic() - started}
        write(run / "result.json", result)
        status["state"] = "completed"
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    except Exception as exc:
        status.update(state="failed_stopped_no_retry", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        status["finished_at"] = datetime.now(timezone.utc).isoformat()
        write(run / "status.json", status)


if __name__ == "__main__":
    main()
