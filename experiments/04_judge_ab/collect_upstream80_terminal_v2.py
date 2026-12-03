#!/usr/bin/env python3
"""V2: batched FullWiki sharded retrieval adapter for the V1 collector.
No Judge, Reasoner, Gold, or Oracle evidence.
"""
from __future__ import annotations

import bisect
import copy
import hashlib
import importlib.util
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path("/data/wyt/medical_conflict_rag")
BASE = ROOT / "experiments/04_judge_ab"
LEGACY = BASE / "collect_upstream80_terminal_v1.py"


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_legacy():
    spec = importlib.util.spec_from_file_location(
        "collect_upstream_legacy_v1", LEGACY
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Missing V1 script: {LEGACY}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FullWikiShardedIndex:
    """Read-only FullWiki search with exact source identity."""

    def __init__(
        self, corpus_file, index_dir, encoder_spec,
        question_rows, candidate_cls, source_cls, hit_cls
    ):
        self.spec = encoder_spec
        self.corpus_file = Path(corpus_file)
        self.index_dir = Path(index_dir)
        self.manifest = json.loads(
            (self.index_dir / "manifest.json").read_text()
        )

        assert self.manifest["schema"] == "sharded_dense_index_v1"
        assert self.manifest["encoding"] == asdict(encoder_spec), (
            "FullWiki encoder identity mismatch"
        )

        self.shards = self.manifest["shards"]
        self.stops = [s["stop"] for s in self.shards]
        self.question_rows = [
            r for r in question_rows
            if r["benchmark"] in ("HotpotQA", "2WikiMultiHopQA")
        ]
        assert len(self.question_rows) == 40

        self.candidate_cls = candidate_cls
        self.source_cls = source_cls
        self.hit_cls = hit_cls
        self._cache = None

    @staticmethod
    def local_top(scores, count=80):
        """Score descending; original corpus ordinal breaks ties."""
        n = len(scores)
        k = min(count, n)

        if k == n:
            indices = np.arange(n)
        else:
            head = np.argpartition(-scores, k - 1)[:k]
            cutoff = scores[head].min()
            better = np.flatnonzero(scores > cutoff)
            equal = np.flatnonzero(scores == cutoff)[
                :k - len(better)
            ]
            indices = np.concatenate((better, equal))

        order = np.lexsort((indices, -scores[indices]))
        return indices[order]

    def _prepare(self, encoder):
        import torch

        assert encoder.spec == self.spec

        corpus_meta = self.manifest["corpus"]
        assert self.corpus_file.stat().st_size == corpus_meta["bytes"]

        if digest_file(self.corpus_file) != corpus_meta["sha256"]:
            raise RuntimeError("FullWiki corpus SHA256 mismatch")

        print("[FULLWIKI] Corpus SHA256 verified", flush=True)

        texts = list(dict.fromkeys(
            r["question"] for r in self.question_rows
        ))
        query_vectors = encoder.encode(texts)

        assert query_vectors.shape == (
            len(texts), self.spec.dimension
        )

        torch.backends.cuda.matmul.allow_tf32 = False

        q_cuda = torch.from_numpy(
            np.ascontiguousarray(query_vectors.T)
        ).to("cuda:0")

        best = [[] for _ in texts]

        print(
            f"[FULLWIKI] Batched search: {len(texts)} queries, "
            f"{len(self.shards)} shards",
            flush=True,
        )

        for shard_number, entry in enumerate(self.shards):
            shard_dir = (
                self.index_dir / "shards" /
                f"{entry['ordinal']:05d}"
            )
            vector_file = shard_dir / "vectors.npy"

            if digest_file(vector_file) != (
                entry["files"]["vectors.npy"]["sha256"]
            ):
                raise RuntimeError(
                    f"Corrupt shard vectors: {vector_file}"
                )

            matrix = np.load(
                vector_file, mmap_mode="r", allow_pickle=False
            )

            assert matrix.dtype == np.float32
            assert matrix.shape == (
                entry["rows"], self.spec.dimension
            )

            vals = torch.from_numpy(
                np.array(matrix, copy=True)
            ).to("cuda:0")

            scores = (vals @ q_cuda).cpu().numpy()
            del vals, matrix

            for qi in range(len(texts)):
                local = self.local_top(scores[:, qi], 80)

                entries = best[qi] + [
                    (
                        float(scores[i, qi]),
                        entry["start"] + int(i),
                    )
                    for i in local
                ]
                entries.sort(key=lambda x: (-x[0], x[1]))
                best[qi] = entries[:80]

            del scores

            if (
                (shard_number + 1) % 50 == 0
                or shard_number + 1 == len(self.shards)
            ):
                print(
                    f"[FULLWIKI] "
                    f"{shard_number + 1}/{len(self.shards)} shards",
                    flush=True,
                )

        del q_cuda
        assert all(len(rows) == 80 for rows in best)

        # Resolve only selected metadata rows.
        by_shard = defaultdict(set)

        for ranked in best:
            for score, ordinal in ranked:
                shard_i = bisect.bisect_right(
                    self.stops, ordinal
                )
                assert shard_i < len(self.shards)
                shard = self.shards[shard_i]
                by_shard[shard_i].add(
                    ordinal - shard["start"]
                )

        metadata = {}

        for shard_i, selected_rows in sorted(
            by_shard.items()
        ):
            shard = self.shards[shard_i]
            path = (
                self.index_dir / "shards" /
                f"{shard['ordinal']:05d}" / "rows.jsonl"
            )

            if digest_file(path) != (
                shard["files"]["rows.jsonl"]["sha256"]
            ):
                raise RuntimeError(
                    f"Corrupt shard metadata: {path}"
                )

            found = set()

            with path.open(encoding="utf-8") as f:
                for loc, line in enumerate(f):
                    if loc not in selected_rows:
                        continue

                    row = json.loads(line)
                    ordinal = shard["start"] + loc
                    assert row["ordinal"] == ordinal
                    metadata[ordinal] = row
                    found.add(loc)

            assert found == selected_rows, (
                f"Missing metadata in shard {shard_i}"
            )

        # Fetch exact source bytes, not Gold or Oracle context.
        candidates = {}

        with self.corpus_file.open("rb") as f:
            for ordinal, meta in metadata.items():
                f.seek(meta["source_offset"])
                raw = f.read(meta["source_length"])

                assert len(raw) == meta["source_length"]

                doc = json.loads(raw)
                assert str(doc["_id"]) == str(meta["chunk_id"])

                content = doc["title"] + "\n" + doc["text"]
                actual_sha = hashlib.sha256(
                    content.encode("utf-8")
                ).hexdigest()

                assert actual_sha == meta["content_sha256"], (
                    f"Source content mismatch: {ordinal}"
                )

                assert meta["body_start"] in (
                    len(doc["title"]) + 1,
                    len(doc["title"].encode("utf-8")) + 1,
                )
                assert meta["body_length"] in (
                    len(doc["text"]),
                    len(doc["text"].encode("utf-8")),
                )

                candidates[ordinal] = self.candidate_cls(
                    candidate_id=(
                        "fullwiki:" + str(meta["chunk_id"])
                    ),
                    text=content,
                    source=self.source_cls(
                        document_id="wiki:" + str(doc["title"]),
                        version=self.manifest["plan_sha256"][:16],
                        dataset="hotpotqa_fullwiki",
                        section_path=(str(doc["title"]),),
                    ),
                    structure_refs={
                        "global_ordinal": ordinal,
                        "original_chunk_id": str(
                            meta["chunk_id"]
                        ),
                        "source_line": meta["source_line"],
                    },
                )

        self._cache = {}
        best_by_text = dict(zip(texts, best))

        for row in self.question_rows:
            ranked = best_by_text[row["question"]]
            pages = []

            for page_index in range(4):
                page = []

                for local_rank, (
                    score, ordinal
                ) in enumerate(
                    ranked[
                        page_index * 20:
                        (page_index + 1) * 20
                    ],
                    1,
                ):
                    hit = self.hit_cls(
                        copy.deepcopy(candidates[ordinal]),
                        local_rank,
                        score,
                    )
                    page.append((
                        hit,
                        page_index * 20 + local_rank,
                    ))

                pages.append(page)

            self._cache[row["question"]] = pages

        print(
            "[FULLWIKI] All 40 Top-80 trajectories ready",
            flush=True,
        )

    def retrieval_pages(self, encoder, question):
        if self._cache is None:
            self._prepare(encoder)

        if question not in self._cache:
            raise KeyError("Unknown Hotpot/2Wiki question")

        return copy.deepcopy(self._cache[question])


def patch_legacy(L):
    old_find_corpus = L.find_corpus
    old_load_index = L.load_index
    old_retrieval_pages = L.retrieval_pages

    def preflight(args):
        rows = L.load_questions()
        cfg, assets, models = L.load_config()
        paths = {}

        for benchmark in L.BENCHMARKS:
            if benchmark == "2WikiMultiHopQA":
                L.require(
                    args.allow_wiki_share,
                    "Explicit --allow-wiki-share required",
                )

            index = L.INDEXES[
                "HotpotQA"
                if benchmark == "2WikiMultiHopQA"
                else benchmark
            ]
            L.require(
                (index / "manifest.json").is_file(),
                f"Missing index: {index}",
            )
            manifest = json.loads(
                (index / "manifest.json").read_text()
            )

            if benchmark in (
                "HotpotQA", "2WikiMultiHopQA"
            ):
                L.require(
                    manifest["schema"] ==
                    "sharded_dense_index_v1",
                    "FullWiki schema mismatch",
                )

                corpus = Path(
                    manifest["corpus"]["path"]
                )

                L.require(
                    corpus.is_file()
                    and corpus.stat().st_size ==
                    manifest["corpus"]["bytes"],
                    "FullWiki corpus missing or size mismatch",
                )

                L.require(
                    manifest["encoding"]["revision"] ==
                    assets["bge_m3"]["revision"],
                    "FullWiki BGE revision mismatch",
                )
                L.require(
                    manifest["encoding"]["max_length"] ==
                    cfg["retrieval"]["max_length"]
                    and manifest["encoding"]["compute_dtype"] ==
                    "bfloat16",
                    "FullWiki BGE config mismatch",
                )

                current = 0

                for shard in manifest["shards"]:
                    L.require(
                        shard["start"] == current
                        and shard["rows"] ==
                        shard["stop"] - shard["start"],
                        "FullWiki shard sequence mismatch",
                    )
                    current = shard["stop"]

                    folder = (
                        index / "shards" /
                        f"{shard['ordinal']:05d}"
                    )
                    L.require(
                        (folder / "vectors.npy").is_file()
                        and (folder / "rows.jsonl").is_file(),
                        f"Missing shard files: {folder}",
                    )

                L.require(
                    current == manifest["rows"]
                    and current >= 80,
                    "FullWiki row count mismatch",
                )

            else:
                corpus = old_find_corpus(
                    benchmark, args, index
                )

                L.require(
                    corpus.is_file(),
                    f"Missing corpus: {corpus}",
                )
                L.require(
                    manifest["schema"] == "dense_index_v1"
                    and manifest["mode"] == "model_embeddings",
                    f"{benchmark}: invalid dense index",
                )
                L.require(
                    manifest["encoding"]["revision"] ==
                    assets["bge_m3"]["revision"],
                    f"{benchmark}: BGE revision mismatch",
                )
                L.require(
                    manifest["encoding"]["max_length"] ==
                    cfg["retrieval"]["max_length"]
                    and manifest["encoding"]["compute_dtype"] ==
                    "bfloat16",
                    f"{benchmark}: BGE config mismatch",
                )

            paths[benchmark] = (corpus, index)

            print(
                f"[INPUT] {benchmark} "
                f"schema={manifest['schema']} "
                f"rows={manifest['rows']}",
                flush=True,
            )

        for name, model in models.items():
            L.require(
                (model / "config.json").is_file(),
                f"Missing model: {name}",
            )

        print(
            "Preflight: PASS (CPU metadata checks)",
            flush=True,
        )
        return rows, cfg, assets, models, paths

    def load_index(corpus_path, index_path, spec):
        manifest = json.loads(
            (index_path / "manifest.json").read_text()
        )

        if manifest["schema"] == "sharded_dense_index_v1":
            from medical_conflict_rag.contracts import (
                Candidate, SourceRef, RetrievalHit
            )

            return FullWikiShardedIndex(
                corpus_path,
                index_path,
                spec,
                L.load_questions(),
                Candidate,
                SourceRef,
                RetrievalHit,
            )

        return old_load_index(
            corpus_path, index_path, spec
        )

    def retrieval_pages(index, encoder, question):
        if isinstance(index, FullWikiShardedIndex):
            return index.retrieval_pages(
                encoder, question
            )

        return old_retrieval_pages(
            index, encoder, question
        )

    L.preflight = preflight
    L.load_index = load_index
    L.retrieval_pages = retrieval_pages


def main():
    L = load_legacy()
    patch_legacy(L)
    L.main()


if __name__ == "__main__":
    main()
