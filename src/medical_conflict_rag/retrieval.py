"""Dense retrieval with stable provenance; importing this module never loads a model.

BGE recipe: the pinned local model's CLS pooling/normalization configs and README.
Only BgeM3Encoder.from_local imports torch/Transformers and loads weights. CPU
checks supply a clearly labelled fake encoder through the same array interface.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import tempfile
from typing import Protocol, Sequence

import numpy as np

from .contracts import IdentityError, RetrievalHit
from .data import CorpusItem, fingerprint


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class EncoderSpec:
    asset_id: str
    revision: str
    asset_content_sha256: str
    dimension: int
    max_length: int
    compute_dtype: str
    simulation: bool
    pooling: str = "cls"
    normalization: str = "l2"
    query_prefix: str = ""
    document_prefix: str = ""
    padding_side: str = "right"

    def __post_init__(self):
        if (any(type(value) is not str or not value for value in
                (self.asset_id, self.revision, self.asset_content_sha256))
                or not re.fullmatch(r"[0-9a-f]{64}", self.asset_content_sha256)
                or type(self.dimension) is not int or self.dimension < 1
                or type(self.max_length) is not int or not 1 <= self.max_length <= 8192
                or self.compute_dtype not in {"float32", "float16", "bfloat16"}
                or type(self.simulation) is not bool
                or (self.pooling, self.normalization, self.query_prefix,
                    self.document_prefix, self.padding_side) != ("cls", "l2", "", "", "right")):
            raise IdentityError("Unsupported dense encoding identity or BGE recipe")


class DenseEncoder(Protocol):
    spec: EncoderSpec

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def _vectors(value, count: int, dimension: int) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (count, dimension) or not np.issubdtype(array.dtype, np.floating):
        raise IdentityError("Embedding shape/dtype differs from the recorded encoder")
    array = np.array(array, dtype=np.float32, copy=True)
    if (not np.isfinite(array).all()
            or not np.allclose(np.linalg.norm(array, axis=1), 1.0, atol=1e-4, rtol=0)):
        raise IdentityError("Dense vectors must be finite, nonzero and L2-normalized")
    array.flags.writeable = False
    return array


def _items_identity(items: Sequence[CorpusItem]) -> str:
    if not items:
        raise IdentityError("Cannot index an empty corpus")
    ids = [item.candidate.candidate_id for item in items]
    if len(set(ids)) != len(ids):
        raise IdentityError("Duplicate corpus ID; source versions must have distinct identities")
    if any(type(item.embedding_text) is not str or not item.embedding_text.strip() for item in items):
        raise IdentityError("Empty embedding text")
    # Includes source/version/structure/text and order, not just the candidate IDs.
    return _digest([asdict(item) for item in items])


class DenseIndex:
    def __init__(self, items: Sequence[CorpusItem], vectors: np.ndarray, spec: EncoderSpec):
        self._items = tuple(copy.deepcopy(items))
        self.corpus_sha256 = _items_identity(self._items)
        self.spec = spec
        self._vectors = _vectors(vectors, len(items), spec.dimension)

    @classmethod
    def build(cls, items: Sequence[CorpusItem], encoder: DenseEncoder) -> DenseIndex:
        # Freeze the row mapping before invoking any backend; labels are never accepted here.
        frozen = tuple(copy.deepcopy(items))
        _items_identity(frozen)
        spec = encoder.spec
        vectors = encoder.encode([item.embedding_text for item in frozen])
        if encoder.spec != spec:
            raise IdentityError("Encoder identity changed during document encoding")
        return cls(frozen, vectors, spec)

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return tuple(item.candidate.candidate_id for item in self._items)

    def search(self, query: str, encoder: DenseEncoder, *, top_k: int = 20) -> tuple[RetrievalHit, ...]:
        if type(query) is not str or not query.strip():
            raise ValueError("Retrieval query must be nonempty text")
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError("The current SetR interface supports at most 20 candidates")
        if encoder.spec != self.spec:
            raise IdentityError("Query encoder differs from the document index identity")
        vector = _vectors(encoder.encode([query]), 1, self.spec.dimension)[0]
        if encoder.spec != self.spec:
            raise IdentityError("Encoder identity changed during query encoding")
        scores = self._vectors @ vector
        # Equal scores keep original corpus order. Never use evaluation labels to break ties.
        order = np.argsort(-scores, kind="stable")[:top_k]
        return tuple(RetrievalHit(copy.deepcopy(self._items[int(row)].candidate), rank,
                                  float(scores[row])) for rank, row in enumerate(order, 1))

    def save(self, output: Path) -> dict:
        if output.exists():
            raise FileExistsError("Refusing to overwrite an index version: " + str(output))
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".dense-index-", dir=output.parent) as temporary:
            work = Path(temporary) / "index"
            work.mkdir()
            path = work / "vectors.npy"
            np.save(path, self._vectors, allow_pickle=False)
            manifest = {"schema": "dense_index_v1", "encoding": asdict(self.spec),
                        "mode": "fake_vectors_cpu_check" if self.spec.simulation else "model_embeddings",
                        "corpus_sha256": self.corpus_sha256,
                        "candidate_ids": list(self.candidate_ids),
                        "vector_file": fingerprint(path), "rows": len(self._items),
                        "dimension": self.spec.dimension, "storage_dtype": "float32",
                        "score": "dot_product_of_l2_normalized_vectors",
                        "tie_break": "original_corpus_order"}
            (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            if output.exists():
                raise FileExistsError("Index version appeared during save")
            work.rename(output)
        return manifest

    @classmethod
    def load(cls, root: Path, items: Sequence[CorpusItem], expected_spec: EncoderSpec) -> DenseIndex:
        manifest = json.loads((root / "manifest.json").read_text())
        if (manifest["schema"] != "dense_index_v1"
                or manifest["encoding"] != asdict(expected_spec)
                or manifest["mode"] != ("fake_vectors_cpu_check" if expected_spec.simulation else "model_embeddings")
                or manifest["corpus_sha256"] != _items_identity(items)
                or manifest["candidate_ids"] != [item.candidate.candidate_id for item in items]
                or manifest["rows"] != len(items) or manifest["dimension"] != expected_spec.dimension
                or manifest["storage_dtype"] != "float32"
                or manifest["score"] != "dot_product_of_l2_normalized_vectors"
                or manifest["tie_break"] != "original_corpus_order"):
            raise IdentityError("Index identity, corpus or row mapping changed")
        if fingerprint(root / "vectors.npy") != manifest["vector_file"]:
            raise IdentityError("Index vector file changed")
        matrix = np.load(root / "vectors.npy", allow_pickle=False)
        if matrix.dtype != np.float32:
            raise IdentityError("Unexpected saved vector dtype")
        return cls(items, matrix, expected_spec)


class DenseRetriever:
    """The retrieve(query, turn) port expected by the existing loop."""
    def __init__(self, index: DenseIndex, encoder: DenseEncoder, *, top_k: int = 20):
        if index.spec != encoder.spec:
            raise IdentityError("Retriever encoder does not match the index")
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError("Candidate budget must be within 1..20")
        self.index, self.encoder, self.top_k = index, encoder, top_k

    def retrieve(self, query: str, turn: int) -> tuple[RetrievalHit, ...]:
        if type(turn) is not int or turn < 1:
            raise ValueError("Turn must be positive")
        return self.index.search(query, self.encoder, top_k=self.top_k)


class BgeM3Encoder:
    """Explicit live loading only; no fallback download, silent truncation or OOM retry."""
    @classmethod
    def from_local(cls, directory: Path, *, expected_revision: str, device: str,
                   compute_dtype: str, batch_size: int, max_length: int = 8192) -> BgeM3Encoder:
        directory = directory.resolve()
        if (type(batch_size) is not int or batch_size < 1
                or compute_dtype not in {"float32", "float16", "bfloat16"}
                or type(max_length) is not int or not 1 <= max_length <= 8192
                or not re.fullmatch(r"cuda:\d+", device)):
            raise ValueError("Explicit CUDA device/dtype/batch and valid length are required; CPU checks use fake encoders")
        receipt = json.loads((directory / "DOWNLOAD.json").read_text())
        if (receipt["asset_id"] != "bge_m3" or receipt["canonical_source"] != "BAAI/bge-m3"
                or receipt["canonical_revision"] != expected_revision
                or receipt["canonical_identity"] != "hf_lfs_sha256_and_git_blob"):
            raise IdentityError("BGE asset receipt differs from the pinned identity")
        files = {}
        for entry in receipt["files"]:
            path = (directory / entry["path"]).resolve()
            if not path.is_relative_to(directory):
                raise IdentityError("BGE receipt file escapes the asset directory")
            actual = fingerprint(path)
            if actual != {key: entry[key] for key in ("bytes", "sha256")}:
                raise IdentityError("BGE local content differs from its verified receipt")
            if entry["path"] in files:
                raise IdentityError("Duplicate BGE receipt path")
            files[entry["path"]] = actual
        required = {"config.json", "tokenizer.json", "tokenizer_config.json", "modules.json",
                    "1_Pooling/config.json", "pytorch_model.bin"}
        if not required <= files.keys():
            raise IdentityError("BGE receipt is incomplete")
        config = json.loads((directory / "config.json").read_text())
        pooling = json.loads((directory / "1_Pooling/config.json").read_text())
        if (config["model_type"] != "xlm-roberta" or config["hidden_size"] != 1024
                or pooling["pooling_mode_cls_token"] is not True
                or any(value for key, value in pooling.items()
                       if key.startswith("pooling_mode_") and key != "pooling_mode_cls_token")):
            raise IdentityError("BGE architecture/pooling recipe changed")
        spec = EncoderSpec("bge_m3", expected_revision, _digest(files), 1024, max_length,
                           compute_dtype, False)
        # These imports and model calls are deliberately absent from all CPU check paths.
        import torch
        from transformers import AutoModel, AutoTokenizer
        if not torch.cuda.is_available() or int(device.split(":")[1]) >= torch.cuda.device_count():
            raise RuntimeError("Requested CUDA device is unavailable; stop without fallback")
        cache = Path(__file__).resolve().parents[2] / "artifacts/cache/huggingface"
        tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True,
                                                  trust_remote_code=False, cache_dir=str(cache))
        tokenizer.padding_side = "right"
        model = AutoModel.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False,
                                         cache_dir=str(cache), dtype=getattr(torch, compute_dtype))
        model.to(device).eval()
        instance = cls()
        instance.spec, instance.batch_size = spec, batch_size
        instance._torch, instance._tokenizer, instance._model, instance._device = torch, tokenizer, model, device
        return instance

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if (isinstance(texts, (str, bytes)) or not texts
                or any(type(text) is not str or not text.strip() for text in texts)):
            raise ValueError("BGE accepts a nonempty list of original texts")
        batches = []
        for start in range(0, len(texts), self.batch_size):
            encoded = self._tokenizer(list(texts[start:start + self.batch_size]),
                                      truncation=False, padding=False, add_special_tokens=True)
            if any(len(ids) > self.spec.max_length for ids in encoded["input_ids"]):
                raise ValueError("BGE input exceeds configured length; no silent truncation")
            batch = self._tokenizer.pad(encoded, padding=True, return_tensors="pt")
            batch = {key: value.to(self._device) for key, value in batch.items()}
            with self._torch.inference_mode():
                cls_vector = self._model(**batch).last_hidden_state[:, 0].float()
                vectors = self._torch.nn.functional.normalize(cls_vector, p=2, dim=1)
                batches.append(vectors.cpu().numpy())
        return _vectors(np.concatenate(batches), len(texts), self.spec.dimension)
