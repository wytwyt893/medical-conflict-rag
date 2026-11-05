"""C.1 frozen engineering inputs. Standard library only; labels have a separate reader."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from .contracts import Candidate, IdentityError, SourceRef


def fingerprint(path: Path) -> dict:
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise IdentityError("Input changed while reading: " + str(path))
    return {"bytes": after.st_size, "sha256": digest.hexdigest()}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise IdentityError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line, object_pairs_hook=_unique_object) for line in stream]
    if not all(type(row) is dict for row in rows):
        raise IdentityError("JSONL records must be objects")
    return rows


def _unique(rows, key):
    result = {}
    for row in rows:
        value = row[key]
        if type(value) is not str or not value or value in result:
            raise IdentityError("Missing or duplicate " + key)
        result[value] = row
    return result


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


@dataclass(frozen=True)
class Question:
    question_id: str
    question: str
    language: str

    def __post_init__(self):
        if any(type(value) is not str or not value.strip()
               for value in (self.question_id, self.question, self.language)):
            raise IdentityError("Question identity, original text and language are required")


@dataclass(frozen=True)
class CorpusItem:
    candidate: Candidate
    embedding_text: str


def load_inputs(inputs_dir: Path) -> tuple[dict[str, CorpusItem], tuple[Question, ...]]:
    """Open only the two input files. Never open evaluation labels or group annotations."""
    corpus = {}
    for row in read_rows(inputs_dir / "corpus.jsonl"):
        if set(row) != {"candidate_id", "text", "source", "structure_refs", "embedding_text"}:
            raise IdentityError("Unexpected corpus input fields")
        source = dict(row["source"])
        if set(source) != {"document_id", "version", "date", "dataset", "section_path"}:
            raise IdentityError("Unexpected source input fields")
        source["section_path"] = tuple(source["section_path"])
        candidate = Candidate(row["candidate_id"], row["text"], SourceRef(**source),
                              row["structure_refs"])
        if candidate.candidate_id in corpus:
            raise IdentityError("Duplicate candidate ID")
        if row["embedding_text"] != candidate.text:
            raise IdentityError("This cpgQA version requires unchanged embedding text")
        corpus[candidate.candidate_id] = CorpusItem(candidate, row["embedding_text"])
    query_rows = read_rows(inputs_dir / "questions.jsonl")
    _unique(query_rows, "question_id")
    if any(set(row) != {"question_id", "question", "language"} for row in query_rows):
        raise IdentityError("Unexpected question input fields; labels must remain separate")
    questions = tuple(Question(**row) for row in query_rows)
    if not corpus or not questions:
        raise IdentityError("Engineering input set must not be empty")
    return corpus, questions


def verify_prepared(root: Path) -> dict:
    """Verify a published version before use, without interpreting labels as model inputs."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"),
                          object_pairs_hook=_unique_object)
    if (manifest["schema"] != "cpgqa_engineering_v1"
            or manifest["status"] != "cpu_data_checks_passed"):
        raise IdentityError("Unrecognized or incomplete prepared data version")
    required = {"inputs/corpus.jsonl", "inputs/questions.jsonl", "evaluation/labels.jsonl",
                "evaluation/duplicate_question_groups.jsonl", "audit.json"}
    if set(manifest["outputs"]) != required:
        raise IdentityError("Prepared file inventory changed")
    for relative, expected in manifest["outputs"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or fingerprint(path) != expected:
            raise IdentityError("Prepared file identity changed: " + relative)
    return manifest


def audit_evaluation(evaluation_dir: Path, corpus: dict[str, CorpusItem],
                     questions: tuple[Question, ...]) -> dict:
    """Preparation/evaluation only. This function is not a retrieval or model input port."""
    labels = _unique(read_rows(evaluation_dir / "labels.jsonl"), "qid")
    if set(labels) != {q.question_id for q in questions}:
        raise IdentityError("Question and label IDs differ")
    resolutions = Counter()
    span_counts = Counter()
    for label in labels.values():
        if label["source_chunk"] not in corpus:
            raise IdentityError("Unknown primary source chunk")
        if not set(label["acceptable_source_chunks"]) <= corpus.keys():
            raise IdentityError("Unknown acceptable source chunk")
        for field in ("evidence", "acceptable_evidence"):
            for evidence in label[field]:
                item = corpus[evidence["chunk_id"]].candidate
                start, end = evidence["char_start"], evidence["char_end"]
                if (type(start) is not int or type(end) is not int
                        or not 0 <= start < end <= len(item.text)
                        or evidence["document_id"] != item.source.document_id
                        or evidence["offset_scope"] != "context"
                        or item.text[start:end] != evidence["evidence_text"]
                        or evidence["canonical_answer_text"] != evidence["evidence_text"]):
                    raise IdentityError("Evaluation evidence is not its exact source span")
                span_counts[field] += 1
                if field == "evidence":
                    resolutions[evidence["resolution_status"]] += 1
    groups = read_rows(evaluation_dir / "duplicate_question_groups.jsonl")
    _unique(groups, "group_id")
    for group in groups:
        if any(item["qid"] not in labels for item in group["instances"]):
            raise IdentityError("Duplicate-question group refers to an unknown question")
    return {"labels": len(labels), "spans_checked": dict(span_counts),
            "historical_resolution_statuses_preserved": dict(resolutions),
            "duplicate_question_groups": len(groups)}


def prepare_cpgqa(source: Path, output: Path) -> dict:
    """Freeze the whole existing pool, with no new train/test split or model-generated answer."""
    if output.exists():
        raise FileExistsError("Refusing to overwrite prepared version: " + str(output))
    names = ("corpus.jsonl", "queries.jsonl", "eval_labels.jsonl",
             "duplicate_question_groups.jsonl", "manifest.json")
    source_fingerprints = {name: fingerprint(source / name) for name in names}
    raw_corpus = read_rows(source / "corpus.jsonl")
    _unique(raw_corpus, "chunk_id")
    raw_questions = read_rows(source / "queries.jsonl")
    _unique(raw_questions, "qid")
    prepared_corpus = []
    for row in raw_corpus:
        text = row["content"]
        if (hashlib.sha256(text.encode()).hexdigest() != row["content_sha256"]
                or text != row["embedding_text"]):
            raise IdentityError("Original cpgQA content identity changed")
        candidate = Candidate(row["chunk_id"], text,
                              SourceRef(row["document_id"], row.get("version"), row.get("date"),
                                        row["source_dataset"], tuple(row["section_path"])),
                              {"source_char_ranges": row["char_ranges"]})
        prepared_corpus.append({**asdict(candidate), "embedding_text": row["embedding_text"]})
    prepared_questions = [{"question_id": row["qid"], "question": row["query"],
                           "language": row["language"]} for row in raw_questions]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cpgqa-prepare-", dir=output.parent) as temp:
        work = Path(temp) / "version"
        inputs, evaluation = work / "inputs", work / "evaluation"
        inputs.mkdir(parents=True)
        evaluation.mkdir()
        _write_rows(inputs / "corpus.jsonl", prepared_corpus)
        _write_rows(inputs / "questions.jsonl", prepared_questions)
        for original, target in [("eval_labels.jsonl", "labels.jsonl"),
                                 ("duplicate_question_groups.jsonl", "duplicate_question_groups.jsonl")]:
            shutil.copyfile(source / original, evaluation / target)
            if fingerprint(evaluation / target) != source_fingerprints[original]:
                raise IdentityError("Evaluation snapshot is not byte-identical")
        corpus, questions = load_inputs(inputs)
        audit = {"corpus": len(corpus), "questions": len(questions),
                 "source_documents": len({x.candidate.source.document_id for x in corpus.values()}),
                 **audit_evaluation(evaluation, corpus, questions),
                 "all_original_questions_retained": True, "text_and_embedding_text_unchanged": True,
                 "labels_copied_byte_identically": True, "inference_input_fields_allowlisted": True,
                 "new_train_test_split_created": False, "new_correct_answers_created": False,
                 "source_order_preserved": True, "model_weights_loaded": False, "gpu_used": False}
        if source_fingerprints != {name: fingerprint(source / name) for name in names}:
            raise IdentityError("Source files changed during preparation")
        _write_json(work / "audit.json", audit)
        outputs = {str(path.relative_to(work)): fingerprint(path)
                   for path in sorted(work.rglob("*.json*"))}
        manifest = {"schema": "cpgqa_engineering_v1", "status": "cpu_data_checks_passed",
                    "use": "historical_engineering_regression_not_unseen_benchmark",
                    "source_files": source_fingerprints, "outputs": outputs, "counts": audit,
                    "selection_policy": "all_questions_and_all_corpus_in_original_order",
                    "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "limitations": ["One guideline document; not a multi-source conflict benchmark",
                                    "Historical SetR data exposure; no new generalization claim",
                                    "No embedding, retrieval predictions, model outputs or GPU validation"]}
        _write_json(work / "manifest.json", manifest)
        if output.exists():
            raise FileExistsError("Prepared version appeared during preparation")
        os.rename(work, output)
    return manifest
