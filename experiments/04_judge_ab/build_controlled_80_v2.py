#!/usr/bin/env python3
import ast
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
PILOT = ROOT / "experiments/04_judge_ab/pilot_candidates_20261201_01"
OUT = PILOT / "controlled_oracle_context_80_v2"
MAX_CHUNKS_PER_DOC = 3

def read_jsonl(p):
    with p.open(encoding="utf-8") as f:
        for s in f:
            if s.strip():
                yield json.loads(s)

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def parse_obj(x):
    if not isinstance(x, str):
        return x
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(x)
        except (ValueError, SyntaxError, TypeError):
            pass
    return x

def record_id(r):
    return str(
        r.get("question_id")
        or r.get("_id")
        or r.get("id")
        or ""
    )

def load_selected(path, ids):
    found = {}
    for row in read_jsonl(path):
        qid = record_id(row)
        if qid in ids:
            if qid in found:
                raise ValueError(f"Duplicate ID {qid}")
            found[qid] = row
    return found

candidates = list(read_jsonl(PILOT / "candidate_questions.jsonl"))
assert len(candidates) == 80
assert len({
    (r["benchmark"],r["question_id"]) for r in candidates
}) == 80

specs = {
    "HealthContradict": (
        "artifacts/data/derived/healthcontradict/preparation_v1",
        "inputs/questions.jsonl",
        "evaluation/labels.jsonl",
    ),
    "TempoMed": (
        "artifacts/data/derived/tempomed/context_v2",
        "inputs/questions.jsonl",
        "evaluation/labels.jsonl",
    ),
    "HotpotQA": (
        "artifacts/data/derived/hotpotqa/s2g_v1_20261123",
        "queries/validation.jsonl",
        "offline/validation_labels.jsonl",
    ),
    "2WikiMultiHopQA": (
        "artifacts/data/derived/2wikimultihopqa/s2g_v1_20261123",
        "queries/validation.jsonl",
        "offline/validation_labels.jsonl",
    ),
}

questions, labels = {}, {}
sources = []

for name, (relative, qfile, lfile) in specs.items():
    base = ROOT / relative
    ids = {
        r["question_id"] for r in candidates
        if r["benchmark"] == name
    }
    qpath, lpath = base/qfile, base/lfile
    q = load_selected(qpath, ids)
    l = load_selected(lpath, ids)
    if set(q) != ids or set(l) != ids:
        raise ValueError(
            f"{name}: question/label join incomplete"
        )
    questions[name], labels[name] = q, l
    sources.extend([qpath, lpath])

# TempoMed 必须使用已经重排的题干
shuffled = load_selected(
    PILOT / "tempomed_options_shuffled_v1/questions.jsonl",
    set(questions["TempoMed"]),
)
assert set(shuffled) == set(questions["TempoMed"])
questions["TempoMed"] = shuffled
sources.append(
    PILOT / "tempomed_options_shuffled_v1/questions.jsonl"
)

def hc_ids(label):
    ids = parse_obj(label.get("oracle_document_ids_as_released"))
    if not isinstance(ids, list) or not ids:
        raise ValueError("Missing HealthContradict source documents")
    return [str(x) for x in dict.fromkeys(ids)]

def tempo_ids(label):
    a = str(label.get("prior_source_pmid") or "")
    b = str(label.get("current_source_pmid") or "")
    if not re.fullmatch(r"\d{7,9}", a) or not re.fullmatch(r"\d{7,9}", b):
        raise ValueError("Invalid TempoMed PMID")
    return list(dict.fromkeys([a,b]))

medical_refs = {}
for r in candidates:
    bench, qid = r["benchmark"], r["question_id"]
    if bench == "HealthContradict":
        medical_refs[(bench,qid)] = hc_ids(labels[bench][qid])
    elif bench == "TempoMed":
        medical_refs[(bench,qid)] = tempo_ids(labels[bench][qid])

def source_doc_id(row):
    source = row.get("source") or {}
    if isinstance(source, dict):
        for field in ("document_id", "pmid", "source_id", "article_id"):
            value = source.get(field)
            if value is not None and str(value).strip():
                return str(value)
    return str(row.get("candidate_id","")).split(":chunk:")[0]

# 只读取目标文档，每篇最多取语料原顺序的前三个完整 Chunk
medical_chunks = {}
for bench in ("HealthContradict","TempoMed"):
    required = {
        doc
        for (b,_), refs in medical_refs.items()
        if b == bench
        for doc in refs
    }
    path = ROOT / specs[bench][0] / "inputs/corpus.jsonl"
    sources.append(path)
    groups = defaultdict(list)
    example_source = None

    for row in read_jsonl(path):
        if example_source is None:
            example_source = {
                "candidate_id": row.get("candidate_id"),
                "source": row.get("source"),
            }

        docid = source_doc_id(row)
        if bench == "TempoMed":
            match = re.search(
                r"(?<!\d)(\d{7,9})(?!\d)",
                docid
            )
            docid = match.group(1) if match else ""

        if docid not in required:
            continue

        if len(groups[docid]) >= MAX_CHUNKS_PER_DOC:
            continue

        content = row.get("text")
        if isinstance(content, str) and content.strip():
            groups[docid].append({
                "candidate_id": row.get("candidate_id"),
                "text": content,
                "source_doc_id": docid,
            })

    missing = sorted(required - set(groups))
    print(
        bench,
        "required_documents=", len(required),
        "matched_documents=", len(groups),
        "missing=", len(missing),
        flush=True
    )

    if missing:
        print("Missing examples:", missing[:8])
        print("Corpus source schema:", example_source)
        raise SystemExit(
            "STOP: Medical source mapping must be fixed before inference"
        )

    medical_chunks[bench] = groups

def parse_context(value):
    obj = parse_obj(value)
    docs = []

    if isinstance(obj, dict):
        titles = obj.get("title")
        sentences = obj.get("sentences")
        if isinstance(titles, list) and isinstance(sentences, list):
            obj = list(zip(titles, sentences))
        else:
            return docs

    if not isinstance(obj, list):
        return docs

    for item in obj:
        if isinstance(item, dict):
            title = item.get("title")
            sentences = item.get("sentences") or item.get("text")
        elif isinstance(item, (list,tuple)) and len(item) >= 2:
            title, sentences = item[0], item[1]
        else:
            continue

        if not isinstance(title, str):
            continue
        if isinstance(sentences, str):
            sentences = parse_obj(sentences)
        if isinstance(sentences, str):
            sentences = [sentences]
        if isinstance(sentences, list):
            text = "\n".join(
                str(s) for s in sentences if str(s).strip()
            )
            if text.strip():
                docs.append((title, text))
    return docs

def support_titles(sf):
    sf = parse_obj(sf)
    if isinstance(sf, dict):
        titles = sf.get("title", [])
    elif isinstance(sf, list):
        titles = [
            x[0] for x in sf
            if isinstance(x, (list,tuple)) and x
        ]
    else:
        titles = []
    return list(dict.fromkeys(str(t) for t in titles))


def flatten_supporting_texts(raw):
    value = parse_obj(raw)
    texts = []

    def visit(x):
        if isinstance(x, str):
            text = x.strip()
            if text:
                texts.append(text)
        elif isinstance(x, (list, tuple)):
            for item in x:
                visit(item)
        elif isinstance(x, dict):
            for key in (
                "text", "sentences", "sentence",
                "content", "paragraph", "body"
            ):
                if key in x:
                    visit(x[key])
                    return
            # 允许 title -> text 的字典结构
            if x and all(
                isinstance(v, (str, list, tuple))
                for v in x.values()
            ):
                for v in x.values():
                    visit(v)
            else:
                raise ValueError(
                    "Unsupported SupportingTexts object: "
                    + str(list(x))[:200]
                )
        else:
            raise ValueError(
                "Unsupported SupportingTexts element: "
                + repr(x)[:120]
            )

    visit(value)

    if not texts:
        raise ValueError("Empty SupportingTexts")

    if any(
        len(t) < 10
        or not any(ch.isalpha() for ch in t)
        for t in texts
    ):
        raise ValueError(
            "SupportingTexts contains non-text or very short items: "
            + repr(texts[:3])[:300]
        )

    return texts


multihop_contexts = {}

for bench in ("HotpotQA", "2WikiMultiHopQA"):
    path = (
        ROOT / specs[bench][0] /
        "offline/validation_official.csv"
    )
    sources.append(path)

    target = set(questions[bench])
    found = {}

    csv.field_size_limit(sys.maxsize)

    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []

        print(
            bench, "CSV columns:", columns,
            flush=True
        )

        if "ID" not in columns:
            raise ValueError(
                f"{bench}: expected ID column, got {columns}"
            )

        if "SupportingTexts" not in columns:
            raise ValueError(
                f"{bench}: SupportingTexts column missing"
            )

        examples = []

        for row in reader:
            qid = str(row.get("ID") or "").strip()

            if len(examples) < 3:
                examples.append(qid)

            if qid not in target:
                continue

            if qid in found:
                raise ValueError(
                    f"{bench}: duplicate ID {qid}"
                )

            try:
                texts = flatten_supporting_texts(
                    row.get("SupportingTexts")
                )
            except Exception as exc:
                raise ValueError(
                    f"{bench}: {qid} SupportingTexts "
                    f"could not be parsed: {exc}; "
                    f"raw={str(row.get('SupportingTexts'))[:300]}"
                ) from exc

            found[qid] = texts

    missing = sorted(target - set(found))

    print(
        bench,
        "matched=", len(found),
        "missing=", len(missing),
        "CSV ID examples=", examples,
        flush=True
    )

    if missing:
        raise ValueError(
            f"{bench}: missing candidate IDs: "
            f"{missing[:5]}"
        )

    print(
        bench,
        "supporting text counts:",
        dict(Counter(len(x) for x in found.values())),
        flush=True
    )

    first = sorted(found)[0]
    print(
        bench,
        "first text preview:",
        repr(found[first][0][:250]),
        flush=True
    )

    multihop_contexts[bench] = found

def new_evidence(doc, candidate_id, text, idx):
    if not text.strip():
        raise ValueError("Empty evidence")
    return {
        "evidence_id": f"E{idx}",
        "candidate_id": str(candidate_id),
        "text": text,
        "source": {
            "document_id": str(doc),
            "version": None,
            "date": None,
            "section_path": [],
        },
    }

records = []
failures = []

for candidate in candidates:
    bench = candidate["benchmark"]
    qid = candidate["question_id"]
    evidence = []

    if bench in medical_chunks:
        refs = medical_refs[(bench,qid)]
        for ref in refs:
            for chunk in medical_chunks[bench][ref]:
                evidence.append(new_evidence(
                    ref,
                    chunk["candidate_id"],
                    chunk["text"],
                    len(evidence)+1
                ))
        method = "released_reference_documents_first3_full_chunks"

    else:
        texts = multihop_contexts[bench][qid]

        for index, text in enumerate(texts, 1):
            # 这里使用明确标记的 Oracle 文本 ID，
            # 不伪称已恢复原始段落的文档身份。
            doc_id = (
                f"{bench}:oracle_supporting_text:"
                f"{qid}:{index}"
            )
            evidence.append(new_evidence(
                doc_id,
                doc_id,
                text,
                len(evidence) + 1
            ))

        method = "released_oracle_supporting_texts"

    if not evidence:
        failures.append((bench, qid, ["empty evidence"]))
        continue

    records.append({
        "state_id": f"{bench}:{qid}:controlled_v1",
        "benchmark": bench,
        "domain": candidate["domain"],
        "question_id": qid,
        "turn": 1,
        "question": questions[bench][qid]["question"],
        "judge_evidence_view": evidence,
        "evidence_construction": method,
        "gold_sufficient": None,
        "gold_gap_items": None,
        "gold_next_hop": None,
        "status": "controlled_oracle_context_unverified",
    })

if failures:
    for x in failures[:12]:
        print("EVIDENCE MAPPING FAILURE:", x)
    raise SystemExit("STOP: Missing source evidence")

assert len(records) == 80
assert len({r["state_id"] for r in records}) == 80

manifest = {
    "purpose": "controlled_oracle_context_pilot",
    "status": "unscored_not_gold_verified",
    "questions": 80,
    "seed": 20261201,
    "max_chunks_per_medical_document": MAX_CHUNKS_PER_DOC,
    "chunk_policy": "first N whole chunks in corpus order",
    "multihop_policy": "released SupportingTexts, no inferred title-text mapping",
    "selection_uses_released_reference_labels": True,
    "gold_answers_in_model_messages": False,
    "gold_sufficiency_verified": False,
    "final_metric_eligible": False,
    "sources": {
        str(p.relative_to(ROOT)): sha(p)
        for p in dict.fromkeys(sources)
    },
    "counts": dict(Counter(r["benchmark"] for r in records)),
}

OUT.mkdir(parents=True, exist_ok=False)

with (OUT / "replay_inputs.jsonl").open("x",encoding="utf-8") as f:
    for row in records:
        f.write(json.dumps(row,ensure_ascii=False)+"\n")

with (OUT / "manifest.json").open("x",encoding="utf-8") as f:
    json.dump(manifest,f,ensure_ascii=False,indent=2)

print("\n========== 80 INPUTS READY ==========")
print("Total:",len(records))
print("Distribution:",manifest["counts"])
print("Output:",OUT)
print("Evidence counts:",dict(Counter(
    len(r["judge_evidence_view"]) for r in records
)))
print("Gold remains unverified.")
