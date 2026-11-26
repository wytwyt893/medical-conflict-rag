import json
from collections import Counter
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
DATA = ROOT / "artifacts/datasets/scifact_official_v1"
OUT = DATA / "extractor_ab_prepared_v1"

def find_unique(name):
    found = list(DATA.rglob(name))
    assert len(found) == 1, (name, found)
    return found[0]

def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]

corpus_rows = read_jsonl(find_unique("corpus.jsonl"))
claims = read_jsonl(find_unique("claims_dev.jsonl"))

corpus = {
    str(row["doc_id"]): row
    for row in corpus_rows
}
assert len(corpus) == len(corpus_rows)

counts = Counter()
prepared = []

for claim in claims:
    counts["dev_total"] += 1
    evidence = claim.get("evidence") or {}

    if not evidence:
        counts["no_gold_evidence"] += 1
        continue

    cited = list(dict.fromkeys(
        str(x) for x in claim.get("cited_doc_ids", [])
    ))

    if any(d not in corpus for d in cited):
        counts["missing_cited_document"] += 1
        continue

    if len(cited) < 2:
        counts["single_document_pool"] += 1
        continue

    if not set(evidence).issubset(set(cited)):
        counts["gold_outside_cited_pool"] += 1
        continue

    gold = {}
    valid = True

    for doc_id, rationales in evidence.items():
        if not isinstance(rationales, list):
            valid = False
            break

        sentence_count = len(corpus[doc_id]["abstract"])
        sets = []

        for rationale in rationales:
            ids = rationale.get("sentences")
            if not isinstance(ids, list) or not ids:
                valid = False
                break

            if any(
                type(i) is not int
                or not 0 <= i < sentence_count
                for i in ids
            ):
                valid = False
                break

            sets.append(sorted(set(ids)))

        if not valid:
            break

        gold[doc_id] = sets

    if not valid:
        counts["invalid_rationale"] += 1
        continue

    documents = []
    for doc_id in cited:
        row = corpus[doc_id]
        documents.append({
            "document_id": doc_id,
            "title": row["title"],
            "sentences": row["abstract"],
        })

    prepared.append({
        "claim_id": claim["id"],
        "claim": claim["claim"],
        "documents": documents,
        "gold_rationale_sets": gold,
        "note": (
            "Gold used only by evaluator; "
            "never exposed to Extractor."
        ),
    })

    counts["prepared_multi_document"] += 1
    counts["gold_documents"] += len(gold)
    counts["candidate_documents"] += len(cited)
    counts["gold_rationale_sets"] += sum(
        len(v) for v in gold.values()
    )

print("===== SciFact Gold 可行性检查 =====")
print("Corpus 文档数:", len(corpus))
print("Dev 论断数:", len(claims))

for key, count in sorted(counts.items()):
    print(f"{key}: {count}")

if not prepared:
    print("\n[STOP] 没有满足条件的多文档样本。")
    raise SystemExit(2)

OUT.mkdir(parents=True, exist_ok=True)
path = OUT / "manifest.jsonl"

content = "".join(
    json.dumps(x, ensure_ascii=False) + "\n"
    for x in prepared
)

if path.exists():
    assert path.read_text(encoding="utf-8") == content
else:
    path.write_text(content, encoding="utf-8")

print("\n===== 前 3 个样本 =====")
for x in prepared[:3]:
    print(
        f"Claim {x['claim_id']}: "
        f"candidate_docs={len(x['documents'])}, "
        f"gold_docs={len(x['gold_rationale_sets'])}"
    )
    print(" ", x["claim"][:180])

print("\n冻结 Manifest:", path)
print("未调用模型，未生成伪 Gold")
