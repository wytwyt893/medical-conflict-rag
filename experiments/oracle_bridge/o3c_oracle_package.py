#!/usr/bin/env python3
"""O3c: prepare validated Extractor Oracle spans and code map.
CPU-only. Does not modify the pipeline or invoke any model/API.
"""
import ast, json, hashlib, re
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict

ROOT = Path("/data/wyt/medical_conflict_rag")
BASE = ROOT / (
    "artifacts/runs/03_benchmark/hotpotqa/"
    "g2_diagnostic_24_20261128_01"
)
LIVE = BASE / "live_full_24"
OUT = ROOT / "artifacts/oracle_audits" / (
    "o3c_oracle_" +
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)

TARGETS = {
    "5a735bae55429901807dafef": {
        "turn": 2, "candidate_id": "166271",
        "fact_indices": [1]
    },
    "5ab296a6554299194fa93415": {
        "turn": 2, "candidate_id": "5134",
        "fact_indices": [1, 2]
    }
}

def read(p):
    with p.open(encoding="utf-8") as f:
        if p.suffix == ".jsonl":
            return [json.loads(x) for x in f if x.strip()]
        return json.load(f)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def normalized(s):
    return re.sub(r"\s+", " ", str(s)).strip().casefold()

gold = {
    str(x["question_id"]): x
    for x in read(BASE / "gold_offline_24.jsonl")
}
traces = read(LIVE / "traces.jsonl")
retrieval = read(LIVE / "retrieval/retrieval_results.jsonl")
manifest = read(LIVE / "manifest.json")

tr = {(str(x["question_id"]), x["turn"]): x
      for x in traces}
rr = defaultdict(list)
for r in retrieval:
    rr[(str(r["question_id"]), r["turn"])].extend(
        h["candidate"]
        for h in r.get("retrieval_hits", [])
        if isinstance(h, dict) and isinstance(h.get("candidate"), dict)
    )

packages = []
issues = []

for qid, spec in TARGETS.items():
    turn = spec["turn"]
    cid = spec["candidate_id"]
    t = tr.get((qid, turn))
    if t is None:
        issues.append(f"{qid}: missing trace turn {turn}")
        continue

    if cid not in [str(x) for x in t.get("setr_selected_ids", [])]:
        issues.append(f"{qid}: target candidate not selected")
        continue

    docs = [
        c for c in rr[(qid, turn)]
        if str(c.get("candidate_id")) == cid
    ]
    if len(docs) != 1:
        issues.append(f"{qid}: expected one candidate, got {len(docs)}")
        continue

    doc = docs[0]
    body = doc.get("text")
    if not isinstance(body, str):
        issues.append(f"{qid}: candidate text missing")
        continue

    g = gold[qid]
    selected_facts = []
    for index in spec["fact_indices"]:
        if index >= len(g["supporting_facts"]) or index >= len(
            g["supporting_texts"]
        ):
            issues.append(f"{qid}: invalid Gold index {index}")
            continue

        title, sent_id = g["supporting_facts"][index][:2]
        sentence = g["supporting_texts"][index]
        if not isinstance(sentence, str) or not sentence.strip():
            issues.append(f"{qid}: empty Gold fact {index}")
            continue

        expected_title = doc.get("structure_refs", {}).get("title")
        if normalized(title.replace("_", " ")) != normalized(
            str(expected_title).replace("_", " ")
        ):
            issues.append(f"{qid}: title mismatch for fact {index}")
            continue

        # Exact substring first. The baseline evidence contract
        # uses offsets into the original candidate text.
        pos = body.find(sentence)
        matches = []
        while pos >= 0:
            matches.append((pos, pos + len(sentence)))
            pos = body.find(sentence, pos + 1)

        if len(matches) != 1:
            issues.append(
                f"{qid}: Gold fact {index} has "
                f"{len(matches)} exact spans; needs review"
            )
            continue

        start, end = matches[0]
        if body[start:end] != sentence:
            issues.append(f"{qid}: span integrity failed")
            continue

        selected_facts.append({
            "gold_fact_index": index,
            "gold_title": title,
            "gold_sent_id": sent_id,
            "candidate_id": cid,
            "start": start,
            "end": end,
            "text": sentence,
            "source": doc.get("source"),
            "candidate_text_sha256": hashlib.sha256(
                body.encode("utf-8")
            ).hexdigest(),
            "evidence_id": None,
            "evidence_id_status": "PENDING_CANONICAL_GENERATOR"
        })

    packages.append({
        "question_id": qid,
        "intervention_turn": turn,
        "candidate_id": cid,
        "facts": selected_facts,
        "original_evidence_count": len(
            t.get("extracted_evidence") or []
        ),
        "gold_sent_to_baseline": False,
        "execution_approved": False
    })

# Targeted code discovery, with complete matches archived.
source_dirs = [
    ROOT / "src/medical_conflict_rag",
    ROOT / "experiments/03_benchmark/common",
    ROOT / "experiments/03_benchmark/hotpotqa",
]
keywords = re.compile(
    r"evidence_id|sentence_map|extractor|judge|"
    r"assemble_g2_qa|def run_loop|def run_question|"
    r"def .*pipeline|class .*Pipeline",
    re.I
)

code_matches = []
scanned = 0
for directory in source_dirs:
    if not directory.exists():
        continue
    for path in sorted(directory.rglob("*.py")):
        if any(x in path.parts for x in (
            "__pycache__", ".venv", "site-packages"
        )):
            continue
        scanned += 1
        if scanned > 250:
            issues.append("Code discovery exceeded 250 files")
            break

        lines = path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()

        hits = [
            i for i, line in enumerate(lines)
            if keywords.search(line)
        ]
        if not hits:
            continue

        funcs = []
        try:
            tree = ast.parse("\n".join(lines))
            for node in ast.walk(tree):
                if isinstance(node, (
                    ast.FunctionDef, ast.AsyncFunctionDef,
                    ast.ClassDef
                )) and keywords.search(node.name):
                    funcs.append({
                        "name": node.name,
                        "start": node.lineno,
                        "end": node.end_lineno
                    })
        except SyntaxError:
            pass

        code_matches.append({
            "path": str(path.relative_to(ROOT)),
            "sha256": sha(path),
            "functions": funcs,
            "matched_lines": [
                {"line": i+1, "text": lines[i][:240]}
                for i in hits[:80]
            ]
        })

# Include likely adapter source in full for integration review.
adapter = ROOT / (
    "experiments/03_benchmark/hotpotqa/g2_qa_adapter.py"
)
adapter_source = (
    adapter.read_text(encoding="utf-8")
    if adapter.exists() else ""
)

OUT.mkdir(parents=True, exist_ok=False)

def save(name, obj):
    (OUT/name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

save("oracle_spans.json", packages)
save("code_map.json", code_matches)
save("issues.json", issues)
(OUT / "g2_qa_adapter_snapshot.py.txt").write_text(
    adapter_source, encoding="utf-8"
)

summary = {
    "phase": "O3c",
    "target_questions": len(TARGETS),
    "packages_created": len(packages),
    "valid_gold_spans": sum(
        len(x["facts"]) for x in packages
    ),
    "expected_gold_spans": 3,
    "issues": issues,
    "code_files_inspected": scanned,
    "original_manifest": {
        "physical_gpu": manifest.get("physical_gpu"),
        "model_paths": manifest.get("model_paths"),
        "budget": manifest.get("budget"),
        "loop": manifest.get("loop"),
        "pipeline_sha256": manifest.get("pipeline_sha256")
    },
    "replay_ready": False,
    "reason": (
        "Canonical Evidence ID and state resume hook "
        "must be verified before execution"
    ),
    "gpu_calls": 0,
    "api_calls": 0
}
save("summary.json", summary)

print("=== O3c SPAN VALIDATION ===")
print(json.dumps(summary, ensure_ascii=False, indent=2))

for p in packages:
    print("\nQUESTION", p["question_id"])
    print("TURN", p["intervention_turn"])
    for f in p["facts"]:
        print(
            "FACT", f["gold_fact_index"],
            "CANDIDATE", f["candidate_id"],
            "SPAN", (f["start"], f["end"]),
            "QUOTE", repr(f["text"][:200])
        )

print("\n=== REPLAY CODE LOCATORS ===")
for item in code_matches:
    print("\nFILE", item["path"])
    for fn in item["functions"][:20]:
        print(
            " ", fn["name"],
            "lines", fn["start"], "-", fn["end"]
        )
    for hit in item["matched_lines"][:5]:
        print(" ", hit["line"], hit["text"])

print("\nOUTPUT_DIR=", OUT)
print("ADAPTER_SNAPSHOT=", OUT / "g2_qa_adapter_snapshot.py.txt")
print("CODE_MAP=", OUT / "code_map.json")
