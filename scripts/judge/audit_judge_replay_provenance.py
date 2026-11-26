import json
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
BASE = ROOT / (
    "artifacts/runs/02_research/"
    "extractor_validation_20261125_01"
)
EXT = BASE / "evaluation_abc_v1"
AUDIT = ROOT / (
    "artifacts/runs/02_research/"
    "18_extractor_failure_attribution/"
    "audit_20261120_01/"
    "extractor_failure_cases.jsonl"
)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def read_line(path, number):
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if i == int(number):
                return json.loads(line)
    raise ValueError(f"Missing line: {path}:{number}")

def norm(text):
    return " ".join((text or "").split())

manifest = {
    x["sample_index"]: x
    for x in (
        json.loads(line)
        for line in (
            BASE / "validation_manifest.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
}

replay = {
    x["sample_index"]: x
    for x in (
        json.loads(line)
        for line in (
            BASE / "preflight_v3/replay_manifest.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
}

summary = read_json(EXT / "summary_latest.json")
cases = {x["sample_index"]: x for x in summary["cases"]}
assert len(cases) == len(manifest) == len(replay) == 40

focus = {12, 14, 24, 31}
report = []
metadata_missing = []

for idx in sorted(cases):
    case = cases[idx]
    prepared = read_json(
        EXT / "prepared" / f"sample_{idx:02d}.json"
    )

    ref = replay[idx]["judge_call_ref"]
    path = Path(ref["path"])
    if not path.is_absolute():
        path = ROOT / path

    call = read_line(path, ref["line"])
    assert call["role"] == "judge"
    assert call["question_id"] == prepared["question_id"]

    payload = json.loads(call["messages"][-1]["content"])
    context = payload["CONTEXT"]
    metadata = payload["SOURCE_METADATA"]

    sentences = {}
    for part in prepared["parts"]:
        source = json.loads(
            part["B"]["messages"][-1]["content"]
        )
        for s in source["SENTENCES"]:
            sid = s["id"]
            assert sid not in sentences
            sentences[sid] = {
                "candidate_id": s["candidate_id"],
                "document_id": part["document_id"],
                "text": s["text"]
            }

    original_ids = set(case["historical_A_ids"])
    b_ids = set(case["B"]["merged_ids_if_all_valid"])

    a_keys = {
        (sentences[sid]["candidate_id"],
         sentences[sid]["text"].strip())
        for sid in original_ids
    }

    extra = [
        ev for ev in context
        if (
            ev.get("candidate_id"),
            ev.get("text", "").strip()
        ) not in a_keys
    ]

    # 检查 B 新来源是否已包含在历史 Judge 元数据里。
    judge_docs = {
        d["document_id"]
        for d in metadata["documents"]
    }
    judge_candidates = {
        c["candidate_id"]
        for c in metadata["candidate_sources"]
    }

    b_docs = {
        sentences[sid]["document_id"]
        for sid in b_ids
    }
    b_candidates = {
        sentences[sid]["candidate_id"]
        for sid in b_ids
    }

    missing_docs = sorted(b_docs - judge_docs)
    missing_candidates = sorted(
        b_candidates - judge_candidates
    )

    if missing_docs or missing_candidates:
        metadata_missing.append(idx)

    result = {
        "sample_index": idx,
        "extra_count": len(extra),
        "missing_B_metadata_documents": missing_docs,
        "missing_B_metadata_candidates": missing_candidates,
        "extras": []
    }

    if idx in focus:
        m = manifest[idx]
        audit = read_line(AUDIT, m["audit_line"])
        round_idx = m["round_index_zero_based"]

        print(f"\n========== Sample {idx:02d} ==========")
        print("审计轮次:", audit["rounds"][round_idx]["round"])
        print("Judge CONTEXT:", len(context))
        print("当前轮 A:", len(original_ids))
        print("额外证据:", len(extra))

        for ev in extra:
            origins = []

            for ri, rd in enumerate(audit["rounds"]):
                for historical in rd.get(
                    "extracted_evidence", []
                ):
                    same_id = (
                        ev.get("evidence_id") is not None
                        and ev.get("evidence_id")
                        == historical.get("evidence_id")
                    )
                    same_content = (
                        ev.get("candidate_id")
                        == historical.get("candidate_id")
                        and norm(ev.get("text"))
                        == norm(historical.get("text"))
                    )

                    if same_id or same_content:
                        origins.append(ri)

            origins = sorted(set(origins))

            if origins:
                labels = [
                    "previous" if ri < round_idx
                    else "current" if ri == round_idx
                    else "later"
                    for ri in origins
                ]
            else:
                labels = ["unmatched"]

            info = {
                "evidence_id": ev.get("evidence_id"),
                "document_id": ev.get("document_id"),
                "candidate_id": ev.get("candidate_id"),
                "text": ev.get("text"),
                "matched_round_indices": origins,
                "origin_labels": labels,
            }
            result["extras"].append(info)

            print("\n来源分类:", labels)
            print("匹配轮次索引:", origins)
            print("文献:", ev.get("document_id"))
            print("Evidence ID:", ev.get("evidence_id"))
            print("原文:", norm(ev.get("text"))[:450])

        print("\nB 需要新增元数据文献:", missing_docs)
        print(
            "B 需要新增 candidate 元数据:",
            len(missing_candidates)
        )

    report.append(result)

outdir = BASE / "judge_replay_preflight_v3"
outdir.mkdir(parents=True, exist_ok=True)
outfile = outdir / "provenance_audit.json"

content = json.dumps(
    {
        "cases": report,
        "cases_with_missing_B_metadata": metadata_missing,
    },
    ensure_ascii=False,
    indent=2
) + "\n"

if outfile.exists():
    assert outfile.read_text(encoding="utf-8") == content
else:
    outfile.write_text(content, encoding="utf-8")

print("\n========== 40 题汇总 ==========")
print("需要补充 B 来源元数据的题数:", len(metadata_missing))
print("对应样本:", metadata_missing)
print("审计报告:", outfile)
print("未修改历史 Judge 输入，未调用 GPU")
