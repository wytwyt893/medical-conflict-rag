from pathlib import Path
from collections import Counter, defaultdict
import csv, json, ast, hashlib, zipfile

ROOT = Path("/data/wyt/medical_conflict_rag")
RAW = ROOT / "artifacts/data/raw/s2g_round2_stageA_20261130_01"
EI = ROOT / "artifacts/data/raw/evidence_inference_2/official_v2_20261121_01/release"
OUT = ROOT / "artifacts/data/derived/s2g_round2_stageA_20261130_01"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()

def readcsv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def writejsonl(path, rows):
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def norm(s):
    return " ".join(str(s).strip().lower().split())

# 校验冻结文件，禁止在源数据变化后继续转换
manifest = json.loads((RAW / "source_manifest.json").read_text())
for item in manifest:
    path = Path(item["frozen_path"])
    if not path.is_file() or sha256(path) != item["sha256"]:
        raise RuntimeError(f"Source identity mismatch: {path}")

if OUT.exists():
    raise RuntimeError(f"Output exists; refusing overwrite: {OUT}")
OUT.mkdir(parents=True)

summary = {"source_hashes": manifest,
           "training_ready": False,
           "teacher_calls": 0,
           "conversion_version": "stageA_candidates_v1"}
rejections = []

# A. DrugCon：原始关系监督，不推导S2G充分性
detection = readcsv(RAW / "drugcon_detection.csv")
pairs = readcsv(RAW / "drugcon_pairs.csv")
abstracts = readcsv(RAW / "drugcon_abstracts.csv")

factor_map = defaultdict(list)
for p in pairs:
    key = (p["pmid_1"], p["pmid_2"],
           norm(p["claim_1"]), norm(p["claim_2"]))
    factors = ast.literal_eval(p["human_labeled_contextual_factors"])
    if not isinstance(factors, list) or not all(isinstance(x, str) for x in factors):
        raise ValueError("Invalid DrugCon factor list")
    factor_map[key].append({"source_id": p["id"], "factors": factors})

drug_rows = []
matched = 0
for d in detection:
    key = (d["pmid_1"], d["pmid_2"],
           norm(d["claim_1"]), norm(d["claim_2"]))
    reverse = (d["pmid_2"], d["pmid_1"],
               norm(d["claim_2"]), norm(d["claim_1"]))
    hits = factor_map.get(key, []) + (factor_map.get(reverse, []) if reverse != key else [])
    label = d["gold_label"]
    if label not in {"Contradiction exists", "Claims can coexist"}:
        rejections.append({"dataset": "DrugCon", "id": d["pair_id"],
                           "reason": "unknown_relation_label"})
        continue
    matched_factors = hits[0]["factors"] if len(hits) == 1 and label == "Contradiction exists" else None
    if matched_factors is not None:
        matched += 1
    drug_rows.append({
        "source_dataset": "DrugCon-Bench",
        "source_id": d["pair_id"],
        "study_ids": [d["pmid_1"], d["pmid_2"]],
        "claims": [d["claim_1"], d["claim_2"]],
        "target_task": "medical_claim_relation",
        "original_gold_label": label,
        "contextual_factors": matched_factors,
        "factor_label_status": "exact_match" if matched_factors is not None else "unmatched_or_not_applicable",
        "split": "unassigned",
        "training_ready": False
    })

writejsonl(OUT / "pool_b_drugcon_relations.jsonl", drug_rows)
summary["drugcon"] = {
    "abstract_records": len(abstracts),
    "original_conflict_pairs": len(pairs),
    "original_detection_pairs": len(detection),
    "converted_relation_pairs": len(drug_rows),
    "exactly_matched_factor_pairs": matched,
    "relation_labels": dict(Counter(x["original_gold_label"] for x in drug_rows))
}

# B. Evidence Inference：只构造专家证据支持的充分正例候选
prompts = readcsv(EI / "prompts_merged.csv")
anns = readcsv(EI / "annotations_merged.csv")
prompt_map = {(x["PromptID"], x["PMCID"]): x for x in prompts}
groups = defaultdict(list)

for a in anns:
    if a["Valid Label"].strip().lower() != "true":
        continue
    if a["Valid Reasoning"].strip().lower() != "true":
        continue
    if a["Label Code"] not in {"-1", "0", "1"}:
        continue
    groups[(a["PromptID"], a["PMCID"])].append(a)

ei_rows = []
ei_conflicts = 0
for key, group in groups.items():
    codes = {a["Label Code"] for a in group}
    if len(codes) != 1:
        ei_conflicts += 1
        rejections.append({"dataset": "EvidenceInference",
                           "id": list(key), "reason": "annotator_label_disagreement"})
        continue
    prompt = prompt_map.get(key)
    snippets = list(dict.fromkeys(
        a["Annotations"].strip() for a in group if a["Annotations"].strip()
    ))
    if not prompt or not snippets:
        rejections.append({"dataset": "EvidenceInference",
                           "id": list(key), "reason": "missing_prompt_or_evidence"})
        continue

    question = (
        f"According to study PMC{key[1]}, what is the reported effect "
        f"of {prompt['Intervention']} compared with {prompt['Comparator']} "
        f"on {prompt['Outcome']}?"
    )
    ei_rows.append({
        "source_dataset": "Evidence Inference 2.0",
        "source_id": {"PromptID": key[0], "PMCID": key[1]},
        "question": question,
        "evidence": [{"evidence_id": f"ei:{key[0]}:{i}",
                      "text": text, "PMCID": key[1]}
                     for i, text in enumerate(snippets)],
        "original_gold_label_code": next(iter(codes)),
        "target_task": "s2g_sufficiency_gap",
        "target_candidate": {"sufficient": True, "gap_items": []},
        "derivation": "expert_evidence_complete_positive_candidate",
        "split": "unassigned",
        "training_ready": False,
        "caveat": "Evidence excerpt completeness not independently verified"
    })

writejsonl(OUT / "pool_a_ei_positive_candidates.jsonl", ei_rows)
summary["evidence_inference"] = {
    "valid_reasoning_and_label_groups": len(groups),
    "ambiguous_groups_rejected": ei_conflicts,
    "positive_candidates": len(ei_rows),
    "split_status": "official_split_mapping_pending"
}

# C. NLI4CT：按官方train/dev构造完整证据正例候选
nli_rows = []
nli_counts = Counter()
with zipfile.ZipFile(RAW / "nli4ct.zip") as z:
    names = z.namelist()
    report_paths = {
        Path(name).stem: name for name in names
        if "/CT json/" in name and name.endswith(".json")
        and "__MACOSX" not in name
    }
    report_cache = {}

    def evidence(trial_id, section, indices):
        if trial_id not in report_paths:
            return None
        if trial_id not in report_cache:
            report_cache[trial_id] = json.loads(z.read(report_paths[trial_id]))
        report = report_cache[trial_id]
        lines = report.get(section) if isinstance(report, dict) else None
        if not isinstance(lines, list) or not isinstance(indices, list):
            return None
        if not all(type(i) is int and 0 <= i < len(lines) for i in indices):
            return None
        return [{"evidence_id": f"{trial_id}:{section}:{i}",
                 "trial_id": trial_id, "section": section,
                 "text": str(lines[i])} for i in dict.fromkeys(indices)
                if str(lines[i]).strip()]

    for split in ("train", "dev"):
        path = next((n for n in names if n.endswith(f"/{split}.json")
                     and "__MACOSX" not in n), None)
        if path is None:
            raise FileNotFoundError(split)
        records = json.loads(z.read(path))
        for sample_id, r in records.items():
            label = r.get("Label")
            primary = r.get("Primary_id")
            secondary = r.get("Secondary_id")
            section = r.get("Section_id")
            if label not in {"Entailment", "Contradiction"}:
                nli_counts["unknown_label"] += 1
                continue
            first = evidence(primary, section, r.get("Primary_evidence_index"))
            second = (
                evidence(secondary, section, r.get("Secondary_evidence_index"))
                if r.get("Type") == "Comparison" else []
            )
            if not first or (r.get("Type") == "Comparison" and not second):
                nli_counts["missing_or_invalid_evidence"] += 1
                continue

            ids = [primary] + ([secondary] if second else [])
            nli_rows.append({
                "source_dataset": "NLI4CT",
                "source_id": sample_id,
                "original_split": split,
                "study_ids": ids,
                "question": (
                    "Using the clinical trial evidence from "
                    + " and ".join(ids)
                    + ", is the following statement entailed or contradicted? "
                    + r["Statement"]
                ),
                "evidence": first + second,
                "original_gold_label": label,
                "target_task": "s2g_sufficiency_gap",
                "target_candidate": {"sufficient": True, "gap_items": []},
                "derivation": "annotated_evidence_indices_positive_candidate",
                "training_ready": False,
                "caveat": "Evidence sufficiency and study-level split isolation require audit"
            })
            nli_counts[f"converted_{split}"] += 1

writejsonl(OUT / "pool_a_nli4ct_positive_candidates.jsonl", nli_rows)
summary["nli4ct"] = dict(nli_counts)

train_trials = set()
dev_trials = set()
for row in nli_rows:
    (train_trials if row["original_split"] == "train" else dev_trials).update(row["study_ids"])
summary["nli4ct"]["cross_split_trial_overlap"] = len(train_trials & dev_trials)
summary["nli4ct"]["test_and_gold_test_reserved"] = True

writejsonl(OUT / "rejected_candidates.jsonl", rejections)
summary["rejection_reasons"] = dict(Counter(x["reason"] for x in rejections))

(OUT / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)

print("\n========== Stage A 转换完成 ==========")
print("输出目录:", OUT)
print("DrugCon关系样本:", len(drug_rows))
print("DrugCon精确匹配冲突因素:", matched)
print("EI充分正例候选:", len(ei_rows))
print("EI标注分歧组:", ei_conflicts)
print("NLI4CT充分正例候选:", len(nli_rows))
print("NLI4CT转换明细:", dict(nli_counts))
print("NLI4CT跨train/dev共享试验:", len(train_trials & dev_trials))
print("拒收条目:", len(rejections))
print("注意：全部为候选数据，尚未进入训练。")
