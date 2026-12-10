import json
import hashlib
import subprocess
import sys
import time
from pathlib import Path

S, D = map(Path, sys.argv[1:])
S, D = S.resolve(), D.resolve()

def read(p):
    return json.loads(p.read_text())

def save(p, obj):
    p.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2)
    )

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

print("========== 1. P3.1 Prompt ==========")

addition = """
FINAL EXTRACTION CLARIFICATIONS

1. Cross-sentence reference resolution:
Each claim must be independently interpretable.
Resolve explicit references such as "that follow-up",
"this cohort", "the same dose", and "these patients"
when their antecedents are unambiguous in the Evidence.
Preserve the actual time, population, dose, and conditions.
Cite both antecedent and referring expressions when needed.
Never guess an unresolved antecedent or alter its meaning.

2. Normative prohibition versus factual condition:
A normative statement that recommends, advises against,
or prohibits an action is a recommendation.
An explicit prohibition of an action has polarity 0.
A factual description of study eligibility, inclusion,
exclusion, or applicability remains a condition.
Classify by the central proposition, not isolated keywords.

3. Cross-dimensional overlap:
Subject-predicate-object preserves proposition structure.
Population and restriction expose semantic features.
The same supported information may appear in both
dimensions when it legitimately serves both roles.
Do not remove meaningful information solely to avoid overlap.
Do not place statistical significance or p-values in
restriction merely because they modify a reported result.

4. Preserve uncertainty:
Never turn a tentative statement into an asserted fact.
Retain modal expressions such as might, may, and could.
Follow the existing uncertain-state protocol.
Do not confuse uncertainty with information not reported.

All existing Compact V2.2 fields, states, polarity levels,
source-span requirements and output JSON format remain unchanged.
"""

p3 = (S / "prompts/extraction_p3.txt").read_text()

(D / "prompts/extraction_p31.txt").write_text(
    p3.rstrip() + "\n\n" + addition.strip() + "\n"
)

(D / "prompts/p31_additions.txt").write_text(addition)

print("P3 chars:", len(p3))
print("P3.1 chars:",
      len((D / "prompts/extraction_p31.txt").read_text()))

print("\n========== 2. Regression plan ==========")

manifest = read(D / "data/regression50_manifest.json")
ids = {r["evidence_id"] for r in manifest}

assert len(ids) == 50

old = read(S / "data/new_plan.json")

plan = [
    {**r, "prompt": "P31"}
    for r in old
    if r["prompt"] == "P3"
    and r["evidence_id"] in ids
]

assert len(plan) == 50
assert len({r["evidence_id"] for r in plan}) == 50

assert all(
    set(r) == {
        "prompt", "evidence", "evidence_id",
        "chunk_id", "document_id"
    }
    for r in plan
)

save(D / "data/new_plan.json", plan)

lock = read(D / "configs/input_lock.json")
lock["new_plan.json"] = sha(D / "data/new_plan.json")
save(D / "configs/input_lock.json", lock)

print("Blind jobs:", len(plan))
print("Gold not included in inference plan")

print("\n========== 3. GPU configuration ==========")

cfg = read(D / "configs/run_config.json")
cfg["gpu_assignment"] = {"8B": 0, "27B": 1}
save(D / "configs/run_config.json", cfg)

gpu = subprocess.check_output([
    "nvidia-smi",
    "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
    "--format=csv,noheader,nounits"
], text=True).strip()

print(gpu)

run = read(S / "run_manifest.json")
run["gpu"] = gpu
run["generation_deadline"] = time.time() + 3 * 3600

save(D / "run_manifest.json", run)

print("\n========== 4. Freeze inference identity ==========")

oldlock = read(S / "configs/frozen_pipeline.json")
newlock = {}

for rel in oldlock:
    p = D / rel

    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((S / rel).read_bytes())

    newlock[rel] = sha(p)

newlock["prompts/extraction_p31.txt"] = sha(
    D / "prompts/extraction_p31.txt"
)

save(D / "configs/frozen_pipeline.json", newlock)

# 确保原始在线Repair与Worker完全未改动
for f in ("pipeline.py", "worker.py",
          "04_protocol_audit.py", "09_claim_repair.py"):
    assert sha(S / "scripts" / f) == sha(D / "scripts" / f)

print("Worker and Repair unchanged")
print("PATCH_PREPARED")
