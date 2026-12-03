#!/usr/bin/env python3
"""CPU-only audit of TempoMed frozen Reasoner inputs and local models."""

import ast
import json
import hashlib
from pathlib import Path
from collections import Counter

R = Path("/data/wyt/medical_conflict_rag")
RUNS = R / "artifacts/runs/03_benchmark"
OUT = R / "artifacts/ablation_audits/reasoner_tempomed_v1"
OUT.mkdir(parents=True, exist_ok=True)

MODEL4 = R / (
    "artifacts/models/qwen3_4b_instruct_2507/"
    "modelscope_20261030_01"
)
MODEL27 = Path("/data/setr_repro/models/Qwen3.8-27B")
ENV27 = R / "artifacts/envs/treerag_qwen38"
PKG27 = R / "artifacts/models/qwen3_8_27b"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def readl(p):
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def shape(x, depth=0):
    if depth >= 3:
        return type(x).__name__
    if isinstance(x, dict):
        return {
            k: shape(v, depth+1)
            for k, v in x.items()
        }
    if isinstance(x, list):
        return {
            "type": "list",
            "count": len(x),
            "first": shape(x[0], depth+1) if x else None
        }
    if isinstance(x, str):
        return f"str(chars={len(x)})"
    return x

def identify_role(x):
    for k in ("role", "stage", "component",
              "module", "task", "call_type"):
        v = x.get(k)
        if isinstance(v, str):
            if "reason" in v.lower():
                return "reasoner"
    for k in ("role", "stage", "component",
              "module", "task", "call_type"):
        v = x.get(k)
        if isinstance(v, str):
            return v
    return "unknown"

print("=== 1. LOCAL MODEL INVENTORY ===")

for name, path in (("4B", MODEL4), ("27B", MODEL27)):
    print("\nMODEL:", name)
    print("PATH:", path)
    print("EXISTS:", path.exists())

    config = path / "config.json"
    if config.exists():
        c = json.loads(config.read_text())
        text_cfg = c.get("text_config", c)
        for key in (
            "model_type", "architectures",
            "torch_dtype", "dtype",
            "quantization_config"
        ):
            print(key, "=", c.get(key))
        print(
            "MAX_POSITION_EMBEDDINGS:",
            text_cfg.get("max_position_embeddings")
        )
        print("CONFIG_SHA256:", sha(config))

    weights = list(path.glob("*.safetensors"))
    print("WEIGHT_FILES:", len(weights))
    print(
        "WEIGHT_GiB:",
        round(sum(p.stat().st_size for p in weights)/2**30, 2)
    )

print("\n27B_ENV_PYTHON:", ENV27/"bin/python")
print("EXISTS:", (ENV27/"bin/python").exists())

print("\n=== 2. EXISTING 27B BACKEND ===")

if PKG27.exists():
    for p in sorted(PKG27.rglob("model.toml")):
        print("\nMODEL_CONFIG:", p)
        print(p.read_text()[:8000])

    for name in ("backend.py", "run_smoke.py", "run_rows.py"):
        for p in sorted(PKG27.rglob(name)):
            print("\nSOURCE:", p)
            try:
                tree = ast.parse(p.read_text())
                for node in tree.body:
                    if isinstance(node, ast.FunctionDef):
                        print(
                            "FUNCTION:",
                            node.name,
                            ast.unparse(node.args)
                        )
                    elif isinstance(node, ast.ClassDef):
                        print("CLASS:", node.name)
                        for m in node.body:
                            if isinstance(m, ast.FunctionDef):
                                print(
                                    " METHOD:",
                                    m.name,
                                    ast.unparse(m.args)
                                )
            except Exception as e:
                print("SOURCE_READ_ERROR:", repr(e))

print("\n=== 3. TEMPOMED HISTORICAL RUNS ===")

root = RUNS / "tempomed"
paths = sorted(root.rglob("model_calls.jsonl"))
print("MODEL_CALL_FILES:", len(paths))

inventory = []

for p in paths:
    counts = Counter()
    reasoner_count = 0
    qids = set()
    first_reasoner = None
    first_record = None
    parse_error = None

    try:
        for row in readl(p):
            if first_record is None:
                first_record = row

            role = identify_role(row)
            counts[role] += 1

            if role == "reasoner":
                reasoner_count += 1
                qid = row.get("question_id", row.get("qid"))
                if isinstance(qid, (str, int)):
                    qids.add(str(qid))

                if first_reasoner is None:
                    first_reasoner = row
    except Exception as e:
        parse_error = repr(e)

    nearby = []
    for directory in (p.parent, p.parent.parent):
        for pattern in (
            "manifest.json",
            "predictions*.jsonl",
            "traces.jsonl",
            "*metrics*.json",
            "*report*.json"
        ):
            nearby.extend(str(x) for x in directory.glob(pattern))

    entry = {
        "model_calls": str(p),
        "role_counts": dict(counts),
        "reasoner_calls": reasoner_count,
        "reasoner_unique_qids": len(qids),
        "nearby_files": sorted(set(nearby)),
        "parse_error": parse_error,
        "first_record_schema": shape(first_record),
        "first_reasoner_schema": shape(first_reasoner)
    }
    inventory.append(entry)

    print("\nRUN:", p.parent)
    print("ROLE_COUNTS:", dict(counts))
    print("REASONER_CALLS:", reasoner_count)
    print("REASONER_UNIQUE_QIDS:", len(qids))
    print("NEARBY_FILES:", entry["nearby_files"])

    if parse_error:
        print("PARSE_ERROR:", parse_error)

print("\n=== 4. REASONER REPLAY CANDIDATES ===")

ranked = sorted(
    inventory,
    key=lambda x: (
        x["reasoner_unique_qids"],
        x["reasoner_calls"]
    ),
    reverse=True
)

for e in ranked[:5]:
    print(json.dumps(e, ensure_ascii=False, indent=2))

if not any(x["reasoner_calls"] for x in inventory):
    print(
        "NOTE: Reasoner role field not recognized or "
        "historical calls unavailable; do not fabricate inputs."
    )

print("\n=== 5. TEMPOMED SOURCE FILES ===")

code = R / "experiments/03_benchmark/tempomed"
if code.exists():
    for p in sorted(code.glob("*.py")):
        print(p)
    for p in sorted(code.rglob("model_ports.py"))[:15]:
        print("MODEL_PORTS:", p)

output = OUT / "inventory.json"
output.write_text(
    json.dumps(inventory, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\nOUTPUT:", output)
print("GPU_MODEL_LOADS=0")
print("GENERATION_CALLS=0")
print("RETRIEVAL_API_CALLS=0")
