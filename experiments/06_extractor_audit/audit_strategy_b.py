import json
import tomllib
from pathlib import Path
from collections import Counter

ROOT = Path.cwd()
RUNS = ROOT / "artifacts/runs"

stats = Counter()
findings = []

def inspect(obj, location="$"):
    hits = []

    if isinstance(obj, dict):
        for k, v in obj.items():
            pos = f"{location}.{k}"

            if k == "strategy" and v == "B":
                hits.append((pos, "strategy=B"))

            if (
                k == "evidence_view_policy"
                and v == "current_extraction"
            ):
                hits.append(
                    (pos, "current_extraction")
                )

            if isinstance(v, (dict, list)):
                hits.extend(inspect(v, pos))

    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                hits.extend(
                    inspect(v, f"{location}[{i}]")
                )

    return hits

def report(kind, path, counts):
    stats[kind + "_flagged"] += 1

    row = {
        "type": kind,
        "path": str(path.relative_to(ROOT)),
        "matches": dict(counts)
    }

    findings.append(row)

    print(f"\n[{kind}] {row['path']}")
    for k, v in counts.items():
        print(f"  {k}: {v}")

print("=== 1. HISTORICAL MANIFESTS ===")

for p in sorted(RUNS.rglob("manifest.json")):
    stats["manifests_scanned"] += 1

    try:
        obj = json.loads(p.read_text())
        hits = inspect(obj)

        if hits:
            report(
                "MANIFEST", p,
                Counter(
                    f"{k}: {v}" for k, v in hits
                )
            )
    except Exception as e:
        stats["read_errors"] += 1
        print("READ_ERROR:", p, repr(e))

print("\n=== 2. HISTORICAL TRACES ===")

for p in sorted(RUNS.rglob("traces.jsonl")):
    stats["trace_files_scanned"] += 1

    hits = Counter()
    affected_questions = set()

    try:
        with p.open() as f:
            for line in f:
                if not line.strip():
                    continue

                r = json.loads(line)
                stats["trace_rows_scanned"] += 1

                cfg = r.get("config") or {}
                policy = r.get("evidence_view_policy")
                strategy = cfg.get(
                    "strategy", r.get("strategy")
                )

                if strategy == "B":
                    hits["strategy=B turns"] += 1

                if policy == "current_extraction":
                    hits["current_extraction turns"] += 1

                if (
                    strategy == "A"
                    and policy == "current_extraction"
                ):
                    hits["A_POLICY_CONTRADICTION"] += 1

                if (
                    strategy == "B"
                    or policy == "current_extraction"
                ):
                    affected_questions.add(
                        r.get("question_id")
                    )

        if hits:
            affected_questions.discard(None)
            hits["affected_questions"] = len(
                affected_questions
            )
            report("TRACE", p, hits)

    except Exception as e:
        stats["read_errors"] += 1
        print("READ_ERROR:", p, repr(e))

print("\n=== 3. EXISTING TOML CONFIGS ===")

for folder in ("configs", "experiments"):
    base = ROOT / folder

    for p in sorted(base.rglob("*.toml")):
        stats["toml_scanned"] += 1

        try:
            obj = tomllib.loads(p.read_text())
            hits = inspect(obj)

            if hits:
                report(
                    "CONFIG", p,
                    Counter(
                        f"{k}: {v}"
                        for k, v in hits
                    )
                )

        except Exception as e:
            stats["read_errors"] += 1
            print("READ_ERROR:", p, repr(e))

out = ROOT / (
    "artifacts/ablation_audits/"
    "strategy_b_audit_v1.json"
)

out.parent.mkdir(parents=True, exist_ok=True)

result = {
    "summary": dict(stats),
    "flagged_files": len(findings),
    "findings": findings
}

out.write_text(
    json.dumps(result, indent=2, ensure_ascii=False)
)

print("\n=== SUMMARY ===")
print(json.dumps(dict(stats), indent=2))
print("FLAGGED_FILES:", len(findings))
print("OUTPUT:", out)
print("AUDIT_FINISHED")
