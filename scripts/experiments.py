#!/usr/bin/env python3
"""Read-only experiment catalog: purposes, configs, entrypoints and result dependencies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / "artifacts/runs/01_baseline/08_repository_organization/repository_organization_20261105_01/migration.json"
CLEANUP_HISTORY = ROOT / "artifacts/runs/01_baseline/08_repository_organization"


def catalog():
    result = {}
    for path in sorted((ROOT / "experiments").glob("*/*/experiment.toml")):
        item = tomllib.loads(path.read_text())
        if item["id"] in result:
            raise ValueError("Duplicate experiment ID")
        item["directory"] = str(path.parent.relative_to(ROOT))
        result[item["id"]] = item
    return result


def resolve_legacy(value):
    """Translate a historical project path without rewriting immutable run files."""
    path = Path(value)
    if path.is_absolute():
        value = str(path.relative_to(ROOT))
    if ".." in Path(value).parts:
        raise ValueError("Use a project-relative path without parent traversal")
    value = str(Path(value))
    layouts = [*CLEANUP_HISTORY.glob("benchmark_layout_*/migration.json"),
               *CLEANUP_HISTORY.glob("tests_layout_*/migration.json"),
               *CLEANUP_HISTORY.glob("tmux_layout_*/migration.json")]
    migrations = [MIGRATION, *sorted(layouts), ROOT / 'artifacts/data/layout.json']
    for migration in migrations:
        if not migration.exists():
            continue
        mapping = json.loads(migration.read_text())
        combined = {**mapping["file_moves"], **mapping["run_moves"]}
        for old, new in sorted(combined.items(), key=lambda pair: len(pair[0]), reverse=True):
            if value == old or value.startswith(old + "/"):
                value = new + value[len(old):]
                break
    # A removed script remains locatable in its verified cleanup backup.
    # Restore it to the original location before execution; __file__ may be used.
    if not (ROOT / value).exists():
        for path in sorted(CLEANUP_HISTORY.glob("experiment_cleanup_*/manifest.json"), reverse=True):
            for record in json.loads(path.read_text()).get("backups", []):
                if record.get("remove_from_workspace") and record["original_path"] == value:
                    backup = (ROOT / record["backup_path"]).resolve()
                    if not backup.is_relative_to(CLEANUP_HISTORY) or not backup.is_file():
                        raise ValueError("Removed-file backup is missing or outside cleanup history")
                    return str(backup.relative_to(ROOT))
    return value


def check_catalog(items):
    issues = []
    for key, item in items.items():
        expected = "artifacts/runs/" + key
        if item["results"] != expected:
            issues.append(key + ": result directory differs from experiment ID")
        for rel in item["entrypoints"] + item["shared_entrypoints"] + item["configs"]:
            p = (ROOT / rel).resolve()
            if not p.is_relative_to(ROOT) or not p.is_file():
                issues.append(key + ": missing/outside file " + rel)
        link = ROOT / item["directory"] / "results"
        if not link.is_symlink() or link.resolve() != ROOT / expected:
            issues.append(key + ": results link does not match canonical output directory")
        if set(item["depends_on"]) - set(items):
            issues.append(key + ": unknown dependency")
    return issues


def project_references(item):
    """Show global config references so an empty used_by list never implies safe deletion."""
    references = []
    prefixes = (item["results"], item["directory"])
    def visit(value, key):
        if isinstance(value, dict):
            for child, entry in value.items(): visit(entry, key + "." + child)
        elif isinstance(value, list):
            for index, entry in enumerate(value): visit(entry, key + f"[{index}]")
        elif isinstance(value, str) and any(value == prefix or value.startswith(prefix + "/") for prefix in prefixes):
            references.append(key)
    for path in sorted((ROOT / "configs").glob("*.toml")):
        if path.name != "local.toml":
            visit(tomllib.loads(path.read_text()), str(path.relative_to(ROOT)))
    return references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List stages and experiment purposes")
    show = sub.add_parser("show", help="Show files, runs and result dependencies")
    show.add_argument("experiment", help="Full ID or unique final folder name")
    resolve = sub.add_parser("resolve", help="Translate an old path in a historical record")
    resolve.add_argument("path")
    sub.add_parser("check", help="Check the catalog, configs, entrypoints and links; no models")
    args = parser.parse_args()
    if args.command == "resolve":
        print(resolve_legacy(args.path))
        return 0
    items = catalog()
    if args.command == "check":
        issues = check_catalog(items)
        print(json.dumps({"status": "passed" if not issues else "failed", "experiment_groups": len(items),
                          "issues": issues, "gpu_used": False, "model_weights_loaded": False}, ensure_ascii=False, indent=2))
        return bool(issues)
    if args.command == "list":
        for key, item in items.items():
            outputs = ROOT / item["results"]
            count = sum(p.is_dir() for p in outputs.iterdir()) if outputs.is_dir() else 0
            print(f"{key}  【{item['stage']}节】{item['title']}  ({count}次运行)")
        return 0
    matches = [key for key in items if key == args.experiment or key.rsplit("/", 1)[-1] == args.experiment]
    if len(matches) != 1:
        raise ValueError("Use a unique experiment ID from list")
    key = matches[0]
    item = dict(items[key])
    outputs = ROOT / item["results"]
    item["runs"] = [str(p.relative_to(ROOT)) for p in sorted(outputs.iterdir()) if p.is_dir()] if outputs.is_dir() else []
    item["used_by"] = [other for other, entry in items.items() if key in entry["depends_on"]]
    item["project_references"] = project_references(item)
    print(json.dumps(item, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
