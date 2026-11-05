#!/usr/bin/env python3
"""Freeze all existing cpgQA inputs and separate unchanged labels; no models or GPU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from medical_conflict_rag.data import prepare_cpgqa, verify_prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New directory under artifacts/data/prepared")
    parser.add_argument("--verify", action="store_true", help="Verify an existing version without writing")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    parent = ROOT / "artifacts/data/prepared"
    if output == parent or not output.is_relative_to(parent):
        raise ValueError("Prepared output must stay below project artifacts/data/prepared")
    manifest = (verify_prepared(output) if args.verify
                else prepare_cpgqa(ROOT / "data/cpgqa/rag", output))
    assert "torch" not in sys.modules and "transformers" not in sys.modules
    print(json.dumps({"status": manifest["status"], "output": str(output.relative_to(ROOT)),
                      "counts": manifest["counts"], "pipeline_ready": False},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
