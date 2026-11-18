#!/usr/bin/env python3
"""MedGraphRAG复现与适配的CPU准备入口；目前仅支持--check。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/02_research/06_conflict_provenance"))
from retriever_preflight import main

if __name__ == "__main__":
    main(Path(__file__).with_name("reproduction.toml"))
