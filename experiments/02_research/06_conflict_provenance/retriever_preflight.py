"""树/图复现共用CPU检查：只读既有输入，不导入上游或模型，不产生结果文件。"""
from __future__ import annotations

import argparse
import ast
import hashlib
from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.contracts import IdentityError
from medical_conflict_rag.data import fingerprint, load_inputs
from structure_contract import BackendUnit, ProvenanceAdapter, UnitHit

# 读取现有正式输入；不访问evaluation/labels.jsonl。
DATASETS = {
    "tempomed": ("artifacts/data/derived/tempomed/mcq_v1", 557, 35906, 721),
    "healthcontradict": ("artifacts/data/derived/healthcontradict/retrieved_v1", 1840, 12905, 81),
    "medevidence": ("artifacts/data/derived/medevidence/retrieved_v1", 329, 2709, 284),
}


def project_path(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise IdentityError("准备入口只读取本工程文件")
    return path


def read_config(path):
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    if config.get("status") != "cpu_preparation_only":
        raise IdentityError("这不是CPU准备配置")
    if config["execution"] != {
        "gpu_execution_approved": False, "api_execution_approved": False,
        "database_writes_approved": False, "training": False,
    }:
        raise IdentityError("本入口不接受GPU、API、数据库写入或训练批准")
    comparison = config["comparison"]
    if (comparison["judge"] != "frozen_prompt_only" or comparison["loop_strategy"] != "A"
            or comparison["max_turns"] != 4 or comparison["setr_candidate_limit"] != 20
            or comparison["canonical_original_text_required"] is not True
            or comparison["keep_source_version_identity"] is not True
            or comparison["generated_text_is_original_evidence"] is not False):
        raise IdentityError("准备清单偏离冻结对照或原文接口；需先审阅实验方案")
    for key in DATASETS:
        if not project_path(comparison["baseline_" + key]).is_file():
            raise IdentityError("缺少冻结Baseline配置：" + key)
    return config


def check_medgraph(config):
    registry = tomllib.loads(project_path(config["upstream_registry"]).read_text())
    source = registry["repositories"][config["upstream_key"]]
    if source["revision"] != config["upstream_revision"]:
        raise IdentityError("准备配置与上游登记版本不一致")
    checkout = project_path(source["checkout_path"])
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if revision != source["revision"]:
        raise IdentityError("MedGraph checkout版本变化")
    rows = subprocess.check_output(
        ["git", "-C", str(checkout), "ls-files", "--stage"], text=True).splitlines()
    files = syntax = 0
    for row in rows:
        metadata, relative = row.split("\t", 1)
        _, expected, _ = metadata.split()
        path = (checkout / relative).resolve()
        if not path.is_relative_to(checkout):
            raise IdentityError("上游文件超出独立checkout")
        if not path.exists():
            continue  # 固定sparse checkout有意未下载的资产。
        content = path.read_bytes()
        blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if blob != expected:
            raise IdentityError("MedGraph源码内容变化：" + relative)
        files += 1
        if path.suffix == ".py":
            ast.parse(content, filename=str(path))
            syntax += 1
    if not files or not syntax:
        raise IdentityError("上游checkout没有可检查的源码")
    print(f"MedGraph固定版本 {revision[:12]}；{files}份本地文件一致，{syntax}份Python语法通过")


def check_data(name, config):
    relative, document_count, chunk_count, question_count = DATASETS[name]
    inputs = project_path(relative) / "inputs"
    paths = [inputs / "corpus.jsonl", inputs / "questions.jsonl"]
    before = [fingerprint(path) for path in paths]
    corpus, questions = load_inputs(inputs)
    if name == "tempomed":
        questions = tuple(q for q in questions if q.question_id.endswith(":view:shuffle_1"))
    documents = {item.candidate.source.document_id for item in corpus.values()}
    if (len(documents), len(corpus), len(questions)) != (document_count, chunk_count, question_count):
        raise IdentityError("正式输入数量不一致：" + name)
    # 少量原文做ID/正文/来源往返；仅检查适配器，不伪装树/临床图或语义召回。
    originals = [item.candidate for item in list(corpus.values())[:2]]
    units = [BackendUnit(f"cpu_fixture:{i}", "original_passage", row.text,
                         (row.candidate_id,)) for i, row in enumerate(originals)]
    adapter = ProvenanceAdapter(config["backend"], "cpu_fixture_not_real_index", originals, units)
    hits, _ = adapter.recover([UnitHit(unit.unit_id, i + 1) for i, unit in enumerate(units)])
    for original, hit in zip(originals, hits, strict=True):
        if (original.candidate_id, original.text, original.source) != (
                hit.candidate.candidate_id, hit.candidate.text, hit.candidate.source):
            raise IdentityError("原文候选恢复不一致")
    if before != [fingerprint(path) for path in paths]:
        raise IdentityError("检查期间输入文件变化")
    print(f"{name}: {len(documents)}篇 / {len(corpus)}块 / {len(questions)}题；输入Schema与少量原文往返通过")


def main(default_config):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True,
                        help="只读检查；不建库、不调用模型、不写文件")
    parser.add_argument("--dataset", choices=["all", *DATASETS], default="all")
    args = parser.parse_args()
    config = read_config(default_config)
    print("模块:", config["backend"], "（CPU准备，不是可运行的检索后端）")
    if config["backend"] == "medgraphrag_pinned_source":
        check_medgraph(config)
    for name in DATASETS if args.dataset == "all" else [args.dataset]:
        check_data(name, config)
    print("后续步骤:", " → ".join(config["steps"]))
    print("待确定的模型/建库方案仍在pending_decisions；本次没有GPU、API、建库、训练或结果文件。")
