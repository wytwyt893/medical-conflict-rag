#!/usr/bin/env python3
"""32道异常题从第一轮完整补跑；CPU准备不联网/加载模型，执行需本批GPU/API批准。"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import sys
import tarfile
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).parent))
import repair_generation as repair
import partner_suite as shared
qa, online = shared.qa, shared.online
IdentityError = repair.IdentityError
DEFAULT_CONFIG = "experiments/03_benchmark/common/partner_repair_qa.toml"
COUNTS = {"tempomed": 18, "healthcontradict": 9, "medevidence": 5}
DATA = {"tempomed": "artifacts/data/derived/tempomed/mcq_v1",
        "healthcontradict": "artifacts/data/derived/healthcontradict/retrieved_v1",
        "medevidence": "artifacts/data/derived/medevidence/retrieved_v1"}


def load_config(path):
    cfg = tomllib.loads(path.read_text())
    expected = {"purpose": "partner_failed_questions_full_qa_repair", "question_count": 32,
        "physical_gpus": [0, 1], "generation_batch_size": 1, "compute_dtype": "bfloat16",
        "max_retrieve_requests": 128, "max_generation_calls": 416, "counts": COUNTS,
        "expected_base_url": "http://127.0.0.1:18191", "embedding_model": "qwen3-embedding-0.6B",
        "base_url_env": "PARTNER_RAG_BASE_URL", "timeout_seconds": 120}
    if any(cfg.get(k) != v for k, v in expected.items()) or (
            cfg["runtime"]["training"] or cfg["runtime"]["automatic_retry"]):
        raise ValueError("只允许既定32题完整QA、单卡batch1/4轮/Top20，无上传、训练或重试")
    return cfg, repair.load_config(repair.local(cfg["repair_profile"]))


def selected_requests(rows):
    """仅按原失败模块选32题，不读取正确答案；8次最终回答重放不重复运行。"""
    if len(rows) != 40 or len({(r["dataset"], r["question_id"]) for r in rows}) != 40:
        raise IdentityError("40次参考调用缺失或重复")
    chosen = [r for r in rows if r["role"] != "reasoner"]
    if dict(Counter(r["dataset"] for r in chosen)) != COUNTS:
        raise IdentityError("完整补跑题目不是原32题")
    return chosen


class BoundedRepairBackend(repair.RepairChatBackend):
    """在生成前检查全批调用上限；超出范围不调用模型。"""
    def generate(self, messages, *, role, config):
        self.before_generate()
        return super().generate(messages, role=role, config=config)


def dataset_inputs(dataset, requests, frozen):
    data = repair.local(DATA[dataset])
    manifest = json.loads((data / "manifest.json").read_text())
    if dataset == "tempomed":
        corpus, all_questions = qa.baseline.load_inputs(data / "inputs")
    else:
        corpus, all_questions = qa.task.runtime_inputs(data)
    known = {q.question_id: q for q in all_questions}
    ids = [r["question_id"] for r in requests if r["dataset"] == dataset]
    if len(set(ids)) != COUNTS[dataset] or not set(ids) <= set(known):
        raise IdentityError("补跑题号不属于固定模型输入")
    questions = [known[qid] for qid in ids]
    originals = [(r, repair.local(r["source_log"]).parent / "manifest.json")
                 for r in requests if r["dataset"] == dataset]
    configs, settings, grants = [], [], {}
    for request, path in originals:
        old = json.loads(path.read_text())["config"]; configs.append(old)
        setting = ({"bundle": old["bundle"], "collection": old["retriever"]["expected_collection"],
            "import_log": old["retriever"]["import_log"], "approval_file": old["retriever"]["approval_file"],
            "source_catalog": old["source_catalog"]} if dataset == "tempomed" else dict(old["partner"]))
        grant = setting.pop("approval_file")
        grants.setdefault(grant, []).append(request["question_id"])
        settings.append(setting)
    if any(s != settings[0] for s in settings):
        raise IdentityError("同一Benchmark的历史语料或集合不一致")
    setting = {**settings[0], "prior_approval_queries": grants,
               "source_manifests": sorted({str(p.relative_to(ROOT)) for _, p in originals})}
    package, _, catalog = online.load_catalog(repair.local(setting["bundle"]), setting["collection"], "full")
    if set(catalog) != set(corpus) or any(catalog[k] != corpus[k].candidate for k in corpus):
        raise IdentityError("合作方库与原语料ID/正文/来源不一致")
    if dataset == "tempomed":
        if any(q.question_id.endswith(":view:shuffle_1") is False for q in questions):
            raise IdentityError("TempoMed只补同一shuffle_1题面")
        source = repair.local(setting["source_catalog"])
        source_manifest = json.loads((source / "manifest.json").read_text())
        docfile = source / "sources/documents.jsonl"
        if repair.fingerprint(docfile) != source_manifest["outputs"]["sources/documents.jsonl"]:
            raise IdentityError("来源表变化")
        metadata = shared.shared.pipeline.SourceCatalog(repair.read_rows(docfile))
        # 在CPU准备时逐篇核对来源，并登记实际原文指纹，不等运行到一半才发现路径问题。
        for doc in metadata.documents:
            metadata.metadata(doc)
    else:
        metadata = qa.TextCatalog(corpus)
    for old in configs:
        if dataset == "tempomed":
            for key in ("loop", "source_metadata_mode", "setr_gap_mode", "extractor_gap_mode"):
                if old[key] != frozen[key]:
                    raise IdentityError("不能改变旧循环、完整Gap或来源策略")
        elif old["pipeline_config"] != "experiments/03_benchmark/tempomed/frozen_shuffle.toml":
            raise IdentityError("分类任务没有引用原冻结链路")
    return corpus, questions, metadata, setting, package, manifest


def approval_template(cfg, setting, package, questions):
    prior = []
    for path, ids in setting["prior_approval_queries"].items():
        old = json.loads(repair.local(path).read_text())
        online.client.require_operation(package, setting["collection"], cfg["expected_base_url"],
            cfg["embedding_model"], "retrieve", old)
        if not set(ids) <= set(old["approved_query_ids"]):
            raise IdentityError("补跑题号不在其原批次已测范围")
        prior.append(old)
    online.client.require_completed_import(repair.local(setting["import_log"]), package,
        setting["collection"], cfg["expected_base_url"], cfg["embedding_model"])
    ids = [q.question_id for q in questions]
    if set(ids) != {qid for group in setting["prior_approval_queries"].values() for qid in group}:
        raise IdentityError("本批API题单与原题映射不同")
    # 保留既有许可状态，仅等待本次检索批准，不伪称许可已重新确认。
    return {**prior[0], "approved": False, "approved_operations": ["retrieve"],
        "approved_query_ids": ids, "max_retrieve_requests": len(ids) * 4,
        "decision_reference": "32题完整问答补跑；本批GPU/API尚待明确参数确认",
        "planned_run": cfg["planned_run"], "prior_approval_files": list(setting["prior_approval_queries"])}


def assemble(dataset, frozen, retriever, setr, qwen, budgets, corpus, catalog, base_ports=None):
    roles_class = qa.baseline.task.McqRoles if dataset == "tempomed" else qa.ClassificationRoles
    args = [] if dataset == "tempomed" else [dataset]
    roles = roles_class(*args, qwen, {r: b for r, b in budgets.items() if r != "setr"},
        citation_id_mode="call_local", document_order_mode="per_turn")
    selector = qa.SetRSelector(setr, budgets["setr"])
    base = (online.OnlinePartnerPorts(retriever, selector, roles) if base_ports is None
            else base_ports(selector, roles))
    return qa.baseline.assemble_pipeline(frozen, base, corpus, catalog)


def prepare(config_path, write=False):
    cfg, profile = load_config(config_path)
    source = repair.local(cfg["source_run"])
    state = json.loads((source / "status.json").read_text())
    source_manifest = json.loads((source / "manifest.json").read_text())
    if state["state"] != "completed" or state["calls_completed"] != 40 or state["valid_calls"] != 40:
        raise IdentityError("模块修复参考批次未完整通过")
    if source_manifest["scientific_config"] != repair.scientific_config(profile):
        raise IdentityError("修复提示、惩罚或长度预算与已测40次不一致")
    requests = selected_requests(repair.read_rows(source / "requests.jsonl"))
    frozen_path = ROOT / "experiments/03_benchmark/tempomed/frozen_shuffle.toml"
    frozen = tomllib.loads(frozen_path.read_text())
    frozen_reference = ROOT / "artifacts/runs/03_benchmark/tempomed/frozen_shuffle_A_20261108_01/manifest.json"
    original = json.loads(frozen_reference.read_text())["config"]
    fields = ("baseline_version", "compute_dtype", "device", "retrieval", "loop", "generation",
              "setr_gap_mode", "extractor_gap_mode", "source_metadata_mode")
    if any(frozen[k] != original[k] for k in fields):
        raise IdentityError("原冻结循环、来源和Gap配置变化")
    if frozen["loop"]["strategy"] != "A" or frozen["loop"]["max_turns"] != 4 or frozen["loop"]["candidate_limit"] != 20:
        raise IdentityError("必须保留A策略、最多4轮、Top20")
    files = dict(source_manifest["files"])
    files[str(frozen_reference.relative_to(ROOT))] = repair.fingerprint(frozen_reference)
    for name in ("manifest.json", "status.json", "requests.jsonl"):
        path = source / name; files[str(path.relative_to(ROOT))] = repair.fingerprint(path)
    datasets = {}
    for dataset in repair.DATASETS:
        corpus, questions, catalog, setting, package, data_manifest = dataset_inputs(dataset, requests, frozen)
        approval = approval_template(cfg, setting, package, questions)
        data = repair.local(DATA[dataset])
        paths = [data / "manifest.json", data / "inputs/questions.jsonl", data / "inputs/corpus.jsonl",
            repair.local(setting["import_log"]),
            *[repair.local(p) for p in setting["prior_approval_queries"]],
            *[repair.local(p) for p in setting["source_manifests"]],
            *(source.parent.parent / dataset / source.name).glob("model_calls.jsonl")]
        bundle = repair.local(setting["bundle"])
        paths += [bundle / "windows/full" / n for n in ("manifest.json", "chunks.jsonl", "queries.jsonl")]
        paths += [bundle / package["linux_source_map"]["relative_to_bundle"]]
        if dataset == "tempomed":
            paths += [repair.local(setting["source_catalog"]) / n for n in ("manifest.json", "sources/documents.jsonl")]
            files.update(catalog.files)
        for path in paths: files[str(path.relative_to(ROOT))] = repair.fingerprint(path)
        expected = data_manifest["outputs"]
        for name in ("inputs/questions.jsonl", "inputs/corpus.jsonl"):
            if repair.fingerprint(data / name) != expected[name]:
                raise IdentityError("模型输入版本变化")
        datasets[dataset] = {"question_ids": [q.question_id for q in questions], "settings": setting,
            "api_approval": approval, "data": DATA[dataset], "count": len(questions),
            "budgets": {r: asdict(repair.budget_for(profile, dataset, r)) for r in repair.ROLES}}
        print(f'[CPU] {dataset}: {len(questions)}题从第一轮完整重跑，原语料{len(corpus)}块；最多{len(questions)*4}次检索', flush=True)
    for path in [config_path, repair.local(cfg["repair_profile"]), frozen_path,
                 *ROOT.glob("src/medical_conflict_rag/*.py"), *Path(__file__).parent.glob("*.py"),
                 *ROOT.glob("experiments/03_benchmark/tempomed/*.py"),
                 *ROOT.glob("experiments/03_benchmark/tempomed/partner_rag/*.py"),
                 *ROOT.glob("experiments/02_research/07_gap_selection/*.py"),
                 ROOT / "experiments/01_baseline/04_pipeline_qa/run_smoke.py",
                 ROOT / "scripts/watch_gpu.py"]:
        if path != config_path: files[str(path.relative_to(ROOT))] = repair.fingerprint(path)
    shared.check_protected(files)
    manifest = {"stage": "prepared_not_started", "config_scientific": repair.scientific_config(cfg),
        "datasets": datasets, "files": files, "frozen": frozen,
        "source_requests": [{k: r[k] for k in ("dataset", "question_id", "role", "source_log", "source_line")} for r in requests],
        "question_count": 32, "max_retrieve_requests": 128, "max_generation_calls": 416,
        "restart_from_turn": 1, "reuse_previous_retrieval_or_generations": False,
        "labels_parsed_during_preparation": False}
    if write:
        run = repair.local(cfg["planned_run"])
        if run.exists(): raise FileExistsError("准备使用新目录，不能覆盖旧结果")
        run.mkdir(parents=True)
        for dataset, part in datasets.items():
            path = run / (dataset + "_api_approval.json")
            qa.baseline.write_json(path, part["api_approval"])
            files[str(path.relative_to(ROOT))] = repair.fingerprint(path)
        snapshot = run / "source_snapshot.tar.gz"
        with tarfile.open(snapshot, "x:gz") as archive:
            for rel in files:
                if rel.endswith((".py", ".toml")) and not rel.endswith("configs/local.toml"):
                    archive.add(repair.local(rel), arcname=rel, recursive=False)
            archive.add(config_path, arcname=str(config_path.relative_to(ROOT)), recursive=False)
        files[str(snapshot.relative_to(ROOT))] = repair.fingerprint(snapshot)
        qa.baseline.write_json(run / "manifest.json", manifest)
        print('[prepared]', run.relative_to(ROOT), '；GPU/API批准仍false，未运行。', flush=True)
    return cfg, profile, manifest


def run_dataset(dataset, cfg, profile, parent, manifest, backends, status):
    requests = manifest["source_requests"]
    corpus, questions, catalog, setting, package, _ = dataset_inputs(dataset, requests, manifest["frozen"])
    part = manifest["datasets"][dataset]
    if [q.question_id for q in questions] != part["question_ids"]:
        raise IdentityError("运行题目身份变化")
    path = ROOT / "artifacts/runs/03_benchmark" / dataset / parent.name
    path.mkdir()
    retriever = online.PartnerRetriever(repair.local(setting["bundle"]), setting["collection"], path / "retrieval",
        scope="full", topk=20, timeout_seconds=120, max_requests=len(questions)*4,
        approval_file=parent / (dataset + "_api_approval.json"), import_log=repair.local(setting["import_log"]),
        embedding_model=cfg["embedding_model"])
    if retriever.base_url != cfg["expected_base_url"]:
        raise IdentityError("实际接口地址偏离批准的本机隧道")
    ports, pipeline = assemble(dataset, manifest["frozen"], retriever, backends["setr"], backends["qwen"],
        {r: repair.budget_for(profile, dataset, r) for r in repair.ROLES}, corpus, catalog)
    outputs, current, cache = [], {}, {}
    with ExitStack() as stack:
        streams = {n: stack.enter_context((path / (n + ".jsonl")).open("x"))
                   for n in ("model_calls", "traces", "predictions")}
        def sink(record):
            role = record["role"]
            row = {"question_id": current["question_id"], "pipeline_turn": ports.turn, **record}
            current["latest"][role] = row
            shared.shared.replay.append(streams["model_calls"], row)
            status["generation_calls"] += 1
            if status["generation_calls"] > 416: raise IdentityError("生成次数超出批准范围")
        def trace_sink(trace):
            for role in repair.ROLES:
                raw = trace.get(role + "_raw")
                latest = current["latest"].get(role)
                if latest and latest["pipeline_turn"] == trace["turn"] and latest.get("raw") == raw:
                    trace[role + "_messages"] = deepcopy(latest["messages"])
            if dataset == "tempomed": qa.baseline.save_trace(trace, corpus, cache, streams["traces"])
            else: qa.save_trace(trace, corpus, streams["traces"])
        def before_generate():
            if status["generation_calls"] >= cfg["max_generation_calls"]:
                raise IdentityError("生成次数达到批准上限，不再调用模型")
        for backend in backends.values():
            backend.call_sink = sink
            backend.before_generate = before_generate
        for q in questions:
            if (parent / "STOP").exists(): raise RuntimeError("本批STOP，不重试或追加任务")
            current.update(question_id=q.question_id, latest={})
            retriever.begin_question(q.question_id, q.question)
            status.update(stage=dataset, question_id=q.question_id)
            qa.baseline.write_json(parent / "status.json", status)
            started = time.monotonic(); sample_error = None
            try:
                state = pipeline(q.question_id, q.question, qa.LoopConfig(**manifest["frozen"]["loop"]), ports,
                                 trace_sink=trace_sink)
            except shared.shared.pipeline.ORDINARY_ERRORS as exc:
                state = None; sample_error = {"type": type(exc).__name__, "message": str(exc)}
            answer = state.final_answer if state else None
            raw = next((t["reasoner_raw"]["text"] for t in reversed(state.traces) if t.get("reasoner_raw")), None) if state else None
            row = {"question_id": q.question_id, "question": q.question, "answer": answer,
                "raw_output": raw if answer else None, "reasoner_raw_output": raw,
                "stop_reason": state.stop_reason if state else "sample_processing_error", "sample_error": sample_error,
                "turns": len(state.traces) if state else None, "elapsed_seconds": time.monotonic()-started,
                "final_evidence": [asdict(e) for e in state.memory.view()] if state else [],
                "document_selection_history": state.document_selection_history if state else [],
                "mode": "complete_question_engineering_repair", "restart_from_turn": 1,
                "clinical_support_verified": False}
            shared.shared.replay.append(streams["predictions"], row); outputs.append(row)
            status["questions_completed"] += 1
            status["retrieve_requests"] = sum(status["completed_api_counts"].values()) + retriever.calls
            qa.baseline.write_json(parent / "status.json", status)
            print(f'[question] {status["questions_completed"]}/32 {dataset} {q.question_id} '
                  f'stop={row["stop_reason"]} elapsed={row["elapsed_seconds"]:.1f}s', flush=True)
    status["completed_api_counts"][dataset] = retriever.calls
    return outputs


def choose_gpu(cfg, parent):
    """只读等待GPU0/1任一严格空闲；不操作其他进程。"""
    counts, identities = dict.fromkeys(cfg['physical_gpus'], 0), None
    while True:
        if (parent / 'STOP').exists(): raise RuntimeError('本批STOP，停止等卡')
        devices = shared.shared.watch_gpu.read_snapshot(cfg['physical_gpus'])
        current = {i: d['uuid'] for i, d in devices.items()}
        if identities is not None and current != identities:
            raise IdentityError('等待期间GPU身份变化')
        identities = current
        for i, device in devices.items():
            counts[i] = counts[i] + 1 if shared.shared.watch_gpu.is_idle(device, max_memory_mib=0) else 0
            print(f'[wait] GPU{i} {device["used"]}MiB/{device["util"]}% '
                  f'进程{len(device["pids"])} 连续空闲{counts[i]}/2', flush=True)
        ready = [i for i in cfg['physical_gpus'] if counts[i] >= 2]
        if ready: return ready[0]
        time.sleep(30)


def execute(config_path, physical_gpu=None):
    cfg, profile = load_config(config_path);parent = repair.local(cfg["planned_run"])
    qa.baseline.shared.require_gpu_approval(cfg["runtime"], cfg["planned_run"], str(config_path.relative_to(ROOT)))
    if cfg["runtime"]["api_execution_approved"] is not True:
        raise ValueError("本批32题真实检索尚未批准")
    if physical_gpu is not None and (physical_gpu not in cfg["physical_gpus"]
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(physical_gpu)):
        raise IdentityError("明确绑定获批物理GPU")
    if os.environ.get(cfg["base_url_env"], "").rstrip("/") != cfg["expected_base_url"]:
        raise IdentityError("只允许明确的本机SSH隧道，不回退到内网直连")
    manifest = json.loads((parent / "manifest.json").read_text())
    if manifest["config_scientific"] != repair.scientific_config(cfg):
        raise IdentityError("准备后配置发生变化")
    shared.check_protected(manifest["files"])
    lock = (parent / "run.lock").open("a");fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (parent / "status.json").exists(): raise FileExistsError("已有运行状态，不自动重启")
    # 先检查本批的明确授权；不能沿用此前批次的调用批准。
    for dataset, part in manifest["datasets"].items():
        package, _, _ = online.load_catalog(repair.local(part["settings"]["bundle"]), part["settings"]["collection"], "full")
        approval = json.loads((parent / (dataset + "_api_approval.json")).read_text())
        online.client.require_operation(package, part["settings"]["collection"], cfg["expected_base_url"],
            cfg["embedding_model"], "retrieve", approval)
        if approval["approved_query_ids"] != part["question_ids"] or approval["max_retrieve_requests"] != part["count"]*4:
            raise IdentityError("API批准题单或上限不一致")
    status = {"state": "running", "stage": "preflight", "pid": os.getpid(),
        "started_at": shared.shared.now(), "questions_completed": 0, "questions_total": 32,
        "generation_calls": 0, "retrieve_requests": 0, "completed_api_counts": {}, "physical_gpu": physical_gpu}
    qa.baseline.write_json(parent / "status.json", status)
    manifest["execution"] = {"config": cfg,
        "api_approvals": {d: json.loads((parent / (d + "_api_approval.json")).read_text()) for d in repair.DATASETS}}
    qa.baseline.write_json(parent / "manifest.json", manifest)
    backends, outputs = {}, {}
    try:
        # 只在真实执行已批准后探测一次health；断网立即停止，不先占显存。
        transport = online.client.Transport(cfg['expected_base_url'], parent / 'service_checks.jsonl', 15)
        if transport.request('GET', '/healthz').get('ready') is not True:
            raise RuntimeError('合作方服务未ready，停止本批，不重试')
        if physical_gpu is None:
            status['stage'] = 'waiting_gpu'; qa.baseline.write_json(parent / 'status.json', status)
            physical_gpu = choose_gpu(cfg, parent)
            os.environ['CUDA_VISIBLE_DEVICES'] = str(physical_gpu)
        status['physical_gpu'] = physical_gpu
        repair.wait_empty(shared.shared.watch_gpu, physical_gpu, parent)
        local = tomllib.loads((ROOT / "configs/local.toml").read_text())
        assets = tomllib.loads((ROOT / "configs/assets.toml").read_text())["models"]
        qwen_path, setr_path, certificate, setr_files = qa.baseline.verify_assets(local, assets)
        repair.wait_empty(shared.shared.watch_gpu, physical_gpu, parent)
        shared.check_protected(manifest["files"])
        status['stage'] = 'load_models'; qa.baseline.write_json(parent / 'status.json', status)
        manifest['execution'].update(qwen_identity=certificate, setr_files=setr_files, physical_gpu=physical_gpu)
        qa.baseline.write_json(parent / 'manifest.json', manifest)
        for role, path, asset, kind in [("setr", setr_path, "setr_round3_epoch1", "llama"),
                                      ("qwen", qwen_path, "qwen3_4b_instruct_2507", "qwen3")]:
            backends[role] = BoundedRepairBackend.from_local(path, asset_id=asset, model_type=kind,
                device="cuda:0", compute_dtype="bfloat16", call_sink=lambda _: None)
        backends["setr"].setr_repetition_penalty = profile["setr_repetition_penalty"]
        for dataset in repair.DATASETS:
            outputs[dataset] = run_dataset(dataset, cfg, profile, parent, manifest, backends, status)
        shared.check_protected(manifest["files"])
        # 所有32题调用结束后才解析标准答案；不生成额外供阅读的JSON总结。
        for dataset, predictions in outputs.items():
            data = repair.local(DATA[dataset]);labels_path = data / "evaluation/labels.jsonl"
            data_manifest = json.loads((data / "manifest.json").read_text())
            if repair.fingerprint(labels_path) != data_manifest["outputs"]["evaluation/labels.jsonl"]:
                raise IdentityError("评分标签版本变化")
            ids = {q["question_id"] for q in predictions}
            labels = [r for r in repair.read_rows(labels_path) if r["question_id"] in ids]
            score = (qa.baseline.task.score_rows(labels, predictions) if dataset == "tempomed"
                     else qa.task.score_answers(dataset, labels, predictions))
            print('[score]', dataset, json.dumps(score, ensure_ascii=False), flush=True)
        status.update(state="completed", stage="finished")
    except BaseException as exc:
        status.update(state="failed", error_type=type(exc).__name__, error=str(exc));raise
    finally:
        if backends:
            cuda = next(iter(backends.values())).torch.cuda
            status.update(peak_allocated_bytes=cuda.max_memory_allocated(0), peak_reserved_bytes=cuda.max_memory_reserved(0))
        status["finished_at"] = shared.shared.now()
        qa.baseline.write_json(parent / "status.json", status);lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--physical-gpu", type=int, choices=[0, 1])
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("check", "prepare", "execute"): modes.add_argument("--" + name, action="store_true")
    args = parser.parse_args();path = repair.local(args.config)
    if args.execute: execute(path, args.physical_gpu)
    else:
        if args.physical_gpu is not None: parser.error("CPU准备不绑定GPU")
        prepare(path, args.prepare)
