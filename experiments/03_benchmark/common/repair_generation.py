#!/usr/bin/env python3
"""合作方异常修复版：明确输出要求、SetR新生成内容轻惩罚、独立长度预算。

--check/--prepare仅CPU。--execute须新批GPU批准，只重放40次失败模块调用，
不请求API、不继续QA、不读标签、不改原始结果、不计算新Benchmark成绩。
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import fcntl
import json
import math
import os
from pathlib import Path
import re
import sys
import tarfile
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from medical_conflict_rag.contracts import IdentityError, OutputFormatError
from medical_conflict_rag.data import fingerprint, read_rows
from medical_conflict_rag.generation import GenerationConfig, TransformersChatBackend

DEFAULT_CONFIG = "experiments/03_benchmark/common/partner_generation_repair.toml"
ROLES = ("setr", "extractor", "judge", "reasoner")
DATASETS = ("tempomed", "healthcontradict", "medevidence")
PROFILE = "strict_output_v1"


def local(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise IdentityError("修复入口路径必须在本工程内")
    return path


def guarded_messages(messages, role):
    """只追加system格式说明；题目、候选、原句、Gap和来源保持原样。不是JSON语法解码器。"""
    if ([m.get("role") for m in messages] != ["system", "user"]
            or any(type(m.get("content")) is not str for m in messages) or role not in ROLES):
        raise IdentityError("修复输入必须是已保存的单次system/user调用")
    result = deepcopy(messages)
    note = "\n\nSTRICT OUTPUT CONTRACT (strict_output_v1):\n"
    if role == "setr":
        match = re.match(r"I will provide you with (\d+) passages", messages[1]["content"])
        if match is None or not 1 <= int(match[1]) <= 20:
            raise IdentityError("不能确定本轮真实候选数量")
        count = int(match[1])
        example = "[1]" if count == 1 else "[1] [2]"
        note += (f"Only passage identifiers [1] through [{count}] are legal. A-E are answer options, "
                 "not passage identifiers. Preserve your selected document order and choose any number "
                 "of relevant passages. Keep Steps 1 and 2 brief (at most 200 words total); inspect "
                 "the candidates once and do not restart the analysis or copy the same table repeatedly. "
                 "Use the phrase 'Final Selection:' only ONCE, on the very last line. That line must "
                 "contain only '### Final Selection: ' followed by distinct legal numeric identifiers, "
                 f"for example {example}. If none is relevant, write '### Final Selection: []'. "
                 "Do not put explanations, punctuation, Markdown fences or further text after that line.")
    else:
        payload = json.loads(messages[1]["content"])
        note += "Return one valid JSON object only, with no Markdown, comments or text outside it. "
        if role == "extractor":
            ids = [row["id"] for row in payload["SENTENCES"]]
            if (any(type(i) is not int or i < 1 for i in ids) or len(ids) != len(set(ids))):
                raise IdentityError("原句编号不合法")
            allowed = (f"integers from 1 through {len(ids)}" if ids == list(range(1, len(ids) + 1))
                       else json.dumps(ids))
            note += ("The only key is evidence_global_ids. Its value is an array of distinct integer "
                     f"sentence IDs from this call: {allowed}. Return sentence IDs, not document IDs "
                     "or copied sentences. Do not invent IDs or mechanically list all IDs. "
                     "If no supplied sentence is useful, use {\"evidence_global_ids\": []}.")
        elif role == "judge":
            if not isinstance(payload.get("CONTEXT"), list):
                raise IdentityError("Judge输入缺少原证据列表")
            note += ("Use exactly sufficient and gap_items. sufficient must be a JSON boolean. "
                     "If sufficient is true, gap_items MUST be []. Each gap object must have category, "
                     "target, slot and description, all strings. category must be EXACTLY ONE of "
                     "bridge_entity, attribute, relation, evidence_span, other. Do not introduce categories "
                     "such as recommendation, action, risk_category or time_point; use other when none "
                     "of the specific categories fits, keeping the actual missing requirement in description. "
                     "Do not declare sufficient while listing unresolved gaps.")
        else:
            ids = [row["evidence_id"] for row in payload["EVIDENCE"]]
            if (any(type(i) is not str or re.fullmatch(r"E[1-9]\d*", i) is None for i in ids)
                    or len(ids) != len(set(ids))):
                raise IdentityError("本修复版回答必须使用原call-local证据编号")
            note += ("Keep the original task's allowed answer values. Always include answer and citation_ids; "
                     "keep a short explanation if the original task requests it. citation_ids must be an "
                     "array of distinct strings from this exact whitelist: " + json.dumps(ids) + ". "
                     "Candidate IDs, document IDs, PMID and XML positions are NOT citation IDs. "
                     "Never invent citations. If no evidence supports the answer, citation_ids may be [].")
    result[0]["content"] += note
    return result


class RepairChatBackend(TransformersChatBackend):
    """独立显式选择；旧TransformersChatBackend的默认行为不变。"""
    setr_repetition_penalty = 1.05

    def generate(self, messages, *, role, config):
        return super().generate(guarded_messages(messages, role), role=role, config=config)

    def generation_options(self, role, input_tokens):
        metadata = {"format_profile": PROFILE, "repetition_penalty": 1.0}
        if role != "setr":
            return {}, metadata
        penalty = self.setr_repetition_penalty
        if (type(penalty) not in (int, float) or not math.isfinite(penalty)
                or not 1.0 <= penalty <= 1.2):
            raise ValueError("SetR轻量重复惩罚必须在1.0—1.2内")
        metadata.update(repetition_penalty=penalty, repetition_scope="generated_tokens_only")
        if penalty == 1.0:
            return {}, metadata
        from transformers import RepetitionPenaltyLogitsProcessor
        processor = RepetitionPenaltyLogitsProcessor(float(penalty), prompt_ignore_length=input_tokens)
        return {"logits_processor": [processor]}, metadata


def budget_for(cfg, dataset, role):
    if dataset not in DATASETS or role not in ROLES:
        raise ValueError("未知数据集或角色")
    values = cfg["health_reasoner"] if dataset == "healthcontradict" and role == "reasoner" else cfg["budgets"][role]
    return GenerationConfig(**values)


def load_config(path):
    cfg = tomllib.loads(path.read_text())
    if (cfg["purpose"] != "partner_failed_call_engineering_repair" or cfg["profile"] != PROFILE
            or cfg["request_count"] != 40 or cfg["generation_batch_size"] != 1
            or cfg["compute_dtype"] != "bfloat16" or cfg["physical_gpus"] != [0, 1]
            or cfg["network_requests"] != 0 or cfg["repetition_scope"] != "generated_tokens_only"
            or cfg["runtime"]["training"] or cfg["runtime"]["automatic_retry"]
            or set(cfg["sources"]) != set(DATASETS)):
        raise ValueError("此入口只准备40次单卡固定失败调用，不运行完整QA/API或训练")
    p = cfg["setr_repetition_penalty"]
    if type(p) not in (int, float) or not math.isfinite(p) or not 1 <= p <= 1.2:
        raise ValueError("重复惩罚必须显式为1.0—1.2")
    for dataset in DATASETS:
        for role in ROLES:
            budget_for(cfg, dataset, role)
    return cfg


def scientific_config(cfg):
    return {key: value for key, value in cfg.items() if key != "runtime"}


def output_view(dataset, role, raw, messages):
    """复用各任务原有解析器；选择题与分类题不能共用答案枚举。"""
    import partner_suite as shared
    if dataset not in DATASETS or role not in ROLES:
        raise IdentityError("未知输出检查任务")
    if dataset == "tempomed":
        return shared.shared.replay.output_view(role, raw, messages)
    return shared.classification_view(dataset, role, raw, messages)


def select_failed_requests(cfg):
    requests, files = [], {}
    def record(path):
        files[str(path.relative_to(ROOT))] = fingerprint(path)
    for dataset in DATASETS:
        source = cfg["sources"][dataset]
        final_path = local(source["final"]) / "predictions.jsonl"
        record(final_path)
        rows = read_rows(final_path)
        if len({r["question_id"] for r in rows}) != len(rows):
            raise IdentityError("最终预测题号重复")
        invalid = {r["question_id"]: r for r in rows if r["stop_reason"].startswith("invalid_")}
        if len(invalid) != source["expected_invalid"]:
            raise IdentityError("无效题数量变化")
        locations, calls, traces = {}, {}, {}
        for relative in source["attempts"]:
            for folder in sorted(local(relative).glob("gpu*")):
                predictions = folder / "predictions.jsonl"
                record(predictions)
                for row in read_rows(predictions):
                    if invalid.get(row["question_id"]) == row:
                        locations[row["question_id"]] = folder
        if set(locations) != set(invalid):
            raise IdentityError("未定位到最终采用的原预测")
        for folder in set(locations.values()):
            for filename, target in (("model_calls.jsonl", calls), ("traces.jsonl", traces)):
                path = folder / filename
                record(path)
                with path.open() as stream:
                    for line_number, line in enumerate(stream, 1):
                        row = json.loads(line)
                        if locations.get(row["question_id"]) == folder:
                            target[row["question_id"]] = (row, str(path.relative_to(ROOT)), line_number)
        for qid, prediction in invalid.items():
            call, source_log, line_number = calls[qid]
            trace, trace_file, trace_line = traces[qid]
            if (prediction["stop_reason"] != "invalid_" + call["role"] + "_output"
                    or trace["stop_reason"] != prediction["stop_reason"] or call["do_sample"] is not False
                    or call["asset_id"] != ("setr_round3_epoch1" if call["role"] == "setr"
                                             else "qwen3_4b_instruct_2507")):
                raise IdentityError("预测、失败阶段与原始调用不一致")
            messages = guarded_messages(call["messages"], call["role"])
            requests.append({"dataset": dataset, "question_id": qid, "role": call["role"],
                "asset_id": call["asset_id"], "source_log": source_log, "source_line": line_number,
                "source_trace": trace_file, "source_trace_line": trace_line,
                "original_error": trace.get("format_error"), "original_messages": call["messages"],
                "guarded_messages": messages, "original_input_tokens": call["input_tokens"],
                "original_config": call["config"], "config": asdict(budget_for(cfg, dataset, call["role"]))})
    if len(requests) != cfg["request_count"]:
        raise IdentityError("不能改变40次失败调用的范围")
    return requests, files


def checked_requests(cfg):
    requests, files = select_failed_requests(cfg)
    # 只加载本地tokenizer检查原长度和新提示；不加载模型或初始化CUDA。
    local_cfg = tomllib.loads((ROOT / "configs/local.toml").read_text())
    from transformers import AutoTokenizer
    tokenizers = {}
    for request in requests:
        asset = request["asset_id"]
        if asset not in tokenizers:
            model_path = Path(local_cfg["models"][asset])
            if not model_path.is_absolute():
                model_path = ROOT / model_path
            metadata = json.loads((model_path / "config.json").read_text())
            tokenizers[asset] = (AutoTokenizer.from_pretrained(str(model_path), local_files_only=True,
                trust_remote_code=False), metadata["max_position_embeddings"])
        tokenizer, maximum = tokenizers[asset]
        def count(messages):
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            return len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        if count(request["original_messages"]) != request["original_input_tokens"]:
            raise IdentityError("原始消息与tokenizer长度不一致")
        n = count(request["guarded_messages"])
        budget = GenerationConfig(**request["config"])
        if n > budget.input_limit or n + budget.max_new_tokens > budget.context_limit or budget.context_limit > maximum:
            raise IdentityError("扩大一档后仍无法完整容纳本次请求")
        request["guarded_input_tokens"] = n
    for relative, expected in files.items():
        if fingerprint(local(relative)) != expected:
            raise IdentityError("准备期间原始记录改变")
    print("CPU输入检查通过：", dict(Counter(r["dataset"] for r in requests)), flush=True)
    for role in ROLES:
        group = [r for r in requests if r["role"] == role]
        print(role, "调用数", len(group), "新输入最长", max(r["guarded_input_tokens"] for r in group), flush=True)
    return requests, files


def prepare(config_path, *, write=False):
    cfg = load_config(config_path)
    requests, files = checked_requests(cfg)
    if not write:
        print("仅CPU检查；GPU尚未运行。")
        return
    output = local(cfg["planned_run"])
    if not output.is_relative_to(ROOT / "artifacts/runs/03_benchmark/common") or output.exists():
        raise FileExistsError("使用新的共用准备目录，不能覆盖旧批次")
    for path in [*ROOT.glob("src/medical_conflict_rag/*.py"),
                 *Path(__file__).parent.glob("*.py"),
                 *ROOT.glob("experiments/03_benchmark/tempomed/*.py"),
                 *ROOT.glob("experiments/03_benchmark/tempomed/partner_rag/*.py"),
                 *ROOT.glob("experiments/02_research/07_gap_selection/*.py"),
                 ROOT / "experiments/01_baseline/04_pipeline_qa/run_smoke.py",
                 ROOT / "scripts/watch_gpu.py", ROOT / "configs/local.toml",
                 ROOT / "configs/assets.toml"]:
        files[str(path.relative_to(ROOT))] = fingerprint(path)
    output.mkdir(parents=True)
    request_path = output / "requests.jsonl"
    with request_path.open("x") as stream:
        for request in requests:
            stream.write(json.dumps(request, ensure_ascii=False) + "\n")
    files[str(request_path.relative_to(ROOT))] = fingerprint(request_path)
    snapshot = output / "source_snapshot.tar.gz"
    with tarfile.open(snapshot, "x:gz") as archive:
        for relative in files:
            if relative.endswith(".py"):
                archive.add(local(relative), arcname=relative, recursive=False)
        archive.add(config_path, arcname=str(config_path.relative_to(ROOT)), recursive=False)
    files[str(snapshot.relative_to(ROOT))] = fingerprint(snapshot)
    manifest = {"stage": "prepared_gpu_not_started", "scientific_config": scientific_config(cfg),
                "files": files, "request_count": len(requests), "qa_accuracy": None,
                "note": "固定失败模块重放，不是完整QA评测；原始结果不变。"}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print("必要运行输入已准备：", output.relative_to(ROOT), "；未开始GPU/API。")


def wait_empty(watch, physical_gpu, run):
    """严格0MiB/0%/无计算进程，间隔30秒连续两次；只用于已批准执行。"""
    count, identity = 0, None
    while count < 2:
        if (run / "STOP").exists():
            raise RuntimeError("本批STOP，停止等卡")
        device = watch.read_snapshot((physical_gpu,))[physical_gpu]
        if identity is not None and device["uuid"] != identity:
            raise IdentityError("等待期间GPU身份变化")
        identity = device["uuid"]
        count = count + 1 if watch.is_idle(device, max_memory_mib=0) else 0
        print(f'[wait] GPU{physical_gpu} {device["used"]}MiB/{device["util"]}% '
              f'进程{len(device["pids"])} 连续空闲{count}/2', flush=True)
        if count < 2:
            time.sleep(30)


def execute(config_path, physical_gpu):
    # 复用原工程批准门控、空卡检查、模型身份检查及输出验证器。
    import partner_suite as shared
    cfg = load_config(config_path)
    if type(physical_gpu) is not int or physical_gpu not in cfg["physical_gpus"]:
        raise ValueError("执行时明确选择批准范围内的一张物理卡")
    run = local(cfg["planned_run"])
    shared.qa.baseline.shared.require_gpu_approval(cfg["runtime"], str(run.relative_to(ROOT)),
                                                  str(config_path.relative_to(ROOT)))
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(physical_gpu):
        raise IdentityError("需要显式绑定本批批准的物理GPU")
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["scientific_config"] != scientific_config(cfg):
        raise IdentityError("准备后实验设置变化；需新目录重新准备")
    shared.check_protected(manifest["files"])
    if (run / "status.json").exists():
        raise FileExistsError("已有运行状态，不自动重试")
    lock = (run / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run / "status.json").exists():
        raise FileExistsError("锁定后发现已有运行状态，不自动重试")
    requests = read_rows(run / "requests.jsonl")
    if len(requests) != cfg["request_count"]:
        raise IdentityError("运行请求数量变化")
    wait_empty(shared.shared.watch_gpu, physical_gpu, run)
    local_cfg = tomllib.loads((ROOT / "configs/local.toml").read_text())
    assets = tomllib.loads((ROOT / "configs/assets.toml").read_text())["models"]
    qwen, setr, certificate, setr_files = shared.qa.baseline.verify_assets(local_cfg, assets)
    wait_empty(shared.shared.watch_gpu, physical_gpu, run)
    shared.check_protected(manifest["files"])
    outputs = {}
    for dataset in DATASETS:
        path = ROOT / "artifacts/runs/03_benchmark" / dataset / run.name
        if path.exists():
            raise FileExistsError("不能覆盖已有Benchmark子目录")
        path.mkdir()
        outputs[dataset] = path
    status = {"state": "running", "stage": "load_models", "started_at": shared.shared.now(),
              "calls_completed": 0, "valid_calls": 0, "qa_accuracy": None, "pid": os.getpid(),
              "physical_gpu": physical_gpu}
    shared.qa.baseline.write_json(run / "status.json", status)
    manifest["execution"] = {"config": cfg, "physical_gpu": physical_gpu,
                             "qwen_identity": certificate, "setr_files": setr_files}
    shared.qa.baseline.write_json(run / "manifest.json", manifest)
    current = {}
    streams = {}
    backends = {}
    try:
        for dataset, path in outputs.items():
            streams[dataset] = (path / "model_calls.jsonl").open("x")
        def sink(record):
            raw = record.get("raw")
            view = ({"valid": False, "error": record.get("error_type")} if raw is None else
                    output_view(current["dataset"], record["role"],
                        shared.RawOutput(**raw), record["messages"]))
            row = {"dataset": current["dataset"], "question_id": current["question_id"],
                   "source_log": current["source_log"], "source_line": current["source_line"],
                   **record, "output_check": view, "qa_accuracy": None, "physical_gpu": physical_gpu}
            shared.shared.replay.append(streams[current["dataset"]], row)
            status["valid_calls"] += bool(view["valid"])
        backends = {asset: RepairChatBackend.from_local(path, asset_id=asset, model_type=kind,
            device="cuda:0", compute_dtype="bfloat16", call_sink=sink) for asset, path, kind in
            [("setr_round3_epoch1", setr, "llama"), ("qwen3_4b_instruct_2507", qwen, "qwen3")]}
        backends["setr_round3_epoch1"].setr_repetition_penalty = cfg["setr_repetition_penalty"]
        for request in requests:
            if (run / "STOP").exists():
                raise RuntimeError("本批STOP，不继续执行")
            current = request
            status["stage"] = request["dataset"] + ":" + request["role"]
            try:
                backends[request["asset_id"]].generate(request["original_messages"], role=request["role"],
                                                      config=GenerationConfig(**request["config"]))
            except OutputFormatError:
                pass  # 原始输入/输出已保留；不自动重试或修改编号。
            status["calls_completed"] += 1
            shared.qa.baseline.write_json(run / "status.json", status)
            print(f'[call] {status["calls_completed"]}/40 {request["dataset"]} {request["role"]} '
                  f'{request["question_id"]}', flush=True)
        shared.check_protected(manifest["files"])
        status.update(state="completed", stage="finished")
    except BaseException as exc:
        status.update(state="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if backends:
            cuda = next(iter(backends.values())).torch.cuda
            status["peak_allocated_bytes"] = cuda.max_memory_allocated("cuda:0")
            status["peak_reserved_bytes"] = cuda.max_memory_reserved("cuda:0")
        for stream in streams.values():
            stream.close()
        status["finished_at"] = shared.shared.now()
        shared.qa.baseline.write_json(run / "status.json", status)
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--physical-gpu", type=int, choices=[0, 1], help="仅GPU执行时指定")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    path = local(args.config)
    if args.execute:
        execute(path, args.physical_gpu)
    else:
        if args.physical_gpu is not None:
            parser.error("CPU准备不绑定GPU")
        prepare(path, write=args.prepare)


if __name__ == "__main__":
    main()
