"""G2 HotpotQA: isolated, authorized 2-question / 24-question execution."""
import argparse
import hashlib
import json
import os
import sys
import time
import tomllib
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "experiments/03_benchmark/common"),
    str(ROOT / "experiments/03_benchmark/tempomed"),
]

from g2_qa_adapter import (
    OLD_RUN, ExistingIndexSession, assemble_g2_qa, verify_existing_index
)
from s2g_partner_service import S2gRetriever, CandidateCatalog, collection_lock
from medical_conflict_rag.contracts import LoopConfig, IdentityError
from medical_conflict_rag.generation import TransformersChatBackend, generation_configs
import run_smoke as baseline

BASE = ROOT / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
PIPELINE = ROOT / "experiments/03_benchmark/tempomed/frozen_shuffle.toml"

def rows(path):
    return [json.loads(x) for x in path.open(encoding="utf-8")]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def now():
    return datetime.now(timezone.utc).isoformat()

def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["check", "smoke", "full"])
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--physical-gpu", type=int, choices=[0, 1])
    args = parser.parse_args()

    all_q = rows(BASE / "queries_24.jsonl")
    smoke = rows(BASE / "smoke_2_queries.jsonl")
    ids = [q["question_id"] for q in all_q]

    if (
        len(ids) != len(set(ids)) or len(ids) != 24
        or len(smoke) != 2 or any(q not in all_q for q in smoke)
        or sorted(q["question_type"] for q in smoke)
        != ["bridge", "comparison"]
    ):
        raise IdentityError("冻结题单不匹配")

    old = json.loads((OLD_RUN / "manifest.json").read_text())
    bound = old["binding"]
    bundle = Path(bound["bundle"])
    bundle_manifest = json.loads((bundle / "manifest.json").read_text())
    count = verify_existing_index(bound, bundle_manifest)

    frozen = tomllib.loads(PIPELINE.read_text())
    budgets = generation_configs(frozen["generation"])
    max_turns = frozen["loop"]["max_turns"]
    required_requests = (len(all_q) + len(smoke)) * max_turns

    print("旧索引有效分片:", count)
    print("题数: Smoke=2, Full=24")
    print("TopK=20; 最大轮数:", max_turns)
    print("两次独立执行的检索预算上限:", required_requests)
    print("角色预算:", {k: vars(v) for k, v in budgets.items()})

    if args.mode == "check":
        print("CPU CHECK PASS; API/GPU调用=0")
        return

    if args.approval is None or args.physical_gpu is None:
        raise ValueError("真实运行必须提供--approval及--physical-gpu")

    approval = json.loads(args.approval.read_text())
    if (
        approval.get("approved") is not True
        or approval.get("closed") is True
        or approval.get("binding") != bound
        or approval.get("operations") != ["retrieve"]
        or approval.get("approved_query_ids") != ids
        or approval.get("max_api_requests") != required_requests
    ):
        raise IdentityError("缺少明确批准的24题检索权限及总请求预算")

    if os.environ.get("PARTNER_RAG_BASE_URL") != bound["base_url"]:
        raise IdentityError("合作方地址未明确绑定")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu):
        raise IdentityError("物理GPU未明确绑定")

    if args.mode == "full":
        smoke_dir = BASE / "live_smoke_2"
        status_file = smoke_dir / "status.json"
        manifest_file = smoke_dir / "manifest.json"
        if not status_file.exists() or not manifest_file.exists():
            raise IdentityError("必须先完成2题Smoke")
        previous = json.loads(status_file.read_text())
        previous_manifest = json.loads(manifest_file.read_text())
        if (
            previous.get("state") != "completed"
            or previous.get("questions_completed") != 2
            or previous_manifest.get("approval_sha256") != digest(args.approval)
        ):
            raise IdentityError("Smoke未通过，或批准文件已改变")

    run = BASE / ("live_smoke_2" if args.mode == "smoke" else "live_full_24")
    if run.exists():
        raise FileExistsError("运行目录已存在，不自动覆盖或续跑")

    baseline.probe_gpu(args.physical_gpu)
    local = tomllib.loads((ROOT / "configs/local.toml").read_text())
    assets = tomllib.loads((ROOT / "configs/assets.toml").read_text())["models"]
    qwen_path, setr_path, _, _ = baseline.verify_assets(local, assets)
    selected = smoke if args.mode == "smoke" else all_q

    with collection_lock(bound):
        run.mkdir(parents=True, exist_ok=False)
        status = {
            "state": "running", "started_at": now(),
            "questions_completed": 0, "training": False,
            "automatic_retry": False
        }
        (run / "status.json").write_text(json.dumps(status, indent=2) + "\n")
        retriever = None

        try:
            session = ExistingIndexSession(
                bundle, bound["collection"], bound["base_url"],
                bound["embedding_model_requested"],
                BASE / "live_retrieval_ledger",
                approval=approval, execute=True
            )
            retriever = S2gRetriever(
                session, run / "retrieval", query_ids=ids,
                topk=20, max_requests=len(selected) * max_turns
            )

            save(run / "manifest.json", {
                "mode": args.mode,
                "dataset": "hotpotqa",
                "protocol": "G2 controlled extension, not official S2G",
                "question_ids": [q["question_id"] for q in selected],
                "gold_sent_to_models": False,
                "index_binding": bound,
                "model_paths": {"setr": str(setr_path), "qwen": str(qwen_path)},
                "loop": frozen["loop"],
                "budget": {k: vars(v) for k, v in budgets.items()},
                "source_metadata": "Wikipedia title adapter, not medical PMID catalog",
                "pipeline_sha256": digest(PIPELINE),
                "adapter_sha256": digest(Path(__file__).with_name("g2_qa_adapter.py")),
                "runner_sha256": digest(Path(__file__)),
                "approval_sha256": digest(args.approval),
                "queries_sha256": digest(BASE / "queries_24.jsonl"),
                "physical_gpu": args.physical_gpu,
                "created_at": now()
            })

            current = {"question_id": None}

            with (
                (run / "model_calls.jsonl").open("x") as calls,
                (run / "traces.jsonl").open("x") as traces,
                (run / "predictions.jsonl").open("x") as predictions
            ):
                def emit(stream, item):
                    stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                    stream.flush()

                def call_sink(item):
                    emit(calls, {"question_id": current["question_id"], **item})

                setr = TransformersChatBackend.from_local(
                    setr_path, asset_id="setr_round3_epoch1",
                    model_type="llama", device="cuda:0",
                    compute_dtype="bfloat16", call_sink=call_sink
                )
                qwen = TransformersChatBackend.from_local(
                    qwen_path, asset_id="qwen3_4b_instruct_2507",
                    model_type="qwen3", device="cuda:0",
                    compute_dtype="bfloat16", call_sink=call_sink
                )

                ports, pipeline = assemble_g2_qa(
                    retriever, setr, qwen, budgets,
                    CandidateCatalog(retriever.chunks)
                )

                for i, q in enumerate(selected, 1):
                    current["question_id"] = q["question_id"]
                    retriever.begin_question(q["question_id"], q["question"])
                    start = time.monotonic()

                    # Pipeline internally records recoverable model-output
                    # format errors. Other exceptions are critical and stop.
                    state = pipeline(
                        q["question_id"], q["question"],
                        LoopConfig(**frozen["loop"]), ports,
                        trace_sink=lambda x: emit(traces, x)
                    )
                    sample_error = None

                    answer = state.final_answer if state else None
                    emit(predictions, {
                        "question_id": q["question_id"],
                        "question": q["question"],
                        "answer": answer,
                        "sample_error": sample_error,
                        "stop_reason": state.stop_reason if state else "sample_processing_error",
                        "turns": len(state.traces) if state else None,
                        "elapsed_seconds": time.monotonic() - start
                    })

                    if args.mode == "smoke" and (sample_error or answer is None):
                        raise RuntimeError("Smoke出现无效结果，禁止启动24题")

                    status["questions_completed"] = i
                    (run / "status.json").write_text(
                        json.dumps(status, indent=2) + "\n"
                    )
                    print(
                        f"[question] {i}/{len(selected)} "
                        f"{q['question_id']}: {state.stop_reason}",
                        flush=True
                    )

            status["state"] = "completed"

        except BaseException as e:
            status["state"] = "failed"
            status["error_type"] = type(e).__name__
            status["error"] = str(e)
            raise

        finally:
            status["finished_at"] = now()
            (run / "status.json").write_text(
                json.dumps(status, indent=2) + "\n"
            )
            if retriever is not None:
                retriever.close()

if __name__ == "__main__":
    main()
