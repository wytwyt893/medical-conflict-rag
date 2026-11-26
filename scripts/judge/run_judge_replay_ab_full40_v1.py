#!/usr/bin/env python3
"""Historical Qwen3-4B Judge A/B smoke. No LoRA, no training."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from medical_conflict_rag.generation import TransformersChatBackend
from medical_conflict_rag.model_ports import GenerationConfig
from medical_conflict_rag.pipeline import parse_verdict
from medical_conflict_rag.s2g_judge import output_diagnostics

ROOT = Path("/data/wyt/medical_conflict_rag")
BASE = ROOT / (
    "artifacts/runs/02_research/"
    "extractor_validation_20261125_01"
)
INPUT = BASE / "judge_replay_inputs_ab_v2"
OUT = BASE / "judge_full40_ab_base_v1"

AUDIT = ROOT / (
    "artifacts/runs/02_research/"
    "18_extractor_failure_attribution/"
    "audit_20261120_01/"
    "extractor_failure_cases.jsonl"
)
MODEL = ROOT / (
    "artifacts/models/qwen3_4b_instruct_2507/"
    "modelscope_20261030_01"
)

SAMPLES = tuple(range(1, 41))
MODEL_ASSET = "qwen3_4b_instruct_2507"

PINNED = {
    "config.json":
        "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba",
    "tokenizer_config.json":
        "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3",
    "generation_config.json":
        "835fffe355c9438e7a25be099b3fccaa98350b83451f9fd2d99512e74f1ade48",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f if line.strip()
        ]


def save_once(path, obj):
    assert not path.exists(), f"Refusing overwrite: {path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            obj, ensure_ascii=False, indent=2, default=str
        ) + "\n",
        encoding="utf-8"
    )


def preflight():
    manifest = {
        x["sample_index"]: x
        for x in read_jsonl(
            BASE / "validation_manifest.jsonl"
        )
    }
    assert len(manifest) == 40

    historical = {}
    needed = {
        int(manifest[idx]["audit_line"])
        for idx in SAMPLES
    }

    with AUDIT.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if line_number in needed:
                historical[line_number] = json.loads(line)

    assert set(historical) == needed

    requests = {}
    history = {}

    for idx in SAMPLES:
        m = manifest[idx]
        rd = historical[int(m["audit_line"])]["rounds"][
            int(m["round_index_zero_based"])
        ]

        assert rd["evidence_view_policy"] == "accumulate"
        assert type(rd.get("judge_sufficient")) is bool, (
            f"Sample {idx}: historical sufficiency missing"
        )

        history[idx] = {
            "sufficient": rd["judge_sufficient"],
            "gap_items": rd.get("judge_gap_items"),
        }

        for variant in ("A", "B"):
            path = INPUT / variant / f"sample_{idx:02d}.json"
            request = load(path)

            assert request["role"] == "judge"
            assert request["question_id"] == m["question_id"]
            assert request["asset_id"] == MODEL_ASSET
            assert request["do_sample"] is False
            assert [
                x["role"] for x in request["messages"]
            ] == ["system", "user"]

            payload = json.loads(
                request["messages"][-1]["content"]
            )

            assert set(payload) == {
                "ORIGINAL QUESTION",
                "CONTEXT",
                "SOURCE_METADATA",
            }

            ids = [
                row["evidence_id"]
                for row in payload["CONTEXT"]
            ]
            assert len(ids) == len(set(ids))

            requests[(variant, idx)] = request

        a = requests[("A", idx)]
        b = requests[("B", idx)]

        for key in (
            "role", "question_id", "asset_id",
            "do_sample", "config"
        ):
            assert a[key] == b[key]

        assert a["messages"][0] == b["messages"][0]

        pa = json.loads(a["messages"][-1]["content"])
        pb = json.loads(b["messages"][-1]["content"])

        assert pa["ORIGINAL QUESTION"] == (
            pb["ORIGINAL QUESTION"]
        )

    assert requests[("A", 6)] == requests[("B", 6)]

    for name, expected in PINNED.items():
        path = MODEL / name
        assert path.is_file()
        actual = digest(path.read_bytes())
        assert actual == expected, f"Model asset changed: {name}"

    assert torch.cuda.is_available(), "CUDA unavailable"
    assert torch.cuda.get_device_capability(0)[0] >= 8

    assert not (
        OUT.exists() and any(OUT.iterdir())
    ), "Output directory not empty; refusing to overwrite"

    return requests, history


def extract_text(raw_dict):
    for key in (
        "text", "content", "output", "generated_text"
    ):
        value = raw_dict.get(key)
        if isinstance(value, str):
            return value
    return None


def main():
    requests, history = preflight()

    OUT.mkdir(parents=True, exist_ok=True)

    runtime = {
        "model": str(MODEL),
        "model_asset": MODEL_ASSET,
        "model_sha256": PINNED,
        "judge_variant": "original_qwen3_4b_instruct",
        "lora_loaded": False,
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
        "samples": list(SAMPLES),
        "historical_A_required": True,
        "request_files": {
            f"{v}_{i:02d}": digest(
                (
                    INPUT / v / f"sample_{i:02d}.json"
                ).read_bytes()
            )
            for v in ("A", "B")
            for i in SAMPLES
        },
    }
    save_once(OUT / "runtime.json", runtime)

    def call_sink(record):
        path = OUT / "backend_calls.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    record, ensure_ascii=False, default=str
                ) + "\n"
            )

    print("\n===== 加载原始 Qwen3-4B Judge =====", flush=True)

    backend = TransformersChatBackend.from_local(
        MODEL,
        asset_id=MODEL_ASSET,
        model_type="qwen3",
        device="cuda:0",
        compute_dtype="bfloat16",
        call_sink=call_sink,
    )

    print("模型加载完成。LoRA: None", flush=True)

    def run_one(variant, idx):
        request = requests[(variant, idx)]
        config = GenerationConfig(**request["config"])

        print(
            f"\n[{variant}] Sample {idx:02d} "
            f"max_new_tokens={config.max_new_tokens}",
            flush=True
        )

        with torch.inference_mode():
            raw = backend.generate(
                request["messages"],
                role="judge",
                config=config,
            )

        raw_dict = asdict(raw)
        diagnostics = output_diagnostics(raw)

        try:
            verdict = asdict(parse_verdict(raw))
            parse_error = None
        except Exception as exc:
            verdict = None
            parse_error = (
                f"{type(exc).__name__}: {exc}"
            )

        result = {
            "sample_index": idx,
            "variant": variant,
            "question_id": request["question_id"],
            "request_sha256": digest(
                json.dumps(
                    request,
                    ensure_ascii=False,
                    sort_keys=True,
                ).encode("utf-8")
            ),
            "raw": raw_dict,
            "diagnostics": diagnostics,
            "verdict": verdict,
            "parse_error": parse_error,
            "historical_A": history[idx],
        }

        save_once(
            OUT / "results" / variant /
            f"sample_{idx:02d}.json",
            result
        )

        if verdict is None:
            raise RuntimeError(
                f"{variant} Sample {idx}: Judge output "
                "not parseable; raw output saved"
            )

        print(
            f"  sufficient={verdict['sufficient']} "
            f"gaps={len(verdict['gap_items'])} "
            f"pipeline_parseable="
            f"{diagnostics['pipeline_parseable']}",
            flush=True
        )

        return result

    # Phase 1: reproduce historical Judge A.
    print("\n===== PHASE 1: 历史 A 回放 =====", flush=True)
    a_results = {}
    mismatches = []

    for idx in SAMPLES:
        result = run_one("A", idx)
        a_results[idx] = result

        current = result["verdict"]["sufficient"]
        original = history[idx]["sufficient"]

        match = current == original
        print(
            f"  historical={original}, "
            f"replayed={current}, match={match}",
            flush=True
        )

        gap_match = (
            result["verdict"]["gap_items"]
            == history[idx]["gap_items"]
        )
        print(
            f"  historical_gap_exact={gap_match}",
            flush=True
        )

        if not (match and gap_match):
            mismatches.append(idx)

    if mismatches:
        report = {
            "status": "STOP_A_BASELINE_MISMATCH",
            "mismatch_samples": mismatches,
            "B_executed": False,
        }
        save_once(OUT / "report.json", report)
        print(
            "\n[STOP] A 与历史 sufficient 不一致:",
            mismatches,
            "\nB 未执行。先调查模型环境或历史调用差异。",
            flush=True
        )
        return

    # Phase 2: change only current-round Extractor evidence.
    print("\n===== PHASE 2: Document-wise B =====", flush=True)
    b_results = {}
    comparisons = []

    for idx in SAMPLES:
        b = run_one("B", idx)
        b_results[idx] = b

        a_verdict = a_results[idx]["verdict"]
        b_verdict = b["verdict"]

        comparison = {
            "sample_index": idx,
            "A_sufficient": a_verdict["sufficient"],
            "B_sufficient": b_verdict["sufficient"],
            "A_gap_items": a_verdict["gap_items"],
            "B_gap_items": b_verdict["gap_items"],
            "sufficiency_changed": (
                a_verdict["sufficient"]
                != b_verdict["sufficient"]
            ),
            "gap_items_changed": (
                a_verdict["gap_items"]
                != b_verdict["gap_items"]
            ),
        }

        if idx == 6:
            same_verdict = a_verdict == b_verdict
            a_text = extract_text(a_results[idx]["raw"])
            b_text = extract_text(b["raw"])

            comparison["negative_control_same_verdict"] = (
                same_verdict
            )
            comparison["negative_control_same_text"] = (
                a_text == b_text
                if a_text is not None and b_text is not None
                else None
            )

        comparisons.append(comparison)

        print(
            f"  A={a_verdict['sufficient']} "
            f"B={b_verdict['sufficient']} "
            f"flip={comparison['sufficiency_changed']}",
            flush=True
        )

    report = {
        "status": "SMOKE_COMPLETE",
        "judge": MODEL_ASSET,
        "lora": False,
        "A_historical_sufficiency_reproduced": True,
        "A_historical_gap_items_exact": True,
        "A_B_comparisons": comparisons,
        "note": (
            "Sufficiency changes are not automatically "
            "evidence-quality or answer-accuracy improvements."
        ),
    }
    save_once(OUT / "report.json", report)

    print("\n===== Smoke 汇总 =====")
    print("A 历史判断及 Gap 对齐: 40/40")
    print(
        "B 充分性变化:",
        sum(x["sufficiency_changed"] for x in comparisons),
        "/40"
    )
    print(
        "B Gap 变化:",
        sum(x["gap_items_changed"] for x in comparisons),
        "/40"
    )
    negative = next(
        x for x in comparisons
        if x["sample_index"] == 6
    )
    print(
        "Sample 06 负对照:",
        negative["negative_control_same_verdict"],
        "原始输出文本一致:",
        negative["negative_control_same_text"],
    )
    print("完整报告:", OUT / "report.json")


if __name__ == "__main__":
    main()
