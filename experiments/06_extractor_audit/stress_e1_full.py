import json
import sys
import time
from pathlib import Path
from collections import Counter
from statistics import mean

import run_e1_reasoner_pilot50 as base

P = base.P
G = base.G
O = P / "stress_full_v1"

def prepare():
    O.mkdir(parents=True, exist_ok=False)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(base.M),
        local_files_only=True,
        trust_remote_code=False
    )

    def length(row):
        prompt = tok.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=True
        )
        return len(tok(
            prompt,
            add_special_tokens=False,
            truncation=False
        )["input_ids"])

    ext = list(base.readl(
        P/"docwise_inputs.jsonl"
    ))

    rea = [
        x for x in base.readl(
            base.O/"e1_inputs.jsonl"
        )
        if not x["over_budget"]
    ]

    assert len(ext) == 466
    assert len(rea) == 49

    workers = [[], []]

    def sample(rows, role, regular, heavy):
        ordered = sorted(
            rows, key=length
        )

        indices = [
            int((i+0.5)*len(ordered)/regular)
            for i in range(regular)
        ]

        selected = set(indices)

        longest = [
            i for i in reversed(range(len(ordered)))
            if i not in selected
        ][:heavy]

        for kind, seq in (
            ("regular", indices),
            ("heavy", longest)
        ):
            for j, i in enumerate(seq):
                row = ordered[i]
                workers[j % 2].append({
                    "role": role,
                    "kind": kind,
                    "input_tokens": length(row),
                    "messages": row["messages"]
                })

    sample(ext, "extractor", 48, 8)
    sample(rea, "reasoner", 16, 4)

    # Count full historical replay workload.
    eligible = set()

    for shard in ("gpu0", "gpu1"):
        for x in base.readl(
            G/shard/"model_calls.jsonl"
        ):
            if x.get("role") == "reasoner":
                eligible.add(x["question_id"])

    pilot_ids = {
        x["question_id"]
        for x in base.readl(
            P/"e0_reasoner_inputs.jsonl"
        )
    }

    assert len(eligible) == 705
    assert len(pilot_ids) == 50
    assert pilot_ids <= eligible

    counts = Counter()

    for shard in ("gpu0", "gpu1"):
        for x in base.readl(
            G/shard/"model_calls.jsonl"
        ):
            if x.get("role") != "extractor":
                continue

            q = x["question_id"]

            payload = json.loads(
                x["messages"][1]["content"]
            )

            chunks = {
                r["candidate_id"]
                for r in payload["SENTENCES"]
            }

            counts["all_chunk_calls"] += len(chunks)

            if q in eligible:
                counts["eligible_chunk_calls"] += len(chunks)

                if q not in pilot_ids:
                    counts["remaining_chunk_calls"] += len(chunks)
                else:
                    counts["pilot_chunk_calls"] += len(chunks)

    assert counts["pilot_chunk_calls"] == 466

    summary = {
        **dict(counts),
        "full_questions": 721,
        "replayable_questions": len(eligible),
        "reuse_pilot_questions": len(pilot_ids),
        "remaining_reasoner_calls": len(
            eligible-pilot_ids
        ),
        "no_historical_reasoner_call": 721-len(eligible)
    }

    for i, rows in enumerate(workers):
        assert len(rows) == 38
        base.writel(O/f"inputs_gpu{i}.jsonl", rows)

    base.dump(O/"workload.json", summary)

    print(json.dumps(summary, indent=2))
    print("PREPARE_STRESS=PASS", flush=True)


def run(gpu):
    import torch

    ns, gm = base.setup()
    assert torch.cuda.device_count() == 1

    budgets = ns["generation_configs"](
        gm["config"]["generation"]
    )

    rows = list(base.readl(
        O/f"inputs_gpu{gpu}.jsonl"
    ))

    output = O/f"results_gpu{gpu}.jsonl"
    assert not output.exists()

    t0 = time.perf_counter()

    backend = ns["TransformersChatBackend"].from_local(
        base.M,
        asset_id="qwen3_4b_instruct_2507",
        model_type="qwen3",
        device="cuda:0",
        compute_dtype="bfloat16",
        call_sink=lambda x: None
    )

    torch.cuda.synchronize()
    load_seconds = time.perf_counter()-t0

    torch.cuda.reset_peak_memory_stats()

    for n, row in enumerate(rows, 1):
        torch.cuda.synchronize()
        start = time.perf_counter()

        raw = None
        error = None

        try:
            raw = backend.generate(
                row["messages"],
                role=row["role"],
                config=budgets[row["role"]]
            )
        except ns["OutputFormatError"] as e:
            error = str(e)

        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start

        result = {
            "gpu": gpu,
            "role": row["role"],
            "kind": row["kind"],
            "input_tokens": row["input_tokens"],
            "seconds": elapsed,
            "error": error,
            "finish_reason": (
                raw.finish_reason if raw else None
            )
        }

        base.append(output, result)

        print(
            f"GPU{gpu} [{n}/{len(rows)}] "
            f"{row['role']} {row['kind']} "
            f"tokens={row['input_tokens']} "
            f"time={elapsed:.3f}s",
            flush=True
        )

    base.dump(
        O/f"status_gpu{gpu}.json",
        {
            "completed": len(rows),
            "load_seconds": load_seconds,
            "wall_seconds": time.perf_counter()-t0,
            "peak_reserved_gib":
                torch.cuda.max_memory_reserved()/2**30
        }
    )

    print(f"GPU{gpu}_STRESS=PASS", flush=True)


def estimate():
    work = base.load(O/"workload.json")
    rates = {}
    loads = []

    for gpu in (0, 1):
        rows = list(base.readl(
            O/f"results_gpu{gpu}.jsonl"
        ))

        status = base.load(
            O/f"status_gpu{gpu}.json"
        )

        assert len(rows) == status["completed"] == 38
        assert not any(r["error"] for r in rows)

        loads.append(status["load_seconds"])
        rates[gpu] = {}

        print(f"\n=== GPU{gpu} ===")
        print(json.dumps(status, indent=2))

        for role in ("extractor", "reasoner"):
            for kind in ("regular", "heavy"):
                times = [
                    r["seconds"] for r in rows
                    if r["role"] == role
                    and r["kind"] == kind
                ]

                print(
                    role, kind,
                    "n=", len(times),
                    "mean_s=", round(mean(times), 4),
                    "max_s=", round(max(times), 4)
                )

                if kind == "regular":
                    rates[gpu][role] = mean(times)

    # Independent model replicas, balanced workload.
    # Use slower worker's average as conservative estimate.
    ext_s = max(
        r["extractor"] for r in rates.values()
    )
    rea_s = max(
        r["reasoner"] for r in rates.values()
    )

    ext_total = (
        work["remaining_chunk_calls"] * ext_s / 2
    )

    rea_total = (
        work["remaining_reasoner_calls"] * rea_s / 2
    )

    # Planning allowance, not a measured guarantee.
    # 15% runtime headroom + 5 minutes for CPU/I/O.
    total = (
        (ext_total + rea_total)*1.15
        + 2*max(loads)
        + 300
    )

    summary = {
        **work,
        "extractor_mean_s_conservative": ext_s,
        "reasoner_mean_s_conservative": rea_s,
        "extractor_minutes": ext_total/60,
        "reasoner_minutes": rea_total/60,
        "runtime_headroom_pct": 15,
        "cpu_io_allowance_minutes": 5,
        "estimated_total_minutes": total/60,
        "under_one_hour": total <= 3600
    }

    base.dump(O/"estimate.json", summary)

    print("\n=== FULL RUN ESTIMATE ===")
    print(json.dumps(summary, indent=2))

    print(
        "FULL_RUN_RECOMMENDED"
        if total <= 3600
        else "FULL_RUN_EXCEEDS_ONE_HOUR"
    )


if __name__ == "__main__":
    mode = sys.argv[1]

    if mode == "prepare":
        prepare()
    elif mode == "run":
        run(int(sys.argv[2]))
    elif mode == "estimate":
        estimate()
