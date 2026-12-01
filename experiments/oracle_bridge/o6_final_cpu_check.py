#!/usr/bin/env python3
"""Consolidated O6 CPU acceptance test. NEVER loads models or uses APIs."""
import ast
import copy
import dataclasses
import hashlib
import json
import re
import sys
import traceback
from pathlib import Path
from datetime import datetime, timezone

R = Path("/data/wyt/medical_conflict_rag")
E = R / "experiments/oracle_bridge"
A = R / "artifacts/oracle_audits"
sys.path[:0] = [
    str(R / "src"),
    str(E),
    str(R / "experiments/03_benchmark/tempomed"),
    str(R / "experiments/03_benchmark/hotpotqa"),
]

results = {}
failures = []
changes = []

def check(name, fn):
    try:
        detail = fn()
        results[name] = {"status": "PASS", "detail": detail}
        print(f"[PASS] {name}", flush=True)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        results[name] = {"status": "FAIL", "error": msg}
        failures.append(name)
        print(f"[FAIL] {name}: {msg}", flush=True)

def require(condition, message):
    if not condition:
        raise AssertionError(message)

# --------------------------------------------------
# 1. Repair the known incorrect import only.
# --------------------------------------------------

runner_path = E / "o6_live_runner.py"

def repair_known_import():
    s = runner_path.read_text(encoding="utf-8")
    pattern = (
        r"(?m)^    from medical_conflict_rag\.contracts import "
        r"\(\s*\n\s*GenerationConfig\s*\n\s*\)"
    )
    replacement = (
        "    from medical_conflict_rag.model_ports "
        "import GenerationConfig"
    )

    updated, n = re.subn(pattern, replacement, s)

    if n == 1:
        ast.parse(updated)
        runner_path.write_text(updated, encoding="utf-8")
        changes.append("GenerationConfig import corrected")
    elif n == 0:
        require(
            replacement in s,
            "Unexpected GenerationConfig import; inspect manually"
        )
    else:
        raise AssertionError("Multiple import anchors found")

    return changes or ["Import already corrected"]

check("known_import_fix", repair_known_import)

# --------------------------------------------------
# 2. Load existing CPU-only project infrastructure.
# --------------------------------------------------

context = {}

def load_environment():
    from medical_conflict_rag.model_ports import (
        GenerationConfig, QwenRoles
    )
    from medical_conflict_rag.contracts import RawOutput
    from source_context import SourceContextBackend
    from g2_qa_adapter import WikiSourceCatalog
    from run_gap_selection import ADAPTER
    from medical_conflict_rag import pipeline_oracle_bridge
    from o6_replay_guards import (
        ReplayLedger, FrozenRetrieval,
        GenerationGate, ReplayBlocked
    )
    import o6_live_runner as runner

    context.update(locals())
    require(
        sys.version_info >= (3, 11),
        "Expected original Python 3.11 environment"
    )
    return {
        "python": sys.executable,
        "version": sys.version.split()[0],
    }

check("environment_and_imports", load_environment)

def get(name):
    return context[name]

# --------------------------------------------------
# 3. Frozen artifacts and configuration.
# --------------------------------------------------

def frozen_preflight():
    r = get("runner")
    data = r.preflight()
    context["data"] = data

    ledger, cache, rows, bydoc, plans, shadows, manifest, qs, report = data

    require(report["status"] == "DRY_RUN_PASS", "Dry-run failed")
    require(len(plans) == 2, "Wrong target count")
    require(
        sum(len(x["oracle_additions"]) for x in plans.values()) == 3,
        "Expected exactly 3 frozen additions"
    )
    require(
        report["retrievals_checked"] == 4,
        "Historical prefix retrieval count mismatch"
    )

    return {
        "questions": len(plans),
        "oracle_sentences": 3,
        "prefix_retrievals": 4,
        "trace_sha256": report["trace_sha256"],
    }

if "environment_and_imports" not in failures:
    check("frozen_preflight", frozen_preflight)

# --------------------------------------------------
# 4. Generation budgets and future-round interfaces.
# --------------------------------------------------

def generation_budgets():
    r = get("runner")
    GenerationConfig = get("GenerationConfig")
    data = context["data"]
    manifest = data[6]

    budgets = {
        key: GenerationConfig(**value)
        for key, value in manifest["budget"].items()
    }

    require(
        set(("setr", "extractor", "judge", "reasoner"))
        <= set(budgets),
        "Missing role budgets"
    )

    context["budgets"] = budgets
    return manifest["budget"]

def future_interfaces():
    QwenRoles = get("QwenRoles")
    r = get("runner")

    require(callable(getattr(QwenRoles, "split", None)),
            "QwenRoles.split missing")
    require(callable(getattr(QwenRoles, "judge", None)),
            "QwenRoles.judge missing")
    require(callable(getattr(QwenRoles, "answer", None)),
            "QwenRoles.answer missing")
    require(callable(getattr(r.MixedPorts, "split", None)),
            "MixedPorts.split missing")

    return "Original split/judge/answer methods available"

if "frozen_preflight" not in failures and "frozen_preflight" in results:
    check("generation_budgets", generation_budgets)
    check("future_round_interfaces", future_interfaces)

# --------------------------------------------------
# 5. Frozen cache and hard generation cap.
# --------------------------------------------------

def guard_checks():
    ReplayLedger = get("ReplayLedger")
    FrozenRetrieval = get("FrozenRetrieval")
    GenerationGate = get("GenerationGate")
    ReplayBlocked = get("ReplayBlocked")
    r = get("runner")

    ledger = ReplayLedger()
    cache = FrozenRetrieval(r.TRACE_FILE, ledger)

    for (qid, turn), row in cache.cache.items():
        require(
            cache.lookup(qid, turn, row["query"]) == row["hits"],
            "Frozen cache mismatch"
        )

    qid = sorted(cache.cache)[0][0]
    original = cache.cache[(qid, 3)]["query"]

    try:
        cache.lookup(qid, 3, original + "_NEW_QUERY")
    except ReplayBlocked as exc:
        require(exc.reason == "blocked_new_retrieval",
                "Wrong block reason")
    else:
        raise AssertionError("Divergent query was accepted")

    class FakeBackend:
        def generate(self, messages, *, role, config):
            return {"fake": True}

    gate = GenerationGate(ledger, max_calls=16)
    guarded = gate.wrap(FakeBackend())

    for _ in range(16):
        guarded.generate([], role="judge", config=None)

    try:
        guarded.generate([], role="judge", config=None)
    except ReplayBlocked as exc:
        require(exc.reason == "generation_cap",
                "Wrong generation block reason")
    else:
        raise AssertionError("17th call was accepted")

    return {
        "historical_retrievals": len(cache.cache),
        "divergent_query": "BLOCKED",
        "generation_17": "BLOCKED",
        "real_generations": 0,
    }

if "environment_and_imports" not in failures:
    check("cache_and_generation_guards", guard_checks)

# --------------------------------------------------
# 6. Full original Gap + ExtractorGap + Oracle hook,
#    stopping inside the real SourceContext prompt.
# --------------------------------------------------

class CpuJudgeBoundary(Exception):
    pass

def integrated_prompt_test():
    r = get("runner")
    QwenRoles = get("QwenRoles")
    RawOutput = get("RawOutput")
    SourceContextBackend = get("SourceContextBackend")
    WikiSourceCatalog = get("WikiSourceCatalog")
    GenerationGate = get("GenerationGate")
    ReplayLedger = get("ReplayLedger")
    ADAPTER = get("ADAPTER")
    oracle_pipeline = get("pipeline_oracle_bridge")

    (
        _, cache, rows, bydoc, plans,
        shadows, manifest, qs, _
    ) = context["data"]

    budgets = context["budgets"]
    ledger = ReplayLedger()
    gate = GenerationGate(ledger, max_calls=16)
    captured = []

    class CaptureBackend:
        def generate(self, messages, *, role, config):
            captured.append({
                "role": role,
                "messages": copy.deepcopy(messages),
                "config": dataclasses.asdict(config),
            })
            # Stop BEFORE the model would generate.
            raise CpuJudgeBoundary()

    guarded_backend = gate.wrap(CaptureBackend())

    roles = QwenRoles(
        guarded_backend,
        {
            k: budgets[k]
            for k in ("extractor", "judge", "reasoner")
        },
        citation_id_mode="call_local",
        document_order_mode="per_turn",
    )

    roles.backend = SourceContextBackend(
        guarded_backend, bydoc, WikiSourceCatalog(bydoc)
    )

    original_pipeline = ADAPTER.run_pipeline
    observations = []

    try:
        ADAPTER.run_pipeline = oracle_pipeline.run_pipeline

        for qid in sorted(plans):
            before = len(captured)

            # No PartnerRetriever and no remote session.
            base = r.CachedBase(
                qid, cache, roles, selector=object()
            )
            ports = r.MixedPorts(
                base, rows[qid], plans[qid], ledger
            )

            # CPU UNIT TEST ONLY:
            # The capture backend deliberately has no model weights.
            # Temporarily satisfy the original live-entry contract,
            # exactly as in O6b. Never use these flags in live Runner.
            # CPU fixture only: no real models or GPU.
            # Mirrors the already-passing O6b test.
            ports.simulation = False
            ports.runtime = {
                "model_weights_loaded": True,
                "gpu_used": True
            }
            ports.frozen_oracle_view = shadows[qid][
                "oracle_judge_evidence"
            ]

            try:
                ADAPTER.run_gap_pipeline(
                    qid,
                    qs[qid],
                    r.LoopConfig(**manifest["loop"]),
                    ports,
                )
            except CpuJudgeBoundary:
                pass
            else:
                raise AssertionError(
                    "Did not stop at turn-2 Judge"
                )

            require(len(captured) == before + 1,
                    "Expected one captured Judge prompt")
            call = captured[-1]

            require(call["role"] == "judge",
                    "Wrong model role")
            require(
                [m["role"] for m in call["messages"]]
                == ["system", "user"],
                "Unexpected chat message roles"
            )
            require(call["config"] == manifest["budget"]["judge"],
                    "Judge generation budget changed")

            require(
                roles.backend.last_messages["judge"]
                == call["messages"],
                "Source-context messages mismatch"
            )

            require(
                len(ports.expected_views) == 1,
                "Oracle view was not presented once"
            )
            require(
                r.canonical(ports.expected_views[0])
                == r.canonical(
                    shadows[qid]["oracle_judge_evidence"]
                ),
                "Frozen Oracle Judge evidence differs"
            )
            require(ports.oracle_calls == 1,
                    "Oracle intervention count differs")

            require(
                [t["turn"] for t in ports.traces] == [1, 2],
                "Gap trace sequence differs"
            )

            observations.append({
                "qid": qid,
                "oracle_evidence": len(ports.expected_views[0]),
                "prompt_captured": True,
                "gap_trace_turns": [1, 2],
            })

    finally:
        ADAPTER.run_pipeline = original_pipeline

    require(len(captured) == 2,
            "Expected two Judge requests")
    require(gate.attempts == 2,
            "Shared gate should count two attempts")

    return {
        "targets": observations,
        "source_context": "VERIFIED",
        "generation_gate": "VERIFIED",
        "real_model_calls": 0,
    }

if (
    "frozen_preflight" in results
    and results["frozen_preflight"]["status"] == "PASS"
    and "generation_budgets" in results
    and results["generation_budgets"]["status"] == "PASS"
):
    check("integrated_oracle_gap_prompt", integrated_prompt_test)

# --------------------------------------------------
# 7. Static live-entry safety audit.
# --------------------------------------------------

def live_entry_audit():
    source = runner_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    require("FrozenRetrieval" in source,
            "No frozen retrieval reference")
    require("GenerationGate" in source,
            "No generation gate reference")
    require("SourceContextBackend" in source,
            "No source-context wrapper reference")
    require("CUDA_VISIBLE_DEVICES" in source,
            "Missing GPU isolation check")
    require("approved" in source,
            "Missing approval check")
    require("oracle_view_mismatch" in source,
            "Missing Oracle mismatch status")

    # Catch the incorrect import even if its statement changes shape.
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == "medical_conflict_rag.contracts":
                require(
                    not any(
                        x.name == "GenerationConfig"
                        for x in node.names
                    ),
                    "Incorrect GenerationConfig import persists"
                )

    return {
        "static_entry_checks": "PASS",
        "note": "Not a substitute for a full live execution test",
    }

check("live_entry_static_audit", live_entry_audit)

# --------------------------------------------------
# 8. Single consolidated report.
# --------------------------------------------------

out = A / (
    "o6_final_cpu_" +
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
out.mkdir(parents=True, exist_ok=False)

status = "CPU_ACCEPTANCE_PASS" if not failures else "CPU_ACCEPTANCE_FAIL"

report = {
    "phase": "O6_FINAL_CPU",
    "status": status,
    "checks": results,
    "failed_checks": failures,
    "runner_changes": changes,
    "model_loads": 0,
    "real_model_calls": 0,
    "remote_api_calls": 0,
    "gpu_execution_approved": False,
    "remaining_before_gpu": [
        "Resolve any failed CPU checks",
        "Confirm future-round live behaviour and fail-closed handling",
        "Confirm final result logging and B0/B1 scoring",
        "Obtain explicit GPU execution approval",
    ],
}

(out / "report.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n========== FINAL CPU ACCEPTANCE ==========")
for name, result in results.items():
    print(f"{result['status']:4}  {name}")

print("\nSTATUS =", status)
print("FAILED_CHECKS =", failures)
print("REAL_MODEL_CALLS = 0")
print("REMOTE_API_CALLS = 0")
print("OUTPUT_DIR =", out)

if failures:
    print("\n=== FAILURE DETAILS ===")
    for name in failures:
        print(name, ":", results[name]["error"])
    sys.exit(1)
