#!/usr/bin/env python3
"""Bridge-24 Judge-S Oracle: frozen prefix, single intervention."""
import argparse
import copy
import dataclasses
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

R = Path("/data/wyt/medical_conflict_rag")
A = R / "artifacts/oracle_audits"
B = R / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
T = B / "live_full_24"
OUT = A / "bridge24_judge_s_final_v2"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(R / "experiments/oracle_bridge"))
import o6_live_runner as r

def readl(p):
    return [
        json.loads(s) for s in p.read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]

def writej(p, x):
    p.write_text(
        json.dumps(x, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

def writel(p, rows):
    with p.open("w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

def canon(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )

def digest(x):
    return hashlib.sha256(canon(x).encode()).hexdigest()

def filesha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def equal(a, b, field):
    if canon(a) != canon(b):
        raise RuntimeError("Frozen mismatch: " + field)

KOUFAX = "5adf8c375542995534e8c7dd"
RYUKYU = "5a735bae55429901807dafef"
SIERRA = "5ab6993f554299110f219a2b"
FDU = "5a8da97c554299068b959d84"
KOREMATSU = "5ab6087a554299110f2199be"

TARGETS = {
    KOUFAX: (2, "strict"),
    RYUKYU: (1, "extended_candidate"),
    SIERRA: (4, "extended_candidate"),
}

# Explicit TN groups from semantic review, not automatic Gold matching.
TN_GROUPS = {
    "5a80caac554299260e20a161": "Patty Jenkins induction unknown",
    "5a81d54a55429903bc27b9d4": "Jeff Martin membership unknown",
    "5a85fc995542996432c5715f": "Tony Kaye award count unknown",
    "5a8b20335542996c9b8d5fb3": "Required player identity missing",
    "5a8c493e554299653c1aa020": "No album evidence",
    "5a8e3ea95542995a26add48d": "Director and location evidence missing",
    "5ab296a6554299194fa93415": "Popularity comparison missing",
    "5ac1b1345542994ab5c67dd0": "Egerton rank identity missing",
    "5ade99235542997c77adee7f": "Parent company relationship missing",
}

TRACE = T / "traces.jsonl"
TRACE_SHA = filesha(TRACE)
traces = readl(TRACE)
audit = readl(
    A / "bridge24_judge_s_oracle_v3/all_67_audit.jsonl"
)
prior = readl(
    A / "bridge24_judge_s_review_v1/reviewed_11_states.jsonl"
)
manifest = json.loads((T / "manifest.json").read_text())

questions = {
    x["question_id"]: x["question"]
    for x in readl(B / "queries_24.jsonl")
}

records = defaultdict(dict)
for x in traces:
    key = int(x["turn"])
    assert key not in records[x["question_id"]]
    records[x["question_id"]][key] = x

assert len(traces) == len(audit) == 67
assert len(records) == len(questions) == 24
assert set(records) == set(questions)

previous = {
    (x["question_id"], int(x["turn"])): x for x in prior
}

labels = []
plans = []

for x in audit:
    q, t = x["question_id"], int(x["turn"])
    original = records[q][t]

    equal(x["judge_raw"], original["judge_raw"], "judge_raw")
    equal(
        x["frozen_evidence_view"],
        original["judge_evidence_view"],
        "judge_evidence_view"
    )
    assert digest(original["judge_raw"]) == x["original_judge_sha256"]
    assert digest(original["judge_evidence_view"]) == x["evidence_sha256"]

    decision = x["original_judge"]["sufficient"]
    key = (q, t)

    if key in previous:
        p = previous[key]
        assert p["evidence_sha256"] == x["evidence_sha256"]
        assert p["original_judge_sha256"] == x["original_judge_sha256"]
        label = p["confusion_label"]
        reason = p["reason"]

    elif q in TN_GROUPS:
        label, reason = "TN", TN_GROUPS[q]

    elif q == KOUFAX:
        if t == 1:
            label, reason = "TN", "Election year missing"
        else:
            label, reason = "FN", "Both supporting relations present"

    elif q == RYUKYU:
        label = "FN_CANDIDATE"
        reason = "Ryukyuan victims identified; indigenous identity implicit"

    elif q == SIERRA:
        if t <= 2:
            label, reason = "TN", "Mountain range missing"
        elif t == 3:
            label, reason = "UNRESOLVED", "Indirect geographical link"
        else:
            label = "FN_CANDIDATE"
            reason = "Andalusia and Granada mountain relationship inferred"

    elif q == FDU:
        label, reason = "UNRESOLVED", "Campus existence inference"

    elif q == KOREMATSU:
        label, reason = "UNRESOLVED", "Citizen-rights semantic boundary"

    elif q == "5adbf44355429944faac23ce" and t == 1:
        label, reason = "TN", "County missing"

    else:
        raise RuntimeError(f"Unreviewed state: {q} T{t}")

    assert decision == (label in ("TP", "FP"))

    labels.append({
        "question_id": q,
        "turn": t,
        "label": label,
        "reason": reason,
        "original_sufficient": decision,
        "reviewed_sufficient": {
            "TP": True, "FN": True,
            "FP": False, "TN": False,
        }.get(label),
        "evidence_sha256": x["evidence_sha256"],
    })

    if q in TARGETS and t == TARGETS[q][0]:
        assert label in ("FN", "FN_CANDIDATE")
        plans.append({
            "question_id": q,
            "injection_turn": t,
            "tier": TARGETS[q][1],
            "source_trace_sha256": TRACE_SHA,
            "evidence_sha256": x["evidence_sha256"],
            "original_judge_sha256": x["original_judge_sha256"],
            "replacement_judge_raw": {
                "text": '{"sufficient":true,"gap_items":[]}',
                "finish_reason": original["judge_raw"]["finish_reason"],
            },
        })

counts = Counter(x["label"] for x in labels)

assert counts == {
    "TP": 8, "FP": 2, "TN": 40,
    "FN": 3, "FN_CANDIDATE": 5,
    "UNRESOLVED": 9,
}, counts

assert len(plans) == 3
writel(OUT / "all_67_labels.jsonl", labels)
writel(OUT / "fn_injection_plans.jsonl", plans)
writel(
    OUT / "fp_offline_labels.jsonl",
    [x for x in labels if x["label"] == "FP"]
)
writel(
    OUT / "unresolved_states.jsonl",
    [x for x in labels if x["reviewed_sufficient"] is None]
)

class ReachedReasoner(Exception):
    """Intentional CPU preflight stop before generation."""

class FrozenBase:
    def __init__(self, qid, plan, roles=None):
        self.qid = qid
        self.plan = plan
        self.roles = roles
        self.selector = None
        self.runtime = {
            "model_weights_loaded": roles is not None,
            "gpu_used": roles is not None,
        }

    def retrieve(self, query, turn):
        assert turn <= self.plan["injection_turn"], \
            "Unexpected retrieval after Oracle stop"
        rec = records[self.qid][turn]
        equal(query, rec["retrieval_query"], "retrieval_query")
        return tuple(r.hit(h) for h in rec["retrieval_hits"])

class JudgeOraclePorts(r.MixedPorts):
    def __init__(self, plan, roles=None):
        q = plan["question_id"]
        base = FrozenBase(q, plan, roles)
        super().__init__(
            base, list(records[q].values()), plan, None
        )
        self.simulation = False
        self.target = plan["injection_turn"]
        self.oracle_count = 0
        self.answer_count = 0
        self.reached_reasoner = False

    def current(self):
        assert self.turn <= self.target
        return self.records[self.turn]

    def select(self, question, candidates):
        rec = self.current()
        self.candidate_ids = [x.candidate_id for x in candidates]
        equal(
            self.candidate_ids,
            [x["candidate_id"] for x in rec["candidate_pool"]],
            "candidate_pool"
        )
        self.messages = copy.deepcopy(rec["setr_messages"])
        return r.RawOutput(**rec["setr_raw"])

    def split(self, candidate):
        return tuple(
            (s["start"], s["end"])
            for s in self.current()["sentence_map"]
            if s["candidate_id"] == candidate.candidate_id
        )

    def extract(self, question, sentences):
        rec = self.current()
        equal(
            [dataclasses.asdict(s) for s in sentences],
            rec["sentence_map"],
            "sentence_map"
        )
        self.extractor_messages = copy.deepcopy(
            rec.get("extractor_messages")
        )
        return r.RawOutput(**rec["extractor_raw"])

    def oracle_sentence_additions(self, qid, turn, sentences, picked):
        # Extractor must never be modified in Judge-S.
        return ()

    def judge(self, question, evidence):
        rec = self.current()
        actual = [dataclasses.asdict(e) for e in evidence]
        equal(actual, rec["judge_evidence_view"], "Judge Evidence")

        if self.turn < self.target:
            return r.RawOutput(**rec["judge_raw"])

        assert self.oracle_count == 0
        assert digest(actual) == self.plan["evidence_sha256"]
        assert digest(rec["judge_raw"]) == self.plan["original_judge_sha256"]
        assert json.loads(rec["judge_raw"]["text"])["sufficient"] is False

        self.oracle_count += 1
        return r.RawOutput(**self.plan["replacement_judge_raw"])

    def answer_citation_id_map(self, evidence):
        if self.base.roles is None:
            return None
        return self.base.roles.answer_citation_id_map(evidence)

    def answer(self, question, evidence, **kwargs):
        assert self.turn == self.target
        assert self.oracle_count == 1
        assert self.answer_count == 0

        equal(
            [dataclasses.asdict(e) for e in evidence],
            self.current()["judge_evidence_view"],
            "Reasoner Evidence"
        )
        self.answer_count += 1
        self.reached_reasoner = True

        if self.base.roles is None:
            raise ReachedReasoner()

        return self.base.roles.answer(
            question, evidence, **kwargs
        )

def run_case(plan, roles=None):
    q = plan["question_id"]
    ports = JudgeOraclePorts(plan, roles)
    captured = []

    def sink(t):
        captured.append(copy.deepcopy(t))

    old_pipeline = r.ADAPTER.run_pipeline

    try:
        r.ADAPTER.run_pipeline = r.pipeline_oracle_bridge.run_pipeline
        try:
            state = r.ADAPTER.run_gap_pipeline(
                q, questions[q],
                r.LoopConfig(**manifest["loop"]),
                ports,
                trace_sink=sink
            )
        except ReachedReasoner:
            if roles is not None:
                raise
            state = None
    finally:
        r.ADAPTER.run_pipeline = old_pipeline

    assert ports.oracle_count == 1
    assert ports.reached_reasoner
    assert ports.answer_count == 1

    if roles is not None:
        assert state is not None
        assert state.stop_reason == "sufficient"
        assert state.final_answer is not None

    return {
        "question_id": q,
        "tier": plan["tier"],
        "injection_turn": plan["injection_turn"],
        "oracle_calls": ports.oracle_count,
        "reasoner_reached": ports.reached_reasoner,
        "answer": state.final_answer if state is not None else None,
        "traces": captured,
    }

def preflight():
    report = []
    for plan in plans:
        result = run_case(plan)
        result.pop("traces")
        report.append(result)
        print(
            "PREFLIGHT_PASS",
            plan["question_id"],
            "T" + str(plan["injection_turn"]),
            plan["tier"]
        )

    for key, path in manifest["model_paths"].items():
        assert Path(path).exists(), f"Missing model path: {key}"

    status = {
        "status": "CPU_PREFLIGHT_PASS",
        "trace_sha256": TRACE_SHA,
        "manifest_sha256": filesha(T / "manifest.json"),
        "runner_sha256": filesha(Path(__file__)),
        "plans_sha256": filesha(OUT / "fn_injection_plans.jsonl"),
        "label_counts": dict(counts),
        "cases": report,
        "gpu_calls": 0,
        "api_calls": 0,
    }

    writej(OUT / "preflight_report.json", status)
    print("LABEL_COUNTS:", dict(counts))
    print("STRICT_FN_QUESTIONS=1")
    print("EXTENDED_FN_CANDIDATES=2")
    print("FP_OFFLINE_QUESTIONS=2")
    print("GPU_CALLS=0 API_CALLS=0")
    print("CPU_PREFLIGHT_PASS")
    print("OUTPUT_DIR:", OUT)

def live(include_candidates):
    import torch
    from medical_conflict_rag.contracts import GenerationConfig

    assert torch.cuda.device_count() == 1, \
        "Expose exactly one approved GPU"

    budgets = {
        k: GenerationConfig(**v)
        for k, v in manifest["budget"].items()
    }

    chosen = [
        p for p in plans
        if include_candidates or p["tier"] == "strict"
    ]

    bydoc = {}
    for plan in chosen:
        q = plan["question_id"]
        for t, rec in records[q].items():
            if t > plan["injection_turn"]:
                continue
            for h in rec["retrieval_hits"]:
                c = r.cand(h["candidate"])
                d = c.source.document_id
                if d in bydoc:
                    equal(
                        dataclasses.asdict(bydoc[d]),
                        dataclasses.asdict(c),
                        "source_document"
                    )
                bydoc[d] = c

    output = A / (
        "bridge24_judge_s_live_" +
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    output.mkdir(exist_ok=False)
    results = []
    current = {"qid": None}

    with (output / "model_calls.jsonl").open("x", encoding="utf-8") as f:
        def call_sink(record):
            f.write(json.dumps({
                "question_id": current["qid"],
                **record
            }, ensure_ascii=False) + "\n")
            f.flush()

        ledger = r.ReplayLedger()
        gate = r.GenerationGate(ledger)

        qwen = gate.wrap(r.TransformersChatBackend.from_local(
            Path(manifest["model_paths"]["qwen"]),
            asset_id="qwen3_4b_instruct_2507",
            model_type="qwen3",
            device="cuda:0",
            compute_dtype="bfloat16",
            call_sink=call_sink
        ))

        roles = r.QwenRoles(
            qwen,
            {k: budgets[k] for k in ("extractor", "judge", "reasoner")},
            citation_id_mode="call_local",
            document_order_mode="per_turn"
        )
        roles.backend = r.SourceContextBackend(
            qwen, bydoc, r.WikiSourceCatalog(bydoc)
        )

        for plan in chosen:
            current["qid"] = plan["question_id"]
            try:
                result = run_case(plan, roles)
                result["status"] = "completed"
                results.append(result)
            except Exception as exc:
                results.append({
                    "question_id": plan["question_id"],
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}"
                })
                break
            finally:
                writej(output / "report.json", {
                    "results": results,
                    "planned_questions": len(chosen),
                    "generation_attempts": gate.attempts,
                    "remote_api_calls": 0,
                })

    print("LIVE_OUTPUT:", output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--live", action="store_true")
    parser.add_argument("--include-candidates", action="store_true")
    args = parser.parse_args()

    preflight()

    if args.live:
        live(args.include_candidates)
