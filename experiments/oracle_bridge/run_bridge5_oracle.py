#!/usr/bin/env python3
"""Five-question real Extractor Oracle, frozen G2 retrieval, GPU0."""
import copy
import dataclasses
import hashlib
import json
import os
import re
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

R = Path("/data/wyt/medical_conflict_rag")
E = R / "experiments/oracle_bridge"
B = R / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
P = R / "artifacts/oracle_audits/bridge24_oracle_prep_20261130T160957Z"
V = P / "extractor_attribution/verified_candidates/verified_sentences.json"
TRACE = B / "live_full_24/traces.jsonl"
MANIFEST = B / "live_full_24/manifest.json"
OUTBASE = R / "artifacts/oracle_audits"

sys.path[:0] = [
    str(R / "src"), str(E),
    str(R / "experiments/03_benchmark/tempomed"),
    str(R / "experiments/03_benchmark/hotpotqa"),
]

import o6_live_runner as r
from o6_replay_guards import ReplayLedger, FrozenRetrieval, GenerationGate, ReplayBlocked

def read(p):
    if p.suffix == ".jsonl":
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return json.loads(p.read_text(encoding="utf-8"))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def dump(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def norm(s):
    s = str(s).lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def metric(pred, golds):
    from collections import Counter
    a = norm(pred).split()
    scores = []
    for gold in golds:
        b = norm(gold).split()
        common = sum((Counter(a) & Counter(b)).values())
        p = common / len(a) if a else 0
        rec = common / len(b) if b else 0
        f1 = 2*p*rec/(p+rec) if p+rec else 0
        scores.append((int(a == b), f1))
    return {
        "em": max((x[0] for x in scores), default=0),
        "f1": max((x[1] for x in scores), default=0),
        "metric_note": "Exploratory Hotpot-style normalization; not certified B1-v1"
    }

# ----------------------------
# CPU preflight, all five cases
# ----------------------------

print("=== CPU PREFLIGHT FIVE CASES ===", flush=True)

prep = read(P / "report.json")
assert digest(TRACE) == prep["source_sha256"]["baseline_traces"]
assert digest(B / "gold_offline_24.jsonl") == prep["source_sha256"]["gold"]
assert digest(MANIFEST) == prep["source_sha256"]["baseline_manifest"]

verified = read(V)
assert len(verified) == 5
assert len({x["question_id"] for x in verified}) == 5

allrows = read(TRACE)
grouped = {}
bydoc = {}
for t in allrows:
    grouped.setdefault(t["question_id"], {})[int(t["turn"])] = t
    for hit in t.get("retrieval_hits", []):
        c = r.candidate_from_json(hit["candidate"])
        docid = str(c.source.document_id)
        if docid in bydoc:
            assert r.canonical(dataclasses.asdict(bydoc[docid])) == r.canonical(dataclasses.asdict(c)), (
                "Conflicting candidate content: " + docid
            )
        bydoc[docid] = c

gold = {x["question_id"]: x for x in read(B / "gold_offline_24.jsonl")}
queries = {x["question_id"]: x["question"] for x in read(B / "queries_24.jsonl")}
baseline = {x["question_id"]: x for x in read(B / "live_full_24/predictions.jsonl")}
manifest = read(MANIFEST)

plans = {}
for x in verified:
    q = x["question_id"]
    turn = int(x["turn"])
    assert turn == 1, f"Expected turn-1 intervention: {q}"
    row = grouped[q][turn]
    cid = str(x["candidate_id"])
    sid = int(x["local_id"])

    assert cid in {str(z) for z in row["setr_selected_ids"]}
    assert row.get("extractor_raw") is not None
    picked = json.loads(row["extractor_raw"]["text"])["evidence_global_ids"]
    assert sid not in set(map(int, picked))

    sentences = [
        s for s in row["sentence_map"]
        if int(s["local_id"]) == sid and str(s["candidate_id"]) == cid
    ]
    hits = [
        h["candidate"] for h in row["retrieval_hits"]
        if str(h["candidate"]["candidate_id"]) == cid
    ]
    assert len(sentences) == len(hits) == 1, q
    sentence = sentences[0]
    candidate = r.candidate_from_json(hits[0])

    assert sentence["text"] == x["text"]
    assert (sentence["start"], sentence["end"]) == (x["start"], x["end"])
    assert candidate.text[x["start"]:x["end"]] == x["text"]
    assert r.canonical(hits[0]["source"]) == r.canonical(x["source"])

    # Original Evidence identity construction; no fabricated ID.
    evidence = r.Evidence.from_sentence(SimpleNamespace(**sentence), candidate)
    ed = dataclasses.asdict(evidence)
    assert ed["candidate_id"] == cid
    assert ed["text"] == x["text"]

    # The original Judge did not already receive the same evidence.
    assert all(
        ev["evidence_id"] != ed["evidence_id"]
        for ev in row.get("judge_evidence_view", [])
    )

    plans[q] = {
        "question_id": q,
        "injection_turn": turn,
        "oracle_additions": [{
            "sentence_local_id": sid,
            "candidate_id": cid,
            "support_index": x["support_index"],
            "evidence": ed,
        }],
        "historical_retrieval_query": row["retrieval_query"],
    }

assert len(plans) == 5

# Freeze derived plan and parameters BEFORE model loading.
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out = OUTBASE / ("bridge5_oracle_live_" + stamp)
out.mkdir(parents=True, exist_ok=False)
dump(out / "injection_plan.json", [plans[q] for q in sorted(plans)])
dump(out / "input_manifest.json", {
    "target_question_ids": sorted(plans),
    "baseline_trace_sha256": digest(TRACE),
    "baseline_manifest_sha256": digest(MANIFEST),
    "verified_candidates_sha256": digest(V),
    "injection_plan_sha256": digest(out / "injection_plan.json"),
    "original_runner_sha256": digest(E / "o6_live_runner.py"),
    "generation_cap": 40,
    "remote_api_cap": 0,
    "physical_gpu": 0,
    "model_paths": manifest["model_paths"],
    "model_budgets": manifest["budget"],
    "loop": manifest["loop"],
    "sampling": "unchanged_from_original_G2",
    "replay_policy": "historical first-turn SetR and Extractor; live Judge onward",
    "gpu_execution_scope": "five verified Bridge Extractor Oracle candidates",
})
print("FROZEN_PLAN_PASS=5", flush=True)
print("PLAN_SHA256=", digest(out / "injection_plan.json"), flush=True)
print("OUTPUT_DIR=", out, flush=True)

# ----------------------------
# Adapt existing O6 ports.
# ----------------------------

class FivePorts(r.MixedPorts):
    def select(self, question, candidates):
        if self.turn == 1:
            return super().select(question, candidates)
        return r.ExtractorGapPorts.select(self, question, candidates)

    def split(self, candidate):
        if self.turn == 1:
            return super().split(candidate)
        return self.base.roles.split(candidate)

    def extract(self, question, sentences):
        if self.turn == 1:
            return super().extract(question, sentences)
        return r.ExtractorGapPorts.extract(self, question, sentences)

    def judge(self, question, evidence):
        if self.turn == 1:
            view = [dataclasses.asdict(e) for e in evidence]
            intended = self.plan["oracle_additions"][0]["evidence"]
            original_view = self.records[1]["judge_evidence_view"]
            by_id = {e["evidence_id"]: e for e in view}

            assert intended["evidence_id"] in by_id, "Oracle evidence missing from Judge"
            assert r.canonical(by_id[intended["evidence_id"]]) == r.canonical(intended)
            for old in original_view:
                assert old["evidence_id"] in by_id, "Baseline evidence disappeared"
                assert r.canonical(by_id[old["evidence_id"]]) == r.canonical(old)

            self.expected_views.append(view)
            self.ledger.record(
                "oracle_judge_view_verified",
                question_id=self.plan["question_id"],
                turn=1,
                evidence_count=len(view),
            )
            return self.base.roles.judge(question, evidence)
        return self.base.roles.judge(question, evidence)

    def oracle_sentence_additions(self, qid, turn, sentences, picked):
        if turn != 1:
            return ()
        if qid != self.plan["question_id"] or self.oracle_calls:
            raise RuntimeError("Unexpected Oracle hook")

        record = self.plan["oracle_additions"][0]
        sid = record["sentence_local_id"]
        registry = {s.local_id: s for s in sentences}
        selected = {s.local_id for s in picked}
        assert sid in registry and sid not in selected

        sentence = registry[sid]
        assert str(sentence.candidate_id) == record["candidate_id"]

        raw_hits = self.records[1]["retrieval_hits"]
        matches = [
            r.candidate_from_json(h["candidate"])
            for h in raw_hits
            if str(h["candidate"]["candidate_id"]) == record["candidate_id"]
        ]
        assert len(matches) == 1
        actual = r.Evidence.from_sentence(sentence, matches[0])
        assert r.canonical(dataclasses.asdict(actual)) == r.canonical(record["evidence"])

        self.oracle_calls += 1
        self.ledger.record(
            "oracle_injected", question_id=qid, turn=1,
            sentence_ids=[sid],
        )
        return (sentence,)

# ----------------------------
# Five-question scoped frozen retrieval
# ----------------------------

class ScopedFrozenRetrieval:
    """Exact historical replay, limited to the five approved questions."""

    def __init__(self, trace_path, ledger, allowed):
        self.ledger = ledger
        self.allowed = frozenset(map(str, allowed))
        self.cache = {}
        self.trace_sha256 = digest(trace_path)

        for t in read(trace_path):
            qid = str(t["question_id"])
            if qid not in self.allowed:
                continue

            turn = t["turn"]
            query = t["retrieval_query"]
            hits = t["retrieval_hits"]

            assert type(turn) is int and turn >= 1
            assert isinstance(query, str)
            assert isinstance(hits, list)

            key = (qid, turn)
            if key in self.cache:
                raise RuntimeError(f"Duplicate cache entry: {key}")

            self.cache[key] = {
                "query": query,
                "hits": hits,
            }

        for qid in self.allowed:
            turns = sorted(
                turn for q, turn in self.cache
                if q == qid
            )
            if not turns or turns[0] != 1:
                raise RuntimeError(
                    f"Missing turn-1 history: {qid}"
                )
            if turns != list(range(1, max(turns) + 1)):
                raise RuntimeError(
                    f"Non-contiguous history: {qid} {turns}"
                )

    def lookup(self, qid, turn, query):
        qid = str(qid)

        if qid not in self.allowed:
            self.ledger.record(
                "retrieval_blocked",
                reason="unapproved_question",
                question_id=qid, turn=turn,
            )
            raise ReplayBlocked("unapproved_question", qid)

        record = self.cache.get((qid, turn))
        if record is None or query != record["query"]:
            self.ledger.record(
                "retrieval_blocked",
                reason="blocked_new_retrieval",
                question_id=qid,
                turn=turn,
                query=query,
                expected_query=(
                    record["query"] if record else None
                ),
            )
            raise ReplayBlocked(
                "blocked_new_retrieval",
                f"qid={qid} turn={turn}"
            )

        self.ledger.record(
            "retrieval_cache_hit",
            question_id=qid,
            turn=turn,
            hit_count=len(record["hits"]),
        )
        return copy.deepcopy(record["hits"])


# CPU cache preflight before GPU model loading.
cache_check = ScopedFrozenRetrieval(
    TRACE, ReplayLedger(), set(plans)
)

for qid in sorted(plans):
    first = grouped[qid][1]
    replay = cache_check.lookup(
        qid, 1, first["retrieval_query"]
    )
    assert r.canonical(replay) == r.canonical(
        first["retrieval_hits"]
    )
    print(
        "CACHE_PASS", qid,
        "hits=", len(replay),
        flush=True,
    )

print("FIVE_QUESTION_CACHE_PASS=5", flush=True)

# ----------------------------
# Real GPU run
# ----------------------------

if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
    raise SystemExit("Require CUDA_VISIBLE_DEVICES=0")

import torch
assert torch.cuda.device_count() == 1, "Exactly one visible GPU required"

from medical_conflict_rag.model_ports import GenerationConfig
budgets = {k: GenerationConfig(**v) for k, v in manifest["budget"].items()}
ledger = ReplayLedger()
cache = ScopedFrozenRetrieval(TRACE, ledger, set(plans))
gate = GenerationGate(ledger, max_calls=40)

calls_file = (out / "model_calls.jsonl").open("x", encoding="utf-8")
traces_file = (out / "traces.jsonl").open("x", encoding="utf-8")
results = []
current = {"qid": None}
original_pipeline = r.ADAPTER.run_pipeline
fatal_error = None

def sink(record):
    calls_file.write(json.dumps(
        {"question_id": current["qid"], **record},
        ensure_ascii=False
    ) + "\n")
    calls_file.flush()

def check_loaded(backend, name):
    model = getattr(backend, "model", None)
    assert model is not None and hasattr(model, "parameters"), (
        f"{name} model not inspectable"
    )
    param = next(model.parameters())
    assert param.device.type == "cuda", f"{name} weights are not on CUDA"

try:
    print("LOADING_REAL_G2_MODELS", flush=True)
    setr_raw = r.TransformersChatBackend.from_local(
        Path(manifest["model_paths"]["setr"]),
        asset_id="setr_round3_epoch1",
        model_type="llama", device="cuda:0",
        compute_dtype="bfloat16", call_sink=sink,
    )
    qwen_raw = r.TransformersChatBackend.from_local(
        Path(manifest["model_paths"]["qwen"]),
        asset_id="qwen3_4b_instruct_2507",
        model_type="qwen3", device="cuda:0",
        compute_dtype="bfloat16", call_sink=sink,
    )
    check_loaded(setr_raw, "SetR")
    check_loaded(qwen_raw, "Qwen")

    setr = gate.wrap(setr_raw)
    qwen = gate.wrap(qwen_raw)
    roles = r.QwenRoles(
        qwen,
        {k: budgets[k] for k in ("extractor", "judge", "reasoner")},
        citation_id_mode="call_local",
        document_order_mode="per_turn",
    )
    roles.backend = r.SourceContextBackend(
        qwen, bydoc, r.WikiSourceCatalog(bydoc)
    )

    r.ADAPTER.run_pipeline = r.pipeline_oracle_bridge.run_pipeline

    for qid in sorted(plans):
        current["qid"] = qid
        print("RUNNING=", qid, flush=True)
        record_list = [
            grouped[qid][turn] for turn in sorted(grouped[qid])
        ]
        base = r.CachedBase(
            qid, cache, roles,
            r.SetRSelector(setr, budgets["setr"])
        )

        # We just verified both actual local weight tensors are on GPU.
        # These flags express the real loaded state, not CPU simulation.
        base.runtime = {
            "model_weights_loaded": True,
            "gpu_used": True,
        }
        ports = FivePorts(base, record_list, plans[qid], ledger)

        trace_rows = []

        def trace_sink(trace):
            value = {"question_id": qid, **copy.deepcopy(trace)}
            trace_rows.append(value)
            traces_file.write(json.dumps(value, ensure_ascii=False) + "\n")
            traces_file.flush()

        result = {
            "question_id": qid,
            "status": "completed",
            "answer": None,
            "stop_reason": None,
            "error": None,
        }

        try:
            state = r.ADAPTER.run_gap_pipeline(
                qid, queries[qid],
                r.LoopConfig(**manifest["loop"]),
                ports, trace_sink=trace_sink,
            )
            result["answer"] = state.final_answer
            result["stop_reason"] = state.stop_reason
        except ReplayBlocked as exc:
            result["status"] = exc.reason
            result["error"] = exc.detail
        except Exception as exc:
            result["status"] = "failed"
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["traceback"] = traceback.format_exc()

        result["oracle_injections"] = ports.oracle_calls
        result["oracle_judge_view_verified"] = len(ports.expected_views) == 1
        result["trace_count"] = len(trace_rows)

        if ports.oracle_calls != 1 or len(ports.expected_views) != 1:
            result["status"] = "oracle_invariant_failed"

        if result["status"] == "completed":
            ans = result["answer"]
            pred = ans.get("answer", "") if isinstance(ans, dict) else ""
            baseline_ans = baseline[qid].get("answer") or {}
            old_text = baseline_ans.get("answer", "") if isinstance(baseline_ans, dict) else ""
            result["gold_answers"] = gold[qid]["answers"]
            result["baseline_answer"] = old_text
            result["oracle_metric"] = metric(pred, gold[qid]["answers"])
            result["baseline_metric"] = metric(old_text, gold[qid]["answers"])

        results.append(result)
        print("RESULT=", json.dumps(result, ensure_ascii=False), flush=True)

        dump(out / "partial_results.json", results)

        if result["status"] not in ("completed", "blocked_new_retrieval"):
            fatal_error = result["status"]
            print("BATCH_ABORTED=", fatal_error, flush=True)
            break

except Exception:
    fatal_error = "runner_exception"
    (out / "runner_exception.txt").write_text(
        traceback.format_exc(), encoding="utf-8"
    )
    print(traceback.format_exc(), flush=True)

finally:
    r.ADAPTER.run_pipeline = original_pipeline
    calls_file.close()
    traces_file.close()
    ledger.save(out / "events.jsonl")

    report = {
        "phase": "BRIDGE5_EXTRACTOR_ORACLE_LIVE",
        "status": "failed" if fatal_error else "recorded",
        "fatal_error": fatal_error,
        "results": results,
        "generation_attempts": gate.attempts,
        "generation_cap": 40,
        "remote_api_calls": 0,
        "completed": sum(x["status"] == "completed" for x in results),
        "blocked_new_retrieval": sum(
            x["status"] == "blocked_new_retrieval" for x in results
        ),
        "input_manifest_sha256": digest(out / "input_manifest.json"),
        "injection_plan_sha256": digest(out / "injection_plan.json"),
    }
    dump(out / "report.json", report)
    print("\n=== BRIDGE5 FINAL REPORT ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print("OUTPUT_DIR=", out, flush=True)

if fatal_error:
    sys.exit(1)
