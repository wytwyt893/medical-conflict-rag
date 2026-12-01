#!/usr/bin/env python3
"""Bounded Bridge Extractor Oracle replay.

Default: dry-run. Never loads models without explicit live approval.
"""
import argparse
import copy
import dataclasses
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

R = Path("/data/wyt/medical_conflict_rag")
E = R / "experiments/oracle_bridge"
BASE = R / (
    "artifacts/runs/03_benchmark/hotpotqa/"
    "g2_diagnostic_24_20261128_01"
)
RUN = BASE / "live_full_24"

sys.path[:0] = [
    str(R / "src"),
    str(R / "experiments/03_benchmark/tempomed"),
    str(R / "experiments/03_benchmark/tempomed/partner_rag"),
    str(R / "experiments/03_benchmark/hotpotqa"),
    str(E),
]

from medical_conflict_rag.contracts import (
    Evidence, SourceRef, Candidate, RetrievalHit,
    RawOutput, LoopConfig
)
from medical_conflict_rag.model_ports import QwenRoles, SetRSelector
from medical_conflict_rag.generation import TransformersChatBackend
from medical_conflict_rag import pipeline_oracle_bridge

from o6_replay_guards import (
    FrozenRetrieval, GenerationGate, ReplayLedger,
    ReplayBlocked, TRACE_FILE, TARGETS,
    MAX_GENERATIONS, sha256
)
from source_context import SourceContextBackend
from g2_qa_adapter import WikiSourceCatalog
from run_gap_selection import ExtractorGapPorts, ADAPTER


def load(path):
    if path.suffix == ".jsonl":
        return [
            json.loads(s)
            for s in path.read_text(
                encoding="utf-8"
            ).splitlines()
            if s.strip()
        ]
    return json.loads(path.read_text(encoding="utf-8"))


def latest(pattern):
    files = sorted(
        (R / "artifacts/oracle_audits").glob(pattern)
    )
    if not files:
        raise RuntimeError(
            "Missing frozen artifact: " + pattern
        )
    return files[-1]


def source_from_json(d):
    d = dict(d)
    d["section_path"] = tuple(d["section_path"])
    return SourceRef(**d)


def candidate_from_json(d):
    d = dict(d)
    d["source"] = source_from_json(d["source"])
    return Candidate(**d)


def hit_from_json(d):
    d = dict(d)
    d["candidate"] = candidate_from_json(d["candidate"])
    return RetrievalHit(**d)


def canonical(x):
    return json.dumps(
        x, ensure_ascii=False,
        sort_keys=True, separators=(",", ":")
    )


class CachedBase:
    """Only frozen retrieval. No remote API client."""

    def __init__(self, qid, cache, roles=None, selector=None):
        self.qid = qid
        self.cache = cache
        self.roles = roles
        self.selector = selector
        # Verify genuine model backends, not object presence.
        setr_backend = (
            getattr(selector, "backend", None)
            if selector is not None else None
        )
        qwen_backend = (
            getattr(roles.backend, "backend", None)
            if roles is not None else None
        )
        loaded = (
            getattr(setr_backend, "model_weights_loaded", False) is True
            and getattr(qwen_backend, "model_weights_loaded", False) is True
        )
        self.runtime = {
            "model_weights_loaded": loaded,
            "gpu_used": loaded,
        }

    def retrieve(self, query, turn):
        return tuple(
            hit_from_json(x)
            for x in self.cache.lookup(
                self.qid, turn, query
            )
        )


class MixedPorts(ExtractorGapPorts):
    """Historical prefix + Oracle + live future roles."""

    def __init__(self, base, records, plan, ledger):
        super().__init__(base)
        self.records = {
            x["turn"]: x for x in records
        }
        self.plan = plan
        self.ledger = ledger
        self.extractor_mode = "joint"
        self.document_order_mode = "per_turn"
        # Live runner only. CPU fixtures are separate.
        # The pipeline must use the live entry, not simulation.
        self.simulation = False
        self.runtime = base.runtime
        self.oracle_calls = 0
        self.expected_views = []

    def select(self, question, candidates):
        if self.turn <= 2:
            record = self.records[self.turn]
            self.candidate_ids = [
                x.candidate_id for x in candidates
            ]
            self.messages = copy.deepcopy(
                record["setr_messages"]
            )
            return RawOutput(**record["setr_raw"])
        return super().select(question, candidates)

    def split(self, candidate):
        if self.turn <= 2:
            return tuple(
                (s["start"], s["end"])
                for s in self.records[
                    self.turn
                ]["sentence_map"]
                if s["candidate_id"]
                == candidate.candidate_id
            )

        method = getattr(
            self.base.roles, "split", None
        )
        if not callable(method):
            raise ReplayBlocked(
                "future_split_unavailable",
                "Original QwenRoles.split missing"
            )
        return method(candidate)

    def extract(self, question, sentences):
        if self.turn <= 2:
            record = self.records[self.turn]
            actual = [
                dataclasses.asdict(s)
                for s in sentences
            ]
            if canonical(actual) != canonical(
                record["sentence_map"]
            ):
                raise RuntimeError(
                    "Historical sentence map mismatch"
                )

            self.extractor_messages = copy.deepcopy(
                record.get("extractor_messages")
            )
            return RawOutput(**record["extractor_raw"])

        return super().extract(question, sentences)

    def judge(self, question, evidence):
        if self.turn == 1:
            return RawOutput(
                **self.records[1]["judge_raw"]
            )

        if self.turn == 2:
            view = [
                dataclasses.asdict(x)
                for x in evidence
            ]
            frozen = getattr(
                self, "frozen_oracle_view", None
            )
            if frozen is None or canonical(view) != canonical(frozen):
                raise RuntimeError(
                    "STOP: Oracle Judge input differs from frozen O4c"
                )
            self.expected_views.append(view)

        return self.base.roles.judge(
            question, evidence
        )

    def answer(self, question, evidence, **kwargs):
        return self.base.roles.answer(
            question, evidence, **kwargs
        )

    def answer_citation_id_map(self, evidence):
        return self.base.roles.answer_citation_id_map(
            evidence
        )

    def oracle_sentence_additions(
        self, qid, turn, sentences, picked
    ):
        if turn != 2:
            return ()

        if (
            qid != self.plan["question_id"]
            or self.oracle_calls
        ):
            raise RuntimeError(
                "Invalid Oracle invocation"
            )

        registry = {
            s.local_id: s for s in sentences
        }
        selected = {
            s.local_id for s in picked
        }

        candidates = {
            h.candidate.candidate_id: h.candidate
            for h in self.base.retrieve(
                self.records[turn]["retrieval_query"],
                turn
            )
        }

        out = []

        for row in self.plan["oracle_additions"]:
            sid = row["sentence_local_id"]

            if sid not in registry or sid in selected:
                raise RuntimeError(
                    "Oracle sentence unavailable "
                    "or already selected"
                )

            sentence = registry[sid]
            candidate = candidates.get(
                sentence.candidate_id
            )

            if candidate is None:
                raise RuntimeError(
                    "Oracle candidate unavailable"
                )

            ev = Evidence.from_sentence(
                sentence, candidate
            )

            if canonical(
                dataclasses.asdict(ev)
            ) != canonical(row["evidence"]):
                raise RuntimeError(
                    "Oracle frozen evidence mismatch"
                )

            out.append(sentence)

        self.oracle_calls += 1
        self.ledger.record(
            "oracle_injected",
            question_id=qid,
            turn=turn,
            sentence_ids=[
                x.local_id for x in out
            ]
        )
        return tuple(out)


def assemble_prefix():
    trace = load(TRACE_FILE)
    rows = {
        q: [] for q in TARGETS
    }
    bydoc = {}

    for t in trace:
        q = str(t["question_id"])
        if q not in rows:
            continue

        rows[q].append(t)

        for h in t["retrieval_hits"]:
            candidate = candidate_from_json(
                h["candidate"]
            )
            docid = candidate.source.document_id

            if (
                docid in bydoc
                and canonical(
                    dataclasses.asdict(bydoc[docid])
                ) != canonical(
                    dataclasses.asdict(candidate)
                )
            ):
                raise RuntimeError(
                    "Conflicting candidate source "
                    "for document " + str(docid)
                )

            bydoc[docid] = candidate

    for q in rows:
        rows[q].sort(
            key=lambda t: t["turn"]
        )
        if [
            x["turn"] for x in rows[q]
        ] != [1, 2, 3, 4]:
            raise RuntimeError(
                "Incomplete history: " + q
            )

    planpath = latest(
        "o4b_frozen_*/injection_plan.json"
    )
    plans = {
        p["question_id"]: p
        for p in load(planpath)
    }

    shadowpath = latest(
        "o4c_shadow_*/shadow_views.json"
    )
    shadows = {
        p["question_id"]: p
        for p in load(shadowpath)
    }

    if (
        set(plans) != TARGETS
        or set(shadows) != TARGETS
    ):
        raise RuntimeError(
            "Frozen target mismatch"
        )

    manifest = load(
        RUN / "manifest.json"
    )

    qs = {
        x["question_id"]: x["question"]
        for x in load(
            BASE / "queries_24.jsonl"
        )
    }

    return (
        rows, bydoc, plans, shadows,
        manifest, qs, planpath, shadowpath
    )


def preflight():
    ledger = ReplayLedger()
    cache = FrozenRetrieval(
        TRACE_FILE, ledger
    )

    (
        rows, bydoc, plans, shadows,
        manifest, qs, pp, sp
    ) = assemble_prefix()

    verified = load(
        latest("o5c_hook_*/report.json")
    )

    if verified.get("status") != "PASS":
        raise RuntimeError(
            "O5c not passed"
        )

    if (
        verified["frozen_plan_sha256"] != sha256(pp)
        or verified["shadow_sha256"] != sha256(sp)
    ):
        raise RuntimeError(
            "Frozen plan/shadow hash differs "
            "from verified O5c"
        )

    for q in sorted(TARGETS):
        for turn in (1, 2):
            rr = rows[q][turn - 1]
            got = cache.lookup(
                q, turn, rr["retrieval_query"]
            )

            if canonical(got) != canonical(
                rr["retrieval_hits"]
            ):
                raise RuntimeError(
                    "Cache does not match original"
                )

        if len(
            plans[q]["oracle_additions"]
        ) not in (1, 2):
            raise RuntimeError(
                "Unexpected oracle additions"
            )

    if (
        manifest["loop"]["query_mode"]
        != "full_gap_v1"
    ):
        raise RuntimeError(
            "Wrong query mode"
        )

    if not isinstance(
        manifest.get("budget"), dict
    ):
        raise RuntimeError(
            "Budgets missing"
        )

    report = {
        "status": "DRY_RUN_PASS",
        "targets": sorted(TARGETS),
        "retrievals_checked": 4,
        "model_loads": 0,
        "gpu_calls": 0,
        "remote_api_calls": 0,
        "generation_cap": MAX_GENERATIONS,
        "manifest_sha256": sha256(
            RUN / "manifest.json"
        ),
        "plan_sha256": sha256(pp),
        "shadow_sha256": sha256(sp),
        "trace_sha256": sha256(TRACE_FILE),
    }

    return (
        ledger, cache, rows, bydoc,
        plans, shadows, manifest, qs, report
    )


def run_live(data, approval):
    (
        ledger, cache, rows, bydoc,
        plans, shadows, manifest, qs, dry
    ) = data

    approval = Path(approval)
    permit = load(approval)

    expected = {
        "kind":
            "bridge_extractor_oracle_two_question_gpu0",
        "generation_cap": 16,
        "remote_api_cap": 0,
        "manifest_sha256":
            dry["manifest_sha256"],
        "plan_sha256":
            dry["plan_sha256"],
    }

    for key, value in expected.items():
        if permit.get(key) != value:
            raise RuntimeError(
                "GPU approval mismatch: " + key
            )

    if permit.get("approved") is not True:
        raise RuntimeError(
            "GPU execution not approved"
        )

    import os
    if os.environ.get(
        "CUDA_VISIBLE_DEVICES"
    ) != "0":
        raise RuntimeError(
            "Require CUDA_VISIBLE_DEVICES=0"
        )

    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Visible GPU count must be exactly 1"
        )

    from medical_conflict_rag.model_ports import GenerationConfig

    budgets = {
        k: GenerationConfig(**v)
        for k, v in manifest["budget"].items()
    }

    modelpaths = manifest["model_paths"]

    out = R / "artifacts/oracle_audits" / (
        "o6_live_" +
        datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ"
        )
    )
    out.mkdir(
        parents=True, exist_ok=False
    )

    calls = (
        out / "model_calls.jsonl"
    ).open("x", encoding="utf-8")
    tracefile = (
        out / "traces.jsonl"
    ).open("x", encoding="utf-8")

    results = []
    current = {"qid": None}

    def sink(record):
        calls.write(
            json.dumps(
                {
                    "question_id": current["qid"],
                    **record
                },
                ensure_ascii=False
            ) + "\n"
        )
        calls.flush()

    gate = GenerationGate(ledger)
    original_pipeline = ADAPTER.run_pipeline

    try:
        setr = gate.wrap(
            TransformersChatBackend.from_local(
                Path(modelpaths["setr"]),
                asset_id="setr_round3_epoch1",
                model_type="llama",
                device="cuda:0",
                compute_dtype="bfloat16",
                call_sink=sink
            )
        )

        qwen = gate.wrap(
            TransformersChatBackend.from_local(
                Path(modelpaths["qwen"]),
                asset_id="qwen3_4b_instruct_2507",
                model_type="qwen3",
                device="cuda:0",
                compute_dtype="bfloat16",
                call_sink=sink
            )
        )

        roles = QwenRoles(
            qwen,
            {
                k: budgets[k]
                for k in (
                    "extractor", "judge", "reasoner"
                )
            },
            citation_id_mode="call_local",
            document_order_mode="per_turn"
        )

        roles.backend = SourceContextBackend(
            qwen,
            bydoc,
            WikiSourceCatalog(bydoc)
        )

        ADAPTER.run_pipeline = (
            pipeline_oracle_bridge.run_pipeline
        )

        for q in sorted(TARGETS):
            current["qid"] = q
            base = CachedBase(
                q, cache, roles,
                SetRSelector(
                    setr, budgets["setr"]
                )
            )

            ports = MixedPorts(
                base, rows[q], plans[q], ledger
            )
            ports.frozen_oracle_view = shadows[q][
                "oracle_judge_evidence"
            ]
            current_traces = []

            def trace_sink(trace):
                current_traces.append(
                    copy.deepcopy(trace)
                )
                tracefile.write(
                    json.dumps(
                        {
                            "question_id": q,
                            **trace
                        },
                        ensure_ascii=False
                    ) + "\n"
                )
                tracefile.flush()

            status = "completed"
            error = None

            try:
                state = ADAPTER.run_gap_pipeline(
                    q,
                    qs[q],
                    LoopConfig(
                        **manifest["loop"]
                    ),
                    ports,
                    trace_sink=trace_sink
                )
                answer = state.final_answer
                stop = state.stop_reason

            except ReplayBlocked as exc:
                status = exc.reason
                error = exc.detail
                answer = None
                stop = None

            except Exception as exc:
                status = "failed"
                error = (
                    f"{type(exc).__name__}: {exc}"
                )
                answer = None
                stop = None
                ledger.record(
                    "question_failed",
                    question_id=q,
                    error=error
                )

            if ports.oracle_calls != 1:
                status = "injection_not_verified"
                answer = None

            if (
                ports.expected_views
                and canonical(
                    ports.expected_views[0]
                ) != canonical(
                    shadows[q]["oracle_judge_evidence"]
                )
            ):
                status = "oracle_view_mismatch"
                answer = None

            results.append({
                "question_id": q,
                "status": status,
                "answer": answer,
                "stop_reason": stop,
                "error": error,
                "oracle_injections":
                    ports.oracle_calls,
                "trace_count":
                    len(current_traces)
            })

            # Unexpected errors abort the entire batch.
            # A cache miss is an expected, recorded limitation;
            # the other approved question can still be attempted.
            if status not in (
                "completed",
                "blocked_new_retrieval"
            ):
                ledger.record(
                    "batch_aborted",
                    question_id=q,
                    reason=status
                )
                break

    finally:
        ADAPTER.run_pipeline = original_pipeline
        calls.close()
        tracefile.close()

        ledger.save(
            out / "events.jsonl"
        )

        (
            out / "report.json"
        ).write_text(
            json.dumps(
                {
                    "status":
                        "LIVE_ATTEMPT_RECORDED",
                    "results": results,
                    "generation_attempts":
                        gate.attempts,
                    "remote_api_calls": 0,
                    "approval_file":
                        str(approval),
                    "dry_run": dry,
                },
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

    print(
        json.dumps(
            {
                "results": results,
                "generation_attempts":
                    gate.attempts,
                "output": str(out)
            },
            ensure_ascii=False,
            indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["dry-run", "live"],
        default="dry-run"
    )
    parser.add_argument("--approval")

    args = parser.parse_args()
    data = preflight()

    print(
        json.dumps(
            data[-1],
            ensure_ascii=False,
            indent=2
        )
    )

    if args.mode == "live":
        if not args.approval:
            raise SystemExit(
                "STOP: explicit approval file required"
            )
        run_live(data, args.approval)
