#!/usr/bin/env python3
"""O6 replay guards: frozen retrieval and bounded model generation.

This module never creates a network client or loads a model.
GPU execution is NOT authorized by this module.
"""
import copy
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/data/wyt/medical_conflict_rag")
BASE = ROOT / (
    "artifacts/runs/03_benchmark/hotpotqa/"
    "g2_diagnostic_24_20261128_01"
)
TRACE_FILE = BASE / "live_full_24/traces.jsonl"

TARGETS = {
    "5a735bae55429901807dafef",
    "5ab296a6554299194fa93415",
}
MAX_GENERATIONS = 16
ROLES = {"setr", "extractor", "judge", "reasoner"}


class ReplayBlocked(RuntimeError):
    def __init__(self, reason, detail):
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class ReplayLedger:
    def __init__(self):
        self.events = []

    def record(self, event, **fields):
        self.events.append({
            "time_utc": utc_now(),
            "event": event,
            **fields,
        })

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            for row in self.events:
                f.write(json.dumps(
                    row, ensure_ascii=False
                ) + "\n")


class FrozenRetrieval:
    """Only exact historical (qid, turn, query) replay."""

    def __init__(self, trace_path, ledger):
        self.ledger = ledger
        self.cache = {}
        self.trace_sha256 = sha256(trace_path)

        with trace_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                t = json.loads(line)
                qid = str(t["question_id"])
                if qid not in TARGETS:
                    continue

                turn = t["turn"]
                query = t["retrieval_query"]

                if type(turn) is not int or turn < 1:
                    raise ValueError("Invalid historical turn")
                if not isinstance(query, str):
                    raise ValueError("Invalid historical query")
                if not isinstance(t["retrieval_hits"], list):
                    raise ValueError("Missing historical hits")

                key = (qid, turn)
                if key in self.cache:
                    raise ValueError(
                        f"Duplicate historical retrieval: {key}"
                    )

                self.cache[key] = {
                    "query": query,
                    "hits": t["retrieval_hits"],
                }

        for qid in TARGETS:
            turns = sorted(
                turn for q, turn in self.cache if q == qid
            )
            if turns != [1, 2, 3, 4]:
                raise ValueError(
                    f"Unexpected historical turns: {qid} {turns}"
                )

    def lookup(self, qid, turn, query):
        qid = str(qid)

        if qid not in TARGETS:
            self.ledger.record(
                "retrieval_blocked",
                reason="unapproved_question",
                question_id=qid, turn=turn,
            )
            raise ReplayBlocked(
                "unapproved_question", qid
            )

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


class GenerationGate:
    """Shared limit across SetR and Qwen generation backends."""

    def __init__(self, ledger, max_calls=MAX_GENERATIONS):
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("Invalid generation cap")
        self.ledger = ledger
        self.max_calls = max_calls
        self.attempts = 0

    def wrap(self, backend):
        gate = self

        class GuardedBackend:
            def __init__(self):
                self.backend = backend

            def __getattr__(self, name):
                return getattr(self.backend, name)

            def generate(self, messages, *, role, config):
                if role not in ROLES:
                    raise ReplayBlocked(
                        "unapproved_role", str(role)
                    )

                if gate.attempts >= gate.max_calls:
                    gate.ledger.record(
                        "generation_blocked",
                        reason="generation_cap",
                        role=role,
                        attempts=gate.attempts,
                    )
                    raise ReplayBlocked(
                        "generation_cap",
                        f"{gate.attempts}/{gate.max_calls}"
                    )

                # Count BEFORE calling the backend. Failed calls
                # still consume budget; no automatic retry.
                gate.attempts += 1
                number = gate.attempts

                gate.ledger.record(
                    "generation_started",
                    call_number=number,
                    role=role,
                )

                try:
                    result = self.backend.generate(
                        messages, role=role, config=config
                    )
                except Exception as exc:
                    gate.ledger.record(
                        "generation_failed",
                        call_number=number,
                        role=role,
                        error_type=type(exc).__name__,
                        error=str(exc)[:500],
                    )
                    raise

                gate.ledger.record(
                    "generation_completed",
                    call_number=number,
                    role=role,
                )
                return result

        return GuardedBackend()


def self_test():
    ledger = ReplayLedger()
    cache = FrozenRetrieval(TRACE_FILE, ledger)

    checked = 0
    for (qid, turn), record in sorted(cache.cache.items()):
        hits = cache.lookup(
            qid, turn, record["query"]
        )
        if hits != record["hits"]:
            raise AssertionError("Historical hits changed")
        checked += 1

    # Deliberately try a divergent query.
    qid = sorted(TARGETS)[0]
    old = cache.cache[(qid, 3)]["query"]
    try:
        cache.lookup(qid, 3, old + " [DIVERGENT]")
    except ReplayBlocked as exc:
        if exc.reason != "blocked_new_retrieval":
            raise
    else:
        raise AssertionError(
            "Divergent retrieval was not blocked"
        )

    # Use a fake backend: absolutely no model loading.
    class FakeBackend:
        def generate(self, messages, *, role, config):
            return {"fake": True, "role": role}

    gate = GenerationGate(ledger)
    guarded = gate.wrap(FakeBackend())

    for _ in range(MAX_GENERATIONS):
        guarded.generate(
            [], role="judge", config=None
        )

    try:
        guarded.generate(
            [], role="judge", config=None
        )
    except ReplayBlocked as exc:
        if exc.reason != "generation_cap":
            raise
    else:
        raise AssertionError("Generation cap failed")

    output = ROOT / "artifacts/oracle_audits" / (
        "o6a_guard_" +
        datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ"
        )
    )
    output.mkdir(parents=True, exist_ok=False)

    report = {
        "phase": "O6a",
        "status": "CPU_GUARDS_PASS",
        "historical_retrievals_checked": checked,
        "divergent_query_blocked": True,
        "generation_cap_enforced": True,
        "generation_cap": MAX_GENERATIONS,
        "fake_generations": gate.attempts,
        "real_generations": 0,
        "remote_api_calls": 0,
        "trace_sha256": cache.trace_sha256,
        "gpu_execution_approved": False,
        "limitations": [
            "Guard integration with live ports pending",
            "Actual GPU generation not tested",
            "Source-context wrapper not tested",
        ],
    }

    (output / "report.json").write_text(
        json.dumps(
            report, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    ledger.save(output / "events.jsonl")

    print("=== O6a REPLAY SAFETY TEST ===")
    print(json.dumps(
        report, ensure_ascii=False, indent=2
    ))
    print("OUTPUT_DIR=", output)


if __name__ == "__main__":
    self_test()
