#!/usr/bin/env python3
"""O5c: CPU-only Extractor Oracle hook integration test."""
import sys, json, hashlib, dataclasses
from pathlib import Path
from datetime import datetime, timezone

R = Path("/data/wyt/medical_conflict_rag")
A = R / "artifacts/oracle_audits"
sys.path.insert(0, str(R / "experiments/oracle_bridge"))

import o5b_zero_injection as z
from medical_conflict_rag.contracts import Evidence

def latest(pattern):
    paths = sorted(A.glob(pattern))
    if not paths:
        raise SystemExit("STOP: missing " + pattern)
    return paths[-1]

planfile = latest("o4b_frozen_*/injection_plan.json")
shadowfile = latest("o4c_shadow_*/shadow_views.json")

plans = {
    p["question_id"]: p
    for p in json.loads(planfile.read_text(encoding="utf-8"))
}
shadows = {
    p["question_id"]: p
    for p in json.loads(shadowfile.read_text(encoding="utf-8"))
}

class JudgeBoundary(Exception):
    """Intentional stop before real turn-2 Judge."""

class OraclePorts(z.RecordedPorts):
    def __init__(self, rows, plan):
        super().__init__(rows)
        self.plan = plan
        self.injected_ids = []
        self.captured_judge_view = None
        self.oracle_calls = 0

    def oracle_sentence_additions(
        self, question_id, turn, sentences, picked
    ):
        if question_id != self.plan["question_id"]:
            raise RuntimeError("Oracle question mismatch")

        if turn != 2:
            return ()

        if self.oracle_calls != 0:
            raise RuntimeError("Repeated Oracle injection")

        self.oracle_calls += 1

        wanted = {
            x["sentence_local_id"]: x["evidence"]
            for x in self.plan["oracle_additions"]
        }

        registry = {s.local_id: s for s in sentences}
        picked_ids = {s.local_id for s in picked}

        if not set(wanted) <= set(registry):
            raise RuntimeError("Oracle sentence missing")

        if set(wanted) & picked_ids:
            raise RuntimeError(
                "Oracle sentence was already selected"
            )

        documents = {
            str(h["candidate"]["candidate_id"]):
            z.candidate_from_json(h["candidate"])
            for h in self.current()["retrieval_hits"]
        }

        additions = []
        for sid in sorted(wanted):
            sentence = registry[sid]
            candidate = documents.get(sentence.candidate_id)

            if candidate is None:
                raise RuntimeError(
                    "Oracle candidate missing from retrieved batch"
                )

            generated = Evidence.from_sentence(
                sentence, candidate
            )
            expected = wanted[sid]

            if z.canonical(dataclasses.asdict(generated)) != (
                z.canonical({
                    k: expected[k]
                    for k in (
                        "evidence_id", "candidate_id",
                        "start", "end", "text", "source"
                    )
                })
            ):
                raise RuntimeError(
                    "Frozen Evidence identity mismatch"
                )

            additions.append(sentence)
            self.injected_ids.append(sid)

        return tuple(additions)

    def judge(self, question, evidence):
        if self.current()["turn"] == 2:
            self.captured_judge_view = [
                dataclasses.asdict(e) for e in evidence
            ]
            raise JudgeBoundary(
                "Expected turn-2 Judge boundary"
            )

        return super().judge(question, evidence)


results = []

for qid, plan in plans.items():
    rows = sorted(
        z.by_q[qid], key=lambda t: t["turn"]
    )
    ports = OraclePorts(rows, plan)

    question = z.query_rows[qid]["question"]

    try:
        z.oracle.run_pipeline(
            qid, question, z.config, ports
        )
        raise RuntimeError(
            "Pipeline did not reach expected Judge boundary"
        )
    except JudgeBoundary:
        pass

    if ports.oracle_calls != 1:
        raise RuntimeError(
            "Oracle injection count mismatch"
        )

    expected_ids = sorted(
        x["sentence_local_id"]
        for x in plan["oracle_additions"]
    )

    if sorted(ports.injected_ids) != expected_ids:
        raise RuntimeError(
            "Injected sentence IDs mismatch"
        )

    expected_view = shadows[qid]["oracle_judge_evidence"]

    if z.canonical(ports.captured_judge_view) != (
        z.canonical(expected_view)
    ):
        raise RuntimeError(
            f"Oracle Judge view differs from O4c: {qid}"
        )

    if ports.calls[-1] != ("extractor", 2):
        raise RuntimeError(
            "Unexpected call sequence"
        )

    results.append({
        "question_id": qid,
        "intervention_turn": 2,
        "injected_sentence_ids": ports.injected_ids,
        "oracle_judge_evidence_count":
            len(ports.captured_judge_view),
        "matches_O4c_shadow": True,
        "status": "PASS"
    })

out = A / (
    "o5c_hook_" +
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
out.mkdir(parents=True, exist_ok=False)

report = {
    "phase": "O5c",
    "status": "PASS",
    "targets": results,
    "frozen_plan_sha256": hashlib.sha256(
        planfile.read_bytes()
    ).hexdigest(),
    "shadow_sha256": hashlib.sha256(
        shadowfile.read_bytes()
    ).hexdigest(),
    "live_runner_implementation_ready": True,
    "gpu_execution_approved": False,
    "gpu_calls": 0,
    "api_calls": 0
}

(out / "report.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n=== O5c ORACLE HOOK INTEGRATION ===")
print(json.dumps(
    report, ensure_ascii=False, indent=2
))
print("OUTPUT_DIR=", out)
