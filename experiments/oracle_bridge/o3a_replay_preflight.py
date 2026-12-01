#!/usr/bin/env python3
"""O3a: read-only minimal replay feasibility and cost audit."""
import json, hashlib, re
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

ROOT = Path("/data/wyt/medical_conflict_rag")
AUD = ROOT / "artifacts/oracle_audits"
BASE = ROOT / (
    "artifacts/runs/03_benchmark/hotpotqa/"
    "g2_diagnostic_24_20261128_01"
)
LIVE = BASE / "live_full_24"

TARGETS = [
    "5a735bae55429901807dafef",
    "5ab296a6554299194fa93415"
]

OUT = AUD / (
    "o3a_replay_" +
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)

def read(path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]
    return json.loads(path.read_text(encoding="utf-8"))

def latest(pattern):
    files = sorted(AUD.glob(pattern))
    if not files:
        raise SystemExit("STOP: missing artifact " + pattern)
    return files[-1]

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):
            h.update(block)
    return h.hexdigest()

facts_file = latest("o1e_*/facts.json")
format_file = latest("o2b_format_*/cases.json")
call_file = LIVE / "model_calls.jsonl"
trace_file = LIVE / "traces.jsonl"
manifest_file = LIVE / "manifest.json"

facts = read(facts_file)
formats = read(format_file)
calls = read(call_file)
traces = read(trace_file)

by_fact = defaultdict(list)
by_call = defaultdict(list)
by_trace = defaultdict(list)

for x in facts:
    by_fact[str(x["question_id"])].append(x)
for x in calls:
    by_call[str(x.get("question_id"))].append(x)
for x in traces:
    by_trace[str(x["question_id"])].append(x)

format_by_q = {
    str(x["question_id"]):x for x in formats
}

if not all(
    q in by_fact and q in by_trace and q in format_by_q
    for q in TARGETS
):
    raise SystemExit("STOP: incomplete target alignment")

def model_config(c):
    cfg = c.get("config") or {}
    if not isinstance(cfg, dict):
        cfg = {"raw_config":str(cfg)[:400]}
    return {
        "asset_id":c.get("asset_id"),
        "role":c.get("role"),
        "device":c.get("device"),
        "do_sample":c.get("do_sample"),
        "decoding_scope":c.get("decoding_scope"),
        "config":cfg
    }

def numeric(c, field):
    x = c.get(field)
    return x if isinstance(x,(int,float)) and not isinstance(x,bool) else None

def compact_call(c):
    return {
        "call":c.get("call"),
        "role":c.get("role"),
        "input_tokens":numeric(c,"input_tokens"),
        "output_tokens":numeric(c,"output_tokens"),
        "elapsed_seconds":numeric(c,"elapsed_seconds"),
        "peak_allocated_bytes":numeric(c,"peak_allocated_bytes"),
        "device":c.get("device")
    }

def summarize_role(items):
    result={}
    for role in sorted(set(str(x.get("role")) for x in items)):
        seq=[x for x in items if str(x.get("role"))==role]
        stat={"calls":len(seq)}
        for key in [
            "input_tokens","output_tokens","elapsed_seconds",
            "peak_allocated_bytes"
        ]:
            vals=[numeric(x,key) for x in seq]
            present=[v for v in vals if v is not None]
            stat[key]={
                "observed":len(present),
                "total":sum(present) if present else None,
                "max":max(present) if present else None
            }
        result[role]=stat
    return result

plans=[]
for q in TARGETS:
    ff=by_fact[q]
    tt=sorted(by_trace[q],key=lambda x:x["turn"])
    cc=by_call[q]
    missing=[]

    for f in ff:
        if f["quote_extracted_source_same_turn"]:
            continue
        eligible=sorted(
            [
                m for m in f.get("matches",[])
                if m.get("quote")
                and m.get("title")
                and m.get("selected")
            ],
            key=lambda m:m["turn"]
        )
        missing.append({
            "fact_index":f["fact_index"],
            "gold_title":f["gold_title"],
            "gold_sent_id":f["gold_sent_id"],
            "selected_source_matches":[
                {
                    "turn":m["turn"],
                    "candidate_id":m["candidate_id"]
                }
                for m in eligible
            ],
            "first_eligible_turn":
                eligible[0]["turn"] if eligible else None
        })

    eligible_turns=[
        f["first_eligible_turn"]
        for f in missing
        if f["first_eligible_turn"] is not None
    ]
    first=min(eligible_turns) if eligible_turns else None

    plan={
        "question_id":q,
        "baseline":{
            "em":format_by_q[q]["em_before"],
            "f1":format_by_q[q]["f1_before"],
            "formatted_em":format_by_q[q]["em_after"],
            "formatted_f1":format_by_q[q]["f1_after"],
            "stop_reason":format_by_q[q]["stop_reason"]
        },
        "original_trace_turns":[x["turn"] for x in tt],
        "missing_source_facts":missing,
        "proposed_first_intervention_turn":first,
        "call_stats":summarize_role(cc),
        "call_sequence":[compact_call(x) for x in cc],
        "model_configs_by_role":{
            role:next(
                model_config(x) for x in cc
                if str(x.get("role"))==role
            )
            for role in sorted(set(
                str(x.get("role")) for x in cc
            ))
        },
        "baseline_trace_at_intervention":{
            "turn":first,
            "keys":list(next(
                (t for t in tt if t["turn"]==first),{}
            ).keys()),
            "selected_ids":next(
                (t.get("setr_selected_ids",[])
                 for t in tt if t["turn"]==first),[]
            ),
            "extractor_evidence":next(
                ([
                    {
                        "evidence_id":e.get("evidence_id"),
                        "candidate_id":e.get("candidate_id"),
                        "start":e.get("start"),
                        "end":e.get("end"),
                        "text_preview":str(e.get("text",""))[:140]
                    }
                    for e in t.get("extracted_evidence",[])
                    if isinstance(e,dict)
                ] for t in tt if t["turn"]==first),[]
            )
        },
        "approval_state":"NOT_APPROVED",
        "replay_executed":False
    }
    plans.append(plan)

# Inspect targeted program sources without importing/running them.
source_names=[
    "experiments/03_benchmark/hotpotqa/run_g2_full.py",
    "experiments/03_benchmark/hotpotqa/run_g2_hotpotqa.py"
]
source_audit={}
pattern=re.compile(
    r"extractor|judge|reasoner|run_question|"
    r"max_turns|model_calls|evidence|generate|"
    r"parse_|resume|replay",re.I
)

for name in source_names:
    p=ROOT/name
    if not p.exists():
        source_audit[name]={"exists":False}
        continue
    lines=p.read_text(
        encoding="utf-8",errors="replace"
    ).splitlines()
    matches=[i for i,s in enumerate(lines) if pattern.search(s)]
    windows=set()
    for i in matches[:65]:
        windows.update(range(
            max(0,i-3),min(len(lines),i+5)
        ))
    source_audit[name]={
        "exists":True,
        "sha256":sha(p),
        "total_lines":len(lines),
        "matched_line_count":len(matches),
        "excerpts":[
            {"line":i+1,"text":lines[i][:240]}
            for i in sorted(windows)
        ]
    }

manifest = read(manifest_file) if manifest_file.exists() else None
all_stats=summarize_role([
    x for q in TARGETS for x in by_call[q]
])

audit={
    "phase":"O3a",
    "target_count":len(TARGETS),
    "targets":TARGETS,
    "frozen_formatter":"B1-v1 leading Yes/No rule",
    "baseline_B0":{"EM":8.3333,"F1":23.7849},
    "baseline_B1":{"EM":25.0,"F1":40.4516},
    "model_cost_observed_for_target_baselines":all_stats,
    "model_call_budget_for_replay":"PENDING_CODE_BOUNDARY_REVIEW",
    "gpu_memory_budget":"PENDING",
    "expected_runtime":"PENDING",
    "api_budget":"PENDING",
    "constraints":[
        "Do not treat historic call count as guaranteed replay count.",
        "Do not execute new calls without approval.",
        "Do not inject unavailable Gold into earlier stages.",
        "Replay downstream from the intervention point.",
        "Preserve candidate_id/evidence_id/source relationships.",
        "Preserve B0 raw and B1-v1 formatted answer scores.",
        "Stop rather than silently changing model or limits."
    ],
    "source_hashes":{
        str(p.relative_to(ROOT)):sha(p)
        for p in [facts_file,format_file,trace_file,call_file]
    },
    "gpu_calls":0,
    "api_calls":0
}

OUT.mkdir(parents=True,exist_ok=False)
for name,obj in [
    ("summary.json",audit),
    ("target_plans.json",plans),
    ("source_boundaries.json",source_audit),
    ("g2_manifest_snapshot.json",manifest)
]:
    (OUT/name).write_text(
        json.dumps(obj,ensure_ascii=False,indent=2,default=str),
        encoding="utf-8"
    )

print("=== O3a REPLAY AND COST PREFLIGHT ===")
print(json.dumps(audit,ensure_ascii=False,indent=2))
print("\n=== TARGET INTERVENTION WINDOWS ===")
for p in plans:
    print(json.dumps({
        "question_id":p["question_id"],
        "first_intervention_turn":
            p["proposed_first_intervention_turn"],
        "missing_facts":p["missing_source_facts"],
        "call_stats":p["call_stats"]
    },ensure_ascii=False,indent=2))
print("\n=== PROGRAM BOUNDARIES ===")
for name,obj in source_audit.items():
    print(name,"exists=",obj.get("exists"),
          "lines=",obj.get("total_lines"))
    for x in obj.get("excerpts",[])[:65]:
        print(f"{x['line']}: {x['text']}")
print("\nOUTPUT_DIR="+str(OUT))
print("SOURCE_BOUNDARIES="+str(OUT/"source_boundaries.json"))
print("TARGET_PLANS="+str(OUT/"target_plans.json"))
