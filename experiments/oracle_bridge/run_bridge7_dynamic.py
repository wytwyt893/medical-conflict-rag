#!/usr/bin/env python3
"""Bridge-7 dynamic Extractor Oracle. Real G2 retrieval, no retry."""
import copy, dataclasses, hashlib, json, os, sys, traceback
from pathlib import Path
from datetime import datetime, timezone
from types import SimpleNamespace

R = Path("/data/wyt/medical_conflict_rag")
E = R / "experiments/oracle_bridge"
B = R / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
P = R / "artifacts/oracle_audits/bridge24_oracle_prep_20261130T160957Z"
V = P / "extractor_attribution/verified_candidates/verified_sentences.json"

sys.path[:0] = [
    str(R/"src"), str(E),
    str(R/"experiments/03_benchmark/hotpotqa"),
    str(R/"experiments/03_benchmark/tempomed"),
    str(R/"experiments/03_benchmark/tempomed/partner_rag"),
]

import o6_live_runner as r
import run_g2_hotpotqa as g
from o6_replay_guards import ReplayLedger, GenerationGate, ReplayBlocked
from g2_qa_adapter import CandidateCatalog

def read(path):
    if path.suffix == ".jsonl":
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return json.loads(path.read_text(encoding="utf-8"))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str)+"\n", encoding="utf-8")

print("=== BRIDGE7 PREP ===", flush=True)

# Original two-question frozen Oracle is already independently verified.
old = r.preflight()
old_plans, old_shadows = old[4], old[5]
dry = old[-1]

verified = read(V)
assert len(verified) == 5
assert len({x["question_id"] for x in verified}) == 5

hist_path = B/"live_full_24/traces.jsonl"
hist = {}
for t in read(hist_path):
    hist.setdefault(t["question_id"], {})[int(t["turn"])] = t

gold = {x["question_id"]:x for x in read(B/"gold_offline_24.jsonl")}
questions = {x["question_id"]:x["question"] for x in read(B/"queries_24.jsonl")}
baseline = {x["question_id"]:x for x in read(B/"live_full_24/predictions.jsonl")}
manifest = read(B/"live_full_24/manifest.json")

assert sha(hist_path) == dry["trace_sha256"]
assert sha(B/"live_full_24/manifest.json") == dry["manifest_sha256"]

plans = copy.deepcopy(old_plans)
prefix = {q: 2 for q in old_plans}

for x in verified:
    q, turn = x["question_id"], int(x["turn"])
    assert q not in plans and turn == 1

    t = hist[q][turn]
    cid, sid = str(x["candidate_id"]), int(x["local_id"])
    assert cid in set(map(str,t["setr_selected_ids"]))
    assert sid not in set(map(int,json.loads(t["extractor_raw"]["text"])["evidence_global_ids"]))

    ss = [s for s in t["sentence_map"] if int(s["local_id"]) == sid and str(s["candidate_id"]) == cid]
    hits = [h["candidate"] for h in t["retrieval_hits"] if str(h["candidate"]["candidate_id"]) == cid]
    assert len(ss)==len(hits)==1

    s, candidate = ss[0], r.candidate_from_json(hits[0])
    assert candidate.text[s["start"]:s["end"]] == s["text"] == x["text"]
    assert r.canonical(hits[0]["source"]) == r.canonical(x["source"])

    ev = r.Evidence.from_sentence(SimpleNamespace(**s), candidate)
    ed = dataclasses.asdict(ev)
    assert all(z["evidence_id"] != ed["evidence_id"] for z in t["judge_evidence_view"])

    plans[q] = {
        "question_id": q,
        "injection_turn": 1,
        "oracle_additions": [{
            "sentence_local_id": sid,
            "candidate_id": cid,
            "evidence": ed
        }]
    }
    prefix[q] = 1

ids = sorted(plans)
assert len(ids)==7 and len(prefix)==7
assert all(q in questions and q in gold and 1 in hist[q] for q in ids)

# Original verified index binding, not a new index or new corpus.
old_manifest = read(g.OLD_RUN/"manifest.json")
bound = old_manifest["binding"]
bundle = Path(bound["bundle"])
bundle_manifest = read(bundle/"manifest.json")
g.verify_existing_index(bound, bundle_manifest)

API_CAP = 21
GEN_CAP = 80

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out = R/"artifacts/oracle_audits"/("bridge7_dynamic_"+stamp)
out.mkdir(parents=True, exist_ok=False)

save(out/"injection_plan.json", [plans[q] for q in ids])
save(out/"run_config.json", {
    "phase":"BRIDGE7_DYNAMIC_EXTRACTOR_ORACLE",
    "ids":ids, "injection_turns":prefix,
    "api_cap":API_CAP, "generation_cap":GEN_CAP,
    "physical_gpu":0, "topk":20,
    "manifest_sha256":sha(B/"live_full_24/manifest.json"),
    "trace_sha256":sha(hist_path),
    "verified_five_sha256":sha(V),
    "old_two_plan_sha256":dry["plan_sha256"],
    "new_plan_sha256":sha(out/"injection_plan.json"),
    "model_paths":manifest["model_paths"],
    "loop":manifest["loop"], "budgets":manifest["budget"],
    "retry":False
})

# Reuse the original, independently approved G2 retrieval scope.
# Do not create or alter an approval object.
original_approval_path = B / "retrieval_approval_104_gpu0.json"
approval = read(original_approval_path)

assert approval["approved"] is True
assert approval.get("closed") is not True
assert approval["binding"] == bound
assert approval["operations"] == ["retrieve"]
assert set(ids) <= set(approval["approved_query_ids"])

original_manifest = read(B / "live_full_24/manifest.json")
assert sha(original_approval_path) == original_manifest["approval_sha256"]

save(out/"retrieval_approval_reference.json", {
    "path": str(original_approval_path),
    "sha256": sha(original_approval_path),
    "original_limit": approval["max_api_requests"],
    "this_batch_max_requests": API_CAP,
    "note": "No new authorization or quota is created."
})

assert os.environ.get("CUDA_VISIBLE_DEVICES")=="0", "Set CUDA_VISIBLE_DEVICES=0"
os.environ.setdefault("PARTNER_RAG_BASE_URL",bound["base_url"])
assert os.environ["PARTNER_RAG_BASE_URL"]==bound["base_url"]

print("FROZEN_PLAN=7", flush=True)
print("API_CAP=",API_CAP,"GEN_CAP=",GEN_CAP,flush=True)
print("OUTPUT_DIR=",out,flush=True)

# Reuse G2's existing approved-index session and transport.
# If the partner service rejects the new scope, stop before GPU loading.
with g.collection_lock(bound):
    session = g.ExistingIndexSession(
        bundle,bound["collection"],bound["base_url"],
        bound["embedding_model_requested"],
        B/"live_retrieval_ledger",
        approval=approval,execute=True
    )
    retriever = g.S2gRetriever(
        session,out/"retrieval",query_ids=ids,
        topk=20,max_requests=API_CAP
    )
    catalog = CandidateCatalog(retriever.chunks)
    print("PARTNER_SESSION_READY",flush=True)

    ledger = ReplayLedger()
    gate = GenerationGate(ledger,max_calls=GEN_CAP)
    results = []
    calls = (out/"model_calls.jsonl").open("x",encoding="utf-8")
    traces = (out/"traces.jsonl").open("x",encoding="utf-8")
    current = {"qid":None}
    original_pipeline = r.ADAPTER.run_pipeline
    fatal = None

    def sink(record):
        calls.write(json.dumps(
            {"question_id":current["qid"],**record},
            ensure_ascii=False,default=str
        )+"\n")
        calls.flush()

    class HybridBase:
        """History before intervention; live G2 retrieval afterward."""
        def __init__(self,qid,roles,selector):
            self.qid=qid
            self.roles=roles
            self.selector=selector
            self.runtime={
                "model_weights_loaded":True,"gpu_used":True
            }

        def retrieve(self,query,turn):
            if turn <= prefix[self.qid]:
                t = hist[self.qid][turn]
                if query != t["retrieval_query"]:
                    raise RuntimeError("Historical prefix query mismatch")
                # Keep the original G2 retriever's turn counter aligned.
                retriever.last_turn=max(retriever.last_turn,turn)
                ledger.record(
                    "historical_prefix_retrieval",
                    question_id=self.qid,turn=turn,
                    hit_count=len(t["retrieval_hits"])
                )
                return tuple(r.hit_from_json(h) for h in t["retrieval_hits"])
            return retriever.retrieve(query,turn)

    class OraclePorts(r.MixedPorts):
        def select(self,question,candidates):
            if self.turn <= prefix[self.plan["question_id"]]:
                return super().select(question,candidates)
            return r.ExtractorGapPorts.select(self,question,candidates)

        def split(self,candidate):
            if self.turn <= prefix[self.plan["question_id"]]:
                return super().split(candidate)
            return self.base.roles.split(candidate)

        def extract(self,question,sentences):
            if self.turn <= prefix[self.plan["question_id"]]:
                return super().extract(question,sentences)
            return r.ExtractorGapPorts.extract(self,question,sentences)

        def judge(self,question,evidence):
            q=self.plan["question_id"]
            injection_turn=prefix[q]
            if self.turn < injection_turn:
                return r.RawOutput(**self.records[self.turn]["judge_raw"])

            if self.turn == injection_turn:
                view=[dataclasses.asdict(e) for e in evidence]
                if q in old_shadows:
                    assert r.canonical(view)==r.canonical(
                        old_shadows[q]["oracle_judge_evidence"]
                    ), "Original frozen Oracle view changed"
                else:
                    expected=self.plan["oracle_additions"][0]["evidence"]
                    byid={x["evidence_id"]:x for x in view}
                    assert expected["evidence_id"] in byid
                    assert r.canonical(byid[expected["evidence_id"]])==r.canonical(expected)
                    for x in self.records[self.turn]["judge_evidence_view"]:
                        assert x["evidence_id"] in byid
                        assert r.canonical(byid[x["evidence_id"]])==r.canonical(x)
                self.expected_views.append(view)
            return self.base.roles.judge(question,evidence)

        def oracle_sentence_additions(self,q,turn,sentences,picked):
            if turn != prefix[self.plan["question_id"]]:
                return ()
            if q != self.plan["question_id"] or self.oracle_calls:
                raise RuntimeError("Unexpected Oracle injection")
            rows=self.plan["oracle_additions"]
            registry={x.local_id:x for x in sentences}
            selected={x.local_id for x in picked}
            source_hits={
                str(h["candidate"]["candidate_id"]):r.candidate_from_json(h["candidate"])
                for h in self.records[turn]["retrieval_hits"]
            }
            additions=[]
            for item in rows:
                sid=int(item["sentence_local_id"])
                assert sid in registry and sid not in selected
                sentence=registry[sid]
                candidate=source_hits[str(sentence.candidate_id)]
                ev=r.Evidence.from_sentence(sentence,candidate)
                assert r.canonical(dataclasses.asdict(ev))==r.canonical(item["evidence"])
                additions.append(sentence)
            self.oracle_calls+=1
            ledger.record(
                "oracle_injected",question_id=q,turn=turn,
                sentence_ids=[x.local_id for x in additions]
            )
            return tuple(additions)

    try:
        import torch
        assert torch.cuda.device_count()==1

        from medical_conflict_rag.model_ports import GenerationConfig
        budgets={k:GenerationConfig(**v) for k,v in manifest["budget"].items()}
        modelpaths=manifest["model_paths"]

        print("LOADING_G2_MODELS",flush=True)
        setr_raw=r.TransformersChatBackend.from_local(
            Path(modelpaths["setr"]),
            asset_id="setr_round3_epoch1",model_type="llama",
            device="cuda:0",compute_dtype="bfloat16",call_sink=sink
        )
        qwen_raw=r.TransformersChatBackend.from_local(
            Path(modelpaths["qwen"]),
            asset_id="qwen3_4b_instruct_2507",model_type="qwen3",
            device="cuda:0",compute_dtype="bfloat16",call_sink=sink
        )
        # Ensure this is not a mock or a CPU backend.
        for name,backend in (("SetR",setr_raw),("Qwen",qwen_raw)):
            p=next(backend.model.parameters())
            assert p.device.type=="cuda",name+" not on GPU"

        setr=gate.wrap(setr_raw)
        qwen=gate.wrap(qwen_raw)
        roles=r.QwenRoles(
            qwen,
            {k:budgets[k] for k in ("extractor","judge","reasoner")},
            citation_id_mode="call_local",
            document_order_mode="per_turn"
        )
        roles.backend=r.SourceContextBackend(
            qwen,catalog,r.WikiSourceCatalog(catalog)
        )
        r.ADAPTER.run_pipeline=r.pipeline_oracle_bridge.run_pipeline

        for qid in ids:
            current["qid"]=qid
            retriever.begin_question(qid,questions[qid])
            base=HybridBase(
                qid,roles,r.SetRSelector(setr,budgets["setr"])
            )
            ports=OraclePorts(
                base,
                [hist[qid][t] for t in sorted(hist[qid])],
                plans[qid],ledger
            )
            item={"question_id":qid,"status":"completed","error":None,
                  "answer":None,"stop_reason":None}
            local_traces=[]

            def trace_sink(t):
                row={"question_id":qid,**copy.deepcopy(t)}
                local_traces.append(row)
                traces.write(json.dumps(row,ensure_ascii=False,default=str)+"\n")
                traces.flush()

            try:
                state=r.ADAPTER.run_gap_pipeline(
                    qid,questions[qid],
                    r.LoopConfig(**manifest["loop"]),
                    ports,trace_sink=trace_sink
                )
                item["answer"]=state.final_answer
                item["stop_reason"]=state.stop_reason
                if state.stop_reason=="critical_retrieval_error":
                    item["status"]="retrieval_error"
            except ReplayBlocked as exc:
                item["status"]=exc.reason
                item["error"]=exc.detail
            except Exception as exc:
                item["status"]="failed"
                item["error"]=repr(exc)
                item["traceback"]=traceback.format_exc()

            item["oracle_injections"]=ports.oracle_calls
            item["judge_view_verified"]=len(ports.expected_views)==1
            item["trace_count"]=len(local_traces)
            item["baseline_answer"]=baseline[qid].get("answer")
            item["gold_answers"]=gold[qid]["answers"]

            if item["oracle_injections"]!=1 or not item["judge_view_verified"]:
                item["status"]="oracle_invariant_failed"

            results.append(item)
            save(out/"partial_results.json",results)
            print("RESULT",json.dumps(item,ensure_ascii=False,default=str),flush=True)

            if item["status"]!="completed":
                # An unexpected failure stops the batch; no auto retry.
                fatal=item["status"]
                print("BATCH_STOP=",fatal,flush=True)
                break

    except Exception:
        fatal="runner_exception"
        (out/"runner_exception.txt").write_text(traceback.format_exc(),encoding="utf-8")
        print(traceback.format_exc(),flush=True)

    finally:
        r.ADAPTER.run_pipeline=original_pipeline
        calls.close()
        traces.close()
        ledger.save(out/"events.jsonl")
        save(out/"report.json",{
            "status":"failed" if fatal else "completed",
            "fatal_error":fatal,
            "results":results,
            "generation_attempts":gate.attempts,
            "generation_cap":GEN_CAP,
            "new_api_calls":retriever.calls,
            "api_cap":API_CAP,
            "approval_sha256":sha(original_approval_path),
            "plan_sha256":sha(out/"injection_plan.json")
        })
        print("=== FINAL REPORT ===",flush=True)
        print((out/"report.json").read_text(encoding="utf-8"),flush=True)
        print("OUTPUT_DIR=",out,flush=True)

    if fatal:
        sys.exit(1)
