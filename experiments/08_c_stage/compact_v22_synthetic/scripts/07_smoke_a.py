import os
import sys
import json
import time
import signal
import argparse
import traceback
from pathlib import Path

import torch
import transformers

ap = argparse.ArgumentParser()
ap.add_argument("--run",required=True)
ap.add_argument("--model",required=True)
args = ap.parse_args()

R = Path(args.run)
M = args.model
OUT = R/M

CFG = json.loads(
    (R/"configs/run_config.json").read_text()
)

SPEC = CFG["models"][M]
BUDGET = CFG["semantic"]

PROMPT = (
    R/"configs/extraction_p2.txt"
).read_text()

ROWS = [
    json.loads(x)
    for x in (
        R/"data/evidence.jsonl"
    ).read_text().splitlines()
    if x.strip()
]

def save(p,x):
    tmp = p.with_suffix(p.suffix+".tmp")
    tmp.write_text(
        json.dumps(x,ensure_ascii=False,indent=2)+"\n"
    )
    tmp.replace(p)

def log(*x):
    print(*x,flush=True)

def timeout(*_):
    raise TimeoutError("Generation exceeded 600 seconds")

signal.signal(signal.SIGALRM,timeout)

assert torch.cuda.device_count() == 1

log("MODEL:",M)
log("PATH:",SPEC["path"])
log("REVISION:",SPEC["revision"])
log("TORCH:",torch.__version__)
log("TRANSFORMERS:",transformers.__version__)
log("GPU:",torch.cuda.get_device_name(0))

t0 = time.monotonic()

tok = transformers.AutoTokenizer.from_pretrained(
    SPEC["path"],
    local_files_only=True
)

cfg = transformers.AutoConfig.from_pretrained(
    SPEC["path"],
    local_files_only=True
)

model = getattr(
    transformers,cfg.architectures[0]
).from_pretrained(
    SPEC["path"],
    local_files_only=True,
    torch_dtype=torch.bfloat16,
    device_map={"":0},
    attn_implementation="sdpa"
).eval()

native_context = getattr(
    getattr(cfg,"text_config",cfg),
    "max_position_embeddings"
)

torch.cuda.synchronize()

log("MODEL_LOADED seconds:",round(time.monotonic()-t0,2))

save(OUT/"runtime.json",{
    "model":M,
    "revision":SPEC["revision"],
    "architecture":cfg.architectures[0],
    "torch":torch.__version__,
    "transformers":transformers.__version__,
    "native_context":native_context,
    "cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),
    "load_seconds":time.monotonic()-t0
})

predictions = []
raw_dir = OUT/"raw"
raw_dir.mkdir(exist_ok=True)

for i,row in enumerate(ROWS):
    eid = row["evidence_id"]
    messages = [
        {"role":"system","content":PROMPT},
        {"role":"user","content":row["evidence"]}
    ]

    record = {
        "evidence_id":eid,
        "parse_ok":False,
        "claims":[],
        "input_tokens":0,
        "output_tokens":0,
        "seconds":0,
        "peak_GiB":0,
        "peak_reserved_GiB":0,
        "finish_reason":None,
        "error":None,
        "raw_text":""
    }

    try:
        ids = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False
        )

        n = len(ids)
        record["input_tokens"] = n

        if (
            n > BUDGET["input_limit"]
            or n+BUDGET["max_new_tokens"] >
            min(native_context,BUDGET["context_limit"])
        ):
            raise ValueError("Input exceeds budget")

        inp = torch.tensor([ids],device="cuda:0")

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        start = time.monotonic()

        signal.alarm(CFG["timeout_seconds"])

        try:
            with torch.inference_mode():
                out = model.generate(
                    input_ids=inp,
                    attention_mask=torch.ones_like(inp),
                    max_new_tokens=BUDGET["max_new_tokens"],
                    do_sample=False,
                    num_beams=1,
                    use_cache=True,
                    pad_token_id=(
                        tok.pad_token_id
                        if tok.pad_token_id is not None
                        else tok.eos_token_id
                    )
                )

            torch.cuda.synchronize()

        finally:
            signal.alarm(0)

        record["seconds"] = time.monotonic()-start

        new = out[0,n:].tolist()
        text = tok.decode(
            new,skip_special_tokens=True
        )

        record["raw_text"] = text
        record["output_tokens"] = len(new)

        record["peak_GiB"] = (
            torch.cuda.max_memory_allocated()/2**30
        )

        record["peak_reserved_GiB"] = (
            torch.cuda.max_memory_reserved()/2**30
        )

        eos = model.generation_config.eos_token_id
        eos = eos if isinstance(eos,list) else [eos]

        record["finish_reason"] = (
            "stop" if new and new[-1] in eos
            else "length" if len(new) >= BUDGET["max_new_tokens"]
            else "other"
        )

        # Strict JSON: no repair or Markdown stripping.
        try:
            obj = json.loads(text)

            if not isinstance(obj,dict):
                raise ValueError("Expected JSON object")

            if not isinstance(obj.get("claims"),list):
                raise ValueError("Expected claims array")

            record["parse_ok"] = True
            record["claims"] = obj["claims"]

        except Exception as e:
            record["error"] = "parse: "+str(e)

        del inp,out

    except Exception as e:
        signal.alarm(0)

        record["error"] = repr(e)
        record["finish_reason"] = "runtime_error"

        save(raw_dir/(eid+".json"),record)

        log("RUNTIME_ERROR",eid,repr(e))
        traceback.print_exc()

        # Stop on runtime failure instead of blindly continuing.
        sys.exit(2)

    save(raw_dir/(eid+".json"),record)

    predictions.append({
        "evidence_id":eid,
        "parse_ok":record["parse_ok"],
        "claims":record["claims"]
    })

    save(OUT/"progress.json",{
        "completed":i+1,
        "total":len(ROWS),
        "last_evidence":eid
    })

    log(
        f"[{i+1:02d}/{len(ROWS)}]",
        eid,
        "JSON="+str(record["parse_ok"]),
        "claims="+str(len(record["claims"])),
        "tokens="+str(record["output_tokens"]),
        "seconds="+str(round(record["seconds"],2)),
        "peak_GiB="+str(round(record["peak_GiB"],2)),
        "finish="+str(record["finish_reason"])
    )

    # Persist each completed call.
    with (OUT/"predictions.jsonl").open("a") as f:
        f.write(
            json.dumps(
                predictions[-1],ensure_ascii=False
            )+"\n"
        )
        f.flush()
        os.fsync(f.fileno())

    if i == 0:
        log("FIRST_REAL_INFERENCE_COMPLETED")

        # A malformed JSON is an experimental result,
        # not a runtime failure. Preserve it and continue.

log("INFERENCE_COMPLETE",len(predictions))
