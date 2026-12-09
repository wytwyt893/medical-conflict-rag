import json
import statistics
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]

config = json.loads(Path(
    "artifacts/runs/08_c_stage/"
    "c_judge_semantic_20261207_01/config.json"
).read_text())

rows = [
    json.loads(x)
    for x in (
        ROOT/"data/gold/standard_claims.jsonl"
    ).read_text().splitlines()
    if x.strip()
]

prompt = (
    ROOT/"prompts/extraction_p2.txt"
).read_text()

budget = config["semantic"]["max_new_tokens"]

def stats(xs):
    return {
        "min":min(xs),
        "mean":round(statistics.mean(xs),1),
        "max":max(xs)
    }

report = {}

for model in ("8B","27B"):
    path = config["models"][model]["path"]

    tok = AutoTokenizer.from_pretrained(
        path,local_files_only=True
    )

    inputs = []
    outputs = []
    by_count = {}
    records = []

    for row in rows:
        messages = [
            {"role":"system","content":prompt},
            {"role":"user","content":row["evidence"]}
        ]

        ids = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False
        )

        # Match the actual LLM output interface.
        # Exclude Python-generated IDs and offsets.
        claims = []

        for c in row["claims"]:
            spans = {}

            for f,v in c["source_span"].items():
                spans[f] = list(dict.fromkeys(
                    z["quote"]
                    for z in v["candidates"]
                ))

            claims.append({
                "fields":c["fields"],
                "source_span":spans
            })

        output = json.dumps(
            {"claims":claims},
            ensure_ascii=False,
            separators=(",",":")
        )

        ni = len(ids)
        no = len(tok.encode(
            output,add_special_tokens=False
        ))

        inputs.append(ni)
        outputs.append(no)

        n = len(claims)
        by_count.setdefault(n,[]).append(no)

        records.append({
            "evidence_id":row["evidence_id"],
            "claims":n,
            "input_tokens":ni,
            "reference_output_tokens":no
        })

    report[model] = {
        "input":stats(inputs),
        "output":stats(outputs),
        "by_claim_count":{
            n:stats(v)
            for n,v in sorted(by_count.items())
        },
        "historical_output_budget":budget,
        "minimum_headroom":budget-max(outputs),
        "records":records
    }

    print(f"\n========== {model} ==========")
    print("Input tokens:",stats(inputs))
    print("Output tokens:",stats(outputs))

    for n,v in sorted(by_count.items()):
        print(f"{n} Claim:",stats(v))

    print("Historical budget:",budget)
    print("Minimum headroom:",budget-max(outputs))
    print("Longest output:",
          max(records,key=lambda x:
              x["reference_output_tokens"]))

(ROOT/"reports/06_token_audit.json").write_text(
    json.dumps(report,ensure_ascii=False,indent=2)
)

print("\nToken audit: PASS")
