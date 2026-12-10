import time
from util import *
from evaluation import evaluate
from pipeline import process
from definitions import DEFS

def main():
    assert not (ROOT/"configs/frozen_pipeline.json").exists()
    test=(ROOT/"logs/cpu_tests.txt").read_text()
    assert "Ran 13 tests" in test and test.strip().endswith("OK")
    refs=lines(ROOT/"data/dev_gold.jsonl")
    cut=read(ROOT/"configs/alignment.json")["threshold"]
    legacy_check={}
    for m in CFG["models"]:
        rec=[read(HIST/m/"raw"/(g["evidence_id"]+".json")) for g in refs]
        for enabled in (False,True):
            rows=[process(r,g,enabled) for r,g in zip(rec,refs)]
            metrics,errors,base=evaluate(refs,rows,cut)
            legacy_check[f"{m}/{int(enabled)}"]={k:metrics[k] for k in ("Identity F1","Semantic Field F1","Legacy Claim F1","Legacy Field F1")}
            if not enabled:
                old=read(HIST/m/"base_report.json")
                assert all(base[k]==old[k] for k in ("claim_match_proxy","field_match_proxy","source_locatability"))
    save(ROOT/"reports/historical_regression.json",legacy_check)
    checkpoint("1.2","passed",["prompts/extraction_p2.txt"],["prompts/extraction_p3.txt"],["P2 verbatim prefix, same eleven fields"],["Dev-only rule changes"],[],"1.3")
    checkpoint("1.3","passed",["scripts/09_claim_repair.py"],["scripts/pipeline.py","tests/test_pipeline.py"],["idempotence, provenance, malformed records, scope"],["R4 only for locally bound core, R2 only literal result"],["conservative abstention"],"1.4")
    checkpoint("1.4","passed",["data/dev_gold.jsonl"],["scripts/evaluation.py","configs/alignment.json","reports/metric_definitions.json","reports/historical_regression.json","logs/cpu_tests.txt"],["legacy metrics reproduce both models; CPU challenge tests passed"],["calibration restricted to original dev"],["semantic equivalence beyond proxies and true splitting require review"],"1.5")
    files=[*sorted((ROOT/"scripts").glob("*.py")),*sorted((ROOT/"configs").glob("*.json")),*sorted((ROOT/"prompts").glob("*.txt")),
           ROOT/"reports/metric_definitions.json",ROOT/"tests/test_pipeline.py",ROOT/"handoff_stage1.md",ROOT/"run_manifest.json"]
    save(ROOT/"configs/frozen_pipeline.json",{str(p.relative_to(ROOT)):sha(p) for p in files})
    checkpoint("1.5","passed",["reports/historical_regression.json"],["handoff_stage1.md","configs/frozen_pipeline.json"],
               ["both arms share one raw generation, strict source validation after repair"],["no parameter or checkpoint changes"],["weak semantic proxies are disclosed"],"2.1")
if __name__=="__main__": main()

