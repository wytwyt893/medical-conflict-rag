from worker import messages
from util import *
from transformers import AutoTokenizer
def main():
    assert read(ROOT/"stage1_status.json")["1.5"]["status"]=="passed"
    lock=read(ROOT/"configs/frozen_pipeline.json")
    assert sha(ROOT/"handoff_stage1.md")==lock["handoff_stage1.md"]
    rows=lines(ROOT/"data/dev_blind.jsonl")
    refs=lines(ROOT/"data/dev_gold.jsonl")
    assert [r["evidence"] for r in rows]==[r["evidence"] for r in refs] and all(set(r)=={"evidence","evidence_id"} for r in rows)
    jobs=[dict(**r,chunk_id=g["chunk_id"],document_id=g["document_id"],prompt="P3") for r,g in zip(rows,refs)]
    save(ROOT/"data/dev_plan.json",jobs)
    save(ROOT/"configs/input_lock.json",{"dev_plan.json":sha(ROOT/"data/dev_plan.json")})
    prompt=(ROOT/"prompts/extraction_p3.txt").read_text()
    stats={}
    for m,s in CFG["models"].items():
        tok=AutoTokenizer.from_pretrained(s["path"],local_files_only=True)
        stats[m]=[len(tok.apply_chat_template(messages(prompt,r),tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)) for r in rows]
        assert max(stats[m])<=16384
    save(ROOT/"reports/dev_tokens.json",stats)
    checkpoint("2.1","running",["handoff_stage1.md","data/dev_blind.jsonl"],["data/dev_plan.json","reports/dev_tokens.json"],["24 IDs/texts identical; P3 fits both models"],["P2 uses unchanged raw records"],[],"2.2 after development gate")
if __name__=="__main__":main()

