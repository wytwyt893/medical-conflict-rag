"""CPU-only exact prompt lengths; no AutoModel import."""
import argparse
from pathlib import Path
from protocol import judge_messages, semantic_messages
from prepare import load, readl, save

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--model',required=True)
    a=p.parse_args();c=load(a.run/'config.json');m=c['models'][a.model]
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(m['path'],local_files_only=True,trust_remote_code=False)
    def count(messages):
        # Original Qwen4B instruct template; enabling false is a no-op there.
        text=t.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return len(t.encode(text,add_special_tokens=False))
    rows=readl(a.run/'runtime_inputs.jsonl');es=readl(a.run/'evidence_tasks.jsonl')
    lens={}
    for v in ['C3a','C3b','C3c']:
        lens[v]={e['task_id']:count(semantic_messages(e['question'],e['evidence'],v)) for e in es}
    if a.model=='4B':
        for v in ['C1','C2']:
            lens[v]={r['state_id']:count(judge_messages(r,v)) for r in rows}
    for v, ls in lens.items():
        budget=c['judge' if v in ['C1','C2'] else 'semantic']
        assert max(ls.values())<=budget['input_limit'],(v,'input_limit')
        assert max(ls.values())+budget['max_new_tokens']<=min(budget['context_limit'],m['native_context'])
    save(a.run/'preflight'/f'{a.model}.json',dict(model=a.model,passed=True,lengths=lens,
         maximum={v:max(ls.values()) for v,ls in lens.items()},weights_loaded=False,
         C3_judge_length='checked at runtime after structure exists; never truncate'))
    print('TOKEN_PREFLIGHT',a.model,{v:max(ls.values()) for v,ls in lens.items()},flush=True)

if __name__=='__main__':main()
