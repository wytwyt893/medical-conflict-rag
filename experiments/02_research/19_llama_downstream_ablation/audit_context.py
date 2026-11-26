"""CPU-only: measure fixed historical inputs using the original Llama3 tokenizer.

Read frozen call references, never feed answers/labels into any model. These are
counterfactual input-fit diagnostics, not new Llama QA trajectories or scores.
"""
from collections import Counter, defaultdict
from importlib import import_module
from pathlib import Path
import argparse
import hashlib
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
P=import_module('experiments.02_research.19_llama_downstream_ablation.run_public_qa')
ROOT=P.ROOT
FREEZE=ROOT/'artifacts/runs/03_benchmark/evidence_audit_v1/freeze_20261118_02'


def digest(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def run(output):
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(P.model_paths()['llama']),local_files_only=True,trust_remote_code=False)
    selected=defaultdict(list);wanted=defaultdict(dict)
    for row in P.read_jsonl(FREEZE/'final_predictions.jsonl'):
        key=(row['group'],row['dataset'])
        if row['group'] not in ('G1','G2','G3') or len(selected[key])>=5:continue
        selected[key].append(row['question_id'])
        for ref in row['call_refs']:
            identity=(row['group'],row['dataset'],row['question_id'])
            wanted[ref['path']].setdefault(ref['line'],[]).append((identity,ref['row_sha256']))
    measured=[];found=set();groups=defaultdict(Counter)
    for path,lines in wanted.items():
        for number,call in enumerate(P.read_jsonl(ROOT/path),1):
            if number>max(lines):break
            if number not in lines:continue
            if any(digest(call)!=sha for _,sha in lines[number]):raise ValueError('Historical call changed')
            found.add((path,number))
            if call['role'] not in ('extractor','reasoner'):continue
            stats=P.DOWNSTREAM.measure_input(tokenizer,call['messages'],P.BUDGETS[call['role']])
            for (group,dataset,qid),sha in lines[number]:
                k=(group,dataset,call['role']);groups[k]['calls']+=1
                groups[k]['over_7168']+=not stats['fits']
                groups[k]['max_input_tokens']=max(groups[k]['max_input_tokens'],stats['input_tokens'])
                measured.append(dict(group=group,dataset=dataset,question_id=qid,role=call['role'],
                    **stats,source_ref=dict(path=path,line=number,row_sha256=sha)))
    if len(found)!=sum(map(len,wanted.values())):raise ValueError('Historical references missing')
    output.mkdir(parents=True,exist_ok=False)
    for row in measured:P.append(output/'measurements.jsonl',row)
    result=dict(scope='first5_per_dataset_per_frozen_group_no_outcome_selection',
        historical_groups=dict(G1='BGE/baseQwenJudge',G2='partner/baseQwenJudge',G3='partner/LoRAQwenJudge'),
        rows=[dict(group=g,dataset=d,role=r,**v) for (g,d,r),v in sorted(groups.items())],
        question_ids=[dict(group=g,dataset=d,ids=ids) for (g,d),ids in selected.items()],
        affected_questions=len({(r['group'],r['dataset'],r['question_id']) for r in measured if not r['fits']}),
        measured_questions=sum(map(len,selected.values())),input_limit=7168,reserved_output_tokens=1024,
        tokenizer=str(P.model_paths()['llama']),labels_sent_to_model=False,model_calls=0,gpu_used=False,api_calls=0,
        limitation='Historical Qwen evidence only. Does not predict Llama new selections, later turns or accuracy. No population-wide rate claim.')
    P.write_json(output/'context_audit.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('question_ids','tokenizer')},ensure_ascii=False))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--output',type=Path,required=True)
    p=a.parse_args();p.output.resolve().relative_to(ROOT/'artifacts/runs/02_research/19_llama_downstream_ablation')
    run(p.output.resolve())
