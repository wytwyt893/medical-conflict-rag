"""Measure real frozen partner/base-Judge inputs with Llama tokenizer; no inference."""
from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tomllib

from download_model import ROOT, TARGET
from ports import DownstreamRouter, measure_input
from medical_conflict_rag.contracts import RawOutput
from medical_conflict_rag.generation import GenerationConfig

FREEZE = ROOT / 'artifacts/runs/03_benchmark/evidence_audit_v1/freeze_20261118_02'


def row_digest(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def historical_requests(per_dataset=5):
    groups, needed = defaultdict(list), defaultdict(dict)
    with (FREEZE / 'final_predictions.jsonl').open() as source:
        for line in source:
            row = json.loads(line)
            if row['group'] != 'G2' or len(groups[row['dataset']]) >= per_dataset:
                continue
            groups[row['dataset']].append(row['question_id'])
            for ref in row['call_refs']:
                key=(ref['path'],ref['line'])
                needed[ref['path']][ref['line']]={'dataset':row['dataset'],'question_id':row['question_id'],**ref}
    requests=[]
    for relative, lines in needed.items():
        with (ROOT / relative).open() as source:
            for number,line in enumerate(source,1):
                if number > max(lines):
                    break
                if number not in lines:
                    continue
                row=json.loads(line);ref=lines[number]
                if row_digest(row) != ref['row_sha256']:
                    raise ValueError('Historical model call changed')
                if row['role'] in ('extractor','judge','reasoner'):
                    requests.append({'dataset':ref['dataset'],'question_id':ref['question_id'],
                        'role':row['role'],'messages':row['messages'],
                        'source_ref':{'path':relative,'line':number,'row_sha256':ref['row_sha256']}})
    return dict(groups), requests


class NoInferenceBackend:
    model_weights_loaded=False
    variant='base'
    def __init__(self):
        self.inputs=[]
    def generate(self,messages,*,role,config):
        self.inputs.append((role,messages))
        # This fixture is only for CPU routing; it is never parsed as a medical prediction.
        return RawOutput('{"cpu_routing_fixture":true}')


def main(output):
    output.mkdir(parents=True,exist_ok=False)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(TARGET),local_files_only=True,trust_remote_code=False)
    config=tomllib.loads(Path(__file__).with_name('partner_llama.toml').read_text())
    budgets={role:GenerationConfig(**b) for role,b in config['generation'].items()}
    groups,requests=historical_requests()
    llama,judge=NoInferenceBackend(),NoInferenceBackend()
    ledger=[];router=DownstreamRouter(llama,judge,sink=ledger.append)
    counts=defaultdict(Counter)
    with (output/'requests.jsonl').open('x') as saved:
        for row in requests:
            role=row['role']
            if role in budgets:
                stats=measure_input(tokenizer,row['messages'],budgets[role])
                counts[row['dataset']][role+'_calls']+=1
                counts[row['dataset']][role+'_over_7168']+=not stats['fits']
                counts[row['dataset']][role+'_max_tokens']=max(counts[row['dataset']][role+'_max_tokens'],stats['input_tokens'])
            else:
                stats={'judge_model':'original_qwen3_4b','profile':'pipeline_json','messages_unchanged':True}
            budget=budgets.get(role,GenerationConfig(32768,36864,1024))
            router.generate(row['messages'],role=role,config=budget)
            seen=judge.inputs[-1] if role=='judge' else llama.inputs[-1]
            if seen!=(role,row['messages']):
                raise ValueError('Role routing changed original model input')
            saved.write(json.dumps({**row,'cpu_measurement':stats},ensure_ascii=False)+'\n')
    result={'status':'cpu_routing_and_input_measurement_only','question_selection':'first five frozen G2 questions per dataset, without checking answer/outcome',
        'question_ids':groups,'counts':dict(counts),'requests':len(requests),
        'judge_input_byte_equivalent':True,'llama_roles':['extractor','reasoner'],'setr_unchanged':True,
        'tokenizer_directory':str(TARGET),'model_loaded':False,'gpu_used':False,'api_calls':0,
        'warning':'Frozen prompts only test compatibility. No new predictions or improvement claims; oversized inputs remain blocked, not truncated.'}
    with (output/'interface_check.json').open('x') as handle:
        json.dump(result,handle,ensure_ascii=False,indent=2);handle.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='question_ids'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.resolve().relative_to((ROOT/'artifacts/runs/02_research/19_llama_downstream_ablation').resolve())
    main(args.output)
