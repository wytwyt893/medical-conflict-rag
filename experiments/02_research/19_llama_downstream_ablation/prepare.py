"""CPU-only study preflight. Does not import a tokenizer, model, retriever or API client."""
from __future__ import annotations
import argparse,hashlib,json,tomllib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent

def load_plan():
    cfg=tomllib.loads((HERE/'study.toml').read_text())
    if any(cfg['runtime'].values()):
        raise ValueError('This preparation entry cannot authorize execution, download or training')
    if cfg['changed_roles']!=['extractor','reasoner'] or cfg['preserved_roles']!=['setr','judge']:
        raise ValueError('User-approved model-role boundary changed')
    if cfg['models']['treatment']['repo']!='meta-llama/Meta-Llama-3-8B-Instruct':
        raise ValueError('Do not silently substitute Llama-3.1 or another model')
    budget=cfg['budget_proposal']
    if (budget['extractor_reasoner_input_limit']+budget['extractor_reasoner_max_new_tokens']>
            budget['extractor_reasoner_context_limit'] or
            budget['extractor_reasoner_context_limit']>cfg['models']['treatment']['native_context_limit'] or
            budget['automatic_truncation']):
        raise ValueError('Llama3 native context exceeded or truncation silently enabled')
    wanted=[('G0','G1','bge','base'),('G1','G2','partner','base'),('G2','G3','partner','lora')]
    if [(g['name'],g['historical_name'],g['retriever'],g['judge_variant']) for g in cfg['groups']]!=wanted:
        raise ValueError('Historical group aliases or Judge identity changed')
    if cfg['partner_multihop']['allow_query_gold_or_document_whitelist']:
        raise ValueError('Evaluation labels and per-query source hints must remain offline')
    return cfg

def prepare():
    cfg=load_plan();root=ROOT/cfg['frozen_reference']
    metrics=json.loads((root/'metrics.json').read_text())['groups']
    data_ready={}
    for dataset in cfg['multihop_datasets']:
        path=ROOT/'artifacts/data/derived'/dataset/'s2g_v1_20261123/manifest.json'
        if path.exists():
            item=json.loads(path.read_text())
            data_ready[dataset]={'manifest':str(path.relative_to(ROOT)),
                'available_dev_questions':item['qa']['splits']['validation']['unique_questions'],
                'corpus_documents':item['corpus']['documents'],'retrieval_index_built':False}
    cells=[]
    for dataset in cfg['medical_datasets']+cfg['multihop_datasets']:
        for group in cfg['groups']:
            legacy=metrics[group['historical_name']].get(dataset)
            for arm in ['control','treatment']:
                cells.append(dict(dataset=dataset,group=group['name'],historical_group=group['historical_name'],
                    arm=arm,retriever=group['retriever'],setr_model_key=group['setr_model_key'],
                    judge_model_key=group['judge_model_key'],judge_variant=group['judge_variant'],
                    judge_profile=group['judge_profile'],extractor_model=cfg['models'][arm]['repo'],
                    reasoner_model=cfg['models'][arm]['repo'],question_count=legacy['n'] if legacy else
                        data_ready.get(dataset,{}).get('available_dev_questions'),
                    execution_allowed=False,protocol=cfg['protocol']))
    for dataset in cfg['medical_datasets']+cfg['multihop_datasets']:
        for group in cfg['groups']:
            pair=[r for r in cells if r['dataset']==dataset and r['group']==group['name']]
            assert len(pair)==2
            changed={k for k in pair[0] if pair[0][k]!=pair[1][k]}
            if changed!={'arm','extractor_model','reasoner_model'}:
                raise ValueError('Pair changes more than the approved downstream model bundle')
    receipt=ROOT/cfg['model_access_receipt']
    access=json.loads(receipt.read_text()) if receipt.exists() else None
    blockers=['budget_proposal_pending_confirmation','multi_hop_retrieval_indexes_not_built',
        'partner_fullwiki_capacity_and_upload_pending','gpu_batch_not_prepared_or_approved']
    if not cfg['models']['treatment']['model_access_confirmed']:
        blockers.insert(0,'llama3_8b_weights_not_locally_verified')
    elif (not access or access.get('status')!='full_cpu_verified' or len(access.get('files',[]))!=13 or
            Path(access.get('directory','')).resolve()!=(ROOT/cfg['models']['treatment']['path']).resolve()):
        raise ValueError('Local-ready flag requires the actual full CPU verification receipt')
    if len(data_ready)!=len(cfg['multihop_datasets']):
        blockers.insert(0,'public_multihop_data_preparation_incomplete')
    hashes={}
    for p in [HERE/'study.toml',root/'manifest.json',root/'metrics.json',
              *[ROOT/v['manifest'] for v in data_ready.values()]]:
        hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(status='cpu_prepared_not_executable',cells=cells,blockers=blockers,
        model_access=access,multihop_data=data_ready,input_hashes=hashes,new_gpu_calls=0,new_retrieval_calls=0,
        new_model_downloads=0,new_uploads=0)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,help='Optional new CPU manifest; existing files are never replaced')
    args=parser.parse_args();result=prepare()
    if args.output:
        out=args.output.resolve();allowed=(ROOT/'artifacts/runs/02_research/19_llama_downstream_ablation').resolve()
        out.relative_to(allowed);out.parent.mkdir(parents=True,exist_ok=True)
        with out.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print('CPU配置一致性通过；6个Benchmark × 3组 × 2种下游模型 =',len(result['cells']),'个计划单元。')
    print('这些是计划单元，不是已批准或已完成的实验。')
    for x in result['blockers']:print('PENDING:',x)

if __name__=='__main__':main()
