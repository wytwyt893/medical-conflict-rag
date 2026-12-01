"""Read-only CPU audit of final medical G1-G5 and prepared S2G datasets.

No inference runner, tokenizer, model, network client or GPU is invoked.
Existing final-merge rules and evaluators are reused. Output must be new.
"""
from collections import Counter
from datetime import datetime
from importlib import import_module
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo
import argparse
import ast
import csv
import hashlib
import json
import subprocess
import sys
import tarfile
import tomllib

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
S=import_module('experiments.03_benchmark.evidence_audit_v1.sources')
Q=import_module('experiments.03_benchmark.common.classification_qa')
T=import_module('experiments.03_benchmark.tempomed.benchmark')
O=import_module('experiments.03_benchmark.common.score_open_qa')
FREEZE=ROOT/'artifacts/runs/03_benchmark/evidence_audit_v1/freeze_20261118_02'
G5BASE=ROOT/'artifacts/runs/03_benchmark/tempomed/full_document_wise_g5_20261127_01'
G5REPAIR=ROOT/'artifacts/runs/03_benchmark/tempomed/document_wise_g5_repair_20261128_01'
TREE=ROOT/'artifacts/runs/02_research/07_treerag_reproduction'
G4BASE=TREE/'tree_a_qa_dual_20261124_01'
G4REPAIR=TREE/'tree_a_repair_20261125_01'
PUBLIC=('hotpotqa','2wikimultihopqa','triviaqa')
OUT=ROOT/'artifacts/runs/03_benchmark/experiment_table_audit_20261128_01'


def dump(path,value):
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def fingerprint(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return dict(bytes=path.stat().st_size,sha256=h.hexdigest())
def values(store,path,kind='predictions'):
    return [r for r,_ in store.rows(path,kind=kind)]
def unique(rows):
    result={r['question_id']:r for r in rows}
    if len(result)!=len(rows):raise ValueError('Duplicate question IDs')
    return result
def pct(v):return 'NA' if v is None else f'{v*100:.2f}%'
def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|']+
        ['| '+' | '.join(str(v).replace('|','／').replace('\n',' ') for v in r)+' |' for r in rows])


def medical_score(ds,labels,predictions):
    labels=unique(labels);predictions=unique(predictions)
    if set(labels)!=set(predictions):raise ValueError('Full ID sets differ; do not report paired full score')
    if ds=='tempomed':
        score=T.score_rows(list(labels.values()),list(predictions.values()));c=score['counts']
        gold=[r['correct_display_option'] for r in labels.values()]
        pred=[(predictions[q].get('answer') or {}).get('answer') for q in labels]
        result=dict(total=score['denominator'],correct=c.get('correct',0),incorrect=c.get('incorrect',0),
            abstain=c.get('unknown',0),invalid=c.get('invalid',0),missing=c.get('missing',0),
            accuracy=score['accuracy'],macro_f1=Q.macro_f1(gold,pred,tuple('ABCD')),classes=list('ABCD'))
        result['valid']=result['total']-result['invalid']-result['missing']
    else:
        score=Q.score_answers(ds,list(labels.values()),list(predictions.values()))
        # Classification scorer reads raw_output, not the stored answer dict.
        for p in predictions.values():
            if Q.parse_answer(ds,p.get('raw_output')) != (p.get('answer') or {}).get('answer'):
                raise ValueError('Parsed raw_output and saved answer disagree')
        result=dict(total=score['total'],correct=score['correct'],valid=score['valid'],
            invalid=score['invalid_or_missing']-score['missing'],missing=score['missing'],abstain=0,
            incorrect=score['valid']-score['correct'],accuracy=score['accuracy_all'],
            macro_f1=score['macro_f1_all'],classes=list(Q.CLASSES[ds]))
    result['valid_output_rate']=result['valid']/result['total']
    result['valid_only_accuracy']=result['correct']/result['valid'] if result['valid'] else None
    return result,score


def checked_merge(original,repaired,merged):
    old,new,final=unique(original),unique(repaired),unique(merged)
    invalid={q for q,p in old.items() if p['stop_reason'].startswith('invalid_')}
    if set(new)!=invalid or set(final)!=set(old):raise ValueError('Repair must replace exactly original invalid set')
    expected={q:new.get(q,p) for q,p in old.items()}
    if final!=expected:raise ValueError('Merged prediction changed other rows or omitted a repair')
    return dict(repaired=len(new),untouched=len(old)-len(new),duplicates=0,missing=0,
                replaced_ids=list(new),unchanged_other_rows=True)


def scoring_snapshot(store,path):
    if not path.exists():return dict(status='UNVERIFIED',reason='No archived evaluator')
    store.register(path,'archived_evaluator')
    def signatures(text,names):
        return {n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()
                for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name in names}
    checks=[]
    with tarfile.open(path,'r:gz') as tar:
        for module,names in [(T,{'score_rows'}),(Q,{'score_answers','parse_answer','canonical_label','macro_f1','keyed','unique_json'})]:
            matches=[m for m in tar.getmembers() if m.name.endswith(str(Path(module.__file__).relative_to(ROOT)))]
            if not matches:continue
            for m in matches:
                old=signatures(tar.extractfile(m).read().decode(),names)
                now=signatures(Path(module.__file__).read_text(),names)
                checks.append(dict(member=m.name,status='MATCH' if old==now else 'DIFFERENT'))
    return dict(archive=str(path.relative_to(ROOT)),checks=checks,status='MATCH' if checks and all(c['status']=='MATCH' for c in checks) else 'UNVERIFIED_OR_DIFFERENT')


def audit_medical(store):
    cfg=tomllib.loads(store.register(ROOT/'experiments/03_benchmark/evidence_audit_v1/experiment.toml').read_text())
    with tarfile.open(store.register(FREEZE/'evaluation_source.tar.gz'),'r:gz') as tar:
        archived_cfg=tomllib.loads(tar.extractfile('experiments/03_benchmark/evidence_audit_v1/experiment.toml').read().decode())
    for key in ['data','G1','G2','G3']:
        assert cfg[key]==archived_cfg[key],f'Frozen experiment rules changed: {key}'
    changed_config_keys=sorted(k for k in set(cfg)|set(archived_cfg) if cfg.get(k)!=archived_cfg.get(k))
    cfg=archived_cfg
    frozen=store.read(FREEZE/'manifest.json');prior=store.read(FREEZE/'metrics.json')
    frozen_rows={(r['group'],r['dataset'],r['question_id']):r for r in values(store,FREEZE/'final_predictions.jsonl','frozen_predictions')}
    frozen_hashes={r['path']:r for r in values(store,FREEZE/'file_hashes.jsonl','freeze_source_hashes')}
    for rec in frozen['derived_files']:
        if rec['path'] in ['final_predictions.jsonl','metrics.json','file_hashes.jsonl']:
            assert fingerprint(FREEZE/rec['path'])=={k:rec[k] for k in ['bytes','sha256']}
    rows=[];provenance={};repair_info={};allpred={};labelsets={}
    for ds in S.DATASETS:
        data=store.path(cfg['data'][ds]);labels=values(store,data/'evaluation/labels.jsonl','gold_labels')
        if ds=='tempomed':labels=[r for r in labels if r['variant']=='shuffle_1']
        qs=unique(values(store,data/'inputs/questions.jsonl','questions'))
        labs=unique(labels);assert len(labs)==S.COUNTS[ds] and set(labs)<=set(qs)
        labelsets[ds]=labels
        dm=store.read(data/'manifest.json');provenance[ds]={'data_manifest':str((data/'manifest.json').relative_to(ROOT)),'groups':{}}
        for rel in ['inputs/questions.jsonl','evaluation/labels.jsonl']:
            rec=dm['outputs'][rel];assert fingerprint(data/rel)==rec
        for group in ['G1','G2','G3']:
            b=S.load_baseline(store,cfg,ds,group);ps=[r[0] for r in b['predictions'].values()]
            for p in ps:
                q=p['question_id'];fr=frozen_rows[group,ds,q]
                assert fr['final_answer']==(p.get('answer') or {}).get('answer')
                assert fr['original_question']==qs[q]['question']
                if 'question' in p:assert p['question']==qs[q]['question']
            metric,_=medical_score(ds,labels,ps);old=prior['groups'][group][ds]
            for key in ['accuracy','macro_f1','valid_output_rate']:assert abs(metric[key]-old[key])<1e-12
            expected=cfg[group][ds]['expected']
            assert [metric[k] for k in ['correct','incorrect','invalid','abstain']]==expected
            metadata=S.collect_metadata(store,b)
            recorded=frozen['groups'][group][ds]
            provenance[ds]['groups'][group]=dict(
                frozen_metrics_recomputed_equal=True,source_manifests=list(metadata),
                source_prediction_files=sorted({x[1]['path'] for x in b['predictions'].values()}),
                merge_counts=dict(Counter(v['rule'] for v in b['merge'].values())),
                per_question_merge=b['merge'],actual_call_profiles=recorded['actual_call_profiles'],
                asset_directories=recorded['asset_directories'],recorded_expected_weight_hashes=recorded['recorded_expected_weight_hashes'],
                runtime_weights_reloaded=False,strict_single_variable_comparison=False)
            rows.append(dict(group=group,dataset=ds,status='COMPLETE_FINAL_MERGE',**metric))
            allpred[group,ds]=ps
        folder=G5BASE if ds=='tempomed' else ROOT/f"artifacts/runs/03_benchmark/{ds}/full_document_wise_parallel_20261126_{'02' if ds=='healthcontradict' else '01'}"
        manifest=store.read(folder/'manifest.json');assert store.read(folder/'status.json')['state']=='completed'
        ps=values(store,folder/'predictions.jsonl');metadata_paths=[str((folder/'manifest.json').relative_to(ROOT))]
        if ds=='tempomed':
            rm=store.read(G5REPAIR/'manifest.json');assert store.read(G5REPAIR/'status.json')['state']=='completed'
            assert store.read(G5REPAIR/'gpu_approval.json')['closed'] is True
            repaired=values(store,G5REPAIR/'repaired_predictions_30.jsonl')
            assert repaired==values(store,G5REPAIR/'gpu_run_01/predictions.jsonl')
            merged=values(store,G5REPAIR/'merged_predictions_721.jsonl')
            repair_info=checked_merge(ps,repaired,merged);assert repair_info['repaired']==30
            before,_=medical_score(ds,labels,ps);subset,subscore=medical_score(ds,[l for l in labels if l['question_id'] in unique(repaired)],repaired)
            assert subscore==store.read(G5REPAIR/'evaluation_30.json')
            ps=merged;repair_info.update(before=before,repaired_subset=subset,repair_manifest=str((G5REPAIR/'manifest.json').relative_to(ROOT)),
                final_prediction_file=str((G5REPAIR/'merged_predictions_721.jsonl').relative_to(ROOT)),new_budgets=rm['budgets'])
            metadata_paths.append(str((G5REPAIR/'manifest.json').relative_to(ROOT)))
            bad={p['question_id'] for p in repaired if p['answer'] is None}
            repair_info['remaining_invalid']=[{k:t.get(k) for k in ['question_id','turn','stop_reason','format_error']}
                for t in values(store,G5REPAIR/'gpu_run_01/traces.jsonl','repair_traces') if t['question_id'] in bad and t.get('stop_reason')]
        metric,score=medical_score(ds,labels,ps)
        if ds=='tempomed':assert score==store.read(G5REPAIR/'evaluation_721.json');repair_info['after']=metric
        else:
            old=store.read(ROOT/'artifacts/runs/02_research/g5_extractor_b_three_benchmarks_20261127_01/metrics.json')['groups'][ds]['G5']['qa']
            assert metric['correct']==old['correct'] and abs(metric['macro_f1']-old['macro_f1_all'])<1e-12
        assert set(manifest['question_ids'])==set(labs)
        assert all(p.get('question',qs[p['question_id']]['question'])==qs[p['question_id']]['question'] for p in ps)
        provenance[ds]['groups']['G5']=dict(source_manifests=metadata_paths,models=manifest['models'],
            base_budgets=manifest.get('budgets',manifest.get('effective_generation')),extractor_mode='document_wise',
            setr_files=manifest['setr_files'],index_files=manifest.get('index_files'),
            comparison='Tempo/Med budgets differ from G1; Tempo adds strict-format repair. Health same role budgets, different execution/deployment.',
            strict_single_variable_comparison=False)
        rows.append(dict(group='G5',dataset=ds,status='COMPLETE_REPAIRED' if ds=='tempomed' else 'COMPLETE_REUSED',**metric));allpred['G5',ds]=ps
    original=values(store,G4BASE/'gpu_run_01/predictions.jsonl');rp=values(store,G4REPAIR/'gpu_run_01/predictions.jsonl')
    final=values(store,G4REPAIR/'gpu_run_01/merged_predictions_721.jsonl')
    g4merge=checked_merge(original,rp,final);assert g4merge['repaired']==32
    metric,score=medical_score('tempomed',labelsets['tempomed'],final)
    assert score==store.read(G4REPAIR/'cpu_acceptance_01/evaluation_721.json')
    bm=store.read(G4BASE/'manifest.json');rm=store.read(G4REPAIR/'manifest.json')
    provenance['tempomed']['groups']['G4']=dict(source_manifests=[str((G4BASE/'manifest.json').relative_to(ROOT)),str((G4REPAIR/'manifest.json').relative_to(ROOT))],
        merge=g4merge,models=bm['models'],model_revisions=bm['model_revisions'],generation=bm['generation'],
        repair_config=rm['config'],retriever=bm['retriever'],strict_single_variable_comparison=False,
        scoring_correction='Use cpu_acceptance_01/evaluation_721.json; old evaluation_merged_721.json incorrectly included 2163 option-view labels')
    rows.append(dict(group='G4',dataset='tempomed',status='COMPLETE_REPAIRED',**metric));allpred['G4','tempomed']=final
    for ds in ['healthcontradict','medevidence']:
        b=store.read(TREE/f'g4_health_med_build_20261127_01/{ds}/status.json')
        provenance[ds]['groups']['G4']=dict(status='STRUCTURE_INDEX_ONLY_NO_FULL_QA',build=b,
            source_manifests=[str((TREE/f'g4_health_med_build_20261127_01/{ds}/build_manifest.json').relative_to(ROOT))])
        store.register(TREE/f'g4_health_med_build_20261127_01/{ds}/build_manifest.json')
        rows.append(dict(group='G4',dataset=ds,status='NA_NO_FULL_QA',total=S.COUNTS[ds],
            **{k:None for k in ['correct','incorrect','abstain','invalid','missing','accuracy','macro_f1','valid','valid_output_rate','valid_only_accuracy','classes']}))
    # Recheck each historical frozen file actually used, rather than hashing unrelated model weights.
    checked=0;changed_code_files=[]
    for path in list(store.files):
        rec=frozen_hashes.get(path)
        if rec:
            actual=fingerprint(store.path(path))['sha256']
            if actual==rec['sha256']:checked+=1
            elif path.startswith(('experiments/','src/')):
                changed_code_files.append(dict(path=path,frozen_sha256=rec['sha256'],current_sha256=actual,
                    status='CHANGED_CODE_OR_METADATA_NOT_HISTORICAL_PREDICTION'))
            else:raise ValueError(f'Frozen data/prediction changed: {path}')
    snapshots=[FREEZE/'evaluation_source.tar.gz',G4REPAIR/'source_snapshot.tar.gz',G5REPAIR/'source_snapshot.tar.gz']
    for ds in ['healthcontradict','medevidence']:
        snapshots.append(ROOT/f"artifacts/runs/03_benchmark/{ds}/full_document_wise_parallel_20261126_{'02' if ds=='healthcontradict' else '01'}/source_snapshot.tar.gz")
    snapshot_checks=[scoring_snapshot(store,p) for p in snapshots]
    for row in rows:
        ref=next(r for r in rows if r['group']=='G1' and r['dataset']==row['dataset'])
        row['delta_g1_pp']=100*(row['accuracy']-ref['accuracy']) if row['accuracy'] is not None else None
        row['delta_g1_correct']=row['correct']-ref['correct'] if row['correct'] is not None else None
    return rows,dict(datasets=provenance,frozen_used_files_hash_verified=checked,evaluator_archives=snapshot_checks,
        changed_code_files=changed_code_files,changed_config_keys=changed_config_keys,
        historical_merge_data_and_expected_counts_unchanged=True),repair_info


def audit_public(store):
    inventory={};runs=[];files_read=[]
    for ds in PUBLIC:
        base=ROOT/f'artifacts/data/derived/{ds}/s2g_v1_20261123';m=store.read(base/'manifest.json');split_records={};idsets={};qtexts={}
        for split,expected in m['qa']['splits'].items():
            qpath=base/f'queries/{split}.jsonl';lpath=base/f'offline/{split}_labels.jsonl'
            questions=unique(values(store,qpath,'public_queries'));labels=unique(values(store,lpath,'public_gold'))
            assert set(questions)==set(labels) and len(questions)==expected['unique_questions']
            assert all(set(q)=={'question_id','question','dataset','split'} and q['split']==split and q['dataset']==ds for q in questions.values())
            idsets[split]=set(questions);qtexts[split]={' '.join(q['question'].lower().split()) for q in questions.values()}
            sf=Counter()
            for row in labels.values():
                assert row['use']=='offline_scoring_only' and bool(row['answers'])==row['label_available']
                facts=row.get('supporting_facts',[])
                if isinstance(facts,dict):
                    assert len(facts['title'])==len(facts['sent_id']);facts=list(zip(facts['title'],facts['sent_id']))
                if facts:sf['questions_with_supporting_facts']+=1
                sf['supporting_fact_count']+=len(facts)
                sf['with_answer']+=bool(row['answers']);sf['with_multiple_answer_aliases']+=len(row['answers'])>1
                sf['with_reasoning_evidences']+=bool(row.get('reasoning_evidences'))
            assert sf['with_answer']==expected['with_answer']
            split_records[split]=dict(questions=len(questions),duplicate_ids=0,**dict(sf))
            for path in [qpath,lpath]:assert fingerprint(path)==m['files'][str(path.relative_to(base))]
        ids=store.read(base/'eval_first1000_ids.json');assert len(ids)==len(set(ids))==1000 and set(ids)<=idsets['validation']
        assert ids==[r['question_id'] for r in values(store,base/'queries/validation.jsonl')][:1000]
        overlaps={f'{a}:{b}':dict(same_id=len(idsets[a]&idsets[b]),same_normalized_question=len(qtexts[a]&qtexts[b]))
            for i,a in enumerate(idsets) for b in list(idsets)[i+1:]}
        assert all(v['same_id']==0 for v in overlaps.values())
        # Corpus content is not re-encoded: verify bytes/hash and line count, no new index.
        corpus=store.register(base/'corpus.jsonl','public_corpus');h=hashlib.sha256();count=0
        with corpus.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block);count+=block.count(b'\n')
        assert count==m['corpus']['documents'] and h.hexdigest()==m['files']['corpus.jsonl']['sha256']
        csvpath=store.register(base/'offline/validation_official.csv','official_answer_policy')
        assert fingerprint(csvpath)==m['files']['offline/validation_official.csv']
        refs,_=O.load_references(base,'s2g_csv');aliases,_=O.load_references(base,'benchmark_aliases')
        assert set(refs)==set(aliases)==idsets['validation']
        raw=ROOT/'artifacts/data/raw'/ds
        rawlist=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size) for p in sorted(raw.rglob('*')) if p.is_file()]
        for p in raw.rglob('DOWNLOAD.json'):store.read(p,'raw_download_receipt')
        exp=store.read(ROOT/f'artifacts/data/exports/partner_rag/s2g_v1_20261123/{ds}/full/manifest.json','export_manifest')
        inventory[ds]=dict(derived=str(base.relative_to(ROOT)),revision=m['spec']['revision'],
            upstream_commit=m['official_s2g_commit'],splits=split_records,split_overlap=overlaps,
            corpus=m['corpus'],corpus_count_and_hash_verified=True,raw_files=rawlist,
            raw_content_rehash=False,official_first1000_ids=ids,
            validation_multi_alias_questions=sum(len(v)>1 for v in aliases.values()),
            validation_single_answer_official_csv=True,export_manifest=str((ROOT/f'artifacts/data/exports/partner_rag/s2g_v1_20261123/{ds}/full/manifest.json').relative_to(ROOT)))
        for p in sorted((ROOT/f'artifacts/runs/03_benchmark/{ds}').rglob('status.json')):
            state=store.read(p,'public_run_status')
            runs.append(dict(path=str(p.relative_to(ROOT)),state=state.get('state'),completed_rows=state.get('completed_rows'),model_calls=state.get('model_calls')))
        print('[public]',ds,'split/corpus IDs+hash OK',count,'passages',flush=True)
    remote=ROOT/'artifacts/runs/03_benchmark/hotpotqa/partner_full_import_20261124_01'
    completed=store.read(remote/'completion.json','historical_import_receipt');state=store.read(remote/'status.json','historical_import_status')
    assert state['state']=='completed' and state['completed_rows']==5233329 and state['shards_completed']==53
    assert completed['status']=='full_import_and_retrieval_passed' and completed['model_calls']==0
    retrieved=values(store,remote/'retrieval_check/retrieval_results.jsonl','historical_retrieval_smoke')
    assert len(retrieved)==5
    plan=store.read(remote/'qa_plan/plan.json','prepared_open_qa_plan');approval=store.read(remote/'qa_plan/gpu_approval.json')
    inventory['hotpotqa']['partner_import']=dict(rows=state['completed_rows'],shards=53,
        updated_at=state['updated_at'],retrieval_queries=5,candidates_each=[q['candidates'] for q in completed['queries']],
        model_calls=0,actual_embedding_revision=completed['actual_embedding_revision'],live_status='UNVERIFIED_NO_API_THIS_AUDIT')
    for ds in PUBLIC:
        inventory[ds]['local_indexes_found']=[str(p.relative_to(ROOT)) for p in (ROOT/'artifacts/indexes').rglob('manifest.json') if ds in str(p).lower()]
    possible_predictions=[]
    for p in sorted((ROOT/'artifacts/runs').rglob('*predictions*.jsonl')):
        if any(ds in str(p).lower() for ds in PUBLIC) or 'public_qa' in str(p).lower():
            possible_predictions.append(str(p.relative_to(ROOT)))
    official_preds=ROOT/'third_party/S2G-RAG-checkout/predictions'
    possible_predictions += [str(p.relative_to(ROOT)) for p in official_preds.glob('*.csv')]
    # Unexpected new result needs identity audit, never silently classify it as G1-G5.
    if possible_predictions:raise ValueError('New public QA predictions require group/fixture audit: '+str(possible_predictions))
    upstream=ROOT/'third_party/S2G-RAG-checkout'
    for p in ['utils/evaluation.py','evaluate_S2G-RAG.py','inference/inference_bm25.py','inference/inference_e5.py']:
        store.register(upstream/p,'official_s2g_code')
    for p in ['experiments/03_benchmark/common/prepare_s2g_data.py','experiments/03_benchmark/common/score_open_qa.py',
              'experiments/02_research/19_llama_downstream_ablation/run_public_qa.py']:
        store.register(ROOT/p,'open_qa_adapter')
    return inventory,dict(run_statuses=runs,qa_prediction_files_found=possible_predictions,
        hotpot_prepared_qa=dict(models=plan['models'],generation=plan['generation'],loop=plan['loop'],
            topk=plan['topk'],lora=plan['lora'],gpu_approved=approval['approved']),
        scanned_roots=['artifacts/runs','artifacts/indexes','third_party/S2G-RAG-checkout/predictions'],
        live_service_checked=False,new_api_calls=0)


def reports(out,rows,medical,repair,inventory,public):
    def md(name,s):
        with (out/name).open('x') as f:f.write(s)
    rows.sort(key=lambda r:(list(S.DATASETS).index(r['dataset']),r['group']))
    columns=['dataset','group','status','total','correct','incorrect','abstain','valid','invalid','missing',
             'accuracy','macro_f1','valid_output_rate','valid_only_accuracy','delta_g1_correct','delta_g1_pp','classes']
    with (out/'medical_metrics.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
        w.writerows({k:'NA' if r[k] is None else json.dumps(r[k],ensure_ascii=False) if isinstance(r[k],list) else r[k] for k in columns} for r in rows)
    medtable=table(['数据集','组','正确/总数','有效/无效','弃答E','ACC','Macro-F1','有效率'],
        [[r['dataset'],r['group'],'NA' if r['correct'] is None else f"{r['correct']}/{r['total']}",
          'NA' if r['valid'] is None else f"{r['valid']}/{r['invalid']}",r['abstain'] if r['abstain'] is not None else 'NA',
          pct(r['accuracy']),pct(r['macro_f1']),pct(r['valid_output_rate'])] for r in rows])
    groups=[]
    for g in ['G1','G2','G3','G4','G5']:
        rs=[r for r in rows if r['group']==g]
        full=all(r['accuracy'] is not None for r in rs)
        groups.append([g,pct(mean(r['accuracy'] for r in rs)) if full else 'NA',
                       pct(sum(r['correct'] for r in rs)/1086) if full else 'NA'])
    definitions=table(['组','Retriever','Extractor','Judge','Reasoner'],[
        ['G1','BGE-M3','原Combined A','原Qwen4B','原Qwen4B'],['G2','合作方完整检索','原Combined A','原Qwen4B','原Qwen4B'],
        ['G3','合作方完整检索','原Combined A','Qwen4B＋S2G-v1 epoch3 LoRA','原Qwen4B'],
        ['G4','BGE＋原结构Tree扩展＋独立reranker','原Combined A','原Qwen4B','原Qwen4B'],
        ['G5','BGE-M3','Document-wise B','原Qwen4B','原Qwen4B']])
    md('g1_g5_status_matrix.md',f'''# G1–G5 最终状态与医学补表（2026-11-28）

沿用2026-11-18的G1/G2/G3编号，Tree为G4，逐文档Extractor-B为G5；不混入近期从G0起算的命名，也不混入Llama下游实验。SetR均为checkpoint-602。

{definitions}

## 医学最终结果

{medtable}

CSV的ACC、F1、有效率为0–1小数；本表显示百分数。NA表示没有可核验的对应全量问答，不能填0。13组已有完整结果均与对应Gold逐题同ID对齐，无重复、无漏题；G4 Health/Med只完成结构和索引，不计为QA完成。

{table(['组','三数据集Macro平均ACC','1086题Micro ACC'],groups)}

Macro平均ACC是三个数据集ACC等权平均；Micro ACC按1086道题合并。不同任务类别的Macro-F1不合并平均冒充统一F1。

## G5 TempoMed补跑合并

30题补跑：19正确、9有效错答、2无效；其余691题逐行内容未变。最终561/721（77.81%），从542/721（75.17%）增加19题、2.64个百分点；无效30→2，另有8题合法E弃答。相对G1多15题、+2.08个百分点。

最新合并预测：`{repair['final_prediction_file']}`。原全量文件保持只读，本次表格将此合并文件作为G5最终721题结果。剩余异常：

{table(['Question ID','轮次','原因'],[[x['question_id'],x['turn'],x['format_error']] for x in repair['remaining_invalid']])}

这是691题原参数＋30题工程修复的混合结果，不能宣称统一新参数全量或纯Extractor收益。修复仅强化格式、提高预算及SetR生成部分1.05重复惩罚，未改模型、标签或评分规则。

## 可比性

- G1/G5使用相同BGE模型/语料和SetR602；TempoMed、MedEvidence的基础提取/Judge输入32K→48K、回答16K→32K，Tempo补跑进一步提高预算并约束格式。不能认定严格单变量。
- Health G1/G5的角色长度预算一致；提取调用由混合改为逐文档，但运行日期/部署及异常修复历史不同，当前作描述性比较。
- G2最终规则是Full→原无效题完整QA补跑→另一部分无效题的Reasoner单步重放。不能只读取Full表或按旧stop_reason丢弃已修好的答案。
- G3为Full＋完整QA补跑；除LoRA权重，还改变Judge Prompt/输入结构。合作方实际Embedding与索引revision未获实证确认，记UNVERIFIED。
- G4增加树扩展和独立reranker，Tempo又有32题工程补跑；不能将全部差值归为树本身。G4旧合并评分误含2163选项视图，本次只用修正后的shuffle_1 721题，并独立复算。

## S2G公开问答完成矩阵

{table(['数据集','G1','G2','G3','G4','G5','EM / Token-F1'],[[d]+['未发现真实QA结果']*5+['NA / NA'] for d in PUBLIC])}

Hotpot全库入库及5题检索验收已完成，尚不是5题完整问答。详细数据和缺口见同目录`qa_dataset_inventory.md`及`missing_experiments.md`。

## 评分口径

ACC=正确数/N；有效率=合法输出数/N。N固定721/81/284，失效、缺失、弃答均不从ACC分母剔除。Tempo的E是合法弃答，计入有效率、算未答对；Macro-F1只平均A/B/C/D。Health平均yes/no；Med平均higher/lower/no difference/uncertain effect/insufficient data。每类F1=2TP/(2TP+FP+FN)，零分母取0；无效输出仍造成真实类别FN，不作为第六类或第五类进入平均。

G1–G3的ACC/F1/有效率已与冻结统计逐项复算一致；评测源码及历史快照检查见`provenance.json`。本轮仅CPU，无GPU、模型、API、下载或训练。
''')
    invrows=[];sfrows=[]
    for d,v in inventory.items():
        s=v['splits'];invrows.append([d,s['train']['questions'],s['validation']['questions'],s.get('test',{}).get('questions','未下载/本版本无test'),
            v['corpus']['documents'],'已入库（历史收据）' if d=='hotpotqa' else '本地导出完成，未见入库结果','未发现'])
        sfrows.append([d,s['validation']['with_answer'],s['validation'].get('questions_with_supporting_facts',0),
                       s['validation'].get('supporting_fact_count',0),v['validation_multi_alias_questions']])
    md('qa_dataset_inventory.md',f'''# S2G三个公开数据集盘点

本轮只核对本地文件和历史记录，不请求合作方服务；“已入库”仅指保存的历史成功收据，不保证当前远端仍可用。

{table(['数据集','Train题','Validation题','Test题','共享语料段数','合作方索引','本地BGE/E5/BM25索引'],invrows)}

原始文件在`artifacts/data/raw/{{dataset}}/`；派生数据统一在`artifacts/data/derived/{{dataset}}/s2g_v1_20261123/`。其`queries/`只含ID、题面、dataset、split；Gold、别名和Supporting Facts单独放`offline/`。每套`eval_first1000_ids.json`为原validation顺序前1000个唯一ID，已核对，不是全部validation。

三套queries/labels逐题检查了ID集合、重复、split、标签可用性；语料按既有Manifest复核SHA和行数。原始Parquet/JSON仅盘点路径、大小及下载收据，未重下载，也未重新解析全部原始语料；具体版本、Hash证据和检查层级见provenance。

{table(['Validation','有答案题数','有Supporting Facts题数','事实总条数','多答案/别名题数'],sfrows)}

- HotpotQA：distractor题面版本，检索语料为BEIR fullwiki的5,233,329段，不能用每题10段context代替全库。保存title＋sent_id，但Gold原句到BEIR段的可靠映射仍需单独实现；有标签不代表Supporting Fact Recall现在即可计算。原语料Manifest记录94段空正文，后续索引/检索需明确其保留和标题回退政策。
- 2Wiki：本地官方dev映射为validation；12576道test无公开答案，不能评分。train/dev/test的context合成共享语料，与固定S2G代码口径一致，不按每题Gold限制检索；这是题库上下文并集，不是无限维基。Supporting Facts及reasoning_evidences已在离线标签中保存。train/test有1个相同规范化题面、ID不重叠，需保留这一泄漏风险提示。
- TriviaQA：rc.wikipedia；61,888/7,993/7,701题均有答案。48,822来源页切为1,207,801段；只有答案别名和来源页，无句子级Supporting Fact Gold。不能拿来源页当必要证据Gold。正式S2G CSV仅单答案，benchmark_aliases另保留全部别名，两种成绩必须分列。

## 已有运行与索引

Hotpot历史53/53分片、5,233,329段入库成功，完成记录时间2026-11-25 00:58（北京时间）；随后5题×6候选检索映射通过，模型调用0。实际Embedding revision仍未知。2Wiki、Trivia已有完整本地导出和服务计划，未发现真实入库/QA完成收据。本地三套BGE/E5向量索引和官方BM25索引未找到；医学BGE索引不能用于维基问答。

G1–G5三套公开数据的15个QA成绩格均为NA。检索Smoke、Judge的300条开发状态评测和CPU fixture都不能填入QA EM/F1。

## 开放式评分入口与差异

已有`experiments/03_benchmark/common/score_open_qa.py`，不是缺评分函数。输入为question_id、status、文本answer；先按固定expected_ids对齐，拒绝重复/额外ID，缺失或无效按0分计入总分母。

- EM：小写、去标点/冠词、合并空白后，与任一允许答案完全一致。
- Token-F1：规范化后按词的多重集交集计算每题P/R/F1，多答案取最大，再按题平均。它不是医学分类Macro-F1。
- `s2g_csv`复用固定上游单答案口径；`benchmark_aliases`是额外别名口径。Hotpot官方yes/no/noanswer特殊处理、2Wiki官方别名/推理证据评分尚未完整接入，不能将现有通用评分称为三套官方原生全指标。
- 上游`evaluate_S2G-RAG.py`只取预测出现顺序前1000唯一ID，每ID最后一行；本地入口预先冻结题单，将缺失保留为0，因此与“只评分实际返回的前1000题”还有缺失处理差异。

固定上游commit：`a891e5652a8521e4ddbea1fa76771ff6819819e7`。现有5题准备入口仍为合作方＋SetR602＋原Qwen Judge＋Llama-3-8B提取/回答（7168输入/8192上下文），Top6、4轮、retrieval-first＋full_gap_v1。它不是官方Llama-3.2-3B LoRA Judge＋judge-first S2G，也不是医学G1–G5原模型组合。最近选择的Llama3.1长上下文入口尚未体现在这份公开QA计划里；正式跑前需要明确版本及统一预算，不能静默换名填表。
''')
    command='artifacts/envs/inference/bin/python -B experiments/03_benchmark/common/experiment_table_audit.py --output artifacts/runs/03_benchmark/experiment_table_audit_20261128_recheck_01'
    md('missing_experiments.md',f'''# 尚缺实验与复算方式

当前只做补表，不启动以下实验。

| 项目 | 状态/缺项 | 下一步前置条件 |
|---|---|---|
| 医学G1/G2/G3 | 三库终版已核验 | 可直接复用，保持混合修复协议说明 |
| G4 Tempo | 已完整并合并32题补跑 | 561/721；仍有1无效，未授权再补 |
| G4 Health/Med | 原目录浅树与原索引已准备；无全量QA | 先锁定Route A运行协议和模型，建树/40题Route B检索不能替代QA |
| G5三库 | Tempo补跑后561/721；Health65/81；Med135/284 | 本次直接列最终结果；剩余2/5/5无效留存，无新增补跑 |
| G1–G5公开S2G QA | 三库共15格缺失 | 统一命名、模型、题单、Retriever与预算后才安排Smoke；本轮不执行 |
| Hotpot全库 | 历史入库＋5题检索通过 | 实时连通、实际Embedding/索引版本及容量需后续验证，不由本轮CPU审计确认 |
| 2Wiki/Trivia合作方库 | 本地完整语料/导出就绪，未见入库完成 | 后续另行授权上传/建库；不复用医学Collection |
| 本地公开Retriever | 未找到三库BGE/E5/BM25正式索引 | G1/G4/G5需各自对应索引；不同Embedding不可混用 |
| 公开QA下游 | 开放式answer/EM/Token-F1代码已具备、5题计划未跑 | 现计划Llama3 8K，需明确是否迁移已选Llama3.1；与原Qwen G1–G5分开命名 |
| 支持证据过程指标 | Hotpot/2Wiki离线标签已有 | 实现title/句号到实际检索段/句的可验证映射；不按文章命中冒充事实召回 |

G5三库未表现出一致收益：Tempo对G1+15题、Health+8题、Med−3题；预算及修复不同，只能描述结果，不能证明Extractor-B有因果收益。G4与G5在Tempo均561正确，但题目结果不必相同。

## CPU复算

本次所有文件在新目录内；再次执行必须使用一个尚不存在的输出目录：

```bash
{command}
```

纯评分器检查（不加载模型、不访问网络）：

```bash
artifacts/envs/inference/bin/python -B -m unittest tests.benchmarks.test_open_qa_scoring -q
```

以后已有真实公开QA预测时可单独离线评分；下例文件占位符需替换为真实预测和新输出路径，本轮不执行：

```bash
artifacts/envs/inference/bin/python -B experiments/03_benchmark/common/score_open_qa.py \
  --derived artifacts/data/derived/hotpotqa/s2g_v1_20261123 \
  --predictions <真实开放式预测.jsonl> \
  --expected-ids artifacts/data/derived/hotpotqa/s2g_v1_20261123/eval_first1000_ids.json \
  --answer-policy s2g_csv --output <新的评分目录>
```

provenance记录来源文件SHA、ID范围、合并规则、评分代码、数据版本和NA理由；模型权重本轮未重新加载或逐分片复验，沿用已冻结身份收据。未覆盖任何旧成绩、预测、Trace、Gold或Manifest。
''')
    print(medtable,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUT);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'artifacts/runs') or out.exists():raise FileExistsError('Use a new artifacts/runs output directory')
    store=S.ReadOnlyStore(ROOT)
    for module in [S,Q,T,O]:store.register(Path(module.__file__),'reused_cpu_code')
    store.register(Path(__file__),'audit_code')
    print('[1/3] Recompute medical final predictions and immutable repairs',flush=True)
    rows,medical,repair=audit_medical(store)
    print('[2/3] Audit S2G prepared queries/gold/corpus and saved run receipts',flush=True)
    inventory,public=audit_public(store)
    print('[3/3] Hash audit sources and write independent reports',flush=True)
    files=store.fingerprints()
    out.mkdir(parents=True)
    reports(out,rows,medical,repair,inventory,public)
    dump(out/'provenance.json',dict(schema='experiment_table_audit_v1',created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        audit_git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        historical_git_sha_policy='Use recorded source manifests; current SHA identifies audit only',
        medical=medical,g5_tempomed_repair=repair,public_datasets=inventory,public_runs=public,
        source_files=files,issues=store.issues,cpu_only=True,model_calls=0,gpu_calls=0,api_calls=0,
        original_files_overwritten=False,scoring_units='CSV ratios in [0,1]; Markdown percent; delta_g1_pp percentage points',
        outputs={x.name:fingerprint(x) for x in out.iterdir() if x.is_file()}))
    print('OUTPUT',out,flush=True)


if __name__=='__main__':main()
