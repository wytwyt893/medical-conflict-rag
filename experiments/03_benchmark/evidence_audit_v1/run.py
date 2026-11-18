#!/usr/bin/env python3
"""CPU-only freeze/build/verify. Does not import or execute a model/API runner."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
from importlib import import_module
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import tomllib
import unittest

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
PACKAGE='experiments.03_benchmark.evidence_audit_v1'
S=import_module(PACKAGE+'.sources');T=import_module(PACKAGE+'.trace_io')
M=import_module(PACKAGE+'.metrics');A=import_module(PACKAGE+'.annotations')
COMMON=import_module('experiments.03_benchmark.common.classification_qa')
DEFAULT=Path(__file__).with_name('experiment.toml')


def write_json(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def write_row(stream,value):
    stream.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n')


def error_category(prediction,turns,targets,status):
    if status=='correct':return 'correct'
    if status=='abstain':return 'abstain'
    if status=='invalid':return 'invalid'
    final={e['source']['document_id'] for e in prediction.get('final_evidence') or []}
    selected={c['document_id'] for t in turns for c in t['retrieved'] if c['candidate_id'] in t['selected_ids']}
    retrieved={c['document_id'] for t in turns for c in t['retrieved']}
    if final&targets:return 'evidence_present'
    if selected&targets:return 'selected_not_extracted'
    if retrieved&targets:return 'retrieved_not_selected'
    return 'not_retrieved'


def aggregate_metrics(dataset,baseline,data,turns,calls):
    summary={};counts=Counter();gold=[];predicted=[];first=defaultdict(list);curves=defaultdict(list)
    conditional=[];e2e=[];repeated_num=0;repeated_den=0;novel=[];cases={};latency=[]
    costs=Counter();cost_coverage=Counter();round_count=[];categories=Counter();proxy_missing=[]
    docs_in_corpus={c['source']['document_id'] for c in data['corpus'].values()}
    for qid,(p,pref) in baseline['predictions'].items():
        ts=turns[qid];g=data['gold'][qid];status=S.outcome(p,g,dataset);counts[status]+=1
        answer=(p.get('answer') or {}).get('answer');gold.append(g);predicted.append(answer)
        target=data['targets'][qid]
        if not target or not target<=docs_in_corpus:
            proxy_missing.append(dict(question_id=qid,missing=sorted(target-docs_in_corpus),empty=not target))
        # Proxy分母始终是原发布关联来源，不删除语料中缺失的目标。
        labels={d:1 for d in target}
        order=M.unique(x['document_id'] for x in ts[0]['retrieved'])
        for k in (5,10,20):
            values=M.ranking_metrics(order,labels,k,complete=True,tier='source_proxy',unit='document')
            first[f'document_recall@{k}'].append(values['recall'])
            if k in (10,20):first[f'document_ndcg@{k}'].append(values['ndcg'])
            if k==20:first['document_mrr@20'].append(values['mrr'])
        seen_chunks=set();seen_selected=set();seen_extracted={};active_rounds=[];round_union=[]
        for index in range(4):
            actual=index<len(ts);t=ts[index] if actual else None
            if t:
                current={x['candidate_id'] for x in t['retrieved']}
                if index>0:
                    repeated_num+=len(current&seen_chunks);repeated_den+=len(current)
                novel.append(len(current-seen_chunks));seen_chunks.update(current);seen_selected.update(t['selected_ids'])
                for e in t['extracted']:seen_extracted[e['evidence_id']]=e
            rd={data['corpus'][cid]['source']['document_id'] for cid in seen_chunks}
            sd={data['corpus'][cid]['source']['document_id'] for cid in seen_selected}
            xd={e['document_id'] for e in seen_extracted.values()}
            row={}
            for name,got in [('retrieved_union',rd),('selected_union',sd),('extracted_union',xd)]:
                value=M.ratio(len(target&got),len(target),tier='source_proxy',unit='document')
                row[name]=value;curves[(name,index+1)].append(value)
            round_union.append(row)
            active_rounds.append(actual)
        for name in ('retrieved_union','selected_union','extracted_union'):
            values=[x[name]['value'] for x in round_union]
            if all(v is not None for v in values) and values!=sorted(values):
                raise ValueError('Cumulative recall decreased: '+qid)
        rr=M.retention(rd,sd,target,complete=True,tier='source_proxy',unit='document')
        conditional.append(rr['conditional']);e2e.append(rr['end_to_end'])
        elapsed=p.get('elapsed_seconds')
        if isinstance(elapsed,(int,float)):
            # 回答单独重放保留旧整题耗时，另加实际重放生成耗时；不冒称全队列墙钟。
            extra=(baseline['overrides'].get(qid,({},{}))[0].get('raw',{}) or {}).get('elapsed_seconds',0)
            if qid in baseline['overrides']:
                extra=baseline['overrides'][qid][0].get('elapsed_seconds',extra)
            latency.append(elapsed+(extra if isinstance(extra,(int,float)) else 0))
        round_count.append(p['turns'])
        for call in calls.get(qid,[]):
            costs['logged_calls']+=1
            if call['generated']:
                costs['generated_calls']+=1
                for field in ('input_tokens','output_tokens','elapsed_seconds'):
                    value=call.get(field)
                    if isinstance(value,(int,float)):
                        costs[field]+=value;cost_coverage[field]+=1
        category=error_category(p,ts,target,status)
        if dataset=='medevidence' and category=='evidence_present' and g in {'uncertain effect','insufficient data'}:category='evidence_uncertain'
        categories[category]+=1
        cases[qid]=dict(outcome=status,error_category=category,rounds=p['turns'],prediction_ref=pref,
                        trace_refs=[t['trace_ref'] for t in ts],query_checks='original_question_plus_latest_full_gap',
                        final_answer=answer,invalid_reason=ts[-1]['invalid_reason'])
    n=len(gold)
    expected=[counts[x] for x in ('correct','incorrect','invalid','abstain')]
    if expected!=baseline['expected'] or n!=S.COUNTS[dataset] or set(baseline['predictions'])!=set(data['gold']):
        raise ValueError('Frozen final scoring count mismatch')
    classes=tuple('ABCD') if dataset=='tempomed' else COMMON.CLASSES[dataset]
    summary.update(n=n,counts={x:counts[x] for x in ('correct','incorrect','invalid','abstain')},
        accuracy=counts['correct']/n,macro_f1=COMMON.macro_f1(gold,predicted,classes),
        macro_f1_classes=list(classes),valid_output_rate=(n-counts['invalid'])/n,
        mean_rounds=statistics.mean(round_count),mean_recorded_question_seconds=statistics.mean(latency) if latency else None,
        question_latency_eligible=len(latency),costs=dict(costs),cost_field_coverage=dict(cost_coverage),
        first_round_source_proxy={key:M.average(values) for key,values in first.items()},
        cumulative_source_proxy={name:{str(round):M.average(curves[(name,round)]) for round in (1,2,3,4)}
                                 for name in ('retrieved_union','selected_union','extracted_union')},
        conditional_source_document_retention=M.average(conditional),end_to_end_source_document_retention=M.average(e2e),
        repeated_retrieval_rate_round2plus=M.ratio(repeated_num,repeated_den,tier='structural',unit='chunk'),
        mean_novel_chunk_count_per_called_round=statistics.mean(novel) if novel else None,
        mean_logged_input_tokens_per_question=costs['input_tokens']/n if cost_coverage['input_tokens']==costs['generated_calls'] else None,
        mean_logged_output_tokens_per_question=costs['output_tokens']/n if cost_coverage['output_tokens']==costs['generated_calls'] else None,
        source_proxy_reference_issues=proxy_missing,error_categories=dict(categories),
        gold_metrics_status='NA: no adjudicated complete evidence annotations',
        unavailable_metrics=['chunk_recall@5/10/20','gold_chunk_ndcg@10/20','gold_chunk_mrr@20',
          'conditional_gold_evidence_retention','end_to_end_gold_evidence_retention','selected_evidence_coverage',
          'cumulative_gold_evidence_coverage','novel_gold_evidence_gain','conflict_pair_coverage',
          'missing_evidence_unit_count','evidence_requirement_coverage'])
    summary['source_proxy_scope']=data['scope']
    summary['gold_evidence_metrics']={name:M.metric(reason='no_adjudicated_complete_gold_evidence',tier='gold') for name in summary['unavailable_metrics']}
    return summary,cases


def historical_metadata(store,baseline,profiles):
    manifests=S.collect_metadata(store,baseline);result=[];assets=set();expected_weights={}
    # Full引用的Smoke清单保存了模型/索引身份；只读沿显式manifest链接查找。
    pending=list(manifests.items());seen=set(manifests)
    while pending:
        _,manifest=pending.pop()
        references={**manifest.get('watched_files',{}),**manifest.get('files',{})}
        for name,identity in references.items():
            if not isinstance(name,str):continue
            path=store.path(name)
            if name.endswith('manifest.json') and path.is_file() and path.is_relative_to(ROOT/'artifacts/runs'):
                key=store.relative(path)
                if key not in seen:
                    seen.add(key);child=store.read(path);manifests[key]=child;pending.append((key,child))
            if name.endswith('.safetensors') and path.is_file():
                store.register(path,'historically_referenced_model_weight');assets.add(str(path.parent))
                if isinstance(identity,dict) and identity.get('sha256'):expected_weights[str(path)]=identity['sha256']
    for path,manifest in manifests.items():
        model=manifest.get('models')
        if isinstance(model,dict):assets.update(v for v in model.values() if isinstance(v,str) and store.path(v).is_dir())
        identity=manifest.get('identity',{})
        if isinstance(identity,dict):
            assets.update(identity[k] for k in ('base','adapter') if identity.get(k))
            for name,value in identity.get('files',{}).items():
                if name.endswith('.safetensors'):expected_weights[name]=value['sha256']
        result.append(dict(path=path,models=model,
            historical_git_sha=manifest.get('git_sha') or manifest.get('git_head') or manifest.get('code_revision'),
            historical_source_revision=manifest.get('source_revision'),
            config=manifest.get('config_scientific') or manifest.get('config'),
            source_hashes=manifest.get('source_sha256'),
            identity={k:v for k,v in identity.items() if k!='files'} if isinstance(identity,dict) else None))
    for asset in assets:
        base=store.path(asset)
        if not base.is_dir():
            store.issues.append(dict(kind='historical_asset_path_unavailable',path=asset));continue
        for pattern in ('*.safetensors','*.bin','*.json','*.model'):
            for path in sorted(base.glob(pattern)):store.register(path,'model_identity_read_only')
    return dict(historical_manifests=result,actual_call_profiles=profiles,
                asset_directories=sorted(assets),recorded_expected_weight_hashes=expected_weights,
                pure_weight_ablation=False if any(p['input_profile']=='official_question_context_text' for p in profiles.values()) else None)


def prepare_samples(all_cases,all_data):
    records=[]
    for dataset,data in all_data.items():
        for qid,(q,_) in data['questions'].items():
            label=data['labels'][qid][0]
            if dataset=='tempomed':group=label.get('source_component_candidate') or '|'.join(sorted([label['current_source_pmid'],label['prior_source_pmid']]))
            elif dataset=='medevidence':group=label.get('source_component') or label['original_review']
            else:group=str(label['original_topic_id'])
            records.append(dict(dataset=dataset,question_id=qid,official_id=data['names'][qid],question=q['question'],
                                question_text_sha256=S.digest(' '.join(q['question'].split()).casefold()),source_group=str(group),
                                corpus_path=str(Path('artifacts/data/derived')/dataset/('mcq_v1' if dataset=='tempomed' else 'retrieved_v1')/'inputs/corpus.jsonl'),
                                groups={g:all_cases[g][dataset][qid] for g in ('G1','G2','G3')}))
    return records


def build(config_path,report_path=None):
    cfg=tomllib.loads(Path(config_path).read_text());store=S.ReadOnlyStore()
    output=store.path(cfg.get('planned_run',cfg['results']));report=store.path(report_path or cfg['report'])
    staging=output.with_name(output.name+'.building')
    if output.exists() or staging.exists() or report.exists():
        raise FileExistsError('Refuse overwrite: use an explicitly new results/report path')
    staging.mkdir(parents=True)
    store.register(config_path,'evaluation_config')
    for path in sorted(Path(__file__).parent.glob('*.py')):store.register(path,'evaluation_source')
    store.register(ROOT/'tests/benchmarks/test_evidence_metrics.py','evaluation_tests')
    for path in [ROOT/'experiments/03_benchmark/common/classification_qa.py',ROOT/'src/medical_conflict_rag/paths.py']:
        store.register(path,'evaluation_shared_source')
    git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    dirty=subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT,text=True).splitlines()
    all_data={};results={g:{} for g in ('G1','G2','G3')};cases={g:{} for g in results};metadata={g:{} for g in results}
    quality={};mapping={'errors':[], 'status':'checking'};question_rows=0;turn_rows=0;model_calls=0
    with (staging/'final_predictions.jsonl').open('x') as pf,(staging/'normalized_turns.jsonl').open('x') as tf:
        for dataset in S.DATASETS:
            print('[data]',dataset,flush=True);data=S.load_data(store,cfg,dataset);all_data[dataset]=data
            for group in results:
                print('[trace]',group,dataset,flush=True)
                baseline=S.load_baseline(store,cfg,dataset,group)
                turns,availability=T.parse_baseline(store,baseline,data);calls,profiles=T.parse_calls(store,baseline,data)
                stats,cases[group][dataset]=aggregate_metrics(dataset,baseline,data,turns,calls)
                if group!='G1':stats['partner_post_query_verification']=T.verify_partner_requests(store,baseline,turns)
                results[group][dataset]=stats;metadata[group][dataset]=historical_metadata(store,baseline,profiles)
                quality[group+':'+dataset]={k:dict(v) for k,v in availability.items()}
                for qid,(p,_) in baseline['predictions'].items():
                    c=cases[group][dataset][qid]
                    write_row(pf,dict(group=group,dataset=dataset,question_id=qid,official_id=data['names'][qid],
                        original_question=data['questions'][qid][0]['question'],gold_offline=data['gold'][qid],
                        source_proxy_documents=sorted(data['targets'][qid]),**c,
                        prediction_sha256=S.digest(p),merge_provenance=baseline['merge'][qid],
                        actual_prediction_owner=baseline['owners'][qid],
                        call_refs=[x['call_ref'] for x in calls.get(qid,[])],
                        answer_override=baseline['overrides'].get(qid,(None,None))[1]))
                    question_rows+=1;model_calls+=len(calls.get(qid,[]))
                    for t in turns[qid]:write_row(tf,dict(group=group,dataset=dataset,**t));turn_rows+=1
                print('[counts]',group,dataset,stats['counts'],'ACC',round(stats['accuracy']*100,2),flush=True)
    records=prepare_samples(cases,all_data)
    samples,sampling=A.select_samples(records,per_dataset=cfg['sample_per_benchmark'],seed=cfg['seed'])
    A.write_package(staging/'annotation',samples)
    # 所用Schema约束均由标准库校验；已装jsonschema时再做第三方交叉验证。
    try:
        import jsonschema
    except ImportError:json_schema_checked=False
    else:
        jsonschema.Draft202012Validator.check_schema(A.annotation_schema())
        for sample in samples:jsonschema.validate(A.blank_annotation(sample),A.annotation_schema())
        json_schema_checked=True
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests/benchmarks'),pattern='test_evidence_metrics.py')
    with (staging/'unit_tests.log').open('x') as stream:
        tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    if not tests.wasSuccessful():raise ValueError('CPU unit checks failed')
    print('[freeze] logical references only;',len(store.files),'files;',
          round(sum(x['bytes'] for x in store.files.values())/1024**3,2),'GiB referenced; no bulk copies',flush=True)
    fingerprints=store.fingerprints();actual={str(store.path(x['path'])):x['sha256'] for x in fingerprints}
    for ds_meta in metadata.values():
        for meta in ds_meta.values():
            for name,expected in meta['recorded_expected_weight_hashes'].items():
                if str(store.path(name)) not in actual or actual[str(store.path(name))]!=expected:
                    raise ValueError('Recorded model weight identity changed: '+name)
    with (staging/'file_hashes.jsonl').open('x') as stream:
        for row in fingerprints:write_row(stream,row)
    mapping.update(status='passed',question_records=question_rows,normalized_rounds=turn_rows,
                   selected_model_call_records=model_calls,duplicate_questions=0,lost_questions=0,
                   mapping_errors=0,all_cumulative_curves_monotone=True,
                   query_reconstruction='all rounds checked against original question + latest complete Gap',
                   label_flow_check='question whitelist + all actual model user inputs scanned for scoring keys + exact Query rebuild; post-hoc labels only',
                   annotations=dict(total=len(samples),human_gold=0,builtin_schema_validation=True,json_schema_cross_validation=json_schema_checked),
                   tests=dict(run=tests.testsRun,failures=len(tests.failures),errors=len(tests.errors)),
                   field_availability=quality,issues=store.issues)
    write_json(staging/'metrics.json',dict(groups=results,sampling=sampling,checks=mapping))
    # 只保存约几十KiB评估代码，方便未来代码改变后仍可回看；不复制历史数据/权重。
    with tarfile.open(staging/'evaluation_source.tar.gz','w:gz') as archive:
        for record in fingerprints:
            if any(k.startswith('evaluation_') for k in record['kinds']):
                archive.add(ROOT/record['path'],arcname=record['path'],recursive=False)
    outputs=[]
    for path in sorted(staging.rglob('*')):
        if path.is_file():
            import hashlib
            outputs.append(dict(path=str(path.relative_to(staging)),bytes=path.stat().st_size,
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    manifest=dict(schema='mcr_logical_baseline_freeze_v1',created_utc=datetime.now(timezone.utc).isoformat(),
        freeze_id=output.name,source_config=store.relative(store.path(config_path)),
        inputs_read_only=True,physical_full_copy_created=False,source_files=len(fingerprints),
        source_bytes=sum(x['bytes'] for x in fingerprints),derived_files=outputs,
        evaluation_git_sha=git_sha,evaluation_tracked_dirty_files=dirty,
        historical_git_sha_policy='Only recorded values are retained; absent values remain null, current HEAD is not substituted',
        groups=metadata,final_counts={g:{d:r['counts'] for d,r in datasets.items()} for g,datasets in results.items()},
        merge_rules={'G1':'frozen full / Health52+29 unique worker rows',
                     'G2':'original full + 32 complete QA replacements + 8 answer-only replay overrides',
                     'G3':'369 reused prefix + 717 new questions; then 32 complete QA replacements; each question once'},
        comparison_limit='G3 vs G2 changes Judge LoRA and input/system format; repaired cases also have mixed budgets',
        label_tiers=dict(source_proxy='publisher source associations; not sentence Gold',silver='none generated',gold='0 pending manual annotation'),
        remaining_seven='preserved; no further rerun',gpu=False,api=False,training=False)
    write_json(staging/'manifest.json',manifest)
    # 只有全套检查通过才发布逻辑快照；旧目录存在时拒绝覆盖。
    if output.exists():raise FileExistsError(output)
    staging.rename(output)
    report.parent.mkdir(parents=True,exist_ok=True)
    from importlib import import_module as load
    load(PACKAGE+'.report').write_report(report,output,manifest,results,mapping,sampling)
    print('[done]',store.relative(output),'report',store.relative(report),flush=True)


def verify(directory):
    import hashlib
    directory=Path(directory);manifest=json.loads((directory/'manifest.json').read_text())
    files=[json.loads(line) for line in (directory/'file_hashes.jsonl').open()]
    with tarfile.open(directory/'evaluation_source.tar.gz','r:gz') as archive:
        for record in files:
            path=ROOT/record['path'];h=hashlib.sha256()
            archived=any(k.startswith('evaluation_') for k in record['kinds'])
            stream=archive.extractfile(record['path']) if archived else path.open('rb')
            if stream is None:raise ValueError('Archived evaluation code missing')
            with stream:
                for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
            if h.hexdigest()!=record['sha256']:raise ValueError('Frozen source changed: '+str(path))
    for record in manifest['derived_files']:
        if hashlib.sha256((directory/record['path']).read_bytes()).hexdigest()!=record['sha256']:
            raise ValueError('Frozen derived artifact changed: '+record['path'])
    print('PASS',len(files),'frozen source files;',len(manifest['derived_files']),'derived files; no GPU/API')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT)
    parser.add_argument('--verify',type=Path)
    args=parser.parse_args()
    if args.verify:verify(args.verify)
    else:build(args.config)


if __name__=='__main__':main()
