#!/usr/bin/env python3
"""Phase0+CPU候选定位：三组历史并集与独立全库词面搜索，保留72题原身份。"""
from __future__ import annotations
from collections import Counter,defaultdict
from importlib import import_module
import json
from math import log
from pathlib import Path
import re
import sys
import tomllib

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
P='experiments.02_research.11_medical_evidence_state'
K=import_module(P+'.core');D=import_module('experiments.03_benchmark.evidence_audit_v1.paired_diagnosis')
from medical_conflict_rag.contracts import Candidate,SourceRef
from medical_conflict_rag.model_ports import QwenRoles

STOP=set('the a an of for with to and or is are was were in on by as at it this that which what be has have had from than not no according following issued guideline guidelines options answer do know most appropriate patient patients comparing same higher lower'.split())
def words(text):return [x for x in re.findall(r'[a-z][a-z0-9-]+|\d+(?:\.\d+)?',text.lower()) if x not in STOP]


class LexicalIndex:
    """仅对本批原题词建内存倒排，不计算Embedding、不改原索引。"""
    def __init__(self,corpus,queries):
        wanted=set(w for q in queries for w in words(q));self.post=defaultdict(dict);self.length={};self.corpus=corpus
        for cid,c in corpus.items():
            w=Counter(words(c['text']));self.length[cid]=sum(w.values())
            for term in wanted&w.keys():self.post[term][cid]=w[term]
        self.avg=sum(self.length.values())/max(1,len(corpus));self.n=len(corpus)
    def scores(self,query):
        scores=defaultdict(float)
        for term in set(words(query)):
            hits=self.post.get(term,{});idf=log(1+(self.n-len(hits)+.5)/(len(hits)+.5))
            for cid,tf in hits.items():scores[cid]+=idf*tf*2.2/(tf+1.2*(.25+.75*self.length[cid]/max(1,self.avg)))
        return scores


def split_sources(chunk,splitter,issues):
    c=Candidate(chunk['candidate_id'],chunk['text'],SourceRef(**{**chunk['source'],'section_path':tuple(chunk['source'].get('section_path',[]))}),chunk.get('structure_refs',{}))
    try:spans=splitter.split(c)
    except Exception as e:
        issues.append(dict(kind='sentence_boundary_review',chunk_id=c.candidate_id,error=str(e)))
        spans=[(0,len(c.text))] # 完整原块保留且明确标错，不编造句子边界。
    return [dict(document_id=c.source.document_id,chunk_id=c.candidate_id,quote=c.text[a:b],span=[a,b]) for a,b in spans if c.text[a:b].strip()]


def associated_documents(ds,label,pairs):
    if ds=='tempomed':return set('pubmed:'+str(label[k]) for k in ('current_source_pmid','prior_source_pmid') if label.get(k))
    if ds=='medevidence':return set(label['relevant_document_ids'])
    # 审核池保留双方文档；绝不按标准答案立场过滤。
    return {doc for iid in label['source_instance_ids'] for doc in pairs[iid]['oracle_document_ids_as_released']}


def prepare():
    out=K.RUN
    if out.exists():raise FileExistsError('独立输出目录已存在，不覆盖')
    out.mkdir(parents=True)
    manifest,predictions,turns=D.load_snapshot(K.SNAPSHOT)
    samples=list(K.read_rows(K.SNAPSHOT/'annotation/sample_manifest.jsonl'))
    keys={(s['dataset'],s['question_id']) for s in samples}
    if len(samples)!=72 or len(keys)!=72 or Counter(s['dataset'] for s in samples)!=dict.fromkeys(K.E.DATASETS,24):raise ValueError('72题身份不一致')
    cfg=tomllib.loads((K.ROOT/'experiments/03_benchmark/evidence_audit_v1/experiment.toml').read_text())
    store=K.E.ReadOnlyStore();data={ds:K.E.load_data(store,cfg,ds) for ds in K.E.DATASETS}
    extras=[]
    for ds,idx in [('tempomed',5),('medevidence',3),('healthcontradict',117)]:
        matches=[r for (g,d,_),r in predictions.items() if g=='G2' and d==ds and r['official_id']==idx]
        if len(matches)!=1:raise ValueError('指定案例身份不明确')
        r=matches[0]
        if (ds,r['question_id']) not in keys:extras.append(dict(dataset=ds,question_id=r['question_id'],official_id=idx,question=r['original_question'],case_only=True))
    cases=[{**s,'case_only':False} for s in samples]+extras
    selected_turns={key:ts for key,ts in turns.items() if (key[1],key[2]) in {(s['dataset'],s['question_id']) for s in cases}}
    originals=D.rows_by_refs([t['trace_ref'] for ts in selected_turns.values() for t in ts])
    errors=[];sentence_count=0
    for key,ts in selected_turns.items():
        corpus=data[key[1]]['corpus']
        for t in ts:
            raw=originals[t['trace_ref']['path'],t['trace_ref']['line']]
            for s in raw.get('sentence_map') or []:
                K.verify_source(dict(document_id=corpus[s['candidate_id']]['source']['document_id'],chunk_id=s['candidate_id'],quote=s['text'],span=[s['start'],s['end']]),corpus);sentence_count+=1
    phase0=dict(stage='phase0_completed',sample_questions=72,by_benchmark=dict(Counter(s['dataset'] for s in samples)),
        cases_extra=len(extras),duplicate_identity=0,source_mapping_errors=0,sentence_map_rows_verified=sentence_count,
        trace_rounds=sum(len(ts) for (g,ds,q),ts in selected_turns.items() if (ds,q) in keys),
        baseline_reconstructed=['G1','G2','G3'],independent_full_corpus_search=True,
        gpu_status='服务器侧只读nvidia-smi确认GPU0/1均为A10080GB、0MiB/0%；沙箱驱动不可见，真实执行前再检查两次',
        inference_service='不假设常驻服务；复用本地Transformers Qwen后端，尚未加载模型',
        reused=['evidence_audit_v1 frozen row refs/hash','QwenRoles.split','classification_qa labels only offline','generation.py'],
        unavailable=['已验证PICO临床标签','Gold Evidence完整集合','经人工确认的冲突关系'],
        semantic_annotation_complete=0,clinical_gold_created=False,baseline_mutated=False,
        protocol=dict(pool_b='offline_only;全库BM25 Top12＋双方关联来源内Top12，未用模型/答案重写原文',
                      models_receive='question和原文句/来源ID；不含Gold、Explanation、关联名单、结果标签',
                      replay='重新按当轮历史可见原文构建；不注入离线PoolB或整题未来语义标注'))
    K.write_json(out/'audit_summary.json',phase0)
    print('Phase0完成：72题/三组逐轮可连接，sentence_map精确映射',sentence_count,flush=True)
    pairs={r['official_instance_id']:r for r in K.read_rows(K.ROOT/'artifacts/data/derived/healthcontradict/preparation_v1/evaluation/labels.jsonl')}
    splitter=QwenRoles.__new__(QwenRoles);splitter._segmenter=None
    indexes={ds:LexicalIndex(data[ds]['corpus'],[s['question'] for s in cases if s['dataset']==ds]) for ds in K.E.DATASETS}
    prepared=[];offline=[];cache={}
    for s in cases:
        ds,qid=s['dataset'],s['question_id'];corpus=data[ds]['corpus'];label=data[ds]['labels'][qid][0]
        refs=associated_documents(ds,label,pairs);scores=indexes[ds].scores(s['question']);origins=defaultdict(list);historic_sources=[]
        for group in ('G1','G2','G3'):
            for t in selected_turns[group,ds,qid]:
                for hit in t['retrieved']:
                    cid=hit['candidate_id'];origin=dict(group=group,round=t['round'],component='retriever',trace_ref=t['trace_ref'])
                    origins[cid].append(origin)
                    if cid in t['selected_ids']:origins[cid].append({**origin,'component':'setr'})
                for component,field in [('extractor','extracted'),('judge_visible','accumulated'),('reasoner_visible','reasoner_view')]:
                    for e in t[field]:
                        cid=e['candidate_id'];c=corpus[cid];src=dict(document_id=e['document_id'],chunk_id=cid,quote=c['text'][e['start']:e['end']],span=[e['start'],e['end']])
                        historic_sources.append((src,dict(group=group,round=t['round'],component=component,trace_ref=t['trace_ref'])))
        ranked=sorted(scores,key=lambda c:(-scores[c],c));global_top=ranked[:12]
        ref_top=sorted((c for c in corpus if corpus[c]['source']['document_id'] in refs),key=lambda c:(-scores.get(c,0),c))[:12]
        for cid in global_top:origins[cid].append(dict(pool='B',component='independent_global_bm25',offline_only=True))
        for cid in ref_top:origins[cid].append(dict(pool='B',component='reference_document_search',offline_only=True))
        units={}
        def add(source,events):
            # 同篇相同原句可有多个位置；不同文献绝不按近似文本合并。
            uid='unit:'+K.E.digest([source['document_id'],source['quote']])[:24]
            row=units.setdefault(uid,dict(unit_id=uid,source=source,supports=[],origins=[],score=0.0))
            if source not in row['supports']:row['supports'].append(source)
            for ev in events:
                if ev not in row['origins']:row['origins'].append(ev)
            terms=set(words(s['question']));w=Counter(words(source['quote']))
            row['score']=sum(log(1+indexes[ds].n/(1+len(indexes[ds].post.get(x,{})))) for x in terms&w.keys())
        for source,event in historic_sources:add(source,[event])
        for cid,events in origins.items():
            if (ds,cid) not in cache:cache[ds,cid]=split_sources(corpus[cid],splitter,errors)
            for source in cache[ds,cid]:add(source,events)
        pool_b_only=sum(all(ev.get('pool')=='B' for ev in u['origins']) for u in units.values())
        # 明确有限预标注范围：优先分散文档并交替A/B，不把12句称完整证据集合。
        ranked_units=sorted((u for u in units.values() if 30<=len(u['source']['quote'])<=3500),key=lambda u:(-u['score'],u['unit_id']))
        chosen=[];docs=Counter()
        for pool in ('B','A','B','A'):
            for u in ranked_units:
                is_b=any(ev.get('pool')=='B' for ev in u['origins'])
                is_a=any(ev.get('component') in {'extractor','judge_visible','reasoner_visible'} for ev in u['origins'])
                if u['unit_id'] in chosen or docs[u['source']['document_id']]>=3 or not (is_b if pool=='B' else is_a):continue
                chosen.append(u['unit_id']);docs[u['source']['document_id']]+=1
                if len(chosen)%3==0:break
            if len(chosen)>=12:break
        for u in ranked_units:
            if len(chosen)>=12:break
            if u['unit_id'] not in chosen:chosen.append(u['unit_id'])
        availability={doc:('fixed_bioc_body_available_completeness_unverified' if ds=='tempomed' else 'publisher_fulltext_dataset_view_completeness_unverified' if ds=='medevidence' else 'released_web_document_not_clinical_fulltext') for doc in refs if any(c['source']['document_id']==doc for c in corpus.values())}
        row=dict(dataset=ds,question_id=qid,official_id=s['official_id'],question=s['question'],case_only=s['case_only'],
            candidate_units=list(units.values()),model_unit_ids=chosen[:12],pool_a_chunk_ids=sorted(cid for cid,evs in origins.items() if any('group' in e for e in evs)),
            pool_b_chunk_ids=sorted(set(global_top+ref_top)),pool_b_only_units=pool_b_only,
            corpus_path=cfg['data'][ds]+'/inputs/corpus.jsonl',source_availability=availability,
            completeness='unknown_not_gold',issues=['固定语料与有限词面搜索不能证明关键证据完整','模型仅预标注最多12条候选；其余原句保留待复核'])
        prepared.append(row)
        offline.append(dict(dataset=ds,question_id=qid,reference_answer=data[ds]['gold'][qid],associated_sources=sorted(refs),
            missing_associated_sources=sorted(refs-set(availability)),label_as_released=label,
            groups={g:dict(outcome=predictions[g,ds,qid]['outcome'],answer=predictions[g,ds,qid]['final_answer'],rounds=len(selected_turns[g,ds,qid])) for g in ('G1','G2','G3')}))
        print(ds,s['official_id'],'units',len(units),'PoolB独有',pool_b_only,flush=True)
    K.write_rows(out/'candidate_pools.jsonl',prepared);K.write_rows(out/'offline_review.jsonl',offline)
    K.write_rows(out/'sample_manifest.jsonl',samples)
    K.write_rows(out/'historical_turns.jsonl',[t for ts in selected_turns.values() for t in ts])
    K.write_rows(out/'corpus_subset.jsonl',[c for ds,d in data.items() for cid,c in d['corpus'].items() if (ds,cid) in cache])
    phase0.update(candidate_location_complete=72,candidate_units=sum(len(r['candidate_units']) for r in prepared if not r['case_only']),
        pool_b_independent_only_units=sum(r['pool_b_only_units'] for r in prepared if not r['case_only']),
        source_missing_cases=sum(bool(x['missing_associated_sources']) for x in offline),sentence_boundary_issues=errors,
        semantic_annotation_complete=0,processed_question_ids=[s['question_id'] for s in samples])
    K.write_json(out/'audit_summary.json',phase0)
    schema_dir=Path(__file__).with_name('schemas');schema_dir.mkdir()
    for name,schema in K.schemas().items():K.write_json(schema_dir/(name+'.json'),schema)
    K.write_json(out/'prepare_manifest.json',dict(input_snapshot_manifest=K.E.digest(manifest),sample_rows_sha256=K.E.digest(samples),
        fixed_inputs=[dict(path=r['path'],bytes=r['bytes'],stat=r['stat']) for r in store.files.values()],
        output_files={p.name:dict(bytes=p.stat().st_size) for p in out.glob('*') if p.is_file()},gpu=False,api=False))


if __name__=='__main__':prepare()
