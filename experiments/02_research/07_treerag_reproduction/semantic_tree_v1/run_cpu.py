"""Frozen 40-question exploratory retrieval: flat, kNN, spherical tree. CPU only."""
from pathlib import Path
from importlib import import_module
from collections import Counter,defaultdict
from dataclasses import asdict
import argparse,csv,hashlib,html,json,os,random,re,resource,subprocess,sys,time
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='4'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
ROOT=Path(__file__).resolve().parents[4];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from medical_conflict_rag.data import fingerprint,CorpusItem
from medical_conflict_rag.retrieval import DenseIndex,EncoderSpec,_digest,_vectors
from medical_conflict_rag.contracts import IdentityError
T=import_module('experiments.02_research.07_treerag_reproduction.tree_index')
P=import_module('experiments.02_research.07_treerag_reproduction.pilot')
SEED=20261127
REV='8eb2af0d9c26f70c9cdf123bf071c2341c09f60c'
DATA=ROOT/'artifacts/data/derived/medevidence/retrieved_v1'
RAW=ROOT/f'artifacts/data/raw/medevidence/{REV}/run-med-evidence/datasets/med-evidence-fulltext.jsonl'
INDEX=ROOT/'artifacts/indexes/medevidence/retrieved_v1_bge_m3_bf16'
DEFAULT=ROOT/'artifacts/runs/02_research/g4_semantic_tree_dev_20261127_01'

def rows(p):
    with p.open() as f:return [json.loads(x) for x in f if x.strip()]
def read(p):return json.loads(p.read_text())
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2);f.write('\n')
def jsonl(p,rs):
    with p.open('x') as f:
        for r in rs:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def atomic(p,x):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def record(p):return dict(path=str(p.resolve().relative_to(ROOT)),**fingerprint(p))
def verify(rs):
    for r in rs:
        if fingerprint(ROOT/r['path'])!={k:r[k] for k in ('bytes','sha256')}:raise IdentityError('Frozen file changed:'+r['path'])

def question_type(text):
    """Surface tags only, not a medical label or answer-dependent stratum."""
    s=text.lower()
    for tag,pattern in [
        ('patient_report',r'patient.*(?:report|impression)|self.report|quality of life|satisfaction'),
        ('clinician_report',r'clinician|physician.*(?:report|impression)'),
        ('safety',r'adverse|side.effect|complication|harm|safety'),
        ('mortality',r'mortality|death|survival'),
        ('diagnosis_detection',r'detect|diagnos|sensitivity|specificity'),
        ('long_term',r'long.term'),('short_term',r'short.term')]:
        if re.search(pattern,s):return tag
    return 'other_comparative_outcome'

def sample_questions(qs,metadata,n=40,seed=SEED):
    rng=random.Random(seed);order=list(qs);rng.shuffle(order)
    enriched=[dict(q,medical_specialty=metadata[q['question_id']]['medical_specialty'],surface_type=question_type(q['question'])) for q in order]
    chosen=[];seen=set()
    for field in ('surface_type','medical_specialty'):
        for value in sorted({q[field] for q in enriched}):
            if any(q[field]==value for q in chosen):continue
            q=next(q for q in enriched if q[field]==value and q['question_id'] not in seen)
            chosen.append(q);seen.add(q['question_id'])
    if len(chosen)>n:raise ValueError('Too many strata for fixed sample')
    # Fill underrepresented specialties towards their released proportions.
    totals=Counter(q['medical_specialty'] for q in enriched)
    while len(chosen)<n:
        counts=Counter(q['medical_specialty'] for q in chosen)
        q=max((q for q in enriched if q['question_id'] not in seen),key=lambda q:n*totals[q['medical_specialty']]/len(qs)-counts[q['medical_specialty']])
        chosen.append(q);seen.add(q['question_id'])
    return chosen

def normalize(x):
    x=np.asarray(x,dtype=np.float32);norm=np.linalg.norm(x,axis=1,keepdims=True)
    if np.any(norm<=0) or not np.isfinite(x).all():raise ValueError('Nonfinite/zero embedding')
    return x/norm

def spherical_kmeans(x,k,seed,weights=None,max_iter=100):
    """Weighted cosine k-means, deterministic angular k-means++ initialization."""
    x=normalize(x);n=len(x)
    if not 1<=k<=n:raise ValueError('Invalid cluster count')
    w=np.ones(n,dtype=np.float64) if weights is None else np.asarray(weights,dtype=np.float64)
    if w.shape!=(n,) or np.any(w<=0):raise ValueError('Positive weights required')
    rng=np.random.default_rng(seed);initial=[int(rng.choice(n,p=w/w.sum()))]
    while len(initial)<k:
        dist=np.maximum(0,1-np.max(x@x[initial].T,axis=1)).astype(np.float64)*w
        dist[initial]=0
        if dist.sum()<=1e-12:idx=next(i for i in range(n) if i not in initial)
        else:idx=int(rng.choice(n,p=dist/dist.sum()))
        initial.append(idx)
    centers=x[initial].copy();previous=None;repairs=0;converged=False
    for iteration in range(max_iter):
        scores=x@centers.T;labels=np.argmax(scores,axis=1);counts=np.bincount(labels,minlength=k)
        for empty in np.flatnonzero(counts==0):
            eligible=np.where(counts[labels]>1)[0]
            donor=int(eligible[np.argmin(scores[eligible,labels[eligible]])])
            counts[labels[donor]]-=1;labels[donor]=int(empty);counts[empty]+=1;repairs+=1
        new=np.zeros_like(centers)
        np.add.at(new,labels,x*w[:,None]);new=normalize(new)
        if previous is not None and np.array_equal(labels,previous):
            centers=new;converged=True;break
        centers=new;previous=labels.copy()
    return labels,centers,dict(iterations=iteration+1,converged=converged,empty_cluster_reassignments=repairs,
        objective_weighted_cosine=float(np.average(np.einsum('ij,ij->i',x,centers[labels]),weights=w)),initial_indices=initial)

def rank(scores):return np.argsort(-np.asarray(scores),kind='stable').tolist()
def bound_pool(seeds,expanded,scores,cap=128):
    if len(seeds)!=len(set(seeds)) or not set(seeds)<=set(expanded):raise ValueError('Seed identity lost')
    return list(seeds)+[i for i in rank(scores) if i in expanded and i not in seeds][:cap-len(seeds)]

def candidates(qvector,x,fine,coarse_of_fine,fc,cc,knn):
    scores=x@qvector;seeds=rank(scores)[:20]
    b=set(seeds);bpaths=defaultdict(list)
    for s in seeds:
        for i in knn[s]:b.add(int(i));bpaths[int(i)].append(s)
    seed_clusters=sorted(set(int(fine[s]) for s in seeds))
    coarse_top=rank(cc@qvector)[:2]
    related=[j for j in rank(fc@qvector) if int(coarse_of_fine[j]) in coarse_top and j not in seed_clusters][:3]
    groups=sorted(set(seed_clusters+related));c=set(seeds)|set(np.flatnonzero(np.isin(fine,groups)).tolist())
    pools={'A':seeds,'B':bound_pool(seeds,b,scores),'C':bound_pool(seeds,c,scores)}
    return pools,scores,dict(B_expanded_before_cap=len(b),C_expanded_before_cap=len(c),
        B_knn_seed_paths={str(i):ss for i,ss in bpaths.items()},C_seed_fine_clusters=seed_clusters,
        C_related_fine_clusters=related,C_top_coarse_clusters=coarse_top,C_fine_clusters=groups)

def source_proxy(indices,cs,gold_docs):
    docset={cs[i].source.document_id for i in indices};matches=docset&set(gold_docs)
    return dict(source_proxy_document_coverage=len(matches)/len(gold_docs) if gold_docs else None,
        source_proxy_documents_found=sorted(matches),source_proxy_documents_expected=list(gold_docs),
        unique_documents=len(docset),unique_texts=len({digest(cs[i].text) for i in indices}),
        gold_chunk_recall=None,gold_evidence_recall=None,medical_accuracy=None)

def freeze(run):
    run.mkdir(parents=True,exist_ok=False)
    qs=rows(DATA/'inputs/questions.jsonl');raw=rows(RAW)
    metadata={f'medevidence:{REV}:qid:{r["question_id"]}':{'medical_specialty':r['medical_specialty']} for r in raw}
    if len(qs)!=284 or len(metadata)!=284 or {q['question_id'] for q in qs}!=set(metadata):raise IdentityError('Question scope mismatch')
    selected=sample_questions(qs,metadata);query_records=[];sample=[]
    for i,q in enumerate(selected):
        clean={k:q[k] for k in ('question_id','question','language')}
        query_records.append(clean)
        sample.append(dict(**q,sampling_position=i,query_text_sha256=digest(q['question']),
            source_questions=record(DATA/'inputs/questions.jsonl'),status='exploratory_previously_evaluated_test_subset',
            independent_dev=False,answer_used_for_sampling=False))
    jsonl(run/'queries.jsonl',query_records);jsonl(run/'sample_manifest.jsonl',sample)
    # Freeze inspection subset before ranking; no choice based on C gains.
    review=[]
    for q in selected:
        if q['surface_type'] not in {r['surface_type'] for r in review}:review.append(q)
    review=review[:10]+[q for q in selected if q not in review][:max(0,10-len(review))]
    write(run/'review_question_ids.json',[q['question_id'] for q in review])
    im=read(INDEX/'manifest.json');cs=T.load_corpus(DATA/'inputs/corpus.jsonl');spec=EncoderSpec(**im['encoding'])
    dense=DenseIndex.load(INDEX,tuple(CorpusItem(c,c.text) for c in cs),spec)
    if len(cs)!=2709 or spec.dimension!=1024 or spec.asset_id!='bge_m3' or spec.simulation:raise IdentityError('Frozen corpus/index scope changed')
    labels={r['question_id']:r for r in rows(DATA/'evaluation/labels.jsonl')}
    # Only source associations, never answers, are projected into offline proxy file.
    jsonl(run/'offline_source_proxy.jsonl',[dict(question_id=q['question_id'],document_ids=labels[q['question_id']]['relevant_document_ids'],
        level='publisher_associated_document_source_proxy',gold_spans=None,human_verified=False) for q in selected])
    if any(labels[q['question_id']]['gold_passage_spans'] is not None for q in selected):raise ValueError('Unexpected Gold spans need separate audit')
    local_files=sorted((ROOT/f'artifacts/data/raw/medevidence/{REV}').rglob('*'))
    split_info=dict(independent_train_dev_found=False,scope='local released snapshot and existing preparation; no claim about unavailable external versions',
        local_files=[str(p.relative_to(ROOT)) for p in local_files if p.is_file()],raw_keys=sorted(raw[0]),
        preparation_split_created=read(ROOT/'artifacts/data/derived/medevidence/preparation_v1/fulltext/manifest.json')['split_created'],
        fulltext_and_abstract='Same 284 question IDs, alternative evidence views, not separate splits',
        independent_dev=False,test_contamination_risk='All 40 were already evaluated in frozen benchmark; development on these questions is exploratory only',
        selection='seeded permutation; cover all surface types and released specialties, then fill most underrepresented specialty proportion',
        seed=SEED,question_count=40,specialty_counts=dict(Counter(q['medical_specialty'] for q in selected)),surface_counts=dict(Counter(q['surface_type'] for q in selected)))
    abstract=rows(ROOT/f'artifacts/data/raw/medevidence/{REV}/run-med-evidence/datasets/med-evidence-abstract.jsonl')
    if {r['question_id'] for r in raw}!={r['question_id'] for r in abstract}:raise IdentityError('Abstract/fulltext ID sets differ')
    write(run/'split_audit.json',split_info)
    jsonl(run/'chunk_registry.jsonl',[dict(candidate_id=c.candidate_id,document_id=c.source.document_id,text=c.text,
        source=asdict(c.source),structure_refs=c.structure_refs,vector_row=i,original_text_sha256=digest(c.text)) for i,c in enumerate(cs)])
    files=[DATA/'inputs/questions.jsonl',DATA/'inputs/corpus.jsonl',DATA/'evaluation/labels.jsonl',RAW,INDEX/'manifest.json',INDEX/'vectors.npy',Path(__file__),Path(T.__file__),ROOT/'src/medical_conflict_rag/retrieval.py']
    manifest=dict(seed=SEED,questions=40,chunks=2709,documents=329,index_encoding=asdict(spec),files=[record(p) for p in files],
        frozen_inputs=[record(run/p) for p in ('queries.jsonl','sample_manifest.jsonl','review_question_ids.json','offline_source_proxy.jsonl','chunk_registry.jsonl')],
        git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        plan=dict(fine_clusters=96,coarse_clusters=12,knn_per_seed=8,seed_k=20,max_candidates=128,related_coarse=2,related_fine=3,
            maximum_iterations=100,coarse_weight='fine cluster member counts',candidate_bound='keep seed20 then original query cosine descending; original index row resolves ties',
            rerank_top_k=20,rerank_batch_size=1,rerank_max_tokens=8192,
            budget_note='A scores20 while B/C score <=128; shared maximum and finalTop20, NOT equal actual scorer cost; unique pairs cached across arms'),
        LLM_calls=0,full_chunk_reencoding=0,formal_QA=False,medical_gold=False,hyperparameter_search=False)
    write(run/'manifest.json',manifest)
    print('[freeze] 40 exploratory questions; 2709 exact cached vectors',flush=True)
    return cs,dense

def cpu_encode(run,spec):
    import torch
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(4)
    directory=P.model_path('bge_m3');receipt=read(directory/'DOWNLOAD.json');files={}
    if receipt['canonical_revision']!=spec.revision:raise IdentityError('Query BGE revision differs')
    for f in receipt['files']:
        actual=fingerprint(directory/f['path'])
        if actual!={k:f[k] for k in ('bytes','sha256')}:raise IdentityError('BGE asset changed')
        files[f['path']]=actual
    if _digest(files)!=spec.asset_content_sha256:raise IdentityError('CPU encoder weights differ from index')
    tok=AutoTokenizer.from_pretrained(str(directory),local_files_only=True,trust_remote_code=False);tok.padding_side='right'
    queries=rows(run/'queries.jsonl');enc=tok([q['question'] for q in queries],padding=False,truncation=False,add_special_tokens=True)
    lengths=list(map(len,enc['input_ids']))
    if max(lengths)>spec.max_length:raise ValueError('Query too long; no truncation')
    started=time.monotonic()
    model=AutoModel.from_pretrained(str(directory),local_files_only=True,trust_remote_code=False,dtype=torch.bfloat16).to('cpu').eval()
    load=time.monotonic()-started;vs=[];batch_records=[]
    for off in range(0,len(queries),4):
        tick=time.monotonic();b=tok.pad({k:v[off:off+4] for k,v in enc.items()},padding=True,return_tensors='pt')
        with torch.inference_mode():v=torch.nn.functional.normalize(model(**b).last_hidden_state[:,0].float(),p=2,dim=1).numpy()
        vs.append(v);batch_records.append(dict(start=off,count=len(v),seconds=time.monotonic()-tick))
        print('[CPU query encoding]',off+len(v),'/40',flush=True)
    vectors=_vectors(np.concatenate(vs),40,1024);np.save(run/'query_vectors.npy',vectors,allow_pickle=False)
    write(run/'query_encoding.json',dict(device='cpu',dtype='bfloat16',batch_size=4,threads=4,pooling='CLS',normalization='l2',query_prefix='',
        spec=asdict(spec),new_queries=40,new_chunks=0,input_tokens=sum(lengths),max_input_tokens=max(lengths),
        question_ids=[q['question_id'] for q in queries],input_file=record(run/'queries.jsonl'),vectors=record(run/'query_vectors.npy'),
        model_files=files,load_seconds=load,batches=batch_records,elapsed_seconds=time.monotonic()-started,
        hardware_note='Shared CPU query embeddings for all arms; BF16 CPU may differ numerically from historical CUDA embeddings; no historical-query bitwise equivalence claim'))
    del model
    return vectors

def cluster(run,cs,x):
    started=time.monotonic();fine,fc,fd=spherical_kmeans(x,96,SEED)
    counts=np.bincount(fine,minlength=96);coarse,cc,cd=spherical_kmeans(fc,12,SEED,counts)
    np.savez(run/'tree_arrays.npz',fine_labels=fine,fine_centroids=fc,coarse_of_fine=coarse,coarse_centroids=cc)
    records=[]
    for j in range(96):
        members=np.flatnonzero(fine==j);scores=x[members]@fc[j];docs=Counter(cs[i].source.document_id for i in members)
        n=len(members);summed=x[members].sum(axis=0,dtype=np.float64)
        pair=float((summed@summed-n)/(n*(n-1))) if n>1 else None
        representatives=members[np.argsort(-scores,kind='stable')[:3]]
        records.append(dict(fine_id=j,coarse_id=int(coarse[j]),size=n,documents=len(docs),document_counts=dict(docs),
            largest_document_share=max(docs.values())/n,mean_centroid_cosine=float(scores.mean()),p05_centroid_cosine=float(np.quantile(scores,.05)),
            mean_pairwise_cosine=pair,member_ids=[cs[i].candidate_id for i in members],
            representatives=[dict(candidate_id=cs[i].candidate_id,document_id=cs[i].source.document_id,text=cs[i].text,cosine=float(x[i]@fc[j])) for i in representatives],
            medical_stance_homogeneity=None,generated_title=None))
    jsonl(run/'clusters.jsonl',records)
    jsonl(run/'semantic_tree_nodes.jsonl',[
        *[dict(node_id=f'coarse:{j}',parent_id=None,kind='coarse_cluster') for j in range(12)],
        *[dict(node_id=f'fine:{j}',parent_id=f'coarse:{coarse[j]}',kind='fine_cluster') for j in range(96)],
        *[dict(node_id=f'chunk:{i}',parent_id=f'fine:{fine[i]}',kind='chunk',candidate_id=c.candidate_id,document_id=c.source.document_id,vector_row=i) for i,c in enumerate(cs)]])
    # Full kNN is small: 2709^2 float32 (~28 MB), excludes self only, not aliases.
    sim=x@x.T;np.fill_diagonal(sim,-np.inf);knn=np.argsort(-sim,axis=1,kind='stable')[:,:8];np.save(run/'knn8.npy',knn,allow_pickle=False)
    summary=dict(fine=fd,coarse=cd,elapsed_seconds=time.monotonic()-started,clusters=96,coarse_clusters=12,
        sizes=dict(min=int(counts.min()),median=float(np.median(counts)),max=int(counts.max())),
        singleton_clusters=int(sum(counts==1)),cross_document_clusters=sum(r['documents']>1 for r in records),
        mean_cluster_documents=float(np.mean([r['documents'] for r in records])),
        weighted_centroid_cosine=float(np.average([r['mean_centroid_cosine'] for r in records],weights=counts)),
        mean_pairwise_cosine_non_singletons=float(np.mean([r['mean_pairwise_cosine'] for r in records if r['mean_pairwise_cosine'] is not None])),
        chunk_identity_coverage=len(set(c.candidate_id for c in cs)),medical_cluster_quality=None,
        empty_clusters=0,similarity_is_not_same_stance=True)
    write(run/'cluster_summary.json',summary)
    return fine,coarse,fc,cc,knn

def compare(run,cs,x,qv,arrays):
    fine,coarse,fc,cc,knn=arrays;qs=rows(run/'queries.jsonl');proxies={r['question_id']:r['document_ids'] for r in rows(run/'offline_source_proxy.jsonl')}
    records=[];pairwise=[]
    for qi,q in enumerate(qs):
        tick=time.monotonic();pools,scores,paths=candidates(qv[qi],x,fine,coarse,fc,cc,knn);elapsed=time.monotonic()-tick
        for method,pool in pools.items():
            if len(pool)>128 or len(pool)!=len(set(pool)) or not set(pools['A'])<=set(pool):raise IdentityError('Candidate gate failed')
            seed_docs={cs[i].source.document_id for i in pools['A']};added=[i for i in pool if i not in pools['A']]
            records.append(dict(question_id=q['question_id'],method=method,indices=pool,candidate_ids=[cs[i].candidate_id for i in pool],
                query_cosine=[float(scores[i]) for i in pool],count=len(pool),seed_ids=[cs[i].candidate_id for i in pools['A']],
                added_ids=[cs[i].candidate_id for i in added],new_documents=sorted({cs[i].source.document_id for i in added}-seed_docs),
                added_source_proxy_hits=[cs[i].candidate_id for i in added if cs[i].source.document_id in proxies[q['question_id']]],
                added_same_document_as_seed=sum(cs[i].source.document_id in seed_docs for i in added),
                metrics=source_proxy(pool,cs,proxies[q['question_id']]),
                pre_rerank_top20_metrics=source_proxy(pool[:20],cs,proxies[q['question_id']]),
                shared_candidate_generation_seconds=elapsed,paths=paths if method!='A' else {}))
        for left,right in [('A','B'),('A','C'),('B','C')]:
            a,b=set(pools[left]),set(pools[right]);pairwise.append(dict(question_id=q['question_id'],left=left,right=right,intersection=len(a&b),jaccard=len(a&b)/len(a|b)))
    jsonl(run/'candidate_results.jsonl',records);jsonl(run/'candidate_overlap.jsonl',pairwise)
    # Raw text remains separately bound to original corpus; never a generated summary.
    summary={}
    for method in ('A','B','C'):
        rs=[r for r in records if r['method']==method]
        summary[method]=dict(questions=len(rs),mean_candidates=float(np.mean([r['count'] for r in rs])),
            mean_added_candidates=float(np.mean([len(r['added_ids']) for r in rs])),mean_new_documents=float(np.mean([len(r['new_documents']) for r in rs])),
            mean_source_proxy_document_coverage=float(np.mean([r['metrics']['source_proxy_document_coverage'] for r in rs])),
            full_source_proxy_coverage=sum(r['metrics']['source_proxy_document_coverage']==1 for r in rs),
            gold_evidence_recall=None,QA_accuracy=None)
    unique_pairs=sum(len(set().union(*(set(r['candidate_ids']) for r in records if r['question_id']==q['question_id']))) for q in qs)
    summary['candidate_gate']=dict(passed=True,questions=40,results=120,identity_checked=True,seeds_preserved=True,
        no_duplicates=True,max_candidates=128,medical_quality_confirmed=False,rerank_unique_pairs=unique_pairs,
        logical_scoring_pairs=sum(r['count'] for r in records),note='A=20 and B/C<=128: equal maximum budget, unequal actual scorer work')
    write(run/'candidate_summary.json',summary)
    print('[candidate gate passed]',unique_pairs,'unique rerank pairs',flush=True)

def make_review(run,final=False):
    qs={r['question_id']:r for r in rows(run/'queries.jsonl')};registry={r['candidate_id']:r for r in rows(run/'chunk_registry.jsonl')}
    items=rows(run/('rerank_results.jsonl' if final else 'candidate_results.jsonl'));lookup={(r['question_id'],r['method']):r for r in items}
    ids=read(run/'review_question_ids.json');md=['# 10题原文人工审查','',
        '固定在检索前选定，非按C是否获益选例。原问题来自已评测284题；仅作探索诊断。来源关联不是关键证据Gold，不含自动医学判分。', '']
    page=['<!doctype html><meta charset="utf-8"><title>G4 semantic tree review</title><style>body{font:16px sans-serif;margin:24px}section{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}article{min-width:0;border:1px solid #ccc;padding:12px}pre{white-space:pre-wrap;word-wrap:break-word}textarea{width:90%;height:70px}</style>','<h1>40题探索检索：固定10题人工检查</h1><p>相同向量、题面与最终Top20。聚类同组不代表医学立场一致。文本框只作现场笔记，不提交或保存Gold。</p>']
    export=[]
    for qid in ids:
        q=qs[qid];md+=['## '+qid.split(':')[-1],q['question'],''];page+=['<h2>'+html.escape(qid)+'</h2><p>'+html.escape(q['question'])+'</p><section>']
        record_q=dict(question_id=qid,question=q['question'],arms={})
        for method in ('A','B','C'):
            r=lookup[qid,method];selected=r['final_ids'] if final else r['candidate_ids'][:20]
            page.append('<article><h3>'+method+'</h3><p>候选数 '+str(r.get('count',r.get('candidate_count')))+'；'+html.escape(str(r['metrics']))+'</p>')
            md+=['### '+method, '']
            record_q['arms'][method]=dict(metadata=r,top20=[registry[cid] for cid in selected])
            for rankno,cid in enumerate(selected,1):
                c=registry[cid];page+=['<details><summary>'+str(rankno)+' '+html.escape(cid)+'</summary><pre>'+html.escape(c['text'])+'</pre><pre>'+html.escape(json.dumps(c['structure_refs'],ensure_ascii=False))+'</pre></details>']
                if rankno<=2:md += [f'{rankno}. `{cid}` / `{c["document_id"]}`', '> '+c['text'][:550].replace('\n',' ')+' …（展示截段；完整原文在HTML/JSONL）','']
            if not final:
                page.append('<details><summary>新增候选（完整列表）</summary>')
                for cid in r['added_ids']:
                    c=registry[cid];page.append('<details><summary>'+html.escape(cid)+'</summary><pre>'+html.escape(c['text'])+'</pre></details>')
                page.append('</details>')
            page.append('<textarea placeholder="人工记录：条件匹配、关键结论、缺失上下文；不自动标Gold"></textarea></article>')
        page.append('</section>');export.append(record_q)
    suffix='reranked' if final else 'candidates'
    (run/f'review_10_{suffix}.html').write_text(''.join(page));(run/f'review_10_{suffix}.md').write_text('\n'.join(md)+'\n')
    jsonl(run/f'review_10_{suffix}.jsonl',export)

def report(run):
    split=read(run/'split_audit.json');cluster=read(run/'cluster_summary.json');summary=read(run/'candidate_summary.json')
    lines=['# G4 Route B：MedEvidence 无LLM语义树首轮','',
        '## 数据与比较边界','',
        '本地未找到独立Train/Dev。固定seed=20261127，从已评测284题取40题，覆盖全部11个发布方医学专科及题面规则类别。此为探索诊断集，不能作为独立开发/测试集报告改进。答案不参与抽样、编码、聚类或重排。',
        '', 'A=Flat Top20；B=同Top20＋每个种子8个向量近邻；C=同Top20所属细簇＋Query最相关2个粗簇中的3个其他细簇。B/C都保住种子20，再按同一Query余弦截到128。',
        '', '最终重排均Top20、同一模型/输入上限。A实际20对、B/C最多128对，因此不是等实际计算量实验；需同时看额外成本。新增候选同分用原Chunk顺序，重复正文不同ID不擅自合并。',
        '', '## CPU候选池','', '| 方法 | 平均候选数 | 平均新增文档 | 来源代理覆盖率 | 来源全覆盖题 |', '|---|---:|---:|---:|---:|']
    for m in ('A','B','C'):
        r=summary[m];lines.append(f'| {m} | {r["mean_candidates"]:.2f} | {r["mean_new_documents"]:.2f} | {r["mean_source_proxy_document_coverage"]:.2%} | {r["full_source_proxy_coverage"]}/40 |')
    lines+=['', '这里是发布方关联文档的 Source Proxy。没有关键Chunk/句子的可靠人工Gold，Evidence Recall、医学准确率、QA EM/F1均为NA。B/C候选更多造成的覆盖提升不能直接算方法收益，需看重排后同Top20及成本。',
        '', '## 聚类质量','',f'96细簇、12粗簇；细簇大小min/median/max={cluster["sizes"]}；跨文档细簇{cluster["cross_document_clusters"]}/96；按Chunk加权的簇中心余弦{cluster["weighted_centroid_cosine"]:.4f}。',
        '使用确定性spherical k-means，粗簇对细簇中心按成员数加权；无LLM标签、无监督答案、无参数搜索。同簇只表示向量接近，不证明相同人群、Outcome或结论方向。',
        '', '## 结果与成本文件','',
        '- sample_manifest.jsonl / split_audit.json：题单、种子、来源、Hash、污染限制。',
        '- clusters.jsonl / semantic_tree_nodes.jsonl / tree_arrays.npz：分组、原文代表、父子关系。',
        '- candidate_results.jsonl / candidate_overlap.jsonl：120份候选、路径、分数、重合率和新增来源。',
        '- review_10_candidates.html / .jsonl / .md：固定10题，完整原文便于人工对照。',
        '- query_encoding.json：只新增40条Query的CPU编码；原2709块向量未重算。',
        '', '重排状态：'+('已完成，见rerank_summary.json与review_10_reranked.html。' if (run/'rerank_summary.json').exists() else '尚未运行；候选检查通过后仅允许GPU1，不占用G5的GPU0。'),
        '', '本轮不连接SetR/Judge/Reasoner、不训练、不跑正式QA、不扩大三个Benchmark。当前不能根据候选代理指标宣称医学检索收益。']
    (run/'report.md').write_text('\n'.join(lines)+'\n')

def main():
    a=argparse.ArgumentParser();a.add_argument('--run',type=Path,default=DEFAULT);ns=a.parse_args();run=ns.run.resolve()
    start=time.monotonic();cs,dense=freeze(run)
    try:
        atomic(run/'status.json',dict(state='cpu_running',stage='clustering'))
        x=np.asarray(dense._vectors);arrays=cluster(run,cs,x)
        atomic(run/'status.json',dict(state='cpu_running',stage='query_encoding'))
        qv=cpu_encode(run,dense.spec);compare(run,cs,x,qv,arrays);make_review(run)
        manifest=read(run/'manifest.json');verify(manifest['files']+manifest['frozen_inputs'])
        write(run/'cpu_acceptance.json',dict(passed=True,queries=40,arms=3,records=120,ids_unique=True,
            no_chunk_reencoding=True,source_fingerprints_unchanged=True,GPU_calls=0,LLM_calls=0,
            elapsed_seconds=time.monotonic()-start,process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
        atomic(run/'status.json',dict(state='cpu_completed',elapsed_seconds=time.monotonic()-start,rerank='not_started'))
        report(run)
    except BaseException as exc:
        atomic(run/'status.json',dict(state='failed',error_type=type(exc).__name__,error=str(exc),elapsed_seconds=time.monotonic()-start));raise

if __name__=='__main__':main()
