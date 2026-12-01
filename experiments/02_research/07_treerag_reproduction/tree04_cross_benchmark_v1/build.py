"""Extend frozen G4 Route A native scaffold to existing Health/Med corpora.

CPU-only: original source maps, native tree, and exact existing BGE index reuse.
No inferred headings, new chunks, model labels, benchmark answers or new vectors.
Document shards are atomic and resumable only with identical source fingerprints.
"""
from collections import Counter,defaultdict
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
import argparse,csv,hashlib,html,json,os,resource,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
T=import_module('experiments.02_research.07_treerag_reproduction.tree_index')
P=import_module('experiments.03_benchmark.common.prepare_text_evidence')
from medical_conflict_rag.data import CorpusItem,fingerprint
from medical_conflict_rag.retrieval import DenseIndex,EncoderSpec
from medical_conflict_rag.contracts import IdentityError
DS={
 'healthcontradict':dict(documents=1840,chunks=12905,revision='97925bfb8680721be9d36e43397f988a6d499634',raw='doc/doc-all-stance.csv',preparation='preparation_v1'),
 'medevidence':dict(documents=329,chunks=2709,revision='8eb2af0d9c26f70c9cdf123bf071c2341c09f60c',raw='run-med-evidence/datasets/med-evidence-fulltext.jsonl',preparation='preparation_v1/fulltext')}
DEFAULT=ROOT/'artifacts/runs/02_research/07_treerag_reproduction/g4_health_med_build_20261127_01'

def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
def atomic(p,v):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def atomic_text(p,content):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(content);t.replace(p)
def read(p):return json.loads(p.read_text())
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def local(p):return str(p.relative_to(ROOT))
def stamp():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def raw_documents(ds,path,needed):
    """Project public source fields only; never retain answers/stances/query associations."""
    docs={}
    def add(key,v):
        if key not in needed:return
        if key in docs and docs[key]!=v:raise IdentityError('Raw document identity collision:'+key)
        docs[key]=v
    if ds=='healthcontradict':
        csv.field_size_limit(sys.maxsize)
        with path.open(newline='') as f:
            for r in csv.DictReader(f):add(r['doc_id'],dict(title='',content=r['text']))
    else:
        with path.open() as f:
            for line in f:
                for key,r in json.loads(line)['sources'].items():
                    if str(r['article_id'])!=key:raise IdentityError('Raw PMID mismatch')
                    add('pubmed:'+key,dict(title=r['title'],content=r['content']))
    if set(docs)!=needed:raise IdentityError('Missing raw document')
    return docs

def verify_locators(ds,path,candidates):
    if ds=='healthcontradict':
        for c in candidates:
            if c.structure_refs['source_locator']!=dict(format='csv',doc_id=c.source.document_id,field='text'):
                raise IdentityError('Raw CSV locator mismatch')
    else:
        byrow=defaultdict(list)
        for c in candidates:
            loc=c.structure_refs['source_locator'];idx=loc.get('row_index')
            if type(idx)!=int or idx<0 or loc!=dict(format='jsonl',view='fulltext',row_index=idx,field_path=['sources',c.source.document_id.removeprefix('pubmed:')]):
                raise IdentityError('Raw JSONL locator mismatch')
            byrow[idx].append(c)
        with path.open() as f:
            for idx,line in enumerate(f):
                if idx not in byrow:continue
                sources=json.loads(line)['sources']
                for c in byrow.pop(idx):
                    src=sources.get(c.source.document_id.removeprefix('pubmed:'))
                    if src is None:raise IdentityError('Raw JSONL row has no declared source')
                    for s in c.structure_refs['source_map']:
                        o=s['origin']
                        if o and src[o['field']][o['char_start']:o['char_end']]!=c.text[s['render_start']:s['render_end']]:
                            raise IdentityError('Raw row locator/source quote mismatch')
        if byrow:raise IdentityError('Raw locator row missing')

def verify_document(candidates,raw):
    """Every rendered byte is either exact source text or declared whitespace."""
    coverage=[];spans=0;formatting=0;flags=Counter();body_source='content'
    if not raw['content'].strip():raise IdentityError('Empty source body')
    doc=candidates[0].source.document_id
    for c in candidates:
        if c.source.document_id!=doc:raise IdentityError('Mixed document shard')
        if tuple(c.source.section_path)!=(tuple([raw['title']]) if raw['title'] else ()):
            raise IdentityError('Invented/different source heading')
        cursor=0
        for s in c.structure_refs['source_map']:
            a,z=s['render_start'],s['render_end'];origin=s['origin']
            if type(a)!=int or type(z)!=int or a!=cursor or not a<z<=len(c.text):raise IdentityError('Rendered source-map gap/overlap')
            quote=c.text[a:z];cursor=z
            if origin is None:
                if s['role']!='formatting' or quote.strip():raise IdentityError('Unattributed non-formatting text')
                formatting+=1;continue
            field=origin.get('field');start,end=origin.get('char_start'),origin.get('char_end')
            if field not in {'title','content'} or type(start)!=int or type(end)!=int or not 0<=start<end<=len(raw[field]):raise IdentityError('Invalid source offsets')
            if raw[field][start:end]!=quote:raise IdentityError('Source quote mismatch')
            if (field=='title')!=(s['role']=='heading'):raise IdentityError('Source field/role mismatch')
            if field=='content':coverage.append((start,end))
            spans+=1
        if cursor!=len(c.text):raise IdentityError('Unmapped chunk suffix')
        flags.update(c.structure_refs['flags'])
    if not P.CHUNKS.intervals_cover(raw['content'],coverage):raise IdentityError('Document body coverage lost')
    return dict(document_id=doc,chunks=len(candidates),source_spans=spans,formatting_spans=formatting,
        full_body_character_coverage=True,source_content_sha256=digest(raw['content']),source_title_sha256=digest(raw['title']),
        original_flags=dict(flags),source_coverage_is_medical_correctness=False)

def select_smoke(bydoc):
    ids=sorted(bydoc,key=lambda k:(len(bydoc[k]),k))
    return list(dict.fromkeys([ids[0],ids[len(ids)//2],ids[-1]]))

def node_checks(tree):
    counts=Counter(n['kind'] for n in tree.nodes.values())
    for n in tree.nodes.values():
        if n['kind']=='section' and (not isinstance(n['title'],str) or not n['title'].strip()):raise IdentityError('Empty actual section title')
        if n['kind']=='generated_group':raise IdentityError('No model-generated groups in Route A native build')
    return dict(kinds=dict(counts),nodes=len(tree.nodes),chunks=len(tree.candidates),
        documents=len({c.source.document_id for c in tree.candidates.values()}),
        empty_generated_labels=0,generated_labels_not_requested=True,cycles=0,cross_source_parents=0,
        maximum_document_chunks=max(Counter(c.source.document_id for c in tree.candidates.values()).values()),
        original_ids_and_order_preserved=True)

def bundle(ds):
    cfg=DS[ds];data=ROOT/f'artifacts/data/derived/{ds}/retrieved_v1';corpus=data/'inputs/corpus.jsonl'
    prep=ROOT/f'artifacts/data/derived/{ds}'/cfg['preparation']/'manifest.json'
    raw=ROOT/f'artifacts/data/raw/{ds}'/cfg['revision']/cfg['raw']
    index=ROOT/f'artifacts/indexes/{ds}/retrieved_v1_bge_m3_bf16'
    dm=read(data/'manifest.json');pm=read(prep)
    if fingerprint(corpus)!=dm['outputs']['inputs/corpus.jsonl'] or fingerprint(corpus)!=pm['outputs']['inputs/corpus.jsonl']:raise IdentityError('Corpus differs from frozen preparation')
    if fingerprint(raw)!=pm['inputs'][local(raw)]:raise IdentityError('Released raw source changed')
    candidates=T.load_corpus(corpus);bydoc=defaultdict(list)
    for c in candidates:bydoc[c.source.document_id].append(c)
    if (len(candidates),len(bydoc))!=(cfg['chunks'],cfg['documents']):raise IdentityError('Dataset scope changed')
    docs=raw_documents(ds,raw,set(bydoc))
    verify_locators(ds,raw,candidates)
    im=read(index/'manifest.json');spec=EncoderSpec(**im['encoding'])
    if spec.asset_id!='bge_m3' or spec.revision!='5617a9f61b028005a4858fdac845db406aefb181' or spec.simulation:raise IdentityError('Wrong existing BGE revision/index')
    dense=DenseIndex.load(index,tuple(CorpusItem(c,c.text) for c in candidates),spec)
    files={local(p):fingerprint(p) for p in [corpus,data/'manifest.json',prep,raw,index/'manifest.json',index/'vectors.npy',Path(T.__file__),Path(P.__file__),Path(__file__),ROOT/'experiments/02_research/07_treerag_reproduction/tree04_full_v1/retriever.py']}
    return candidates,bydoc,docs,dense,files,corpus,index

def build(ds,out,resume=False):
    start=time.monotonic();cs,bydoc,docs,dense,files,corpus,index=bundle(ds)
    parent=out/ds
    if parent.exists():
        if not resume:raise FileExistsError('Existing tree build; use explicit --resume')
        manifest=read(parent/'build_manifest.json')
        if manifest['files']!=files:raise IdentityError('Resume source/code fingerprints changed')
        if (parent/'status.json').exists() and read(parent/'status.json')['state']=='completed':
            verify_completed(parent,cs,dense);print('[reuse completed]',ds,flush=True);return
    else:
        parent.mkdir(parents=True)
        write(parent/'build_manifest.json',dict(dataset=ds,created_at=stamp(),files=files,
            git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            randomness='none; deterministic source order; exact frozen vectors',
            source_count=len(bydoc),chunk_count=len(cs),cpu_only=True,physical_gpu_if_needed=1,
            index_reused=local(index),new_model_calls=0,new_document_encodings=0,new_query_encodings=0,
            method='existing G4 Route A TreeIndex.native plus frozen original-text BGE index',
            prompt=None,prompt_reason='Native chapter adapter does not generate headings; no new Qwen task',
            source_metadata_policy='Use existing section_path exactly; no inferred XML/table/semantic labels',
            gpu_priority='G5 primary; this build needs no new GPU',documents_per_shard=50))
    try:
        smokeids=select_smoke(bydoc);smokecs=tuple(c for c in cs if c.source.document_id in smokeids)
        if not (parent/'smoke.json').exists():
            audits=[verify_document(bydoc[k],docs[k]) for k in smokeids]
            tr=T.TreeIndex.native(smokecs);sc=node_checks(tr)
            write(parent/'smoke.json',dict(passed=True,selection='shortest/median/longest by chunk count; no question or Gold used',
                document_ids=smokeids,audits=audits,tree=sc,model_outputs=0,gpu_calls=0,
                clinical_semantics='NA; mechanical source/structure smoke only',elapsed_seconds=time.monotonic()-start))
            write(parent/'smoke_nodes.json',list(tr.nodes.values()))
            print('[SMOKE PASS]',ds,len(smokeids),'documents',len(smokecs),'chunks',flush=True)
        elif not read(parent/'smoke.json')['passed']:raise RuntimeError('Historical Smoke failed; no continuation')
        shards=parent/'shards';shards.mkdir(exist_ok=True);ids=list(bydoc);position={c.candidate_id:i for i,c in enumerate(cs)}
        for offset in range(0,len(ids),50):
            keys=ids[offset:offset+50];file=shards/f'{offset//50:04d}.json'
            if file.exists():
                piece=read(file)
                if piece['document_ids']!=keys or piece['source_fingerprints']!=files:raise IdentityError('Shard resume identity changed')
                for d in piece['documents']:
                    original=bydoc[d['document_id']]
                    check=T.TreeIndex(original,d['nodes'])
                    if d['audit']['source_content_sha256']!=digest(docs[d['document_id']]['content']):raise IdentityError('Shard source changed')
            else:
                units=[]
                for key in keys:
                    audit=verify_document(bydoc[key],docs[key]);tree=T.TreeIndex.native(bydoc[key]);node_checks(tree)
                    nodes=list(tree.nodes.values());order=[position[c.candidate_id] for c in bydoc[key]]
                    for n in nodes:n['order']=order[n['order']]
                    units.append(dict(document_id=key,audit=audit,nodes=nodes))
                # Shard is a whole JSON transaction; a .tmp is never considered committed.
                atomic(file,dict(document_ids=keys,documents=units,source_fingerprints=files))
            atomic(parent/'status.json',dict(state='building',completed_documents=min(offset+50,len(ids)),total_documents=len(ids),
                shards_completed=offset//50+1,elapsed_seconds=time.monotonic()-start,updated_at=stamp()))
            print('[shard]',ds,min(offset+50,len(ids)),'/',len(ids),flush=True)
        pieces=[read(p) for p in sorted(shards.glob('*.json'))]
        nodes=[n for p in pieces for d in p['documents'] for n in d['nodes']]
        audits=[d['audit'] for p in pieces for d in p['documents']]
        tree=T.TreeIndex(cs,nodes);summary=node_checks(tree)
        native=T.TreeIndex.native(cs)
        if list(native.nodes.values())!=nodes:raise IdentityError('Sharded construction differs from original G4 native builder')
        structure=parent/'structure';structure.mkdir(exist_ok=True)
        target=structure/'nodes.jsonl'
        content=''.join(json.dumps(n,ensure_ascii=False)+'\n' for n in nodes)
        if target.exists():
            if target.read_text()!=content:raise IdentityError('Completed node file differs')
        else:atomic_text(target,content)
        m=dict(mode='native_section_scaffold_not_llm_treerag',chunks=len(cs),documents=len(bydoc),source_roots=len(bydoc),
            nodes=len(nodes),leaves=len(cs),metadata_only_sections=sum(n['kind']=='section' and n['source_locator']['precision']=='metadata_path_only' for n in nodes),
            source=dict(path=local(corpus),**fingerprint(corpus)),nodes_file=fingerprint(target),gpu=False,api=False,llm_grouping=False,
            embedding_index_built=False,embedding_index_reused=True,labels_read=False,original_data_modified=False)
        if (structure/'manifest.json').exists():
            if read(structure/'manifest.json')!=m:raise IdentityError('Tree manifest differs')
        else:write(structure/'manifest.json',m)
        loaded=T.TreeIndex.load(structure)
        if loaded.candidates!=tree.candidates:raise IdentityError('Tree roundtrip altered original chunks')
        mappings=parent/'chunk_mapping.jsonl'
        if not mappings.exists():
            temporary=mappings.with_suffix('.jsonl.tmp')
            with temporary.open('w') as f:
                for i,c in enumerate(cs):
                    f.write(json.dumps(dict(candidate_id=c.candidate_id,document_id=c.source.document_id,leaf_id=tree.leaf_by_chunk[c.candidate_id],
                        vector_row=i,original_text_sha256=digest(c.text),source=asdict(c.source),structure_refs=c.structure_refs,
                        xml_node_path=None,xml_note='Original release is flat CSV/JSONL; no recoverable XML path invented'),ensure_ascii=False)+'\n')
            temporary.replace(mappings)
        flags=Counter()
        for a in audits:flags.update(a['original_flags'])
        pointer=dict(schema='g4_route_a_existing_dense_index_reference_v1',tree=local(structure),dense_index=local(index),
            dense_manifest=fingerprint(index/'manifest.json'),vector_file=fingerprint(index/'vectors.npy'),
            vector_rows=len(cs),dimension=dense.spec.dimension,encoding=asdict(dense.spec),
            new_document_encodings=0,generated_titles_in_embeddings=False,chunk_mapping=fingerprint(mappings),
            candidate_identity_verified=True,rows=[],labels=[],retriever='tree04_full_v1.retriever.StructuredRetriever',
            seed_top_k=20,max_pool=128,final_top_k=20,reranker='bge-reranker-v2-m3',
            reranker_revision='953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e',no_QA_executed=True)
        if not (parent/'index_reference.json').exists():write(parent/'index_reference.json',pointer)
        else:
            if read(parent/'index_reference.json')!=pointer:raise IdentityError('Index binding changed')
        for p,before in files.items():
            if fingerprint(ROOT/p)!=before:raise IdentityError('Source changed during build:'+p)
        atomic(parent/'status.json',dict(state='completed',completed_documents=len(bydoc),total_documents=len(bydoc),
            completed_chunks=len(cs),total_chunks=len(cs),tree=summary,index_rows=len(cs),index_dimension=dense.spec.dimension,
            original_source_spans_verified=sum(a['source_spans'] for a in audits),formatting_spans_verified=sum(a['formatting_spans'] for a in audits),
            all_source_body_coverage=True,original_flags=dict(flags),raw_text_duplicates=len(bydoc)-len({digest(d['content']) for d in docs.values()}),
            new_gpu_seconds=0,gpu_peak_allocated_bytes=0,new_model_calls=0,new_document_encodings=0,
            process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            native_section_quality='No section headings in Health; Med article titles only. No semantic section grouping claimed.',
            unsupported_table_recovery='No XML table grid in frozen release; preserve canonical chunks.',
            medical_evidence_recall=None,elapsed_seconds=time.monotonic()-start,finished_at=stamp()))
        review(parent,ds,smokeids,bydoc,docs)
        verify_completed(parent,cs,dense)
    except BaseException as exc:
        atomic(parent/'status.json',dict(state='failed',error_type=type(exc).__name__,error=str(exc),completed_shards=len(list((parent/'shards').glob('*.json'))),
            total_documents=len(bydoc),resume_requires_fix_review=True,updated_at=stamp()))
        raise

def verify_completed(parent,cs,dense):
    t=T.TreeIndex.load(parent/'structure');ref=read(parent/'index_reference.json')
    if tuple(t.candidates)!=dense.candidate_ids or t.candidates!={c.candidate_id:c for c in cs}:raise IdentityError('Tree/embedding mapping mismatch')
    if fingerprint(parent/'chunk_mapping.jsonl')!=ref['chunk_mapping']:raise IdentityError('Source mapping changed')
    if fingerprint(ROOT/ref['dense_index']/'vectors.npy')!=ref['vector_file']:raise IdentityError('Reused vectors changed')
    for p,before in read(parent/'build_manifest.json')['files'].items():
        if fingerprint(ROOT/p)!=before:raise IdentityError('Immutable source changed:'+p)
    return True

def review(parent,ds,smokeids,bydoc,docs):
    parts=['<!doctype html><meta charset="utf-8"><title>G4 structure review</title><style>body{font:16px sans-serif;max-width:1100px;margin:24px auto}pre{white-space:pre-wrap;background:#f5f5f5;padding:15px}</style>',
        '<h1>'+html.escape(ds)+' 原目录建树检查</h1><p>原文/位置校验通过不代表医学正确。无生成主题、无人工Gold。</p>']
    for k in smokeids:
        parts.append('<h2>'+html.escape(k)+'</h2><p>'+str(len(bydoc[k]))+' 个原Chunk；原标题：'+html.escape(docs[k]['title'] or '无；仅文档根节点')+'</p>')
        for c in (bydoc[k][:1]+bydoc[k][-1:] if len(bydoc[k])>1 else bydoc[k]):
            parts.append('<details><summary>'+html.escape(c.candidate_id)+'</summary><pre>'+html.escape(c.text)+'</pre><pre>'+html.escape(json.dumps(c.structure_refs,ensure_ascii=False,indent=2))+'</pre></details>')
    path=parent/'smoke_review.html'
    if not path.exists():path.write_text(''.join(parts))

def report(out):
    rows=[]
    for ds in DS:
        p=out/ds/'status.json';s=read(p) if p.exists() else {'state':'not_started'}
        rows.append((ds,s))
    lines=['# G4 Health / Med 原目录树与索引检查','',
        '沿用已验证的 G4 Route A：原目录／原 Chunk 树，原 BGE 向量，后续可接同一独立重排器。不新增27B语义任务，不运行QA。',
        '', '| 数据集 | 状态 | 文档 | Chunk / 向量 | 树节点 | 原文片段校验 | CPU秒 |', '|---|---|---:|---:|---:|---:|---:|']
    for ds,s in rows:
        lines.append(f"| {ds} | {s['state']} | {s.get('completed_documents',0)}/{DS[ds]['documents']} | {s.get('completed_chunks',0)}/{DS[ds]['chunks']} | {s.get('tree',{}).get('nodes','NA')} | {s.get('original_source_spans_verified','NA')} | {s.get('elapsed_seconds',0):.2f} |")
    lines += ['', '两库已有与原文完全一致的BGE-M3向量，因此新增编码、模型生成、GPU占用均为0；索引通过路径和Hash绑定复用，未复制或重写原向量。',
        '', '## 质量与限制', '',
        '- Health没有章节路径，因此是 Document → Chunk 的浅树；Med只有文章标题，主要是 Document → Title → Chunk。不能宣称已恢复医学章节或完成语义聚类。',
        '- 无空生成标签问题：本方案不请求模型生成标签，root/leaf的null标题是原Schema合法表示；真实section必须非空且来自已保存原文标题。',
        '- 原始网页噪声、超长句切片标记保留；无XML表格网格时保留原Chunk，不假造表格推荐行或XML节点。',
        '- 原文位置、Chunk ID、向量行号、树叶子逐一绑定。不同来源即使正文重复也不合并。',
        '- 结构可加载不等于检索质量已改善；这次不产生QA准确率或医学Recall。',
        '', '## 复用与恢复', '',
        'TempoMed原557篇/35906块树及BGE索引继续保留并核验；本次不重建。两套新树逐50文档分片，完成文件在再次运行时验证Hash后复用。',
        '', '```bash', 'artifacts/envs/inference/bin/python -B -u experiments/02_research/07_treerag_reproduction/tree04_cross_benchmark_v1/build.py --output '+local(out)+' --resume', '```',
        '', '成功完成不需重复运行；质量失败先看每库status.json原因，不能自动跳过文档。GPU1目前无需启动模型，保持可用。',
        '', '每库文件：build_manifest.json（源码/数据Hash）、smoke.json/HTML、shards/、structure/nodes.jsonl及manifest、chunk_mapping.jsonl、index_reference.json、status.json。']
    atomic(out/'build_summary.json',{ds:s for ds,s in rows})
    (out/'build_report.md').write_text('\n'.join(lines)+'\n')

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--output',type=Path,default=DEFAULT);a.add_argument('--resume',action='store_true');a.add_argument('--dataset',choices=list(DS));ns=a.parse_args()
    out=ns.output.resolve()
    if not out.is_relative_to(ROOT/'artifacts/runs/02_research/07_treerag_reproduction'):a.error('Independent Tree results required')
    out.mkdir(parents=True,exist_ok=True)
    try:
        for ds in ([ns.dataset] if ns.dataset else list(DS)):build(ds,out,ns.resume)
    finally:report(out)

if __name__=='__main__':main()
