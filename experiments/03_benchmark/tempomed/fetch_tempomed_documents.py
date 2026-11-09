#!/usr/bin/env python3
"""Check published TempoMed PMID sources using the public NCBI BioC service.

CPU/network only, two workers with globally spaced request starts. Raw responses
are preserved, including unavailable sources. No index or model is created.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from audit_evidence_benchmarks import ROOT, data, sequence_json
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.paths import resolve_data_path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--raw-output',type=Path,required=True)
    ap.add_argument('--reuse-run',type=Path,help='Verify and reuse successful sources from a completed earlier audit; retry failures once in this new run')
    ap.add_argument('--workers',type=int,choices=(1,2),default=1)
    ap.add_argument('--spacing',type=float,default=1.5,help='Minimum seconds between new request starts, at least 1')
    args=ap.parse_args()
    if args.spacing<1:
        raise ValueError('Use conservative public API request spacing')
    output=(ROOT/args.output).resolve();output.relative_to(ROOT/'artifacts/runs/03_benchmark/tempomed')
    raw=(ROOT/args.raw_output).resolve();raw.relative_to(ROOT/'artifacts/data/raw/tempomed/guideline_bioc')
    if (output/'status.json').exists() or raw.exists():
        raise FileExistsError('Do not overwrite an earlier source-access audit')
    output.mkdir(parents=True,exist_ok=True);raw.mkdir(parents=True)
    (output/'server.pid').write_text(str(os.getpid())+'\n')
    input_path=data('tempomed')/'questions_2026_relaxed_4_option_augmented_verified.jsonl'
    input_sha=hashlib.sha256(input_path.read_bytes()).hexdigest()
    qs=sequence_json(input_path)
    ids=sorted({str(r[k]) for r in qs for k in ('PMID_current','PMID_prior')})
    prior={}
    if args.reuse_run:
        prior_run=(ROOT/args.reuse_run).resolve()
        if not any(prior_run.is_relative_to(ROOT / rel) for rel in
                   ['artifacts/runs/02_research/01_conflict_benchmark', 'artifacts/runs/03_benchmark/tempomed']):
            raise ValueError('Reuse only a project TempoMed source-access run')
        prior_result=json.loads((prior_run/'result.json').read_text())
        if prior_result['input_sha256']!=input_sha:
            raise ValueError('Source question identity changed')
        for line in (prior_run/'sources.jsonl').open():
            r=json.loads(line)
            if r['state']=='bioc_document_retrieved':
                if hashlib.sha256(resolve_data_path(r['path'], ROOT).read_bytes()).hexdigest()!=r['sha256']:
                    raise ValueError('Previously retrieved source changed')
                prior[r['pmid']]=r
    lock=threading.Lock();next_start=[0.0]
    status={'state':'running','requested_pmids':len(ids),'completed':0,'gpu_used':False,'models_loaded':False}
    (output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    records=[]
    def fetch(pmid):
        if pmid in prior:
            return dict(prior[pmid],reused_from_run=str(args.reuse_run))
        url=f'https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{pmid}/unicode'
        record={'pmid':pmid,'url':url}
        probe=ROOT/'artifacts/data/raw/tempomed/source_probe/20261106_01'/f'{pmid}.json'
        if probe.exists():
            body=probe.read_bytes();record['reused_prior_public_probe']=True
        else:
            with lock:
                delay=max(0,next_start[0]-time.monotonic())
                if delay:time.sleep(delay)
                next_start[0]=time.monotonic()+args.spacing
            try:
                req=urllib.request.Request(url,headers={'User-Agent':'medical-conflict-rag-public-audit/1'})
                with urllib.request.urlopen(req,timeout=40) as response:
                    body=response.read(8*1024*1024+1)
                    record['http_status']=response.status
                if len(body)>8*1024*1024:
                    raise ValueError('Unexpected source response above 8 MiB; stop and review')
            except (urllib.error.URLError,TimeoutError) as e:
                record.update(state='http_or_network_unavailable',error=str(e))
                return record
        record['bytes']=len(body);record['sha256']=hashlib.sha256(body).hexdigest()
        try:
            payload=json.loads(body)
            documents=[d for collection in payload for d in collection.get('documents',[])] if isinstance(payload,list) else []
        except (json.JSONDecodeError,AttributeError):
            documents=[]
        target=raw/(pmid+('.json' if documents else '.txt'))
        with target.open('xb') as f:f.write(body)
        target.chmod(0o444);record['path']=str(target.relative_to(ROOT))
        if len(documents)!=1:
            record['state']='no_single_bioc_document';return record
        doc=documents[0];passages=doc.get('passages',[])
        pmid_fields={str(p.get('infons',{}).get('article-id_pmid')) for p in passages if p.get('infons',{}).get('article-id_pmid') is not None}
        if pmid_fields and pmid not in pmid_fields:
            raise ValueError('Source identity mismatch for PMID '+pmid)
        texts=[p.get('text','') for p in passages if p.get('infons',{}).get('section_type')!='REF']
        record.update(state='bioc_document_retrieved',document_id=doc.get('id'),
            license=doc.get('infons',{}).get('license'),passages=len(passages),
            nonreference_characters=sum(map(len,texts)),
            title=passages[0].get('text','') if passages else None,
            publication_year=passages[0].get('infons',{}).get('year') if passages else None,
            pmid_identity_in_payload=sorted(pmid_fields))
        return record
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for r in pool.map(fetch,ids):
                records.append(r);status['completed']=len(records)
                with (output/'sources.jsonl').open('a') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
                if len(records)%25==0:
                    (output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
                    print(json.dumps({'completed':len(records),'total':len(ids)},ensure_ascii=False),flush=True)
        ok={r['pmid'] for r in records if r['state']=='bioc_document_retrieved'}
        assert hashlib.sha256(input_path.read_bytes()).hexdigest()==input_sha
        result={'requested_pmids':len(ids),'retrieved_documents':len(ok),
            'question_pairs_with_both_documents':sum(str(q['PMID_current']) in ok and str(q['PMID_prior']) in ok for q in qs),
            'questions_missing_either_document':[q['idx'] for q in qs if str(q['PMID_current']) not in ok or str(q['PMID_prior']) not in ok],
            'unavailable_sources':[r for r in records if r['pmid'] not in ok],
            'reused_successful_sources':len(prior),'reused_source_run':str(args.reuse_run) if args.reuse_run else None,
            'license_counts':{},'input_sha256':input_sha,'source_input_unchanged':True,
            'gpu_used':False,'models_loaded':False,'formal_corpus_activated':False}
        for r in records:
            if r['pmid'] in ok:
                k=str(r['license']);result['license_counts'][k]=result['license_counts'].get(k,0)+1
        (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        status['state']='completed';(output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
        print(json.dumps(result,ensure_ascii=False),flush=True)
    except Exception as e:
        status.update(state='failed',error_type=type(e).__name__,error=str(e))
        (output/'status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n')
        raise


if __name__=='__main__':
    main()
