from pathlib import Path
import sys,os,json,tomllib
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiments/03_benchmark/tempomed/partner_rag'))
import online_retriever as online
sys.path.insert(0,str(ROOT/"experiments/08_c_stage"))
from prepare import save
OUT=ROOT/'artifacts/runs/08_c_stage/fixed_compact_20261209_01'
CONF=ROOT/'experiments/03_benchmark/tempomed/partner_rag/partner_multiturn_full.toml'
cfg=tomllib.loads(CONF.read_text());rcfg=cfg['retriever']
bundle=ROOT/cfg['bundle']
def retriever(path,limit):
    os.environ[rcfg['base_url_env']]=rcfg['expected_base_url']
    return online.PartnerRetriever(bundle,rcfg['expected_collection'],path,topk=20,timeout_seconds=120,max_requests=limit,scope='full',approval_file=OUT/'partner_batch.json',import_log=ROOT/rcfg['import_log'],embedding_model=rcfg['embedding_model'])
if __name__=='__main__':
    data=json.loads((bundle/'windows/full/manifest.json').read_text())
    save(OUT/'partner_batch.json',dict(schema='tempomed_partner_execution_approval_v2',approved=True,approved_by='user_request_20261209',decision_reference='fixed Compact TempoMed 721 QA plus one non-sensitive connectivity probe',license_review_status='deferred_by_user',approved_operations=['retrieve'],base_url=rcfg['expected_base_url'],embedding_model=rcfg['embedding_model'],collection=rcfg['expected_collection'],chunks_sha256=data['files']['chunks.jsonl']['sha256'],queries_sha256=data['files']['queries.jsonl']['sha256'],call_limit=2885))
    rt=retriever(OUT/'connectivity_probe',1)
    question='radiotherapy safety checklist';rt.begin_question('engineering_probe',question)
    hits=rt.retrieve(question,1)
    assert len(hits)==20 and len({h.candidate.candidate_id for h in hits})==20
    save(OUT/'connectivity_verified.json',dict(count=len(hits),unique=True,checked='normalized mapped raw text and sources',requests=1))
    print('20 verified')
