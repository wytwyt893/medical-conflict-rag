"""Read-only acceptance of the finished TempoMed G5; new receipt only, no model load."""
from collections import Counter,defaultdict
from importlib import import_module
from pathlib import Path
import hashlib,json,math,sys

ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
RUN=ROOT/'artifacts/runs/03_benchmark/tempomed/full_document_wise_g5_20261127_01'
ANALYSIS=ROOT/'artifacts/runs/02_research/g5_extractor_b_three_benchmarks_20261127_01'
OUT=ANALYSIS/'tempomed_acceptance_20261128_01'
S=import_module('experiments.03_benchmark.tempomed.benchmark')
Q=import_module('experiments.03_benchmark.common.classification_qa')


def rows(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():yield json.loads(line)
def read(path):return json.loads(path.read_text())
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return dict(path=str(path),bytes=path.stat().st_size,sha256=h.hexdigest())
def digest(x):return hashlib.sha256(x.encode()).hexdigest()


def main():
    if OUT.exists():raise FileExistsError('Acceptance directory already exists; no overwrite')
    plan=read(RUN/'manifest.json');ps=list(rows(RUN/'predictions.jsonl'));ids=plan['question_ids']
    assert len(ps)==len(ids)==len({p['question_id'] for p in ps})==721
    assert {p['question_id'] for p in ps}==set(ids)
    pred={p['question_id']:p for p in ps};owners=read(RUN/'final_owners.json')
    assert set(owners)==set(ids)
    source_files=[RUN/n for n in ['manifest.json','predictions.jsonl','traces.jsonl','evaluation.json','final_owners.json','status.json','gpu_approval.json']]
    committed={}
    for path in sorted((RUN/'batches').glob('*/predictions.jsonl')):
        source_files.append(path)
        for p in rows(path):
            q=p['question_id'];assert q not in committed and q in pred
            assert pred[q]==p and owners[q]==str(path.parent.relative_to(ROOT));committed[q]=p
    assert committed==pred
    data=ROOT/plan['config']['prepared_data'];label_path=data/'evaluation/labels.jsonl'
    labels=[r for r in rows(label_path) if r['question_id'] in pred]
    score=S.score_rows(labels,ps);assert score==read(RUN/'evaluation.json')
    assert score['denominator']==721 and score['counts']==dict(correct=542,incorrect=141,invalid=30,unknown=8)
    ct=Counter();doccalls=Counter();errors=[];turns=defaultdict(list);traced_calls=Counter()
    candidates={};quotes=0;seen=set();doc_status=Counter()
    for t in rows(RUN/'traces.jsonl'):
        q=t['question_id'];key=(q,t['turn']);assert q in pred and key not in seen;seen.add(key)
        turns[q].append(t['turn']);ct['trace_turns']+=1
        ct['joint_fallback_turns']+=t.get('extractor_raw') is not None
        if t.get('extractor_mode')!='document_wise':
            assert t['stop_reason']=='invalid_setr_output' or t.get('extractor_skipped')
            assert not t.get('extractor_document_wise_calls')
            ct['extractor_not_reached_or_skipped_turns']+=1
        hits={h['candidate']['candidate_id']:h['candidate'] for h in t['retrieval_hits']}
        for cid,c in hits.items():
            identity=(digest(c['text']),c['source']['document_id'])
            assert cid not in candidates or candidates[cid]==identity;candidates[cid]=identity
        assert set(t['setr_selected_ids'] or [])<=set(hits)
        sentences={s['local_id']:s for s in t.get('sentence_map',[])}
        for s in sentences.values():
            assert hits[s['candidate_id']]['text'][s['start']:s['end']]==s['text'];ct['sentence_spans_checked']+=1
        if t['extracted_evidence'] is None:ct['extracted_view_unavailable_turns']+=1
        for e in t['extracted_evidence'] or []:
            c=hits[e['candidate_id']];assert c['text'][e['start']:e['end']]==e['text']
            assert c['source']['document_id']==e['source']['document_id'];quotes+=1
        calls=t.get('extractor_document_wise_calls',[])
        for c in calls:
            doccalls['T'+str(t['turn'])]+=1;traced_calls[key]+=1;doc_status[c['status']]+=1
            assert all(hits[cid]['source']['document_id']==c['document_id'] for cid in c['candidate_ids'])
            assert set(c['candidate_ids'])<=set(t['setr_selected_ids'])
            assert all(sentences[s]['candidate_id'] in c['candidate_ids'] for s in c['allowed_global_ids'])
            if c['status']=='validated':
                assert len(c['selected_global_ids'])==len(set(c['selected_global_ids']))
                assert set(c['selected_global_ids'])<=set(c['allowed_global_ids'])
        if t['stop_reason'] and t['stop_reason'].startswith('invalid_'):
            errors.append(dict(question_id=q,turn=t['turn'],stage=t['stop_reason'],reason=t.get('format_error')))
    assert ct['joint_fallback_turns']==0 and len(errors)==30 and set(turns)==set(ids)
    for q,ts in turns.items():assert ts==list(range(1,len(ts)+1)) and len(ts)<=4
    corpus=data/'inputs/corpus.jsonl';matched=0
    for c in rows(corpus):
        cid=c['candidate_id']
        if cid in candidates:
            assert candidates[cid]==(digest(c['text']),c['source']['document_id']);matched+=1
    assert matched==len(candidates)
    roles=Counter();modeldoc=Counter();tokens=Counter();tokcoverage=Counter();peak=Counter();wasted=Counter()
    for path in sorted((RUN/'batches').glob('*/model_calls.jsonl')):
        source_files.append(path)
        for c in rows(path):
            q=c['question_id'];assert q in pred
            if owners[q]!=str(path.parent.relative_to(ROOT)):
                wasted[c['role']]+=1;continue
            roles[c['role']]+=1
            if c['role']=='extractor':modeldoc[(q,c['turn'])]+=1
            assert c['config']==plan['budgets'][c['role']]
            assert c.get('do_sample',False) is False
            for k in ['input_tokens','output_tokens']:
                if isinstance(c.get(k),int):tokens[k]+=c[k];tokcoverage[k]+=1
            for k in ['peak_allocated_bytes','peak_reserved_bytes']:
                if isinstance(c.get(k),(int,float)):peak[k]=max(peak[k],c[k])
    assert modeldoc==traced_calls and roles['extractor']==sum(doccalls.values())
    previous=read(ANALYSIS/'metrics.json');m=previous['groups']['tempomed']['G5']
    assert dict(roles)==m['calls'] and dict(tokens)==m['token_recorded_sums']
    assert score['accuracy']==m['qa']['accuracy_all'] and ct['trace_turns']==sum(len(v) for v in turns.values())
    pair=previous['G1_to_G5']['tempomed'];n=pair['not_correct_to_correct']+pair['correct_to_not_correct'];k=min(pair['not_correct_to_correct'],pair['correct_to_not_correct'])
    p_exact=min(1,2*sum(math.comb(n,i) for i in range(k+1))/(2**n))
    approval=read(RUN/'gpu_approval.json');assert not approval['approved'] and approval['closed']
    receipt=dict(status='passed_cpu_acceptance',score={k:v for k,v in score.items() if k!='details'},
        unique_questions=721,missing=0,duplicates=0,final_prediction_owner_counts=dict(Counter(owners.values())),
        document_wise_calls=dict(doccalls),document_call_status=dict(doc_status),checks=dict(ct),
        extracted_quotes_verified=quotes,candidate_texts_verified_against_corpus=matched,
        model_calls=dict(roles),input_output_tokens=dict(tokens),token_field_coverage=dict(tokcoverage),
        peak_gib={k:v/2**30 for k,v in peak.items()},excluded_uncommitted_attempt_calls=dict(wasted),
        invalid_by_stage=dict(Counter(e['stage'] for e in errors)),invalid_by_reason=dict(Counter(e['reason'] for e in errors)),
        qa=m['qa'],rounds=m['rounds'],latency=m['latency'],evidence=m['evidence'],paired_G1=pair,
        mcnemar_exact_p=p_exact,approved_closed=True,medical_gold_recall=None,new_gpu_calls=0,new_api_calls=0)
    OUT.mkdir()
    for name,value in [('acceptance.json',receipt),('invalid_cases.json',errors),
        ('source_manifest.json',[sha(p) for p in source_files+[label_path,corpus,ANALYSIS/'metrics.json',Path(__file__)]])]:
        with (OUT/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2)
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
