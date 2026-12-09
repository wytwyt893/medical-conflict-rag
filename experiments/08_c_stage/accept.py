"""CPU acceptance and immutable launch manifest."""
from prepare import *
from protocol import check_semantic, check_judge, semantic_messages, judge_messages
from run import tasks, idle
from summarize import score
def main():
    if (RUN/'manifest.json').exists():raise RuntimeError('Already frozen')
    c=load(RUN/'config.json'); inputs=readl(RUN/'runtime_inputs.jsonl')
    links=load(RUN/'state_evidence_links.json')
    data=load(RUN/'data_acceptance.json')
    assert data['passed'] and len(inputs)==206 and sum(map(len,links.values()))==269
    assert sha(ROOT/'state_review.csv')==data['csv_sha256']
    evs={e['task_id']:e for e in readl(RUN/'evidence_tasks.jsonl')}
    assert len(evs)==205
    for r in inputs:
        q=r['input']['ORIGINAL QUESTION']
        for k,e in zip(links[r['state_id']],r['input']['CONTEXT'],strict=True):
            assert evs[k]==dict(question=q,evidence=e,task_id=k) and digest(dict(question=q,evidence=e))==k
        assert judge_messages(r,'C1')[1]==judge_messages(r,'C2')[1]
        payload=json.loads(judge_messages(r,'C1')[1]['content'])
        assert [e['text'] for e in payload['CONTEXT']]==[e['text'] for e in r['input']['CONTEXT']]
        assert set(payload)=={'ORIGINAL QUESTION','CONTEXT'}
    assert len(list(tasks(RUN,'judge',['C1','C2'],'smoke')))==6
    for key in c['models']:
        assert load(RUN/'preflight'/f'{key}.json')['passed']
        assert len(list(tasks(RUN,'semantic',[v+'_'+key for v in ['C3a','C3b','C3c']],'smoke')))==18
    e=dict(evidence_id='E1',document_id='simulated',text='The measured interval was five days.')
    for v,f in [('C3a','outcome'),('C3b','follow_up'),('C3c','measurement_unit')]:
        claim=dict(claim_id='C1',evidence_id='E1',fields={f:dict(value='days',quote='five days')})
        def test():return check_semantic(dict(text=json.dumps(dict(claims=[claim])),finish_reason='stop'),e,v)['valid']
        assert test();claim['evidence_id']='E2';assert not test();claim['evidence_id']='E1'
        claim['fields'][f]['quote']='unknown quote';assert not test()
    yes=check_judge(dict(text='{"sufficient":true,"gap_items":[]}',finish_reason='stop'))
    assert yes['valid'] and not check_judge(dict(text='{}',finish_reason='length'))['valid']
    refs={'a':dict(dev_id='1',reference=dict(sufficient=False))}
    assert score(['a'],{'a':dict(validation=yes)},refs)['false_sufficient']==1
    assert not idle(dict(index=0,name='A100',total_mib=81920,used_mib=0,utilization=0,processes=['other']),c['gpu'])
    files=list(HERE.glob('*.py'))+list((RUN/'prompt_snapshots').glob('*'))+list((RUN/'preflight').glob('*.json'))+list((RUN/'supplied').glob('*'))
    files += [RUN/n for n in ['data_acceptance.json','config.json','runtime_inputs.jsonl','state_evidence_links.json','evidence_tasks.jsonl']]
    files += [ROOT/'src/medical_conflict_rag'/n for n in ['contracts.py','model_ports.py','adapters.py','generation.py']]
    save(RUN/'cpu_acceptance.json',dict(passed=True,states_checked=len(inputs),evidence_links=269,smoke_tasks_checked=60,
         checks=['visible input only','no source mixup','paired messages','three tokenizer preflights','three schema/source negative controls','EOS','metric denominators','busy GPU veto']))
    save(RUN/'manifest.json',dict(immutable_hashes={str(p):sha(p) for p in files+[RUN/'cpu_acceptance.json']},
          git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
if __name__=='__main__':main()
