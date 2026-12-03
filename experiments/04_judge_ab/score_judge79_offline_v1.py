#!/usr/bin/env python3
"""CPU-only Gold scoring; never modifies inference results."""
import json, re, string, hashlib
from pathlib import Path
from collections import Counter, defaultdict
from difflib import SequenceMatcher

R = Path('/data/wyt/medical_conflict_rag')
B = R/'experiments/04_judge_ab/pilot_candidates_20261201_01'
FR = B/'frozen_judge79_rankpages_v1'
RP = B/'judge79_four_arm_stop_replay_v1'
OUT = B/'score79_offline_v1'
D = R/'artifacts/data/derived'

ARMS = ('V1','Stage1','V2-A','V2-B')
BENCH = ('HealthContradict','TempoMed','HotpotQA','2WikiMultiHopQA')

GOLD = {
 'HealthContradict': D/'healthcontradict/preparation_v1/evaluation/labels.jsonl',
 'TempoMed': B/'tempomed_options_shuffled_v1/answers.jsonl',
 'HotpotQA': D/'hotpotqa/s2g_v1_20261123/offline/validation_labels.jsonl',
 '2WikiMultiHopQA': D/'2wikimultihopqa/s2g_v1_20261123/offline/validation_labels.jsonl',
}

def rows(p):
 with p.open(encoding='utf-8') as f:
  for x in f:
   if x.strip(): yield json.loads(x)

def sha(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()

def ck(ok,msg):
 if not ok: raise RuntimeError(msg)

def norm(s):
 s=''.join(c for c in str(s or '').lower() if c not in string.punctuation)
 return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())

def qa(pred,gold):
 p,g=norm(pred),norm(gold)
 if (p in ('yes','no','noanswer') or g in ('yes','no','noanswer')) and p!=g:
  return 0,0.
 em=int(p==g)
 pc,gc=Counter(p.split()),Counter(g.split())
 common=sum((pc&gc).values())
 return em,(2*common/(sum(pc.values())+sum(gc.values())) if pc and gc else float(em))

def yn(s):
 s=re.sub(r'^\s*[\*\"“‘]+','',s.strip())
 m=re.match(r'(?i)^\s*(?:(?:the\s+)?(?:correct\s+)?answer\s*(?:is|[:：])\s*)?(yes|no)\b',s)
 return m.group(1).lower() if m else None

def opt(s):
 s=re.sub(r'^\s*[\*\"“‘]+','',s.strip())
 m=re.match(
  r'(?i)^\s*(?:(?:the\s+)?(?:correct\s+)?answer\s*(?:is|[:：])\s*|(?:option|choice)\s*)?[\(\[]?([A-E])(?:[\]\).:]|\s*[-–—]\s*|\s*$)',
  s
 )
 if not m:
  m=re.search(
   r'(?i)\b(?:the\s+correct\s+answer\s+is|answer\s+is|answer\s*[:：]|option|choice)\s*([A-E])\b',
   s
  )
 return m.group(1).upper() if m else None

def main():
 ck(not OUT.exists(),f'Output already exists: {OUT}')

 fm=json.loads((FR/'manifest.json').read_text())
 rm=json.loads((RP/'final_manifest.json').read_text())

 ck(sha(FR/'judge_inputs.jsonl')==fm['judge_inputs_sha256'],'Frozen SHA mismatch')
 ck(sha(RP/'results.jsonl')==rm['results_sha256'],'Replay SHA mismatch')

 questions=list(rows(FR/'judge_inputs.jsonl'))
 replay=list(rows(RP/'results.jsonl'))
 ck(len(questions)==79 and len(replay)==316,'Expected 79 questions / 316 responses')

 Q={q['question_id']:q for q in questions}
 ck(len(Q)==79,'Duplicate frozen QID')

 groups=defaultdict(set)
 for q in questions:
  groups[q['benchmark']].add(q['question_id'])
 ck([len(groups[b]) for b in BENCH]==[20,19,20,20],'Benchmark counts mismatch')

 G={}
 for b in BENCH:
  got={}
  for v in rows(GOLD[b]):
   qid=v.get('question_id')
   if qid in groups[b]:
    ck(qid not in got,f'Duplicate gold {qid}')
    got[qid]=v

  ck(set(got)==groups[b],f'Missing gold for {b}: {groups[b]-set(got)}')

  for qid,v in got.items():
   if b in ('HotpotQA','2WikiMultiHopQA'):
    ck(v['label_available'] is True and v['use']=='offline_scoring_only',
       f'Gold flags {qid}')
    ck(isinstance(v['answers'],list) and v['answers'],f'Empty QA gold {qid}')
   elif b=='HealthContradict':
    ck(v['answer_as_released'].strip().lower() in ('yes','no'),
       f'Unsupported HealthContradict label {qid}: {v["answer_as_released"]}')
   else:
    ck(v['correct_option'] in 'ABCDE',f'Bad MCQ label {qid}')
    choices=dict(re.findall(
     r'(?m)^\s*([A-E])\.\s*(.+?)\s*$',
     Q[qid]['question']
    ))
    ck(len(choices)==5 and v['correct_option'] in choices,
       f'Shuffled option identity mismatch: {qid}')
   G[qid]=v

 print('[PASS] 79/79 Gold aligned; Hotpot/2Wiki validation; TempoMed shuffled',flush=True)

 S=[]
 flagged=[]
 seen=set()

 for r in replay:
  qid,arm=r['question_id'],r['model']
  ck(qid in Q and arm in ARMS and (qid,arm) not in seen,
     f'Duplicate/unknown {qid}/{arm}')
  seen.add((qid,arm))
  b=Q[qid]['benchmark']
  ck(b==r['benchmark'],'Benchmark mismatch')

  valid=r['status']=='complete' and (r.get('reasoner') or {}).get('valid') is True
  pred=str((r.get('reasoner') or {}).get('answer') or '') if valid else ''
  v=G[qid]

  o={
   'model':arm,'benchmark':b,'qid':qid,
   'source_run':Q[qid]['source_run'],
   'valid':valid,'status':r['status'],'stop':r.get('stop_turn'),
   'prediction':pred,'em':0,'f1':None,'needs_review':False
  }

  if b=='HealthContradict':
   parsed=yn(pred) if valid else None
   gold=v['answer_as_released'].strip().lower()
   o.update(
    gold=gold,parsed=parsed,em=int(parsed==gold),
    needs_review=valid and parsed is None,
    clinical_support_verified=v.get('clinical_support_verified')
   )

  elif b=='TempoMed':
   parsed=opt(pred) if valid else None
   gold=v['correct_option']
   o.update(
    gold=gold,parsed=parsed,em=int(parsed==gold),
    needs_review=valid and parsed is None
   )
   choices=dict(re.findall(
    r'(?m)^\s*([A-E])\.\s*(.+?)\s*$',
    Q[qid]['question']
   ))
   sim=SequenceMatcher(
    None,norm(choices[gold]),norm(v['correct_answer_text'])
   ).ratio()
   o['gold_text_similarity']=round(sim,3)
   if sim<0.90:
    o['needs_review']=True

  else:
   refs=v['answers']
   scores=[qa(pred,g) for g in refs] if valid else [(0,0.)]
   o.update(
    gold=refs,
    em=max(x[0] for x in scores),
    f1=round(max(x[1] for x in scores),6)
   )

  S.append(o)
  if o['needs_review']:
   flagged.append(o)

 ck(len(seen)==316 and all((q,a) in seen for q in Q for a in ARMS),
    'Missing arm-question results')

 P=defaultdict(dict)
 for r in S:
  P[r['qid']][r['model']]=r

 common={
  q for q,v in P.items()
  if all(v[a]['valid'] for a in ARMS)
 }
 ck(len(common)==75,f'Unexpected paired count: {len(common)}')

 report={
  'by_arm':{},'paired_n':75,'all_n':79,
  'gold_paths':{k:str(v) for k,v in GOLD.items()},
  'replay_sha256':sha(RP/'results.jsonl'),
  'frozen_sha256':sha(FR/'judge_inputs.jsonl')
 }

 print('\n====== ALL 79 (invalid/unparsed = incorrect) ======')

 for a in ARMS:
  report['by_arm'][a]={}
  print('\n'+a)

  for b in BENCH:
   part=[x for x in S if x['model']==a and x['benchmark']==b]
   paired=[x for x in part if x['qid'] in common]

   em=sum(x['em'] for x in part)/len(part)
   pe=sum(x['em'] for x in paired)/len(paired)

   entry={
    'n':len(part),
    'valid':sum(x['valid'] for x in part),
    'em_or_accuracy':round(em,4),
    'paired_n':len(paired),
    'paired_em_or_accuracy':round(pe,4),
    'stop1':sum(x['stop']==1 for x in part),
    'review_flags':sum(x['needs_review'] for x in part)
   }

   if b in ('HotpotQA','2WikiMultiHopQA'):
    entry['f1']=round(sum(x['f1'] for x in part)/len(part),4)
    entry['paired_f1']=round(sum(x['f1'] for x in paired)/len(paired),4)

   report['by_arm'][a][b]=entry
   f1txt=f' F1={100*entry["f1"]:.1f}%' if 'f1' in entry else ''

   print(
    f'  {b:20s} n={len(part):2d} valid={entry["valid"]:2d} '
    f'Acc/EM={100*em:5.1f}%{f1txt} | paired({len(paired)})={100*pe:5.1f}% '
    f'| stop1={entry["stop1"]} review={entry["review_flags"]}'
   )

 print('\n====== 75-QUESTION PAIRED CHANGES vs V1 ======')

 for a in ARMS[1:]:
  win=lose=tie=diff=0
  for qid in common:
   x,y=P[qid]['V1'],P[qid][a]
   win+=x['em']==0 and y['em']==1
   lose+=x['em']==1 and y['em']==0
   tie+=x['em']==y['em']
   diff+=x['stop']!=y['stop']

  print(
   f'{a}: wrong->right={win}, right->wrong={lose}, '
   f'unchanged={tie}, stop_changed={diff}'
  )

 report['manual_review_flags']=len(flagged)

 OUT.mkdir()
 with (OUT/'scored_rows.jsonl').open('w',encoding='utf-8') as f:
  for v in S:
   f.write(json.dumps(v,ensure_ascii=False)+'\n')

 with (OUT/'manual_review.jsonl').open('w',encoding='utf-8') as f:
  for v in flagged:
   f.write(json.dumps(v,ensure_ascii=False)+'\n')

 (OUT/'summary.json').write_text(
  json.dumps(report,ensure_ascii=False,indent=2)+'\n',
  encoding='utf-8'
 )

 print(f'\n[DONE] {OUT} | manual review flags: {len(flagged)}')
 print('[SCOPE] Fixed BGE rank-page Replay; NOT official adaptive S2G leaderboard score')

if __name__=='__main__':
 main()
