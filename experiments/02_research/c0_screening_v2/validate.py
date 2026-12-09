#!/usr/bin/env python3
"""Independent CPU acceptance; only reads completed candidates/batches/sources."""
import collections,json,sys,tempfile
from pathlib import Path
import prepare as p
from finalize import source
O=p.OUT
manifest=json.loads((O/'screening_manifest.json').read_text())
rows=p.jsonl(O/'candidates_all.jsonl');summary=json.loads((O/'screening_summary.json').read_text())
checks={}
assert 150<=len(rows)<=200;checks['candidate_count']=len(rows)
assert len({(r['benchmark'],r['question_id']) for r in rows})==len(rows);checks['unique_original_questions']=len(rows)
assert all(not r['gold'] and not r['semantic_review']['human_verified'] for r in rows);checks['no_gold_promotion']=True
batched=[]
for entry in manifest['batches']:
 path=Path(entry['path']);assert p.sha(path)==entry['sha256'];b=json.loads(path.read_text());assert 1<=len(b['candidates'])<=10;batched.extend(b['candidates'])
assert batched==rows;checks['batch_exact_order_and_contents']=len(manifest['batches'])
quote_count=0;condition_count=0;mapping_count=0;corpus={}
for b in ['medevidence','tempomed','healthcontradict']:
 for cs in p.corpus_map(b).values():
  for c in cs:corpus[c['candidate_id']]=c
for r in rows:
 for s in ['a','b']:
  e=r['evidence_'+s];loc=e['source_locations'][0];raw=source(loc);start,end=loc['character_start'],loc['character_end'];assert raw[start:end]==e['original_quotes'][0];quote_count+=1
  for c in e['explicit_medical_conditions']:
   assert start<=c['source_start']<c['source_end']<=end,(r['question_id'],s,'condition outside excerpt')
   assert raw[c['source_start']:c['source_end']]==c['supporting_quote'];condition_count+=1
  for cm in loc['chunk_overlaps']:
   chunk=corpus[cm['chunk_id']];assert chunk['source']['document_id']==e['document_id']
   for m in cm['overlaps']:
    assert raw[m['original_start']:m['original_end']]==chunk['text'][m['chunk_start']:m['chunk_end']];mapping_count+=1
 if r['semantic_review']['automatic_filter_only']:
  assert r['screening_status']=='uncertain' and r['disagreement_types']==[]
  assert not r['evidence_a']['explicit_medical_conditions'] and not r['evidence_b']['explicit_medical_conditions']
 if r['screening_priority']=='high':assert not r['semantic_review']['automatic_filter_only']
checks.update(exact_source_quotes=quote_count,reviewed_condition_anchors=condition_count,verified_optional_chunk_overlaps=mapping_count)
for path,entry in manifest['inputs'].items():assert p.sha(path)==entry['sha256']
for path,h in manifest['prior_readonly_files'].items():assert p.sha(path)==h
for rel,h in manifest['output_hashes'].items():assert p.sha(O/rel)==h
for path,h in manifest['code_hashes'].items():assert p.sha(path)==h
checks['source_and_history_hashes_unchanged']=True
# Regression: Unicode line-separator inside a JSON string must not create fake rows.
with tempfile.TemporaryDirectory() as t:
 path=Path(t)/'unicode.jsonl';path.write_text(json.dumps({'text':'a\u2028b\u0085c'},ensure_ascii=False)+'\n'+json.dumps({'text':'second'})+'\n');assert len(p.jsonl(path))==2
checks['unicode_jsonl_reader']=True
assert summary['both_original_quotes_verified']==len(rows)
checks.update(gpu_calls=0,api_calls=0,status='passed')
p.save(O/'cpu_acceptance.json',checks)
print(json.dumps(checks,ensure_ascii=False,indent=2))
