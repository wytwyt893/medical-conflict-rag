#!/usr/bin/env python3
"""Validate source quotes and apply explicit Codex reading notes; never promote to Gold."""
import collections,hashlib,json,sys,time,html
from pathlib import Path
import prepare as p
O=p.OUT
CACHE={}
def source(loc):
 path=Path(loc['source_file']);key=str(path)
 if key not in CACHE:
  CACHE[key]=p.jsonl(path) if loc['format']=='jsonl' else p.csv_rows(path) if loc['format']=='csv' else json.loads(path.read_text())
 x=CACHE[key]
 if 'row_index' in loc:x=x[loc['row_index']]
 for k in loc['field_path']:x=x[k]
 return x

def finalize():
 assert not (O/'candidates_all.jsonl').exists(),'immutable final output exists'
 records=p.jsonl(O/'automatic_candidates.jsonl');notes=json.loads((Path(__file__).parent/'semantic_notes.json').read_text())
 inventory=json.loads((O/'preparation_inventory.json').read_text());problems=[];validated=0;mapping_removed=[];chunks={}
 excluded=[{'benchmark':c['benchmark'],'question_id':c['question_id'],'reason':notes[c['benchmark']+':'+c['question_id']]['reason']} for c in records if notes.get(c['benchmark']+':'+c['question_id'],{}).get('exclude')]
 records=[c for c in records if not notes.get(c['benchmark']+':'+c['question_id'],{}).get('exclude')]
 p.write(O/'excluded_after_semantic_review.jsonl',excluded)
 for b in ['medevidence','healthcontradict','tempomed']:
  for cs in p.corpus_map(b).values():
   for c in cs:chunks[c['candidate_id']]=c
 for c in records:
  key=c['benchmark']+':'+c['question_id'];note=notes.get(key)
  c['semantic_review']['automatic_filter_only']=note is None
  for side in ['a','b']:
   e=c['evidence_'+side];loc=e['source_locations'][0];raw=source(loc);quote=e['original_quotes'][0]
   assert raw[loc['character_start']:loc['character_end']]==quote,(key,side,'quote mismatch')
   assert hashlib.sha256(quote.encode()).hexdigest()==loc['quote_sha256']
   validated+=1;newmaps=[]
   for m in loc['chunk_overlaps']:
    kept=[];ch=chunks[m['chunk_id']]
    for s in m['overlaps']:
     a,b=s['original_start'],s['original_end'];got=ch['text'][s['chunk_start']:s['chunk_end']]
     if raw[a:b]==got:kept.append(s)
     else:mapping_removed.append({'candidate':key,'side':side,'chunk_id':m['chunk_id'],'reason':'abstract/fulltext or field offset not identical; optional chunk mapping rejected','overlap':s})
    if kept:newmaps.append({'chunk_id':m['chunk_id'],'overlaps':kept})
   loc['chunk_overlaps']=newmaps;loc['verified_exact_quote']=True
   e['lexical_condition_mentions_not_confirmed']=e.pop('explicit_medical_conditions')
   e['explicit_medical_conditions']=[]
   for match in e['lexical_condition_mentions_not_confirmed']:
    assert raw[match['source_start']:match['source_end']]==match['supporting_quote'],(key,'condition anchor')
   e['independent_study_identity']='not_verified'
  if note:
   c['semantic_review']={'status':'codex_reviewed_candidate_not_human_gold','reviewer':'Codex direct reading of supplied original excerpts','human_verified':False,'automatic_filter_only':False,'review_scope':note.get('scope','both stored continuous excerpts'),'uncertainties':note.get('uncertainties',[])}
   for field in ['medical_topic','disagreement_summary','disagreement_types','condition_difference_summary','relevance_to_original_question','both_sources_needed_for_original_question','screening_priority','screening_status','screening_reason']:c[field]=note[field]
   for side in ['a','b']:
    e=c['evidence_'+side];ns=note['evidence_'+side];e['conclusion_summary']=ns['conclusion_summary'];e['conditions_semantic_status']='Codex原文初审，研究者未确认'
    for condition in ns['conditions']:
     raw=source(e['source_locations'][0]);anchor=condition['quote'];start=raw.find(anchor)
     assert start>=0 and anchor in e['original_quotes'][0],(key,side,'manual note not in supplied quote',anchor)
     e['explicit_medical_conditions'].append({'type':condition['type'],'value':condition['value'],'supporting_quote':anchor,'source_start':start,'source_end':start+len(anchor),'status':'codex_reviewed_not_human_verified'})
   if c['screening_priority']=='high':assert c['screening_status']=='candidate'
  else:
   c['screening_priority']='medium' # Queue priority, not a semantic quality score.
   c['screening_status']='uncertain'
  assert c['evidence_a']['document_id']!=c['evidence_b']['document_id']
 # Reviewed strong examples appear early, while stable round-robin retains all datasets.
 priority={'high':0,'medium':1,'low':2}
 groups={b:sorted([r for r in records if r['benchmark']==b],key=lambda c:(priority[c['screening_priority']],c['semantic_review']['automatic_filter_only'],c['screening_order'])) for b in ['medevidence','tempomed','healthcontradict']}
 ordered=[]
 while any(groups.values()):
  for b in groups:
   if groups[b]:ordered.append(groups[b].pop(0))
 for i,c in enumerate(ordered,1):c['screening_order']=i;c['batch_id']=f'batch_{(i-1)//10+1:03d}'
 assert len({(c['benchmark'],c['question_id']) for c in ordered})==len(ordered)
 p.write(O/'candidates_all.jsonl',ordered);(O/'batches').mkdir()
 batchinfo=[]
 for i in range(0,len(ordered),10):
  batch=ordered[i:i+10];path=O/'batches'/f'batch_{i//10+1:03d}.json'
  p.save(path,{'purpose':'C0医学条件与结论差异候选初筛；非Gold','batch_id':path.stem,'review_instructions':['先读双方原文及上下文，再判断结论/条件差异；词面线索不是语义结论。','核对是否同一人群、干预、比较与Outcome；不因显著/不显著不同就认定效应互相矛盾。','决定candidate/uncertain/reject，并标记还需补查的原文；未完备证据不作Gold。','历史Benchmark已用于实验；本候选集是探索开发集，不是独立测试集。','Health来源时间是网页抓取时间；独立网页不保证独立研究。'],'candidates':batch})
  batchinfo.append({'path':str(path),'sha256':p.sha(path),'ids':[c['benchmark']+':'+c['question_id'] for c in batch]})
 counts={};types=collections.Counter();conds=collections.Counter();lexical=collections.Counter();docuse=collections.Counter();pairuse=collections.Counter()
 for b in ['medevidence','tempomed','healthcontradict']:
  cs=[c for c in ordered if c['benchmark']==b]
  counts[b]={'total':len(cs),'priorities':dict(collections.Counter(c['screening_priority'] for c in cs)),'status':dict(collections.Counter(c['screening_status'] for c in cs)),'codex_semantically_reviewed':sum(not c['semantic_review']['automatic_filter_only'] for c in cs),'both_original_quotes_verified':len(cs)}
 for c in ordered:
  types.update(c['disagreement_types']);lexical.update(c['lexical_type_hints_not_annotations']);pairuse[tuple(sorted([c['evidence_a']['document_id'],c['evidence_b']['document_id']]))]+=1
  conds.update(set(x['type'] for side in ['a','b'] for x in c['evidence_'+side]['explicit_medical_conditions']))
  docuse.update(c['evidence_'+s]['document_id'] for s in ['a','b'])
 previous={str(x['question_id']) for x in p.jsonl(p.BASE/'screening_v1/medevidence.jsonl')}
 oldtempo={str(x['official_idx']) for x in p.jsonl(p.BASE/'screening_v1/tempomed.jsonl')}
 summary={'total':len(ordered),'reviewed_excluded':excluded,'by_benchmark':counts,'codex_semantically_reviewed':sum(not c['semantic_review']['automatic_filter_only'] for c in ordered),'automatic_only_uncertain':sum(c['semantic_review']['automatic_filter_only'] for c in ordered),'reviewed_disagreement_types_multilabel':dict(types),'reviewed_medical_condition_types_question_counts_multilabel':dict(conds),'automatic_lexical_hints_not_semantic_distribution':dict(lexical),'both_original_quotes_verified':validated//2,'unique_question_count':len(ordered),'duplicate_question_count':0,'unique_documents':len(docuse),'documents_reused_across_questions':sum(n>1 for n in docuse.values()),'unique_document_pairs':len(pairuse),'reused_document_pairs':sum(n>1 for n in pairuse.values()),'source_location_failures':len(problems),'optional_chunk_overlap_mappings_rejected':len(mapping_removed),'new_vs_v1_medevidence':sum(c['benchmark']=='medevidence' and c['question_id'] not in previous for c in ordered),'new_vs_v1_tempomed':sum(c['benchmark']=='tempomed' and c['question_id'] not in oldtempo for c in ordered),'human_confirmed_gold':0,'gpu_calls':0,'api_calls':0,'training_calls':0,'interpretation':'high仅表示Codex初审优先复核；原始逐字定位通过不等于医学结论正确；剩余uncertain并非已证实具有差异。'}
 p.save(O/'screening_summary.json',summary);p.write(O/'rejected_optional_chunk_mappings.jsonl',mapping_removed)
 p.write(O/'duplicate_source_audit.jsonl',[{'document_id':k,'question_uses':v} for k,v in docuse.items() if v>1])
 for path,h in inventory['historical_hashes'].items():assert p.sha(path)==h,('historical modified',path)
 for path,rec in inventory['input_hashes'].items():assert p.sha(path)==rec['sha256'],('input modified',path)
 code={str(x):p.sha(x) for x in [Path(__file__),Path(__file__).with_name('prepare.py'),Path(__file__).with_name('semantic_notes.json')]}
 hashes={str(x.relative_to(O)):p.sha(x) for x in O.rglob('*') if x.is_file() and x.name!='screening_manifest.json'}
 p.save(O/'screening_manifest.json',{'created_at':time.strftime('%Y-%m-%d %H:%M:%S %z'),'seed':p.SEED,'selection_order':'deterministic lexical score descending; diverse document pairs; semantic reviewed priority then round-robin Med/Tempo/Health; 10 per batch','seed_usage':'no random sampling used; reserved seed recorded','selection_criteria':'B推荐程度/范围、C条件性、D多维条件优先；不要求正反结论；不是互斥标签','rank_formula':'min(side_score_A, side_score_B)+2*min(condition_type_counts)+shared_query_word_count+2 if negative-marker presence differs; side_score=2*query_word_overlap/sqrt(1+text_word_types/100)+1.2*min(condition_types,6)+min(conclusion_markers,5)-2*min(noise_markers,5); webpage risk flags -5 each','thresholds':'each source has conclusion lexical candidate and >=2 condition marker types; raw source pair distinct and no identical quote; Health word-Jaccard<=.85','semantic_reviews_source':'explicit Codex notes in semantic_notes.json; no model/API automatic grading','inputs':inventory['input_hashes'],'prior_readonly_files':inventory['historical_hashes'],'code_hashes':code,'output_hashes':hashes,'batches':batchinfo,'source_index':'source_index.jsonl','medical_gold':False,'further_review_required':True,'codex_reviewed_including_excluded':len(notes),'training_use':'not authorized; existing benchmark exploration, avoid evaluation leakage','B_stage_modified':False,'gpu_or_paid_api':False})
 report=['# C0医学条件与结论差异候选初筛 V2','', '本轮CPU定位原文并进行有限Codex初审；不是Gold开发集。high表示优先复核，不是医学正确标签。','', '|数据集|候选|high/medium/low|Codex已读审|仍uncertain|','|---|---:|---|---:|---:|']
 for b,x in counts.items():report.append(f'|{b}|{x["total"]}|{x["priorities"].get("high",0)}/{x["priorities"].get("medium",0)}/{x["priorities"].get("low",0)}|{x["codex_semantically_reviewed"]}|{x["status"].get("uncertain",0)}|')
 report.extend(['','## 口径','',f'MedEvidence扫描284题，其中155题至少两篇关联文献；不使用source_concordance作筛选门槛。入选中{summary["new_vs_v1_medevidence"]}题不在旧58题内。TempoMed扫描721原题，入选中{summary["new_vs_v1_tempomed"]}题不在旧80题内。Health检查920个发布方文献对，再按Topic去重。','',f'{summary["both_original_quotes_verified"]}题双方逐字原文位置通过；重复原题0。跨题复用文献{summary["documents_reused_across_questions"]}篇，复用文献对{summary["reused_document_pairs"]}组。{len(mapping_removed)}个可选Chunk重叠映射因摘要/全文坐标不一致而拒收；原始字段坐标仍可核验，不猜补Chunk ID。','', '完整连续原文保留在每批JSON；句子摘要页只用于定位。自动预筛的条件词面单独存放，不自动转成已确认医学条件。未读审样本不能声称结论有差异；正式差异分布只统计有Codex阅读笔记的部分。','', '```json',json.dumps(summary,ensure_ascii=False,indent=2),'```','', '## 人工精筛建议','', '优先审核high和已读审medium；逐项确认人群、疗法、比较对象、终点和时间。对显著性不同、预防/治疗不同、共同原始研究被转载的情况先标uncertain。最后冻结80—100题前，应剔除无真实差异或仅背景段落的样本，不按初筛分数直接入选。','', f'首批：`{O}/batches/batch_001.json`','', '复现（准备脚本不会覆盖现有V2）：','```bash','artifacts/envs/inference/bin/python -B experiments/02_research/c0_screening_v2/prepare.py','artifacts/envs/inference/bin/python -B experiments/02_research/c0_screening_v2/finalize.py','```'])
 (p.ROOT/'reports/C0医学条件与结论差异初筛-2026-12-03.md').write_text('\n'.join(report)+'\n')
 print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':finalize()
