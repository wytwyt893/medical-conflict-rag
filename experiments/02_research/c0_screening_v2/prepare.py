#!/usr/bin/env python3
"""CPU-only C0 broad screening. Lexical ranks are triage, never semantic labels/Gold."""
import argparse,collections,hashlib,itertools,json,math,re,sys,time
from pathlib import Path
from urllib.parse import urlparse
ROOT=Path('/data/wyt/medical_conflict_rag')
sys.path.insert(0,str(ROOT/'experiments/03_benchmark/common'));sys.path.insert(0,str(ROOT/'src'))
from audit_public_benchmarks import jsonl,csv_rows
from audit_evidence_benchmarks import sequence_json
from medical_conflict_rag.paths import resolve_data_path
BASE=ROOT/'artifacts/ablation_audits/c0_conflict_dev100'
OUT=BASE/'screening_v2'
M=ROOT/'artifacts/data/raw/medevidence/8eb2af0d9c26f70c9cdf123bf071c2341c09f60c/run-med-evidence/datasets'
H=ROOT/'artifacts/data/raw/healthcontradict/97925bfb8680721be9d36e43397f988a6d499634'
T=ROOT/'artifacts/data/raw/tempomed/github/74b6f2246dd44df0612e3e1b24d56f6837d6428c/questions_2026_relaxed_4_option_augmented_verified.jsonl'
SEED=20261203
INPUTS={};SOURCE_INDEX={};OLD_HASHES={}
STOP=set('a an the of in to for and or is are was were be been with without by from at on as this that these those which what when how does do can may more most less than no not higher lower same comparing compared rate patients patient treatment study studies evidence guideline guidelines according issued following use effects effect associated'.split())
CONDITIONS={
'population_age_sex':r'\b(?:adults?|children|infants?|neonat\w*|pediatric\w*|paediatric\w*|women|men|pregnan\w*|elderly|postmenopausal|aged?\s+\d+|\d+\s*years?\s*(?:old|of age))\b',
'disease_stage_severity':r'\b(?:stage\s+[IVX0-9A-C-]+|early.stage|advanced|mild|moderate|severe|metastatic|localized|refractory|recurrent|high.risk|low.risk|critically ill)\b',
'comorbidity_organ_function':r'\b(?:renal|kidney|hepatic|liver|comorbid\w*|diabet\w*|immunocompromised|cardiovascular|creatinine|eGFR)\b',
'indication_restriction_prior_treatment':r'\b(?:contraindicat\w*|indicat\w*|first.line|second.line|previous\w*|prior|failed|failure|refractory|only|unless|except|without|despite|pre.?treat\w*|eligible|excluded|excluding)\b',
'intervention_comparator':r'\b(?:placebo|control group|versus|vs\.?|compared with|compared to|randomi[sz]ed|usual care|standard care|surgery|surgical|chemotherapy|radiotherapy|anticoagula\w*)\b',
'dose_frequency_route':r'\b(?:\d+(?:\.\d+)?\s*(?:mg|g/kg|mg/kg|microgram\w*|mcg|IU|Gy)|daily|weekly|twice|once|intravenous|oral|subcutaneous)\b',
'duration_followup':r'\b(?:\d+(?:[–-]\d+)?\s*(?:hours?|days?|weeks?|months?|years?)|follow.up|short.term|long.term)\b',
'outcome_effect_statistics':r'\b(?:mortality|survival|recurrence|risk ratio|hazard ratio|odds ratio|relative risk|confidence interval|significan\w*|p\s*[<=>]\s*0?\.\d+|primary outcome|secondary outcome|adverse event\w*)\b',
'recommendation_strength_scope':r'\b(?:strong\w* recommend\w*|weak\w* recommend\w*|conditional\w* recommend\w*|routine\w*|recommend\w*|suggest\w*|should|may be considered|insufficient evidence|uncertain\w*|low.quality|high.quality)\b',
'prevention_treatment_scope':r'\b(?:preven\w*|prophylax\w*|prophylactic|treat\w*|symptom\w*)\b',
}
REG={k:re.compile(v,re.I) for k,v in CONDITIONS.items()}
CONCLUSION=re.compile(r'\b(?:recommend\w*|suggest\w*|should|conclud\w*|showed|found|reduc\w*|increas\w*|improv\w*|benefit\w*|effectiv\w*|significant\w*|no difference|not support|no evidence|uncertain\w*|insufficient|did not|does not|not indicated|may be considered)\b',re.I)
NEG=re.compile(r'\b(?:no significant|not significant|did not|does not|no evidence|insufficient|uncertain|no difference|not recommend|against|not indicated|lack of)\b',re.I)
NOISE=re.compile(r'javascript|cookie|subscribe|sign up|all rights reserved|allow blocked|browser|privacy policy|shopping cart',re.I)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def track(p):
 p=resolve_data_path(p,ROOT);INPUTS[str(p)]={'sha256':sha(p),'bytes':p.stat().st_size};return p
def read(p):return jsonl(track(p))
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def write(p,xs):
 with p.open('x') as f:
  for x in xs:f.write(json.dumps(x,ensure_ascii=False)+'\n')
def words(s):return {w for w in re.findall(r'[a-z][a-z0-9-]{2,}',s.lower()) if w not in STOP}
def sentences(s):
 # Exact offset segmentation; never normalize original evidence.
 return [(m.start(),m.end(),m.group()) for m in re.finditer(r'[^\n]+(?:\n|$)',s) if m.group().strip()] if '\n' in s else [(m.start(),m.end(),m.group()) for m in re.finditer(r'.+?(?:[.!?](?=\s+[A-Z]|$)|$)',s,re.S) if m.group().strip()]
def scoretext(q,text):
 qw=words(q);tw=words(text);over=len(qw&tw)
 cond=sum(bool(r.search(text)) for r in REG.values())
 return over*2/math.sqrt(1+len(tw)/100)+min(cond,6)*1.2+min(len(CONCLUSION.findall(text)),5)-min(len(NOISE.findall(text)),5)*2

def quote_pack(doc_id,title,date,text,loc,q,chunk_map=None,full=False):
 SOURCE_INDEX[(doc_id,str(loc))]={'document_id':doc_id,'title':title,'date':date,**loc,'field_text_sha256':hashlib.sha256(text.encode()).hexdigest(),'field_length':len(text)}
 if full or len(text)<=4500:a,z=0,len(text)
 else:
  ss=sentences(text)
  if not ss:a,z=0,len(text)
  else:
   best=max(range(len(ss)),key=lambda i:scoretext(q,ss[i][2]));lo=max(0,best-2);hi=min(len(ss),best+4)
   while hi<len(ss) and ss[hi-1][1]-ss[lo][0]<2000:hi+=1
   a,z=ss[lo][0],ss[hi-1][1]
 quote=text[a:z];location={**loc,'document_id':doc_id,'character_start':a,'character_end':z,'offset_scope':'decoded_source_field_unicode_codepoints','quote_sha256':hashlib.sha256(quote.encode()).hexdigest()}
 maps=[]
 for c in chunk_map or []:
  spans=[]
  for sm in c['structure_refs'].get('source_map',[]):
   origin=sm.get('origin') or {}
   if 'passage_index' in loc and not str(origin.get('passage_id','')).endswith(':p:'+str(loc['passage_index'])):continue
   if 'passage_index' not in loc and origin.get('field') not in ('content','text'):continue
   l=max(a,origin.get('char_start',-1));r=min(z,origin.get('char_end',-1))
   if l<r:spans.append({'original_start':l,'original_end':r,'chunk_start':sm['render_start']+l-origin['char_start'],'chunk_end':sm['render_start']+r-origin['char_start']})
  if spans:maps.append({'chunk_id':c['candidate_id'],'overlaps':spans})
 location['chunk_overlaps']=maps
 cond=[]
 for kind,regex in REG.items():
  matches=list(regex.finditer(quote))
  if not matches:continue
  # A lexical mention with exact source, not a clinical relation annotation.
  hit=matches[0];ss=sentences(quote);support=next((x for x in ss if x[0]<=hit.start()<x[1]),(0,len(quote),quote))
  cond.append({'type':kind,'literal':hit.group(),'supporting_quote':support[2],'quote_index':0,'source_start':a+support[0],'source_end':a+support[1],'status':'lexical_mention_relation_unreviewed'})
 cs=[s for s in sentences(quote) if CONCLUSION.search(s[2])]
 best=max(cs,key=lambda s:scoretext(q,s[2])) if cs else None
 return {'document_id':doc_id,'title':title,'source_date':date,'original_quotes':[quote],'source_locations':[location],'conclusion_summary':'待语义审核；下方定位句只是结论词面候选。','conclusion_sentence_candidate':best[2] if best else None,'explicit_medical_conditions':cond,'conditions_semantic_status':'未确认这些词面条件是否限定同一结论','context_scope':'complete_abstract' if full else 'continuous_source_excerpt','context_completeness':'needs_review','lexical_score_not_semantic':round(scoretext(q,quote),4),'source_url':loc.get('url')}

def candidate(b,id,q,a,z,metadata):
 aq,bq=a['original_quotes'][0],z['original_quotes'][0]
 ca={x['type'] for x in a['explicit_medical_conditions']};cb={x['type'] for x in z['explicit_medical_conditions']}
 shared=words(aq)&words(bq)&words(q)
 rank=min(a['lexical_score_not_semantic'],z['lexical_score_not_semantic'])+min(len(ca),len(cb))*2+len(shared)
 if bool(NEG.search(aq))!=bool(NEG.search(bq)):rank+=2
 hints=[]
 if 'recommendation_strength_scope' in ca|cb:hints.append('B_推荐程度或范围_词面待审')
 if (ca&cb)-{'intervention_comparator','outcome_effect_statistics','prevention_treatment_scope'}:hints.append('C_条件性结论_词面待审')
 if min(len(ca),len(cb))>=4:hints.append('D_多维条件_词面待审')
 return {'benchmark':b,'question_id':str(id),'original_question':q,'medical_topic':metadata.get('medical_specialty') or '待语义归纳；参见原题','evidence_a':a,'evidence_b':z,'disagreement_summary':'尚未确认两段的结论差异；不能从词面或发布方正反标签直接推断。','disagreement_types':[],'condition_difference_summary':'有条件词面线索，是否与结果有意义关联待逐题审核。','relevance_to_original_question':'关联来源来自发布方；当前摘录与题目所问终点的吻合度待审。','both_sources_needed_for_original_question':'uncertain','screening_priority':'medium','screening_status':'uncertain','screening_reason':'自动预筛；完整连续原文已保留，未完成逐题语义判断。','semantic_review':{'status':'not_reviewed','reviewer':None,'human_verified':False},'lexical_rank_not_semantic':round(rank,4),'lexical_type_hints_not_annotations':hints,'source_relationship_metadata':metadata,'condition_causes_difference':None,'gold':False}

def corpus_map(b):
 p=ROOT/f'artifacts/data/derived/{b}/retrieved_v1/inputs/corpus.jsonl' if b!='tempomed' else ROOT/'artifacts/data/derived/tempomed/mcq_v1/inputs/corpus.jsonl'
 d=collections.defaultdict(list)
 for c in read(p):d[c['source']['document_id']].append(c)
 return d

def med():
 raw=read(M/'med-evidence-abstract.jsonl');fullpath=track(M/'med-evidence-fulltext.jsonl');cm=corpus_map('medevidence');out=[]
 for n,r in enumerate(raw):
  docs=list(dict.fromkeys(r['relevant_sources']))
  if len(docs)<2:continue
  es=[]
  for d in docs:
   if d not in r['sources']:continue
   s=r['sources'][d];es.append(quote_pack('pubmed:'+d,s['title'],s['date'],s['content'],{'source_file':str(M/'med-evidence-abstract.jsonl'),'format':'jsonl','row_index':n,'field_path':['sources',d,'content'],'fulltext_lookup':{'source_file':str(fullpath),'row_index':n,'field_path':['sources',d,'content']}},r['question'],cm.get('pubmed:'+d),full=True))
  cs=[candidate('medevidence',r['question_id'],r['question'],a,b,{'medical_specialty':r['medical_specialty'],'relevant_sources':docs,'original_review':r['original_review'],'source_concordance_metadata_only':r['source_concordance'],'selection_does_not_use_gold_answer':True}) for a,b in itertools.combinations(es,2) if a['original_quotes']!=b['original_quotes']]
  if cs:out.append(max(cs,key=lambda x:x['lexical_rank_not_semantic']))
 return out,{'questions_scanned':len(raw),'eligible_multi_source':sum(len(set(r['relevant_sources']))>=2 for r in raw)}

def tempo():
 raw=sequence_json(track(T));registry=read(ROOT/'artifacts/data/derived/tempomed/preparation_v2/sources/documents.jsonl');reg={r['document_id']:r for r in registry};cm=corpus_map('tempomed');old=read(BASE/'tempo_candidates.jsonl');pairs={r['official_idx']:r for r in old};cache={};out=[]
 for r in raw:
  n=r['idx'];p=pairs[n];q=r['Question'];es=[]
  for side in ['current','prior']:
   did='pubmed:'+str(p['PMID_'+side]);meta=reg[did]
   if did not in cache:
    path=track(resolve_data_path(meta['source_path'],ROOT));data=json.loads(path.read_text())[0]['documents'][0];cache[did]=(path,data['passages'])
   path,passages=cache[did];choices=[]
   for i,passage in enumerate(passages):
    text=passage.get('text','');typ=passage.get('infons',{}).get('type','')
    if len(text)<140 or typ in ['title','ref','fig_caption','table_caption','table','footnote'] or '<table' in text:continue
    if not CONCLUSION.search(text) or len(words(q)&words(text))<2:continue
    choices.append((scoretext(q,text),i,text))
   if not choices:break
   _,i,text=max(choices)
   e=quote_pack(did,meta['title'],meta['publication_year_as_released'],text,{'source_file':str(path),'format':'bioc_json','field_path':[0,'documents',0,'passages',i,'text'],'passage_index':i,'publication_role':side},q,cm[did],full=True)
   e['context_scope']='complete_BioC_passage';e['source_date_kind']='publication_year_not_verified_effective_date';es.append(e)
  if len(es)==2 and es[0]['original_quotes']!=es[1]['original_quotes']:out.append(candidate('tempomed',n,q,*es,{'PMID_current':p['PMID_current'],'PMID_prior':p['PMID_prior'],'temporal_pair_not_proof_of_update':True,'choices_and_gold_not_used':True}))
 return out,{'questions_scanned':len(raw),'located_two_passages':len(out),'original_source_pairs':len({(p['PMID_current'],p['PMID_prior']) for p in old})}

def health():
 pairs=csv_rows(track(H/'doc/doc-contradict.csv'));docs=csv_rows(track(H/'doc/doc-all-stance.csv'));topics=read(H/'query/query-all.jsonl');ready=read(H/'dataset/dataset_ready.jsonl');cm=corpus_map('healthcontradict');qs={str(r['topic_id']):r['description'] for r in topics};bydoc={(r['topic_id'],r['doc_id']):(n,r) for n,r in enumerate(docs)};out=collections.defaultdict(list)
 for pi,p in enumerate(pairs):
  topic=p['topic_id'];q=qs[topic];es=[];flags=[]
  da,db=[bydoc[topic,p[k]][1] for k in ['doc1_id','doc2_id']]
  if da['text']==db['text']:continue
  seta,setb=words(da['text']),words(db['text']);overlap=len(seta&setb)/max(1,len(seta|setb))
  if overlap>0.85:continue
  for key in ['doc1_id','doc2_id']:
   did=p[key];n,s=bydoc[topic,did]
   if len(words(q)&words(s['text']))<2:break
   e=quote_pack(did,None,s['timestamp'] or None,s['text'],{'source_file':str(H/'doc/doc-all-stance.csv'),'format':'csv','row_index':n,'field_path':['text'],'url':s['url']},q,cm.get(did));e['source_date_kind']='web_capture_timestamp_not_publication_date';e['title_missing']=True;es.append(e)
  if len(es)!=2:continue
  if urlparse(da['url']).netloc==urlparse(db['url']).netloc:flags.append('same_site_independence_unverified')
  if any(NOISE.search(e['original_quotes'][0]) for e in es):flags.append('web_noise_in_excerpt')
  c=candidate('healthcontradict',topic,q,*es,{'pair_csv_row_index':pi,'published_pair_type':p['pair_type'],'pair_annotation_is_not_semantic_gold':True,'web_content_word_jaccard':round(overlap,4),'quality_flags':flags,'independent_study_identity':'unverified'})
  c['lexical_rank_not_semantic']-=5*len(flags);out[topic].append(c)
 return [max(cs,key=lambda c:c['lexical_rank_not_semantic']) for cs in out.values()],{'topics_in_pair_file':len({r['topic_id'] for r in pairs}),'published_pairs':len(pairs),'eligible_topics':len(out),'dataset_rows':len(ready)}

def choose(pool,n):
 # Diversity in document pair, then specialty/topic. No correctness or gold used.
 ranked=sorted(pool,key=lambda c:(-c['lexical_rank_not_semantic'],c['question_id']));chosen=[];used=collections.Counter()
 for cap in [1,2,3]:
  for c in ranked:
   pair=tuple(sorted([c['evidence_a']['document_id'],c['evidence_b']['document_id']]))
   if c in chosen or used[pair]>=cap:continue
   if not all(e['conclusion_sentence_candidate'] and len(e['explicit_medical_conditions'])>=2 for e in [c['evidence_a'],c['evidence_b']]):continue
   chosen.append(c);used[pair]+=1
   if len(chosen)==n:return chosen
 return chosen

def prepare():
 assert not OUT.exists(),'do not overwrite screening_v2'
 OUT.mkdir();start=time.monotonic()
 for p in BASE.rglob('*'):
  if p.is_file() and OUT not in p.parents:OLD_HASHES[str(p)]=sha(p)
 pools={};inventory={}
 for b,fn in [('medevidence',med),('tempomed',tempo),('healthcontradict',health)]:
  pools[b],inventory[b]=fn();print(b,inventory[b],flush=True)
 selected={b:choose(pools[b],n) for b,n in [('medevidence',70),('tempomed',70),('healthcontradict',40)]}
 allrows=[]
 for i in range(70):
  for b in ['medevidence','tempomed','healthcontradict']:
   if i<len(selected[b]):allrows.append(selected[b][i])
 for rank,c in enumerate(allrows,1):c['screening_order']=rank
 write(OUT/'automatic_candidates.jsonl',allrows)
 write(OUT/'eligible_pool.jsonl',[c for b in pools for c in pools[b]])
 write(OUT/'source_index.jsonl',list(SOURCE_INDEX.values()))
 save(OUT/'preparation_inventory.json',{'scanned':inventory,'selected_counts':{b:len(v) for b,v in selected.items()},'elapsed_seconds':time.monotonic()-start,'input_hashes':INPUTS,'historical_hashes':OLD_HASHES,'seed':SEED,'cpu_only':True})
 # Compact review is for Codex reading; full continuous paragraphs remain in records.
 with (OUT/'review_digest.txt').open('w') as f:
  for c in allrows:
   f.write(f"\n{c['benchmark']}:{c['question_id']} SCORE {c['lexical_rank_not_semantic']}\nQ: {c['original_question']}\n")
   for side in ['a','b']:
    e=c['evidence_'+side];f.write(f"{side.upper()} {e['document_id']} {e['source_date']} {e['title']}\n{e['conclusion_sentence_candidate']}\nCONDITIONS: "+', '.join(x['literal'] for x in e['explicit_medical_conditions'])+'\n')
 print('prepared',len(allrows),OUT,flush=True)
if __name__=='__main__':prepare()
