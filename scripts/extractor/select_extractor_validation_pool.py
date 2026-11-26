import collections, hashlib, json, random, re
from pathlib import Path

ROOT = Path('/data/wyt/medical_conflict_rag')
SRC = ROOT / 'artifacts/runs/02_research/18_extractor_failure_attribution/audit_20261120_01/extractor_failure_cases.jsonl'
OUT = ROOT / 'artifacts/runs/02_research/extractor_validation_20261125_01'
N = 40
SEED = 20261125

rows = []
for lineno, line in enumerate(SRC.open(encoding='utf-8'), 1):
    if line.strip():
        r = json.loads(line)
        assert isinstance(r, dict)
        rows.append((lineno, r, hashlib.sha256(line.rstrip('\r\n').encode()).hexdigest()))

def uid(r):
    d = str(r.get('dataset', ''))
    official = r.get('official_id')
    if isinstance(official, (int, str)) and str(official).strip():
        return (d, 'official:' + str(official))
    q = re.sub(r':view:[^:]+$', '', str(r.get('question_id', '')))
    return (d, 'question:' + q)

# 优先按真实 debug case 的完整 question_id 排除，包括其其他视图。
debug_qids = set()
for file in ['qid174_full_case.json', 'qid185_full_case.json',
             'qid102_full_case.json', 'idx7_full_case.json']:
    p = ROOT / 'reports' / file
    if p.is_file():
        debug_qids.add(str(json.loads(p.read_text(encoding='utf-8'))['question_id']))
debug_uids = {uid(r) for _,r,_ in rows if str(r.get('question_id')) in debug_qids}

def is_debug(r):
    if uid(r) in debug_uids or str(r.get('question_id')) in debug_qids:
        return True
    ds = str(r.get('dataset', '')).lower()
    qid = str(r.get('question_id',''))
    off = str(r.get('official_id',''))
    if 'tempomed' in ds:
        return bool(re.search(r'(?:^|:)idx:7(?:$|:)', qid))
    if 'medevidence' in ds or 'med_evidence' in ds:
        if off in {'3','102','174','185','qid3','qid102','qid174','qid185'}:
            return True
        return bool(re.search(r'(?i)(?:^|[:/_-])qid[:_]?((?:3|102|174|185))(?:$|[:/_-])', qid))
    return False

counts = collections.Counter()
tiers = collections.Counter()
flags = collections.Counter()
best = {}
for lineno,r,line_sha in rows:
    ds = str(r.get('dataset'))
    counts[('dataset',ds)] += 1
    outcome = r.get('outcome')
    counts[('outcome',str(outcome))] += 1
    proxy = r.get('source_proxy') or {}
    tier = str(proxy.get('tier','missing'))
    tiers[tier] += 1
    pdocs = {str(x['document_id']) for x in proxy.get('per_document', [])
             if isinstance(x,dict) and x.get('document_id') is not None
             and x.get('earliest_source_absence') == 'extractor_omission_candidate'}
    if pdocs:
        counts[('candidate_proxy',ds)] += 1
    else:
        continue
    if is_debug(r):
        counts[('excluded_debug',ds)] += 1
        continue
    rounds = r.get('rounds', [])
    for ri, rd in enumerate(rounds):
        if not isinstance(rd,dict):
            continue
        sel = rd.get('selected_chunks') or []
        registry = rd.get('sentence_registry') or []
        docs = list(dict.fromkeys(str(c['document_id']) for c in sel
                                  if isinstance(c,dict) and c.get('document_id')))
        if len(docs) < 2:
            continue
        regdocs = {str(s['document_id']) for s in registry
                   if isinstance(s,dict) and s.get('document_id')}
        retained_docs = {str(s['document_id']) for s in registry
                         if isinstance(s,dict) and s.get('retained_this_round')}
        omitted = [d for d in docs if d in regdocs and d not in retained_docs]
        proxy_omitted = [d for d in omitted if d in pdocs]
        if not proxy_omitted:
            continue
        q = str(r.get('question_id'))
        if not q:
            continue
        kept_ids = [s['extractor_local_id'] for s in registry
                    if isinstance(s,dict) and s.get('retained_this_round')
                    and type(s.get('extractor_local_id')) is int]
        item = {
            'dataset':ds, 'group':r.get('group'),
            'question_id':q, 'official_id':r.get('official_id'),
            'audit_line':lineno, 'audit_row_sha256':line_sha,
            'round_index_zero_based':ri, 'round_number':rd.get('round'),
            'selected_document_count':len(docs),
            'selected_document_ids':docs,
            'proxy_omitted_document_ids':proxy_omitted,
            'all_unextracted_document_ids':omitted,
            'historical_retained_ids':sorted(set(kept_ids)),
            'source_proxy_tier':tier,
            'label_status':'source_proxy_candidate_not_human_gold',
            'trace_ref':rd.get('trace_ref'),
        }
        key = uid(r)
        # 每题只取历史上最早满足条件的轮次。
        if key not in best or (ri,lineno) < (
            best[key]['round_index_zero_based'],best[key]['audit_line']
        ):
            best[key] = item
        break

buckets = collections.defaultdict(list)
for item in best.values():
    n = item['selected_document_count']
    bucket = '2' if n == 2 else ('3-4' if n <= 4 else '5+')
    buckets[(item['dataset'],bucket)].append(item)

rng = random.Random(SEED)
for bucket in buckets.values():
    bucket.sort(key=lambda x: (x['question_id'],x['round_index_zero_based']))
    rng.shuffle(bucket)
selected = []
keys = sorted(buckets)
while len(selected)<N and any(buckets.values()):
    for k in keys:
        if buckets[k] and len(selected)<N:
            selected.append(buckets[k].pop())

print('历史失败记录:',len(rows))
print('各数据集:', {k[1]:v for k,v in counts.items() if k[0]=='dataset'})
print('outcome:', {k[1]:v for k,v in counts.items() if k[0]=='outcome'})
print('source_proxy.tier:',dict(tiers))
print('含 extractor_omission_candidate 的记录:',
      {k[1]:v for k,v in counts.items() if k[0]=='candidate_proxy'})
print('排除已调试案例:',sum(v for k,v in counts.items() if k[0]=='excluded_debug'))
print('满足双文献+同轮疑似漏摘的独立题目:',len(best))
print('本次选中:',len(selected),'目标:',N)
print('抽样按数据集:',dict(collections.Counter(x['dataset'] for x in selected)))
print('抽样按来源数:',dict(collections.Counter(x['selected_document_count'] for x in selected)))
print('抽样按 proxy tier:',dict(collections.Counter(x['source_proxy_tier'] for x in selected)))
if len(selected)<N:
    print('警告：符合严格条件的题目不足40，未以普通错题补齐。')

OUT.mkdir(parents=True, exist_ok=True)
source_sha=hashlib.sha256(SRC.read_bytes()).hexdigest()
manifest = [dict(sample_index=i, **item) for i,item in enumerate(selected,1)]
config = {'source_path':str(SRC),'source_sha256':source_sha,'seed':SEED,
          'target_n':N,'actual_n':len(selected),
          'selection':'earliest round per unique dataset+official_id with >=2 selected documents, >=1 source_proxy extractor_omission_candidate selected but not retained',
          'not_a_gold_evidence_set':True}
for filename,obj,is_jsonl in [
    ('validation_manifest.jsonl',manifest,True),('selection_config.json',config,False)]:
    path=OUT/filename
    data=(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n'
                  for x in obj) if is_jsonl else
          json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    if path.exists():
        assert path.read_text(encoding='utf-8')==data, f'已冻结文件不同，拒绝覆盖: {path}'
    else:
        with path.open('x',encoding='utf-8') as f: f.write(data)
print('冻结 Manifest:',OUT/'validation_manifest.jsonl')
print('抽样配置:',OUT/'selection_config.json')
