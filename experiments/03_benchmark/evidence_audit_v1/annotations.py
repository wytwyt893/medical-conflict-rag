"""确定性分层抽样与空白人工标注包。不会自动生成医学Claim或冲突Gold。"""
from __future__ import annotations

from collections import Counter
import hashlib
import json

from .checks import validate_schema


def annotation_schema():
    nullable = {'type':['string','null']}
    support = dict(type='object', additionalProperties=False,
        required=['document_id','chunk_id','quote','start','end'], properties={
            'document_id':{'type':'string','minLength':1}, 'chunk_id':{'type':'string','minLength':1},
            'quote':{'type':'string','minLength':1}, 'start':{'type':'integer','minimum':0},
            'end':{'type':'integer','minimum':1}})
    context = dict(type='object', additionalProperties=False,
        required=['population','intervention','comparator','outcome','time','conditions'], properties={
            'population':nullable,'intervention':nullable,'comparator':nullable,'outcome':nullable,
            'time':{'type':'object','additionalProperties':False,
                    'required':['publication','effective','question_as_of'],
                    'properties':{k:nullable for k in ('publication','effective','question_as_of')}},
            'conditions':{'type':'array','items':{'type':'string'}}})
    unit = dict(type='object', additionalProperties=False,
        required=['unit_id','equivalence_group','claim','context','supports','requirement_ids'], properties={
            'unit_id':{'type':'string','minLength':1},'equivalence_group':{'type':'string','minLength':1},
            'claim':{'type':'string','minLength':1},'context':context,
            'supports':{'type':'array','minItems':1,'items':support},
            'requirement_ids':{'type':'array','uniqueItems':True,'items':{'type':'string'}}})
    relation = dict(type='object', additionalProperties=False,
        required=['left_unit','right_unit','relation','status','rationale'], properties={
            'left_unit':{'type':'string'},'right_unit':{'type':'string'},
            'relation':{'enum':['support','contradiction','conditional_difference','version_update','not_comparable','unresolved']},
            'status':{'enum':['proposed','confirmed','unresolved']},'rationale':{'type':'string'}})
    properties = {
        'schema_version':{'const':'mcr_evidence_annotation_v1'},
        'dataset':{'enum':['tempomed','healthcontradict','medevidence']},
        'question_id':{'type':'string','minLength':1},'question':{'type':'string','minLength':1},
        'annotation_status':{'enum':['pending','draft','reviewed','adjudicated','unresolved']},
        'label_tier':{'enum':['unlabelled','silver','gold']},
        'evidence_set_complete':{'type':'boolean'},'sufficiency_sets_complete':{'type':'boolean'},
        'conflict_pairs_complete':{'type':'boolean'},
        'search_scope':{'type':'string'},
        'conflict_types':{'type':'array','uniqueItems':True,'items':{'enum':[
            'direct_contradiction','conditional_difference','version_update','study_disagreement','no_obvious_conflict','uncertain']}},
        'evidence_units':{'type':'array','items':unit},
        'requirements':{'type':'array','items':{'type':'object','additionalProperties':False,
            'required':['requirement_id','description','alternative_unit_sets'],
            'properties':{'requirement_id':{'type':'string'},'description':{'type':'string'},
                'alternative_unit_sets':{'type':'array','minItems':1,'items':{'type':'array','minItems':1,'uniqueItems':True,'items':{'type':'string'}}}}}},
        'relations':{'type':'array','items':relation},
        'sufficient_evidence_sets':{'type':'array','items':{'type':'array','minItems':1,'uniqueItems':True,'items':{'type':'string'}}},
        'reviewers':{'type':'array','uniqueItems':True,'items':{'type':'string','minLength':1}},
        'adjudication_notes':{'type':'string'},'uncertainties':{'type':'array','items':{'type':'string'}}}
    return {'$schema':'https://json-schema.org/draft/2020-12/schema',
            '$id':'urn:mcr:evidence-annotation:v1','title':'MCR人工证据标注v1',
            'type':'object','additionalProperties':False,'required':list(properties),'properties':properties,
            'allOf':[{'if':{'properties':{'label_tier':{'const':'gold'}}},
                      'then':{'properties':{'annotation_status':{'const':'adjudicated'},'reviewers':{'minItems':2}}}}]}


def validate_annotation(row, corpus=None):
    """依赖无关的一致性检查；配合随包JSON Schema使用。"""
    schema = annotation_schema()
    validate_schema(row,schema)
    if set(row) != set(schema['required']):
        raise ValueError('Annotation fields do not match v1 schema')
    for key in ('evidence_set_complete','sufficiency_sets_complete','conflict_pairs_complete'):
        if type(row[key]) is not bool:
            raise ValueError('Completeness must be explicitly boolean')
    if row['label_tier']=='gold' and (row['annotation_status']!='adjudicated' or len(set(row['reviewers']))<2):
        raise ValueError('Gold requires two independent reviewers and adjudication')
    if row['label_tier']!='gold' and any(row[k] for k in ('evidence_set_complete','sufficiency_sets_complete','conflict_pairs_complete')):
        raise ValueError('Unreviewed/silver labels cannot claim complete Gold coverage')
    units={}
    for unit in row['evidence_units']:
        uid=unit['unit_id']
        if uid in units or not unit['supports']:
            raise ValueError('Duplicate unit or missing original quote')
        units[uid]=unit
        for support in unit['supports']:
            if not (type(support['start']) is int and type(support['end']) is int and 0<=support['start']<support['end']):
                raise ValueError('Invalid quote offsets')
            if corpus is not None:
                chunk=corpus.get(support['chunk_id'])
                if chunk is None or chunk['source']['document_id']!=support['document_id'] or chunk['text'][support['start']:support['end']]!=support['quote']:
                    raise ValueError('Quote/source mapping error')
    if row['evidence_set_complete'] and not units:
        raise ValueError('An empty, unanswerable set cannot claim complete evidence recall')
    requirements={r['requirement_id'] for r in row['requirements']}
    if len(requirements)!=len(row['requirements']):
        raise ValueError('Duplicate requirement ID')
    for unit in units.values():
        if not set(unit['requirement_ids'])<=requirements:
            raise ValueError('Unknown requirement reference')
    for group in row['sufficient_evidence_sets']+[s for req in row['requirements'] for s in req['alternative_unit_sets']]:
        if not group or not set(group)<=set(units):
            raise ValueError('Unknown/empty sufficient evidence group')
    if row['sufficiency_sets_complete'] and not row['sufficient_evidence_sets']:
        raise ValueError('Missing sufficient evidence sets')
    for relation in row['relations']:
        left,right=relation['left_unit'],relation['right_unit']
        if left not in units or right not in units or left==right:
            raise ValueError('Unmapped relation endpoint')
        if relation['relation']=='contradiction' and units[left]['equivalence_group']==units[right]['equivalence_group']:
            raise ValueError('Opposite claims cannot be marked equivalent')
    return True


def blank_annotation(sample):
    return dict(schema_version='mcr_evidence_annotation_v1', dataset=sample['dataset'],
                question_id=sample['question_id'], question=sample['question'], annotation_status='pending',
                label_tier='unlabelled', evidence_set_complete=False, sufficiency_sets_complete=False,
                conflict_pairs_complete=False, search_scope='fixed_benchmark_corpus; not yet reviewed',
                conflict_types=[], evidence_units=[], requirements=[], relations=[], sufficient_evidence_sets=[],
                reviewers=[], adjudication_notes='', uncertainties=['关键证据集合尚未人工确认，不能计算完整Recall。'])


def select_samples(records, *, per_dataset=24, seed=20261118):
    """按结果/断点抽样；不根据Benchmark名字或年份自动标注冲突。"""
    samples=[];summary={}
    for dataset in ('tempomed','healthcontradict','medevidence'):
        pool=[r for r in records if r['dataset']==dataset]
        def order(r):
            return hashlib.sha256(f'{seed}:{dataset}:{r["question_id"]}'.encode()).hexdigest()
        pool.sort(key=order)
        chosen=[];taken=set();texts=set();components=Counter();counts=Counter()
        def eligible(r,kind):
            groups=r['groups'].values()
            if kind=='stable_correct':return all(g['outcome']=='correct' for g in groups)
            if kind=='valid_wrong':return any(g['outcome']=='incorrect' and g['error_category'] in {'evidence_present','evidence_uncertain'} for g in groups)
            if kind=='upstream':return any(g['error_category'] in {'not_retrieved','retrieved_not_selected','selected_not_extracted'} for g in groups)
            return any(g['outcome'] in {'invalid','abstain'} for g in groups)
        quotas=[('stable_correct',8),('valid_wrong',8),('upstream',4),('engineering_or_abstain',4)]
        for kind,quota in quotas:
            for relaxed in (False,True):
                for r in pool:
                    if counts[kind]>=quota:break
                    if r['question_id'] in taken or r['question_text_sha256'] in texts or not eligible(r,kind):continue
                    if not relaxed and components[r['source_group']]>=1:continue
                    chosen.append({**r,'sampling_stratum':kind,'conflict_type':'unreviewed',
                                   'clinical_review_needed':True,'seed':seed,
                                   'selection_uses_outcome_for_analysis_only':True})
                    taken.add(r['question_id']);texts.add(r['question_text_sha256']);components[r['source_group']]+=1;counts[kind]+=1
        for r in pool:
            if len(chosen)>=per_dataset:break
            if r['question_id'] in taken or r['question_text_sha256'] in texts:continue
            chosen.append({**r,'sampling_stratum':'quota_shortfall_fallback','conflict_type':'unreviewed',
                           'clinical_review_needed':True,'seed':seed,'selection_uses_outcome_for_analysis_only':True})
            taken.add(r['question_id']);texts.add(r['question_text_sha256']);components[r['source_group']]+=1
        if len(chosen)!=per_dataset:
            raise ValueError('Insufficient distinct questions for annotation sample')
        summary[dataset]=dict(requested=dict(quotas),actual=dict(Counter(x['sampling_stratum'] for x in chosen)),
                              source_groups=len(components),clinical_conflict_labels='pending_human_screening')
        samples.extend(chosen)
    return samples,summary


GUIDELINE = '''# Evidence Gold标注说明 v1

## 1 标什么

每题找“回答问题必须知道的最小事实”，称Evidence Unit。不是整篇文章，也不是模型生成的一句话。
例如“某剂量药物在某人群中，比安慰剂降低某结局”，人群、药物/剂量、对照、结局、时间条件不能丢。
只记录原文支持的信息；未说明的人群、年份、生效日期和版本关系填null，不能凭常识补造。

## 2 人工步骤

1. 首轮只看题目和完整固定语料库，不看模型答案或发布方Explanation；sample_manifest中的结果分层仅供组织人员用。
2. 拆分必要条件/信息要求requirements，寻找各项原句。三组检索并集可帮助定位，不能当作唯一搜索范围。
3. 将每个原子事实填入evidence_units；supports中的chunk_id/document_id必须存在，quote必须逐字匹配。
4. start/end按Python Unicode字符下标，左闭右开，范围是**该Chunk内部**。不是整篇论文，也不是XML文件字符位置。
   例如text='ABC DEF'，quote='DEF'，start=4,end=7。文档/XML节点定位通过原Chunk的structure_refs回溯。
5. 一个事实多处同义表达可以列多个supports，任一完整原句可命中。必须靠两句联合才能成立时拆成两个Unit。
6. 同义Unit共用equivalence_group，只计一次；不同人群/比较/年份/相反结论不能只因文字相近归为同组。
7. sufficient_evidence_sets中每个数组内部是“都需要”，不同数组是“任选一套足够”。不要强求找齐所有替代材料。
8. 两名人员独立检查，再处理分歧；保留审核者代号和理由，之后才设置label_tier=gold、annotation_status=adjudicated。
9. 不确定是否找齐时evidence_set_complete=false；无法确认充分组合/冲突对穷尽时，相应complete字段也保持false。
   Gold但不完整也不计算完整Recall，只能报告已标注部分的命中数及标注范围。

## 3 医学关系

| 关系 | 如何判断 |
|---|---|
| support | 同一问题/条件下互相支持 |
| contradiction | 对相同且可比较的患者/干预/对照/结局/时间，结论确实相反 |
| conditional_difference | 人群、剂量、疾病阶段等不同，结论可以同时成立 |
| version_update | 原文/来源有依据表明指南推荐或适用范围更新；新日期本身不够 |
| not_comparable | 比较对象、结局或研究目的不同，不能直接对打 |
| unresolved | 证据或专业判断不足，暂不下结论 |

“有冲突”和“证据不足”分开标。充分证据可能已经解释了冲突；没有冲突也可能缺对照或患者条件。
无明显冲突的题标no_obvious_conflict；没有检查过的题留空，不能按数据集名称贴标签。

## 4 抽样和复查

每Benchmark暂选24题：8个三组都正确、8个有效错答/证据使用待查、4个上游断点、4个无效/弃答；不足时明确登记补位。
同一句题面不重复抽，优先分散原建议/综述/来源组。这个样本故意包含较多失败，不能代表总体错误率。
人工初筛后检查：确有冲突、条件差异、版本变化、研究不一致及无明显冲突对照是否覆盖；不适用类型记NA，不强凑。
每Benchmark争取至少4题“无明显冲突”对照；未确认前不声称已覆盖。需要替换时新建抽样版本，不覆盖这72题清单。

## 5 标签等级

Source Proxy：发布方关联文章/立场，只回答“有没有找到这些来源”。Silver：初筛、单人或模型辅助的候选，不当Gold。
Gold：人工核对原句和适用条件、双人复查/裁决的证据要求。当前72份全部是pending空表，不是72份Gold。
禁止将模型Claim直接写成Gold，禁止把正式Benchmark题面、答案、Explanation和本包标注送入训练或用来选checkpoint。
'''

CHECKLIST = '''# 人工复查清单

| 检查项 | 必须满足 |
|---|---|
| 身份 | question_id、chunk_id、document_id可回到固定语料；不新增猜测ID |
| 原句 | quote与text[start:end]逐字相同；偏移只在Chunk内有效 |
| 医学条件 | Population/Intervention/Comparator/Outcome/时间/条件有原文依据；未知填null |
| 关系 | 先查可比性再判矛盾；条件差异、版本更新和真实矛盾分开 |
| 完整性 | 不确定关键证据是否齐全就保持complete=false，Recall为NA |
| 等价/替代 | 同义事实不重复计；相反来源不合并；充分组合内AND、组合间OR |
| 双人检查 | 两名独立复查、分歧有裁决记录；否则最多Silver |
| 冲突对照 | 人工确认不同变化类型及无明显冲突对照；不是按Benchmark名字分类 |
| 偏差 | 第一遍不看模型答案/Explanation；查询整个固定库，不只看三组Top20并集 |
| 用途 | 该72题用于评估，不直接转训练/选模；任何复用另作独立来源划分 |

当前所有临床标签待人工填写，不存在自动批准。
'''


def write_package(directory, samples):
    directory.mkdir()
    files={'annotation_schema.json':json.dumps(annotation_schema(),ensure_ascii=False,indent=2)+'\n',
           'annotation_guideline.md':GUIDELINE,'review_checklist.md':CHECKLIST}
    for name,text in files.items():
        with (directory/name).open('x') as stream:stream.write(text)
    for name,records in [('sample_manifest.jsonl',samples),('annotation_template.jsonl',[blank_annotation(s) for s in samples])]:
        with (directory/name).open('x') as stream:
            for row in records:
                if name.startswith('annotation_'):validate_annotation(row)
                stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
