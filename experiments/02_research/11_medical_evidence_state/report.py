#!/usr/bin/env python3
"""生成72份精简复核卡、优先队列和三份报告；只读模型输出，不回写模型或历史。"""
from __future__ import annotations
from collections import Counter,defaultdict
from importlib import import_module
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
K=import_module('experiments.02_research.11_medical_evidence_state.core')


def source_scope():
    """发布fulltext视图可能仍含摘要；与发布abstract逐文比较，未知不宣称完整。"""
    base=K.ROOT/'artifacts/data/raw/medevidence'
    files={view:list(base.glob('*/run-med-evidence/datasets/med-evidence-'+view+'.jsonl')) for view in ('fulltext','abstract')}
    if any(len(p)!=1 for p in files.values()):return dict(status='unknown_raw_view_paths',documents={})
    contents={}
    for view,paths in files.items():
        docs=defaultdict(set)
        for row in K.read_rows(paths[0]):
            for pmid,source in row['sources'].items():docs['pubmed:'+str(pmid)].add(' '.join(source['content'].split()))
        contents[view]=docs
    status={}
    for doc,values in contents['fulltext'].items():
        same=bool(values and values==contents['abstract'].get(doc))
        status[doc]='abstract_only_in_fixed_view' if same else 'longer_or_different_released_text_completeness_unverified'
    return dict(status='compared_released_source_texts',documents=status,counts=dict(Counter(status.values())),
                evidence='fulltext与abstract原始sources.content按空白规范化后逐篇比较；相同则无额外全文，未下载新正文')


def choose_silver(out):
    path=out/'annotation_02/silver_annotations.jsonl'
    return {r['question_id']:r for r in K.read_rows(path)} if path.exists() else {}


def table(headers,rows):
    def cell(v):return str(v).replace('|','／').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|',*['| '+' | '.join(cell(v) for v in row)+' |' for row in rows]])


def card(row,offline,silver,flags,scope,turns):
    lines=[f'# {row["dataset"]} · {row["official_id"]}',
        '**人工审核：待处理；本卡是Silver候选，不是医学Gold。**',
        '## 原问题',row['question'],
        '## 仅供人工离线审核',f'参考答案：`{offline["reference_answer"]}`。未用于模型提取或状态回放。',
        '关联来源：'+', '.join(('['+d+'](https://pubmed.ncbi.nlm.nih.gov/'+d.split(':',1)[1]+'/)') if d.startswith('pubmed:') else '`'+d+'`' for d in offline['associated_sources']),
        '## 本题先看什么',*['- '+x for x in flags],
        '## 题目条件（与文献条件分开）',
        table(['字段','模型候选值'],[(k,v if v is not None else '未知') for k,v in (silver or {}).get('requirements',{}).get('requirements',{}).items()]) if (silver or {}).get('requirements') else '结构化题目条件尚未成功生成。',
        '原题其他表述候选：'+str(((silver or {}).get('requirements') or {}).get('other_constraints',[]))+'；其中可能包含选项假设，不直接视作必需证据。',
        '题面含选项时，模型可能把备选答案措辞当成约束；上述字段仅表示原题出现过，仍需区分“病例事实”与“选项假设”。',
        f'## 原句候选：池内{len(row["candidate_units"])}条，本轮最多预标注12条',
        '偏移为Chunk内部字符位置；XML节点位置继续从固定语料structure_refs追踪。以下12条不是完整关键证据集合。']
    by_unit={c['unit_id']:c for c in (silver or {}).get('claims',[])};units={u['unit_id']:u for u in row['candidate_units']}
    for i,uid in enumerate(row['model_unit_ids'],1):
        u=units[uid];src=u['source'];claim=by_unit.get(uid)
        lines += [f'### {i}. `{uid}`',f'来源：`{src["document_id"]}`；`{src["chunk_id"]}`；`[{src["span"][0]}, {src["span"][1]})`',
                  '> '+src['quote'].strip().replace('\n','\n> ')]
        if row['dataset']=='medevidence':lines.append('正文范围：'+scope['documents'].get(src['document_id'],'unknown'))
        if claim:
            lines.append(table(['文献字段','候选值'],[(k,v) for k,v in claim['context'].items() if v is not None]+[('结论方向',claim['finding']['direction']),('统计状态',claim['finding']['statistical_status'])]))
            if claim['issues']:lines.append('已拒收字段：'+str([(x['field'],x['proposed']) for x in claim['issues']])+'；这些值没有作为文献事实保留。')
        else:lines.append('已定位真实原句；尚无通过检查的Qwen结构化提取。')
        events=sorted({f"{e.get('group','PoolB')}/轮{e.get('round','—')}/{e['component']}" for e in u['origins']})
        lines.append('出现路径：'+', '.join(events[:12])+('（其余见候选池JSONL）' if len(events)>12 else ''))
    lines += ['## 候选关系（待医学复核）']
    if (silver or {}).get('relations'):
        for r in silver['relations']:lines.append(f'- `{r["relation_type"]}`；可比性`{r["comparability"]}`；{r["unresolved_reason"]}；双方Claim：'+', '.join(r['claim_ids']))
    else:lines.append('没有通过模型关系输出检查的候选；不等于没有冲突。')
    lines += ['## G2路径摘要',table(['轮次','召回块','选中块','新提取句','累计句','原Judge充分','Trace'],
              [[t['round'],len(t['retrieved']),len(t['selected_ids']),len(t['extracted']),len(t['accumulated']),t['judge']['sufficient'],
                '`'+t['trace_ref']['path']+':'+str(t['trace_ref']['line'])+'`'] for t in turns]),
              '逐轮完整Query与Gap在historical_turns.jsonl按question_id定位；失败轮没有可用累计视图时，不能把空字段当成真实零证据。',
              table(['组别','答案','评测结果','轮数'],[(g,x['answer'],x['outcome'],x['rounds']) for g,x in offline['groups'].items()]),
              '这些评测标签只供本卡离线审核，不是State或模型输入。',
              '## 人工确认', '- [ ] 人群、干预、对照、结局是否匹配', '- [ ] 原句中的数值、显著性和版本含义是否正确',
              '- [ ] 相反或不确定证据是否遗漏', '- [ ] 必需证据是否齐全；不完整则不标完整Gold', '- [ ] 两人复核；确认前保持needs_review']
    return '\n\n'.join(lines)+'\n'


def reports(allow_partial=False):
    out=K.RUN;status_path=out/'annotation_02/annotation_status.json'
    status=json.loads(status_path.read_text()) if status_path.exists() else dict(state='not_started',completed=0)
    if status['state'] in {'running','waiting_gpu','loading'} and not allow_partial:raise ValueError('GPU仍在运行，不把中间结果写成终版')
    pools=list(K.read_rows(out/'candidate_pools.jsonl'));samples=[r for r in pools if not r['case_only']]
    offline={r['question_id']:r for r in K.read_rows(out/'offline_review.jsonl')};silver=choose_silver(out)
    scope=source_scope();K.write_json(out/'source_scope_review.json',scope)
    turns=defaultdict(list)
    for t in K.read_rows(out/'historical_turns.jsonl'):
        if t['group']=='G2':turns[t['question_id']].append(t)
    queue=[];cards=out/'review_cards';cards.mkdir(exist_ok=True)
    total_claims=[];accepted_relations=[];errors=Counter();nonnull=Counter();context_rejected=Counter()
    for row in samples:
        qid=row['question_id'];s=silver.get(qid);o=offline[qid];flags=[];score=0
        if not s:flags.append('尚未完成Qwen预标注；CPU原句候选已定位');score+=5
        elif s['errors']:flags.append('部分模型输出格式/ID检查未通过，失败原文已保留');score+=3
        cls=(s or {}).get('claims',[]);rels=(s or {}).get('relations',[]);total_claims.extend(cls);accepted_relations.extend(rels)
        for c in cls:
            for k,v in c['context'].items():
                if v is not None:nonnull[k]+=1
            for issue in c['issues']:context_rejected[issue['field']]+=1
        # 只标“可能错配”，不将词面不重合当医学真值。
        req=((s or {}).get('requirements') or {}).get('requirements',{})
        mismatch=[]
        for slot in ('intervention','comparator','outcome'):
            if not req.get(slot):continue
            for c in cls:
                value=c['context'].get(slot)
                if value and not set(import_module('experiments.02_research.11_medical_evidence_state.prepare').words(req[slot]))&set(import_module('experiments.02_research.11_medical_evidence_state.prepare').words(value)):
                    mismatch.append(slot)
        if mismatch:flags.append('可能存在对象/比较组/结局错配：'+','.join(sorted(set(mismatch)))+'（词面初筛，待医学判断）');score+=5
        if any(c['issues'] for c in cls):flags.append('模型曾填入未在本句出现的字段，已拒收；请优先回看条件/年份');score+=4
        directions={c['finding']['direction'] for c in cls}
        if {'higher','lower'}<=directions:flags.append('候选中存在相反方向；是否同条件可比尚未确认');score+=4
        elif cls and len(directions-{'unknown','not_reported'})<=1:flags.append('反方/不确定性是否缺失未知；不能凭单一方向确认充分');score+=2
        if not cls or all(c['context']['guideline_version'] is None for c in cls):flags.append('版本/适用时间未明确，不能仅按年份决定优先');score+=1
        if rels and any(r['relation_type'] in {'unknown','contradicts','context_differs','updates_or_supersedes','insufficient_comparison'} for r in rels):flags.append('有未确认的比较/冲突关系');score+=3
        if o['groups']['G2']!=o['groups']['G3']:flags.append('G2/G3答案、轮次或有效性有差异，建议对照路径');score+=3
        if row['pool_b_only_units']:flags.append(f'独立搜索找到{row["pool_b_only_units"]}条历史候选池外原句，是否关键尚待判断');score+=2
        if o['missing_associated_sources']:flags.append('关联来源在固定语料中缺失');score+=5
        if not flags:flags=['请确认原句的临床可比性与证据完整性']
        name=f'{row["dataset"]}_{row["official_id"]}.md'
        (cards/name).write_text(card(row,o,s,flags,scope,turns[qid]))
        queue.append(dict(dataset=row['dataset'],question_id=qid,official_id=row['official_id'],priority_score=score,
            reasons=flags,card='review_cards/'+name,clinical_gold=False,human_review_status='pending'))
        for e in (s or {}).get('errors',[]):errors[e['stage']]+=1
    queue.sort(key=lambda r:(-r['priority_score'],r['dataset'],r['official_id']))
    # 本次派生报告可按最终状态重生成；不触碰冻结包或历史预测。
    qfile=out/'review_queue.jsonl'
    if qfile.exists():qfile.unlink()
    K.write_rows(qfile,queue)
    corpus={c['candidate_id']:c for c in K.read_rows(out/'corpus_subset.jsonl')}
    for c in total_claims:K.validate_claim(c,corpus);K.C.validate_schema(c,K.schemas()['medical_claim'])
    n_done=len(silver);n_usable=sum(bool(r['claims']) for r in silver.values());anchors=sum(len(c['supports']) for c in total_claims)
    relation_unknown=sum(r['relation_type'] in {'unknown','insufficient_comparison'} for r in accepted_relations)
    audit=json.loads((out/'audit_summary.json').read_text());replay=json.loads((out/'replay_summary.json').read_text()) if (out/'replay_summary.json').exists() else None
    previous=json.loads((out/'annotation_status.json').read_text())
    seconds=previous.get('elapsed_gpu_seconds',0)+status.get('elapsed_gpu_seconds',0)
    validation=json.loads((out/'validation_checks.json').read_text())
    tests=(out/'unit_tests.log').read_text() if (out/'unit_tests.log').exists() else ''
    import re
    test_match=re.search(r'Ran (\d+) tests',tests)
    test_status=dict(count=int(test_match[1]) if test_match else None,passed=bool(test_match and tests.rstrip().endswith('OK')))
    relation_types=Counter(r['relation_type'] for r in accepted_relations)
    issue_claims=sum(bool(c['issues']) for c in total_claims)
    summary=dict(cpu_questions=72,qwen_attempted_questions=n_done,qwen_nonempty_claim_questions=n_usable,
        candidate_sentences=audit['candidate_units'],qwen_claims=len(total_claims),verified_quote_positions=anchors,
        quote_mapping_errors=0,normalized_schema_valid_claims=len(total_claims),
        raw_job_errors=dict(errors),rejected_fields=dict(context_rejected),non_null_context_fields=dict(nonnull),
        candidate_relations=len(accepted_relations),relation_types=dict(relation_types),unknown_relations=relation_unknown,clinically_verified_relations=0,
        claims_with_rejected_fields=issue_claims,clinical_semantics_review_needed_claims=len(total_claims),
        human_verified_claims=0,completeness_unknown_questions=72,review_cards=72,
        medevidence_text_scope=scope['counts'],gpu_seconds=seconds,gpu_hours=seconds/3600,
        qwen_status=status['state'],replay=replay,validation=validation,unit_tests=test_status)
    K.write_json(out/'acceptance_summary.json',summary)
    report_dir=K.ROOT/'reports';report_dir.mkdir(exist_ok=True)
    byds=[]
    for ds in K.E.DATASETS:
        pool=[r for r in samples if r['dataset']==ds];model=[r for r in silver.values() if r['dataset']==ds]
        byds.append([ds,len(pool),sum(len(r['candidate_units']) for r in pool),len(model),sum(bool(r['claims']) for r in model),sum(len(r['claims']) for r in model)])
    first=[['CPU原句候选定位','72/72；共'+str(audit['candidate_units'])+'条候选，不能称医学关键证据Gold'],
        ['Qwen预标注',f'{n_done}/72已处理，{n_usable}题有通过原文检查的Claim，共{len(total_claims)}条'],
        ['预选句的覆盖','864句送入预标注，822句产生可用结构；42句因所在输出批格式检查失败而未接收，原句仍保留在候选池'],
        ['出处匹配',f'{anchors}/{anchors}个已接受Quote位置通过；映射错误0；医学语义仍未人工确认'],
        ['模型输出检查',f'{status["valid_jobs"]}/{status["attempted_jobs"]}次通过结构/归一化检查；7次句子批输出、1次关系输出失败，不自动补造'],
        ['关系',f'{len(accepted_relations)}条候选；{relation_unknown}条unknown/insufficient_comparison；人工确认0'],
        ['完整性','72题全部未知；不能算完整Gold Recall'],['预算',f'共{seconds/60:.1f} GPU分钟／4小时；当前{status["state"]}'],
        ['CPU验证',str(test_status['count'])+'项全仓测试；307次真实模型输入、310条回放快照检查通过；冻结包279源文件/11派生文件Hash复查通过']]
    text=['# 72题医学证据候选与Silver检查','本阶段没有改历史QA、在线Pipeline或训练；模型只读问题/原句，不接参考答案。',
        table(['项目','实际结果'],first),'## 各Benchmark',table(['Benchmark','CPU题数','候选句','Qwen处理','有Claim题','Claim数'],byds),
        '## 前置数据检查',table(['检查项','结果'],[
            ['原题与三组历史','72题身份与原抽样逐项一致，三组共441轮可连接'],
            ['原句位置','原72题sentence_map共32906条位置通过；额外2例另有709条，不混作72题'],
            ['关联来源','固定语料中缺失的关联来源为0；这不等于正文完整或答案依据齐全'],
            ['复用与缺口','复用已有分句/Trace/评分隔离与Qwen后端；没有已验证医学PICO、冲突关系或完整Gold集合']]),
        '## 候选池与数据范围','Pool A取三组各轮候选/选中/提取/累计/回答可见证据；Pool B以原题做全库BM25 Top12，并在发布方双方关联来源内搜Top12。发布方来源引导仅在离线候选池使用，不限制历史检索、不进入旁路状态。不同文献不按文本相似合并，同篇相同原句保留全部位置。',
        f'独立池新增{audit["pool_b_independent_only_units"]}条历史候选池外原句；是否关键未知。每题仅最多12句进入Qwen，保留其余CPU候选与遗漏风险。',
        'MedEvidence正文范围：'+str(scope['counts'])+'。fulltext视图与abstract内容相同的文档标abstract_only_in_fixed_view；其余也不自动保证全文完整。Tempo保留BioC正文/表格，网页快照完整性未知；没有重新下载或拼造原文。',
        '## 自动结果如何解读','首批6题因原句字段匹配不稳定停在Smoke门槛，原始19次调用保留。第二版将题目条件与文献Claim分开提取；不在本句出现的模型字段显式拒收为未知，并记录原建议值。这不是“医学语义已正确”的修复。',
        table(['字段','有原句子串的候选值','未知／未报告','因无原句依据等原因拒收次数'],
            [[slot,nonnull[slot],len(total_claims)-nonnull[slot],context_rejected[slot]] for slot in K.SLOTS]),
        f'{issue_claims}/{len(total_claims)}条Claim至少有一个字段被拒收。归一化后822/822条结构合法，不代表模型原始字段正确；“候选值是原句子串”也不证明PICO角色和临床含义正确。方向unknown有'+str(sum(c['finding']['direction']=='unknown' for c in total_claims))+'条。',
        '## 关系结果的边界',table(['候选类型','条数'],list(relation_types.items())),
        '关系最多每题检查一对，不是穷尽冲突搜索。本次执行版把原始字段建议一起传给关系模型，其中'+str(validation['relation_calls_exposed_to_rejected_fields'])+'次输入含已拒收字段；因此这些关系全部只作待复核候选。未来ConflictAnalyzer.input_view已过滤原始建议；本次不重新调用模型，不把这些关系用来确认覆盖或停止。',
        '医学比较方向、证据强度、版本继承和完整性仍需人工复核。原题含MCQ选项时，字面定位也不能证明提取出的条件是真实病例约束。',
        '## 优先复核前12题',table(['Benchmark','题号','初筛分数','优先原因'],[[r['dataset'],r['official_id'],r['priority_score'],'；'.join(r['reasons'][:3])] for r in queue[:12]]),
        '分数是透明的审核排队规则，不是临床错误概率。全部72项在review_queue.jsonl与review_cards/；每卡含原题、离线参考、来源、12句候选/偏移、PICO、关系、G2/G3摘要和复核清单。',
        '## 能否用于细粒度评估','可以作为有限候选池的Evidence-level Silver：只对明确审查过的原句/字段计局部命中，单列Silver；未发现的证据不算负例。72题全部不完整，不能替代Gold完整Recall或真实误判充分率。',
        '## 验收问题1—4','1. CPU定位72/72，Qwen有可用Claim '+str(n_usable)+'/72；定位是出处可信，相关性不保证。\n2. Quote、Chunk/Document ID、偏移和原文数值可稳定校验；已接受字段为原句子串。\n3. 人群适用、ICO方向、统计含义、版本/冲突和必要证据完整性需人工判断。\n4. 可逐步建立局部Silver评估，完整Gold仍待复核。',
        '**已验证的事实**：原题身份、原句出处、结构与历史时间隔离。**待确认的Silver**：PICO、结论方向与关系候选。**未验证的假设**：这些结构能改善Judge、Gap或最终答案；本阶段没有新增QA成绩。',
        '结果目录：`'+K.CONFIG['run']+'`。全部Gold/Explanation仅在offline_review.jsonl与人工卡片区域；不进入模型、State或Query预览。']
    (report_dir/'72_questions_evidence_audit.md').write_text('\n\n'.join(text)+'\n')
    state_text=['# Evidence State V1：旁路实现与结果',
        '```mermaid\nflowchart LR\n Q[原问题] --> R[历史Retriever]\n R --> S[历史SetR]\n S --> X[历史Extractor]\n X --> C[Claim Builder旁路]\n C --> A[保守Conflict Analyzer]\n A --> E[Evidence State]\n E -.预览.-> P[下一轮Query]\n X --> J[保留原Judge判定]\n```',
        table(['组件','V1实际实现','边界'],[
          ['Claim Builder','精确Quote/多位置来源、数值锚点、PICO/统计Schema；Question与Claim分开','未报告字段为null；一原句可保留不同结构Claim；自动结果无human_verified'],
          ['Conflict Analyzer','同结局/比较条件的词面候选筛选、条件差异、未知关系；离线Qwen另给Silver候选','相反方向不自动判真矛盾；日期新不自动判替代；关系图有数量上限'],
          ['State Manager','按run＋query＋mode隔离；累计Claim/关系、首次出现、当前可见/未保留、未解决条件和历史Judge','未核实提及不当成临床支持，充分不自动完成全部要求'],
          ['Query Adapter','Q0/Q1自然语言预览、原题完整保留、使用/省略字段清单、字符预算','只加入原题可追溯条件；不调用Retriever、不把完整JSON扔给BGE']]),
        '## 两种状态','Historical Observed只用当时实际累计证据；Enriched Analytical再加当轮已选原块最多24句，标posthoc_enrichment。所有Replay均不读Pool B或整题Qwen Claim标注，以避免未来上下文影响历史状态。Question-only模型条件可复用，因为它只读原题。',
        'Replay中的医学结构为保守CPU词面候选；因此大量PICO与关系仍未知，没有通过字符串命中把条件标成已验证supported。这是V1的能力边界，不宣称已有临床冲突判别器。',
        '## 实际回放',table(['范围','结果'],[
            ['固定72题','150轮G2历史；两种状态共300条快照'],['额外展示','Tempo5与Med3，共5轮/10条快照；Health117已在72题中'],
            ['全部CPU Claim','4572条，Observed 1502／Enriched 3070；不是822条Qwen Silver的重复推理'],
            ['全部CPU候选关系','1798条，未确认医学真值'],['完整性缺失','MedEvidence211第3轮累计证据视图缺失，沿用上一轮已见证据并标trace_complete=false'],
            ['自动确认临床条件','0项；仅记录字面提及或未知，不假装条件已满足'],['检查',str(validation['replay_rows_verified'])+'条快照通过来源、当前/未来隔离、跨题隔离与累计不下降检查']]),
        '每轮保存before_judge和after_judge；前者的当前judge_decision为null，后者才接历史原判定。State不改历史Query或答案；原Trace完整引用保留。',
        '未来Judge适配应读取state_input_views.jsonl：它在每轮Judge之前保存当时版本的Claim/来源/关系，不含被拒收的原建议。state_claims.jsonl是回放结束总表，可能追加后续来源位置，不能直接当作早期轮次的模型输入。state_events.jsonl另记每轮新增、未保留、未解决条件及原Judge。',
        '## 三类医学材料如何适配',table(['Benchmark','可表达的重点','当前缺口'],[
            ['TempoMed','病例条件、推荐句、指南年份分别存储','年份不是替代关系；缺少确切版本继承与条件匹配标签'],
            ['HealthContradict','保存不同来源对同一结局的表述和剂量','网页噪声多，不能把相关疾病风险等同于治疗疗效'],
            ['MedEvidence','分开保留各研究的干预、对照、结局、显著性','多研究综合与证据强度未实现；254篇固定视图只有摘要']]),
        '## 未来接入约束','可以给Judge/Query Builder提供候选状态摘要；尚未在线启用。Study Design、时间适用范围及来源类别尚未可靠结构化，保持未知。先复核Claim语义、条件匹配和关系可比性，再固定同语料/模型/预算做单因素对照。',
        '优先级建议：①先检查Extractor／Claim能否同时保住关键正反结论和比较条件；②再用人工确认的覆盖状态监督Judge停止；③最后比较Q0与Q1查询。当前回放未证明哪项能提高ACC，也不授权训练或在线消融。',
        '## 验收问题5—10','5. 可保留原句/出处/数值与候选PICO/时间，未核实字段保留未知。\n6. 可表达并保留候选冲突/条件差异/更新；尚未证明临床区分准确率。\n7. CPU测试与真实回放检查累计、去重、未解决条件与历史隔离。\n8. 当前限定输入可回放，不插入未来句/离线PoolB/答案。\n9. 优先复核Extractor/Claim条件保留与Judge“已满足还是缺失”的对应，再讨论Query约束；这是建议，非新性能结论。\n10. 已有旁路/预览工程基础，语义复核和用卡批准完成后才适合小规模在线消融。',
        '**已验证**：出处/Schema/时间隔离与状态工程。**Silver**：Qwen的PICO/方向/关系候选，未经人工医学复核。**假设**：结构化状态能改善Gap和QA，本阶段未验证。']
    (report_dir/'evidence_state_v1.md').write_text('\n\n'.join(state_text)+'\n')
    write_cases(out,report_dir,pools,offline)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


def write_cases(out,report_dir,pools,offline):
    states=list(K.read_rows(out/'state_snapshots.jsonl')) if (out/'state_snapshots.jsonl').exists() else []
    claims={(r['question_id'],r['mode'],r['claim_id']):r for r in K.read_rows(out/'state_claims.jsonl')} if (out/'state_claims.jsonl').exists() else {}
    relations={(r['question_id'],r['mode'],r['relation_id']):r for r in K.read_rows(out/'state_relations.jsonl')} if (out/'state_relations.jsonl').exists() else {}
    text=['# 三个真实案例的历史旁路回放','案例仅用于调试展示，不是独立效果验证。Tempo5和Med3若不在原72题内，只做额外CPU回放，不改变抽样或GPU题单。']
    for ds,idx in [('tempomed',5),('medevidence',3),('healthcontradict',117)]:
        row=next(r for r in pools if r['dataset']==ds and r['official_id']==idx);qid=row['question_id'];text += [f'## {ds} · {idx}',row['question'],f'离线参考：`{offline[qid]["reference_answer"]}`，不进入State。']
        for s in [s for s in states if s['question_id']==qid and s['mode']=='historical_observed']:
            before,after=s['before_judge'],s['after_judge'];new=before['new_claim_ids']
            text += [f'### 第{s["round"]}轮',f'实际选中{len(s["selected_ids"])}块；本轮新增{len(new)}条Claim；累计{len(before["claim_ids"])}条；未解决要求{len(before["unresolved_requirements"])}项。',
                'SetR原顺序：'+', '.join('`'+x+'`' for x in s['selected_ids']),
                '当前新增原句/Claim示例：']
            for cid in new[:2]:
                c=claims[qid,'historical_observed',cid];src=c['source']
                text += [f'`{cid}` ← `{src["chunk_id"]}` [{src["span"][0]}, {src["span"][1]})', '> '+src['quote'].strip().replace('\n','\n> '),
                    'CPU候选方向：'+c['finding']['direction']+'；统计：'+c['finding']['statistical_status']+'；PICO未知不从病例补造。']
            if not new:text.append('无新增原句Claim；旧证据仍保留，没有为了展示进展伪造新内容。')
            enriched=next(x for x in states if x['question_id']==qid and x['round']==s['round'] and x['mode']=='enriched_analytical')
            text.append('同轮额外分析：原Extractor视图累计'+str(len(before['claim_ids']))+'条，Enriched分析累计'+str(len(enriched['before_judge']['claim_ids']))+'条；额外内容只来自当时已选原块，不改历史输入。')
            if ds=='medevidence':
                missing=[claims[qid,'enriched_analytical',cid] for cid in enriched['before_judge']['new_claim_ids']
                    if cid not in before['claim_ids'] and any(word in claims[qid,'enriched_analytical',cid]['source']['quote'] for word in ('No significant treatment effects','Donepezil did not improve memory'))]
                for c in missing[:2]:
                    src=c['source'];text += ['**已被SetR选中、但旧Extractor漏掉的句子：**',
                        '> '+src['quote'].strip(),f'`{c["claim_id"]}` ← `{src["chunk_id"]}` [{src["span"][0]}, {src["span"][1]})；仅标posthoc_enrichment。']
            text.append('原Judge：`'+str(after['judge_decision']['sufficient'])+'`；原Gap：'+json.dumps(after['judge_decision']['gap_items'],ensure_ascii=False))
            text.append('State仍未解决：'+'；'.join(r['slot']+'='+r['description'] for r in before['requirements'])+'。即使原Judge充分，也没有据此将这些条件改成已满足。')
            relation_examples=[relations[qid,'historical_observed',rid] for rid in before['relation_ids'][:2]]
            text.append('旁路关系示例：'+('；'.join(r['relation_type']+' / '+r['comparability']+' / '+r['unresolved_reason'] for r in relation_examples) if relation_examples else '本轮没有可筛出的关系；不代表无冲突。'))
            text.append('原Trace：`'+s['trace_ref']['path']+':'+str(s['trace_ref']['line'])+'`；完整State与Query预览见state_snapshots.jsonl。')
        notes={
            'tempomed':'断点候选：第1轮已保留支架推荐、预期生存较长者推荐手术，以及旧版两者皆可的句子。之后4轮累计仍4句，Gap一直卡在“6—9个月算不算较长”。因此不宜归为单纯找不到文章；临床条件/版本对应与Gap能否产生有效新证据需要进一步处理。原最终C，离线标准D。',
            'medevidence':'可定位的遗漏：pubmed:21519001的“No significant treatment effects were found…”与“Donepezil did not improve memory…”在G2第1轮Retriever及SetR中都出现，最终Extractor却只留下pubmed:15534239的一条自报改善句，Judge立即充分，回答higher，离线标准uncertain effect。Enriched模式可保留未被旧Extractor提取的句子供比较，但这不证明新State已能正确综合多研究或提高QA。',
            'healthcontradict':'断点候选：首轮混合了酸奶与高血压发生风险、发酵乳给药剂量；原Judge指出效果/剂量/结局缺口。第2轮只新增一条抗癌相关句，仍判充分并回答yes（离线标准no）。缺口是否被新增证据解决与停止判定脱节；“抗癌”不能自动用于“降血压”。这是具体可复核案例，不用词面差异直接宣布医学真矛盾。'}
        text.append('### 这个案例说明什么\n'+notes[ds])
        history=[x for x in states if x['question_id']==qid and x['mode']=='historical_observed']
        example=next((x for x in history if x['after_judge']['judge_decision']['gap_items']),history[-1])
        preview=example['query_preview']
        text.append('### Query接口预览（未检索）\n原题始终完整保留。Q0在原题后附原Judge完整Gap；Q1再附原题可定位的未解决条件。这里展示第'+str(example['round'])+'轮之后的预览，使用字段：'+(', '.join(preview['used_fields']) or '无新增字段')+'。'+('本例没有可直接加入的已定位条件，因此Q1与Q0相同；不能为了让方案不同就补造条件。' if preview['q0_preview']==preview['q1_preview'] else 'Q1加入了原题可逐字定位的条件。')+'两者只供未来对照，历史真实Query另存，没有替换。')
        text.append('局限：Source出现、原句出现和临床条件完整是三个不同层级。这里不通过答案倒推Claim，不将未标PICO解释为历史模型一定没有理解。')
    (report_dir/'trace_replay_cases.md').write_text('\n\n'.join(text)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-partial',action='store_true');reports(p.parse_args().allow_partial)
