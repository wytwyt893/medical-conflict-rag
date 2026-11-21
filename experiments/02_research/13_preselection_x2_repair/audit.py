#!/usr/bin/env python3
"""只读原候选/11次调用，复算预选并逐Claim重解析；不加载模型、不改旧包。"""
from __future__ import annotations
from collections import Counter,defaultdict
from copy import deepcopy
from importlib import import_module
import argparse
import hashlib
import json
import re
from math import log,isclose
from pathlib import Path
from statistics import mean,median
import sys
import tomllib

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
I=import_module('experiments.02_research.13_preselection_x2_repair.claim_interface');D=I.D;S=I.S;K=D.K;A=D.A
CFG=tomllib.loads(Path(__file__).with_name('experiment.toml').read_text());RUN=K.ROOT/CFG['run']

def fingerprint(p):
    return dict(path=str(p.relative_to(K.ROOT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def membership(u):
    a=any('group' in e for e in u['origins']);b=any(e.get('pool')=='B' for e in u['origins'])
    return 'AB' if a and b else 'A_only' if a else 'B_only'

def historical_seen(u):
    return any(e['component'] in {'extractor','judge_visible','reasoner_visible'} for e in u['origins'])

def sentence_score(query,quote,n,dfs):
    return sum(log(1+n/(1+dfs.get(t,0))) for t in set(A.words(query))&set(A.words(quote)))

def replay_selection(row):
    ranked=sorted((u for u in row['candidate_units'] if 30<=len(u['source']['quote'])<=3500),key=lambda u:(-u['score'],u['unit_id']))
    chosen=[];phases={};docs=Counter()
    for pass_no,pool in enumerate(('B','A','B','A'),1):
        for u in ranked:
            eligible=any(e.get('pool')=='B' for e in u['origins']) if pool=='B' else historical_seen(u)
            if u['unit_id'] in chosen or docs[u['source']['document_id']]>=3 or not eligible:continue
            chosen.append(u['unit_id']);docs[u['source']['document_id']]+=1;phases[u['unit_id']]=pool+str(pass_no)
            if len(chosen)%3==0:break
        if len(chosen)>=12:break
    for u in ranked:
        if len(chosen)>=12:break
        if u['unit_id'] not in chosen:chosen.append(u['unit_id']);phases[u['unit_id']]='fallback'
    return chosen[:12],phases,ranked

PATTERNS={
    'negative_uncertain':r'no significant|not significant|did not|does not|insufficient|uncertain|inconclusive|no evidence',
    'version_year':r'\b(?:19|20)\d{2}\b|\b(?:guidelines?|updated?|revised?|edition|version)\b',
    'clinical_condition':r'\bif\b|\bunless\b|patients with|life expectancy|subgroup|contraindicat|eligible|severe|moderate',
    'outcome_measurement':r'self.report\w*|primary outcome|secondary outcome|objective|subjective|follow.up|memory|survival|mortality|blood pressure|visual acuity|incidence|symptoms?',
    'positive_result':r'significant improvement|improved|beneficial|more likely|increased|reduced',
    'numeric_result':r'\bp\s*[<=>]\s*0\.\d+|\d+(?:\.\d+)?\s*%|hazard ratio|risk ratio|odds ratio',
    'boilerplate_risk':r'commercial success|market acceptance|forward.looking|competing interests?|conflicts? of interest|copyright|publication bias'}

def hints(unit):
    return {name:list(dict.fromkeys(m.group(0) for m in re.finditer(pattern,unit['source']['quote'],re.I))) for name,pattern in PATTERNS.items()}

def supplement(row,corpus,limit=12):
    chosen=set(row['model_unit_ids']);ranked=[u for u in replay_selection(row)[2] if u['unit_id'] not in chosen]
    found={};docs=Counter()
    # 每个线索先提一条，随后按原分数补足；只作审核队列，不认定证据价值。
    order=('negative_uncertain','outcome_measurement','version_year','clinical_condition','numeric_result','positive_result')
    def add(u,reason):
        if u['unit_id'] in found:return
        if len(found)>=limit or docs[u['source']['document_id']]>=3:return
        entry=deepcopy(u);entry.update(original_score=u['score'],original_eligible_rank=next(i for i,x in enumerate(replay_selection(row)[2],1) if x['unit_id']==u['unit_id']),
            was_in_original12=False,pool_membership=membership(u),lexical_review_hints=hints(u),selection_reason=reason,
            human_verified=False,clinical_relevance='unknown',medical_outcome='unknown',confirmed_version_relation=None)
        entry['source_metadata']={s['chunk_id']:deepcopy(corpus[s['chunk_id']]['source']) for s in u['supports']}
        entry['corpus_refs']={s['chunk_id']:deepcopy(corpus[s['chunk_id']].get('_ref')) for s in u['supports']}
        found[u['unit_id']]=entry;docs[u['source']['document_id']]+=1
    for kind in order:
        candidates=[u for u in ranked if hints(u)[kind]]
        for u in candidates:
            before=len(found);add(u,'词面线索 '+kind+'；相关性待人工')
            if len(found)>before:break
    for u in ranked:add(u,'原词面分数补足；每篇最多3条')
    groups={name:defaultdict(list) for name in ('document','outcome_hint','version_hint','condition_hint','direction_hint')}
    for u in found.values():
        groups['document'][u['source']['document_id']].append(u['unit_id'])
        for group,kind in [('outcome_hint','outcome_measurement'),('version_hint','version_year'),('condition_hint','clinical_condition'),('direction_hint','negative_uncertain'),('direction_hint','positive_result')]:
            for marker in u['lexical_review_hints'][kind]:groups[group][marker].append(u['unit_id'])
    return dict(question_id=row['question_id'],dataset=row['dataset'],official_id=row['official_id'],question=row['question'],original_corpus_path=row['corpus_path'],
        original12_preserved=True,label_tier='review_candidates_not_gold',candidates=list(found.values()),groups={k:dict(v) for k,v in groups.items()},
        grouping_limit='Outcome/版本/条件/方向均为原句词面线索，不是已确认医学字段',human_verified=False)

def preselection(pools,corpus,*,write=True):
    rows=[r for r in pools if not r['case_only']];per_question=[];weights={}
    for ds in K.E.DATASETS:
        original=K.ROOT/next(r['corpus_path'] for r in rows if r['dataset']==ds)
        full={c['candidate_id']:c for c in K.read_rows(original)}
        index=A.LexicalIndex(full,[r['question'] for r in rows if r['dataset']==ds])
        weights[ds]=(index.n,{term:len(post) for term,post in index.post.items()},fingerprint(original));del full,index
    for row in rows:
        chosen,phases,ranked=replay_selection(row)
        if chosen!=row['model_unit_ids']:raise ValueError('Original12 reproduction mismatch: '+row['question_id'])
        n,dfs,_=weights[row['dataset']];recomputed=0
        for u in row['candidate_units']:
            score=sentence_score(row['question'],u['source']['quote'],n,dfs)
            if not isclose(score,u['score'],abs_tol=1e-10,rel_tol=1e-12):raise ValueError('Sentence score mismatch: '+u['unit_id'])
            recomputed+=1
        all_units=row['candidate_units'];selected=[u for u in all_units if u['unit_id'] in set(chosen)]
        cue_eligible=[u for u in ranked if hints(u)['negative_uncertain']];selected_negative=[u for u in selected if hints(u)['negative_uncertain']]
        docs=Counter(u['source']['document_id'] for u in selected)
        per_question.append(dict(question_id=row['question_id'],dataset=row['dataset'],official_id=row['official_id'],candidate_count=len(all_units),
            eligible_count=len(ranked),selected_count=len(selected),membership_candidates=dict(Counter(membership(u) for u in all_units)),
            membership_selected=dict(Counter(membership(u) for u in selected)),phase_counts=dict(Counter(phases.values())),
            history_seen_candidates=sum(historical_seen(u) for u in all_units),history_seen_selected=sum(historical_seen(u) for u in selected),
            exact_g2_extractor_candidates=sum(any(e.get('group')=='G2' and e['component']=='extractor' for e in u['origins']) for u in all_units),
            exact_g2_extractor_selected=sum(any(e.get('group')=='G2' and e['component']=='extractor' for e in u['origins']) for u in selected),
            candidate_documents=len({u['source']['document_id'] for u in all_units}),selected_documents=len(docs),selected_max_same_document=max(docs.values()),
            mean_candidate_chars=mean(len(u['source']['quote']) for u in all_units),mean_selected_chars=mean(len(u['source']['quote']) for u in selected),
            cue_candidates=len(cue_eligible),cue_selected=len(selected_negative),negative_cue_risk=bool(cue_eligible and not selected_negative),
            score_recomputed_count=recomputed,excluded_by_length=len(all_units)-len(ranked),selection_identical=True,
            lexical_strata={kind:dict(candidate=sum(bool(hints(u)[kind]) for u in ranked),selected=sum(bool(hints(u)[kind]) for u in selected)) for kind in PATTERNS}))
    summaries=[]
    for ds in [*K.E.DATASETS,'ALL']:
        qs=[r for r in per_question if r['dataset']==ds or ds=='ALL'];summary=dict(dataset=ds,questions=len(qs))
        for key in ['candidate_count','eligible_count','selected_count','history_seen_candidates','history_seen_selected','exact_g2_extractor_candidates','exact_g2_extractor_selected','excluded_by_length','score_recomputed_count']:
            summary[key]=sum(r[key] for r in qs)
        for key in ['membership_candidates','membership_selected','phase_counts']:
            c=Counter()
            for r in qs:c.update(r[key])
            summary[key]=dict(c)
        summary.update(negative_cue_risk=sum(r['negative_cue_risk'] for r in qs),fallback_exceeds_3_doc=sum(r['selected_max_same_document']>3 for r in qs),
            mean_selected_documents=mean(r['selected_documents'] for r in qs),median_selected_documents=median(r['selected_documents'] for r in qs),
            lexical_strata={kind:{k:sum(r['lexical_strata'][kind][k] for r in qs) for k in ('candidate','selected')} for kind in PATTERNS})
        summaries.append(summary)
    additions=[supplement(r,corpus,CFG['supplement_candidates_per_question']) for r in rows]
    if write:
        K.write_rows(RUN/'preselection_by_question.jsonl',per_question);K.write_rows(RUN/'supplementary_candidates.jsonl',additions)
        K.write_json(RUN/'preselection_stats.json',dict(denominator='题内Document+精确Quote去重；不同题重复出现分别计数',summaries=summaries,
            score_reproduction='全部stored_score与原式重算容差1e-10一致；原选择用stored_score逐项复现',corpus_files=[v[2] for v in weights.values()],
            original_source=fingerprint(Path(A.__file__)),supplement_total=sum(len(r['candidates']) for r in additions)))
    return rows,per_question,summaries,additions

def replay_claims():
    original=D.RUN/'gpu_smoke_01/model_calls.jsonl';rows=list(K.read_rows(original))
    fixed=json.loads((D.RUN/'qid3_fixed_input.json').read_text());corpus={r['candidate_id']:r for r in fixed['selected_chunks']}
    replay=[];accepted=[];tokenizer=S.tokenizer();prepared=[]
    for line,r in enumerate(rows,1):
        job=r['job']
        if job not in {'X0_claim','X1_claim'} and not job.startswith('X2_window_'):continue
        payload=json.loads(r['messages'][1]['content']);received=I.receive(r['raw']['text'],payload['source_spans'],corpus,r['raw']['finish_reason'])
        received.update(job=job,original_ref=dict(path=str(original.relative_to(K.ROOT)),line=line,row_sha256=K.E.digest(r)),
            input_tokens=r['input_tokens'],output_tokens=r['output_tokens'],historical_seconds=r['elapsed_seconds'],new_model_calls=0)
        replay.append(received)
        if job.startswith('X2_window_'):accepted.extend(received['accepted_claims'])
    accepted=list({c['claim_id']:c for c in accepted}.values());S.budget([s for c in accepted for s in c['source_spans']],tokenizer)
    request=I.judge_request(fixed,accepted);empty=I.judge_request(fixed,[])
    assert empty['status']=='no_valid_evidence' and empty['messages'] is None
    for w in fixed['windows']:
        spans=S.selected_sources(fixed,w['sentence_ids']);messages=I.builder_messages(spans,corpus)
        tokens=len(tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True))
        if tokens>16384:raise ValueError('Repaired Prompt exceeds declared16K input')
        prepared.append(dict(window_id=w['window_id'],messages=messages,input_tokens=tokens,model_executed=False))
    K.write_rows(RUN/'reparsed_claims.jsonl',replay);K.write_rows(RUN/'accepted_x2_claims.jsonl',accepted)
    K.write_rows(RUN/'prepared_builder_inputs.jsonl',prepared)
    K.write_json(RUN/'repaired_j2_request.json',dict(cpu_prepared_only=True,judge_executed=False,**request))
    K.write_json(RUN/'empty_j2_check.json',empty)
    target=[];retained={s['span_id'] for c in accepted for s in c['source_spans']}
    for index,span in fixed['span_registry'].items():
        if any(x in span['quote'] for x in ['more than twice as likely','No significant treatment effects','Donepezil did not improve memory']):
            target.append(dict(sentence_id=int(index),**span,retained=span['span_id'] in retained,label_tier='diagnostic_sentence_not_gold'))
    K.write_json(RUN/'repair_summary.json',dict(new_gpu_calls=0,new_api_calls=0,x2_accepted=len(accepted),
        x2_documents=sorted({s['document_id'] for c in accepted for s in c['source_spans']}),
        accepted_quote_tokens=S.quote_tokens([s for c in accepted for s in c['source_spans']],tokenizer),
        empty_j2_status=empty['status'],fresh_metadata_documents=[d['document_id'] for d in request['payload']['SOURCE_METADATA']['documents']] if request['payload'] else [],
        historical_calls=len(rows),historical_input_tokens=sum(r['input_tokens'] for r in rows),historical_output_tokens=sum(r['output_tokens'] for r in rows),
        historical_generation_seconds=sum(r['elapsed_seconds'] for r in rows),diagnostic_sentences=target,
        schema_only_not_medical_gold=True,medical_accuracy=None,medical_relation_f1=None,gold_evidence_recall=None,
        schema_sha256=fingerprint(I.SCHEMA_PATH)['sha256'],prepared_prompt_max_tokens=max(r['input_tokens'] for r in prepared),
        future_prompt_gpu_verified=False,structured_decoding='未实现/未验证；当前为共享Schema提示＋CPU逐条校验，未安装新增库'))
    return replay,accepted

def review_view(additions):
    """独立阅读副本加原12/补充标记；原网页、bundle、模板及人工文件不动。"""
    P=import_module('experiments.02_research.12_multispan_review_pilot.prepare')
    package=D.RUN/'annotation/review_pilot';bundle=json.loads((package/'bundle.json').read_text())
    corpus={r['candidate_id']:r for r in K.read_rows(package/'corpus.jsonl')}
    wanted={r['question_id']:{u['unit_id'] for u in r['candidates']} for r in additions}
    for case in bundle['cases']:
        for unit in case['candidates']:unit['supplementary_review_candidate']=unit['unit_id'] in wanted.get(case['question_id'],set())
    template=Path(P.__file__).with_name('workbench.html').read_text()
    old="el('h3',u.unit_id,card);";assert old in template
    template=template.replace(old,old+"el('p','原12句：'+(u.was_in_original_12?'是':'否')+'；本轮补充审核候选：'+(u.supplementary_review_candidate?'是':'否'),card,'notice');",1)
    template=template.replace("const cacheKey='mcr-review-'","const cacheKey='mcr-preselection-review-'",1)
    for key,value in [('__BUNDLE__',{**bundle,'chunks':corpus}),('__TEMPLATES__',list(K.read_rows(package/'human_review_template.jsonl'))),('__REFERENCES__',json.loads((package/'reference_answers.json').read_text()))]:
        template=template.replace(key,P.safe_json(value))
    (RUN/'review_preselection_view.html').write_text(template)

def table(headers,rows):
    cell=lambda v:str(v).replace('|','／').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|',*['| '+' | '.join(cell(x) for x in r)+' |' for r in rows]])

def reports():
    stats=json.loads((RUN/'preselection_stats.json').read_text());summaries=stats['summaries'];all_=summaries[-1]
    replay=list(K.read_rows(RUN/'reparsed_claims.jsonl'));summary=json.loads((RUN/'repair_summary.json').read_text());accepted=list(K.read_rows(RUN/'accepted_x2_claims.jsonl'))
    report=K.ROOT/'reports';base=str(RUN.relative_to(K.ROOT));rel='../'+base
    source='../experiments/02_research/11_medical_evidence_state/prepare.py'
    audit=['# 12句预选机制：源码与实际统计',
        '本次仅CPU复算。原72题、原12句、822条Silver、G2与Evidence State不变；补充候选不是Gold。计数单位是“题内去重句”，同句跨题出现分别计数。',
        '**这里检查的是离线Silver预标注的12句截取，不是正式QA中的SetR/Extractor。** 它会影响标注候选覆盖，但这些比例不能直接当作G1/G2/G3答错的原因或模型偏好。',
        table(['源码','具体逻辑'],[[f'[words / STOP]({source}:19)','英文小写分词；not、no、higher、lower、guideline等在停用词中'],
          [f'[LexicalIndex]({source}:23)','全库Chunk词面BM25用于Pool B找块；不是BGE分数'],
          [f'[prepare，Pool A/B]({source}:99)','A：G1/G2/G3所有历史召回及可见证据并集；B：全库Top12块＋发布方关联来源内Top12块'],
          [f'[add]({source}:117)','同文献＋逐字相同Quote合并，保留多处supports与进入路径；不同文献不合并'],
          [f'[prepare，选12句]({source}:131)','30—3500字符过滤、分数降序/Unit ID升序；B/A/B/A通道，再无文献上限回填']]),
        '## 实际打分与截断',
        '`块BM25 = Σ log(1+(N-df+0.5)/(df+0.5)) × tf×2.2 / (tf+1.2×(0.25+0.75×L/avgL))`。N是Chunk总数；df是含词Chunk数；k1=1.2、b=0.75。Pool B两份Top12取并集，不是24个互不相同文段。',
        '`句分数 = Σ[t属于原题词集合∩原句词集合] log(1+N/(1+df(t)))`。每个重叠词只记一次，无句子TF、长度归一化、时间/版本/PICO/方向加分。此score不是历史Retriever分数，也不是SetR排名。',
        'B/A/B/A每遍扫描同一降序列表；加入后“当前总数能被3整除”即结束该遍，因此只在正常足额时近似各3句，并非严格3:3:3:3配额。A通道仅接历史Extractor/Judge/Reasoner见过的精确原句，范围小于整个Pool A；共同属于A/B的句也可先在B通道入选。同篇上限3只作用于四遍扫描，fallback不再检查，最后chosen[:12]。没有随机抽样；配置seed没有参与这里。',
        '例如B第一遍只找到2句，A第一遍只加1句就达到总数3并结束；并不是A再固定加3句。',
        '源码的set词集合求和顺序未固定，重新运行可能有浮点末位差异；本次分数按原式在1e-10容差内逐条检查，选句使用保存的原score，72题顺序全部精确复现。没有重跑全库找候选。',
        '## Pool贡献（互斥统计）',table(['数据集','候选A独有','候选AB','候选B独有','12句A独有','12句AB','12句B独有','选句合计'],[
            [r['dataset'],*[r['membership_candidates'].get(k,0) for k in ['A_only','AB','B_only']],*[r['membership_selected'].get(k,0) for k in ['A_only','AB','B_only']],r['selected_count']] for r in summaries]),
        table(['来源分区','候选数','入选数','该区入选率','占全部入选'],[[k,all_['membership_candidates'].get(k,0),all_['membership_selected'].get(k,0),f"{100*all_['membership_selected'].get(k,0)/all_['membership_candidates'][k]:.2f}%",f"{100*all_['membership_selected'].get(k,0)/all_['selected_count']:.2f}%"] for k in ['A_only','AB','B_only']]),
        table(['成员口径（AB各自包含）','候选数','入选数','占864句'],[[label,all_['membership_candidates'].get(key,0)+all_['membership_candidates']['AB'],all_['membership_selected'].get(key,0)+all_['membership_selected']['AB'],f"{100*(all_['membership_selected'].get(key,0)+all_['membership_selected']['AB'])/all_['selected_count']:.2f}%"] for label,key in [('Pool A','A_only'),('Pool B','B_only')]]),
        'AB只计一次，不能将A/B成员比例直接相加。Pool B的reference_document_search用到了离线发布方关联文献名单；这是人工候选发现辅助，不是盲检索效果或Gold证据。没有使用标准答案改写原句。',
        table(['数据集','总候选句','长度合格','被长度过滤','最后入选'],[[r['dataset'],r['candidate_count'],r['eligible_count'],r['excluded_by_length'],r['selected_count']] for r in summaries]),
        '## 历史路径与集中度',table(['数据集','历史可见句 候选→入选','G2提取句 候选→入选','入选平均文献数','同篇>3题数','fallback入选'],[[r['dataset'],f"{r['history_seen_candidates']}→{r['history_seen_selected']}",f"{r['exact_g2_extractor_candidates']}→{r['exact_g2_extractor_selected']}",f"{r['mean_selected_documents']:.2f}",r['fallback_exceeds_3_doc'],r['phase_counts'].get('fallback',0)] for r in summaries]),
        table(['实际加入通道（不等于Pool互斥分区）','B第一遍','A第一遍','B第二遍','A第二遍','回填'],[[r['dataset'],*[r['phase_counts'].get(k,0) for k in ['B1','A2','B3','A4','fallback']]] for r in summaries]),
        '有明确的历史已提取/已见原句优先通道，但没有直接按历史Retriever rank、score或SetR顺序加分。高原题词面重叠句和关联文献进入B池更有机会；同篇限制回填时放松。上述比例受分数、来源和资格同时影响，不能解释成模型自身偏好。',
        f"历史可见原句入选率为{100*all_['history_seen_selected']/all_['history_seen_candidates']:.2f}%，其他候选为{100*(all_['selected_count']-all_['history_seen_selected'])/(all_['candidate_count']-all_['history_seen_candidates']):.2f}%。这是本预选程序的分布，不是模型偏好或因果效应。",
        '## 41题风险怎样得来',table(['数据集','存在但12句无否定/不确定词面的题数','全部题数'],[[r['dataset'],r['negative_cue_risk'],r['questions']] for r in summaries]),
        '仅在30—3500字符候选上，用`no significant|not significant|did not|does not|insufficient|uncertain|inconclusive|no evidence`（忽略大小写）找词面命中；题内有命中、已选句零命中就计一题。没有医学相关性、Outcome或比较条件判断。',
        '确实包含不能直接当反方结果的文本：Health118“Can dupixent treat eczema?”中，unit:978121d72f8486139da70afb与unit:bf29e386f8a854c95d23e09c命中公司“uncertainty of market acceptance and commercial success”风险声明；这是商业免责声明线索，不是湿疹治疗无效结论。41不是41道真实反方证据遗漏题。',
        '## 分层词面保留（仅代理，非医学Recall）',table(['数据集','线索','候选','入选','该类入选率'],[[r['dataset'],kind,r['lexical_strata'][kind]['candidate'],r['lexical_strata'][kind]['selected'],f"{100*r['lexical_strata'][kind]['selected']/max(1,r['lexical_strata'][kind]['candidate']):.2f}%"] for r in summaries[:-1] for kind in ['negative_uncertain','version_year','clinical_condition','outcome_measurement']]),
        '没有硬编码偏爱某个文献ID，但Pool B的关联来源搜索和fallback会造成集中。机制没有覆盖版本变化、临床条件或多研究结论的保障：TempoMed可能按相同词面只留一类条件；Health可能混预防/治疗或声明；Med可能混自报/客观量表。能确认的是结构性盲点，是否“系统性忽略”及临床比例仍缺人工标签，记NA。年份命中可能只是参考文献，不自动代表指南更新。',
        '## 独立补充审核列表',f'[{base}/supplementary_candidates.jsonl]({rel}/supplementary_candidates.jsonl)：72题、{stats["supplement_total"]}条原12之外候选，按文献及Outcome/版本/条件/方向词面线索组织。每条保留全部supports、原score、原候选排序、进入Pool路径、原文与来源；每篇最多3条，先每类一条，再按原分数补足到最多12。无相关性Gold、无新增Qwen标注，不替换原12。',
        f'逐题统计：[{base}/preselection_by_question.jsonl]({rel}/preselection_by_question.jsonl)。只读复算命令：`artifacts/envs/inference/bin/python experiments/02_research/13_preselection_x2_repair/audit.py --check`；写入新结果可加`--out artifacts/runs/02_research/13_preselection_x2_repair/recheck_01`，已有目录拒绝覆盖。']
    (report/'preselection_mechanism_audit.md').write_text('\n\n'.join(audit)+'\n')
    interface=['# Claim接口：Schema、Prompt与实际错误',
        '只重解析旧11次调用，未调用模型。旧Prompt/Parser/Validator和完整原始输出均保留，修复放独立13目录。程序通过只确认格式和原文位置，不确认医学语义。',
        table(['层','实际材料','发现'],[
            ['旧Prompt','12_multispan_review_pilot/smoke.py:24—25','一句话说各字段都是value/anchors对象，随后又裸列direction/statistics枚举；没有完整嵌套示例、没有Schema约束解码'],
            ['旧原始Parser','smoke.py:60—84','要求4个Claim键、11个fields、每个字段对象、scope三个键，任一错误整窗口抛异常'],
            ['旧存储Schema','12目录multispan_claim.schema.json','描述转换后的Claim，而非模型原始输出；field_provenance、finding、document_scope嵌套约束不完整'],
            ['真实来源Validator','12目录domain.py:validate_claim','逐字Quote/偏移、字段出处、同篇范围、未知与数字检查，不等于医学正确性'],
            ['新共享原始Schema','13目录claim_output.schema.json','Prompt与逐条Schema验证读取同一份定义；完整嵌套类型/必需键/枚举/ID与引用结构'],
            ['推理后端','src/medical_conflict_rag/generation.py:80','本地Transformers generate；当前未接入稳定Schema约束解码，也无相关已安装库；不把response_format直接塞进generate']]),
        '为什么direction变成字符串：不能得知模型内部原因。可确认Prompt的字段对象要求与枚举简写有歧义，输出确实违反Parser；不是JSON传输改写。新Prompt明确direction/statistical_status也必须是对象，且“上下文字段逐字复制”和“方向/显著性枚举＋原句依据”分开说。示例由同一Schema生成并自检，使用本次已有Span，所有未知项显式null/unknown；未新增医疗事实。',
        '## Expected → Raw → Error',table(['调用','模型原始候选数','通过Schema','通过原文出处','最终接收','逐条错误'],[[r['job'],r['proposed_count'] if r['proposed_count'] is not None else 'NA（JSON不合法）',r['schema_pass'],r['source_pass'],len(r['accepted_claims']),'; '.join(dict.fromkeys(e['code']+': '+e['detail'][:100] for c in r['claim_checks'] for e in c['errors'])) or '; '.join(e['detail'] for e in r['errors'])] for r in replay]),
        '错误分类按顺序检查：未过Schema的条目不猜测后续医学依据。unknown_span_id/anchor_outside_claim_sources是引用不一致；quote_not_verbatim是引文不符；value_not_in_anchor是字段取值不在所指原句中。某些锚点ID在窗口内，但没有列入该Claim的source_span_ids，仍必须拒收，不能猜测补上。',
        f'完整逐条错误和原调用行Hash：[{base}/reparsed_claims.jsonl]({rel}/reparsed_claims.jsonl)。4个窗口的完整原始文本在旧`gpu_smoke_01/model_calls.jsonl`第4—7行；X0/X1 Builder在第1/3行。没有修原JSON或重写模型原文。',
        '## 不能放宽的检查',table(['检查','处理'],[['不存在/未提供的ID、跨文献合并','拒收对应Claim，不找近似ID、不自动补来源'],['Quote/字符位置不符、引文多次出现无法定位','拒收；后者需要更长唯一引文，不猜位置'],['字段无引用或取值不在引用中','拒收；不自动把unsupported字段改成已支持字段或静默置空'],['重复Span/锚点/同一Claim','重复来源拒收，精确重复Claim保留一份并记录；同原句不同命题允许多条'],['未知字段','模型显式null/unknown可接受；不要求填满PICO'],['不同研究/亚组/Outcome','同篇仍标needs_review；程序不自动判医学可比或冲突']]),
        '新接收器按Claim隔离错误，保留每条失败路径。共享Schema只约束输出结构，医学字段仍逐字查原文；当前使用小型本地Schema子集校验器，不宣称是完整JSON Schema实现。请求未实现的结构化解码会显式报错，不静默当作已启用。',
        '## J2依赖',table(['输入','修复后'],[['0条有效Claim','返回no_valid_evidence；messages/payload为空，不调用Judge，不继承任何历史来源'],['有有效Claim','仅从当前Claim实际引用的固定Selected Chunks重建Document/Chunk来源；旧来源中无关条目不会混入'],['旧J2输出','保留不改，明确仍属于空证据、不适用的历史对照']])]
    (report/'claim_schema_interface_audit.md').write_text('\n\n'.join(interface)+'\n')
    repaired=['# X2修复结果：历史输出CPU回放',
        '**新模型调用0次。** “修复后接收”指用新接口重解析旧输出；不是新Prompt已生成成功，更不是医学Claim准确率。原X0/X1/X2/J2输出与旧成绩保持不变。',
        table(['调用','可解析候选','格式通过','出处通过','字段支持通过','接收'],[[r['job'],r['proposed_count'] if r['proposed_count'] is not None else 'NA',r['schema_pass'],r['source_pass'],r['fields_pass'],len(r['accepted_claims'])] for r in replay]),
        '各列按顺序检查。格式不通过时，后面的0表示未进入检查，不表示已证明其全部内容不真实。JSON不合法时不猜测其中有几条Claim，也不自动修复。',
        '6次Builder中有1次JSON不合法，候选数NA；其余5次共11条可解析候选：7条格式拒收，2条引用范围不一致，1条字段缺少原句支持，1条接收。这里的“字段缺支持”是程序逐字出处检查，不能当作全部医学幻觉数量。',
        table(['关键检查','结果'],[['X2原先→CPU逐条接收','0→'+str(summary['x2_accepted'])+'条；仅Silver，human_verified=false'],['来自哪些研究',','.join(summary['x2_documents'])],['引用token',summary['accepted_quote_tokens']],['两篇相关结果是否都保留','没有。仅一篇，且接收Claim测量是SRT；不是题目所问患者自报结果的完整证据'],['跨研究合并/Outcome混淆','已接收项同篇来源检查通过；Outcome可比性、同亚组与医学原子性仍需人工确认，不计算准确率'],['J2空集合','no_valid_evidence，不生成请求'],['J2当前来源',','.join(summary['fresh_metadata_documents'])+'；仅CPU准备，未请求模型'],['新Prompt','4窗口输入已测长，最大'+str(summary['prepared_prompt_max_tokens'])+' token；生成稳定性尚未GPU验证']]),
        '## 被整窗口连带丢弃的原始候选',
        '以下命题现在能独立通过程序检查，但不能据此认定它足以回答qid3。它写的是客观SRT量表，题目问患者自报记忆变化；是否有辅助价值、能否与另一研究比较，仍待人工。']
    for c in accepted:
        repaired.extend([c['atomic_proposition'],table(['字段','原始候选值'],list(c['context'].items())+list(c['finding'].items())+[['outcome_measurement',c['outcome_measurement']]])])
        repaired.extend(['> '+s['quote']+'\n\n`'+s['chunk_id']+'` '+str(s['span']) for s in c['source_spans']])
    repaired.extend(['## 原诊断结果句是否留下（仅精确原句保留，不是Gold Recall）',table(['原句编号','文献','原句','本轮接收Claim是否引用'],[[s['sentence_id'],s['document_id'],s['quote'],s['retained']] for s in summary['diagnostic_sentences']]),
        '## 已有推理成本，非本轮新增',table(['原调用','输入token','输出token','生成秒'],[[r['job'],r['input_tokens'],r['output_tokens'],round(r['elapsed_seconds'],3)] for r in K.read_rows(D.RUN/'gpu_smoke_01/model_calls.jsonl')]),
        f'旧完整11次合计输入{summary["historical_input_tokens"]}、输出{summary["historical_output_tokens"]} token、生成{summary["historical_generation_seconds"]:.2f}秒。修复只CPU回放；未重做选择器或Judge，未计算新QA成绩。',
        '## 下一步', '先在人工网页检查SRT与患者自报的测量区别、另一篇未留下的结果、同篇多段是否同研究。新Prompt已对齐Schema，但CPU回放无法证明生成稳定性提高；若后续需固定4窗口有限GPU对照，另按明确数据/卡/预算申请。暂不X3、训练或在线多轮。医学Claim准确率、关键证据Recall、Relation F1仍为NA。'])
    tests=RUN/'unit_tests.log'
    if tests.exists():
        match=re.search(r'Ran (\d+) tests',tests.read_text())
        if match and tests.read_text().rstrip().endswith('OK'):repaired.extend(['## CPU回归检查',match[1]+'项通过；包含真实旧输出逐条回放、原12句顺序、J2空集合/当前来源、重复/跨文献/未知ID、引文和字段依据、人工网页导出流程。没有把模拟后端测试当成模型成绩。'])
    (report/'x2_repair_results.md').write_text('\n\n'.join(repaired)+'\n')
    guidance=['# 人工审核：怎样查看原12句之外的候选',
        '原审核网页和既有人工记录不改。审核的是“文献是否支持这些医学条件和关系”，不只是凭常识重答题目。拿不准就保留未知。',
        table(['材料','怎么用'],[[f'[原审核网页](../{D.CFG["run"]}/annotation/review_pilot/index.html)','12题＋3个开发案例；默认隐藏参考'],
            [f'[增加标记的独立阅读副本]({rel}/review_preselection_view.html)','下载Windows用Chrome打开。每条新增“原12句：是/否”和“本轮补充审核候选：是/否”；原文件不动，缓存与原网页分开，导出仍兼容原检查工具'],
            [f'[72题补充列表]({rel}/supplementary_candidates.jsonl)','搜索question_id、官方题号、Document ID或Quote；保留完整出处和进入Pool路径。新增列表覆盖72题，现有网页仍只有原15页，不假装其余题已进网页']]),
        '1. 选题后展开“其余候选”，按文献ID或原句关键短语搜索。前面优先显示的10句不是原12句本身；阅读副本的“原12句”标记才对应旧预选身份。\n2. 展开完整Chunk和Span，确认原句前后的研究对象、比较组、测量方法。不要把年份当版本更新，也不要把商业免责声明里的uncertainty当临床无效。\n3. qid3重点区分患者自报与SRT客观量表；“无显著差异”不等于证明无效。接收的1条Claim只说明出处/格式通过，不能当反方Gold。\n4. 同一句可以拆多个Outcome；同篇多段仍可能不同研究/亚组，确认后再组合，不能跨论文拼成一个原子Claim。\n5. 填相关性、PICO、测量、方向、关系、充分性；勾已审核。完成初步原文检查后再打开参考区。\n6. 导出JSONL保存，传回Linux，用原review_pilot/validate_reviews.py检查，再合并；不覆盖原模板或旧导出。副本保留原bundle身份，人工提交不自动升级Gold。',
        '补充列表中只有部分题在当前15页网页内；其他题先在VS Code查看逐题JSONL，后续可单独扩包。不要将网页未收录解释成语料不存在。完整性不能只凭这批有限候选确认，证据不齐保持incomplete/unknown。',
        'Pool A汇总了三组的历史轮次，Pool B还包含离线关联来源搜索。此列表只给人工发现遗漏，不能直接当作旧轮已见证据或回填原模型输入。正式Benchmark题面、参考答案与这里的审核Gold只用于评估/开发诊断，不进入训练或挑选checkpoint。']
    (report/'human_annotation_guidance.md').write_text('\n\n'.join(guidance)+'\n')

def run():
    RUN.mkdir(parents=True,exist_ok=False)
    pools=list(K.read_rows(D.SOURCE/'candidate_pools.jsonl'));corpus={r['candidate_id']:r for r in K.read_rows(D.SOURCE/'corpus_subset.jsonl')}
    rows,questions,summary,additions=preselection(pools,corpus)
    replay,accepted=replay_claims();review_view(additions);reports()
    old=json.loads((D.SOURCE/'delivery_manifest.json').read_text())
    for f in old['files']+old['code_files']:
        assert hashlib.sha256((K.ROOT/f['path']).read_bytes()).hexdigest()==f['sha256'],f['path']
    baseline=json.loads((D.RUN/'gpu_smoke_01/completion_manifest.json').read_text())
    for f in baseline['files']:
        assert hashlib.sha256((K.ROOT/f['path']).read_bytes()).hexdigest()==f['sha256'],f['path']
    K.write_json(RUN/'checks.json',dict(old72_files=len(old['files']),old72_code=len(old['code_files']),previous_pilot_files=len(baseline['files']),
        old12_reproduced=len(questions),scores_verified=sum(r['score_recomputed_count'] for r in questions),
        x2_accepted=len(accepted),new_gpu_calls=0,api=False,training=False,human_gold_created=0))
    print('CPU audit/repair complete:',len(questions),'questions;',len(accepted),'independently accepted X2 Claim; GPU/API0')

def check():
    pools=list(K.read_rows(D.SOURCE/'candidate_pools.jsonl'));corpus={r['candidate_id']:r for r in K.read_rows(D.SOURCE/'corpus_subset.jsonl')}
    _,questions,summaries,additions=preselection(pools,corpus,write=False)
    assert questions==list(K.read_rows(RUN/'preselection_by_question.jsonl'))
    assert summaries==json.loads((RUN/'preselection_stats.json').read_text())['summaries']
    assert additions==list(K.read_rows(RUN/'supplementary_candidates.jsonl'))
    for c in K.read_rows(RUN/'accepted_x2_claims.jsonl'):D.validate_claim(c,corpus)
    old=json.loads((D.SOURCE/'delivery_manifest.json').read_text())
    old_pilot=json.loads((D.RUN/'gpu_smoke_01/completion_manifest.json').read_text())
    old_cpu=json.loads((D.RUN/'delivery_manifest.json').read_text())
    manual=[f for f in old_cpu['files'] if f['path'].startswith(D.CFG['run']+'/')]
    for f in old['files']+old['code_files']+old_pilot['files']+manual:
        assert hashlib.sha256((K.ROOT/f['path']).read_bytes()).hexdigest()==f['sha256'],f['path']
    print('PASS:72 original12 sequences /32781 exact scores /supplement list reproduced; '+str(len(manual))+' previous CPU/manual files unchanged; read only, GPU/API0')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group();g.add_argument('--reports-only',action='store_true');g.add_argument('--check',action='store_true');p.add_argument('--out',type=Path);args=p.parse_args()
    if args.out:
        target=(K.ROOT/args.out).resolve();target.relative_to(K.ROOT/'artifacts/runs/02_research/13_preselection_x2_repair');RUN=target
    check() if args.check else reports() if args.reports_only else run()
