"""Claim Builder、保守关系分析、跨轮状态与下一轮Query预览；CPU旁路。"""
from __future__ import annotations
from copy import deepcopy
from . import core as K


def requirements_from_question(question,parsed=None):
    K.clean_input(parsed or {})
    values=(parsed or {}).get('requirements',{})
    rows=[]
    for slot,value in values.items():
        if value is None:continue
        if not isinstance(value,str) or value not in question:raise ValueError('Requirement has no question source')
        rows.append(dict(requirement_id='req:'+K.E.digest([slot,value])[:16],slot=slot,description=value,
            origin='question_only',status='unresolved',candidate_claim_ids=[],supporting_claim_ids=[],verification='semantic_review_needed'))
    if not rows:rows=[dict(requirement_id='req:clinical_answer',slot='clinical_answer',description='原问题所要求的医疗比较与条件仍需逐项确认',
        origin='question_only_unknown_slots',status='unknown',candidate_claim_ids=[],supporting_claim_ids=[],verification='semantic_review_needed')]
    return rows


class ClaimBuilder:
    def __init__(self,corpus):self.corpus=corpus
    def build(self,sources,*,question_id,origin,semantic_by_source=None):
        result={}
        for source in sources:
            # 一个位置可显式传入多个医学Claim；CPU默认不凭标点猜多个医学命题。
            key=K.E.digest(source);semantics=(semantic_by_source or {}).get(key,[None])
            for semantic in semantics:
                claim=K.make_claim(source,self.corpus,question_id=question_id,origin=origin,semantic=semantic)
                previous=result.get(claim['claim_id'])
                if previous:
                    if source not in previous['supports']:previous['supports'].append(deepcopy(source))
                else:result[claim['claim_id']]=claim
        return list(result.values())


class ConflictAnalyzer:
    """当前仅CPU保守候选；以后模型回调只接净化后的已接受字段，不接被拒收的原建议。"""
    @staticmethod
    def input_view(claim):
        K.clean_input(claim)
        return deepcopy({k:claim[k] for k in ('claim_id','source','supports','claim_kind','context','finding','verification')})
    def analyze(self,requirements,claims,source_metadata=None):
        K.clean_input(requirements);K.clean_input(source_metadata or {})
        visible=[self.input_view(c) for c in claims[-48:]]
        return K.candidate_relations(visible,limit=12)


class StateManager:
    def __init__(self,run_id,query_id,question,requirements,mode,corpus):
        if mode not in {'historical_observed','enriched_analytical'}:raise ValueError('Unknown replay mode')
        K.clean_input(requirements)
        self.run_id,self.query_id,self.question,self.mode,self.corpus=run_id,query_id,question,mode,corpus
        for req in requirements:
            if req['origin']=='question_only' and req['description'] not in question:raise ValueError('Requirement is not from this question')
            if req['status'] not in {'unknown','unresolved','mentioned_needs_review'}:raise ValueError('Automatic initial requirements cannot claim verified support')
        self.claims={};self.relations={};self.events=[];self.last=None;self.requirements=deepcopy(requirements)
    def ingest(self,round_number,claims,relations,*,visible_chunk_ids,allowed_sources,trace_complete=True):
        if round_number != (self.last['round']+1 if self.last else 1):raise ValueError('Non-contiguous replay round')
        allowed={(s['document_id'],s['chunk_id'],tuple(s['span']),s['quote']) for s in allowed_sources}
        old=set(self.claims);previous_visible=set(self.last['visible_claim_ids']) if self.last else set()
        visible=set();changed=[]
        # 先完整检查，再提交状态；坏输入不能留下半次更新。
        for claim in claims:
            K.validate_claim(claim,self.corpus)
            if claim['question_id']!=self.query_id:raise ValueError('Cross-query state contamination')
            for source in claim['supports']:
                key=(source['document_id'],source['chunk_id'],tuple(source['span']),source['quote'])
                if source['chunk_id'] not in visible_chunk_ids or key not in allowed:raise ValueError('Future or offline-pool evidence entered replay')
        prospective=set(self.claims)|{c['claim_id'] for c in claims}
        for relation in relations:
            if not set(relation['claim_ids'])<=prospective:raise ValueError('Relation refers to future/missing Claim')
            K.C.validate_schema(relation,K.schemas()['conflict_relation'])
            if relation.get('human_verified') is not False:raise ValueError('Automatic relation cannot grant human verification')
        for claim in claims:
            K.validate_claim(claim,self.corpus)
            if claim['question_id']!=self.query_id:raise ValueError('Cross-query state contamination')
            for source in claim['supports']:
                key=(source['document_id'],source['chunk_id'],tuple(source['span']),source['quote'])
                if source['chunk_id'] not in visible_chunk_ids or key not in allowed:raise ValueError('Future or offline-pool evidence entered replay')
            cid=claim['claim_id'];visible.add(cid)
            if cid not in self.claims:
                self.claims[cid]={**deepcopy(claim),'first_seen_round':round_number}
            else:
                for source in claim['supports']:
                    if source not in self.claims[cid]['supports']:self.claims[cid]['supports'].append(deepcopy(source))
            self.claims[cid]['last_visible_round']=round_number
        for relation in relations:
            if not set(relation['claim_ids']) <= set(self.claims):raise ValueError('Relation refers to future/missing Claim')
            if relation.get('human_verified') is not False:raise ValueError('Automatic relation cannot grant human verification')
            rid=relation['relation_id']
            if rid not in self.relations:self.relations[rid]={**deepcopy(relation),'first_seen_round':round_number}
        for req in self.requirements:
            # 字面出现只算候选提及，不冒充医学支持或充分。
            req['candidate_claim_ids']=[cid for cid,c in self.claims.items() if req['description'].casefold() in c['source']['quote'].casefold()]
            if req['candidate_claim_ids']:req['status']='mentioned_needs_review'
        before=dict(schema_version='mcr_evidence_state_v1',run_id=self.run_id,query_id=self.query_id,round=round_number,mode=self.mode,
            requirements=deepcopy(self.requirements),claim_ids=sorted(self.claims),relation_ids=sorted(self.relations),
            visible_claim_ids=sorted(visible),unresolved_requirements=[r['requirement_id'] for r in self.requirements],
            unresolved_relation_ids=[rid for rid,r in self.relations.items() if r['relation_type'] not in {'unrelated','supports'} or r['verification']!='human_verified'],
            judge_decision=None,trace_complete=trace_complete,clinical_completeness='unknown',
            new_claim_ids=sorted(set(self.claims)-old),evidence_not_preserved_in_current_view=sorted(previous_visible-visible),
            posthoc_enrichment=self.mode=='enriched_analytical')
        K.C.validate_schema(before,K.schemas()['evidence_state']);self.last=deepcopy(before)
        return deepcopy(before)
    def attach_historical_judge(self,decision):
        if self.last is None:raise ValueError('State must be built before historical Judge')
        K.clean_input(decision)
        if set(decision)!={'sufficient','gap_items'} or decision['sufficient'] not in (True,False,None):raise ValueError('Historical Judge schema')
        after=deepcopy(self.last);after['judge_decision']=deepcopy(decision)
        self.last=deepcopy(after);self.events.append(deepcopy(after));return after

    def judge_input_view(self):
        """必须在本轮Judge之前取版本化视图，不能直接读回放结束后的Claim总表。"""
        if self.last is None or self.last['judge_decision'] is not None:
            raise ValueError('Judge input view must be captured before current Judge')
        value=dict(question=self.question,evidence_state=deepcopy(self.last),
            claims=[ConflictAnalyzer.input_view(c) for c in self.claims.values()],
            relations=[deepcopy(r) for r in self.relations.values()],
            online_enabled=False,input_scope='current_and_past_evidence_only')
        K.clean_input(value);return value


def build_next_query(original_question,judge_gap,evidence_state,*,max_chars=12000):
    """仅预览；Q0沿用完整Gap，Q1再附原题有依据且待确认的条件。绝不调用检索器。"""
    K.clean_input(judge_gap);K.clean_input(evidence_state)
    if evidence_state['query_id'] is None or len(original_question)>max_chars:raise ValueError('Original question exceeds preview budget; no truncation')
    text=original_question;used=[];omitted=[]
    for i,gap in enumerate(judge_gap or []):
        if set(gap)!={'category','target','slot','description'} or any(not isinstance(v,str) for v in gap.values()):raise ValueError('Gap schema')
        addition='\n\nMissing information:\nTarget: '+gap['target']+'\nSlot: '+gap['slot']+'\nRequirement: '+gap['description']
        if len(text)+len(addition)<=max_chars:text+=addition;used.append('judge_gap:'+str(i))
        else:omitted.append('judge_gap:'+str(i))
    q0=text
    for req in evidence_state['requirements']:
        if req['status']=='supported':continue
        value=req['description']
        if value not in original_question:continue # 不把未知/自动医学解释变成检索事实。
        addition='\n\nPreserve this question constraint while resolving the missing evidence:\n'+value
        if len(text)+len(addition)<=max_chars:text+=addition;used.append('requirement:'+req['requirement_id'])
        else:omitted.append('requirement:'+req['requirement_id'])
    return dict(q0_preview=q0,q1_preview=text,used_fields=used,omitted_fields=omitted,max_chars=max_chars,
                online_enabled=False,retriever_called=False,original_question_preserved=text.startswith(original_question))
