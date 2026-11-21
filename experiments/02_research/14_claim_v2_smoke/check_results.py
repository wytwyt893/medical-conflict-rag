#!/usr/bin/env python3
"""仅推理结束后运行：旧版对照、诊断原句与当前Claim来源；不加载模型。"""
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
R = import_module('experiments.02_research.14_claim_v2_smoke.run')
I, D, S, K = R.I, R.D, R.S, R.K


def measurement_mentions(text):
    """仅离线词面提示，不能据此判定Outcome或方向医学正确。"""
    text = text.lower()
    found = []
    if re.search(r'patient[- ]reported|self[- ]report|patient.{0,45}(?:report|impression)', text):
        found.append('patient_reported')
    if re.search(r'clinician.{0,45}(?:report|impression|assess|evaluat)', text):
        found.append('clinician_reported')
    if re.search(r'\bsrt\b|selective reminding test', text):
        found.append('srt_objective')
    return found


def unique_claims(rows):
    claims, occurrences = {}, {}
    for row in rows:
        for claim in row['validation']['accepted_claims']:
            cid = claim['claim_id']
            if cid in claims and claims[cid] != claim:
                raise I.IdentityError('Conflicting accepted Claim ID; no silent merge')
            claims[cid] = claim
            occurrences.setdefault(cid,[]).append(row['job'])
    # 只去除完全相同ID，不擅自把语义相近Claim合并。
    return list(claims.values()), occurrences


def verify_current_judge(data, claims, request):
    if not claims:
        if request['status'] != 'no_valid_evidence' or request['payload'] is not None:
            raise I.IdentityError('Empty claims must not carry stale evidence')
        return
    expected_docs = {s['document_id'] for c in claims for s in c['source_spans']}
    expected_chunks = {s['chunk_id'] for c in claims for s in c['source_spans']}
    metadata = request['payload']['SOURCE_METADATA']
    if {d['document_id'] for d in metadata['documents']} != expected_docs:
        raise I.IdentityError('Judge source document mismatch')
    if {c['candidate_id'] for c in metadata['candidate_sources']} != expected_chunks:
        raise I.IdentityError('Judge source chunk mismatch')
    if request['payload']['CONTEXT'] != claims or request['payload']['ORIGINAL QUESTION'] != data['question']:
        raise I.IdentityError('Judge current evidence/question mismatch')
    D.clean(request['payload'])


def finish():
    cfg = R.config(); run = ROOT/cfg['run']
    status = json.loads((run/'status.json').read_text())
    if status['status'] != 'completed' or status['calls'] != 4:
        raise RuntimeError('No completed four-call result; do not fabricate a comparison')
    manifest = json.loads((run/'run_manifest.json').read_text())
    R.verify(manifest['code_files']+manifest['files'])
    protected = json.loads((run/'protected_inputs.json').read_text());R.verify(protected)
    data = json.loads((run/'fixed_input.json').read_text())
    jobs = list(K.read_rows(run/'prepared_inputs.jsonl'))
    calls = list(K.read_rows(run/'model_calls.jsonl'))
    validations = list(K.read_rows(run/'claim_validation.jsonl'))
    corpus = {c['candidate_id']:c for c in data['selected_chunks']}
    if len(calls)!=4 or [c['role'] for c in calls]!=[j['job'] for j in jobs] or len(validations)!=4:
        raise I.IdentityError('Actual call scope/order mismatch')
    for job,call,row in zip(jobs,calls,validations):
        if call['messages']!=job['messages'] or call['do_sample'] is not False or call.get('generation_options',{}).get('adapter') is not None:
            raise I.IdentityError('Actual prompt/decoding/adapter differs')
        if call['raw'] is not None:
            replay = I.receive(call['raw']['text'],json.loads(job['messages'][1]['content'])['source_spans'],corpus,call['raw']['finish_reason'])
            if replay!=row['validation']:
                raise I.IdentityError('Saved per-claim result differs from CPU replay')
    claims, occurrences = unique_claims(validations)
    K.write_rows(run/'accepted_claims.jsonl',claims)
    checks = []
    for call, row in zip(calls, validations):
        # 不修复坏JSON；无法解析的窗口仍在claim_validation里保留整窗原因。
        raw_claims = json.loads(call['raw']['text'])['claims'] if row['validation'].get('proposed_count') is not None else []
        for check in row['validation']['claim_checks']:
            checks.append(dict(job=row['job'], window_id=row['window']['window_id'],
                raw_candidate=raw_claims[check['index']], **check))
    K.write_rows(run/'per_claim_checks.jsonl',checks)
    measurements = []
    for claim in claims:
        text = '\n'.join([claim['atomic_proposition'], claim['context'].get('outcome') or '', claim['outcome_measurement'] or ''])
        measurements.append(dict(claim_id=claim['claim_id'],
            claim_mentions=measurement_mentions(text),
            source_mentions=measurement_mentions('\n'.join(s['quote'] for s in claim['source_spans'])),
            human_verified=False, medical_correctness=None,
            note='词面检查不能证明同Outcome、正确方向或同研究；多测量出现仅提醒人工检查'))
    K.write_rows(run/'measurement_review.jsonl',measurements)
    tok = S.tokenizer()
    spans = [s for c in claims for s in c['source_spans']]
    quote_tokens = S.quote_tokens(spans,tok)
    judge = I.judge_request(data,claims)
    verify_current_judge(data,claims,judge)
    judge.update(judge_executed=False,gpu_call_authorized=False,cpu_prepared_only=True,
        quoted_tokens=quote_tokens,evidence_token_budget=cfg['evidence_token_budget'],budget_pass=quote_tokens<=cfg['evidence_token_budget'])
    if quote_tokens>cfg['evidence_token_budget']:
        judge.update(status='budget_blocked',model_call_required=False)
    K.write_json(run/'judge_cpu_request.json',judge)
    window_ids={i for w in data['windows'] for i in w['sentence_ids']}
    # 仅本CPU后处理读取诊断句编号；生成的Prompt没有目标句清单或期望结论。
    diagnostic=[]
    for i in (9,22,25):
        source=data['span_registry'][str(i)]
        used=[c['claim_id'] for c in claims if source['span_id'] in {s['span_id'] for s in c['source_spans']}]
        anchored = [c['claim_id'] for c in claims if any(a['span_id'] == source['span_id'] for anchors in c['field_provenance'].values() for a in anchors)]
        diagnostic.append(dict(sentence_id=i,source=source,provided_to_builder=i in window_ids,accepted_claim_ids=used,field_anchor_claim_ids=anchored,
            medical_result_preserved=None,
            reason='retained' if used else ('provided_but_not_accepted' if i in window_ids else 'outside_fixed_windows')))
    old_calls={c['job']:c for c in K.read_rows(D.RUN/'gpu_smoke_01/model_calls.jsonl')}
    old_x2=[]
    for i in range(1,5):
        call=old_calls[f'X2_window_{i}']
        old_x2.append(I.receive(call['raw']['text'],json.loads(call['messages'][1]['content'])['source_spans'],corpus,call['raw']['finish_reason']))
    def aggregate(receipts):
        return dict(parseable_candidates=sum(r['proposed_count'] or 0 for r in receipts),
            uncountable_windows=sum(r['proposed_count'] is None for r in receipts),
            schema_pass=sum(r['schema_pass'] for r in receipts),source_pass=sum(r['source_pass'] for r in receipts),
            fields_pass=sum(r['fields_pass'] for r in receipts),accepted_occurrences=sum(len(r['accepted_claims']) for r in receipts))
    errors=Counter(e['code'] for row in validations for c in row['validation']['claim_checks'] for e in c['errors'])
    old4=[old_calls[f'X2_window_{i}'] for i in range(1,5)]
    cost=lambda rows:dict(calls=len(rows),input_tokens=sum(c.get('input_tokens',0) for c in rows),output_tokens=sum(c.get('output_tokens',0) for c in rows),
        generation_seconds=sum(c['elapsed_seconds'] for c in rows),peak_allocated_bytes=max(c.get('peak_allocated_bytes',0) for c in rows))
    summary=dict(date=R.now(),old_x2=aggregate(old_x2),v2=aggregate([r['validation'] for r in validations]),
        accepted_unique=len(claims),claim_occurrences=occurrences,document_ids=sorted({s['document_id'] for s in spans}),
        measurement_mentions=dict(Counter(kind for row in measurements for kind in row['claim_mentions'])),
        measurement_unclassified=sum(not row['claim_mentions'] for row in measurements),
        measurement_multiple_mentions=sum(len(row['claim_mentions'])>1 for row in measurements),
        multi_span_claims=sum(len(c['source_spans'])>1 for c in claims),quoted_tokens=quote_tokens,diagnostic=diagnostic,
        errors=dict(errors),cost_old_x2=cost(old4),cost_v2=cost(calls),elapsed_seconds=status['elapsed_seconds'],
        peak_reserved_bytes=status['peak_reserved_bytes'],protected_files_checked=len(protected),cpu_replay_matches=True,
        judge_metadata_matches=True,judge_gpu_calls=0,selector_calls=0,api_calls=0,training=False,
        medical_accuracy=None,gold_recall=None,conflict_f1=None,human_verified=False,
        representation_warning='X0是原文句；旧X2和V2是未人工确认的结构Claim，不能当作同一种医学准确率比较')
    K.write_json(run/'acceptance.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':finish()
