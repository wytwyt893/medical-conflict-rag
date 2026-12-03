#!/usr/bin/env python3
"""CPU-only frozen-input audit. Does not load model weights."""
import hashlib
import json
import os
import tarfile
from collections import Counter
from pathlib import Path
import run_overnight_qwen as W

def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    R, G, D, O = W.ROOT, W.OLD.G, W.OLD.D, W.RUN
    if (O/'experiment_manifest.json').exists():
        raise RuntimeError('Prepared manifest already exists; do not overwrite')
    dm = W.load(D/'manifest.json'); gm = W.load(G/'manifest.json')
    assert W.sha(D/'runtime_inputs.jsonl') == dm['runtime_sha256']
    assert W.sha(G/'predictions.jsonl') == dm['original_predictions_sha256']
    for p, h in dm['source_hashes'].items(): assert W.sha(Path(p)) == h
    inputs = W.index(W.readl(D/'runtime_inputs.jsonl'))
    assert len(inputs) == 705
    pred = W.index(W.readl(G/'predictions.jsonl'))
    labels_path = W.OLD.LABELS
    assert W.sha(labels_path) == gm['data_outputs']['evaluation/labels.jsonl']['sha256']
    labels = W.index(x for x in W.readl(labels_path) if x['variant']=='shuffle_1')
    assert len(labels)==len(pred)==721 and set(labels)==set(pred)
    for q, x in labels.items():
        assert x['display_to_original'][x['correct_display_option']] == x['correct_original_option']
    assert sum(W.OLD.answer(pred[q].get('answer'))==labels[q]['correct_display_option'] for q in labels)==546
    assert set(inputs)<=set(labels)
    skipped = W.index(W.readl(D/'skipped_questions.jsonl'))
    assert len(skipped)==16 and set(skipped)==set(labels)-set(inputs)
    frozen = O/'frozen_g1'
    frozen.mkdir(exist_ok=False)
    (frozen/'__init__.py').write_text('')
    with tarfile.open(G/'source_snapshot.tar.gz') as archive:
        for name in ['adapters.py','contracts.py','generation.py']:
            path = 'src/medical_conflict_rag/'+name
            content = archive.extractfile(path).read()
            assert hashlib.sha256(content).hexdigest()==gm['source_sha256'][path]
            (frozen/name).write_bytes(content)
    source = (frozen/'generation.py').read_text()
    assert 'truncation=False' in source and 'Input exceeds explicit token budget; no truncation' in source
    calls = {}
    for shard in ['gpu0','gpu1']:
        for x in W.readl(G/shard/'model_calls.jsonl'):
            if x['role']=='reasoner':
                assert x['question_id'] not in calls
                calls[x['question_id']]=x
    assert set(calls)==set(inputs)
    from transformers import AutoTokenizer
    model4 = R/gm['models']['qwen3_4b_instruct_2507']
    tok = AutoTokenizer.from_pretrained(model4, local_files_only=True)
    audit=[]
    for q,row in inputs.items():
        call=calls[q]; reasons=[]
        assert W.fingerprint(row['messages'])==row['messages_sha256']==W.fingerprint(call['messages'])
        prompt=tok.apply_chat_template(row['messages'],tokenize=False,add_generation_prompt=True)
        ids=tok(prompt,add_special_tokens=False,truncation=False)['input_ids']
        if len(ids)!=call.get('input_tokens'): reasons.append('original_token_count_mismatch')
        if hashlib.sha256(prompt.encode()).hexdigest()!=call.get('prompt_sha256'): reasons.append('original_prompt_hash_mismatch')
        cfg=call['config']
        if len(ids)>cfg['input_limit'] or len(ids)+cfg['max_new_tokens']>cfg['context_limit']:
            reasons.append('original_input_over_budget')
        raw=call.get('raw')
        if not isinstance(raw,dict) or not isinstance(raw.get('text'),str): reasons.append('original_raw_missing')
        if isinstance(raw,dict) and isinstance(call.get('output_token_ids'),list):
            decoded=tok.decode(call['output_token_ids'],skip_special_tokens=True)
            if decoded!=raw['text']: reasons.append('original_output_token_text_mismatch')
        elif raw: reasons.append('original_output_token_ids_missing')
        audit.append(dict(question_id=q,strict_input_eligible=not reasons,exclusion_reasons=reasons,
                          actual_input_tokens_4b=len(ids),recorded_input_tokens=call.get('input_tokens'),
                          raw_present=isinstance(raw,dict),error_type=call.get('error_type'),
                          input_truncation_found=False,raw=raw,elapsed_seconds=call.get('elapsed_seconds'),
                          input_tokens=call.get('input_tokens'),output_tokens=call.get('output_tokens'),
                          peak_allocated_bytes=call.get('peak_allocated_bytes'),
                          output_validation=W.validate(raw,row['messages']) if isinstance(raw,dict) else None))
    # Stored only in audit/scoring outputs, never passed to model workers.
    W.save(O/'baseline_audit.json',dict(baseline_correct=546,total=721,replay=705,carry_forward=16,
                                      strict_input_eligible=sum(x['strict_input_eligible'] for x in audit),
                                      exclusion_counts=dict(Counter(r for x in audit for r in x['exclusion_reasons'])),
                                      truncation_policy='Frozen code truncation=False; over-budget calls rejected',
                                      label_sha256=W.sha(labels_path),rows=audit))
    old27=W.load(W.OLD.O/'manifest.json')
    assert old27['status']=='complete' and W.sha(W.OLD.O/'reasoner_outputs.jsonl')==old27['output_sha256']
    rows27=W.index(W.readl(W.OLD.O/'reasoner_outputs.jsonl')); assert set(rows27)==set(inputs)
    for q,x in rows27.items():
        assert x['messages_sha256']==inputs[q]['messages_sha256']
        assert x['input_tokens']==inputs[q]['input_tokens_27b']
    source_paths=[D/'manifest.json',D/'runtime_inputs.jsonl',D/'skipped_questions.jsonl',G/'manifest.json',
                  G/'predictions.jsonl',G/'source_snapshot.tar.gz',W.OLD.O/'manifest.json',W.OLD.O/'reasoner_outputs.jsonl']
    source_paths += [Path(p) for p in dm['source_hashes']]
    code_paths=[W.HERE/n for n in ['run_overnight_qwen.py','score_overnight_qwen.py','prepare_overnight_qwen.py',
                                 'run_g1_reasoner27b_full.py','deploy_overnight_qwen.py',
                                 'deploy_overnight_qwen_direct.py','launch_overnight_qwen.sh']]
    code_paths += list(frozen.glob('*.py'))
    hashes={str(p):W.sha(p) for p in code_paths}
    sources={str(p):W.sha(p) for p in source_paths}
    sources.update(hashes)
    W.save(O/'experiment_manifest.json',dict(created_at=W.now(),approved_by='User explicit overnight GPU0 approval 2026-12-02',
            models=['Qwen/Qwen3-8B','Qwen/Qwen3-30B-A3B-Instruct-2507'],generation=W.GEN,
            runtime_sha256=dm['runtime_sha256'],source_sha256=sources,code_sha256=hashes,
            max_new_calls=1410,smoke_per_model=3,smoke_reused=True,gold_read_by_generation=False,
            scoring_label_sha256=W.sha(labels_path),physical_gpu=0,physical_gpu_uuid=W.GPU_UUID,
            oom_policy='stop affected model immediately; no automatic retry; next independent model allowed',
            no_upstream=True))
    print('CPU audit:',sum(x['strict_input_eligible'] for x in audit),'strict inputs; baseline 546/721 verified',flush=True)
    print('Ready gate NOT opened; run regression tests first.',flush=True)

if __name__=='__main__': main()
