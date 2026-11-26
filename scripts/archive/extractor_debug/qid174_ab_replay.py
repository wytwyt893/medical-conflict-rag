import copy, itertools, json, time
from pathlib import Path

case = json.loads(Path('reports/qid174_full_case.json').read_text(encoding='utf-8'))
assert case['dataset'] == 'medevidence' and case['official_id'] == 174
round1 = case['rounds'][0]
ref = round1['reasoner_actual_call']['call_ref']
with Path(ref['path']).open(encoding='utf-8') as f:
    call = json.loads(next(itertools.islice(f, ref['line']-1, None)))
assert call['role'] == 'reasoner' and call['question_id'] == case['question_id']
assert call['do_sample'] is False and call['asset_id'] == 'qwen3_4b_instruct_2507'

A = copy.deepcopy(call['messages'])
user = json.loads(A[-1]['content'])
original = round1['reasoner_actual_call']['actual_input_evidence']
assert len(user['EVIDENCE']) == len(original) == 6
assert [(x['evidence_id'], x['text']) for x in user['EVIDENCE']] == [
    (x['evidence_id'], x['text']) for x in original]

chunk = next(
    x for x in round1['selected_chunks']
    if x['document_id'] == 'pubmed:25166623'
)
sentences = {x['extractor_local_id']: x for x in round1['sentence_registry']}

B = copy.deepcopy(A)
buser = copy.deepcopy(user)
for i, sid in enumerate((17, 19, 21), start=7):
    s = sentences[sid]
    assert s['candidate_id'] == chunk['candidate_id']
    assert s['quote'] == chunk['text'][s['start']:s['end']]
    assert not s['retained_this_round']
    buser['EVIDENCE'].append({
        'evidence_id': f'E{i}',
        'text': s['quote'],
        'candidate_id': chunk['candidate_id'],
        'document_id': chunk['document_id'],
        'version': chunk['source'].get('version'),
        'date': chunk['source']['date'],
        'section_path': chunk['source']['section_path']
    })

meta = buser['SOURCE_METADATA']
source = chunk['source']
if not any(x['document_id'] == chunk['document_id']
           for x in meta['documents']):
    meta['documents'].append({
        'document_id': chunk['document_id'],
        'title': source['section_path'][0],
        'publication_date_as_released': source['date'],
        'publication_year_as_released': source['date'][:4],
        'confirmed_guideline_version': None,
        'effective_date': None,
        'version_relationship': None
    })
if not any(x['candidate_id'] == chunk['candidate_id']
           for x in meta['candidate_sources']):
    meta['candidate_sources'].append({
        'candidate_id': chunk['candidate_id'],
        'document_id': chunk['document_id'],
        'section_path': source['section_path']
    })
B[-1]['content'] = json.dumps(buser, ensure_ascii=False)

out = Path('artifacts/runs/02_research/qid174_ab_replay_20261125_01')
out.mkdir(parents=True, exist_ok=True)
inputs = {
    'question_id': case['question_id'],
    'A_messages': A,
    'B_messages': B,
    'added_sentence_ids': [17, 19, 21]
}
inp = out / 'inputs.json'
if inp.exists() and json.loads(inp.read_text(encoding='utf-8')) != inputs:
    raise SystemExit('已有不同 inputs.json，停止')
if not inp.exists():
    inp.write_text(
        json.dumps(inputs, ensure_ascii=False, indent=2),
        encoding='utf-8'
    )

result = out / 'results.json'
if result.exists():
    raise SystemExit('已有 results.json，停止以免覆盖')

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = 'artifacts/models/qwen3_4b_instruct_2507/modelscope_20261030_01'
tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path, dtype='auto', device_map='auto',
    local_files_only=True
).eval()

results = {}
for name, messages in [('A_original', A), ('B_repaired', B)]:
    batch = tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors='pt'
    )
    batch = {k: v.to(model.device) for k, v in batch.items()}
    start = time.time()
    with torch.inference_mode():
        output = model.generate(
            **batch, do_sample=False,
            max_new_tokens=call['config']['max_new_tokens'],
            pad_token_id=tok.eos_token_id
        )
    raw = tok.decode(
        output[0][batch['input_ids'].shape[1]:],
        skip_special_tokens=True
    ).strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {'raw': raw}
    results[name] = parsed
    print(f'\n=== {name} ({time.time()-start:.1f}s) ===')
    print(json.dumps(parsed, ensure_ascii=False, indent=2))

result.write_text(
    json.dumps({
        'historical': case['answer'],
        'gold': case['gold_offline'],
        'runs': results
    }, ensure_ascii=False, indent=2),
    encoding='utf-8'
)
print('\n结果文件：', result)
if results['A_original'].get('answer') != case['answer']:
    print('注意：A未复现历史答案，不宜直接归因B的变化')
