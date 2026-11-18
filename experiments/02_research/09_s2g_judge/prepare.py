#!/usr/bin/env python3
"""只读检查epoch3 Judge与历史证据长度；无GPU/模型加载、API、训练或写回。"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import struct
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.contracts import IdentityError
from medical_conflict_rag.data import fingerprint, read_rows
from medical_conflict_rag.generation import GenerationConfig
from medical_conflict_rag.s2g_judge import official_system, prepare_input

CONFIG = Path(__file__).with_name('judge.toml')


def adapter_header(path):
    """Read tensor names/shapes, not tensor bodies; no torch or safetensors loader."""
    with path.open('rb') as stream:
        length = struct.unpack('<Q', stream.read(8))[0]
        if not 0 < length < 16 * 1024**2:
            raise IdentityError('Unexpected adapter header size')
        header = json.loads(stream.read(length))
    rows = {k: v for k, v in header.items() if k != '__metadata__'}
    if len(rows) != 504 or sum(v['shape'][0] * v['shape'][1] for v in rows.values()) != 33030144:
        raise IdentityError('Adapter tensor count/parameters differ from the trained asset')
    if any(len(v['shape']) != 2 or 16 not in v['shape'] for v in rows.values()):
        raise IdentityError('Adapter rank differs from r16')
    return {'tensors': len(rows), 'parameters': 33030144}


def check_assets(workspace=None):
    cfg = tomllib.loads(CONFIG.read_text())
    if any(cfg['runtime'][k] for k in ('gpu_execution_approved','api_execution_approved','training','automatic_retry')):
        raise ValueError('本入口只检查CPU准备；真实调用使用另批明确批准的运行配置')
    local = tomllib.loads((ROOT / 'configs/local.toml').read_text())
    reference = workspace or local['paths'].get(cfg['workspace_path_key'])
    if not reference:
        raise ValueError('Set paths.s2g_finetune in configs/local.toml, or use CPU --workspace temporarily')
    workspace = Path(reference).resolve()
    base = (ROOT / local['models'][cfg['base_model_key']]).resolve()
    batch = workspace / cfg['development_batch']
    comparison = json.loads((batch / 'comparison.json').read_text())
    acceptance = json.loads((batch / 'acceptance.json').read_text())
    if (acceptance['acceptance'] != 'passed' or acceptance['prediction_states'] != 600
            or not acceptance['greedy_protocol_verified'] or not comparison['decoding_protocol_verified']
            or comparison['training']['global_step'] != 564
            or comparison['evaluation_policy'] != 'final_epoch3_adapter_vs_base_same_300_dev_states_greedy512_no_repair'):
        raise IdentityError('Not the completed greedy evaluation of the final epoch3 adapter')
    adapter = (workspace / comparison['training']['adapter_path']).resolve()
    configured = local['models'].get(cfg['adapter_model_key'])
    if configured and (ROOT / configured).resolve() != adapter:
        raise IdentityError('Configured adapter is not the accepted epoch3 asset')
    files = {}
    def check(path, expected=None):
        value = fingerprint(path)
        if expected is not None and value['sha256'] != expected:
            raise IdentityError('Asset fingerprint changed: ' + str(path))
        files[str(path)] = value
    for name, expected in [('adapter_config.json', cfg['adapter_config_sha256']),
                           ('adapter_model.safetensors', cfg['adapter_weights_sha256'])]:
        check(adapter / name, expected)
        if comparison['training']['adapter_sha256'][name] != expected:
            raise IdentityError('Adapter differs from the greedy training reference')
    ac = json.loads((adapter / 'adapter_config.json').read_text())
    if (Path(ac['base_model_name_or_path']).resolve() != base or ac['peft_type'] != 'LORA'
            or ac['r'] != 16 or ac['lora_alpha'] != 32 or ac['lora_dropout'] != .05
            or not ac['inference_mode'] or ac['task_type'] != 'CAUSAL_LM'
            or set(ac['target_modules']) != {'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'}):
        raise IdentityError('LoRA configuration/base identity changed')
    tensor_info = adapter_header(adapter / 'adapter_model.safetensors')
    identity_path = workspace / 'cache/model_identity_20261110.json'
    identity = json.loads(identity_path.read_text())
    if Path(identity['model_path']).resolve() != base:
        raise IdentityError('Training used a different local base model')
    for row in identity['files']:
        check(base / row['file'], row['sha256'])
        if (base / row['file']).stat().st_size != row['bytes']:
            raise IdentityError('Base weight size changed')
    for name in ('config.json', 'DOWNLOAD.json', 'tokenizer.json', 'tokenizer_config.json'):
        check(base / name)
    system_path = ROOT / cfg['official_script']
    trained_system = workspace / 'third_party/S2G-RAG/training/train_s2g_judge_lora.py'
    system = official_system(system_path, cfg['official_system_sha256'])
    if official_system(trained_system, cfg['official_system_sha256']) != system:
        raise IdentityError('Main-project and trained system prompts differ')
    for path in (system_path, trained_system, identity_path, batch/'comparison.json', batch/'acceptance.json'):
        check(path)
    for name, run_name in [('baseline', 'base'), ('adapted', 'lora')]:
        run = workspace / f'runs/qwen_judge_greedy_20261116_{run_name}'
        complete = json.loads((run/'completed.json').read_text())
        metric = acceptance['metrics'][name]
        if complete['states'] != 300:
            raise IdentityError('Development prediction coverage changed')
        for filename, digest in [('predictions.jsonl', metric['predictions_sha256']),
                                 ('generation.json', metric['generation_sha256'])]:
            check(run/filename, digest)
        generation = json.loads((run/'generation.json').read_text())
        if generation['generate_kwargs'] != {'do_sample':False,'num_beams':1,'use_model_defaults':False}:
            raise IdentityError('Sampling history cannot substitute for greedy predictions')
    versions = {p: importlib.metadata.version(p) for p in ('torch','transformers','peft','safetensors')}
    if versions['transformers'] != '4.57.1' or versions['peft'] != '0.18.0':
        raise IdentityError('Inference library versions need a separate compatibility check')
    for values in cfg['length_profiles'].values(): GenerationConfig(**values)
    print('| CPU检查 | 结果 |\n|---|---|')
    print(f'| 底座 | 同一份本地Qwen；3个权重分片SHA匹配 |')
    print(f'| epoch3 LoRA | r16 / alpha32；{tensor_info["tensors"]}张量、33,030,144参数；SHA匹配 |')
    print('| 已完成开发评测 | 原始/LoRA各300条、greedy参数及预测文件匹配；未重新生成 |')
    print('| 输入 | 官方训练Prompt一致；原空格类别命名保留，严格输出类别不改写 |')
    print('| 环境 | ' + ' / '.join(f'{k} {v}' for k,v in versions.items()) + ' |')
    print('| 执行 | 新GPU/API开关false；未加载模型或修改外部工作区 |')
    return cfg, {'base': base, 'adapter': adapter, 'system': system, 'files': files}


def length_preview(identity):
    """Choose states by recorded input length only; no gold labels or output-based selection."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(identity['base']), local_files_only=True, trust_remote_code=False)
    history = tomllib.loads((ROOT/'experiments/03_benchmark/common/partner_generation_repair.toml').read_text())
    print('\n| Benchmark | 状态长度位置 | 证据句数 | 原JSON token | 文字＋来源 token | 加512后≤2048 |\n|---|---|---:|---:|---:|---|')
    for dataset, source in history['sources'].items():
        final = {r['question_id']: r for r in read_rows(ROOT/source['final']/'predictions.jsonl')}
        owners = {}
        for attempt in source['attempts']:
            for worker in sorted((ROOT/attempt).glob('gpu[01]')):
                for row in read_rows(worker/'predictions.jsonl'):
                    if final.get(row['question_id']) == row:
                        owners[row['question_id']] = worker/'model_calls.jsonl'
        if set(owners) != set(final):
            raise IdentityError('Historical question ownership is incomplete')
        choices, index = [], []
        for path in sorted(set(owners.values())):
            with path.open() as stream:
                for line_number, line in enumerate(stream, 1):
                    row = json.loads(line)
                    if (row['role']=='judge' and owners.get(row['question_id'])==path
                            and type(row.get('input_tokens')) is int):
                        index.append((row['input_tokens'],row['question_id'],row['call'],path,line_number))
        index.sort(key=lambda r:r[:3])
        wanted = {index[int((len(index)-1)*q)][3:]: label for q,label in
                  [(0,'最短'),(.5,'中位'),(.95,'P95'),(1,'最长')]}
        for path in sorted({k[0] for k in wanted}):
            with path.open() as stream:
                for line_number, line in enumerate(stream, 1):
                    if (path,line_number) not in wanted: continue
                    row=json.loads(line)
                    adapted=prepare_input(row['messages'],'official_text_sources_v1',system=identity['system'])
                    prompt=tokenizer.apply_chat_template(adapted['messages'],tokenize=False,add_generation_prompt=True)
                    count=len(tokenizer(prompt,add_special_tokens=False,truncation=False)['input_ids'])
                    choices.append((wanted[path,line_number],row['input_tokens'],count,len(adapted['evidence_ids'])))
        order={'最短':0,'中位':1,'P95':2,'最长':3}
        for label,old,new,evidence_count in sorted(choices,key=lambda r:order[r[0]]):
            print(f'| {dataset} | {label} | {evidence_count} | {old} | {new} | {"是" if new+512<=2048 else "否"} |')
        print(f'<!-- {dataset}: {len(index)}个原Judge状态；按长度选择，不按答案选择。 -->')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,help='运行中local.toml受保护时，只供CPU只读检查的临时路径')
    parser.add_argument('--tokens',action='store_true',help='本地tokenizer检查12个历史状态；不加载模型')
    args=parser.parse_args()
    cfg,identity=check_assets(args.workspace)
    if args.tokens: length_preview(identity)
