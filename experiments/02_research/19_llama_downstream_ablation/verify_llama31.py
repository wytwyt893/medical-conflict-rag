"""Read-only validation of existing Llama3.1 files against public official metadata."""
from importlib import import_module
from pathlib import Path
import argparse
import json
import time
import tomllib
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
P=import_module('experiments.02_research.19_llama_downstream_ablation.run_public_qa')
ROOT=P.ROOT
REVISION='0e9e39f249a16976918f6564b8830bc894c89659'
NAMES=['LICENSE','USE_POLICY.md','config.json','generation_config.json','model.safetensors.index.json',
       'special_tokens_map.json','tokenizer.json','tokenizer_config.json']+[f'model-{i:05d}-of-00004.safetensors' for i in range(1,5)]


def verify(metadata,output):
    local=tomllib.loads((ROOT/'configs/local.toml').read_text())
    directory=Path(local['models']['llama31_8b_instruct']).resolve()
    m=json.loads(metadata.read_text())
    if m['id']!='meta-llama/Llama-3.1-8B-Instruct' or m['sha']!=REVISION:raise ValueError('Unpinned official metadata')
    from scripts.download_public_models import identity
    entries={r['rfilename']:r for r in m['siblings']};checked={};tick=time.monotonic()
    for name in NAMES:
        r=entries[name];expected=dict(bytes=r['size'])
        expected.update(sha256=r['lfs']['sha256']) if r.get('lfs') else expected.update(git_blob_sha1=r['blobId'])
        result=identity(directory/name,expected)
        checked[str(directory/name)]={k:result[k] for k in ['bytes','sha256']}
        print('[verified]',name,flush=True)
    conf=json.loads((directory/'config.json').read_text())
    if conf['model_type']!='llama' or conf['max_position_embeddings']!=131072:raise ValueError('Not original Llama3.1 context')
    v=P.module('llama31_tensor_checks',Path(__file__).with_name('validate_model.py'))
    tensors=v.tensor_headers(directory)
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(directory),local_files_only=True,trust_remote_code=False)
    rendered=tok.apply_chat_template([dict(role='system',content='Return JSON.'),dict(role='user',content='CPU check only.')],tokenize=False,add_generation_prompt=True)
    ids=tok(rendered,add_special_tokens=False)['input_ids']
    if ids.count(128000)!=1 or tok.convert_tokens_to_ids('<|eot_id|>')!=128009:raise ValueError('Chat token identity mismatch')
    output.mkdir(parents=True,exist_ok=False)
    P.write_json(output/'model_validation.json',dict(status='official_inference_content_verified',
        source=m['id'],revision=REVISION,directory=str(directory),files=checked,tensors=tensors,
        context_limit=131072,metadata_file=str(metadata),metadata_identity=P.fingerprint(metadata),
        elapsed_seconds=time.monotonic()-tick,gpu_used=False,model_loaded=False,downloads=0,
        note='Existing files only; public official metadata is not a grant of HF account access. README/extras not asserted identical.'))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--metadata',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    args=a.parse_args();args.output.resolve().relative_to(ROOT/'artifacts/runs/02_research/19_llama_downstream_ablation')
    verify(args.metadata.resolve(),args.output.resolve())
