"""CPU-only checks of actual Llama files, safetensors headers and chat tokenizer."""
import argparse
import json
from pathlib import Path
import struct
import time

from download_model import TARGET, manifest, shared_identity


def tensor_headers(directory):
    index = json.loads((directory / 'model.safetensors.index.json').read_text())
    observed, parameters, payload_bytes = {}, 0, 0
    for name in sorted(set(index['weight_map'].values())):
        path = directory / name
        with path.open('rb') as source:
            prefix = source.read(8)
            if len(prefix) != 8:
                raise ValueError('Missing safetensors header')
            length = struct.unpack('<Q', prefix)[0]
            if length > 32 * 1024 * 1024:
                raise ValueError('Unexpected safetensors header size')
            header = json.loads(source.read(length))
        intervals = []
        for key, row in header.items():
            if key == '__metadata__':
                continue
            if key in observed or index['weight_map'].get(key) != name or row['dtype'] != 'BF16':
                raise ValueError('Tensor identity/dtype differs from pinned BF16 index')
            size = 1
            for dim in row['shape']:
                if type(dim) is not int or dim < 1:
                    raise ValueError('Invalid tensor shape')
                size *= dim
            start, end = row['data_offsets']
            if end-start != size*2:
                raise ValueError('Tensor shape and BF16 payload disagree')
            observed[key] = name
            parameters += size; payload_bytes += end-start
            intervals.append((start,end))
        cursor = 0
        for start,end in sorted(intervals):
            if start != cursor or end < start:
                raise ValueError('Overlapping or missing tensor data')
            cursor = end
        if cursor != path.stat().st_size-8-length:
            raise ValueError('Incomplete tensor payload')
    if observed != index['weight_map'] or payload_bytes != index['metadata']['total_size']:
        raise ValueError('Incomplete safetensors index coverage')
    return {'tensors':len(observed),'parameters':parameters,'payload_bytes':payload_bytes,'dtype':'BF16'}


def validate(directory, full):
    plan = manifest(); records = []
    if full:
        identity = shared_identity()
        for row in plan['files']:
            checked = identity(directory/row['path'], {'bytes':row['bytes'],'sha256':row['sha256'],
                'git_blob_sha1':None if row.get('canonical_lfs_sha256') else row['canonical_git_blob_sha1']})
            records.append({'path':row['path'],**checked})
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(directory),local_files_only=True,trust_remote_code=False)
    if (tokenizer.bos_token_id != 128000 or tokenizer.convert_tokens_to_ids('<|eot_id|>') != 128009 or
            tokenizer.convert_tokens_to_ids('<|end_of_text|>') != 128001):
        raise ValueError('Llama3 special tokens differ')
    messages=[{'role':'system','content':'Return exactly one JSON object.'},
              {'role':'user','content':'{"check":"local tokenizer only"}'}]
    rendered=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    ids=tokenizer(rendered,add_special_tokens=False)['input_ids']
    if ids.count(128000)!=1 or not rendered.endswith('<|start_header_id|>assistant<|end_header_id|>\n\n'):
        raise ValueError('Unexpected chat template or double BOS')
    result={'status':'full_cpu_verified' if full else 'tokenizer_only_weights_not_yet_verified',
        'directory':str(directory),'special_tokens':{'bos':128000,'end_of_turn':128009,'end_of_text':128001},
        'chat_template_checked':True,'no_double_bos':True,'native_context_limit':8192,
        'files':records,'gpu_used':False,'model_loaded':False,'generated_tokens':0}
    if full:
        result['tensor_headers']=tensor_headers(directory)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=TARGET)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();started=time.monotonic()
    result=validate(args.directory,args.full);result['elapsed_seconds']=time.monotonic()-started
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as dest:
        json.dump(result,dest,ensure_ascii=False,indent=2);dest.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='files'},ensure_ascii=False))
