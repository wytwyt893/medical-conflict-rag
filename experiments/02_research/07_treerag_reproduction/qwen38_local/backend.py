"""Tree-only native Qwen3.8 backend. No change to the baseline 4B loader."""
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.contracts import IdentityError, OutputFormatError, RawOutput


def render(tokenizer, messages, *, thinking):
    if type(thinking) is not bool or [m['role'] for m in messages] != ['system', 'user']:
        raise IdentityError('Explicit thinking policy and one system/user pair required')
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                          enable_thinking=thinking, preserve_thinking=False)


def check_approval(receipt, approval, manifest_identity):
    if (approval.get('schema') != 'tree_qwen38_gpu_smoke_v1' or approval.get('approved') is not True
            or approval.get('closed') is not False or approval.get('manifest') != manifest_identity
            or approval.get('lora') is not None or approval.get('model_repo') != 'Qwen/Qwen3.8-27B'
            or receipt.get('status') != 'full_cpu_verified' or receipt.get('repo') != approval['model_repo']
            or approval.get('model_revision') != receipt.get('revision')):
        raise ValueError('This exact Tree Qwen3.8 GPU batch is not approved')


def generation_kwargs(config, *, stop_ids, pad_token_id):
    """Explicit greedy settings accepted by the pinned Transformers 5.8 API."""
    return {'do_sample': False, 'num_beams': 1, 'max_new_tokens': config.max_new_tokens,
            'eos_token_id': sorted(stop_ids), 'pad_token_id': pad_token_id,
            'temperature': None, 'top_p': None, 'top_k': None, 'use_cache': True}


class TreeQwen38Backend:
    model_weights_loaded = True
    gpu_used = True

    @classmethod
    def from_approved(cls, receipt_path, *, approval, manifest_identity, device, thinking, sink):
        from asset import identity
        receipt = json.loads(Path(receipt_path).read_text())
        check_approval(receipt, approval, manifest_identity)  # Before Torch/model imports.
        if (not re.fullmatch(r'cuda:\d+', device) or type(thinking) is not bool
                or thinking != approval.get('thinking') or not callable(sink)):
            raise ValueError('Explicit approved device/thinking/trace sink required')
        if importlib.metadata.version('transformers') != '5.8.0' or importlib.metadata.version('torch') != '2.8.0':
            raise IdentityError('Use the separately checked Tree27B environment')
        source = Path(receipt['source_directory'])
        for name, row in receipt['files'].items():
            actual = identity(source / name)
            if any(actual[k] != row[k] for k in ['bytes', 'sha256']):
                raise IdentityError('Qwen3.8 assets changed before loading')
        import torch
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; no CPU model fallback')
        tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(str(source), local_files_only=True,
            trust_remote_code=False, dtype=torch.bfloat16, attn_implementation='sdpa').to(device).eval()
        backend = cls()
        backend.model, backend.tokenizer, backend.torch = model, tokenizer, torch
        backend.device, backend.thinking, backend.sink = device, thinking, sink
        return backend

    def generate(self, messages, *, role, config):
        if role != 'tree_semantic_unit':
            raise IdentityError('27B Tree model cannot silently serve Judge/Extractor/Reasoner/SetR')
        started = time.monotonic()
        record = {'role': role, 'messages': messages, 'config': asdict(config), 'raw': None,
            'model_repo': 'Qwen/Qwen3.8-27B', 'thinking': self.thinking,
            'do_sample': False, 'precision': 'bfloat16', 'lora': None, 'constrained_decoding': False}
        try:
            prompt = render(self.tokenizer, messages, thinking=self.thinking)
            inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors='pt', truncation=False)
            count = int(inputs['input_ids'].shape[1])
            record.update(input_tokens=count, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
            if count > config.input_limit or count + config.max_new_tokens > config.context_limit:
                raise OutputFormatError('Tree input exceeds approved budget; no truncation')
            eos = self.model.generation_config.eos_token_id
            stop = set(eos if isinstance(eos, list) else [eos]) - {None}
            # Qwen3.8 keeps text EOS in nested text_config, not the outer VLM config.
            stop.add(self.model.config.text_config.eos_token_id)
            stop.add(self.tokenizer.eos_token_id); stop.discard(None)
            if not stop: raise IdentityError('No verified text EOS token')
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            options = generation_kwargs(config, stop_ids=stop, pad_token_id=self.tokenizer.pad_token_id)
            record['generation_kwargs'] = options
            with self.torch.inference_mode():
                result = self.model.generate(**inputs, **options)
            ids = result[0, count:].tolist()
            raw = RawOutput(self.tokenizer.decode(ids, skip_special_tokens=True),
                            'stop' if ids and ids[-1] in stop else 'length')
            record.update(raw=asdict(raw), output_tokens=len(ids), output_token_ids=ids,
                decoded_with_special_tokens=self.tokenizer.decode(ids, skip_special_tokens=False),
                peak_allocated_bytes=self.torch.cuda.max_memory_allocated(self.device),
                peak_reserved_bytes=self.torch.cuda.max_memory_reserved(self.device))
            return raw
        except Exception as error:
            record['error_type'] = type(error).__name__
            raise
        finally:
            record['elapsed_seconds'] = time.monotonic() - started
            self.sink(record)
