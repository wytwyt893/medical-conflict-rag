"""Opt-in Llama Extractor/Reasoner and unchanged base Qwen Judge, CPU-safe imports."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.contracts import IdentityError, OutputFormatError
from medical_conflict_rag.data import fingerprint
from medical_conflict_rag.generation import GenerationConfig, TransformersChatBackend
from medical_conflict_rag.s2g_judge import JudgeRouter


class LlamaDownstreamBackend(TransformersChatBackend):
    """No LoRA, no Judge/SetR service, no implicit context extension or truncation."""
    def generate(self, messages, *, role, config):
        if role not in ('extractor', 'reasoner'):
            raise IdentityError('Llama is authorized only for Extractor and Reasoner')
        if config.context_limit > 8192:
            raise OutputFormatError('Original Llama3 native context is 8192, not the Qwen budget')
        return super().generate(messages, role=role, config=config)

    def generation_options(self, role, input_tokens):
        return {'num_beams': 1, 'use_model_defaults': False}, {
            'variant': 'original_llama3_8b_instruct_no_lora', 'native_context_limit': 8192,
            'prompt_profile': 'unchanged_medical_pipeline_contract', 'constrained_decoding': False}

    @classmethod
    def load_approved(cls, directory, *, runtime, planned_run, config_path, device, call_sink):
        if (runtime.get('gpu_execution_approved') is not True or
                not planned_run or not config_path or runtime.get('approved_run') != planned_run or
                runtime.get('approved_config') != config_path or
                runtime.get('training') is not False or runtime.get('automatic_retry') is not False):
            raise ValueError('This Llama GPU batch is not explicitly approved')
        path = Path(directory).resolve()
        config = json.loads((path / 'config.json').read_text())
        receipt = json.loads((path / 'DOWNLOAD.json').read_text())
        if (config.get('model_type') != 'llama' or config.get('max_position_embeddings') != 8192 or
                receipt.get('canonical_revision') != '8afb486c1db24fe5011ec46dfbe5b5dccdb575c2' or
                receipt.get('status') != 'downloaded_content_verified'):
            raise IdentityError('Verified original Llama3 assets required')
        # Full file identities are checked again in this batch's CPU preparation/manifest.
        required = {str(path / r['path']): r for r in receipt['files']}
        frozen = runtime.get('verified_files', {})
        if not required or any(frozen.get(p, {}).get('sha256') != row['sha256'] or
                               frozen.get(p, {}).get('bytes') != row['bytes'] for p, row in required.items()):
            raise IdentityError('Llama files missing from the approved CPU identity manifest')
        for name, row in required.items():
            actual = fingerprint(Path(name))
            if actual['sha256'] != row['sha256'] or actual['bytes'] != row['bytes']:
                raise IdentityError('Llama asset changed after CPU preparation')
        return cls.from_local(path, asset_id='llama3_8b_instruct', model_type='llama',
                              device=device, compute_dtype='bfloat16', call_sink=call_sink)


class DownstreamRouter(JudgeRouter):
    def __init__(self, llama, original_qwen_judge, *, sink):
        if getattr(original_qwen_judge, 'variant', 'base') != 'base':
            raise IdentityError('Current prioritized experiment keeps the original base Qwen Judge')
        super().__init__(llama, original_qwen_judge, profile='pipeline_json', sink=sink)

    def generate(self, messages, *, role, config):
        if role not in ('extractor', 'judge', 'reasoner'):
            raise IdentityError('SetR has its own unchanged model and selector')
        if role in ('extractor', 'reasoner') and config.context_limit > 8192:
            raise OutputFormatError('No silent Llama context extension')
        return super().generate(messages, role=role, config=config)


def assemble_partner_pipeline(dataset, frozen, retriever, setr, llama, original_qwen_judge,
                              budgets, corpus, catalog, *, judge_sink, cpu_ports=None):
    """Reuse exactly the medical role prompts, parsers, full Gap and source wrappers."""
    sys.path.insert(0, str(ROOT / 'experiments/03_benchmark/common'))
    import repair_qa as shared
    router = DownstreamRouter(llama, original_qwen_judge, sink=judge_sink)
    return shared.assemble(dataset, frozen, retriever, setr, router, budgets, corpus, catalog,
                           base_ports=cpu_ports)


def measure_input(tokenizer, messages, config):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer(prompt, add_special_tokens=False, truncation=False)['input_ids']
    return {'input_tokens':len(ids), 'input_limit':config.input_limit,
            'context_limit':config.context_limit, 'max_new_tokens':config.max_new_tokens,
            'fits':len(ids)<=config.input_limit and len(ids)+config.max_new_tokens<=config.context_limit,
            'truncated':False}
