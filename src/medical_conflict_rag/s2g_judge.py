"""Opt-in S2G Judge routing; model-free imports and unchanged legacy role backends."""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from .adapters import parse_verdict, strict_json
from .contracts import IdentityError, OutputFormatError, RawOutput
from .data import fingerprint
from .generation import TransformersChatBackend

PROFILES = ('pipeline_json', 'official_text_sources_v1')
DOCUMENT_FIELDS = {'document_id', 'title', 'publication_date_as_released',
    'publication_year_as_released', 'year_mentions_in_title', 'confirmed_guideline_version',
    'effective_date', 'version_relationship'}
EVIDENCE_FIELDS = {'evidence_id', 'candidate_id', 'document_id', 'text', 'version', 'date', 'section_path'}


def official_system(path: Path, expected_sha256: str) -> str:
    """Read the pinned constant without importing upstream training dependencies."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(n, ast.Name) and n.id == 'SYSTEM_PROMPT'
                                               for n in node.targets):
            value = ast.literal_eval(node.value.func.value).strip()
            if hashlib.sha256(value.encode()).hexdigest() != expected_sha256:
                raise IdentityError('Official training prompt changed')
            return value
    raise IdentityError('Official training prompt missing')


def _payload(messages):
    if ([m.get('role') for m in messages] != ['system', 'user'] or
            any(type(m.get('content')) is not str for m in messages)):
        raise IdentityError('Judge requires system/user messages only')
    payload = strict_json(RawOutput(messages[1]['content']))
    if (set(payload) - {'ORIGINAL QUESTION', 'CONTEXT', 'SOURCE_METADATA'} or
            type(payload.get('ORIGINAL QUESTION')) is not str or not payload['ORIGINAL QUESTION'].strip()
            or type(payload.get('CONTEXT')) is not list):
        raise IdentityError('Unexpected Judge fields; labels and answers are not inputs')
    seen, candidates = set(), {}
    for row in payload['CONTEXT']:
        if (type(row) is not dict or set(row) - EVIDENCE_FIELDS or
                any(type(row.get(k)) is not str or not row[k] for k in
                    ('evidence_id', 'candidate_id', 'document_id', 'text')) or
                row['evidence_id'] in seen):
            raise IdentityError('Evidence identity/text missing or duplicated')
        seen.add(row['evidence_id'])
        cid, doc = row['candidate_id'], row['document_id']
        if cid in candidates and candidates[cid] != doc:
            raise IdentityError('Candidate source identity changed')
        candidates[cid] = doc
    if 'SOURCE_METADATA' in payload:
        meta = payload['SOURCE_METADATA']
        if type(meta) is not dict or set(meta) != {'documents', 'candidate_sources'}:
            raise IdentityError('Unexpected source metadata fields')
        documents, sources = {}, {}
        if not all(type(meta[k]) is list for k in meta):
            raise IdentityError('Source metadata must contain lists')
        for row in meta['documents']:
            if (type(row) is not dict or set(row) - DOCUMENT_FIELDS or
                    type(row.get('document_id')) is not str or row['document_id'] in documents):
                raise IdentityError('Source document missing, duplicated or carrying unexpected fields')
            documents[row['document_id']] = row
        for row in meta['candidate_sources']:
            if (type(row) is not dict or set(row) != {'candidate_id', 'document_id', 'section_path'} or
                    type(row.get('candidate_id')) is not str or row['candidate_id'] in sources):
                raise IdentityError('Candidate source metadata invalid')
            sources[row['candidate_id']] = row['document_id']
        if sources != candidates or set(documents) != set(candidates.values()):
            raise IdentityError('Source metadata does not match the visible evidence')
    return payload


def prepare_input(messages, profile, *, system=None):
    """Lossless evidence text/order; local offsets refer only to this rendered CONTEXT."""
    if profile not in PROFILES:
        raise ValueError('Choose pipeline_json or official_text_sources_v1 explicitly')
    payload = _payload(messages)
    result, mapping = deepcopy(messages), []
    context, pieces, cursor = '', [], 0
    if profile == 'official_text_sources_v1':
        if not system:
            raise ValueError('The pinned official training system prompt is required')
        for row in payload['CONTEXT']:
            meta = {k: v for k, v in row.items() if k != 'text'}
            prefix = ('\n\n' if pieces else '') + 'SOURCE: ' + json.dumps(meta, ensure_ascii=False) + '\nEVIDENCE:\n'
            start = cursor + len(prefix)
            pieces.append(prefix + row['text']); cursor = start + len(row['text'])
            mapping.append({**deepcopy(row), 'context_start': start, 'context_end': cursor,
                            'coordinate_scope': 'adapted_judge_context_not_article'})
        context = ''.join(pieces)
        if payload.get('SOURCE_METADATA') and payload['CONTEXT']:
            context += '\n\nSOURCE_METADATA: ' + json.dumps(payload['SOURCE_METADATA'], ensure_ascii=False)
        result = [{'role': 'system', 'content': system}, {'role': 'user', 'content':
            f'QUESTION:\n{payload["ORIGINAL QUESTION"]}\n\nCONTEXT:\n{context}\n\nReturn only the JSON object.'}]
        if any(context[r['context_start']:r['context_end']] != r['text'] for r in mapping):
            raise IdentityError('Evidence changed during rendering')
    return {'profile': profile, 'original_messages': deepcopy(messages), 'messages': result,
            'evidence_map': mapping, 'source_metadata': deepcopy(payload.get('SOURCE_METADATA')),
            'evidence_ids': [r['evidence_id'] for r in payload['CONTEXT']],
            'input_equivalent_to_training_distribution': False}


def output_diagnostics(raw):
    """Keep strict training-schema and legacy-parser diagnostics separate; never repair."""
    result = {'json_valid': False, 'pipeline_parseable': False, 'strict_schema_valid': False,
              'sufficient_boolean_only': None}
    try:
        obj = strict_json(raw); result['json_valid'] = True
        if type(obj.get('sufficient')) is bool:
            result['sufficient_boolean_only'] = obj['sufficient']
        parse_verdict(raw); result['pipeline_parseable'] = True
        result['strict_schema_valid'] = (set(obj) == {'sufficient', 'gap_items'} and
            all(set(g) == {'category', 'target', 'slot', 'description'} for g in obj['gap_items']))
    except OutputFormatError:
        pass
    return result


class JudgeRouter:
    """Place inside SourceContextBackend: only Judge uses the dedicated base/LoRA engine."""
    def __init__(self, shared_backend, judge_backend, *, profile, system=None, sink):
        if profile not in PROFILES or not callable(sink):
            raise ValueError('Explicit Judge profile and trace sink are required')
        self.shared_backend, self.judge_backend = shared_backend, judge_backend
        self.profile, self.system, self.sink = profile, system, sink
        self.last_messages = {}

    @property
    def model_weights_loaded(self):
        return bool(self.shared_backend.model_weights_loaded and self.judge_backend.model_weights_loaded)

    def generate(self, messages, *, role, config):
        if role != 'judge':
            return self.shared_backend.generate(messages, role=role, config=config)
        adapted = prepare_input(messages, self.profile, system=self.system)
        self.last_messages['judge'] = deepcopy(adapted['messages'])
        record = {**adapted, 'role': role, 'config': asdict(config), 'raw': None}
        try:
            raw = self.judge_backend.generate(adapted['messages'], role=role, config=config)
            record.update(raw=asdict(raw), diagnostics=output_diagnostics(raw))
            return raw  # The existing pipeline parser still makes the stop/Gap decision.
        except Exception as error:
            record['error_type'] = type(error).__name__
            raise
        finally:
            self.sink(record)  # A failed trace write is fatal, with no hidden retry.


class QwenJudgeBackend(TransformersChatBackend):
    """Own model instance, no adapter merge and no LoRA applied to other roles."""
    variant = 'base'
    model_weights_loaded = False
    gpu_used = False

    def generate(self, messages, *, role, config):
        if role != 'judge':
            raise IdentityError('Dedicated Judge backend cannot serve Extractor or Reasoner')
        return super().generate(messages, role=role, config=config)

    def generation_options(self, role, input_tokens):
        return {'num_beams': 1, 'use_model_defaults': False}, {
            'judge_variant': self.variant, 'greedy_explicit_kwargs': True,
            'adapter_merged': False, 'training_sequence_limit': 2048,
            'judge_identity': getattr(self, 'judge_identity', {})}

    @classmethod
    def load_variant(cls, *, base, adapter, variant, files, runtime, planned_run, config_path,
                     device, call_sink):
        if (runtime.get('gpu_execution_approved') is not True or
                not planned_run or not config_path or
                runtime.get('approved_run') != planned_run or runtime.get('approved_config') != config_path
                or runtime.get('training') is not False or runtime.get('automatic_retry') is not False):
            raise ValueError('Explicit approval for this Judge GPU batch is required')
        if variant not in {'base', 'lora'} or (variant == 'lora' and adapter is None):
            raise ValueError('Choose base or the verified independent LoRA')
        base = Path(base).resolve()
        required = {str(base / n) for n in ('config.json', 'DOWNLOAD.json', 'tokenizer_config.json')}
        if variant == 'lora':
            adapter = Path(adapter).resolve()
            required.update(str(adapter / n) for n in ('adapter_config.json', 'adapter_model.safetensors'))
        if not required <= set(files):
            raise IdentityError('Verified base/adapter file identities are required')
        for path, expected in files.items():
            if fingerprint(Path(path)) != expected:
                raise IdentityError('Judge asset changed: ' + path)
        if variant == 'lora':
            ac = json.loads((adapter / 'adapter_config.json').read_text())
            if Path(ac['base_model_name_or_path']).resolve() != base or ac['peft_type'] != 'LORA':
                raise IdentityError('Adapter belongs to a different base model')
        # A fresh Qwen instance avoids changing the shared Extractor/Reasoner model.
        result = cls.from_local(Path(base), asset_id='qwen3_4b_s2g_judge_' + variant,
            model_type='qwen3', device=device, compute_dtype='bfloat16', call_sink=call_sink)
        if variant == 'lora':
            from peft import PeftModel
            result.model = PeftModel.from_pretrained(result.model, str(adapter),
                is_trainable=False, local_files_only=True).eval()
            if any(p.requires_grad for p in result.model.parameters()):
                raise IdentityError('Judge inference must not expose trainable parameters')
        else:
            result.model.requires_grad_(False)
        result.variant = variant
        result.model_weights_loaded = result.gpu_used = True
        result.judge_identity = {'base_config_sha256': files[str(base / 'config.json')]['sha256'],
            'adapter_weights_sha256': files[str(adapter / 'adapter_model.safetensors')]['sha256']
                if variant == 'lora' else None}
        return result
