"""Offline, explicitly loaded Transformers text generation; safe to import in CPU tests."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import re
import time
from typing import Callable, Sequence

from .contracts import IdentityError, OutputFormatError, RawOutput


@dataclass(frozen=True)
class GenerationConfig:
    input_limit: int
    context_limit: int
    max_new_tokens: int

    def __post_init__(self):
        if (any(type(value) is not int or value < 1 for value in asdict(self).values())
                or self.input_limit + self.max_new_tokens > self.context_limit):
            raise ValueError("Explicit compatible input/output/context limits are required")


def generation_configs(settings: dict) -> dict[str, GenerationConfig]:
    """允许[generation.role_limits.extractor/judge]单独设置输入/上下文上限；未填沿用原值。"""
    overrides = settings.get("role_limits", {})
    if not isinstance(overrides, dict) or set(overrides) - {"extractor", "judge"}:
        raise ValueError("role_limits only supports extractor and judge")
    budgets = {}
    for role in ("setr", "extractor", "judge", "reasoner"):
        limits = overrides.get(role, {})
        if not isinstance(limits, dict) or set(limits) - {"input_limit", "context_limit"}:
            raise ValueError("Role limits only support input_limit and context_limit")
        budgets[role] = GenerationConfig(
            limits.get("input_limit", settings["input_limit"]),
            limits.get("context_limit", settings["context_limit"]),
            settings[role + "_max_new_tokens"],
        )
    return budgets


class TransformersChatBackend:
    model_weights_loaded = True
    gpu_used = True

    def generation_options(self, role: str, input_tokens: int) -> tuple[dict, dict]:
        """Independent variants may opt in; baseline kwargs and records stay unchanged."""
        return {}, {}

    @classmethod
    def from_local(cls, directory: Path, *, asset_id: str, model_type: str, device: str,
                   compute_dtype: str, call_sink: Callable[[dict], None]) -> TransformersChatBackend:
        if not re.fullmatch(r"cuda:\d+", device) or compute_dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError("Live generation requires an explicit CUDA device and dtype")
        if not directory.is_dir() or not (directory / "config.json").is_file():
            raise IdentityError("Local model directory is missing")
        import json
        metadata = json.loads((directory / "config.json").read_text())
        if metadata["model_type"] != model_type:
            raise IdentityError("Model architecture differs from the selected asset")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available() or int(device.split(":")[1]) >= torch.cuda.device_count():
            raise RuntimeError("Requested CUDA device is unavailable; no fallback or retry")
        cache = Path(__file__).resolve().parents[2] / "artifacts/cache/huggingface"
        tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True,
                                                  trust_remote_code=False, cache_dir=str(cache))
        model = AutoModelForCausalLM.from_pretrained(str(directory), local_files_only=True,
                    trust_remote_code=False, cache_dir=str(cache), dtype=getattr(torch, compute_dtype),
                    attn_implementation="sdpa")
        model.to(device).eval()
        result = cls()
        result.tokenizer, result.model, result.torch = tokenizer, model, torch
        result.asset_id, result.device, result.call_sink = asset_id, device, call_sink
        result.calls = 0
        return result

    def generate(self, messages: Sequence[dict], *, role: str, config: GenerationConfig) -> RawOutput:
        if [row["role"] for row in messages] != ["system", "user"]:
            raise IdentityError("Only system/user messages may enter this baseline")
        started = time.monotonic()
        self.calls += 1
        record = {"call": self.calls, "asset_id": self.asset_id, "role": role,
                  "messages": list(messages), "config": asdict(config), "device": self.device,
                  "do_sample": False, "decoding_scope": "greedy_engineering_smoke_not_official_quality_setting",
                  "raw": None}
        try:
            prompt = self.tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)
            record["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
            inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt", truncation=False)
            count = int(inputs["input_ids"].shape[1])
            record["input_tokens"] = count
            if count > config.input_limit or count + config.max_new_tokens > config.context_limit:
                raise OutputFormatError("Input exceeds explicit token budget; no truncation")
            eos = self.model.generation_config.eos_token_id
            stop_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
            config_eos = self.model.config.eos_token_id
            stop_ids.update((config_eos if isinstance(config_eos, list) else [config_eos]))
            stop_ids.discard(None)
            if self.tokenizer.eos_token_id is not None:
                stop_ids.add(self.tokenizer.eos_token_id)
            if "<|eot_id|>" in self.tokenizer.get_vocab():
                stop_ids.add(self.tokenizer.convert_tokens_to_ids("<|eot_id|>"))
            if not stop_ids:
                raise IdentityError("No valid EOS token identity")
            extra_kwargs, option_record = self.generation_options(role, count)
            if option_record:
                record["generation_options"] = option_record
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with self.torch.inference_mode():
                generated = self.model.generate(**inputs, do_sample=False,
                    max_new_tokens=config.max_new_tokens, eos_token_id=sorted(stop_ids),
                    pad_token_id=(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None
                                  else self.tokenizer.eos_token_id),
                    temperature=None, top_p=None, top_k=None, use_cache=True, **extra_kwargs)
            token_ids = generated[0, count:].tolist()
            raw = RawOutput(self.tokenizer.decode(token_ids, skip_special_tokens=True),
                            "stop" if token_ids and token_ids[-1] in stop_ids else "length")
            record.update(raw=asdict(raw), output_token_ids=token_ids, output_tokens=len(token_ids),
                          eos_token_ids=sorted(stop_ids), peak_allocated_bytes=self.torch.cuda.max_memory_allocated(self.device))
            return raw
        except Exception as exc:
            record["error_type"] = type(exc).__name__
            raise
        finally:
            record["elapsed_seconds"] = time.monotonic() - started
            # Sink/I/O errors are critical and propagate, with no retry.
            self.call_sink(record)
