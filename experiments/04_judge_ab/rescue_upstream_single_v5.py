#!/usr/bin/env python3
"""Only rescue the 18 incomplete upstream trajectories.
62 completed trajectories and original run files are read-only.
No Judge, Reasoner, Gold or Oracle context.
"""
import argparse
import importlib.util
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path('/data/wyt/medical_conflict_rag')
DIR = ROOT / 'experiments/04_judge_ab'
PILOT = DIR / 'pilot_candidates_20261201_01'
ORIGINAL = PILOT / 'upstream80_force4_rankpages_v1'
RESCUE = PILOT / 'upstream_single_v5'
V2 = DIR / 'collect_upstream80_terminal_v2.py'

sys.path.insert(0, str(ROOT / 'src'))

from medical_conflict_rag.adapters import (
    parse_selection, parse_extraction
)
from medical_conflict_rag.contracts import (
    RawOutput, OutputFormatError
)
from medical_conflict_rag.generation import GenerationConfig
from medical_conflict_rag.model_ports import (
    _messages, EXTRACTOR_SYSTEM_PROMPT
)


def rows(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_modules():
    spec = importlib.util.spec_from_file_location(
        'upstream_v2_local', V2
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Missing V2: {V2}')

    V = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(V)

    L = V.load_legacy()
    V.patch_legacy(L)
    return L


def select_failed():
    original = list(rows(
        ORIGINAL / 'question_results.jsonl'
    ))

    assert len(original) == 80
    assert len({
        r['question_id'] for r in original
    }) == 80

    failed = {
        r['question_id']
        for r in original
        if not r['complete_four_turns']
    }

    assert len(failed) == 18, (
        f'Expected 18 failures, got {len(failed)}'
    )

    target = (
        'tempomed:74b6f2246dd44df0612e3e1b24d56f6837d6428c:idx:722'
    )
    assert target in failed, 'Target is not an original failed question'
    failed = {target}

    print(
        '[RESCUE] Failed questions:',
        dict(Counter(
            r['benchmark'] for r in original
            if r['question_id'] in failed
        )),
        flush=True
    )
    return failed


def patch(L, failed):
    original_preflight = L.preflight
    OriginalPorts = L.ModelPorts
    original_collect = L.collect_one

    def preflight_filtered(args):
        questions, cfg, assets, models, paths = (
            original_preflight(args)
        )
        selected = [
            r for r in questions
            if r['question_id'] in failed
        ]

        assert len(selected) == 1

        print(
            '[RESCUE] Selected 1/80; '
            '62 original successes untouched',
            flush=True
        )

        return selected, cfg, assets, models, paths

    class RescuePorts(OriginalPorts):

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.setr_note = None
            self.extractor_note = None

        def select(self, question, candidates):
            self.setr_note = {
                'mode': 'original',
                'fallback': False,
            }
            self.extractor_note = None

            raw = super().select(question, candidates)

            try:
                parse_selection(raw, len(candidates))
                return raw
            except OutputFormatError as exc:
                self.setr_note = {
                    'mode': 'concise_numeric_retry',
                    'fallback': True,
                    'original_error': str(exc),
                    'original_finish_reason':
                        raw.finish_reason,
                }

            system = (
                'Your task is evidence passage selection, '
                'NOT answering a multiple-choice question. '
                'Select passages ONLY by numeric indices [1]..[20]. '
                'Never output answer-choice letters A/B/C/D/E. '
                'Respond in exactly ONE LINE: '
                '### Final Selection: [1] [2] '
                '(use actual numeric passage indices '
                '1..N). If none, respond exactly: '
                '### Final Selection: []. '
                'Do not explain your choices; '
                'no text before or after the line.'
            )

            # Remove answer options ONLY for SetR fallback.
            # Keep the original question in all other roles.
            stem = question.split('\nOptions:', 1)[0].strip()

            passages = '\n\n'.join(
                f'[{i}] {c.text}'
                for i, c in enumerate(candidates, 1)
            )

            messages = [
                {
                    'role': 'system',
                    'content': system,
                },
                {
                    'role': 'user',
                    'content': (
                        f'QUESTION TOPIC: {stem}\n\n'
                        f'PASSAGES:\n{passages}\n\n'
                        'Only the final line:'
                    ),
                },
            ]

            c = self.selector.config
            limits = GenerationConfig(
                c.input_limit,
                c.context_limit,
                1536,
            )

            retried = self.selector.backend.generate(
                messages,
                role='setr',
                config=limits,
            )

            # Strict original parser; no output repair.
            try:
                parse_selection(retried, len(candidates))
            except OutputFormatError as exc:
                print('[V4 RETRY ERROR]', str(exc), flush=True)
                print('[V4 RETRY FINISH]', retried.finish_reason, flush=True)
                print('[V4 RETRY TAIL]', repr(retried.text[-800:]), flush=True)
                raise
            return retried

        def _batch_messages(self, question, sentences):
            payload = [
                {
                    'id': s.local_id,
                    'candidate_id': s.candidate_id,
                    'text': s.text,
                }
                for s in sentences
            ]

            return _messages(
                EXTRACTOR_SYSTEM_PROMPT,
                question,
                'SENTENCES',
                payload,
            )

        def _tokens(self, question, sentences):
            tok = self.roles.backend.tokenizer

            prompt = tok.apply_chat_template(
                self._batch_messages(
                    question, sentences
                ),
                tokenize=False,
                add_generation_prompt=True,
            )

            return len(
                tok(
                    prompt,
                    add_special_tokens=False
                )['input_ids']
            )

        def _extract_piece(self, question, subset, audit):
            # Actual token-counted microbatch policy.
            if (
                len(subset) > 32
                or self._tokens(question, subset) > 12000
            ):
                if len(subset) == 1:
                    raise OutputFormatError(
                        'Single sentence exceeds '
                        '12k input-token microbatch limit'
                    )

                mid = len(subset) // 2
                return (
                    self._extract_piece(
                        question, subset[:mid], audit
                    )
                    + self._extract_piece(
                        question, subset[mid:], audit
                    )
                )

            audit['microbatches'] += 1

            raw = self.roles.extract(
                question, subset
            )

            try:
                return list(
                    parse_extraction(raw, subset)
                )
            except OutputFormatError:
                audit['splits_on_invalid_output'] += 1

                if len(subset) == 1:
                    raise

                mid = len(subset) // 2
                return (
                    self._extract_piece(
                        question, subset[:mid], audit
                    )
                    + self._extract_piece(
                        question, subset[mid:], audit
                    )
                )

        def extract(self, question, sentences):
            self.extractor_note = {
                'mode': 'original',
                'fallback': False,
            }

            # Use original joint extraction when feasible.
            if (
                len(sentences) <= 80
                and self._tokens(
                    question, sentences
                ) <= 24000
            ):
                raw = super().extract(
                    question, sentences
                )

                try:
                    parse_extraction(raw, sentences)
                    return raw
                except OutputFormatError as exc:
                    reason = str(exc)
            else:
                reason = (
                    'proactive_length_safe_microbatch'
                )

            audit = {
                'mode':
                    'microbatched_original_extractor',
                'fallback': True,
                'original_issue': reason,
                'microbatches': 0,
                'splits_on_invalid_output': 0,
                'total_sentences': len(sentences),
                'batch_max_sentences': 32,
                'batch_max_input_tokens': 12000,
            }

            picked = self._extract_piece(
                question, tuple(sentences), audit
            )

            unique = {
                s.local_id for s in picked
            }

            # Restore original global sentence ID order.
            ids = [
                s.local_id for s in sentences
                if s.local_id in unique
            ]

            self.extractor_note = audit

            # Assembled from genuine Qwen microbatch
            # selections; individual raw calls are logged.
            return RawOutput(
                json.dumps({
                    'evidence_global_ids': ids
                }),
                'stop',
            )

    class TraceRecorder:
        def __init__(self, actual, ports):
            self.actual = actual
            self.ports = ports

        def write(self, line):
            t = json.loads(line)

            t['rescue_recording'] = {
                'version': 'rescue18_v1',
                'setr': (
                    self.ports.setr_note
                    if t.get('setr_raw')
                    else None
                ),
                'extractor': (
                    self.ports.extractor_note
                    if t.get('extractor_raw')
                    else None
                ),
            }

            return self.actual.write(
                json.dumps(
                    t, ensure_ascii=False
                ) + '\n'
            )

        def flush(self):
            self.actual.flush()

    def collect_marked(
        question, ports, index,
        encoder, loop, stream
    ):
        recorder = TraceRecorder(
            stream, ports
        )
        return original_collect(
            question, ports,
            index, encoder, loop, recorder
        )

    L.preflight = preflight_filtered
    L.ModelPorts = RescuePorts
    L.collect_one = collect_marked
    L.OUT = RESCUE


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        'action',
        choices=['preflight', 'run']
    )
    ap.add_argument(
        '--allow-wiki-share',
        action='store_true'
    )

    for key in ('health', 'tempo', 'hotpot'):
        ap.add_argument(
            '--corpus-' + key,
            default=None
        )

    args = ap.parse_args()

    assert args.allow_wiki_share, (
        'Specify --allow-wiki-share'
    )

    failed = select_failed()
    L = load_modules()
    patch(L, failed)

    if args.action == 'preflight':
        L.preflight(args)

        if RESCUE.exists():
            print(
                '[WARN] Rescue output exists:',
                RESCUE
            )
        else:
            print(
                '[READY] 18 failed only; '
                'original run read-only',
                flush=True
            )

    else:
        assert not RESCUE.exists(), (
            f'Output exists: {RESCUE}'
        )

        L.run(args)

        complete = list(rows(
            RESCUE / 'question_results.jsonl'
        ))
        assert len(complete) == 1

        succeeded = sum(
            x['complete_four_turns']
            for x in complete
        )

        print(
            '[RESCUE RESULT]',
            succeeded,
            '/1 four-turn complete',
            flush=True
        )


if __name__ == '__main__':
    main()
