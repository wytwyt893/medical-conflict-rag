#!/usr/bin/env python3
"""Original Qwen Extractor Joint A vs document-wise B on frozen SciFact Dev."""
import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

ROOT = Path('/data/wyt/medical_conflict_rag')
SCI = ROOT / 'artifacts/datasets/scifact_official_v1/extractor_ab_prepared_v1/manifest.jsonl'
OLD = ROOT / 'artifacts/runs/02_research/extractor_validation_20261125_01/evaluation_abc_v1/prepared/sample_01.json'
OUT = ROOT / 'artifacts/datasets/scifact_official_v1/extractor_ab_gold_eval_v2'
MODEL = ROOT / 'artifacts/models/qwen3_4b_instruct_2507/modelscope_20261030_01'
KEYS = ('input_limit', 'context_limit', 'max_new_tokens')


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def dump_once(p, obj):
    content = json.dumps(obj, ensure_ascii=False, indent=2) + '\n'
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        assert p.read_text(encoding='utf-8') == content, f'Existing file differs: {p}'
    else:
        p.write_text(content, encoding='utf-8')


def hash_obj(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def get_original_config(old):
    """Read frozen Extractor config; never bypass call-ref SHA checks."""
    cfg = old.get("config")

    if isinstance(cfg, dict) and "extractor" in cfg:
        cfg = cfg["extractor"]

    assert isinstance(cfg, dict), (
        "Frozen Extractor config is not a dictionary: "
        + repr(cfg)
    )

    assert all(k in cfg for k in KEYS), (
        "Frozen config lacks GenerationConfig fields: "
        + repr(cfg)
    )

    result = {k: cfg[k] for k in KEYS}

    assert all(
        type(v) is int and v > 0
        for v in result.values()
    )

    assert result["context_limit"] >= result["input_limit"]

    print("Config source: frozen prepared/sample_01.json")
    print("Extractor GenerationConfig:", result)

    return result


def messages(system, question, sentences, documents):
    metadata = {
        'documents': [
            {
                'document_id': 'scifact:' + d['document_id'],
                'title': d['title'],
                'publication_date_as_released': None,
                'publication_year_as_released': None,
                'confirmed_guideline_version': None,
                'effective_date': None,
                'version_relationship': None,
            }
            for d in documents
        ],
        'candidate_sources': [
            {
                'candidate_id': 'scifact:' + d['document_id'] + ':abstract',
                'document_id': 'scifact:' + d['document_id'],
                'section_path': [],
            }
            for d in documents
        ],
    }

    user = {
        'ORIGINAL QUESTION': question,
        'SENTENCES': sentences,
        'SOURCE_METADATA': metadata,
    }

    return [
        {'role': 'system', 'content': system},
        {
            'role': 'user',
            'content': json.dumps(user, ensure_ascii=False),
        },
    ]


def prepare():
    old = load(OLD)
    system = old['parts'][0]['B']['messages'][0]['content']

    assert hashlib.sha256(system.encode()).hexdigest() == (
        '33a8902f6c10c4f362394a325896d3cafee40576794ca16e3bace48e03b3a610'
    )

    config = get_original_config(old)

    rows = [
        json.loads(s)
        for s in SCI.read_text(encoding='utf-8').splitlines()
        if s.strip()
    ]

    assert len(rows) == 22
    assert len({str(r['claim_id']) for r in rows}) == 22

    plan = {
        'model': str(MODEL),
        'config': config,
        'system_sha256': hashlib.sha256(system.encode()).hexdigest(),
        'samples': [],
    }

    ntasks = 0

    for r in rows:
        documents = r['documents']
        claim_id = str(r['claim_id'])

        question = (
            'Does the scientific evidence support or contradict '
            'this claim? ' + r['claim']
        )

        all_sents = []
        registry = {}
        by_doc = {}

        for d in documents:
            did = d['document_id']
            local = []

            for offset, text in enumerate(d['sentences']):
                sid = len(all_sents) + 1

                entry = {
                    'id': sid,
                    'candidate_id': 'scifact:' + did + ':abstract',
                    'text': text,
                }

                all_sents.append(entry)
                local.append(entry)
                registry[str(sid)] = [did, offset]

            by_doc[did] = local

        assert len(all_sents) > 0

        # A: all documents in one Extractor call.
        tasks = [{
            'variant': 'A',
            'doc_id': None,
            'messages': messages(
                system, question, all_sents, documents
            ),
            'allowed_ids': [s['id'] for s in all_sents],
        }]

        # B: each document in its own Extractor call.
        # Keep the original global sentence IDs.
        for d in documents:
            tasks.append({
                'variant': 'B',
                'doc_id': d['document_id'],
                'messages': messages(
                    system,
                    question,
                    by_doc[d['document_id']],
                    [d],
                ),
                'allowed_ids': [
                    s['id'] for s in by_doc[d['document_id']]
                ],
            })

        for task in tasks:
            # Gold may exist in the evaluation plan,
            # but must never enter a model request.
            assert 'gold_rationale_sets' not in json.dumps(
                task['messages']
            )
            assert len(task['allowed_ids']) == len(
                set(task['allowed_ids'])
            )

            task['request_sha256'] = hash_obj({
                'messages': task['messages'],
                'config': config,
            })

        ntasks += len(tasks)

        plan['samples'].append({
            'claim_id': claim_id,
            'registry': registry,
            'gold_rationale_sets': r['gold_rationale_sets'],
            'tasks': tasks,
        })

    assert ntasks == 82, ntasks
    assert sum(
        len(s['registry']) for s in plan['samples']
    ) == 544

    dump_once(OUT / 'plan.json', plan)

    print('CPU prepared: 22 claims')
    print('Joint A calls: 22')
    print('Document-wise B calls: 60')
    print('Total model calls: 82')
    print('GenerationConfig:', config)
    print('Original system sha256:', plan['system_sha256'])
    print('Frozen plan:', OUT / 'plan.json')

    return plan


def result_path(claim_id, task):
    suffix = (
        'joint'
        if task['variant'] == 'A'
        else 'doc_' + task['doc_id']
    )

    return (
        OUT / 'results' / task['variant']
        / f'claim_{claim_id}_{suffix}.json'
    )


def evaluate(plan):
    totals = {
        'A': {'correct': 0, 'pred': 0, 'gold': 0},
        'B': {'correct': 0, 'pred': 0, 'gold': 0},
    }

    sample_rows = []

    for sample in plan['samples']:
        cid = sample['claim_id']
        pred = {'A': set(), 'B': set()}

        for task in sample['tasks']:
            item = load(result_path(cid, task))

            assert item['request_sha256'] == (
                task['request_sha256']
            )
            assert item['strict_valid'] is True

            for sid in item['ids']:
                doc_id, offset = sample['registry'][str(sid)]
                pred[task['variant']].add((doc_id, offset))

        gold = sample['gold_rationale_sets']

        gold_total = sum(
            len(group)
            for groups in gold.values()
            for group in groups
        )

        for variant in ('A', 'B'):
            correct = set()

            for doc_id, groups in gold.items():
                doc_pred = {
                    offset
                    for d, offset in pred[variant]
                    if d == doc_id
                }

                for group in groups:
                    # A partial rationale set earns no credit.
                    if set(group).issubset(doc_pred):
                        correct.update(
                            (doc_id, ix) for ix in group
                        )

            count = totals[variant]
            count['correct'] += len(correct)
            count['pred'] += len(pred[variant])
            count['gold'] += gold_total

        sample_rows.append({
            'claim_id': cid,
            'A_count': len(pred['A']),
            'B_count': len(pred['B']),
        })

    scored = {}

    for variant, x in totals.items():
        scored[variant] = {
            **x,
            'precision': (
                x['correct'] / x['pred']
                if x['pred'] else 0.0
            ),
            'recall': (
                x['correct'] / x['gold']
                if x['gold'] else 0.0
            ),
        }

    report = {
        'metric': (
            'SciFact rationale sentence selection-only '
            '(complete Gold sets)'
        ),
        'counting': 'micro',
        'results': scored,
        'cases': sample_rows,
        'note': (
            'Not full SciFact label+selection leaderboard metrics'
        ),
    }

    dump_once(OUT / 'report.json', report)

    print('\n===== SciFact Sentence Selection-only =====')

    for variant, x in scored.items():
        print(
            f"{variant}: "
            f"Precision={x['precision']:.4f}, "
            f"Recall={x['recall']:.4f} "
            f"(correct={x['correct']}, "
            f"predicted={x['pred']}, "
            f"gold={x['gold']})"
        )

    print('Report:', OUT / 'report.json')


def run(plan, max_claims):
    import torch

    from medical_conflict_rag.generation import (
        TransformersChatBackend
    )
    from medical_conflict_rag.model_ports import GenerationConfig
    from medical_conflict_rag.s2g_judge import strict_json

    assert torch.cuda.is_available()

    def sink(record):
        with (OUT / 'model_calls.jsonl').open(
            'a', encoding='utf-8'
        ) as f:
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    default=str,
                ) + '\n'
            )

    backend = TransformersChatBackend.from_local(
        MODEL,
        asset_id='qwen3_4b_instruct_2507',
        model_type='qwen3',
        device='cuda:0',
        compute_dtype='bfloat16',
        call_sink=sink,
    )

    cfg = GenerationConfig(**plan['config'])
    subset = (
        plan['samples'][:max_claims]
        if max_claims
        else plan['samples']
    )

    for i, sample in enumerate(subset, 1):
        for task in sample['tasks']:
            path = result_path(sample['claim_id'], task)

            if path.exists():
                saved = load(path)
                assert saved['request_sha256'] == (
                    task['request_sha256']
                )
                assert saved['strict_valid'] is True, (
                    'Prior invalid output', path
                )
                continue

            print(
                f"[{i}/{len(subset)}] "
                f"Claim {sample['claim_id']} "
                f"{task['variant']} "
                f"{task['doc_id'] or 'joint'}",
                flush=True,
            )

            with torch.inference_mode():
                raw = backend.generate(
                    task['messages'],
                    role='extractor',
                    config=cfg,
                )

            try:
                obj = strict_json(raw)
                ids = obj['evidence_global_ids']

                assert isinstance(ids, list)
                assert all(type(sid) is int for sid in ids)
                assert len(ids) == len(set(ids))
                assert set(ids) <= set(task['allowed_ids'])

                valid, error = True, None

            except Exception as exc:
                ids = None
                valid = False
                error = f'{type(exc).__name__}: {exc}'

            record = {
                'claim_id': sample['claim_id'],
                'variant': task['variant'],
                'document_id': task['doc_id'],
                'request_sha256': task['request_sha256'],
                'ids': ids,
                'strict_valid': valid,
                'error': error,
                'raw': asdict(raw),
            }

            dump_once(path, record)

            if not valid:
                raise RuntimeError(
                    f'Invalid Extractor JSON saved: '
                    f'{path}: {error}'
                )

            print('  selected:', len(ids), flush=True)

    complete = all(
        result_path(s['claim_id'], t).is_file()
        for s in plan['samples']
        for t in s['tasks']
    )

    if complete:
        evaluate(plan)
    else:
        print(
            'Partial smoke completed; '
            'no incomplete-sample P/R reported.'
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--run',
        action='store_true',
        help='Load GPU model and run frozen calls',
    )
    parser.add_argument(
        '--max-claims',
        type=int,
        default=0,
        help='0 means all 22; otherwise first N for smoke',
    )

    args = parser.parse_args()
    assert 0 <= args.max_claims <= 22

    plan = prepare()

    if args.run:
        run(plan, args.max_claims)
