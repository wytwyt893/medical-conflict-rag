"""Versioned CPU navigation-label validation; old model outputs/decisions stay intact."""
from copy import deepcopy
from importlib import import_module
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
V = import_module('experiments.02_research.07_treerag_reproduction.qwen38_local.review_rows')


def validate_variant(payload, source, original, registry):
    """Accept only traceable topic wording variants; never fix or suppress a clinical error."""
    errors, proofs = [], []
    for error in original['errors']:
        match = V.variant_match(error, payload, source['spans'])
        if match is None:
            errors.append(deepcopy(error))
        else:
            proof = V.anchored_quote(source['spans'][error['ref']], match.start(), match.end(), registry)
            proofs.append(dict(original_error=deepcopy(error), proof=proof,
                               ref_unchanged=error['ref'], label_unchanged='rapid_antigen_testing'))
    return dict(validator='navigation_topic_literal_v2', original_errors=deepcopy(original['errors']),
        remaining_errors=errors, topic_literal_proofs=proofs,
        source_checks_passed=original.get('schema_valid') is True and not errors,
        hard_filter_allowed=False, human_verified=False, medical_accuracy=None)


def export(run, output):
    plan, _, _, sources = V.M.validate(run)
    if json.loads((run / 'gpu_approval.json').read_text())['closed'] is not True:
        raise ValueError('Only a completed closed batch can be exported')
    results = V.S.rows(run / 'gpu_run_01/final_ledger_106.jsonl')
    original_sha = V.S.identity(run / 'gpu_run_01/final_ledger_106.jsonl')
    candidates, _, _ = V.C.inputs(); registry = V.C.U.SpanRegistry(candidates)
    records = []
    for result in results:
        source = sources[result['unit_id']]
        v = validate_variant(result['payload'], source, result['validation'], registry)
        records.append(dict(unit_id=result['unit_id'], document_id=source['unit']['document_id'],
            parent_chunk_ids=source['unit']['parent_chunk_ids'], equivalence_id=source['unit']['equivalence_id'],
            original_source_gate_passed=result['accepted_by_source_gate'],
            topics=deepcopy(result['payload']['topics']), observed_conditions=deepcopy(result['payload']['observed_conditions']),
            condition_omission_candidates=result['validation']['lexical_omission_candidates'],
            conditions_complete=None, source_file_hash=source['unit']['source_key'][3],
            model=plan['model_repo'], revision=plan['model_revision'], intended_use='optional_navigation_only', **v))
    if len(records) != 106 or len({r['unit_id'] for r in records}) != 106:
        raise ValueError('Navigation export lost or duplicated a row')
    output.mkdir(parents=True, exist_ok=False)
    V.M.write_rows(output / 'navigation_labels.jsonl', records)
    V.S.write(output / 'receipt.json', dict(validator='navigation_topic_literal_v2', rows=106,
        original_passed=sum(r['original_source_gate_passed'] for r in records),
        new_literal_source_checks_passed=sum(r['source_checks_passed'] for r in records),
        topic_variant_rows=sum(bool(r['topic_literal_proofs']) for r in records),
        original_ledger=original_sha, hard_filter_allowed=False, human_verified=False,
        model_calls=0, GPU_calls=0, API_calls=0, code=V.C.P.record(Path(__file__))))
    assert V.S.identity(run / 'gpu_run_01/final_ledger_106.jsonl') == original_sha
    print('CPU navigation labels:', len(records), 'original pass=', sum(r['original_source_gate_passed'] for r in records),
          'v2 literal/source checks=', sum(r['source_checks_passed'] for r in records), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if not a.output.resolve().is_relative_to(V.M.BASE):
        p.error('Use a new independent Tree result directory')
    export(a.run.resolve(), a.output.resolve())
