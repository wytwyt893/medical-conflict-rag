"""CPU-only postflight: score the exact executed question IDs, retain raw history.

The historical repair runner passed all2163 option-view labels to a721-prediction
aggregate. Its shuffle_1 subtotal is correct; this independent result fixes only
the offline denominator. No historical prediction, status or score is overwritten.
"""
from collections import Counter,defaultdict
from importlib import import_module
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
R=import_module('experiments.02_research.07_treerag_reproduction.tree04_repair_v1.run_repair')


def score_exact(labels,predictions,question_ids):
    if not question_ids or len(question_ids)!=len(set(question_ids)):
        raise ValueError('Expected question IDs must be unique and nonempty')
    actual=[r['question_id'] for r in predictions]
    if len(actual)!=len(question_ids) or len(set(actual))!=len(actual) or set(actual)!=set(question_ids):
        raise ValueError('Missing/duplicate/foreign prediction; do not change denominator')
    wanted=set(question_ids);matched=[r for r in labels if r['question_id'] in wanted]
    if len(matched)!=len(wanted) or len({r['question_id'] for r in matched})!=len(wanted):
        raise ValueError('Missing/duplicate score labels for executed questions')
    score=R.M.R.BASE.task.score_rows(matched,predictions)
    if score['denominator']!=len(question_ids) or score['counts'].get('missing',0):
        raise ValueError('Offline score cohort changed')
    return score


def audit(run):
    plan,approval,old=R.validate(run)
    gpu=run/'gpu_run_01';status=json.loads((gpu/'status.json').read_text())
    if status['state']!='completed' or status['completed']!=32 or approval['approved'] or not approval['closed']:
        raise ValueError('Only accept the completed, closed32-question repair batch')
    protected={str(p):R.M.S.identity(p) for p in gpu.rglob('*') if p.is_file()}
    original=R.M.R.read_rows(Path(plan['source_run'])/'gpu_run_01/predictions.jsonl')
    repairs=R.M.R.read_rows(gpu/'predictions.jsonl')
    merged=R.merge_repair(original,repairs,plan['question_ids'])
    if merged!=R.M.R.read_rows(gpu/'merged_predictions_721.jsonl'):raise ValueError('Merged predictions differ from original+32replacements')
    ids=[r['question_id'] for r in original];repair_ids=set(plan['question_ids'])
    unchanged=sum(a==b for a,b in zip(original,merged) if a['question_id'] not in repair_ids)
    if unchanged!=689:raise ValueError('An unrelated historical question changed')
    labels=R.M.R.read_rows(R.M.R.BASE.task.local(old['downstream_configuration']['evaluation_labels']))
    before=score_exact(labels,original,ids);after=score_exact(labels,merged,ids)
    subset=score_exact(labels,repairs,plan['question_ids'])
    if subset!=json.loads((gpu/'evaluation_32.json').read_text()):raise ValueError('Repair subset score disagrees')
    saved=json.loads((gpu/'evaluation_merged_721.json').read_text())
    if saved['per_variant']['shuffle_1']!=after['per_variant']['shuffle_1']:raise ValueError('Historical shuffle_1 subtotal disagrees')
    outcomes={r['question_id']:r['status'] for r in subset['details']}
    causes=defaultdict(Counter)
    for r in R.M.R.read_rows(Path(plan['source_run'])/'cpu_acceptance_01/invalid_cases.jsonl'):
        causes[r['cause']][outcomes[r['question_id']]]+=1
    finishes=Counter();roles=Counter();token_in=token_out=0;invalid_calls={};call_errors=[]
    for line in (gpu/'model_calls.jsonl').open():
        r=json.loads(line)
        if r['question_id'] not in repair_ids or r['physical_gpu']!=0:raise ValueError('Foreign repair generation')
        roles[r['role']]+=1;token_in+=r.get('input_tokens',0);token_out+=r.get('output_tokens',0)
        if r.get('raw'):finishes[r['raw']['finish_reason']]+=1
        if r.get('error_type'):call_errors.append(dict(question_id=r['question_id'],role=r['role'],error_type=r['error_type']))
        if outcomes[r['question_id']]=='invalid':invalid_calls[r['question_id']]=r
    if dict(roles)!=status['model_calls'] or (token_in,token_out)!=(status['input_tokens'],status['output_tokens']):raise ValueError('Cost accounting differs')
    invalid=[]
    for pred in repairs:
        if outcomes[pred['question_id']]!='invalid':continue
        call=invalid_calls[pred['question_id']]
        invalid.append(dict(question_id=pred['question_id'],stop_reason=pred['stop_reason'],role=call['role'],
            input_tokens=call.get('input_tokens'),output_tokens=call.get('output_tokens'),raw=call.get('raw'),
            interpretation='SetR used answer-option letters B/D/A/C instead of numeric passage IDs; no source IDs guessed or converted'))
    out=run/'cpu_acceptance_01';out.mkdir(exist_ok=False)
    R.M.S.write(out/'evaluation_721.json',after)
    R.M.write_rows(out/'remaining_invalid.jsonl',invalid)
    for path,expected in protected.items():
        if R.M.S.identity(Path(path))!=expected:raise ValueError('Raw repair files changed')
    receipt=dict(status='cpu_scoring_and_merge_acceptance_passed',question_count=721,repair_count=32,
        unchanged_other_predictions=unchanged,before={k:before[k] for k in ['denominator','counts','accuracy']},
        after={k:after[k] for k in ['denominator','counts','accuracy']},
        repaired_subset={k:subset[k] for k in ['denominator','counts','accuracy']},
        old_cause_to_new_outcome={k:dict(v) for k,v in causes.items()},generation_roles=dict(roles),
        finish_reasons=dict(finishes),model_call_errors=call_errors,
        elapsed_seconds=status['elapsed_seconds'],input_tokens=token_in,output_tokens=token_out,
        peak_allocated_gib=status['peak_allocated_bytes']/2**30,peak_reserved_gib=status['peak_reserved_bytes']/2**30,
        raw_files_unchanged=True,protected_raw_files=protected,
        corrected_score_file=str(out/'evaluation_721.json'),
        offline_bug=dict(reason='all3 option-view labels passed to721 shuffle_1 predictions',
            original_report_denominator=saved['denominator'],correct_denominator=721,
            other_1442_unexecuted_views_are_not_missing_tests=True,original_wrong_aggregate_preserved=True),
        code=R.M.S.identity(Path(__file__)),gpu_calls=0,api_calls=0,medical_support_accuracy=None)
    R.M.S.write(out/'receipt.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ['protected_raw_files','code']},ensure_ascii=False))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--run',type=Path,required=True)
    args=a.parse_args();args.run.resolve().relative_to(R.ROOT/'artifacts/runs/02_research/07_treerag_reproduction')
    audit(args.run.resolve())
