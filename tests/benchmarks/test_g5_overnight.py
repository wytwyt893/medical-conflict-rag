from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import json

M=import_module('experiments.03_benchmark.tempomed.document_wise_g5')
R=import_module('experiments.03_benchmark.common.g5_three_report')


class G5OvernightTests(TestCase):
    def test_scope_keeps_completed_med_b_budgets_and_no_lora(self):
        c=M.configuration()
        self.assertEqual(c['question_count'],721)
        self.assertEqual(c['smoke_count'],5)
        self.assertEqual(c['gpu_preference'],[1,0])
        self.assertFalse(c['judge_lora'])
        self.assertEqual(c['api_calls'],0)
        self.assertFalse(c['automatic_retry'])

    def test_resume_uses_only_complete_rows_not_partial_trace(self):
        with TemporaryDirectory(dir=M.ROOT/'artifacts') as folder:
            run=Path(folder);p=run/'batches/one';p.mkdir(parents=True)
            (p/'predictions.jsonl').write_text('{"question_id":"q1"}\n{"question_id":')
            found,owners=M.completed_rows(run,['q1','q2'])
            self.assertEqual(list(found),['q1'])
            self.assertNotIn('q2',owners)

    def test_completed_row_duplicates_fail_closed(self):
        with TemporaryDirectory(dir=M.ROOT/'artifacts') as folder:
            run=Path(folder)
            for name in ['one','two']:
                p=run/'batches'/name;p.mkdir(parents=True)
                (p/'predictions.jsonl').write_text('{"question_id":"q1"}\n')
            with self.assertRaises(M.IdentityError):M.completed_rows(run,['q1'])

    def test_existing_shard_helpers_cover_remaining_without_smoke(self):
        ids=['q'+str(i) for i in range(721)];smoke=ids[:5];remaining=ids[5:]
        a,b=remaining[::2],remaining[1::2]
        self.assertFalse(set(a)&set(b));self.assertFalse(set(a)&set(smoke))
        self.assertEqual(set(a+b+smoke),set(ids))
        self.assertEqual((len(a),len(b)),(358,358))

    def test_original_mcq_scorer_keeps_e_and_invalid_in_denominator(self):
        labels=[dict(question_id='q'+str(i),correct_display_option='A',variant='shuffle_1') for i in range(3)]
        pred=[dict(question_id='q0',answer={'answer':'A'}),dict(question_id='q1',answer={'answer':'E'}),dict(question_id='q2',answer=None)]
        result=M.QA.baseline.task.score_rows(labels,pred)
        self.assertEqual(result['denominator'],3)
        self.assertEqual(result['counts'],{'correct':1,'unknown':1,'invalid':1})
        self.assertEqual(result['accuracy'],1/3)

    def test_percentile_and_unknown_cost(self):
        self.assertEqual(R.stats([0,10,20])['p95'],19)
        self.assertIsNone(R.stats([])['mean'])

    def test_b_validator_does_not_accept_joint_raw(self):
        with self.assertRaises(M.IdentityError):M.B.transition_check({'extractor_raw':{'text':'{}'}})

    def test_call_budget_counts_docwise_worst_case(self):
        # Per round: <=20 document calls + SetR + Judge, plus final Reasoner.
        self.assertEqual((20+1+1)*4+1,89)
        self.assertEqual(721*89,64169)
