"""Exact executed cohort scoring: three option views must not triple denominator."""
from importlib import import_module
import unittest

S=import_module('experiments.02_research.07_treerag_reproduction.tree04_repair_v1.score_repair')


def fixture():
    labels=[dict(question_id=f'synthetic:idx:{i}:view:{view}',variant=view,correct_display_option='A')
            for i in range(2) for view in ['original','shuffle_1','shuffle_2']]
    ids=[r['question_id'] for r in labels if r['variant']=='shuffle_1']
    predictions=[dict(question_id=ids[0],answer={'answer':'A'}),dict(question_id=ids[1],answer=None)]
    return labels,predictions,ids


class RepairScoreTests(unittest.TestCase):
    def test_extra_unexecuted_views_do_not_enter_denominator_or_missing_count(self):
        labels,predictions,ids=fixture();r=S.score_exact(labels,predictions,ids)
        self.assertEqual(r['denominator'],2);self.assertEqual(r['counts'],dict(correct=1,invalid=1))
        self.assertEqual(r['accuracy'],0.5);self.assertEqual(set(r['per_variant']),{'shuffle_1'})

    def test_missing_prediction_cannot_be_removed_from_denominator(self):
        labels,predictions,ids=fixture()
        with self.assertRaises(ValueError):S.score_exact(labels,predictions[:1],ids)

    def test_duplicate_or_foreign_predictions_fail(self):
        labels,predictions,ids=fixture()
        for rows in [[predictions[0],predictions[0]],predictions+[dict(question_id='foreign',answer='A')]]:
            with self.assertRaises(ValueError):S.score_exact(labels,rows,ids)

    def test_missing_or_duplicate_matching_gold_fails(self):
        labels,predictions,ids=fixture()
        for rows in [[r for r in labels if r['question_id']!=ids[0]],labels+[labels[1]]]:
            with self.assertRaises(ValueError):S.score_exact(rows,predictions,ids)

    def test_abstention_remains_in_full_denominator(self):
        labels,predictions,ids=fixture();predictions[1]['answer']={'answer':'E'}
        r=S.score_exact(labels,predictions,ids)
        self.assertEqual(r['counts'],dict(correct=1,unknown=1));self.assertEqual(r['denominator'],2)


if __name__=='__main__':unittest.main()
