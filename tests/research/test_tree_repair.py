"""Independent repair cohort, unchanged valid rows and new-approval gates, CPU only."""
from importlib import import_module
from pathlib import Path
from copy import deepcopy
import json
import tempfile
import unittest
from unittest.mock import patch

R=import_module('experiments.02_research.07_treerag_reproduction.tree04_repair_v1.run_repair')


def source():
    return [dict(question_id='synthetic_q'+str(i),answer=None if i<32 else dict(answer='E' if i<39 else 'C',citation_ids=[]),
                 stop_reason='invalid_setr_output' if i<32 else 'sufficient',final_evidence=[])
            for i in range(721)]


class TreeRepairTests(unittest.TestCase):
    def test_only_invalid32_are_selected_not_abstentions_or_other_wrong_answers(self):
        data=source();ids=R.selected_ids(data)
        self.assertEqual(ids,[x['question_id'] for x in data[:32]])
        self.assertNotIn(data[32]['question_id'],ids)

    def test_source_scope_duplicate_or_invalid_count_change_is_rejected(self):
        for change in ['missing','duplicate','count']:
            data=source()
            if change=='missing':data.pop()
            elif change=='duplicate':data[-1]['question_id']=data[-2]['question_id']
            else:data[0].update(answer=dict(answer='C'),stop_reason='sufficient')
            with self.subTest(change=change),self.assertRaises(ValueError):R.selected_ids(data)

    def test_merged_view_replaces32_and_retains_exact_other689(self):
        data=source();original=deepcopy(data);ids=R.selected_ids(data)
        repaired=[dict(question_id=q,answer=dict(answer='D',citation_ids=[])) for q in reversed(ids)]
        merged=R.merge_repair(data,repaired,ids)
        self.assertEqual([p['question_id'] for p in merged],[p['question_id'] for p in data])
        self.assertEqual(merged[32:],original[32:]);self.assertEqual(data,original)
        self.assertTrue(all(p['answer']['answer']=='D' for p in merged[:32]))

    def test_missing_duplicate_foreign_repair_or_changed_cohort_is_rejected(self):
        original=source();ids=R.selected_ids(original)
        good=[dict(question_id=q,answer=None) for q in ids]
        changed=deepcopy(good);changed[0]['question_id']=original[-1]['question_id']
        for rows,chosen in [(good[:-1],ids),(good[:-1]+[good[0]],ids),(changed,ids),(good,list(reversed(ids)))]:
            with self.assertRaises(ValueError):R.merge_repair(original,rows,chosen)

    def test_unapproved_gpu_repair_is_blocked_before_output_or_device_access(self):
        cfg=R.config()
        plan=dict(schema=cfg['schema'],config=cfg,question_count=32,question_ids=R.selected_ids(source()),
            judge_lora=None,restart_from_turn=1,**R.D.budget(32))
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);(run/'manifest.json').write_text(json.dumps(plan));(run/'gpu_approval.json').write_text('{"approved":false}')
            with patch.object(R.M.C,'reserve_idle') as reserve:
                with self.assertRaises(PermissionError):R.execute(run)
                reserve.assert_not_called()
            self.assertFalse((run/'gpu_run_01').exists())

    def test_profile_uses_historical_strict_backend_and_only_new_setr_penalty(self):
        self.assertEqual(R.config()['setr_repetition_penalty'],1.05)
        backend=R.REPAIR.RepairChatBackend()
        for role in ['extractor','judge','reasoner']:
            options,meta=backend.generation_options(role,3)
            self.assertEqual(options,{});self.assertEqual(meta['repetition_penalty'],1.0)

    def test_only_gpu0_is_allowed_even_if_gpu1_is_idle(self):
        self.assertEqual(R.config()['physical_gpus'],[0])
        with patch('scripts.watch_gpu.read_snapshot',return_value={0:{'uuid':'fixture'}}) as snapshot,patch.object(R.M.C,'reserve_idle') as reserve:
            R.reserve_gpu0()
            reserve.call_args.kwargs['reader']((0,1))
            snapshot.assert_called_once_with((0,))

    def test_config_budgets_cover_known_long_original_inputs(self):
        cfg=R.config()
        for role,n in [('reasoner',26734),('extractor',34375),('judge',42910)]:
            self.assertGreater(cfg['budgets'][role]['input_limit'],n)
        self.assertEqual(cfg['budgets']['setr']['max_new_tokens'],8192)
        self.assertEqual(R.D.budget(32),dict(maximum_retrieval_calls=128,maximum_generation_calls=416,maximum_rerank_pairs=16384))


if __name__=='__main__':unittest.main()
