"""夜间全量衔接：固定双卡QA batch1，前置失败不启动，不进入BGE或训练。"""
from copy import deepcopy
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('s2g_auto_full_tests',ROOT/'experiments/02_research/09_s2g_judge/auto_full.py')
A=importlib.util.module_from_spec(spec);spec.loader.exec_module(A)


class AutoFullTests(unittest.TestCase):
    def config(self):return A.load_config(A.CONFIG)

    def test_explicit_dual_batch1_and_scope_limits(self):
        cfg=self.config()
        self.assertEqual(cfg['dataset_order'],['tempomed','healthcontradict','medevidence'])
        self.assertEqual(cfg['full_cards'],2)
        self.assertTrue(cfg['gpu_execution_approved'] and cfg['api_execution_approved'])
        for before,after in [('full_cards = 2','full_cards = 1'),
                ('qa_batch_supported = [1]','qa_batch_supported = [2]'),
                ('training = false','training = true'),
                ('automatic_retry = false','automatic_retry = true'),
                ('stop_after_medevidence = true','stop_after_medevidence = false')]:
            with self.subTest(after=after),tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/'bad.toml';p.write_text(A.CONFIG.read_text().replace(before,after))
                with self.assertRaises(ValueError):A.load_config(p)

    def test_source_failure_stops_before_full(self):
        for parent,child in [({'state':'failed','error':'VPN'},{'state':'running'}),
                              ({'state':'running'},{'state':'failed','error':'OOM'})]:
            with self.subTest(parent=parent),patch.object(A.M,'read',side_effect=[parent,child]):
                with self.assertRaisesRegex(RuntimeError,'不会启动全量'):A.inspect_source(self.config())

    def test_source_must_complete_and_parent_exit(self):
        parent={'state':'waiting_for_full_configuration','active_stage':'partner_full',
                'completed':{'partner_smoke':{}},'pid':123}
        child={'state':'completed','pending':[]}
        with patch.object(A.M,'read',side_effect=[parent,{'state':'running','pending':['batch']}]), \
             patch.object(A,'process_alive') as alive:
            self.assertFalse(A.inspect_source(self.config())[0]);alive.assert_not_called()
        with patch.object(A.M,'read',side_effect=[parent,child]),patch.object(A,'process_alive',return_value=True):
            self.assertIn('父进程',A.inspect_source(self.config())[1])

    def test_monitor_must_exit_before_full(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source';source.mkdir()
            monitor=root/'artifacts/tmux/s2g_judge_source/monitor.pid'
            monitor.parent.mkdir(parents=True);monitor.write_text('456')
            parent={'state':'waiting_for_full_configuration','active_stage':'partner_full',
                    'completed':{'partner_smoke':{}}}
            child={'state':'completed','pending':[]}
            cfg=self.config();cfg['source_workflow']=str(source)
            with patch.object(A,'ROOT',root),patch.object(A.M,'read',side_effect=[parent,child]), \
                 patch.object(A,'process_alive',return_value=True):
                self.assertIn('监测',A.inspect_source(cfg)[1])
            with patch.object(A,'ROOT',root),patch.object(A.M,'read',side_effect=[parent,child]), \
                 patch.object(A,'process_alive',return_value=False):
                self.assertTrue(A.inspect_source(cfg)[0])

    @staticmethod
    def batches():
        return [dict(phase='measured',batch_target=size,elapsed_seconds=size/2,
                     request_ids=[f'q{i}' for i in range(start,start+size)],
                     outputs=[{'request_id':f'q{i}'} for i in range(start,start+size)])
                for size in (1,2,4) for start in range(0,32,size)]

    def test_batch_timing_rejects_missing_outputs_and_mismatched_inputs(self):
        rows=self.batches();self.assertEqual(A.batch_times(rows)['actual_qa_batch'],1)
        rows[0]['outputs']=[]
        self.assertFalse(A.batch_times(rows)['measurements']['1']['eligible'])
        rows[0]['request_ids']=['another']
        with self.assertRaises(A.M.IdentityError):A.batch_times(rows)

    def test_full_plan_is_three_serial_dual_jobs_only(self):
        cfg=A.M.load_config(ROOT/A.M.DEFAULT)
        cfg.update(purpose='s2g_judge_retriever_full',groups=['full'],question_count=0,
                   full_cards=2,full_backend='partner')
        jobs=A.M.job_plan(cfg)
        self.assertEqual([j['dataset'] for j in jobs.values()],self.config()['dataset_order'])
        self.assertEqual([j['questions'] for j in jobs.values()],[721,81,284])
        self.assertTrue(all(j['cards']==2 and j['variant']=='lora' for j in jobs.values()))
        self.assertEqual(sum(j['retrieve_cap'] for j in jobs.values()),4344)
        self.assertEqual(sum(j['calls'] for j in jobs.values()),14118)

    def test_user_dual_choice_does_not_change_with_timing(self):
        cfg=self.config();state={'state':'completed','pending':[],'completed':{}}
        for ds in cfg['dataset_order']:
            for kind,gpus in [('single',[0]),('dual',[0,1]),('batch',[0])]:
                state['completed'][f'{ds}:partner:lora:{kind}']={'gpus':gpus,'wall_seconds':50}
        def read(path):
            if str(path).endswith('manifest.json'):
                return {'datasets':{ds:{'question_ids':['q']} for ds in cfg['dataset_order']}}
            if str(path).endswith('partner_smoke/status.json'):return state
            return {'state':'completed','load_seconds':10}
        with patch.object(A.M,'read',side_effect=read),patch.object(A.M,'previous_predictions',return_value=[]), \
             patch.object(A.M,'rows',return_value=[{'elapsed_seconds':2}]), \
             patch.object(A.M.shared.shared.shared,'merge_predictions'), \
             patch.object(A.M,'estimate_full',side_effect=lambda p,s,n,c:100*c), \
             patch.object(A,'batch_times',return_value={'fastest_module_batch':4}):
            decision=A.timing_choice(cfg)
        self.assertEqual(decision['selected_cards'],2) # 即便本次模拟双卡更慢，也不替用户改选择。
        self.assertEqual(decision['qa_batch_size'],1)

    def test_full_builder_preserves_budgets_and_approval_gate(self):
        cfg=self.config();base=A.M.load_config(ROOT/A.M.DEFAULT)
        budgets={role:A.M.GenerationConfig(input_limit=100,context_limit=200,max_new_tokens=50)
                 for role in A.M.ROLES}
        template={'datasets':{ds:{'budgets':{r:A.M.asdict(v) for r,v in budgets.items()}}
                              for ds in cfg['dataset_order']}}
        decision={'selected_cards':2,'selection_basis':'user explicit dual'}
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/runs/02_research/09_s2g_judge') as temp:
            root=Path(temp);cfg['planned_run']=str(root.relative_to(ROOT))
            cfg['source_workflow']=str((root/'source').relative_to(ROOT))
            A.M.write(root/'manifest.json',{'config':cfg})
            A.M.write(root/'status.json',{'state':'running','active_stage':'partner_full',
                                         'completed':{'partner_smoke':{}}})
            def inputs(ds,child):
                return None,tuple(SimpleNamespace(question_id=f'{ds}{i}') for i in range(A.M.COUNTS[ds])), \
                       None,None,budgets,None,None,None
            with patch.object(A.W,'CONFIG',A.W.CONFIG),patch.object(A.W,'config',return_value={}), \
                 patch.object(A.W,'prepared_data',return_value=(base,template,{},{})), \
                 patch.object(A.M,'inputs',side_effect=inputs),patch.object(A.W,'snapshot'):
                path=A.prepare_full(cfg,decision,A.CONFIG)
            child=A.M.load_config(path);manifest=A.M.read(root/'full/manifest.json')
            self.assertEqual(child['runtime']['workflow_gate']['requires_completed'],['partner_smoke'])
            for key in child['runtime']['approved_jobs']:
                self.assertEqual(A.M.require_approval(child,manifest,key)['cards'],2)
            for ds in cfg['dataset_order']:
                self.assertEqual(manifest['datasets'][ds]['budgets'],template['datasets'][ds]['budgets'])
                self.assertEqual(len(manifest['datasets'][ds]['question_ids']),A.M.COUNTS[ds])
            self.assertTrue(manifest['runtime_authorization']['user_instruction'])

    def test_smoke_failure_does_not_execute_or_retry(self):
        cfg=self.config()
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/runs/02_research/09_s2g_judge') as temp:
            cfg['planned_run']=str(Path(temp).relative_to(ROOT))
            A.M.write(Path(temp)/'manifest.json',{'config':cfg,'files':{}})
            with patch.object(A,'load_config',return_value=cfg), \
                 patch.object(A,'inspect_source',side_effect=RuntimeError('VPN smoke failed')) as inspect, \
                 patch.object(A,'prepare_full') as prepare,patch.object(A.M,'execute') as execute:
                with self.assertRaisesRegex(RuntimeError,'VPN'):A.run(A.CONFIG)
                inspect.assert_called_once();prepare.assert_not_called();execute.assert_not_called()
            self.assertEqual(A.M.read(Path(temp)/'status.json')['state'],'failed')


if __name__=='__main__':unittest.main()
