"""独立Judge Smoke的授权、单/双卡分题、两轮衔接和批生成；不加载模型。"""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('judge_smoke_tests',ROOT/'experiments/02_research/09_s2g_judge/smoke.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
from medical_conflict_rag.contracts import Candidate,IdentityError,OutputFormatError,RawOutput,RetrievalHit,SourceRef
from medical_conflict_rag.data import CorpusItem
from medical_conflict_rag.generation import GenerationConfig
from medical_conflict_rag.model_ports import ModelPorts
from medical_conflict_rag.pipeline import run_simulation
from medical_conflict_rag.s2g_judge import output_diagnostics


class Tensor:
    def __init__(self,value):self.value=np.array(value)
    @property
    def shape(self):return self.value.shape
    def to(self,device):return self
    def sum(self,dim):return Tensor(self.value.sum(axis=dim))
    def tolist(self):return self.value.tolist()
    def __getitem__(self,key):return Tensor(self.value[key])


class Tokenizer:
    padding_side='right';pad_token_id=0;eos_token_id=9
    def apply_chat_template(self,messages,**kwargs):return json.dumps(messages)
    def __call__(self,prompts,**kwargs):
        return {'input_ids':Tensor([[1,2]]*len(prompts)),'attention_mask':Tensor([[1,1]]*len(prompts))}
    def get_vocab(self):return {}
    def decode(self,ids,**kwargs):return '{"sufficient":true,"gap_items":[]}'


class JudgeSmokeTests(unittest.TestCase):
    def config(self):return M.load_config(ROOT/M.DEFAULT)

    def test_plan_has_same10_questions_single_dual_no_batch8_or_full(self):
        cfg=self.config();jobs=M.job_plan(cfg)
        self.assertEqual(len(jobs),25)
        self.assertEqual(sum(j.get('retrieve_cap',0) for j in jobs.values()),240)
        self.assertEqual(sum(j['calls'] for j in jobs.values()),2226)
        for ds in cfg['datasets']:
            for backend in cfg['retrievers']:
                single=jobs[f'{ds}:{backend}:lora:single'];dual=jobs[f'{ds}:{backend}:lora:dual']
                self.assertEqual((single['questions'],dual['questions']),(10,10))
                self.assertEqual((single['cards'],dual['cards']),(1,2))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'bad.toml'
            path.write_text((ROOT/M.DEFAULT).read_text().replace('batch_sizes = [1, 2, 4]','batch_sizes = [1, 2, 4, 8]'))
            with self.assertRaises(ValueError):M.load_config(path)

    def test_approval_is_per_job_and_partner_api_is_separate(self):
        cfg=self.config();manifest={'config':M.science(cfg),'jobs':M.job_plan(cfg)}
        key='tempomed:partner:lora:single'
        with self.assertRaises(ValueError):M.require_approval(cfg,manifest,key)
        cfg['runtime'].update(gpu_execution_approved=True,approved_run=cfg['planned_run'],
            approved_config=M.DEFAULT,approved_jobs=[key])
        with self.assertRaisesRegex(ValueError,'API'):M.require_approval(cfg,manifest,key)
        cfg['runtime']['api_execution_approved']=True
        self.assertEqual(M.require_approval(cfg,manifest,key)['retrieve_cap'],40)
        with self.assertRaises(ValueError):M.require_approval(cfg,manifest,'tempomed:bge:lora:single')
        cfg['runtime']['approved_jobs'].append('full')
        with self.assertRaises(IdentityError):M.require_approval(cfg,manifest,key)

    def test_unapproved_worker_does_not_wait_load_or_call_service(self):
        cfg=self.config();manifest={'config':M.science(cfg),'jobs':M.job_plan(cfg)}
        with patch.object(M,'read',return_value=manifest),patch.object(M.QwenJudgeBackend,'load_variant') as load, \
             patch.object(M.online,'PartnerRetriever') as api,patch.object(M,'check_files') as check:
            with self.assertRaisesRegex(ValueError,'GPU'):M.worker(ROOT/M.DEFAULT,'tempomed:bge:lora:single',0,0)
            load.assert_not_called();api.assert_not_called();check.assert_not_called()

    def test_sampling_by_input_order_and_length_not_correctness(self):
        calls=[]
        for role in M.ROLES:
            calls += [dict(role=role,question_id=f'q{i}',input_tokens=10+i,source_log='source',source_line=i,
                           raw=None,answer_is_correct=i%2==0) for i in range(10)]
        selected=M.fixed_inputs(calls)
        for role in M.ROLES:
            self.assertEqual([r['question_id'] for r in selected['batch'] if r['role']==role],[f'q{i}' for i in range(8)])
            self.assertEqual([r['question_id'] for r in selected['long'] if r['role']==role],['q9','q8'])
        changed=deepcopy(calls)
        for r in changed:r['answer_is_correct']=not r['answer_is_correct']
        self.assertEqual([[r['question_id'] for r in v] for v in M.fixed_inputs(changed).values()],
                         [[r['question_id'] for r in v] for v in selected.values()])

    def test_two_round_pipeline_for_both_retrievers_and_all_answer_formats(self):
        frozen=M.shared.qa.baseline.task.local('experiments/03_benchmark/tempomed/frozen_shuffle.toml')
        import tomllib
        frozen=tomllib.loads(frozen.read_text())
        for ds in M.DATASETS:
            for backend_name in ('bge','partner'):
                with self.subTest(dataset=ds,retriever=backend_name):
                    candidates=[Candidate(f'c{i}',f'Exact population and treatment condition {i}.',SourceRef(f'doc{i}')) for i in (1,2)]
                    corpus={c.candidate_id:CorpusItem(c,c.text) for c in candidates};queries=[]
                    def retrieve(query,turn):
                        queries.append(query);return (RetrievalHit(candidates[turn-1],1,.9),)
                    retriever=SimpleNamespace(retrieve=retrieve)
                    class CpuPorts(ModelPorts):
                        simulation=True;runtime={'model_weights_loaded':False,'gpu_used':False}
                        def __init__(self,selector,roles):self.retriever,self.selector,self.roles=retriever,selector,roles
                    def generate(messages,*,role,config):
                        if role=='extractor':return RawOutput('{"evidence_global_ids":[1]}')
                        if role=='reasoner':
                            return RawOutput(json.dumps({'answer':{'tempomed':'A','healthcontradict':'yes','medevidence':'higher'}[ds],
                                'citation_ids':['E1'],'explanation':'CPU fixture only.'}))
                        raise AssertionError('Judge leaked into shared Qwen')
                    qwen=Mock(model_weights_loaded=False);qwen.generate.side_effect=generate
                    setr=Mock(model_weights_loaded=False);setr.generate.return_value=RawOutput('### Final Selection: [1]')
                    judge=Mock(model_weights_loaded=False)
                    gap='Need the exact population and 5 mg threshold.'
                    judge.generate.side_effect=[RawOutput(json.dumps({'sufficient':False,'gap_items':[
                        {'category':'attribute','target':'treatment','slot':'condition','description':gap}]})),
                        RawOutput('{"sufficient":true,"gap_items":[]}')]
                    records=[];ports,pipeline=M.assemble(ds,frozen,retriever,setr,qwen,judge,
                        {r:GenerationConfig(32768,36864,1024) for r in M.ROLES},corpus,M.qa.TextCatalog(corpus),
                        sink=records.append,system='Pinned official system fixture',backend=backend_name,cpu_ports=CpuPorts)
                    import run_gap_selection
                    with patch.object(run_gap_selection.ADAPTER,'run_pipeline',run_simulation):
                        state=pipeline('fixture','Original question and displayed options.',M.qa.LoopConfig(**frozen['loop']),ports)
                    self.assertEqual(state.stop_reason,'sufficient');self.assertEqual(len(state.traces),2)
                    self.assertIn(gap,queries[1]);self.assertEqual(judge.generate.call_count,2)
                    self.assertEqual([c.kwargs['role'] for c in qwen.generate.call_args_list],['extractor','extractor','reasoner'])
                    self.assertIn('SOURCE_METADATA',json.loads(records[0]['original_messages'][1]['content']))
                    self.assertIn('QUESTION:',records[0]['messages'][1]['content'])
                    self.assertEqual(records[0]['evidence_map'][0]['text'],candidates[0].text)
                    self.assertEqual(state.final_answer['answer'],{'tempomed':'A','healthcontradict':'yes','medevidence':'higher'}[ds])
        self.assertNotIn('torch',sys.modules)

    def batch_fixture(self,error=None):
        tokenizer=Tokenizer();messages=[{'role':'system','content':'Pinned prompt'},{'role':'user','content':'QUESTION: Q\nCONTEXT: exact source'}]
        digest=hashlib.sha256(tokenizer.apply_chat_template(messages).encode()).hexdigest()
        requests=[dict(role='judge',question_id=f'q{i}',source_log='history',source_line=i,messages=messages,
            input_tokens=2,prompt_sha256=digest,raw=None) for i in range(2)]
        model=Mock(config=SimpleNamespace(eos_token_id=9),generation_config=SimpleNamespace(eos_token_id=9))
        model.generate.side_effect=error if error else lambda **kwargs:Tensor([[1,2,3,9]]*len(requests))
        cuda=Mock();cuda.max_memory_allocated.return_value=111;cuda.max_memory_reserved.return_value=222
        backend=SimpleNamespace(tokenizer=tokenizer,torch=SimpleNamespace(cuda=cuda,inference_mode=nullcontext),
            model=model,device='cuda:0',asset_id='judge_lora',generation_options=lambda role,width:
                ({'num_beams':1,'use_model_defaults':False},{'judge_variant':'lora','adapter_merged':False}))
        return backend,requests

    def test_batched_judge_preserves_kwargs_eos_identity_without_fake_history(self):
        backend,requests=self.batch_fixture();records=[]
        result=M.generate_batch(backend,requests,GenerationConfig(10,20,10),records.append,
            lambda role,raw,messages:{'valid':output_diagnostics(raw)['pipeline_parseable']})
        kwargs=backend.model.generate.call_args.kwargs
        self.assertIs(kwargs['use_model_defaults'],False);self.assertEqual(kwargs['num_beams'],1)
        self.assertIs(kwargs['do_sample'],False);self.assertEqual(backend.tokenizer.padding_side,'left')
        self.assertEqual(len(result['outputs']),2)
        self.assertTrue(all(o['view']['valid'] and o['raw']['finish_reason']=='stop' for o in result['outputs']))
        self.assertEqual(len({o['request_id'] for o in result['outputs']}),2)
        self.assertEqual(result['generation_options']['judge_variant'],'lora')
        self.assertEqual(len(records),1)

    def test_budget_identity_oom_and_sink_errors_never_retry_or_reduce_batch(self):
        for error in (OutputFormatError('limit'),RuntimeError('OOM'),OSError('device')):
            backend,requests=self.batch_fixture(error);records=[]
            with self.assertRaises(type(error)):
                M.generate_batch(backend,requests,GenerationConfig(10,20,10),records.append,Mock())
            self.assertEqual(backend.model.generate.call_count,1);self.assertEqual(len(records),1)
        backend,requests=self.batch_fixture();records=[]
        with self.assertRaises(OutputFormatError):
            M.generate_batch(backend,requests,GenerationConfig(1,20,10),records.append,Mock())
        backend.model.generate.assert_not_called();self.assertEqual(len(records),1)
        backend,requests=self.batch_fixture();requests[0]['prompt_sha256']='wrong'
        with self.assertRaises(IdentityError):M.generate_batch(backend,requests,GenerationConfig(10,20,10),Mock(),Mock())
        backend.model.generate.assert_not_called()
        backend,requests=self.batch_fixture()
        with self.assertRaises(OSError):
            M.generate_batch(backend,requests,GenerationConfig(10,20,10),Mock(side_effect=OSError('disk')),Mock())

    def test_wait_requires_two_exact_zero_checks_and_obeys_stop(self):
        watch=M.shared.shared.shared.watch_gpu
        def dev(g,mem):return {'uuid':str(g),'used':mem,'util':0,'pids':[]}
        snapshots=[{0:dev(0,6),1:dev(1,1)},{0:dev(0,6),1:dev(1,0)},{0:dev(0,6),1:dev(1,0)}]
        with tempfile.TemporaryDirectory() as temp,patch.object(watch,'read_snapshot',side_effect=snapshots), \
             patch.object(watch,'log'),patch.object(M.time,'sleep') as sleep:
            root=Path(temp);self.assertEqual(M.wait_ready(root,False),[1]);self.assertEqual(sleep.call_count,2)
            (root/'STOP').touch()
            with self.assertRaises(RuntimeError):M.wait_ready(root,False)

    def test_estimate_keeps_model_load_separate_and_handles_odd_split(self):
        parts=[[{'elapsed_seconds':10}]*5,[{'elapsed_seconds':20}]*5]
        self.assertEqual(M.estimate_full(parts,[{'load_seconds':100},{'load_seconds':200}],81,2),1000)
        self.assertEqual(M.estimate_full([parts[0]],[{'load_seconds':100}],721,1),7310)
        with self.assertRaises(IdentityError):M.estimate_full([[],[]],[{},{}],81,2)

    def test_changed_source_is_fatal(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'source';p.write_text('original');expected=M.fingerprint(p)
            M.check_files({str(p):expected});p.write_text('changed')
            with self.assertRaises(IdentityError):M.check_files({str(p):expected})

    def test_resume_uses_complete_question_prefix_without_repeating_old_or_skipping_failed_question(self):
        questions=[SimpleNamespace(question_id=f'q{i}') for i in range(10)]
        previous=[{'question_id':f'q{i}','answer':None if i==2 else {'answer':'A'}} for i in range(6)]
        self.assertEqual([q.question_id for q in M.remaining_questions(questions,previous)],['q6','q7','q8','q9'])
        # Already completed invalid samples also stay completed; no selective rerun by accuracy.
        for broken in ([previous[1]],previous+[previous[-1]],list(reversed(previous))):
            with self.assertRaises(IdentityError):M.remaining_questions(questions,broken)

    def test_resume_requires_independent_approval_before_api_or_gpu(self):
        cfg=self.config();key='tempomed:partner:lora:single'
        cfg['runtime'].update(gpu_execution_approved=True,api_execution_approved=True,
            approved_run=cfg['planned_run'],approved_config=M.DEFAULT,approved_jobs=[key],
            recovery_decision={'approved':False,'user_instruction':''})
        manifest={'config':M.science(cfg),'jobs':M.job_plan(cfg)}
        with self.assertRaisesRegex(ValueError,'续跑'):M.require_approval(cfg,manifest,key)
        cfg['runtime']['recovery_decision'].update(approved=True,user_instruction='CPU explicit resume fixture')
        self.assertEqual(M.require_approval(cfg,manifest,key)['questions'],10)

    def test_parent_error_points_to_real_worker_exception_and_log(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);worker=root/'tempomed/partner/lora/single/gpu1';worker.mkdir(parents=True)
            (worker/'status.json').write_text(json.dumps({'state':'failed','error_type':'RemoteDisconnected','error':'closed'}))
            text=M.child_failure(root,'tempomed:partner:lora:single',[1])
            self.assertIn('RemoteDisconnected',text);self.assertIn('gpu1.log',text)

    def test_previous_predictions_must_have_fixed_file_and_matching_question_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'predictions.jsonl';path.write_text('{"question_id":"q0"}\n')
            entry={'slot':0,'path':str(path),'question_ids':['q0']}
            manifest={'continued_predictions':{'k':[entry]},'files':{}}
            # The real helper only accepts project-local, fingerprinted old assets.
            with self.assertRaises(ValueError):M.previous_predictions(manifest,'k',0)
            with patch.object(M,'ROOT',Path(temp)):
                with self.assertRaises(IdentityError):M.previous_predictions(manifest,'k',0)
                manifest['files']['predictions.jsonl']=M.fingerprint(path)
                self.assertEqual(M.previous_predictions(manifest,'k',0),[{'question_id':'q0'}])
                entry['question_ids']=['other']
                with self.assertRaises(IdentityError):M.previous_predictions(manifest,'k',0)


class FourStageWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec=importlib.util.spec_from_file_location('judge_four_stage_tests',ROOT/'experiments/02_research/09_s2g_judge/workflow.py')
        cls.W=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.W)

    def test_full_plan_preserves_all_three_denominators_and_needs_new_decision(self):
        cfg=M.load_config(ROOT/M.DEFAULT)
        cfg.update(purpose='s2g_judge_retriever_full',groups=['full'],question_count=0,full_cards=2,full_backend='partner')
        cfg['runtime'].update(full_benchmark=True,gpu_execution_approved=True,api_execution_approved=True,
            approved_run=cfg['planned_run'],approved_config=M.DEFAULT,
            full_decision={'approved':False,'backend':'partner','cards':2,'user_instruction':''})
        jobs=M.job_plan(cfg);cfg['runtime']['approved_jobs']=list(jobs)
        self.assertEqual([j['questions'] for j in jobs.values()],[721,81,284])
        self.assertEqual(sum(j['retrieve_cap'] for j in jobs.values()),4344)
        self.assertEqual(sum(j['calls'] for j in jobs.values()),14118)
        manifest={'config':M.science(cfg),'jobs':jobs};key=next(iter(jobs))
        with self.assertRaisesRegex(ValueError,'全量前'):M.require_approval(cfg,manifest,key)
        cfg['runtime']['full_decision'].update(approved=True,user_instruction='CPU test explicit full choice')
        self.assertEqual(M.require_approval(cfg,manifest,key)['cards'],2)
        cfg['runtime']['full_decision']['cards']=1
        with self.assertRaises(ValueError):M.require_approval(cfg,manifest,key)

    def test_workflow_gate_prevents_early_bge_and_wrong_backend(self):
        cfg=M.load_config(ROOT/M.DEFAULT);key='tempomed:bge:lora:single'
        cfg['runtime'].update(gpu_execution_approved=True,approved_run=cfg['planned_run'],approved_config=M.DEFAULT,
            approved_jobs=[key],workflow_gate={'status':'fixture','stage':'bge_smoke','requires_completed':['partner_smoke','partner_full']})
        manifest={'config':M.science(cfg),'jobs':M.job_plan(cfg)}
        with patch.object(M,'read',return_value={'state':'running','active_stage':'bge_smoke','completed':{'partner_smoke':{}}}):
            with self.assertRaisesRegex(ValueError,'上一板块'):M.require_approval(cfg,manifest,key)
        with patch.object(M,'read',return_value={'state':'running','active_stage':'bge_smoke','completed':{'partner_smoke':{},'partner_full':{}}}):
            M.require_approval(cfg,manifest,key)
        cfg['runtime']['workflow_gate'].update(stage='partner_smoke',requires_completed=[])
        with patch.object(M,'read',return_value={'state':'running','active_stage':'partner_smoke','completed':{}}):
            with self.assertRaises(IdentityError):M.require_approval(cfg,manifest,key)

    def workflow_fixture(self,root):
        W=self.W;cfg=W.config();cfg['planned_run']=str(root)
        info={'config':cfg,'files':{},'stages':{}}
        children={}
        for stage in W.ORDER:
            path=root/(stage+'.toml');run=root/stage;run.mkdir()
            (run/'status.json').write_text(json.dumps({'state':'completed','pending':[],'finished_at':'CPU fixture'}))
            info['stages'][stage]={'config':str(path),'run':str(run)}
            children[path]={'expected_base_url':'http://127.0.0.1:18191','partner_base_url_env':'TEST_JUDGE_URL',
                'runtime':{'approved_jobs':[f'tempomed:{stage.split("_")[0]}:lora:{"full" if stage.endswith("full") else "single"}'],
                    'gpu_execution_approved':False,'api_execution_approved':False,
                    'full_decision':{'approved':False,'user_instruction':''}}}
            if stage.endswith('smoke'):path.touch()
        (root/'manifest.json').write_text(json.dumps(info))
        return cfg,children

    def test_smoke_stops_then_approved_partner_full_auto_runs_bge_smoke_and_stops_again(self):
        W=self.W
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);cfg,children=self.workflow_fixture(root);executed=[]
            transport=Mock();transport.request.return_value={'ready':True}
            with patch.object(W,'config',return_value=cfg),patch.object(W,'relative',side_effect=str), \
                 patch.object(W.M,'check_files'),patch.object(W.M,'load_config',side_effect=lambda p:children[Path(p)]), \
                 patch.object(W.M,'execute',side_effect=lambda p:executed.append(Path(p).stem)), \
                 patch.object(W.M.online.client,'Transport',return_value=transport), \
                 patch.dict('os.environ',{'TEST_JUDGE_URL':'http://127.0.0.1:18191'}):
                W.run()
                state=json.loads((root/'status.json').read_text())
                self.assertEqual(state['state'],'waiting_for_full_configuration')
                self.assertEqual(state['active_stage'],'partner_full');self.assertEqual(executed,['partner_smoke'])
                W.run();self.assertEqual(executed,['partner_smoke'])
                full=root/'partner_full.toml';full.touch()
                W.run();self.assertEqual(executed,['partner_smoke'])
                children[full]['runtime'].update(gpu_execution_approved=True,api_execution_approved=True,
                    full_decision={'approved':True,'user_instruction':'CPU test full choice'})
                W.run()
                state=json.loads((root/'status.json').read_text())
                self.assertEqual(executed,['partner_smoke','partner_full','bge_smoke'])
                self.assertEqual(state['state'],'waiting_for_full_configuration');self.assertEqual(state['active_stage'],'bge_full')
                self.assertEqual(set(state['completed']),{'partner_smoke','partner_full','bge_smoke'})

    def test_fatal_stage_failure_never_retries_or_advances(self):
        W=self.W
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);cfg,children=self.workflow_fixture(root)
            transport=Mock();transport.request.return_value={'ready':True}
            with patch.object(W,'config',return_value=cfg),patch.object(W,'relative',side_effect=str), \
                 patch.object(W.M,'check_files'),patch.object(W.M,'load_config',side_effect=lambda p:children[Path(p)]), \
                 patch.object(W.M,'execute',side_effect=RuntimeError('OOM')) as execute, \
                 patch.object(W.M.online.client,'Transport',return_value=transport), \
                 patch.dict('os.environ',{'TEST_JUDGE_URL':'http://127.0.0.1:18191'}):
                with self.assertRaises(RuntimeError):W.run()
                self.assertEqual(json.loads((root/'status.json').read_text())['state'],'failed')
                with self.assertRaises(ValueError):W.run()
                self.assertEqual(execute.call_count,1)

    def test_incomplete_child_cannot_advance(self):
        W=self.W;state={'completed':{},'active_stage':'partner_smoke'}
        with patch.object(W.M,'read',return_value={'state':'failed','pending':['pending']}):
            with self.assertRaises(RuntimeError):W.advance(state,'partner_smoke',Path('/tmp/not_a_result'))
        self.assertEqual(state['completed'],{})


if __name__=='__main__':unittest.main()
