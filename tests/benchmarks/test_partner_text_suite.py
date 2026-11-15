"""两套文本Benchmark的分类、空卡队列和建库边界；全部使用CPU假输入。"""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('partner_text_suite_test',ROOT/'experiments/03_benchmark/common/partner_suite.py')
M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)


class PartnerTextSuiteTests(unittest.TestCase):
    def test_single_dataset_batch_scope_cannot_expand_into_whole_suite(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for ds in M.DATASETS:
                folder=root/ds;folder.mkdir()
                (folder/'manifest.json').write_text(json.dumps({'runtime':{'gpu_execution_approved':True},
                    'settings':{'batch_sizes':[1,2,4]},'execution_groups':['batch']}))
            with patch.object(M,'root_for',side_effect=lambda ds,r:root/ds), \
                 patch.object(M.shared.watch_gpu,'wait_for_idle') as wait, \
                 patch.object(M.subprocess,'Popen') as start:
                with self.assertRaises(ValueError):M.run('partner_suite_fixture')
                wait.assert_not_called();start.assert_not_called()

    def test_cancelled_batch8_is_rejected_before_approval_or_model_loading(self):
        with tempfile.TemporaryDirectory() as temp:
            config=Path(temp)/'config.toml';config.write_text('batch_sizes = [1, 2, 4, 8]\n')
            with patch.object(M.qa,'local',return_value=config), \
                 patch.object(M.qa.baseline.shared,'require_gpu_approval') as approval, \
                 patch.object(M.qa.TransformersChatBackend,'from_local') as load:
                with self.assertRaises(ValueError):M.replay_worker('fixture','fixture')
                approval.assert_not_called();load.assert_not_called()

    def test_prepared_queue_cannot_restart_without_its_execution_approval(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for ds in M.DATASETS:
                folder=root/ds;folder.mkdir()
                (folder/'manifest.json').write_text(json.dumps({'runtime':{'gpu_execution_approved':False}}))
            with patch.object(M,'root_for',side_effect=lambda ds,r:root/ds):
                with self.assertRaises(ValueError):M.run('partner_suite_fixture')

    def test_real_online_ports_do_not_require_a_local_encoder(self):
        retriever=M.online.PartnerRetriever.__new__(M.online.PartnerRetriever)
        backend=SimpleNamespace(model_weights_loaded=True)
        selector=SimpleNamespace(backend=backend)
        roles=SimpleNamespace(backend=backend)
        ports=M.qa.real_ports(retriever,selector,roles,'partner')
        self.assertIs(ports.retriever,retriever)
        self.assertTrue(ports.runtime['gpu_used'])  # 声明真实端口能力；本测试没有加载模型。
        self.assertFalse(hasattr(retriever,'encoder'))
        with self.assertRaises(ValueError):M.qa.real_ports(retriever,selector,roles,'unknown')
        with self.assertRaises(ValueError):M.qa.real_ports(SimpleNamespace(),selector,roles,'partner')

    def test_classification_uses_dataset_categories_and_exact_citations(self):
        messages=[{'role':'system','content':'fixture'}, {'role':'user','content':json.dumps({'EVIDENCE':[{'evidence_id':'E1'}]})}]
        for ds,answer in [('healthcontradict','yes'),('medevidence','uncertain effect')]:
            raw=M.RawOutput(json.dumps({'answer':answer,'citation_ids':['E1']}))
            self.assertTrue(M.classification_view(ds,'reasoner',raw,messages)['valid'])
            wrong=M.RawOutput(json.dumps({'answer':answer,'citation_ids':['chunk:1']}))
            self.assertFalse(M.classification_view(ds,'reasoner',wrong,messages)['valid'])
        for text in ['{"answer":"A","citation_ids":["E1"]}',
                     '{"answer":"yes","answer":"no","citation_ids":[]}',
                     '{"answer":"yes","citation_ids":["E1","E1"]}']:
            self.assertFalse(M.classification_view('healthcontradict','reasoner',M.RawOutput(text),messages)['valid'])
        self.assertFalse(M.classification_view('healthcontradict','reasoner',
            M.RawOutput('{"answer":"yes","citation_ids":[]}', 'length'),messages)['valid'])

    def test_dual_wait_does_not_block_single_card_tasks(self):
        health,med=M.DATASETS
        pending=[(health,'dual'),(med,'single'),(health,'long')]
        available={health:True,med:True}
        self.assertEqual(M.choose(pending,[1],available,[(health,'single')]),(med,'single',[1]))
        self.assertEqual(M.choose(pending,[0,1],available,[(health,'single')]),(health,'dual',[0,1]))
        self.assertEqual(M.choose(pending,[0,1],available,[]),(med,'single',[0]))

    def test_unbuilt_collection_allows_only_local_replay(self):
        health,med=M.DATASETS
        pending=[(health,'single'),(health,'dual'),(med,'long')]
        self.assertEqual(M.choose(pending,[0],{health:False,med:False},[]),(med,'long',[0]))
        self.assertIsNone(M.choose(pending,[],{health:True,med:True},[]))

    def test_import_succeeded_requires_count_and_identity_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);log=root/'import.jsonl'
            data={'import_log':'import.jsonl','settings':{'bundle':'bundle','collection':'smk_healthcontradict_full_v1_test'}}
            (root/'bundle/windows/full').mkdir(parents=True)
            (root/'bundle/windows/full/manifest.json').write_text('{}')
            with patch.object(M,'ROOT',root),patch.object(M.online.client,'require_completed_import') as check:
                self.assertFalse(M.imported(data))
                def status(value):
                    log.write_text(json.dumps({'method':'GET','http_status':200,'path':'/import-chunks/t1',
                                              'response_text':json.dumps({'status':value,'error':None})})+'\n')
                status('running');self.assertFalse(M.imported(data));check.assert_not_called()
                status('succeeded');self.assertTrue(M.imported(data));self.assertEqual(check.call_count,1)
                check.side_effect=ValueError('count mismatch')
                with self.assertRaises(ValueError):M.imported(data)
                status('failed')
                with self.assertRaises(RuntimeError):M.imported(data)

    def test_output_paths_cannot_escape_or_create_other_benchmarks(self):
        for dataset,run_id in [('tempomed','partner_suite_1'),('medevidence','../partner_suite_1'),
                               ('medevidence','full_1')]:
            with self.assertRaises(ValueError):M.root_for(dataset,run_id)


if __name__=='__main__':unittest.main()
