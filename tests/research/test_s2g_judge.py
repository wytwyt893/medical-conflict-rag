"""Judge路由、无损文字输入和原停止/Gap机制；不构造模型或使用GPU。"""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from medical_conflict_rag.adapters import build_query, parse_verdict
from medical_conflict_rag.contracts import IdentityError, LoopConfig, OutputFormatError, RawOutput
from medical_conflict_rag.generation import GenerationConfig
from medical_conflict_rag.data import fingerprint
from medical_conflict_rag.model_ports import SUFF_SYSTEM_PROMPT
from medical_conflict_rag.s2g_judge import (JudgeRouter, QwenJudgeBackend, official_system,
                                         output_diagnostics, prepare_input)

SYSTEM=official_system(ROOT/'third_party/S2G-RAG-checkout/training/train_s2g_judge_lora.py',
    '5747dc537047d5f066c20013a1be80d2ca0d1f023a837dbd28f8da57efca1377')


def messages():
    evidence=[{'evidence_id':f'ev:{i}','candidate_id':f'c{i}','document_id':f'doc{i}',
        'text':text,'version':None,'date':None,'section_path':['Section']}
        for i,text in [(1,'Exact original\nconditional evidence ≥5 mg.'),
                       (2,'Different population; benefit uncertain.\nDo not assume equivalence.')]]
    meta={'documents':[{'document_id':f'doc{i}','title':f'Title {i}',
           'publication_year_as_released':None,'version_relationship':None} for i in (1,2)],
          'candidate_sources':[{'candidate_id':f'c{i}','document_id':f'doc{i}',
                               'section_path':['Section']} for i in (1,2)]}
    return [{'role':'system','content':SUFF_SYSTEM_PROMPT}, {'role':'user','content':json.dumps({
        'ORIGINAL QUESTION':'Original case with A–E options.','CONTEXT':evidence,'SOURCE_METADATA':meta},ensure_ascii=False)}]


class S2gJudgeTests(unittest.TestCase):
    def test_original_json_is_byte_identical_and_input_is_not_mutated(self):
        original=messages(); saved=deepcopy(original)
        converted=prepare_input(original,'pipeline_json')
        self.assertEqual(converted['messages'],original)
        self.assertEqual(original,saved)
        self.assertEqual(converted['source_metadata'],json.loads(original[1]['content'])['SOURCE_METADATA'])

    def test_text_keeps_every_evidence_character_source_order_and_unknown(self):
        original=messages(); result=prepare_input(original,'official_text_sources_v1',system=SYSTEM)
        self.assertEqual(result['messages'][0]['content'],SYSTEM)
        user=result['messages'][1]['content']; context=user.split('\n\nCONTEXT:\n',1)[1].rsplit('\n\nReturn only',1)[0]
        for row in result['evidence_map']:
            self.assertEqual(context[row['context_start']:row['context_end']],row['text'])
            self.assertEqual(row['coordinate_scope'],'adapted_judge_context_not_article')
        self.assertEqual(result['evidence_ids'],['ev:1','ev:2'])
        self.assertIn('"version_relationship": null',user)
        self.assertEqual(result['original_messages'],original)
        self.assertFalse(result['input_equivalent_to_training_distribution'])
        self.assertIn('bridge entity |',result['messages'][0]['content'])

    def test_empty_context_stays_empty_not_fake_evidence(self):
        inp=[{'role':'system','content':SUFF_SYSTEM_PROMPT},{'role':'user','content':json.dumps({
            'ORIGINAL QUESTION':'Q','CONTEXT':[],
            'SOURCE_METADATA':{'documents':[],'candidate_sources':[]}})}]
        result=prepare_input(inp,'official_text_sources_v1',system=SYSTEM)
        self.assertEqual(result['messages'][1]['content'],'QUESTION:\nQ\n\nCONTEXT:\n\n\nReturn only the JSON object.')
        self.assertEqual(result['evidence_map'],[])

    def test_no_gold_fields_or_mismatched_metadata_are_forwarded(self):
        for mutate in (
            lambda p:p.update(correct_answer='A'),
            lambda p:p['SOURCE_METADATA']['documents'][0].update(stance='gold_yes'),
            lambda p:p['SOURCE_METADATA']['candidate_sources'][0].update(document_id='other'),
            lambda p:p['CONTEXT'][1].update(evidence_id='ev:1')):
            inp=messages();payload=json.loads(inp[1]['content']);mutate(payload);inp[1]['content']=json.dumps(payload)
            with self.assertRaises(IdentityError): prepare_input(inp,'official_text_sources_v1',system=SYSTEM)

    def test_only_judge_uses_adapted_model_and_original_raw_output_is_kept(self):
        shared=Mock(model_weights_loaded=False); judge=Mock(model_weights_loaded=False)
        raw=RawOutput('{"sufficient":false,"gap_items":[{"category":"attribute","target":"Drug",'
                      '"slot":"condition","description":"Keep the exact patient condition ≥5."}]}')
        judge.generate.return_value=raw
        records=[]; router=JudgeRouter(shared,judge,profile='official_text_sources_v1',system=SYSTEM,sink=records.append)
        budget=GenerationConfig(1536,2048,512)
        self.assertIs(router.generate(messages(),role='judge',config=budget),raw)
        shared.generate.assert_not_called();self.assertEqual(judge.generate.call_count,1)
        for role in ('extractor','reasoner'):
            inp=messages();router.generate(inp,role=role,config=budget)
            self.assertEqual(shared.generate.call_args.args[0],inp)
        self.assertEqual(judge.generate.call_count,1)
        self.assertEqual(records[0]['raw'],asdict(raw))
        self.assertIn('≥5',build_query('Q',parse_verdict(raw).gap_items,mode='full_gap_v1'))
        self.assertFalse(router.model_weights_loaded)

    def test_pipeline_parser_and_strict_schema_are_separate_without_name_repair(self):
        extra=RawOutput('{"sufficient":true,"gap_items":[],"extra":"unchanged"}')
        self.assertTrue(output_diagnostics(extra)['pipeline_parseable'])
        self.assertFalse(output_diagnostics(extra)['strict_schema_valid'])
        raw=RawOutput('{"sufficient":false,"gap_items":[{"category":"bridge entity",'
                      '"target":"x","slot":"y","description":"z"}]}')
        diag=output_diagnostics(raw)
        self.assertTrue(diag['json_valid']);self.assertFalse(diag['pipeline_parseable'])
        self.assertIs(diag['sufficient_boolean_only'],False)
        with self.assertRaises(OutputFormatError): parse_verdict(raw)
        self.assertFalse(output_diagnostics(RawOutput(extra.text,'length'))['json_valid'])

    def test_new_judge_drives_existing_stop_and_full_gap_loop(self):
        from medical_conflict_rag.model_ports import QwenRoles
        from medical_conflict_rag.pipeline import run_simulation
        from medical_conflict_rag.simulation import demo_fixture
        base=demo_fixture('A',0)[0];question='What is the purpose and applicable condition of Tool X?'
        raw_gap=RawOutput('{"sufficient":false,"gap_items":[{"category":"attribute",'
                         '"target":"definition","slot":"threshold","description":"Exact threshold and population."}]}')
        judge=Mock(model_weights_loaded=False)
        judge.generate.side_effect=[raw_gap,RawOutput('{"sufficient":true,"gap_items":[]}')]
        def answer(messages,**kwargs):
            payload=json.loads(messages[1]['content'])
            return RawOutput(json.dumps({'answer':'Fixture answer','citation_ids':[payload['EVIDENCE'][0]['evidence_id']]}))
        shared=Mock(model_weights_loaded=False);shared.generate.side_effect=answer
        records=[];router=JudgeRouter(shared,judge,profile='official_text_sources_v1',system=SYSTEM,sink=records.append)
        roles=QwenRoles(router,{r:GenerationConfig(1536,2048,512) for r in ('extractor','judge','reasoner')},
                        citation_id_mode='call_local')
        base.judge=roles.judge;base.answer=roles.answer;base.answer_citation_id_map=roles.answer_citation_id_map
        state=run_simulation('fixture',question,LoopConfig(strategy='A',candidate_limit=20,old_max=0,
            new_min=4,pool_order='old_first',novelty='retrieval_batch',max_turns=4,query_mode='full_gap_v1'),base)
        self.assertEqual(state.stop_reason,'sufficient');self.assertEqual(len(state.traces),2)
        self.assertIn('Exact threshold and population.',state.traces[1]['retrieval_query'])
        self.assertEqual(judge.generate.call_count,2);self.assertEqual(shared.generate.call_count,1)
        self.assertEqual(len(records),2);self.assertIsNotNone(state.final_answer)

    def test_failure_keeps_input_and_never_retries_or_falls_back(self):
        for error in (OutputFormatError('input over budget'),RuntimeError('OOM'),OSError('disk')):
            judge=Mock(model_weights_loaded=False);judge.generate.side_effect=error
            shared=Mock(model_weights_loaded=False);records=[]
            router=JudgeRouter(shared,judge,profile='pipeline_json',sink=records.append)
            with self.assertRaises(type(error)):router.generate(messages(),role='judge',config=GenerationConfig(1536,2048,512))
            self.assertEqual(judge.generate.call_count,1);shared.generate.assert_not_called()
            self.assertEqual(records[0]['messages'],messages());self.assertIsNone(records[0]['raw'])

    def test_unapproved_loader_never_constructs_a_model_and_dedicated_model_is_judge_only(self):
        with patch.object(QwenJudgeBackend,'from_local') as loader:
            with self.assertRaisesRegex(ValueError,'Explicit approval'):
                QwenJudgeBackend.load_variant(base=Path('unused'),adapter=None,variant='base',files={},
                    runtime={'gpu_execution_approved':False},planned_run='run',config_path='config',
                    device='cuda:0',call_sink=lambda _:None)
            loader.assert_not_called()
        backend=QwenJudgeBackend()
        with self.assertRaises(IdentityError):backend.generate([],role='reasoner',config=None)
        kwargs,meta=backend.generation_options('judge',10)
        self.assertEqual(kwargs,{'num_beams':1,'use_model_defaults':False})
        self.assertFalse(meta['adapter_merged'])
        self.assertNotIn('torch',sys.modules)

    def test_long_evidence_is_not_clipped_to_training_length(self):
        inp=messages();payload=json.loads(inp[1]['content'])
        payload['CONTEXT'][0]['text']='Clinical condition and exception. '*5000
        inp[1]['content']=json.dumps(payload)
        result=prepare_input(inp,'official_text_sources_v1',system=SYSTEM)
        self.assertIn(payload['CONTEXT'][0]['text'],result['messages'][1]['content'])
        self.assertEqual(result['evidence_map'][0]['text'],payload['CONTEXT'][0]['text'])

    def test_lora_uses_a_fresh_model_and_is_never_merged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=root/'base';adapter=root/'adapter';base.mkdir();adapter.mkdir()
            for n in ('config.json','DOWNLOAD.json','tokenizer_config.json'):(base/n).write_text('{}')
            (adapter/'adapter_config.json').write_text(json.dumps({'base_model_name_or_path':str(base),'peft_type':'LORA'}))
            (adapter/'adapter_model.safetensors').write_bytes(b'cpu mock, not a model')
            files={str(p):fingerprint(p) for p in [*base.iterdir(),*adapter.iterdir()]}
            runtime={'gpu_execution_approved':True,'approved_run':'run','approved_config':'config',
                     'training':False,'automatic_retry':False}
            old_shared=object();private=Mock();adapted=Mock()
            adapted.eval.return_value=adapted;adapted.parameters.return_value=[SimpleNamespace(requires_grad=False)]
            peft=SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=Mock(return_value=adapted)))
            with patch.object(QwenJudgeBackend,'from_local',return_value=SimpleNamespace(model=private)) as load, \
                 patch.dict(sys.modules,{'peft':peft}):
                result=QwenJudgeBackend.load_variant(base=base,adapter=adapter,variant='lora',files=files,
                    runtime=runtime,planned_run='run',config_path='config',device='cuda:0',call_sink=lambda _:None)
                load.assert_called_once()
                peft.PeftModel.from_pretrained.assert_called_once_with(private,str(adapter),
                    is_trainable=False,local_files_only=True)
                self.assertIs(result.model,adapted);self.assertIsNot(result.model,old_shared)
                adapted.merge_and_unload.assert_not_called();self.assertEqual(result.variant,'lora')


if __name__=='__main__':unittest.main()
