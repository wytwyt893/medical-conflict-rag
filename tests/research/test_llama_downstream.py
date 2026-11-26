"""CPU only: role boundaries, context guard, original Judge input and source parsing."""
import importlib.util
import json
from pathlib import Path
import sys
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'experiments/02_research/19_llama_downstream_ablation'
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(HERE))
spec=importlib.util.spec_from_file_location('llama_ports',HERE/'ports.py')
ports=importlib.util.module_from_spec(spec);spec.loader.exec_module(ports)
from medical_conflict_rag.contracts import Evidence, IdentityError, LoopConfig, OutputFormatError, RawOutput
from medical_conflict_rag.generation import GenerationConfig
from medical_conflict_rag.model_ports import QwenRoles, SUFF_SYSTEM_PROMPT


def judge_message():
    return [{'role':'system','content':SUFF_SYSTEM_PROMPT},{'role':'user','content':json.dumps({
        'ORIGINAL QUESTION':'Which document records this fact?',
        'CONTEXT':[{'evidence_id':'ev:1','candidate_id':'c1','document_id':'d1','text':'Exact original evidence.',
                    'version':None,'date':None,'section_path':[]}],
        'SOURCE_METADATA':{'documents':[{'document_id':'d1','title':'Original title'}],
            'candidate_sources':[{'candidate_id':'c1','document_id':'d1','section_path':[]}]}})}]


class LlamaDownstreamTests(unittest.TestCase):
    def test_base_judge_gets_byte_identical_messages_no_official_text_conversion(self):
        llama=Mock(model_weights_loaded=False);judge=Mock(model_weights_loaded=False,variant='base')
        judge.generate.return_value=RawOutput('{"sufficient":true,"gap_items":[]}')
        audit=[];router=ports.DownstreamRouter(llama,judge,sink=audit.append)
        original=judge_message()
        router.generate(original,role='judge',config=GenerationConfig(32768,36864,1024))
        self.assertEqual(judge.generate.call_args.args[0],original)
        self.assertEqual(audit[0]['messages'],original)
        llama.generate.assert_not_called()

    def test_only_extractor_and_reasoner_go_to_llama(self):
        llama=Mock(model_weights_loaded=False);judge=Mock(model_weights_loaded=False,variant='base')
        router=ports.DownstreamRouter(llama,judge,sink=lambda _:None)
        for role in ('extractor','reasoner'):
            router.generate(judge_message(),role=role,config=GenerationConfig(7168,8192,1024))
            self.assertEqual(llama.generate.call_args.kwargs['role'],role)
        judge.generate.assert_not_called()
        with self.assertRaises(IdentityError):
            router.generate([],role='setr',config=GenerationConfig(7168,8192,1024))

    def test_no_lora_judge_in_current_priority_route(self):
        with self.assertRaises(IdentityError):
            ports.DownstreamRouter(Mock(),Mock(variant='lora'),sink=lambda _:None)

    def test_native_context_guard_runs_before_generation(self):
        llama=Mock(model_weights_loaded=False);router=ports.DownstreamRouter(
            llama,Mock(model_weights_loaded=False,variant='base'),sink=lambda _:None)
        with self.assertRaises(OutputFormatError):
            router.generate([],role='extractor',config=GenerationConfig(16384,20480,1024))
        llama.generate.assert_not_called()
        backend=ports.LlamaDownstreamBackend()
        for role in ('judge','setr'):
            with self.assertRaises(IdentityError):
                backend.generate([],role=role,config=GenerationConfig(7168,8192,1024))

    def test_unapproved_loader_never_loads_model(self):
        with patch.object(ports.LlamaDownstreamBackend,'from_local') as loader:
            with self.assertRaises(ValueError):
                ports.LlamaDownstreamBackend.load_approved(Path('absent'),runtime={'gpu_execution_approved':False},
                    planned_run='new',config_path='new.toml',device='cuda:0',call_sink=lambda _:None)
            loader.assert_not_called()

    def test_input_measurement_never_requests_truncation(self):
        tokenizer=Mock();tokenizer.apply_chat_template.return_value='Original prompt'
        tokenizer.return_value={'input_ids':list(range(7200))}
        measured=ports.measure_input(tokenizer,judge_message(),GenerationConfig(7168,8192,1024))
        self.assertFalse(measured['fits']);self.assertFalse(measured['truncated'])
        self.assertFalse(tokenizer.call_args.kwargs['truncation'])

    def test_invalid_judge_fields_cannot_reach_either_model(self):
        llama,judge=Mock(model_weights_loaded=False),Mock(model_weights_loaded=False,variant='base')
        router=ports.DownstreamRouter(llama,judge,sink=lambda _:None)
        msg=judge_message();p=json.loads(msg[1]['content']);p['gold_answer']='hidden';msg[1]['content']=json.dumps(p)
        with self.assertRaises(IdentityError):
            router.generate(msg,role='judge',config=GenerationConfig(7168,8192,1024))
        llama.generate.assert_not_called();judge.generate.assert_not_called()

    def test_existing_pipeline_can_stop_and_answer_with_separate_models(self):
        from medical_conflict_rag.pipeline import run_simulation
        from medical_conflict_rag.simulation import demo_fixture
        base=demo_fixture('A',0)[0]
        judge=Mock(model_weights_loaded=False,variant='base')
        judge.generate.side_effect=[RawOutput('{"sufficient":false,"gap_items":[{"category":"attribute",'
            '"target":"Tool X","slot":"condition","description":"Find the original applicable condition."}]}'),
            RawOutput('{"sufficient":true,"gap_items":[]}')]
        def output(messages,*,role,config):
            p=json.loads(messages[1]['content'])
            if role=='extractor':
                return RawOutput(json.dumps({'evidence_global_ids':[p['SENTENCES'][0]['id']]}))
            return RawOutput(json.dumps({'answer':'CPU fixture only','citation_ids':[p['EVIDENCE'][0]['evidence_id']]}))
        llama=Mock(model_weights_loaded=False);llama.generate.side_effect=output
        router=ports.DownstreamRouter(llama,judge,sink=lambda _:None)
        roles=QwenRoles(router,{r:GenerationConfig(7168,8192,1024) for r in ('extractor','judge','reasoner')},citation_id_mode='call_local')
        base.extract=roles.extract;base.judge=roles.judge;base.answer=roles.answer;base.answer_citation_id_map=roles.answer_citation_id_map
        state=run_simulation('fixture','What is Tool X?',LoopConfig(strategy='A',candidate_limit=20,
            old_max=0,new_min=4,pool_order='old_first',novelty='retrieval_batch',max_turns=4,query_mode='full_gap_v1'),base)
        self.assertEqual(state.stop_reason,'sufficient')
        self.assertEqual(len(state.traces),2)
        self.assertIn('Find the original applicable condition.',state.traces[1]['retrieval_query'])
        self.assertEqual(judge.generate.call_count,2)
        self.assertEqual([c.kwargs['role'] for c in llama.generate.call_args_list],['extractor','extractor','reasoner'])
        self.assertIsNotNone(state.final_answer)

    def test_tensor_header_checks_without_loading_tensors(self):
        from validate_model import tensor_headers
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);name='model-00001-of-00001.safetensors'
            header={'weight':{'dtype':'BF16','shape':[2,2],'data_offsets':[0,8]}}
            encoded=json.dumps(header).encode()
            (root/name).write_bytes(struct.pack('<Q',len(encoded))+encoded+b'\0'*8)
            (root/'model.safetensors.index.json').write_text(json.dumps({
                'metadata':{'total_size':8},'weight_map':{'weight':name}}))
            result=tensor_headers(root)
            self.assertEqual(result['parameters'],4);self.assertEqual(result['tensors'],1)
            (root/name).write_bytes((root/name).read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError,'Incomplete tensor payload'):
                tensor_headers(root)


if __name__=='__main__':unittest.main()
