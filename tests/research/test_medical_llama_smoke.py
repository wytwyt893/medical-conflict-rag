"""CPU: independent model routing, original role budgets and strict GPU1 guard."""
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import Mock,patch

S=import_module('experiments.02_research.19_llama_downstream_ablation.run_medical_smoke')
from medical_conflict_rag.contracts import IdentityError, OutputFormatError, RawOutput
from medical_conflict_rag.generation import GenerationConfig


class MedicalLlamaSmokeTests(unittest.TestCase):
    def test_call_cost_keeps_raw_tokens_source_identity_and_reserved_memory(self):
        cuda=Mock();cuda.max_memory_reserved.return_value=42
        current=dict(dataset='synthetic',question_id='fixture',pipeline_turn=2)
        raw=dict(role='extractor',input_tokens=10,output_tokens=3,raw={'text':'CPU fixture'})
        record=S.call_record(current,raw,cuda)
        self.assertEqual(record,{**current,**raw,'physical_gpu':1,'peak_reserved_bytes':42})
        cuda.max_memory_reserved.assert_called_once_with('cuda:0')

    def test_long_downstream_routing_preserves_messages_and_original_base_judge(self):
        llama=Mock(model_weights_loaded=False);judge=Mock(model_weights_loaded=False,variant='base')
        router=S.MedicalRouter(llama,judge,sink=lambda _:None)
        for role in ['extractor','reasoner']:
            messages=[dict(role='system',content='Synthetic CPU check.'),dict(role='user',content='No real patient data.')]
            router.generate(messages,role=role,config=GenerationConfig(49152,53248,1024))
            self.assertEqual(llama.generate.call_args.args[0],messages)
        judge.generate.assert_not_called()

    def test_setr_lora_and_native_overflow_cannot_enter_downstream(self):
        with self.assertRaises(IdentityError):S.MedicalRouter(Mock(),Mock(variant='lora'),sink=lambda _:None)
        llama=Mock(model_weights_loaded=False)
        router=S.MedicalRouter(llama,Mock(model_weights_loaded=False,variant='base'),sink=lambda _:None)
        with self.assertRaises(IdentityError):router.generate([],role='setr',config=GenerationConfig(16384,20480,4096))
        with self.assertRaises(OutputFormatError):router.generate([],role='extractor',config=GenerationConfig(131072,132096,1024))
        llama.generate.assert_not_called()

    def test_unapproved_run_never_probes_device_or_creates_execution_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            (run/'plan.json').write_text(json.dumps(dict(config=S.config(),judge_lora=None)))
            (run/'gpu_approval.json').write_text('{"approved":false}')
            with patch.object(S,'reserve_gpu1') as reserve:
                with self.assertRaises(PermissionError):S.execute(run)
                reserve.assert_not_called()
            self.assertFalse((run/'gpu_run_01').exists())

    def test_gpu1_snapshot_excludes_gpu0_even_if_gpu0_is_idle(self):
        with patch('scripts.watch_gpu.read_snapshot',return_value={1:{'uuid':'fixture'}}) as read,patch.object(S.C,'reserve_idle') as reserve:
            S.reserve_gpu1();reserve.call_args.kwargs['reader']((0,1));read.assert_called_once_with((1,))

    def test_original_extractor_parser_rejects_duplicate_llama_sentence_selection(self):
        from medical_conflict_rag.model_ports import QwenRoles
        from medical_conflict_rag.contracts import Sentence
        from medical_conflict_rag.adapters import parse_extraction
        # Exercise the existing pipeline parser; no alternative text-to-ID guessing.
        backend=Mock(model_weights_loaded=False)
        backend.generate.return_value=RawOutput('{"evidence_global_ids":[1,1]}')
        roles=QwenRoles(backend,{r:GenerationConfig(32768,36864,1024) for r in ['extractor','judge','reasoner']})
        sentences=(Sentence(1,'synthetic_chunk',0,20,'CPU fixture sentence'),)
        raw=roles.extract('Synthetic question',sentences)
        with self.assertRaisesRegex(OutputFormatError,'Duplicate sentence IDs'):
            parse_extraction(raw,sentences)


if __name__=='__main__':unittest.main()
