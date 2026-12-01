"""Model-free scope, four-turn Gap, engineering gate and recovery checks."""
from importlib import import_module
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

M=import_module('experiments.03_benchmark.hotpotqa.run_g2_full')
from medical_conflict_rag.contracts import Candidate,SourceRef,RetrievalHit,RawOutput,LoopConfig,IdentityError


class FakeRetriever(M.S2gRetriever):
    model_weights_loaded=False
    gpu_used=False
    def __init__(self,candidate):self.candidate=candidate;self.queries=[]
    def retrieve(self,query,turn):
        self.queries.append((query,turn))
        return (RetrievalHit(self.candidate,1,1.0),)


class Backend:
    model_weights_loaded=False
    gpu_used=False
    def __init__(self):self.calls=[]
    def generate(self,messages,*,role,config):
        self.calls.append((role,messages))
        if role=='setr':return RawOutput('### Final Selection: [1]')
        body=json.loads(messages[-1]['content'])
        if role=='extractor':out={'evidence_global_ids':[body['SENTENCES'][0]['id']]}
        elif role=='judge':out={'sufficient':False,'gap_items':[{'category':'attribute','target':'X','slot':'city','description':'Find the city where X was born.'}]}
        else:out={'answer':'Paris','citation_ids':[body['EVIDENCE'][0]['evidence_id']]}
        return RawOutput(json.dumps(out))


class HotpotFullTests(unittest.TestCase):
    def test_four_turn_real_ports_open_answer_and_complete_gap(self):
        c=Candidate('d','X was born in Paris.',SourceRef('d','fixture','1',section_path=('X',)),{})
        r=FakeRetriever(c);b=Backend()
        cfg=M.tomllib.loads(M.PIPELINE.read_text())
        # Bypass only the production *loaded GPU* constructor in this explicit CPU
        # fixture; execute the real port methods and pipeline, never load weights.
        import g2_qa_adapter as adapter
        cls=adapter.OnlinePartnerPorts
        def cpu_ports(retriever,selector,roles):
            obj=object.__new__(cls)
            obj.retriever,obj.selector,obj.roles=retriever,selector,roles
            obj.runtime={'model_weights_loaded':False,'gpu_used':False,'cpu_test_fixture':True}
            obj.simulation=True
            return obj
        with patch.object(adapter,'OnlinePartnerPorts',side_effect=cpu_ports):
            ports,pipeline=M.assemble_g2_qa(r,b,b,M.generation_configs(cfg['generation']),{'d':c})
        q={'question_id':'fixture','question':'Where was X born?'};traces=[]
        from medical_conflict_rag.pipeline import run_simulation
        with patch.object(adapter.ADAPTER,'run_pipeline',side_effect=run_simulation):
            state=pipeline(q['question_id'],q['question'],LoopConfig(**cfg['loop']),ports,trace_sink=traces.append)
        self.assertEqual(state.stop_reason,'max_turns');self.assertEqual(state.final_answer['answer'],'Paris')
        self.assertEqual(len(traces),4);self.assertEqual(len(b.calls),13)
        self.assertEqual(r.queries[0][0],q['question'])
        self.assertIn('Find the city where X was born.',r.queries[1][0])
        M.verify_trace(q,traces)
        for role,msg in b.calls:
            if role=='reasoner':self.assertNotIn('multiple-choice',msg[0]['content'])

    def test_gate_uses_finish_reason_and_errors_not_correctness(self):
        pred={'status':'ok','answer':'arbitrary'};trace=[{'retrieval_hits':[{}]}]
        self.assertTrue(M.gate_ok(pred,[{'raw':{'finish_reason':'stop'}}],trace))
        self.assertFalse(M.gate_ok(pred,[{'raw':{'finish_reason':'length'}}],trace))
        self.assertFalse(M.gate_ok(pred,[{'raw':None,'error_type':'InputTooLong'}],trace))
        self.assertFalse(M.gate_ok({'status':'invalid'},[{'raw':{'finish_reason':'stop'}}],trace))

    def test_smoke_stress_selection_is_fixed_disjoint_and_full_keeps_order(self):
        qs=[{'question_id':str(i),'question':str(i)} for i in range(20)]
        meta={str(i):{'type':'bridge' if i%2 else 'comparison','question_chars':i,'context_chars':20-i} for i in range(20)}
        ids=M.stage_ids(qs,meta)
        self.assertEqual([len(ids[s]) for s in M.STAGES],[2,8,20])
        self.assertEqual(len(set(ids['smoke']+ids['stress'])),10)
        self.assertEqual(ids['full'],[q['question_id'] for q in qs])

    def test_recovery_only_committed_prefix_no_partial_success(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'completed/full').mkdir(parents=True);(root/'partial').mkdir()
            (root/'partial/prediction.json').write_text('{')
            self.assertEqual(M.load_completed(root,'full',['q']),[])
            M.write(root/'prediction.json',{'question_id':'q','stage':'full'})
            c={'question_id':'q','stage':'full','ordinal':0,'prediction':'prediction.json',
               'files':{'prediction.json':M.fp(root/'prediction.json')}}
            M.write(root/'completed/full/00000.json',c)
            self.assertEqual(len(M.load_completed(root,'full',['q'])),1)
            (root/'prediction.json').write_text('{}')
            with self.assertRaises(IdentityError):M.load_completed(root,'full',['q'])

    def test_recovery_rejects_skipped_or_wrong_question_id(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'completed/full').mkdir(parents=True)
            M.write(root/'completed/full/00001.json',{'ordinal':1,'question_id':'b','stage':'full'})
            with self.assertRaises(IdentityError):M.load_completed(root,'full',['a','b'])

    def test_evidence_coverage_uses_body_not_title_or_wrong_source(self):
        gold={'facts_with_raw_quotes':[{'title':'X','quote':'A sentence.'}]}
        trace=[{'retrieval_hits':[{'candidate':{'structure_refs':{'title':'X','body_start':12},'text':'A sentence.\nDifferent body'}}]}]
        c=M.evidence_coverage(gold,trace)
        self.assertEqual(c['retrieved_support_documents'],1)
        self.assertEqual(c['retrieved_literal_facts'],0)


if __name__=='__main__':unittest.main()
