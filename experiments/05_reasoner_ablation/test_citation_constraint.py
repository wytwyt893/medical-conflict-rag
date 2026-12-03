import json
import unittest
from citation_constraint import CitationGrammar,TokenConstraint

class GrammarTests(unittest.TestCase):
    def accepted(self,text,ids=('E1','E2')):
        g=CitationGrammar(ids);s=g.consume(g.initial,text)
        return s is not None and s[0]=='done'
    def test_all_answers_and_empty(self):
        for a in 'ABCDE':self.assertTrue(self.accepted(json.dumps(dict(answer=a,citation_ids=[]))))
    def test_both_orders(self):
        self.assertTrue(self.accepted('{"citation_ids":["E2","E1"],"answer":"B"}'))
    def test_duplicates(self):self.assertFalse(self.accepted('{"answer":"A","citation_ids":["E1","E1"]}'))
    def test_unknown(self):self.assertFalse(self.accepted('{"answer":"A","citation_ids":["E3"]}'))
    def test_chunk(self):self.assertFalse(self.accepted('{"answer":"A","citation_ids":["pubmed:1:context:abc"]}'))
    def test_missing(self):self.assertFalse(self.accepted('{"answer":"A"}'))
    def test_extra_field(self):self.assertFalse(self.accepted('{"answer":"A","citation_ids":[],"foo":1}'))
    def test_trailing_comma(self):self.assertFalse(self.accepted('{"answer":"A","citation_ids":["E1",]}'))
    def test_e1_e10(self):
        self.assertTrue(self.accepted('{"answer":"D","citation_ids":["E1","E10"]}',('E1','E10')))
    def test_empty_evidence(self):self.assertTrue(self.accepted('{"answer":"E","citation_ids":[]}',()))
    def test_escaped_fake_id(self):self.assertFalse(self.accepted('{"answer":"A","citation_ids":["\\u00451"]}'))
    def test_duplicate_keys(self):self.assertFalse(self.accepted('{"answer":"A","answer":"B"}'))
    def test_no_completion(self):self.assertFalse(self.accepted('{"answer":"A","citation_ids":['))

class TokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.t=AutoTokenizer.from_pretrained('/data/setr_repro/models/Qwen3-8B',local_files_only=True)
        cls.trie=TokenConstraint.build_trie(cls.t)
    def test_real_tokenization(self):
        import torch
        for order in (0,1):
            for ans in 'ABCDE':
                obj=dict(answer=ans,citation_ids=['E10','E1']) if order==0 else dict(citation_ids=[],answer=ans)
                text=json.dumps(obj);ids=self.t.encode(text,add_special_tokens=False)
                gate=TokenConstraint(self.t,['E1','E10'],0,[self.t.eos_token_id],self.trie)
                prefix=[]
                for token in ids:
                    self.assertIn(token,gate(0,torch.tensor(prefix,dtype=torch.long)));prefix.append(token)
                allowed=gate(0,torch.tensor(prefix,dtype=torch.long))
                self.assertEqual(allowed,[self.t.eos_token_id])
                self.assertEqual(self.t.decode(ids),text)
    def test_vocab_options_follow_grammar(self):
        gate=TokenConstraint(self.t,['E1','E10'],0,[self.t.eos_token_id],self.trie)
        g=gate.g
        for text in ('','{','{"answer":"','{"answer":"A","citation_ids":[','{"answer":"A","citation_ids":["E1",'):
            state=g.consume(g.initial,text);self.assertIsNotNone(state)
            for token,end in gate.options(state).items():
                self.assertEqual(g.consume(state,self.t.decode([token])),end)

if __name__=='__main__':unittest.main()
