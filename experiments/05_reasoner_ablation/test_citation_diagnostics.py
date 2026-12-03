import json
import unittest
from diagnose_reasoner_citations import diagnose

def msgs(e): return [{'role':'system','content':'test'},{'role':'user','content':json.dumps({'EVIDENCE':e})}]
def raw(c,answer='A',finish='stop'): return dict(text=json.dumps(dict(answer=answer,citation_ids=c)),finish_reason=finish)

class CitationTests(unittest.TestCase):
    def setUp(self):
        self.messages=msgs([dict(evidence_id='E1',candidate_id='chunk1'),dict(evidence_id='E2',candidate_id='chunk2')])
    def test_unique(self):
        x=diagnose(raw(['chunk1']),self.messages)
        self.assertFalse(x['strict']['valid']);self.assertTrue(x['citation_repaired']['valid'])
        self.assertEqual(x['citation_repaired']['citations'],['E1'])
    def test_ambiguous(self):
        x=diagnose(raw(['c']),msgs([dict(evidence_id='E1',candidate_id='c'),dict(evidence_id='E2',candidate_id='c')]))
        self.assertFalse(x['citation_repaired']['valid']);self.assertEqual(x['repair_error'],'ambiguous_chunk')
    def test_no_partial_salvage(self):
        x=diagnose(raw(['chunk1','unknown']),self.messages)
        self.assertFalse(x['citation_repaired']['valid'])
    def test_dedup(self):
        x=diagnose(raw(['E1','chunk1','E1']),self.messages)
        self.assertTrue(x['citation_repaired']['valid']);self.assertEqual(x['duplicate_count'],2)
    def test_answer_never_changed(self):
        for a in 'ABCDE':self.assertEqual(diagnose(raw(['chunk1'],a),self.messages)['citation_repaired']['answer'],a)
    def test_bad_answer(self):self.assertFalse(diagnose(raw(['chunk1'],'Z'),self.messages)['answer_only']['valid'])
    def test_truncated(self):self.assertFalse(diagnose(raw(['chunk1'],finish='length'),self.messages)['citation_repaired']['valid'])
    def test_unknown(self):self.assertFalse(diagnose(raw(['E99']),self.messages)['citation_repaired']['valid'])
    def test_document_not_chunk(self):self.assertFalse(diagnose(raw(['pubmed:1']),self.messages)['citation_repaired']['valid'])
    def test_empty(self):self.assertTrue(diagnose(raw([]),self.messages)['strict']['valid'])
    def test_missing(self):self.assertFalse(diagnose(None,self.messages)['answer_only']['valid'])
    def test_identity(self):
        r=raw(['chunk1']);original=json.dumps(r)
        diagnose(r,self.messages);self.assertEqual(json.dumps(r),original)
    def test_invalid_json(self):
        x=diagnose(dict(text='{',finish_reason='stop'),self.messages)
        self.assertFalse(x['answer_only']['valid'])

if __name__=='__main__':unittest.main()
