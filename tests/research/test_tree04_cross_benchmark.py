import importlib,unittest
from dataclasses import replace
M=importlib.import_module('experiments.02_research.07_treerag_reproduction.tree04_cross_benchmark_v1.build')
from medical_conflict_rag.contracts import Candidate,SourceRef,IdentityError

def sample(doc='d',title='Title',body='Original result.'):
    text=(title+'\n\n' if title else '')+body
    spans=[];n=0
    if title:
        spans=[dict(render_start=0,render_end=len(title),origin=dict(field='title',char_start=0,char_end=len(title)),role='heading'),dict(render_start=len(title),render_end=len(title)+2,origin=None,role='formatting')];n=len(title)+2
    spans.append(dict(render_start=n,render_end=n+len(body),origin=dict(field='content',char_start=0,char_end=len(body)),role='body'))
    return Candidate(doc+':chunk',text,SourceRef(document_id=doc,version=None,date=None,dataset='test',section_path=(title,) if title else ()),dict(source_map=spans,flags=[]))

class CrossBenchmark(unittest.TestCase):
    def test_source_roundtrip_and_empty_native_path(self):
        for title in ['Title','']:
            c=sample(title=title);audit=M.verify_document([c],dict(title=title,content='Original result.'))
            self.assertTrue(audit['full_body_character_coverage']);M.node_checks(M.T.TreeIndex.native([c]))
    def test_quote_corruption_rejected(self):
        c=sample()
        with self.assertRaises(IdentityError):M.verify_document([c],dict(title='Title',content='Different result.'))
    def test_missing_source_character_rejected(self):
        c=sample()
        with self.assertRaises(IdentityError):M.verify_document([c],dict(title='Title',content='Original result. Extra missing text.'))
    def test_invented_heading_rejected(self):
        c=sample()
        with self.assertRaises(IdentityError):M.verify_document([c],dict(title='Different title',content='Original result.'))
    def test_duplicate_body_keeps_source_identity(self):
        a,b=sample('a'),sample('b');t=M.T.TreeIndex.native([a,b])
        self.assertEqual(len(t.leaf_by_chunk),2)
        self.assertNotEqual(t.nodes[t.leaf_by_chunk[a.candidate_id]]['parent_id'],t.nodes[t.leaf_by_chunk[b.candidate_id]]['parent_id'])
    def test_source_less_nonwhitespace_rejected(self):
        c=sample();c.structure_refs['source_map'][1]['render_end']+=1
        with self.assertRaises(IdentityError):M.verify_document([c],dict(title='Title',content='Original result.'))
    def test_smoke_uses_lengths_only(self):
        d={str(i):[None]*i for i in range(1,8)}
        self.assertEqual(M.select_smoke(d),['1','4','7'])
    def test_native_embedding_unchanged(self):
        c=sample();t=M.T.TreeIndex.native([c]);self.assertEqual(t.index_text(c.candidate_id),c.text)

if __name__=='__main__':unittest.main()
