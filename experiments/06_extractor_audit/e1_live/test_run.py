import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
spec=importlib.util.spec_from_file_location('e1_live',Path(__file__).with_name('run.py'));r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
sys.path.insert(0,str(r.S/'src'))
from medical_conflict_rag.contracts import RawOutput,OutputFormatError

def msg():
    return [{'role':'system','content':'old'},{'role':'user','content':json.dumps({'ORIGINAL QUESTION':'q','SENTENCES':[{'id':7,'candidate_id':'a','text':'A.'},{'id':8,'candidate_id':'b','text':'B.'}],'MISSING INFORMATION':{'gap_items':[{'description':'original full gap'}]},'SOURCE_METADATA':{'candidate_sources':[{'candidate_id':'a','document_id':'doc'},{'candidate_id':'b','document_id':'doc'}],'documents':[{'document_id':'doc','title':'title'}]}},ensure_ascii=False)}]
class Fake:
    def __init__(self,xs):self.xs=iter(xs);self.messages=[]
    def generate(self,messages,**kw):self.messages.append(messages);x=next(self.xs);return RawOutput(x)
class Tests(unittest.TestCase):
    def test_split_same_doc_not_merged(self):
        m=r.split_messages(msg(),'a',{'old':'E1'});p=json.loads(m[1]['content']);self.assertEqual([x['id'] for x in p['SENTENCES']],[7]);self.assertEqual(len(p['SOURCE_METADATA']['candidate_sources']),1);self.assertIn('original full gap',m[1]['content']);self.assertEqual(json.loads(msg()[1]['content'])['SENTENCES'][1]['id'],8)
    def test_retry_identical_and_union(self):
        b=Fake(['{"evidence_global_ids":[]}','{"evidence_global_ids":[7]}','{"evidence_global_ids":[8]}']);audit=[]
        out=r.E1Backend(b,{'old':'E1'},{'question_id':'q','turn':1},audit.append).generate(msg(),role='extractor',config=None)
        self.assertEqual(b.messages[0],b.messages[1]);self.assertEqual(json.loads(out.text)['evidence_global_ids'],[7,8]);self.assertEqual(audit[0]['method'],'same_input_retry');self.assertEqual(len(audit),2)
    def test_filter_only_second_attempt(self):
        b=Fake(['{"evidence_global_ids":[7,999]}','{"evidence_global_ids":[7,999]}','{"evidence_global_ids":[8]}']);audit=[]
        r.E1Backend(b,{'old':'E1'},{'question_id':'q','turn':2},audit.append).generate(msg(),role='extractor',config=None)
        self.assertEqual(len(b.messages),3);self.assertEqual(audit[0]['method'],'filter_invalid_ids')
    def test_no_fabrication(self):
        b=Fake(['{"evidence_global_ids":[]}','{"evidence_global_ids":[]}','{"evidence_global_ids":[8]}']);audit=[]
        with self.assertRaises(OutputFormatError):r.E1Backend(b,{'old':'E1'},{'question_id':'q','turn':1},audit.append).generate(msg(),role='extractor',config=None)
        self.assertEqual(audit[0]['selected_ids'],[]);self.assertEqual(len(b.messages),3)
    def test_duplicates_not_repaired(self):self.assertEqual(r.selected(RawOutput('{"evidence_global_ids":[7,7]}'),{7})[1:],(False,False))
    def test_bool_not_id(self):self.assertFalse(r.selected(RawOutput('{"evidence_global_ids":[true]}'),{1})[1])
    def test_truncation_not_accepted(self):self.assertEqual(r.selected(RawOutput('{"evidence_global_ids":[7]}','length'),{7}),( [],False,False))
    def test_duplicate_key(self):self.assertFalse(r.selected(RawOutput('{"evidence_global_ids":[7],"evidence_global_ids":[8]}'),{7,8})[1])
    def test_nonextractor_unchanged(self):
        b=Fake(['judge']);e=r.E1Backend(b,{}, {},lambda _:None);m=msg();e.generate(m,role='judge',config=None);self.assertEqual(b.messages,[m])
    def test_unknown_chunk_rejected(self):
        with self.assertRaises(RuntimeError):r.split_messages(msg(),'missing',{'old':'E1'})
    def test_partial_not_completed_and_hash_tamper(self):
        with tempfile.TemporaryDirectory() as td,patch.object(r,'O',Path(td)):
            r.save(r.O/'manifest.json',{'a':1});p=r.qdir('q');p.mkdir(parents=True);r.save(p/'prediction.json',{'question_id':'q'})
            self.assertEqual(r.done({'question_ids':['q']}),{})
            r.save(p/'commit.json',{'question_id':'q','manifest_sha256':r.sha(r.O/'manifest.json'),'files':{'prediction.json':r.sha(p/'prediction.json')}})
            self.assertEqual(list(r.done({'question_ids':['q']})),['q']);r.save(p/'prediction.json',{'question_id':'other'})
            with self.assertRaises(RuntimeError):r.done({'question_ids':['q']})
if __name__=='__main__':unittest.main()
